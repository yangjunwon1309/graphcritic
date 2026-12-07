#!/usr/bin/env python3
"""v2.1gf-trh: horizon-conditioned inverse and flow controls."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

import numpy as np

import v21gf_multihorizon as trk

TR2 = trk.TR2
CAN4 = trk.CAN4
TRK = trk.OUT
TRANSPORT_OUT = TRK / "transport_mh300"
CAN_TRK_OUT = TRK / "can_wb20"
OUT = ROOT / "outputs/robomimic/v21gf_trh"
TRANSPORT_H5 = trk.TRANSPORT_H5
CAN_H5 = trk.CAN_H5
LOGS = OUT / "logs"
REPORT = ROOT / "docs/reports/v2.1gf_trh_horizon.md"
FLOW_SHA = {
    25000: "5be4bb4f9f683af152cecb18b7e747d5fc30cba2f0a23f45bd9d2238a9a99762",
    50000: "cac2050f96563997f455a6e83aa611071bc00c2b3f60539504de54e4e6bdbb74",
    75000: "1c8579e90718a32f901ea517b8edaa1eeac1823870da8250262c47fc96ce77e9",
    100000: "d76b40d0e8549cdfdd53af4f39b2ba84249499fdbea1e04979d5079d5b5de292",
}
EXPECTED_PERTURB_SCALE = 0.06353098020563494
TASKS = {
    "transport_mh300": {"out": OUT / "transport_mh300", "trk": TRANSPORT_OUT,
                        "K_task": 50, "state_dim": 119, "goal_dim": 16,
                        "arms": 2, "action_dim": 14, "kappa": 6.112545794746638},
    "can_wb20": {"out": OUT / "can_wb20", "trk": CAN_TRK_OUT,
                 "K_task": 25, "state_dim": 37, "goal_dim": 8,
                 "arms": 1, "action_dim": 7, "kappa": 9.024902507308452},
}
STAGES = ["S0", "A_25000", "A_50000", "A_75000", "A_100000", "S1", "S2",
          "B_TP", "B_CP", "S3", "B_TF_25000", "B_TF_50000",
          "B_TF_75000", "B_TF_100000", "report"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def mmap(path: Path):
    return np.load(Path(path), mmap_mode="r", allow_pickle=False)


def save_memmap(path: Path, values, dtype=None):
    values = np.asarray(values, dtype=dtype)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = np.lib.format.open_memmap(path, mode="w+", dtype=values.dtype, shape=values.shape)
    target[...] = values
    target.flush()
    del target


def snap_k(value: float, K_task: int) -> int:
    """Clamp to [5,K], then round to 5 with half ties upward."""
    value = float(np.clip(float(value), 5.0, float(K_task)))
    snapped = 5 * int(np.floor(value / 5.0 + 0.5))
    return int(np.clip(snapped, 5, int(K_task)))


def _source_input_paths():
    reference = TRK / "logs/source_hashes_start.json"
    if not reference.is_file():
        return {}
    files = read_json(reference).get("files", {})
    return {key: Path(value["path"]) for key, value in files.items()
            if not key.startswith("experiments__")}


def input_paths():
    """Every reused data/model input; no v21gf_trh output is included."""
    paths = {"trk_source_hash_snapshot": TRK / "logs/source_hashes_start.json"}
    paths.update(_source_input_paths())
    for step in FLOW_SHA:
        paths[f"trk_transport_flow_{step}"] = TRANSPORT_OUT / f"flow/ema_{step}.msgpack"
    paths["trk_transport_perturbation"] = TRANSPORT_OUT / "perturbation.json"
    for task, task_spec in TASKS.items():
        task_root = task_spec["trk"]
        paths[f"trk_{task}_k_task"] = task_root / "gates/k_task.json"
        paths[f"trk_{task}_pairs_manifest"] = task_root / "gates/pairs.json"
        paths[f"trk_{task}_inverse_manifest"] = task_root / "gates/inverse_training.json"
        pair_info_path = task_root / "gates/pairs.json"
        if pair_info_path.is_file():
            pair_info = read_json(pair_info_path)
            for k in pair_info.get("used_H", []):
                files = pair_info.get("k", {}).get(str(k), {}).get("files", {})
                for name in ("train_rows.npy", "train_zbar.npy", "val_rows.npy", "val_zbar.npy"):
                    paths[f"trk_{task}_k{k}_{name.removesuffix('.npy')}"] = Path(
                        files.get(name, task_root / f"pairs/k_{int(k):03d}/{name}"))
        for seed in range(5):
            paths[f"trk_{task}_inverse_seed_{seed}"] = task_root / f"inverse/seed_{seed}.msgpack"
    labels = TRANSPORT_OUT / "labels"
    for name in ("states.npy", "indices.npy", "weights.npy", "goals.npy", "source_ids.npy",
                 "summary.json", "trk_summary.json"):
        paths[f"trk_transport_label_{name.removesuffix('.npy').removesuffix('.json')}"] = labels / name
    return paths


def _expected_hashes():
    reference_path = TRK / "logs/source_hashes_start.json"
    if not reference_path.is_file():
        return {}
    reference = read_json(reference_path).get("files", {})
    expected = {key: value["sha256"] for key, value in reference.items()
                if not key.startswith("experiments__")}
    expected.update({f"trk_transport_flow_{step}": digest for step, digest in FLOW_SHA.items()})
    for task, task_spec in TASKS.items():
        inverse_path = task_spec["trk"] / "gates/inverse_training.json"
        if not inverse_path.is_file():
            continue
        inverse = read_json(inverse_path)
        for item in inverse["models"]:
            expected[f"trk_{task}_inverse_seed_{item['seed']}"] = item["sha256"]
    return expected


def _hash_inputs(paths=None):
    paths = input_paths() if paths is None else paths
    expected = _expected_hashes()
    reference_path = TRK / "logs/source_hashes_start.json"
    reference_files = (read_json(reference_path).get("files", {})
                      if reference_path.is_file() else {})
    expected_by_path = {}
    for value in reference_files.values():
        if not value.get("path") or not value.get("sha256"):
            continue
        expected_by_path[str(Path(value["path"]).resolve())] = value["sha256"]
    files, missing, mismatches = {}, [], {}
    for key, path in sorted(paths.items()):
        if not path.is_file():
            missing.append({"key": key, "path": str(path)})
            continue
        digest = sha(path)
        entry = {"path": str(path), "sha256": digest}
        expected_digest = expected.get(key, expected_by_path.get(str(path.resolve())))
        if expected_digest is not None:
            entry["expected_sha256"] = expected_digest
            entry["matches_expected"] = digest == expected_digest
            if digest != expected_digest:
                mismatches[key] = {"path": str(path), "expected": expected_digest, "actual": digest}
        files[key] = entry
    return {"files": files, "missing": missing, "mismatches": mismatches,
            "passed": not missing and not mismatches}


def _planner_default_check():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import planner_decide, query_candidates

    transport.OUT = TR2
    data.OUT = TR2
    stats = read_json(TR2 / "constants.json")
    table = transport.table_for(0)
    episodes = trk._read_jsonl(TR2 / "eval/round_0/P/episodes.jsonl")
    selected = []
    for episode in episodes:
        for item in episode.get("decisions", []):
            if "query" in item and "idx16" in item and "target" in item and "mode" in item:
                selected.append(item)
            if len(selected) == 200:
                break
        if len(selected) == 200:
            break
    result = {"decisions": len(selected), "required": 200, "idx16_mismatch": None,
              "mode_mismatch": None, "target_mismatch": None, "passed": False}
    if len(selected) != 200:
        return result
    queries = np.asarray([item["query"] for item in selected], dtype=np.float32)
    computed = query_candidates(queries, table, stats["tau_T"], table.kappa)
    idx_mismatch = mode_mismatch = target_mismatch = 0
    for i, saved in enumerate(selected):
        ids = table.cand_index[computed.idx16[i]].astype(np.int64).tolist()
        mode, target = planner_decide(computed.row(i), table)
        idx_mismatch += int(ids != saved["idx16"])
        mode_mismatch += int(mode != saved["mode"])
        target_mismatch += int(int(target) != int(saved["target"]))
    result.update({"idx16_mismatch": idx_mismatch, "mode_mismatch": mode_mismatch,
                   "target_mismatch": target_mismatch,
                   "passed": idx_mismatch == mode_mismatch == target_mismatch == 0})
    return result


def input_gate():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    hashes = _hash_inputs()
    constants = {}
    for task, task_spec in TASKS.items():
        k_path = task_spec["trk"] / "gates/k_task.json"
        k_info = read_json(k_path) if k_path.is_file() else {}
        actual_k = int(k_info.get("K_task", -1))
        constants[task] = {"K_task": actual_k, "expected_K_task": task_spec["K_task"],
                           "passed": actual_k == task_spec["K_task"],
                           "H": k_info.get("H", [])}
    perturb_path = TRANSPORT_OUT / "perturbation.json"
    perturb = read_json(perturb_path) if perturb_path.is_file() else {}
    perturb_scale = perturb.get("perturb_scale_step")
    perturb_check = {"actual": perturb_scale, "expected": EXPECTED_PERTURB_SCALE,
                     "passed": perturb_scale == EXPECTED_PERTURB_SCALE}
    checks = {
        "snap_k": {"12.4_K50": snap_k(12.4, 50), "12.5_K50": snap_k(12.5, 50),
                   "63_K50": snap_k(63, 50)},
        "default_planner": None,
    }
    checks["snap_k"]["passed"] = (checks["snap_k"]["12.4_K50"] == 10 and
                                   checks["snap_k"]["12.5_K50"] == 15 and
                                   checks["snap_k"]["63_K50"] == 50)
    try:
        checks["default_planner"] = _planner_default_check()
    except Exception as exc:
        checks["default_planner"] = {"passed": False, "error": repr(exc)}
    failed_checks = []
    for task, value in constants.items():
        if not value["passed"]:
            failed_checks.append(f"K_task:{task}")
    if not perturb_check["passed"]:
        failed_checks.append("perturbation_scale")
    for name, value in checks.items():
        if not value.get("passed", False):
            failed_checks.append(name)
    result = {"stage": "S0", "branch": subprocess.check_output(
                  ["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip(),
              "head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              "source_hash_snapshot": str(TRK / "logs/source_hashes_start.json"),
              "input_hashes": hashes, "K_task": constants, "perturbation": perturb_check,
              "checks": checks, "failed_checks": failed_checks,
              "passed": hashes["passed"] and all(x["passed"] for x in constants.values()) and perturb_check["passed"],
              "elapsed_seconds": time.perf_counter() - started}
    write_json(LOGS / "S0_gate.json", result)
    write_json(LOGS / "source_hashes_start.json", hashes)
    print(json.dumps({"stage": "S0", "passed": result["passed"], "missing": hashes["missing"],
                      "mismatches": hashes["mismatches"], "failed_checks": failed_checks},
                     sort_keys=True, allow_nan=False), flush=True)
    if not result["passed"]:
        raise RuntimeError(f"S0 input gate failed; see {LOGS / 'S0_gate.json'}")
    return result


def _task_context(task):
    spec, context = trk._load_pair_context(task)
    spec = dict(spec)
    spec["task_out"] = TASKS[task]["trk"]
    return spec, context


def _horizon_input_builder(K_task):
    def build(state, zbar, mode, detail, flow_kbar):
        if flow_kbar is not None:
            raw_k = float(flow_kbar) * float(K_task)
            source = "flow_kbar_out"
        else:
            if mode != "planner":
                raise ValueError("horizon-conditioned inverse requires planner d_step or flow kbar")
            distance = float(detail["d_step"])
            raw_k = 5.0 + distance if detail["mode"] == "E" else distance
            source = "planner_dist16"
        used_k = snap_k(raw_k, K_task)
        used_kbar = float(used_k / float(K_task))
        detail.update({"k_hat": float(raw_k), "k_input": int(used_k),
                       "kbar_input": used_kbar, "k_input_source": source})
        if flow_kbar is not None:
            detail["flow_kbar_output"] = float(flow_kbar)
        return np.concatenate((np.asarray(state, dtype=np.float32),
                               np.asarray(zbar, dtype=np.float32),
                               np.asarray([used_kbar], dtype=np.float32)))
    return build


def _flow_output_parser(flow_output, detail):
    value = np.asarray(flow_output, dtype=np.float32).reshape(-1)
    if len(value) != 17:
        raise ValueError(f"17-dimensional flow output expected, got {value.shape}")
    return value[:16], float(value[16])


def _legacy_input_builder(state, zbar, mode, detail, flow_kbar):
    """Keep the original 135-D Transport inverse input unchanged for A-F."""
    return np.concatenate((np.asarray(state, dtype=np.float32),
                           np.asarray(zbar, dtype=np.float32)))


def _horizon_model(task):
    import jax
    import jax.numpy as jnp
    from v21iq_inverse import _model_factory

    spec = TASKS[task]
    model = _model_factory(spec["action_dim"] * 5)
    input_dim = spec["state_dim"] + spec["goal_dim"] + 1
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, input_dim), dtype=jnp.float32))["params"]
    return model, template, input_dim


def horizon_predictor_from(path, task, *, clip=True):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp

    path = Path(path)
    model, template, _ = _horizon_model(task)
    params = [serial.from_bytes(template, (path / f"seed_{seed}.msgpack").read_bytes())
              for seed in range(5)]

    @jax.jit
    def apply(x):
        return jnp.stack([model.apply({"params": one}, x) for one in params])

    def predict(inputs):
        value = np.asarray(apply(np.asarray(inputs, dtype=np.float32)), dtype=np.float64).mean(axis=0)
        return np.clip(value, -1.0, 1.0) if clip else value

    predict.parameter_sha256 = [sha(path / f"seed_{seed}.msgpack") for seed in range(5)]
    return predict


def _load_validation_chunks(rows, zbar, states, actions, task, k, start=0, stop=None, chunk=512):
    spec = TASKS[task]
    stop = len(rows) if stop is None else min(int(stop), len(rows))
    for begin in range(int(start), stop, chunk):
        end = min(begin + chunk, stop)
        selected = np.asarray(rows[begin:end], dtype=np.int64)
        xb = np.column_stack((np.asarray(states[selected], dtype=np.float32),
                              np.asarray(zbar[begin:end], dtype=np.float32),
                              np.full(len(selected), float(k) / float(spec["K_task"]), dtype=np.float32)))
        yb = np.asarray(actions[selected[:, None] + np.arange(5)].reshape(len(selected), -1), dtype=np.float32)
        yield begin, end, xb, yb


def train_horizon_inverse(task):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax

    started = time.perf_counter()
    spec = TASKS[task]
    task_spec, context = _task_context(task)
    pair_info = read_json(spec["trk"] / "gates/pairs.json")
    ks = [int(k) for k in pair_info["used_H"]]
    pair_root = spec["trk"] / "pairs"
    states, actions = context["state"], context["actions"]
    train_by_k, val_by_k = {}, {}
    for k in ks:
        directory = pair_root / f"k_{k:03d}"
        train_by_k[k] = (mmap(directory / "train_rows.npy"), mmap(directory / "train_zbar.npy"))
        val_by_k[k] = (mmap(directory / "val_rows.npy"), mmap(directory / "val_zbar.npy"))
    model, template, input_dim = _horizon_model(task)
    optimizer = optax.adamw(learning_rate=1e-3, weight_decay=1e-4)

    @jax.jit
    def update(params, opt_state, xb, yb):
        loss, grad = jax.value_and_grad(
            lambda p: jnp.mean((model.apply({"params": p}, xb) - yb) ** 2))(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def val_loss(params, xb, yb):
        return jnp.mean((model.apply({"params": params}, xb) - yb) ** 2)

    @jax.jit
    def ensemble_apply(params_tuple, xb):
        return jnp.stack([model.apply({"params": p}, xb) for p in params_tuple])

    def training_input(rows, zbar, k, begin, end):
        selected = np.asarray(rows[begin:end], dtype=np.int64)
        return np.column_stack((np.asarray(states[selected], dtype=np.float32),
                                np.asarray(zbar[begin:end], dtype=np.float32),
                                np.full(len(selected), float(k) / float(spec["K_task"]), dtype=np.float32)))

    val_arrays = {}
    for k in ks:
        rows, zbar = val_by_k[k]
        chunks = []
        for begin in range(0, len(rows), 512):
            end = min(begin + 512, len(rows))
            xb = training_input(rows, zbar, k, begin, end)
            yb = np.asarray(actions[np.asarray(rows[begin:end], dtype=np.int64)[:, None] +
                                    np.arange(5)].reshape(end - begin, -1), dtype=np.float32)
            chunks.append((xb, yb))
        val_arrays[k] = chunks

    out_dir = spec["out"] / "inverse"
    out_dir.mkdir(parents=True, exist_ok=True)
    records, best_params_all = [], []
    for seed in range(5):
        params = model.init(jax.random.PRNGKey(seed),
                            jnp.zeros((1, input_dim), dtype=jnp.float32))["params"]
        opt_state = optimizer.init(params)
        rng = np.random.default_rng(seed)
        best, best_step, best_params, misses = np.inf, 0, params, 0
        executed = 0
        for executed in range(1, 50_001):
            counts = rng.multinomial(1024, np.full(len(ks), 1.0 / len(ks)))
            xb_parts, yb_parts = [], []
            for k, count in zip(ks, counts):
                if count <= 0:
                    continue
                rows, zbar = train_by_k[k]
                picks = rng.integers(0, len(rows), int(count))
                selected = np.asarray(rows[picks], dtype=np.int64)
                xb_parts.append(np.column_stack((np.asarray(states[selected], dtype=np.float32),
                                                  np.asarray(zbar[picks], dtype=np.float32),
                                                  np.full(len(selected), float(k) / float(spec["K_task"]),
                                                          dtype=np.float32))))
                yb_parts.append(np.asarray(actions[selected[:, None] + np.arange(5)]
                                           .reshape(len(selected), -1), dtype=np.float32))
            xb, yb = np.concatenate(xb_parts), np.concatenate(yb_parts)
            permutation = rng.permutation(len(xb))
            params, opt_state, train_value = update(params, opt_state,
                                                    jnp.asarray(xb[permutation]), jnp.asarray(yb[permutation]))
            if executed % 1000:
                continue
            by_k = {}
            for k in ks:
                weighted_loss, count = 0.0, 0
                for vx, vy in val_arrays[k]:
                    weighted_loss += float(val_loss(params, jnp.asarray(vx), jnp.asarray(vy))) * len(vx)
                    count += len(vx)
                by_k[str(k)] = weighted_loss / count
            value = float(np.mean(list(by_k.values())))
            if value < best:
                best, best_step, best_params, misses = value, executed, params, 0
            else:
                misses += 1
            print(f"{task} horizon-inverse seed={seed} step={executed} val={value:.8g}", flush=True)
            if misses >= 5:
                break
        path = out_dir / f"seed_{seed}.msgpack"
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(serial.to_bytes(jax.device_get(best_params)))
        temporary.replace(path)
        digest = sha(path)
        best_params_all.append(best_params)
        records.append({"seed": seed, "best_step": best_step, "executed_step": executed,
                        "best_val_mse": float(best), "sha256": digest})

    predictor = horizon_predictor_from(out_dir, task, clip=True)
    trk_predictor = trk.inverse_predictor_from(spec["trk"] / "inverse", task, clip=True)
    old_predictor = trk._old_predictor(task)
    callback = _horizon_input_builder(spec["K_task"])
    route_input_max, route_output_max = 0.0, 0.0
    val_errors = {}
    xroute_count = output_route_count = 0
    for k in ks:
        rows, zbar = val_by_k[k]
        new_pred, trk_pred, old_pred, targets = [], [], [], []
        for begin in range(0, len(rows), 512):
            end = min(begin + 512, len(rows))
            xb = training_input(rows, zbar, k, begin, end)
            source_rows = np.asarray(rows[begin:end], dtype=np.int64)
            zchunk = np.asarray(zbar[begin:end], dtype=np.float32)
            if xroute_count < 1000:
                take = min(len(xb), 1000 - xroute_count)
                ev_chunks = []
                for local in range(take):
                    detail = {"mode": "E", "d_step": float(k - 5)}
                    ev_chunks.append(callback(np.asarray(states[source_rows[local]], dtype=np.float32),
                                              zchunk[local], "planner", detail, None))
                evaluation_x = np.asarray(ev_chunks, dtype=np.float32)
                route_input_max = max(route_input_max,
                                      float(np.max(np.abs(xb[:take] - evaluation_x))) if take else 0.0)
                xroute_count += take
            direct = np.asarray(ensemble_apply(tuple(best_params_all), jnp.asarray(xb))).mean(axis=0)
            direct = np.clip(direct, -1.0, 1.0)
            routed = predictor(xb)
            if output_route_count < 1000:
                take = min(len(xb), 1000 - output_route_count)
                route_output_max = max(route_output_max,
                                       float(np.max(np.abs(direct[:take] - routed[:take]))) if take else 0.0)
                output_route_count += take
            trk_input = xb[:, :-1]
            new_pred.append(routed)
            trk_pred.append(trk_predictor(trk_input))
            old_pred.append(old_predictor(trk_input))
            targets.append(np.asarray(actions[source_rows[:, None] + np.arange(5)]
                                      .reshape(len(source_rows), -1), dtype=np.float32))
        y = np.concatenate(targets)
        val_errors[str(k)] = {"pairs": int(len(rows)),
                              "trh_horizon_conditioned": trk._prediction_error(np.concatenate(new_pred), y,
                                                                                spec["arms"]),
                              "trk_multihorizon_without_k": trk._prediction_error(np.concatenate(trk_pred), y,
                                                                                  spec["arms"]),
                              "original_k5": trk._prediction_error(np.concatenate(old_pred), y, spec["arms"])}

    # The selected route check is bounded to 1,000 rows across the validation horizons.
    input_check = {"pairs": int(xroute_count), "max_abs_difference": route_input_max, "limit": 1e-6,
                   "passed": route_input_max <= 1e-6}
    output_check = {"pairs": int(output_route_count), "max_abs_difference": route_output_max, "limit": 1e-5,
                    "passed": route_output_max <= 1e-5}
    sensitivity = {}
    rows5, z5 = val_by_k[5]
    count = min(1000, len(rows5))
    sample_rows = np.asarray(rows5[:count], dtype=np.int64)
    sample_z = np.asarray(z5[:count], dtype=np.float32)
    middle_k = snap_k(spec["K_task"] / 2.0, spec["K_task"])
    for k in sorted(set((5, middle_k, int(spec["K_task"])) )):
        kbar = float(k / spec["K_task"])
        inputs = np.column_stack((np.asarray(states[sample_rows], dtype=np.float32), sample_z,
                                  np.full(count, kbar, dtype=np.float32)))
        pred = predictor(inputs).reshape(count, 5, spec["arms"], 7)
        sensitivity[str(k)] = {"kbar": kbar,
                               "position_command_norm_mean_by_arm": np.linalg.norm(pred[..., :3], axis=-1)
                               .mean(axis=(0, 1)).tolist()}
    sensitivity_result = {"pairs": count, "values": sensitivity,
                          "decreases_with_larger_k_by_arm": [
                              bool(sensitivity[str(5)]["position_command_norm_mean_by_arm"][arm] >=
                                   sensitivity[str(spec["K_task"])]["position_command_norm_mean_by_arm"][arm])
                              for arm in range(spec["arms"])]}
    result = {"task": task, "models": records, "used_H": ks,
              "pair_counts": {str(k): {name: pair_info["k"][str(k)].get(name)
                                       for name in ("train_pairs", "val_pairs", "val_sample_pairs",
                                                    "train_goal_magnitudes", "val_goal_magnitudes")}
                              for k in ks},
              "input_dim": input_dim, "output_dim": spec["action_dim"] * 5,
              "batch_size": 1024, "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
              "val_loss": "unweighted mean of per-k MSE", "early_stop_patience": 5,
              "max_steps": 50000, "input_path_check": input_check,
              "evaluation_predictor_path_check": output_check,
              "val_action_error_by_k": val_errors,
              "k_sensitivity": sensitivity_result,
              "failed_checks": [name for name, check in (("input_path", input_check),
                                                         ("evaluation_predictor_path", output_check))
                                if not check["passed"]],
              "elapsed_seconds": time.perf_counter() - started,
              "devices": [str(device) for device in jax.devices()]}
    write_json(spec["out"] / "gates/inverse_training.json", result)
    return result


def _transport_workspace(task="transport_mh300"):
    import shutil
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as inverse_learning

    task_out = TASKS[task]["out"]
    task_out.mkdir(parents=True, exist_ok=True)
    graph_link = task_out / "graph"
    if graph_link.is_symlink():
        if graph_link.resolve() != (TASKS[task]["trk"] / "graph").resolve():
            raise RuntimeError(f"unexpected graph symlink target: {graph_link} -> {graph_link.resolve()}")
    elif graph_link.exists():
        raise RuntimeError(f"refusing to replace non-symlink graph path {graph_link}")
    else:
        graph_link.symlink_to(os.path.relpath(TASKS[task]["trk"] / "graph", task_out),
                              target_is_directory=True)
    constants = task_out / "constants.json"
    if not constants.exists():
        shutil.copyfile(TASKS[task]["trk"] / "constants.json", constants)
    transport.OUT = task_out
    data.OUT = task_out
    inverse_learning.OUT = task_out
    inverse_learning.data = data
    return transport, data, inverse_learning


def _can_eval(stage):
    import v21gf_can4_wb20 as can4

    task_out = TASKS["can_wb20"]["out"]
    trk_out = TASKS["can_wb20"]["trk"]
    task_out.mkdir(parents=True, exist_ok=True)
    for name, source in (("graph", CAN4 / "graph"), ("candidates", CAN4 / "candidates")):
        link = task_out / name
        if link.is_symlink():
            if link.resolve() != source.resolve():
                raise RuntimeError(f"unexpected Can {name} symlink target")
        elif link.exists():
            raise RuntimeError(f"refusing to replace non-symlink Can {name} path {link}")
        else:
            link.symlink_to(os.path.relpath(source, task_out), target_is_directory=True)
    constants = task_out / "constants.json"
    if not constants.exists():
        import shutil
        shutil.copyfile(CAN4 / "constants.json", constants)
    can4.OUT = task_out
    can4.WORKERS = int(os.environ.get("V21GF_TRH_W", "1"))
    runtime = can4.setup_runtime()
    runtime[2].WORKERS = can4.WORKERS
    predictor = horizon_predictor_from(task_out / "inverse", "can_wb20")
    ranges = read_json(trk_out / "gates/z_ranges.json")
    builder = _horizon_input_builder(TASKS["can_wb20"]["K_task"])
    started = time.perf_counter()
    output_dir = task_out / "eval" / stage
    result = can4.evaluate(0, "planner", None, stage, runtime,
                           output_dir=output_dir,
                           inverse_predictor_override=predictor,
                           inverse_z_ranges=ranges,
                           inverse_input_builder=builder)
    manifest_hashes = [row["sha256"] for row in
                       read_json(task_out / "gates/inverse_training.json")["models"]]
    inverse_matches = predictor.parameter_sha256 == manifest_hashes
    result.update({"stage": stage, "inverse_parameter_sha256": predictor.parameter_sha256,
                   "inverse_training_parameter_sha256": manifest_hashes,
                   "inverse_sha_matches_training_manifest": inverse_matches,
                   "elapsed_seconds": time.perf_counter() - started,
                   "output_dir": str(output_dir)})
    if not inverse_matches:
        result.setdefault("failed_checks", []).append("inverse_parameter_sha256")
    return result


def _weighted_quantiles(values, weights, quantiles=(10, 50, 90)):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(keep):
        return [None] * len(quantiles)
    values, weights = values[keep], weights[keep]
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights, dtype=np.float64)
    targets = np.asarray(quantiles, dtype=np.float64) / 100.0 * cumulative[-1]
    return values[np.minimum(np.searchsorted(cumulative, targets, side="left"), len(values)-1)].tolist()


def relabel_transport_with_horizon():
    """Run the frozen trk relabel recipe into trh, add candidate-specific kbar."""
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as labeler

    task_out = TASKS["transport_mh300"]["out"]
    transport, data, _ = _transport_workspace()
    labeler.OUT = task_out
    labeler.data = data
    transport.OUT = task_out
    data.OUT = task_out
    relabeled = labeler.relabel(0)
    new_dir = task_out / "labels"
    old_dir = TRANSPORT_OUT / "labels"
    old_rows = int(read_json(old_dir / "summary.json")["rows"])
    new_rows = int(read_json(new_dir / "summary.json")["rows"])
    comparisons = {}
    same = old_rows == new_rows
    for name in ("indices.npy", "weights.npy", "goals.npy"):
        new_path, old_path = new_dir / name, old_dir / name
        if not new_path.is_file() or not old_path.is_file():
            comparisons[name] = {"missing": True, "equal": False}
            same = False
            continue
        a, b = mmap(new_path), mmap(old_path)
        equal = a.ndim == b.ndim and a.shape[1:] == b.shape[1:]
        max_abs = 0.0
        mismatch_count = 0
        if equal:
            compare_rows = min(new_rows, old_rows)
            for lo in range(0, compare_rows, 8192):
                aa, bb = np.asarray(a[lo:lo+8192]), np.asarray(b[lo:lo+8192])
                if np.issubdtype(aa.dtype, np.floating):
                    diff = np.abs(aa.astype(np.float64) - bb.astype(np.float64))
                    local = float(np.nanmax(diff)) if diff.size else 0.0
                    max_abs = max(max_abs, local)
                    mismatch_count += int(np.count_nonzero(diff != 0))
                else:
                    mismatch_count += int(np.count_nonzero(aa != bb))
            equal = mismatch_count == 0
        comparisons[name] = {"equal": bool(equal), "max_abs_difference": max_abs,
                             "mismatch_values": mismatch_count,
                             "shape_new": [new_rows, *a.shape[1:]],
                             "shape_trk": [old_rows, *b.shape[1:]]}
        same &= bool(equal)

    fallback = not same
    if fallback:
        import shutil
        for name in ("states.npy", "indices.npy", "weights.npy", "goals.npy", "source_ids.npy", "summary.json"):
            source = old_dir / name
            if source.is_file():
                shutil.copyfile(source, new_dir / name)
        new_rows = old_rows

    states = mmap(new_dir / "states.npy")
    indices = mmap(new_dir / "indices.npy")
    weights = mmap(new_dir / "weights.npy")
    goals_path = new_dir / "goals.npy"
    goals16 = mmap(goals_path)
    constants = read_json(task_out / "constants.json")
    table = transport.table_for(0)
    kappa = float(constants["kappa_T"])
    kbars_path = new_dir / "candidate_kbar.npy"
    kbars = np.lib.format.open_memmap(kbars_path, mode="w+", dtype="float32", shape=(new_rows, 16))
    total_queries = 0
    for lo in range(0, new_rows, 256):
        hi = min(lo + 256, new_rows)
        normalized_state = np.asarray(states[lo:hi], dtype=np.float32)
        raw_state = (normalized_state[:, :85].astype(np.float64) *
                     np.asarray(constants["sigma_s"][:85], dtype=np.float64) +
                     np.asarray(constants["mu_s"][:85], dtype=np.float64))
        query = ((raw_state - np.asarray(constants["mu_T"], dtype=np.float64)) /
                 np.asarray(constants["sigma_T"], dtype=np.float64)).astype(np.float32)
        saved = np.asarray(indices[lo:hi], dtype=np.int64)
        valid_saved = saved >= 0
        candidate_positions = np.searchsorted(table.cand_index, np.maximum(saved, 0))
        candidate_positions = np.minimum(candidate_positions, len(table.cand_index)-1)
        candidate_positions = np.where(table.cand_index[candidate_positions] == saved,
                                       candidate_positions, -1)
        valid_saved &= candidate_positions >= 0
        safe_positions = np.maximum(candidate_positions, 0)
        exact_distances = np.linalg.norm(
            query.astype(np.float64)[:, None, :] -
            table.cand_onew[safe_positions].astype(np.float64), axis=2)
        raw_k = 5.0 + kappa * exact_distances
        snapped = np.empty(raw_k.shape, dtype=np.float32)
        for i in range(raw_k.shape[0]):
            for j in range(raw_k.shape[1]):
                snapped[i, j] = (snap_k(raw_k[i, j], 50) / 50.0
                                 if valid_saved[i, j] else 1.0)
        kbars[lo:hi] = snapped
        total_queries += len(query)
    kbars.flush()
    new_goals_path = new_dir / "goals17.npy"
    goals17 = np.lib.format.open_memmap(new_goals_path, mode="w+", dtype="float32",
                                       shape=(new_rows, 16, 17))
    for lo in range(0, new_rows, 8192):
        hi = min(lo + 8192, new_rows)
        goals17[lo:hi, :, :16] = goals16[lo:hi]
        goals17[lo:hi, :, 16] = kbars[lo:hi]
    goals17.flush()
    del goals17, goals16, states, indices, weights
    os.replace(new_goals_path, goals_path)
    distribution = _weighted_quantiles(kbars, mmap(new_dir / "weights.npy")[:new_rows])
    result = {"relabel": relabeled, "source_label_rows": new_rows,
              "label_recalculation_matches_trk": bool(same), "fallback_to_trk_arrays": fallback,
              "comparisons": comparisons,
              "candidate_queries": total_queries,
              "failed_checks": ["label_recalculation_differs_from_trk"] if not same else [],
              "kbar_weighted_p10_p50_p90": distribution,
              "kbar_sha256": sha(kbars_path), "goals17_sha256": sha(goals_path)}
    write_json(task_out / "gates/flow_horizon_labels.json", result)
    return result


def train_horizon_flow():
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr
    import v21gf_learning as learning
    import v21gf_transport_data as data

    task_out = TASKS["transport_mh300"]["out"]
    _transport_workspace()
    data.GOAL_DIM = 17
    learning.data = data
    label_dir = task_out / "labels"
    rows = int(read_json(label_dir / "summary.json")["rows"])
    states = data.array(label_dir, "states")[:rows]
    weights = data.array(label_dir, "weights")[:rows]
    goals = data.array(label_dir, "goals")[:rows]
    if goals.shape != (rows, 16, 17):
        raise ValueError(f"expected horizon labels [N,16,17], got {goals.shape}")

    model, params = learning.flow_model()
    optimizer = optax.scale_by_adam()
    ema = params
    opt_state = optimizer.init(params)
    key = jax.random.PRNGKey(0)

    @jax.jit
    def update(params, ema, opt_state, key, step, x, z):
        key, kt, ke = jax.random.split(key, 3)
        t = DQCAgent.sample_adaln_flow_times(kt, learning.FLOW_BATCH)
        noise = jax.random.normal(ke, z.shape)
        mixed = (1.0 - t) * noise + t * z

        def objective(p):
            prediction = model.apply({"params": p}, x, actions=mixed, times=t)
            return jnp.mean((prediction - (z - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(step, total_steps=100_000)
        params = optax.apply_updates(params, jax.tree.map(lambda u: -lr * u, updates))
        decay = DQCAgent.ema_decay(step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(0)
    checkpoints = {}
    out_dir = task_out / "flow"
    out_dir.mkdir(parents=True, exist_ok=True)
    for step in range(100_000):
        idx = rng.integers(0, rows, learning.FLOW_BATCH)
        cdf = np.cumsum(weights[idx], axis=1, dtype=np.float64)
        u = rng.random(learning.FLOW_BATCH)[:, None] * cdf[:, -1:]
        chosen = np.count_nonzero(cdf <= u, axis=1)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(step), states[idx], goals[idx, chosen])
        completed = step + 1
        if completed % 5000 == 0:
            print(f"Transport horizon flow step={completed}/100000 mse={float(loss):.8g}", flush=True)
        if completed % 25_000 == 0:
            path = out_dir / f"ema_{completed}.msgpack"
            checkpoints[str(completed)] = learning.save_params(path, ema)
    learning.save_params(out_dir / "training_state.msgpack", (params, ema, opt_state, key))

    # Record the weighted training label kbar distribution with bounded memory.
    label_kbar = data.array(task_out / "labels", "candidate_kbar")
    label_weights = data.array(task_out / "labels", "weights")[:rows]
    values, value_weights = [], []
    for lo in range(0, rows, 8192):
        values.append(np.asarray(label_kbar[lo:lo+8192]).reshape(-1))
        value_weights.append(np.asarray(label_weights[lo:lo+8192]).reshape(-1))
    distribution = _weighted_quantiles(np.concatenate(values), np.concatenate(value_weights))
    result = {"steps": 100000, "rows": rows, "output_dim": 17,
              "checkpoints": checkpoints,
              "checkpoint_sha256": {step: sha(out_dir / f"ema_{step}.msgpack") for step in checkpoints},
              "kbar_training_weighted_p10_p50_p90": distribution,
              "devices": [str(device) for device in jax.devices()]}
    write_json(task_out / "gates/flow_horizon_training.json", result)
    return result


def _active_devices():
    try:
        import jax
        return [str(device) for device in jax.devices()]
    except Exception as exc:
        return [f"unavailable: {type(exc).__name__}: {exc}"]


def _stage_dispatch(stage):
    if stage == "S0":
        return input_gate()
    if stage.startswith("A_"):
        step = int(stage.split("_", 1)[1])
        return _transport_eval(stage, flow_step=step, horizon_inverse=False)
    if stage == "S1":
        return train_horizon_inverse("transport_mh300")
    if stage == "S2":
        return train_horizon_inverse("can_wb20")
    if stage == "B_TP":
        return _transport_eval(stage, horizon_inverse=True)
    if stage == "B_CP":
        return _can_eval(stage)
    if stage == "S3":
        labels = relabel_transport_with_horizon()
        flow = train_horizon_flow()
        return {"labels": labels, "flow": flow,
                "failed_checks": labels.get("failed_checks", [])}
    if stage.startswith("B_TF_"):
        step = int(stage.rsplit("_", 1)[1])
        import v21gf_learning as learning
        import v21gf_transport_data as data
        transport, data, _ = _transport_workspace()
        data.GOAL_DIM = 17
        learning.data = data
        flow_predict = learning.flow_predictor(0, step, 1)
        result = _transport_eval(stage, flow_step=step, horizon_inverse=True,
                                 flow_predictor_override=flow_predict)
        return result
    if stage == "report":
        return render_report()
    raise ValueError(f"unknown stage {stage}")


def _transport_eval(stage, *, flow_step=None, horizon_inverse=False,
                    flow_predictor_override=None):
    import v21gf_learning as learning
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as inverse_learning
    import v21gf_transport_online as online

    task_out = TASKS["transport_mh300"]["out"]
    transport, data, inverse_learning = _transport_workspace()
    workers = int(os.environ.get("V21GF_TRH_W", "1"))
    transport.WORKERS = workers
    online.WORKERS = workers
    online.OUT = task_out
    z_ranges = read_json(TRANSPORT_OUT / "gates/z_ranges.json")

    if flow_step is not None:
        if flow_predictor_override is None:
            # The original flow is loaded from the read-only trk tree; the
            # evaluation graph and constants stay redirected to trh.
            data.OUT = TRANSPORT_OUT
            learning.data = data
            flow_predict = learning.flow_predictor(0, int(flow_step), 1)
            flow_digest = sha(TRANSPORT_OUT / f"flow/ema_{flow_step}.msgpack")
        else:
            flow_predict = flow_predictor_override
            flow_digest = sha(task_out / f"flow/ema_{flow_step}.msgpack")
        data.OUT = task_out
        transport.OUT = task_out
        inverse_learning.OUT = task_out
        if horizon_inverse:
            inverse = horizon_predictor_from(task_out / "inverse", "transport_mh300")
            builder = _horizon_input_builder(TASKS["transport_mh300"]["K_task"])
            parser = _flow_output_parser if flow_predictor_override is not None else None
            inverse_digests = inverse.parameter_sha256
        else:
            inverse = trk._old_predictor("transport_mh300")
            data.OUT = task_out
            transport.OUT = task_out
            inverse_learning.OUT = task_out
            learning.data = data
            builder = _legacy_input_builder
            parser = None
            inverse_digests = [sha(TR2 / f"inverse/seed_{seed}.msgpack") for seed in range(5)]
        mode = "flow"
    else:
        flow_predict = None
        flow_digest = None
        if horizon_inverse:
            inverse = horizon_predictor_from(task_out / "inverse", "transport_mh300")
            builder = _horizon_input_builder(TASKS["transport_mh300"]["K_task"])
            inverse_digests = inverse.parameter_sha256
        else:
            inverse = trk._old_predictor("transport_mh300")
            data.OUT = task_out
            transport.OUT = task_out
            inverse_learning.OUT = task_out
            learning.data = data
            builder = _legacy_input_builder
            inverse_digests = [sha(TR2 / f"inverse/seed_{seed}.msgpack") for seed in range(5)]
        parser = None
        mode = "planner"

    # _old_predictor deliberately loads the legacy tr2 model and changes its
    # module globals; restore the new, read-only graph workspace afterwards.
    transport.OUT = task_out
    data.OUT = task_out
    inverse_learning.OUT = task_out
    learning.data = data
    predictor_hashes = ([sha(TR2 / f"inverse/seed_{seed}.msgpack") for seed in range(5)]
                        if not horizon_inverse else inverse_digests)
    inverse_training_hashes = None
    inverse_hash_matches_training = None
    if horizon_inverse:
        training_manifest = read_json(task_out / "gates/inverse_training.json")
        inverse_training_hashes = [row["sha256"] for row in training_manifest["models"]]
        inverse_hash_matches_training = predictor_hashes == inverse_training_hashes
    started = time.perf_counter()
    output_dir = task_out / "eval" / stage
    result = online.eval_policy(
        0, mode, flow_step, output_dir=output_dir,
        inverse_predictor_override=inverse,
        flow_predictor_override=flow_predict,
        inverse_z_ranges=z_ranges,
        inverse_input_builder=builder,
        flow_output_parser=parser)
    result.update({"stage": stage, "checkpoint_step": flow_step,
                   "inverse_parameter_sha256": predictor_hashes,
                   "inverse_training_parameter_sha256": inverse_training_hashes,
                   "inverse_sha_matches_training_manifest": inverse_hash_matches_training,
                   "flow_parameter_sha256": flow_digest,
                   "elapsed_seconds": time.perf_counter() - started,
                   "devices": _active_devices(), "output_dir": str(output_dir)})
    if flow_step is not None:
        if flow_predictor_override is None:
            expected = FLOW_SHA[int(flow_step)]
        else:
            flow_manifest = read_json(task_out / "gates/flow_horizon_training.json")
            expected = flow_manifest["checkpoint_sha256"][str(flow_step)]
        result["flow_expected_sha256"] = expected
        result["flow_sha_matches_input"] = flow_digest == expected
        if flow_digest != expected:
            result.setdefault("failed_checks", []).append("flow_parameter_sha256")
    if inverse_hash_matches_training is False:
        result.setdefault("failed_checks", []).append("inverse_parameter_sha256")
    return result


def _resource_record(stage, payload, wall_seconds, pss_peak, rss_peak, exit_code):
    is_rollout = stage.startswith(("A_", "B_"))
    episodes = int(payload.get("episodes", 0)) if isinstance(payload, dict) else 0
    if stage == "S3" and isinstance(payload, dict):
        episodes = 0
    return {"stage": stage,
            "MemoryMax_bytes": int(os.environ.get("V21GF_TRH_MEMORY_MAX", "0")),
            "W": int(os.environ.get("V21GF_TRH_W", "1")),
            "wall_seconds": float(wall_seconds),
            "episodes": episodes,
            "episodes_per_second": episodes / wall_seconds if is_rollout and wall_seconds > 0 else None,
            "max_process_tree_PSS_bytes": int(pss_peak[0]),
            "max_process_tree_RSS_bytes": int(rss_peak[0]),
            "exit_code": int(exit_code),
            "GPU_requested": os.environ.get("V21GF_TRH_GPU", "0") == "1",
            "nvidia_smi_path": os.environ.get("V21GF_TRH_NVIDIA_SMI_PATH"),
            "nvidia_smi_exit_code": (int(os.environ["V21GF_TRH_NVIDIA_SMI_RC"])
                                      if os.environ.get("V21GF_TRH_NVIDIA_SMI_RC", "").isdigit() else None),
            "GPU_devices": payload.get("devices", []) if isinstance(payload, dict) else [],
            "result": payload}


class _TreeMemoryWatch:
    def __init__(self, stage, max_bytes):
        self.stage = stage
        self.max_bytes = int(max_bytes)
        self.threshold = int(self.max_bytes * 0.8)
        self.peak_pss = [0]
        self.peak_rss = [0]
        self.stop = __import__("threading").Event()
        self.abort_file = LOGS / f"{stage}.memory_abort.json"
        self.thread = None
        self.abort = [False]

    def start(self):
        import psutil
        import threading

        if not self.max_bytes:
            return
        root_pid = os.getpid()

        def inspect():
            try:
                root = psutil.Process(root_pid)
                processes = [root, *root.children(recursive=True)]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                processes = []
            pss = rss = 0
            for proc in processes:
                try:
                    mem = proc.memory_full_info()
                    pss += int(getattr(mem, "pss", mem.rss))
                    rss += int(mem.rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue
            self.peak_pss[0] = max(self.peak_pss[0], pss)
            self.peak_rss[0] = max(self.peak_rss[0], rss)
            if pss > self.threshold and not self.abort[0]:
                self.abort[0] = True
                write_json(self.abort_file, {"stage": self.stage, "threshold_bytes": self.threshold,
                                             "observed_process_tree_PSS_bytes": pss,
                                             "observed_process_tree_RSS_bytes": rss,
                                             "time_unix": time.time(), "action": "SIGUSR1"})
                os.kill(root_pid, __import__("signal").SIGUSR1)

        def loop():
            while not self.stop.is_set():
                inspect()
                self.stop.wait(1.0)
            inspect()

        self.thread = threading.Thread(target=loop, name="v21gf-trh-pss-watch", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        return self.peak_pss, self.peak_rss, self.abort[0]


def run_stage(stage):
    import signal
    import traceback

    LOGS.mkdir(parents=True, exist_ok=True)
    memory_max = int(os.environ.get("V21GF_TRH_MEMORY_MAX", "0"))
    watcher = _TreeMemoryWatch(stage, memory_max)
    signal.signal(signal.SIGUSR1, lambda _sig, _frame: (_ for _ in ()).throw(
        MemoryError(f"process-tree PSS exceeded {watcher.threshold} bytes")))
    watcher.start()
    started = time.perf_counter()
    payload, error, code = None, None, 0
    try:
        payload = _stage_dispatch(stage)
    except BaseException as exc:
        code = 1
        error = {"type": type(exc).__name__, "message": str(exc),
                 "traceback": traceback.format_exc()}
        print(json.dumps({"stage": stage, "failed": error}, sort_keys=True), flush=True)
    finally:
        wall = time.perf_counter() - started
        pss_peak, rss_peak, exceeded = watcher.close()
        if exceeded:
            code = 1
            error = error or {"type": "MemoryLimitExceeded", "message": "PSS threshold exceeded"}
        record = _resource_record(stage, payload or {}, wall, pss_peak, rss_peak, code)
        record["failed_checks"] = (payload or {}).get("failed_checks", []) if isinstance(payload, dict) else []
        if error:
            record["error"] = error
        if exceeded:
            record["memory_abort_record"] = str(watcher.abort_file)
        write_json(LOGS / f"{stage}.result.json", record)
        if stage == "report" and code == 0:
            record["result"] = render_report()
            write_json(LOGS / f"{stage}.result.json", record)
    return code


def record_failed_stage(stage, exit_code):
    path = LOGS / f"{stage}.result.json"
    if path.is_file():
        existing = read_json(path)
        if int(existing.get("exit_code", 1)) != 0:
            existing["exit_code"] = int(exit_code)
            write_json(path, existing)
            return
    abort = LOGS / f"{stage}.memory_abort.json"
    memory = read_json(abort) if abort.is_file() else {}
    record = {"stage": stage,
              "MemoryMax_bytes": int(os.environ.get("V21GF_TRH_MEMORY_MAX", "0")),
              "W": int(os.environ.get("V21GF_TRH_W", "1")), "wall_seconds": None,
              "episodes": 0, "episodes_per_second": None,
              "max_process_tree_PSS_bytes": memory.get("observed_process_tree_PSS_bytes"),
              "max_process_tree_RSS_bytes": memory.get("observed_process_tree_RSS_bytes"),
              "exit_code": int(exit_code), "GPU_requested": os.environ.get("V21GF_TRH_GPU") == "1",
              "failed_checks": ["stage_process_exit"], "error": {"exit_code": int(exit_code)}}
    write_json(path, record)


def _stage_record(stage):
    path = LOGS / f"{stage}.result.json"
    return read_json(path) if path.is_file() else None


def _stage_payload(stage):
    record = _stage_record(stage)
    return record.get("result", {}) if record else {}


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.8g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (list, tuple)):
        return " / ".join(_fmt(item) for item in value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(lines, header, rows):
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        lines.append("| " + " | ".join(_fmt(item) for item in row) + " |")


def _summary_files(stage, payload):
    output = payload.get("output_dir") if isinstance(payload, dict) else None
    if output:
        path = Path(output) / "summary.json"
        if path.is_file():
            return path, read_json(path)
    return None, None


def _input_change_summary():
    start_path = LOGS / "source_hashes_start.json"
    start_data = read_json(start_path).get("files", {}) if start_path.is_file() else {}
    end_data = _hash_inputs()
    start_files = {key: value.get("sha256") for key, value in start_data.items()}
    end_files = {key: value.get("sha256") for key, value in end_data.get("files", {}).items()}
    keys = sorted(set(start_files) | set(end_files))
    changes = [{"key": key, "start": start_files.get(key), "end": end_files.get(key)}
               for key in keys if start_files.get(key) != end_files.get(key)]
    missing_at_end = end_data.get("missing", [])
    snapshot = {"start": start_data, "end": end_data, "changes": changes,
                "input_changed": bool(changes or missing_at_end)}
    write_json(LOGS / "source_hashes_end.json", end_data)
    write_json(LOGS / "input_changes.json", snapshot)
    return snapshot


def _decision_rows(stage, payload, *, task):
    directory = payload.get("output_dir") if isinstance(payload, dict) else None
    if not directory:
        return []
    episode_path = Path(directory) / "episodes.jsonl"
    if not episode_path.is_file():
        return []
    episodes = [json.loads(line) for line in episode_path.read_text().splitlines() if line.strip()]
    return episodes


def _decision_metrics(episodes, *, task, category, frame_bucket):
    selected = []
    for episode in episodes:
        if category == "success" and not bool(episode.get("success")):
            continue
        if category == "failure" and bool(episode.get("success")):
            continue
        for decision in episode.get("decisions", []):
            frame = int(decision.get("frame", 0))
            if task == "transport_mh300":
                bucket = ("0-199" if frame < 200 else "200-399" if frame < 400 else
                          "400-599" if frame < 600 else "600+")
                if frame_bucket != "all" and bucket != frame_bucket:
                    continue
            elif frame_bucket != "all":
                continue
            selected.append(decision)
    if not selected:
        return {"decisions": 0, "modes": {}, "d_step_p10_p50_p90": None,
                "k_input_p10_p50_p90": None, "zbar_outside_by_arm": None,
                "zbar_outside_new_fraction": None, "zbar_outside_old_fraction": None,
                "flow_kbar_output_x_K_task_p10_p50_p90": None,
                "saturation_mean_by_arm": None, "gripper_sign_change_rate_by_arm": None}
    modes = {}
    for decision in selected:
        mode = decision.get("mode") or decision.get("rollout_mode") or "flow"
        modes[mode] = modes.get(mode, 0) + 1
    d_step = [float(item["d_step"]) for item in selected if item.get("d_step") is not None]
    k_input = [float(item["k_input"]) for item in selected if item.get("k_input") is not None]
    flow_k = [float(item["flow_kbar_output"]) * float(TASKS[task]["K_task"])
              for item in selected if item.get("flow_kbar_output") is not None]
    arms = 2 if task == "transport_mh300" else 1
    outside_counts, outside_denoms = np.zeros(arms), np.zeros(arms)
    outside_total = {"new": [], "old": []}
    saturation_values = [[] for _ in range(arms)]
    sign_values = [[] for _ in range(arms)]
    for decision in selected:
        outside = decision.get("zbar_outside_new_by_arm")
        if outside is None:
            outside = decision.get("zbar_outside_old_by_arm")
        if outside is not None:
            for arm in range(min(arms, len(outside))):
                outside_denoms[arm] += 1
                outside_counts[arm] += int(bool(outside[arm]))
        for label in ("new", "old"):
            key = f"zbar_outside_{label}"
            if key in decision:
                outside_total[label].append(float(bool(decision[key])))
        saturation = decision.get("g_theta_saturation_by_arm")
        if saturation is not None:
            for arm in range(min(arms, len(saturation))):
                saturation_values[arm].append(float(saturation[arm]))
        sign_change = decision.get("previous_decision_gripper_sign_changed_by_arm")
        if sign_change is not None:
            for arm in range(min(arms, len(sign_change))):
                if sign_change[arm] is not None:
                    sign_values[arm].append(float(bool(sign_change[arm])))
    return {"decisions": len(selected), "modes": modes,
            "d_step_p10_p50_p90": np.percentile(d_step, [10, 50, 90]).tolist() if d_step else None,
            "k_input_p10_p50_p90": np.percentile(k_input, [10, 50, 90]).tolist() if k_input else None,
            "zbar_outside_by_arm": [(outside_counts[i] / outside_denoms[i]
                                      if outside_denoms[i] else None) for i in range(arms)],
            "zbar_outside_new_fraction": (float(np.mean(outside_total["new"]))
                                           if outside_total["new"] else None),
            "zbar_outside_old_fraction": (float(np.mean(outside_total["old"]))
                                           if outside_total["old"] else None),
            "flow_kbar_output_x_K_task_p10_p50_p90": (np.percentile(flow_k, [10, 50, 90]).tolist()
                                                      if flow_k else None),
            "saturation_mean_by_arm": [float(np.mean(values)) if values else None
                                        for values in saturation_values],
            "gripper_sign_change_rate_by_arm": [float(np.mean(values)) if values else None
                                                 for values in sign_values]}


def render_report():
    from datetime import datetime

    OUT.mkdir(parents=True, exist_ok=True)
    input_changes = _input_change_summary()
    rollout_stages = [*(f"A_{step}" for step in FLOW_SHA), "B_TP", "B_CP",
                      *(f"B_TF_{step}" for step in FLOW_SHA)]
    for stage in rollout_stages:
        record = _stage_record(stage)
        if record is None:
            continue
        record["input_changed_during_experiment"] = input_changes["input_changed"]
        write_json(LOGS / f"{stage}.result.json", record)
        payload = record.get("result", {})
        summary_path, summary = _summary_files(stage, payload)
        if summary_path is not None:
            summary["input_changed_during_experiment"] = input_changes["input_changed"]
            write_json(summary_path, summary)

    s0 = _stage_payload("S0")
    s1 = _stage_payload("S1")
    s2 = _stage_payload("S2")
    s3 = _stage_payload("S3")
    lines = ["# Graph Critic v2.1gf-trh — horizon-conditioned inverse and flow"]
    lines.extend(("", f"Generated: {datetime.now().astimezone().isoformat()}", "",
                  "## 1. Input hashes and run metadata", "",
                  f"- Branch: `{s0.get('branch', '—')}`; HEAD: `{s0.get('head', '—')}`.",
                  f"- S0 input SHA check: `{s0.get('input_hashes', {}).get('passed', False)}`.",
                  f"- End input SHA check: `{input_changes.get('input_changed', False) is False}`.",
                  f"- Input changed: `{input_changes.get('input_changed', False)}`; changed entries: {len(input_changes.get('changes', []))}; missing at end: {len(input_changes.get('end', {}).get('missing', []))}.",
                  f"- Sleep inhibition command: `systemd-inhibit --what=sleep:idle --who=graphcritic --why=v2.1gf-trh --mode=block bash experiments/v21gf_trh_run_all.sh`.",
                  f"- snap_k: `{s0.get('checks', {}).get('snap_k', {})}`; default planner first-200 comparison: `{s0.get('checks', {}).get('default_planner', {})}`.",
                  f"- K_task: `{s0.get('K_task', {})}`; perturbation scale: `{s0.get('perturbation', {})}`.",
                  f"- nvidia-smi files: `{[path.name for path in sorted(LOGS.glob('*.nvidia-smi.txt'))]}`.",
                  "- Input SHA manifest files: `logs/source_hashes_start.json`, `logs/source_hashes_end.json`, `logs/input_changes.json`."))
    hash_start = input_changes.get("start", {})
    hash_end = input_changes.get("end", {}).get("files", {})
    lines.extend(("", "### Input paths and SHA256 (start / end)", ""))
    hash_rows = []
    for key in sorted(set(hash_start) | set(hash_end)):
        start_info = hash_start.get(key, {})
        end_info = hash_end.get(key, {})
        hash_rows.append((key, start_info.get("path"), start_info.get("sha256"),
                          end_info.get("path"), end_info.get("sha256")))
    _md_table(lines, ("Input", "Start path", "Start SHA256", "End path", "End SHA256"), hash_rows)

    lines.extend(("", "## 2. Rollout results", ""))
    result_rows = []
    names = [(f"A-F + tr2 gθ {step//1000}k", f"A_{step}") for step in FLOW_SHA]
    names += [("B-TP", "B_TP"), ("B-CP", "B_CP")]
    names += [(f"B-TF + trh gθ {step//1000}k", f"B_TF_{step}") for step in FLOW_SHA]
    for label, stage in names:
        payload = _stage_payload(stage)
        result_rows.append((label, payload.get("success_rate"), payload.get("success_length_p50"),
                            payload.get("successes"), payload.get("episodes"),
                            _stage_record(stage).get("input_changed_during_experiment")
                            if _stage_record(stage) else None))
    result_rows.extend((
        ("Transport tr2 original gθ P", 0.28, 326, 14, 50, "reference"),
        ("Transport tr2 original flow 100k", 0.12, 396, 6, 50, "reference"),
        ("Transport trk multi-horizon gθ P", 0.24, 601, 12, 50, "reference"),
        ("Transport trk original flow", 0.0, None, 0, 50, "reference"),
        ("Transport trk new flow 25k", 0.06, None, 3, 50, "reference"),
        ("Transport trk new flow 50k", 0.0, None, 0, 50, "reference"),
        ("Transport trk new flow 75k", 0.04, None, 2, 50, "reference"),
        ("Transport trk new flow 100k", 0.02, None, 1, 50, "reference"),
        ("Transport trq projection P", 0.32, 331, 16, 50, "reference"),
        ("Transport trq projection flow", 0.30, 422, 15, 50, "reference"),
        ("Transport BC", 0.436, 594.9, None, None, "reference"),
        ("Transport GSR", 0.42, 463.2, None, None, "reference"),
        ("Transport graph selection N=32", 0.40, 397.6, None, None, "reference"),
        ("Can WB20 can4 P", 0.94, 104, 47, 50, "reference"),
        ("Can WB20 trk P", 1.0, 175.5, 50, 50, "reference"),
        ("Can WB20 trq projection", 0.80, 107, 40, 50, "reference")))
    _md_table(lines, ("Condition", "Success rate", "Successful length p50", "Successes", "Episodes", "Input changed"), result_rows)

    lines.extend(("", "## 3. Horizon-conditioned inverse training", ""))
    pair_rows = []
    model_rows = []
    for task, result in (("Transport MH300", s1), ("Can WB20", s2)):
        if not result:
            continue
        for k, count in result.get("pair_counts", {}).items():
            pair_rows.append((task, k, count.get("train_pairs"), count.get("val_pairs"),
                              count.get("val_sample_pairs"), count.get("train_goal_magnitudes"),
                              count.get("val_goal_magnitudes")))
        for model in result.get("models", []):
            model_rows.append((task, model.get("seed"), model.get("best_step"),
                               model.get("executed_step"), model.get("best_val_mse"),
                               model.get("sha256")))
    lines.extend(("### Pair counts and goal magnitudes", ""))
    _md_table(lines, ("Task", "k", "Train pairs", "Val pairs", "Val sample pairs",
                      "Train position/rotation p50/p90 by arm", "Val position/rotation p50/p90 by arm"),
              pair_rows)
    lines.extend(("", "### Ensemble training", ""))
    _md_table(lines, ("Task", "Seed", "Best step", "Executed steps", "Best val MSE", "SHA256"),
              model_rows)
    error_rows = []
    for task, result in (("Transport MH300", s1), ("Can WB20", s2)):
        if not result:
            continue
        for k, by_model in result.get("val_action_error_by_k", {}).items():
            for model_name, arms in by_model.items():
                if not isinstance(arms, dict):
                    continue
                for arm, values in arms.items():
                    error_rows.append((task, k, arm, model_name,
                                       values.get("position_command_p50_p90"),
                                       values.get("rotation_command_p50_p90"),
                                       values.get("gripper_command_p50_p90")))
    _md_table(lines, ("Task", "k", "Arm", "Model", "Position p50/p90", "Rotation p50/p90", "Gripper p50/p90"), error_rows)
    sensitivity_rows = []
    for task, result in (("Transport MH300", s1), ("Can WB20", s2)):
        sensitivity = result.get("k_sensitivity", {}) if result else {}
        for k, value in sensitivity.get("values", {}).items():
            for arm, magnitude in enumerate(value.get("position_command_norm_mean_by_arm", [])):
                sensitivity_rows.append((task, k, arm, magnitude,
                                         sensitivity.get("decreases_with_larger_k_by_arm", [])[arm]))
    lines.extend(("", "### k sensitivity", ""))
    _md_table(lines, ("Task", "k", "Arm", "Mean position command norm", "5 ≥ K_task"), sensitivity_rows)
    path_rows = []
    for task, result in (("Transport MH300", s1), ("Can WB20", s2)):
        if result:
            path_rows.append((task, result.get("input_path_check"), result.get("evaluation_predictor_path_check"),
                              [model.get("best_step") for model in result.get("models", [])],
                              [model.get("best_val_mse") for model in result.get("models", [])]))
    _md_table(lines, ("Task", "Input path max / pass", "Predictor path max / pass", "Best steps", "Best val MSE"), path_rows)

    lines.extend(("", "## 4. Flow horizon-label path", ""))
    labels = s3.get("labels", {}) if s3 else {}
    flow_train = s3.get("flow", {}) if s3 else {}
    lines.append(f"- Label recalculation equals trk indices/weights/goals: `{labels.get('label_recalculation_matches_trk')}`; fallback arrays: `{labels.get('fallback_to_trk_arrays')}`; candidate kbar SHA256: `{labels.get('kbar_sha256')}`.")
    lines.append(f"- Weighted training kbar p10 / p50 / p90: `{flow_train.get('kbar_training_weighted_p10_p50_p90', labels.get('kbar_weighted_p10_p50_p90'))}`.")
    lines.append(f"- Flow output SHA256: `{flow_train.get('checkpoint_sha256', {})}`.")
    lines.append(f"- Label check failures: `{labels.get('failed_checks', [])}`.")

    lines.extend(("", "## 5. Decision diagnostics", ""))
    metric_rows = []
    stage_task = {stage: "transport_mh300" for _, stage in names if stage != "B_CP"}
    stage_task["B_CP"] = "can_wb20"
    for label, stage in names:
        payload = _stage_payload(stage)
        episodes = _decision_rows(stage, payload, task=stage_task[stage])
        buckets = ("all", "0-199", "200-399", "400-599", "600+") if stage_task[stage] == "transport_mh300" else ("all",)
        for category in ("all", "success", "failure"):
            for bucket in buckets:
                metric = _decision_metrics(episodes, task=stage_task[stage], category=category,
                                           frame_bucket=bucket)
                metric_rows.append((label, category, bucket, metric["decisions"], metric["modes"],
                                    metric["d_step_p10_p50_p90"], metric["k_input_p10_p50_p90"],
                                    metric["flow_kbar_output_x_K_task_p10_p50_p90"],
                                    metric["zbar_outside_new_fraction"], metric["zbar_outside_old_fraction"],
                                    metric["zbar_outside_by_arm"], metric["saturation_mean_by_arm"],
                                    metric["gripper_sign_change_rate_by_arm"]))
    _md_table(lines, ("Rollout", "Episodes", "Frame", "Decisions", "Mode counts", "d_step p10/p50/p90",
                      "k input p10/p50/p90", "flow kbar×K_task p10/p50/p90",
                      "zbar outside new", "zbar outside old", "zbar outside by arm", "gθ saturation by arm",
                      "Previous-decision gripper sign change by arm"), metric_rows)

    lines.extend(("", "### Transport progress reached", ""))
    progress_rows = []
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    for label, stage in names:
        if stage == "B_CP":
            continue
        episodes = _decision_rows(stage, _stage_payload(stage), task="transport_mh300")
        for category in ("success", "failure"):
            subset = [episode for episode in episodes if bool(episode.get("success")) == (category == "success")]
            for index, name in enumerate(progress_names):
                rate = (float(np.mean([episode.get("progress_first_frame", [None]*5)[index] is not None
                                       for episode in subset])) if subset else None)
                progress_rows.append((label, category, name, rate))
    _md_table(lines, ("Rollout", "Episode result", "Stage", "Reached fraction"), progress_rows)

    lines.extend(("", "## 6. Stage resources and failed checks", ""))
    resource_rows = []
    failed_rows = []
    for stage in STAGES:
        record = _stage_record(stage)
        if not record:
            resource_rows.append((stage, None, None, None, None, None, None, None, None))
            continue
        resource_rows.append((stage, record.get("MemoryMax_bytes"), record.get("W"),
                              record.get("wall_seconds"), record.get("episodes_per_second"),
                              record.get("max_process_tree_PSS_bytes"),
                              record.get("max_process_tree_RSS_bytes"), record.get("exit_code"),
                              record.get("GPU_devices")))
        failures = list(record.get("failed_checks", []))
        payload = record.get("result", {})
        if isinstance(payload, dict):
            failures.extend(payload.get("failed_checks", []))
        if failures:
            failed_rows.append((stage, sorted(set(failures))))
    _md_table(lines, ("Stage", "MemoryMax bytes", "W", "Wall seconds", "Episodes/s", "Max PSS bytes",
                      "Max RSS bytes", "Exit code", "GPU devices"), resource_rows)
    lines.extend(("", "### Failed checks", ""))
    _md_table(lines, ("Stage", "Failed checks"), failed_rows)
    attempt_rows = []
    for path in sorted(LOGS.glob("*.attempt.*")):
        attempt_record = path / "attempt.json"
        if attempt_record.is_file():
            data = read_json(attempt_record)
            attempt_rows.append((path.name, data.get("exit_code"), data.get("memory_max_bytes"),
                                 data.get("W"), data.get("console_log")))
    lines.extend(("", "### Failed attempts", ""))
    _md_table(lines, ("Attempt", "Exit code", "MemoryMax bytes", "W", "Console log"), attempt_rows)

    lines.extend(("", "## 7. Outputs and push 명령", "",
                  f"- Outputs: `{OUT}`.", f"- Report: `{REPORT}`.",
                  f"- Root commits relative to `origin/quasi_develop`: `{subprocess.check_output(['git', '-C', str(ROOT), 'log', '--oneline', 'origin/quasi_develop..HEAD'], text=True).strip().replace(chr(10), '; ')}`.",
                  "- QC: 변경 없음; FQL: 변경 없음; DQC: 변경 없음.", "",
                  "### push 명령", "",
                  "```bash",
                  "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
                  "```"))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = {"report": str(REPORT), "input_changed": input_changes["input_changed"],
              "changed_inputs": input_changes["changes"], "rollout_stages": rollout_stages,
              "resource_stages": STAGES,
              "missing_stage_results": [stage for stage in STAGES if _stage_record(stage) is None]}
    write_json(LOGS / "report_summary.json", result)
    return result


def _dry_run():
    print(json.dumps({"branch_expected": "v2.1oc", "stages": STAGES,
                      "input_paths": {key: str(path) for key, path in input_paths().items()},
                      "outputs": [str(OUT), str(REPORT)],
                      "calculation_performed": False}, indent=2, sort_keys=True), flush=True)


def _main(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?")
    parser.add_argument("--stage", dest="stage_option")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record-failure", action="store_true")
    parser.add_argument("--exit-code", type=int, default=1)
    args = parser.parse_args(argv)
    if args.dry_run:
        _dry_run()
        return 0
    stage = args.stage_option or args.stage
    if not stage:
        parser.error("provide a stage name, or --dry-run")
    if args.record_failure:
        record_failed_stage(stage, args.exit_code)
        return 0
    if stage not in STAGES:
        parser.error(f"unknown stage {stage}")
    return run_stage(stage)


if __name__ == "__main__":
    raise SystemExit(_main())
