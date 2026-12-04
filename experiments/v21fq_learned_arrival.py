#!/usr/bin/env python3
"""Learned 5-step arrival prediction and local graph-Q evaluation for v2.1fq."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]
OUT = ROOT / "outputs/robomimic/square_mh/v21oc/learned_arrival"
OLD = ROOT / "outputs/robomimic/square_mh/v21oc/graph_q"
LOCAL = ROOT / "outputs/robomimic/square_mh/v21oc/graph_q_local"
GRAPH = ROOT / "outputs/robomimic/square_mh/v21b/graph"
DATA = ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"
META_PATH = ROOT / "outputs/robomimic/v21e/selection_ood_diag/subset_memmap/square/metadata.json"
BASELINE = ROOT / "outputs/robomimic/square_mh/v21oc/diag/baseline_100k/episodes"
TARGETS = OLD / "target_decisions.json"
RUN = ROOT / "outputs/robomimic/square_mh/v21s2/wo50/runs/GRAPH/seed2/dqc/v21s2-wo50-graph-seed2/sd00220261203_112316"
ACTOR_SHA = {
    100000: "1d6e88ed6be82b20ebabad8f6c15ac8e33f1af082aea8770d99ff45d195be1d1",
    200000: "5ee2dc91f0b932560b6fa2e9ee84679037caf84a2116b6a768411b539322929e",
    300000: "a0f2373085d35c683bf4fe7064b9ff4fba2ddae6df2e2c229f4985e2b37ed6d7",
}
EXPECTED = {
    "subset": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
    "cost": "f5a9b9ebae77be817cd798911048eeeb83c250f052793bce93d6ae457d6ce9e5",
    "metadata": "d83572d0a3572532f1a94aa7f72db061aec45cd6f7764eab0adc2b45f5bdb5c0",
}
N_NODES = 48765
N_CANDIDATES = 32
N_DECISIONS = 116
KAPPA1 = 24.836722335085728
KAPPA2 = 0.36787132796852284
TS = (0, 50, 100, 150)
STEPS = (100000, 200000, 300000)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _append(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _local_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.exists():
        return path
    for old in ("/home/url/graphcritic", "/home/yjw/graphcritic"):
        try:
            candidate = ROOT / path.relative_to(old)
        except ValueError:
            continue
        if candidate.exists():
            return candidate
    raise FileNotFoundError(path)


def _metadata() -> tuple[dict, dict[str, Path]]:
    meta = json.loads(META_PATH.read_text())
    paths = {key: _local_path(value) for key, value in meta["files"].items()}
    return meta, paths


def _gate() -> dict:
    import numpy as np
    import v21oc_oracle_continuous_adv as base

    required = {
        "subset": DATA,
        "cost_steps": GRAPH / "cost_steps.npy",
        "normalized_obs": OLD / "cache/normalized_obs.npy",
        "local_cov_inverse": OLD / "cache/local_cov_inverse.npy",
        "labels_r0": OLD / "labels_r0.npy",
        "labels_r1": OLD / "labels_r1.npy",
        "candidate_s0": OLD / "candidate_s0.npy",
        "candidate_s2": OLD / "candidate_s2.npy",
        "critic_sigma": OLD / "score_critic_sigma.npy",
        "target_decisions": TARGETS,
        "metadata": META_PATH,
        "local_d1_s0": LOCAL / "q_d1_k16_s0.npy",
        "local_d1_s2": LOCAL / "q_d1_k16_s2.npy",
        "local_d2_s0": LOCAL / "q_d2_k16_s0.npy",
        "local_d2_s2": LOCAL / "q_d2_k16_s2.npy",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("required v2.1fq inputs missing: " + ", ".join(missing))
    hashes = {key: _sha(path) for key, path in required.items() if key in ("subset", "cost_steps", "metadata")}
    if hashes["subset"] != EXPECTED["subset"] or hashes["cost_steps"] != EXPECTED["cost"] \
            or hashes["metadata"] != EXPECTED["metadata"]:
        raise RuntimeError(f"input SHA mismatch: {hashes}")
    shapes = {}
    shape_expected = {
        "normalized_obs": (N_NODES, 23), "local_cov_inverse": (N_NODES, 23, 23),
        "labels_r0": (N_DECISIONS, N_CANDIDATES), "labels_r1": (N_DECISIONS, N_CANDIDATES),
        "candidate_s0": (N_DECISIONS, N_CANDIDATES, 23),
        "candidate_s2": (N_DECISIONS, N_CANDIDATES, 23),
        "critic_sigma": (N_DECISIONS, N_CANDIDATES), "cost_steps": (N_NODES,),
    }
    for name, path in required.items():
        if path.suffix == ".npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            shapes[name] = {"shape": list(array.shape), "dtype": str(array.dtype)}
            if name in shape_expected and array.shape != shape_expected[name]:
                raise RuntimeError(f"input shape mismatch {name}: {array.shape}, expected {shape_expected[name]}")
    meta, paths = _metadata()
    if len(meta["observation_mean"]) != 23 or len(meta["observation_std"]) != 23 \
            or len(meta["action_chunk_std_35d"]) != 35:
        raise RuntimeError("standardization or action metadata dimension mismatch")
    if not np.isfinite(meta["observation_std"]).all() or np.any(np.asarray(meta["observation_std"]) == 0):
        raise RuntimeError("invalid observation standard deviation")
    source_hashes = {key: _sha(path) for key, path in paths.items()}
    source_shapes = {}
    for key, path in paths.items():
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        source_shapes[key] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    actor_hashes = {}
    for step, expected in ACTOR_SHA.items():
        path = RUN / f"params_{step}.pkl"
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha(path)
        actor_hashes[str(step)] = digest
        if digest != expected:
            raise RuntimeError(f"actor checkpoint SHA mismatch {step}: {digest}")
    kappa = json.loads((OLD / "cache/kappa.json").read_text())
    if not math.isclose(float(kappa["kappa_d1"]), KAPPA1, rel_tol=0, abs_tol=1e-12) \
            or not math.isclose(float(kappa["kappa_d2"]), KAPPA2, rel_tol=0, abs_tol=1e-12):
        raise RuntimeError(f"kappa mismatch: {kappa}")
    # The same observed candidate order is independently pinned by the existing D1 rates.
    r0 = np.load(OLD / "labels_r0.npy", mmap_mode="r", allow_pickle=False).astype(bool)
    r1 = np.load(OLD / "labels_r1.npy", mmap_mode="r", allow_pickle=False).astype(bool)
    align = {"r0_success_candidate_r1_rate": float(r1[r0].mean()),
             "r0_failure_candidate_r1_rate": float(r1[~r0].mean())}
    device_info = {"nvidia_smi": "recorded by stage runner", "jax_devices": "recorded per compute stage"}
    result = {"passed": True, "input_hashes": hashes, "actor_checkpoint_sha256": actor_hashes,
              "source_memmap_hashes": source_hashes, "shapes": shapes,
              "source_memmap_shapes": source_shapes, "kappa_d1": KAPPA1, "kappa_d2": KAPPA2,
              "candidate_count": N_DECISIONS * N_CANDIDATES, "decision_count": N_DECISIONS,
              "alignment_rates": align, "device_info": device_info,
              "dataset_demo_order_count": len(meta["demo_order"]), "device_note": str(base.ROOT)}
    _json(OUT / "input_gate.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _save_npy(path: Path, value) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def prepare() -> dict:
    import h5py
    import numpy as np

    gate = _gate()
    meta, paths = _metadata()
    obs = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    chunks = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    with h5py.File(DATA, "r") as source:
        lengths = [int(source[f"data/{name}/actions"].shape[0]) for name in meta["demo_order"]]
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    if obs.shape != (N_NODES, 23) or chunks.shape != (N_NODES, 35) or offsets[-1] != N_NODES:
        raise RuntimeError(f"subset row alignment mismatch: obs={obs.shape}, chunks={chunks.shape}, rows={offsets[-1]}")
    permutation = np.random.RandomState(0).permutation(len(lengths))
    val_count = int(math.ceil(0.10 * len(lengths)))
    val_demos = np.zeros(len(lengths), dtype=bool)
    val_demos[permutation[:val_count]] = True
    valid_rows, train_rows, valid_val_rows = [], [], []
    demo_ids = np.empty(N_NODES, dtype=np.int16)
    end_rows = np.empty(N_NODES, dtype=np.int64)
    for di, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        start, stop = int(start), int(stop)
        demo_ids[start:stop] = di
        end_rows[start:stop] = stop - 1
        # j+5 must exist in this same demonstration.
        rows = np.arange(start, max(start, stop - 5), dtype=np.int64)
        valid_rows.extend(rows.tolist())
        (valid_val_rows if val_demos[di] else train_rows).extend(rows.tolist())
    valid_rows = np.asarray(valid_rows, dtype=np.int64)
    train_rows = np.asarray(train_rows, dtype=np.int64)
    valid_val_rows = np.asarray(valid_val_rows, dtype=np.int64)
    _save_npy(OUT / "train_rows.npy", train_rows)
    _save_npy(OUT / "val_rows.npy", valid_val_rows)
    _save_npy(OUT / "demo_offsets.npy", offsets)
    _save_npy(OUT / "demo_ids.npy", demo_ids)
    _save_npy(OUT / "end_rows.npy", end_rows)
    _save_npy(OUT / "candidate_actions.npy", np.zeros((N_DECISIONS, N_CANDIDATES, 35), dtype=np.float32))
    _save_npy(OUT / "candidate_x.npy", np.zeros((N_DECISIONS, N_CANDIDATES, 23), dtype=np.float64))
    candidate_actions = np.lib.format.open_memmap(OUT / "candidate_actions.npy", mode="r+", dtype=np.float32,
                                                   shape=(N_DECISIONS, N_CANDIDATES, 35))
    candidate_x = np.lib.format.open_memmap(OUT / "candidate_x.npy", mode="r+", dtype=np.float64,
                                             shape=(N_DECISIONS, N_CANDIDATES, 23))
    details = json.loads(TARGETS.read_text())
    if len(details) != N_DECISIONS:
        raise RuntimeError(f"target decision count mismatch: {len(details)}")
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    row_map = []
    episode_cache = {}
    for ix, detail in enumerate(details):
        seed, decision = int(detail["seed"]), int(detail["decision"])
        if seed not in episode_cache:
            path = BASELINE / f"seed_{seed}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"baseline candidate action source missing: {path}")
            with np.load(path, allow_pickle=False) as episode:
                episode_cache[seed] = {key: np.asarray(episode[key]) for key in
                                       ("observation", "env_t", "execution_chunks")}
        episode = episode_cache[seed]
        if decision >= len(episode["execution_chunks"]) or int(episode["env_t"][decision]) != int(detail["t"]):
            raise RuntimeError(f"candidate action row mismatch at seed={seed}, decision={decision}, t={detail['t']}")
        raw_obs = np.asarray(episode["observation"][decision], dtype=np.float64)
        action = np.asarray(episode["execution_chunks"][decision], dtype=np.float32)
        if raw_obs.shape != (23,) or action.shape != (N_CANDIDATES, 35):
            raise RuntimeError(f"candidate row shape mismatch {raw_obs.shape} {action.shape}")
        candidate_x[ix] = (raw_obs[None, :] - mean[None, :]) / std[None, :]
        candidate_actions[ix] = action
        row_map.append({"row": ix, "seed": seed, "decision": decision, "t": int(detail["t"])})
    candidate_actions.flush(); candidate_x.flush()
    _json(OUT / "split.json", {"seed": 0, "method": "RandomState(0) permutation; first ceil(10%) demos validation",
          "demo_order": meta["demo_order"], "validation_demos": [meta["demo_order"][int(i)] for i in np.flatnonzero(val_demos)],
          "training_demos": [meta["demo_order"][int(i)] for i in np.flatnonzero(~val_demos)],
          "training_rows": int(len(train_rows)), "validation_rows": int(len(valid_val_rows)),
          "valid_rows_total": int(len(valid_rows)), "demo_count": len(lengths), "subset_rows": N_NODES})
    _json(OUT / "candidate_row_map.json", {"rows": row_map})
    result = {"passed": True, "stage": "prepare", "training_rows": int(len(train_rows)),
              "validation_rows": int(len(valid_val_rows)), "candidate_actions_shape": list(candidate_actions.shape),
              "candidate_x_shape": list(candidate_x.shape), "demo_count": len(lengths),
              "candidate_action_source": str(BASELINE), "target_decision_source": str(TARGETS)}
    _json(OUT / "prepare.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _model_factory():
    from flax import linen as nn

    class ArrivalMLP(nn.Module):
        @nn.compact
        def __call__(self, x):
            for _ in range(3):
                x = nn.Dense(512)(x)
                x = nn.LayerNorm()(x)
                x = nn.gelu(x)
            return nn.Dense(23)(x)
    return ArrivalMLP()


def _arrays_for_rows(rows: np.ndarray, obs, chunks, mean, std):
    import numpy as np
    x = ((np.asarray(obs[rows], dtype=np.float64) - mean) / std).astype(np.float32)
    a = np.asarray(chunks[rows], dtype=np.float32)
    y = ((np.asarray(obs[rows + 5], dtype=np.float64) - np.asarray(obs[rows], dtype=np.float64)) / std).astype(np.float32)
    return np.concatenate([x, a], axis=1), y


def train(seed: int) -> dict:
    import flax
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    seed = int(seed)
    if seed not in range(5):
        raise ValueError("predictor seed must be 0..4")
    if not (OUT / "prepare.json").is_file():
        raise FileNotFoundError("prepare stage must finish first")
    meta, paths = _metadata()
    obs = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    actions = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    train_rows = np.load(OUT / "train_rows.npy", mmap_mode="r", allow_pickle=False)
    val_rows = np.load(OUT / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    x_train, y_train = _arrays_for_rows(train_rows, obs, actions, mean, std)
    x_val, y_val = _arrays_for_rows(val_rows, obs, actions, mean, std)
    model = _model_factory()
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, 58), dtype=jnp.float32))["params"]
    optimizer = optax.adamw(learning_rate=1e-3, weight_decay=1e-4)
    opt_state = optimizer.init(params)

    @jax.jit
    def update(p, state, xb, yb):
        def loss_fn(pp):
            pred = model.apply({"params": pp}, xb)
            return jnp.mean(jnp.square(pred - yb))
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), state, loss

    @jax.jit
    def val_loss(p, xv, yv):
        pred = model.apply({"params": p}, xv)
        return jnp.mean(jnp.square(pred - yv))

    rng = np.random.default_rng(seed)
    best_loss = math.inf
    best_step = 0
    best_params = None
    no_improve = 0
    history = []
    started = time.perf_counter()
    device = [str(item) for item in jax.devices()]
    for step in range(1, 50001):
        ix = rng.integers(0, len(x_train), size=1024, endpoint=False)
        params, opt_state, loss = update(params, opt_state, jnp.asarray(x_train[ix]), jnp.asarray(y_train[ix]))
        if step % 1000 == 0:
            score = float(val_loss(params, jnp.asarray(x_val), jnp.asarray(y_val)))
            improved = score < best_loss
            if improved:
                best_loss, best_step, best_params = score, step, jax.tree_util.tree_map(lambda v: v.copy(), params)
                no_improve = 0
            else:
                no_improve += 1
            history.append({"step": step, "train_batch_mse": float(loss), "validation_mse": score,
                            "best_validation_mse": best_loss, "improved": bool(improved),
                            "consecutive_non_improvements": no_improve})
            _json(OUT / f"training/seed_{seed}/history.json", {"seed": seed, "history": history})
            print(json.dumps({"seed": seed, "step": step, "validation_mse": score,
                              "best_validation_mse": best_loss, "consecutive_non_improvements": no_improve}),
                  flush=True)
            if no_improve >= 5:
                break
    if best_params is None:
        raise RuntimeError("no validation checkpoint was selected")
    model_dir = OUT / f"training/seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "best_params.msgpack").write_bytes(flax.serialization.to_bytes(best_params))
    result = {"seed": seed, "device": device, "training_rows": int(len(x_train)),
              "validation_rows": int(len(x_val)), "best_step": best_step,
              "stopped_step": int(history[-1]["step"]), "best_validation_mse": best_loss,
              "validation_mse_at_stop": history[-1]["validation_mse"],
              "input_output_convention": "standardized_observation_and_standardized_delta",
              "training_seconds": time.perf_counter() - started,
              "params_sha256": _sha(model_dir / "best_params.msgpack"), "passed": True}
    _json(model_dir / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _convert_raw_params_to_standardized(params, mean, std):
    """Reparameterize legacy raw-x/raw-delta weights without optimization."""
    import jax.numpy as jnp
    import numpy as np
    first = params["Dense_0"]
    kernel = np.asarray(first["kernel"], dtype=np.float64)
    bias = np.asarray(first["bias"], dtype=np.float64)
    first_kernel = kernel.copy()
    first_kernel[:23] = kernel[:23] * np.asarray(std, dtype=np.float64)[:, None]
    first_bias = bias + np.asarray(mean, dtype=np.float64) @ kernel[:23]
    first["kernel"] = jnp.asarray(first_kernel, dtype=jnp.float32)
    first["bias"] = jnp.asarray(first_bias, dtype=jnp.float32)
    final = params["Dense_3"]
    out_scale = 1.0 / np.asarray(std, dtype=np.float64)
    final["kernel"] = jnp.asarray(np.asarray(final["kernel"], dtype=np.float64) * out_scale[None, :],
                                  dtype=jnp.float32)
    final["bias"] = jnp.asarray(np.asarray(final["bias"], dtype=np.float64) * out_scale,
                                dtype=jnp.float32)
    return params


def _load_predictors(*, convert_legacy: bool = True):
    import flax
    import jax
    import jax.numpy as jnp
    import numpy as np
    model = _model_factory()
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 58), dtype=jnp.float32))["params"]
    meta, _ = _metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    params = []
    results = []
    for seed in range(5):
        p = OUT / f"training/seed_{seed}/best_params.msgpack"
        result_path = OUT / f"training/seed_{seed}/result.json"
        if not p.is_file() or not result_path.is_file():
            raise FileNotFoundError(f"predictor seed {seed} incomplete")
        loaded = flax.serialization.from_bytes(template, p.read_bytes())
        result = json.loads(result_path.read_text())
        convention = result.get("input_output_convention", "raw_observation_and_raw_delta")
        if convention == "raw_observation_and_raw_delta" and convert_legacy:
            loaded = _convert_raw_params_to_standardized(loaded, mean, std)
            result["loaded_parameter_conversion"] = "raw_observation_and_raw_delta_to_standardized_observation_and_delta"
        elif convention == "raw_observation_and_raw_delta" and not convert_legacy:
            pass
        elif convention != "standardized_observation_and_standardized_delta":
            raise RuntimeError(f"unknown predictor input/output convention at seed {seed}: {convention}")
        params.append(loaded)
        results.append({**result, "stored_input_output_convention": convention})
    stacked = jax.tree_util.tree_map(lambda *values: jnp.stack(values), *params)

    @jax.jit
    def predict(p, values):
        return jnp.mean(jax.vmap(lambda pp: model.apply({"params": pp}, values))(p), axis=0)
    return model, params, stacked, predict, results


def _predict_arrival(predict_fn, stacked, observations, action_chunks):
    """Use one shared candidate/validation path in standardized coordinates."""
    import numpy as np
    x = np.asarray(observations, dtype=np.float32)
    a = np.asarray(action_chunks, dtype=np.float32)
    original_shape = x.shape[:-1]
    x_flat = x.reshape(-1, 23)
    a_flat = a.reshape(-1, 35)
    inputs = np.concatenate([x_flat, a_flat], axis=1)
    delta = _predict(predict_fn, stacked, inputs)
    return (x_flat.astype(np.float64) + delta).reshape(*original_shape, 23), delta.reshape(*original_shape, 23)


def _predict(predict_fn, stacked, inputs, batch=4096):
    import jax
    import jax.numpy as jnp
    import numpy as np
    results = []
    for start in range(0, len(inputs), batch):
        y = predict_fn(stacked, jnp.asarray(inputs[start:start + batch], dtype=jnp.float32))
        results.append(np.asarray(jax.device_get(y), dtype=np.float64))
    return np.concatenate(results, axis=0)


def _fit_ridge(x, y):
    import numpy as np
    xm, ym = np.mean(x, axis=0), np.mean(y, axis=0)
    xc, yc = x - xm, y - ym
    w = np.linalg.solve(xc.T @ xc + 1e-3 * np.eye(x.shape[1]), xc.T @ yc)
    b = ym - xm @ w
    return w, b


def _phi(actions):
    import numpy as np
    a = np.asarray(actions, dtype=np.float64).reshape(-1, 5, 7)
    return np.concatenate([a[:, :, :3].sum(1), a[:, :, 3:6].sum(1), a[:, :, 6],
                           np.ones((len(a), 1))], axis=1)


def _quat_angle(a, b):
    import numpy as np
    dot = np.abs(np.sum(a * b, axis=-1))
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.degrees(2 * np.arccos(np.clip(dot / np.maximum(denom, 1e-30), -1, 1)))


def _component_errors(pred, ref, mean, std):
    import numpy as np
    p, r = pred * std + mean, ref * std + mean
    e = p - r
    return {
        "ee_position_mm": np.linalg.norm(e[..., 0:3], axis=-1) * 1000,
        "ee_rotation_deg": _quat_angle(p[..., 3:7], r[..., 3:7]),
        "gripper_qpos": np.max(np.abs(e[..., 7:9]), axis=-1),
        "nut_position_mm": np.linalg.norm(e[..., 16:19], axis=-1) * 1000,
        "nut_rotation_deg": _quat_angle(p[..., 19:23], r[..., 19:23]),
    }


def _pstats(values):
    import numpy as np
    return {"p50": float(np.percentile(values, 50)), "p90": float(np.percentile(values, 90))}


def _score_block(queries, metric, nodes, costs, inv, kappa):
    import numpy as np
    q = np.asarray(queries, dtype=np.float64)
    x = nodes
    if metric == 1:
        d2 = np.einsum("bi,bi->b", q, q)[:, None] + np.einsum("ni,ni->n", x, x)[None, :] - 2.0 * (q @ x.T)
        distances = np.sqrt(np.maximum(d2, 0.0)) * float(kappa)
    else:
        delta = q[:, None, :] - x[None, :, :]
        trans = np.einsum("bni,nij->bnj", delta, inv, optimize=True)
        d2 = np.einsum("bni,bni->bn", trans, delta, optimize=True)
        distances = np.sqrt(np.maximum(d2, 0.0)) * float(kappa)
    # Same exact nearest-node then Cbar rule as v2.1gq-l.
    idx = np.argpartition(distances, 15, axis=1)[:, :16]
    near_d = np.take_along_axis(distances, idx, axis=1)
    order = np.argsort(near_d, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=1)
    near_d = np.take_along_axis(near_d, order, axis=1)
    vals = near_d + costs[idx]
    pick = np.argmin(vals, axis=1)
    rr = np.arange(len(q))
    return vals[rr, pick], idx[rr, pick], near_d[rr, pick], costs[idx[rr, pick]]


def _score_all(queries, metric, nodes, costs, inv, kappa, batch=16):
    import numpy as np
    q = np.asarray(queries, dtype=np.float64).reshape(-1, 23)
    out = [[], [], [], []]
    for start in range(0, len(q), batch):
        block = _score_block(q[start:start + batch], metric, nodes, costs, inv, kappa)
        for i, part in enumerate(block):
            out[i].append(part)
        print(json.dumps({"metric": metric, "queries_done": min(start + batch, len(q)),
                          "queries_total": len(q)}), flush=True)
    return tuple(np.concatenate(parts) for parts in out)


def _pair_agreement(q0, qx):
    import numpy as np
    i, j = np.triu_indices(32, 1)
    count = agree = 0
    for row in range(N_DECISIONS):
        d0 = q0[row, i] - q0[row, j]
        mask = np.abs(d0) >= 0.5
        dx = qx[row, i[mask]] - qx[row, j[mask]]
        count += int(mask.sum())
        agree += int(np.count_nonzero(d0[mask] * dx > 0))
    return {"qualifying_pair_count": count, "same_order_count": agree,
            "same_order_fraction": agree / count if count else None}


def _top1_rate(scores, labels, high_is_good=False):
    import numpy as np
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    selected = np.argmax(s if high_is_good else -s, axis=1)
    return float(np.mean(y[np.arange(len(y)), selected]))


def _make_offline_tables(candidate_s3, candidate_s2, candidate_s0, labels0, labels1,
                         critic, target_rows, q3):
    import numpy as np
    q0s = {1: np.load(LOCAL / "q_d1_k16_s0.npy", mmap_mode="r", allow_pickle=False),
           2: np.load(LOCAL / "q_d2_k16_s0.npy", mmap_mode="r", allow_pickle=False)}
    q2s = {1: np.load(LOCAL / "q_d1_k16_s2.npy", mmap_mode="r", allow_pickle=False),
           2: np.load(LOCAL / "q_d2_k16_s2.npy", mmap_mode="r", allow_pickle=False)}
    groups = {"overall": np.arange(N_DECISIONS, dtype=np.int64)}
    for t in TS:
        groups[str(t)] = np.asarray([i for i, row in enumerate(target_rows) if int(row["t"]) == t], dtype=np.int64)
    out = {"O2_pair_order": {}, "O3_top1_success_rate": {"mean_r0_r1": {}, "r1_only": {}},
           "source": "v2.1gq and v2.1gq-l artifacts; labels and candidate axis preserved"}
    for metric in (1, 2):
        q3s = np.load(OUT / f"q_d{metric}_k16_s3.npy", mmap_mode="r", allow_pickle=False)
        out["O2_pair_order"][f"d{metric}_k16"] = {
            "s2": _pair_agreement(q0s[metric], q2s[metric]),
            "s3": _pair_agreement(q0s[metric], q3s),
        }
    ymean = (labels0.astype(np.float64) + labels1.astype(np.float64)) / 2.0
    score_sets = {}
    for metric in (1, 2):
        for state, q in (("s0", q0s[metric]), ("s2", q2s[metric]),
                         ("s3", np.load(OUT / f"q_d{metric}_k16_s3.npy", mmap_mode="r", allow_pickle=False))):
            score_sets[f"q_d{metric}_k16_{state}"] = (q, False)
    score_sets["critic_sigma"] = (critic, True)
    out["O3_candidate_mean"] = {}
    out["O3_random20"] = {"mean_r0_r1": {}, "r1_only": {}}
    for group, ix in groups.items():
        out["O3_top1_success_rate"]["mean_r0_r1"][group] = {}
        out["O3_top1_success_rate"]["r1_only"][group] = {}
        for name, (scores, high) in score_sets.items():
            out["O3_top1_success_rate"]["mean_r0_r1"][group][name] = _top1_rate(scores[ix], ymean[ix], high)
            out["O3_top1_success_rate"]["r1_only"][group][name] = _top1_rate(scores[ix], labels1[ix], high)
        out["O3_candidate_mean"][group] = {"mean_r0_r1": float(np.mean(ymean[ix])),
                                           "r1_only": float(np.mean(labels1[ix]))}
        for lname, labs in (("mean_r0_r1", ymean), ("r1_only", labels1)):
            rates = []
            for seed in range(20):
                rng = np.random.default_rng(seed)
                picks = np.asarray([rng.permutation(32) for _ in ix])[:, 0]
                rates.append(float(np.mean(labs[ix, picks])))
            out["O3_random20"][lname][group] = {"minimum_top1_success_rate": min(rates),
                                                 "maximum_top1_success_rate": max(rates)}
    return out


def offline() -> dict:
    import jax
    import numpy as np

    if not (OUT / "prepare.json").is_file():
        raise FileNotFoundError("prepare stage must finish first")
    model, params, stacked, predict_fn, model_results = _load_predictors()
    meta, paths = _metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    nodes = np.load(OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False).astype(np.float64)
    inv = np.load(OLD / "cache/local_cov_inverse.npy", mmap_mode="r", allow_pickle=False)
    cand_x = np.load(OUT / "candidate_x.npy", mmap_mode="r", allow_pickle=False)
    cand_a = np.load(OUT / "candidate_actions.npy", mmap_mode="r", allow_pickle=False)
    s0 = np.load(OLD / "candidate_s0.npy", mmap_mode="r", allow_pickle=False)
    s2 = np.load(OLD / "candidate_s2.npy", mmap_mode="r", allow_pickle=False)
    labels0 = np.load(OLD / "labels_r0.npy", mmap_mode="r", allow_pickle=False)
    labels1 = np.load(OLD / "labels_r1.npy", mmap_mode="r", allow_pickle=False)
    critic = np.load(OLD / "score_critic_sigma.npy", mmap_mode="r", allow_pickle=False)
    target_rows = json.loads(TARGETS.read_text())
    s3, pred_delta = _predict_arrival(predict_fn, stacked, cand_x, cand_a)
    _save_npy(OUT / "candidate_s3.npy", s3)
    for metric, kappa in ((1, KAPPA1), (2, KAPPA2)):
        q, node, distance, cost = _score_all(s3, metric, nodes, costs, inv, kappa)
        shape = (N_DECISIONS, N_CANDIDATES)
        _save_npy(OUT / f"q_d{metric}_k16_s3.npy", q.reshape(shape))
        _save_npy(OUT / f"best_node_d{metric}_k16_s3.npy", node.reshape(shape))
        _save_npy(OUT / f"best_dist_d{metric}_k16_s3.npy", distance.reshape(shape))
        _save_npy(OUT / f"best_cost_d{metric}_k16_s3.npy", cost.reshape(shape))

    train_rows = np.load(OUT / "train_rows.npy", mmap_mode="r", allow_pickle=False)
    val_rows = np.load(OUT / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    demos = np.load(OUT / "demo_ids.npy", mmap_mode="r", allow_pickle=False)
    raw_obs = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    obs = np.load(OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    act = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    means = np.asarray(meta["observation_mean"], dtype=np.float64)
    stds = np.asarray(meta["observation_std"], dtype=np.float64)
    target_row = val_rows + 5
    y_val = np.asarray(obs[target_row], dtype=np.float64)
    val_x = np.asarray(obs[val_rows], dtype=np.float64)
    val_a = np.asarray(act[val_rows], dtype=np.float64)
    f_val, _ = _predict_arrival(predict_fn, stacked, val_x, val_a)
    train_obs = np.asarray(obs[train_rows], dtype=np.float64)
    train_act = np.asarray(act[train_rows], dtype=np.float64)
    train_y = np.asarray(obs[train_rows + 5], dtype=np.float64) - train_obs
    train_open = np.asarray(raw_obs[train_rows, 7] >= 0.02)
    val_open = np.asarray(raw_obs[val_rows, 7] >= 0.02)
    phi_train, phi_val = _phi(train_act), _phi(val_a)
    linear_val = np.empty_like(f_val)
    linear_models = {}
    for name, train_mask, val_mask in (("open", train_open, val_open), ("closed", ~train_open, ~val_open)):
        w, b = _fit_ridge(phi_train[train_mask], train_y[train_mask])
        linear_models[name] = {"rows": int(train_mask.sum()), "coef_shape": list(w.shape)}
        linear_val[val_mask] = val_x[val_mask] + phi_val[val_mask] @ w + b
    o1_actual = {"candidate_s2_vs_s0": {}, "candidate_s3_vs_s0": {}}
    for name, pred in (("candidate_s2_vs_s0", s2), ("candidate_s3_vs_s0", s3)):
        errs = _component_errors(np.asarray(pred), np.asarray(s0), means, stds)
        o1_actual[name] = {k: _pstats(np.asarray(v).reshape(-1)) for k, v in errs.items()}
    o1_val = {}
    for state, pred in (("s2_train_demo_ridge", linear_val), ("s3_ensemble", f_val)):
        groups = {}
        for name, mask in (("open", val_open), ("closed", ~val_open)):
            errs = _component_errors(pred[mask], y_val[mask], means, stds)
            groups[name] = {key: _pstats(np.asarray(value).reshape(-1)) for key, value in errs.items()}
        o1_val[state] = groups
    tables = _make_offline_tables(s3, s2, s0, labels0, labels1, critic, target_rows,
                                  np.load(OUT / "q_d1_k16_s3.npy", mmap_mode="r", allow_pickle=False))
    result = {"O1_actual_candidates": o1_actual, "O1_validation_demos": o1_val,
              "O1_linear_s2_train_models": linear_models,
              "O1_predictor_models": [{k: row[k] for k in
                 ("seed", "device", "best_step", "stopped_step", "best_validation_mse", "params_sha256")}
                 for row in model_results],
              "O2_pair_order": tables["O2_pair_order"],
              "O3_top1_success_rate": tables["O3_top1_success_rate"],
              "O3_candidate_mean": tables["O3_candidate_mean"],
              "O3_random20": tables["O3_random20"],
              "jax_devices": [str(x) for x in jax.devices()],
              "candidate_s3_shape": list(s3.shape), "prediction_mean_step_delta": float(np.mean(pred_delta))}
    _json(OUT / "offline_tables.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _actor_candidate_record(actor_info, observation, seed, decision, eval_id, support, previous,
                            *, continuous=False, project=True):
    started = time.perf_counter()
    import jax
    import jax.numpy as jnp
    import numpy as np
    actor = actor_info["agent"]
    obs = jnp.asarray(observation, dtype=jnp.float32)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
    keys = jax.random.split(key, N_CANDIDATES)
    actor_params = actor.network.params
    if actor.config.get("actor_type", "flow") == "adaln_zero":
        actor_params = {**actor.network.params, "modules_actor_bc": actor.ema_actor_params}
    action_dim = int(actor.config["ac_action_dim"])
    action_model_dim = int(actor.config.get("actor_action_dim", actor.config["ac_action_dim"]))

    def sample_fn(sample_key):
        noises = jax.random.normal(sample_key, (action_model_dim,))
        return actor.compute_flow_actions(obs, noises, actor_params=actor_params)
    proposals = jax.vmap(sample_fn)(keys)
    proposals = np.asarray(jax.device_get(proposals), dtype=np.float32).reshape(N_CANDIDATES, -1)
    prefixes = proposals[:, :action_dim]
    mean = actor_info["obs_mean"]
    std = actor_info["obs_std"]
    x = (np.asarray(observation, dtype=np.float64).reshape(1, 23) - mean) / std
    predictor_input = np.concatenate([np.repeat(x, N_CANDIDATES, axis=0), prefixes.astype(np.float64)], axis=1)
    delta = actor_info["predict_fn"](actor_info["stacked_params"], jnp.asarray(predictor_input, dtype=jnp.float32))
    delta = np.asarray(jax.device_get(delta), dtype=np.float64)
    arrival = x + delta
    qvals = actor_info["q_fn"](jnp.asarray(arrival, dtype=jnp.float64))
    qvals = np.asarray(jax.device_get(qvals), dtype=np.float64).reshape(N_CANDIDATES)
    order = np.argsort(qvals, kind="stable")
    minimum = float(qvals[order[0]])
    near_ties = np.flatnonzero(qvals <= minimum + 1e-6)
    chosen = int(near_ties[0])
    sorted_values = np.sort(qvals, kind="stable")
    detail = {
        "eval_id": str(eval_id), "seed": int(seed), "decision": int(decision),
        "selected_index": chosen, "stage": "local_graph_q_d1_k16",
        "selected_A_nearest": 0.0, "selected_A_tilde": 0.0, "b_tie_count": 0,
        "selected_projection_residual": 0.0, "selected_u": 0.0,
        "negative_A_reference_rows": 0, "selected_score": 0.0,
        "selected_u_percentile": 0.0,
        "argmin_q_index": int(order[0]), "q_min": minimum,
        "q_second": float(sorted_values[1]), "q_range": [float(qvals.min()), float(qvals.max())],
        "q_values": qvals.tolist(), "candidate_indices": list(range(N_CANDIDATES)),
        "proposals": proposals,
    }
    return prefixes[chosen], time.perf_counter() - started, detail


def online(step: int) -> dict:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    import scipy.spatial
    import v21oc_oracle_continuous_adv as base

    step = int(step)
    if step not in STEPS:
        raise ValueError(f"actor checkpoint must be one of {STEPS}")
    if not (OUT / "offline_tables.json").is_file():
        raise FileNotFoundError("offline stage must finish before online evaluation")
    model, params, stacked, predict_fn, _ = _load_predictors()
    meta, _ = _metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    nodes = np.load(OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    tree = scipy.spatial.cKDTree(np.asarray(nodes), compact_nodes=True, balanced_tree=True)
    kappa = KAPPA1

    @jax.jit
    def q_fn(query):
        # Queries are normalized float64 observations. Distances and C values use float64.
        values = jax.pure_callback(
            lambda q: _online_tree_q(np.asarray(q), tree, costs, kappa),
            jax.ShapeDtypeStruct((N_CANDIDATES,), jnp.float64), query,
        )
        return values

    fields, data = base._load_fields()
    flags = base._load_flags()
    context = base._make_template(flags, fields)
    checkpoint = RUN / f"params_{step}.pkl"
    digest = base._sha256(checkpoint)
    if digest != ACTOR_SHA[step]:
        raise RuntimeError(f"actor checkpoint SHA mismatch at eval {step}: {digest}")
    agent = base._restore(context["template"], step)
    actor = {"agent": agent, "step": step, "checkpoint_sha256": digest,
             "obs_mean": mean, "obs_std": std, "stacked_params": stacked,
             "predict_fn": predict_fn, "q_fn": q_fn}
    stage_dir = OUT / f"eval/online/{step}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    episode_path = stage_dir / "episodes.jsonl"
    decision_path = stage_dir / "decisions.jsonl"
    existing_episodes = {(r["eval_id"], int(r["seed"])) for r in _read_jsonl(episode_path)}
    eval_id = f"FQ-arrival-{step}"
    seeds = tuple(range(1000, 1050))
    tasks = [{"kind": "eval", "eval_id": eval_id, "seed": int(seed), "max_frames": 400,
              "capture_candidates": False} for seed in seeds if (eval_id, int(seed)) not in existing_episodes]
    cap = int(os.environ.get("V21OC_MEMORY_CAP_BYTES", "0"))
    formula = base._source_workers(cap)
    if not formula["passed"]:
        raise RuntimeError(f"worker formula failed: {formula}")
    workers = int(formula["W"])
    _json(stage_dir / "worker_formula.json", formula)
    all_decisions = _read_jsonl(decision_path)
    seen_decisions = {(r["eval_id"], int(r["seed"]), int(r["decision"])) for r in all_decisions}
    original = base._candidate_record
    original_compact = base._compact_detail

    def candidate(*args, **kwargs):
        result = _actor_candidate_record(*args, **kwargs)
        detail = result[2]
        key = (detail["eval_id"], detail["seed"], detail["decision"])
        if key not in seen_decisions:
            _append(decision_path, {k: v for k, v in detail.items() if k not in ("proposals", "q_values", "candidate_indices")}
                    | {"q_values": detail["q_values"], "env_t": int(detail["decision"]) * 5})
            seen_decisions.add(key)
        return result
    base._candidate_record = candidate
    base._compact_detail = lambda detail: {k: detail[k] for k in (
        "eval_id", "seed", "decision", "selected_index", "stage", "argmin_q_index",
        "q_min", "q_second", "q_range")}
    pool = base.WorkerPool(workers)
    started = time.perf_counter()
    try:
        results, inference, run_wall = pool.run(tasks, {eval_id: actor}, None, continuous=False,
            capture_candidates=False,
            callback=lambda row: _append(episode_path, {k: v for k, v in row.items()
                                                        if k not in ("kind", "capture_candidates", "decisions")}))
    finally:
        memory = pool.close()
        base._candidate_record = original
        base._compact_detail = original_compact
    episode_rows = [r for r in _read_jsonl(episode_path) if r.get("eval_id") == eval_id]
    if len({int(r["seed"]) for r in episode_rows}) != 50:
        raise RuntimeError(f"online evaluation incomplete at {step}: {len(episode_rows)}/50")
    successful_lengths = [int(r["length"]) for r in episode_rows if bool(r["success"])]
    summary = {"step": step, "eval_id": eval_id, "episodes": 50,
               "success_count": len(successful_lengths), "success_rate": len(successful_lengths) / 50,
               "successful_length_p50": float(np.quantile(successful_lengths, .5)) if successful_lengths else None,
               "comparison_v21s2_success_rate": {"100000": 0.40, "200000": 0.32, "300000": 0.24}[str(step)],
               "comparison_v21s2_mean_success_rate": 0.32, "actor_checkpoint_sha256": digest,
               "predictor_ensemble_seeds": [0, 1, 2, 3, 4], "worker_formula": formula}
    _json(stage_dir / "summary.json", summary)
    resources = {"stage": f"online_{step}", "workers": workers, "episodes": len(results),
                 "wall_seconds": float(run_wall), "inference_seconds": float(inference),
                 "inference_occupancy": float(inference / run_wall) if run_wall else None,
                 "episodes_per_second": len(results) / run_wall if run_wall else None,
                 "worker_memory": memory, "worker_max_pss_bytes": max((r["maximum_pss_bytes"] for r in memory), default=0),
                 "worker_max_rss_bytes": max((r["maximum_rss_bytes"] for r in memory), default=0),
                 "episode_jsonl": str(episode_path), "decision_jsonl": str(decision_path),
                 "memory_cap_bytes": cap, "device": [str(x) for x in jax.devices()]}
    _json(stage_dir / "resources.json", resources)
    print(json.dumps({"summary": summary, "resources": resources}, indent=2), flush=True)
    return summary


def _online_tree_q(query, tree, costs, kappa):
    import numpy as np
    dist, idx = tree.query(np.asarray(query, dtype=np.float64), k=16, workers=1)
    vals = np.asarray(dist, dtype=np.float64) * float(kappa) + np.asarray(costs[idx], dtype=np.float64)
    return vals.min(axis=1)


def report() -> None:
    import numpy as np
    gate = json.loads((OUT / "input_gate.json").read_text())
    prep = json.loads((OUT / "prepare.json").read_text())
    split = json.loads((OUT / "split.json").read_text())
    offline_result = json.loads((OUT / "offline_tables.json").read_text())
    train_results = [json.loads((OUT / f"training/seed_{seed}/result.json").read_text()) for seed in range(5)]
    online_rows = [json.loads((OUT / f"eval/online/{step}/summary.json").read_text()) for step in STEPS]
    lines = ["# Graph Critic v2.1fq — 학습한 도착 예측으로 국소 그래프 Q 평가", "",
             "## 1. 입력, nvidia-smi, fθ 학습", "",
             f"- 입력 게이트: {'통과' if gate['passed'] else '실패'}",
             f"- subset SHA-256: `{gate['input_hashes']['subset']}`",
             f"- cost_steps SHA-256: `{gate['input_hashes']['cost_steps']}`",
             f"- 표준화 metadata SHA-256: `{gate['input_hashes']['metadata']}`",
             f"- 후보: {gate['candidate_count']}; 결정: {gate['decision_count']}",
             f"- train demos: {len(split['training_demos'])}; validation demos: {len(split['validation_demos'])}",
             f"- train 행: {prep['training_rows']}; validation 행: {prep['validation_rows']}",
             "- actor EMA checkpoint SHA-256:"]
    for step, digest in gate["actor_checkpoint_sha256"].items():
        lines.append(f"  - {step}: `{digest}`")
    for step in ("train_0", "train_1", "train_2", "train_3", "train_4", "offline", "online_100000", "online_200000", "online_300000"):
        path = OUT / "logs" / f"{step}.nvidia-smi.txt"
        if path.exists():
            available_path = OUT / "logs" / f"{step}.gpu-available"
            if available_path.exists():
                available = available_path.read_text().strip()
            else:
                # The first stages stored this availability bit in the exit-code file.
                available = (OUT / "logs" / f"{step}.nvidia-smi.exit-code").read_text().strip()
            device_line = next((line.strip("| ") for line in path.read_text(errors="ignore").splitlines()
                                if "NVIDIA-SMI" in line), "unavailable")
            lines.append(f"- nvidia-smi {step}: GPU available {available}; {device_line}; output `{path}`")
    lines += ["", "| seed | device | best step | stopped step | validation MSE | params SHA-256 |",
              "|---:|---|---:|---:|---:|---|"]
    for row in train_results:
        lines.append(f"| {row['seed']} | {', '.join(row['device'])} | {row['best_step']} | {row['stopped_step']} | {row['best_validation_mse']:.10g} | `{row['params_sha256']}` |")
    lines += ["", "## 2. O1–O3 수치", "", "### O1 실제 후보 오차와 validation demo 오차", "", "```json",
              json.dumps({"actual_candidates": offline_result["O1_actual_candidates"],
                          "validation_demos": offline_result["O1_validation_demos"],
                          "linear_s2_train_models": offline_result["O1_linear_s2_train_models"]},
                         indent=2, ensure_ascii=False), "```", "", "### O2 순서 일치", "", "```json",
              json.dumps(offline_result["O2_pair_order"], indent=2, ensure_ascii=False), "```", "",
              "### O3 1위 성공률", "", "```json",
              json.dumps({key: offline_result[key] for key in ("O3_top1_success_rate", "O3_candidate_mean", "O3_random20")},
                         indent=2, ensure_ascii=False), "```", "", "## 3. 온라인 평가", "",
              "| actor EMA | episodes | success | success rate | successful length p50 | v2.1s2 success rate |",
              "|---:|---:|---:|---:|---:|---:|"]
    for row in online_rows:
        lines.append(f"| {row['step']} | {row['episodes']} | {row['success_count']} | {row['success_rate']:.6f} | {row['successful_length_p50']} | {row['comparison_v21s2_success_rate']:.6f} |")
    lines += ["", "- v2.1s2 기존 규칙 성공률: 0.40 / 0.32 / 0.24; 3-checkpoint mean: 0.32"]
    lines += ["", "## 4. 단계별 자원", "",
              "| stage | MemoryMax bytes | W | wall time | throughput | max PSS bytes | max RSS bytes | exit code | GPU |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    stages = ("input_gate", "prepare", "train_0", "train_1", "train_2", "train_3", "train_4",
              "offline", "online_100000", "online_200000", "online_300000")
    for stage in stages:
        met_path = OUT / "logs" / f"{stage}.memory.json"
        if not met_path.exists() and (OUT / "logs" / f"{stage}.resources.json").exists():
            met_path = OUT / "logs" / f"{stage}.resources.json"
        if not met_path.exists():
            continue
        met = json.loads(met_path.read_text())
        cap = met.get("memory_cap_bytes", "NA")
        time_path = OUT / "logs" / f"{stage}.time-v.txt"
        wall = "NA"
        if time_path.exists():
            for line in time_path.read_text(errors="ignore").splitlines():
                if "Elapsed (wall clock) time" in line:
                    wall = line.split(": ", 1)[-1].strip()
        try:
            parts = wall.split(":")
            wall_seconds = float(parts[-1]) + 60 * float(parts[-2]) + (3600 * float(parts[-3]) if len(parts) == 3 else 0)
        except (ValueError, IndexError):
            wall_seconds = None
        source = OUT / (f"training/seed_{stage[-1]}/result.json" if stage.startswith("train_") else
                        f"eval/online/{stage.removeprefix('online_')}/resources.json" if stage.startswith("online_") else
                        "offline_tables.json" if stage == "offline" else
                        "prepare.json" if stage == "prepare" else "input_gate.json" if stage == "input_gate" else "")
        val = json.loads(source.read_text()) if source and source.is_file() else {}
        if stage.startswith("online_"):
            workers = val.get("workers", "NA")
            throughput = f"{val.get('episodes_per_second', 0):.6f} episodes/s"
            gpu = ", ".join(val.get("device", [])) or "NA"
        elif stage.startswith("train_"):
            workers = 1
            steps_per_second = val.get("stopped_step", 0) / val.get("training_seconds", 1)
            throughput = f"{steps_per_second:.3f} steps/s"
            gpu = ", ".join(val.get("device", [])) or "NA"
        elif stage == "offline":
            workers = 1
            throughput = f"{(N_DECISIONS * N_CANDIDATES) / wall_seconds:.3f} candidates/s" if wall_seconds else "NA"
            gpu = ", ".join(val.get("jax_devices", [])) or "NA"
        elif stage == "prepare":
            workers = 1
            throughput = f"{N_NODES / wall_seconds:.3f} rows/s" if wall_seconds else "NA"
            gpu = "no"
        else:
            workers = 1
            throughput = "NA"
            gpu = "no"
        pss = met.get("max_process_tree_pss_bytes", "NA")
        rss = met.get("max_process_tree_rss_bytes_record_only", "NA")
        code = met.get("exit_code", "NA")
        lines.append(f"| {stage} | {cap} | {workers} | {wall} | {throughput} | {pss} | {rss} | {code} | {gpu} |")
    prior = subprocess.check_output(["git", "log", "--format=%h %s", "origin/quasi_develop..HEAD"],
                                    cwd=ROOT, text=True).splitlines()
    lines += ["", "## 5. 산출물, 커밋, push 명령", "",
              "- 산출물: `outputs/robomimic/square_mh/v21oc/learned_arrival/`",
              "- 수정 저장소: 루트 `v2.1oc`; QC, FQL, DQC: 변경 없음", "- 선행 커밋:"]
    lines.extend([f"  - `{row}`" for row in prior])
    lines += ["- 보고서 커밋은 이 파일을 포함하는 현재 HEAD입니다.", "", "### push 명령", "",
              "- QC: 변경 없음", "- FQL: 변경 없음", "- DQC: 변경 없음", "- 루트 push 대상: 위 선행 커밋과 보고서 커밋",
              "```bash", "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc", "```", ""]
    path = ROOT / "docs/reports/v2.1fq_learned_arrival.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    print(str(path), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("gate")
    sub.add_parser("prepare")
    train_p = sub.add_parser("train"); train_p.add_argument("--seed", type=int, required=True)
    sub.add_parser("offline")
    online_p = sub.add_parser("online"); online_p.add_argument("--step", type=int, required=True)
    sub.add_parser("report")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "gate": _gate()
    elif args.command == "prepare": prepare()
    elif args.command == "train": train(args.seed)
    elif args.command == "offline": offline()
    elif args.command == "online": online(args.step)
    elif args.command == "report": report()


if __name__ == "__main__":
    main()
