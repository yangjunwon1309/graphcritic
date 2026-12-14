#!/usr/bin/env python3
"""Train and evaluate history-conditioned 5-step arrival predictors offline."""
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
import numpy as np
import v21fq_learned_arrival as fq
import v21fq_check as fqcheck

CHECK = ROOT / "outputs/robomimic/square_mh/v21oc/learned_arrival_check"
OUT = ROOT / "outputs/robomimic/square_mh/v21oc/learned_arrival_history"
BASELINE = ROOT / "outputs/robomimic/square_mh/v21oc/diag/baseline_100k"
BASELINE_DECISIONS = BASELINE / "decisions.jsonl"
TARGETS = fq.TARGETS
TS = (0, 50, 100, 150)
N, NC, ND = fq.N_NODES, fq.N_CANDIDATES, fq.N_DECISIONS
KINDS = ("H1", "H2")
MODEL_NAMES = ("s2", "s3", "s2-H1", "s2-H2", "s3-H1", "s3-H2")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _save_npy(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def gate() -> dict:
    required = [CHECK / "input_gate.json", CHECK / "data_alignment.json",
        CHECK / "val_rows.npy", CHECK / "val_raw_x.npy", CHECK / "val_raw_target.npy",
        CHECK / "val_x_normalized.npy", CHECK / "val_target_normalized.npy", CHECK / "val_actions.npy",
        CHECK / "val_s2_normalized.npy", CHECK / "val_s3_direct_raw_normalized.npy", CHECK / "val_open.npy",
        CHECK / "candidate_s3_corrected.npy", CHECK / "candidate_input_comparison.json",
        CHECK / "reproduction.json", CHECK / "offline_comparison.json",
        fq.OUT / "input_gate.json", fq.OUT / "train_rows.npy", fq.OUT / "val_rows.npy", fq.OUT / "demo_offsets.npy",
        fq.OUT / "demo_ids.npy", fq.OUT / "end_rows.npy", fq.OUT / "candidate_x.npy",
        fq.OUT / "candidate_actions.npy", fq.OUT / "offline_tables.json",
        fq.OLD / "candidate_s0.npy", fq.OLD / "candidate_s2.npy",
        fq.OLD / "labels_r0.npy", fq.OLD / "labels_r1.npy", fq.OLD / "score_critic_sigma.npy",
        fq.LOCAL / "q_d1_k16_s0.npy", fq.LOCAL / "q_d1_k16_s2.npy",
        fq.LOCAL / "q_d2_k16_s0.npy", fq.LOCAL / "q_d2_k16_s2.npy",
        CHECK / "q_d1_k16_s3.npy", CHECK / "q_d2_k16_s3.npy",
        fq.OLD / "cache/normalized_obs.npy", fq.OLD / "cache/local_cov_inverse.npy",
        fq.GRAPH / "cost_steps.npy", fq.DATA, fq.META_PATH, TARGETS, BASELINE_DECISIONS]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing v2.1fq-h inputs: " + ", ".join(missing))
    previous = json.loads((CHECK / "input_gate.json").read_text())
    fq_gate = json.loads((fq.OUT / "input_gate.json").read_text())
    if previous["subset_sha256"] != fq.EXPECTED["subset"] or previous["metadata_sha256"] != fq.EXPECTED["metadata"] \
            or previous["cost_steps_sha256"] != fq.EXPECTED["cost"]:
        raise RuntimeError("v2.1fq-c input SHA mismatch")
    actor_hashes = {}
    for step, expected in fq.ACTOR_SHA.items():
        path = fq.RUN / f"params_{step}.pkl"
        if not path.is_file():
            raise FileNotFoundError(path)
        actor_hashes[str(step)] = _sha(path)
        if actor_hashes[str(step)] != expected or fq_gate["actor_checkpoint_sha256"].get(str(step)) != expected:
            raise RuntimeError(f"actor checkpoint SHA mismatch at {step}: {actor_hashes[str(step)]}")
    _, source_paths = fq._metadata()
    source_hashes = {name: _sha(path) for name, path in source_paths.items()}
    for name, digest in source_hashes.items():
        if fq_gate.get("source_memmap_hashes", {}).get(name) != digest:
            raise RuntimeError(f"source memmap SHA mismatch for {name}: {digest}")
    targets = json.loads(TARGETS.read_text())
    counts = {str(t): sum(int(row["t"]) == t for row in targets) for t in TS}
    if len(targets) != ND or counts != {str(t): 29 for t in TS}:
        raise RuntimeError(f"unexpected target count or time counts: {len(targets)}, {counts}")
    summaries = {}
    for path in (BASELINE_DECISIONS, TARGETS, CHECK / "candidate_input_comparison.json",
                 CHECK / "reproduction.json", CHECK / "offline_comparison.json"):
        summaries[str(path.relative_to(ROOT))] = _sha(path)
    result = {"passed": True, "branch": subprocess.check_output(["git", "branch", "--show-current"],
                 cwd=ROOT, text=True).strip(), "root_head": subprocess.check_output(["git", "rev-parse", "HEAD"],
                 cwd=ROOT, text=True).strip(), "input_hashes": {
                     "subset": previous["subset_sha256"],
                     "metadata": previous["metadata_sha256"],
                     "cost_steps": previous["cost_steps_sha256"]},
                 "actor_checkpoint_sha256": actor_hashes, "source_memmap_sha256": source_hashes,
                 "reused_artifact_hashes": summaries, "target_count": len(targets),
                 "target_counts_by_t": counts, "baseline_decisions": str(BASELINE_DECISIONS),
                 "baseline_episode_npz_pattern": str(BASELINE / "episodes/seed_{seed}.npz"),
                 "h1_zero_fill_decisions": counts["0"], "h2_zero_fill_decisions": counts["0"]}
    _json(OUT / "input_gate.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _dataset_histories():
    meta, paths = fq._metadata()
    obs = np.load(fq.OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(paths["actions"], mmap_mode="r", allow_pickle=False)
    offsets = np.load(fq.OUT / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    if obs.shape != (N, 23) or actions.shape != (N, 7):
        raise RuntimeError(f"dataset shape mismatch obs={obs.shape}, actions={actions.shape}")
    h1_path, h2_path = OUT / "dataset_H1.npy", OUT / "dataset_H2.npy"
    h1 = np.lib.format.open_memmap(h1_path, mode="w+", dtype=np.float32, shape=(N, 23))
    h2 = np.lib.format.open_memmap(h2_path, mode="w+", dtype=np.float32, shape=(N, 35))
    for start, stop in zip(offsets[:-1], offsets[1:]):
        start, stop = int(start), int(stop)
        row = np.arange(start, stop, dtype=np.int64)
        prev = np.maximum(row - 5, start)
        h1[start:stop] = np.asarray(obs[row] - obs[prev], dtype=np.float32)
        h2[start:stop] = 0
        for j in range(start, stop):
            lo = max(start, j - 5)
            if lo < j:
                h2[j, (5 - (j - lo)) * 7:] = np.asarray(actions[lo:j], dtype=np.float32).reshape(-1)
    h1.flush(); h2.flush()
    return meta, paths, obs, actions, np.load(h1_path, mmap_mode="r", allow_pickle=False), \
        np.load(h2_path, mmap_mode="r", allow_pickle=False)


def prepare() -> dict:
    gate_result = json.loads((OUT / "input_gate.json").read_text())
    meta, paths, obs, data_actions, h1, h2 = _dataset_histories()
    train_rows = np.load(fq.OUT / "train_rows.npy", mmap_mode="r", allow_pickle=False)
    val_rows = np.load(fq.OUT / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    chunks = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    offsets = np.load(fq.OUT / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    raw_obs = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    target_rows = json.loads(TARGETS.read_text())
    base_records = {int(row["seed"]): row for row in _jsonl(BASELINE_DECISIONS)}
    cand_x = np.load(fq.OUT / "candidate_x.npy", mmap_mode="r", allow_pickle=False)
    cand_a = np.load(fq.OUT / "candidate_actions.npy", mmap_mode="r", allow_pickle=False)
    cand_h1 = np.zeros((ND, 23), dtype=np.float32)
    cand_h2 = np.zeros((ND, 35), dtype=np.float32)
    cand_x_from_episode = np.empty((ND, 23), dtype=np.float64)
    cand_raw_x = np.empty((ND, 23), dtype=np.float64)
    max_candidate_action_difference = 0.0
    target_summary = []
    episode_cache = {}
    zeros = 0
    for ix, target in enumerate(target_rows):
        seed, t = int(target["seed"]), int(target["t"])
        rec = base_records.get(seed)
        if rec is None:
            raise RuntimeError(f"baseline decision record missing seed {seed}")
        decisions = rec["decisions"]
        at_t = [d for d in decisions if int(d["env_t"]) == t]
        at_prev = [d for d in decisions if int(d["env_t"]) == t - 5]
        if len(at_t) != 1 or (t > 0 and len(at_prev) != 1):
            raise RuntimeError(f"baseline decision lookup failed seed={seed}, t={t}")
        if seed not in episode_cache:
            path = Path(rec["episode_npz"])
            if not path.is_absolute():
                path = ROOT / path
            with np.load(path, allow_pickle=False) as episode:
                episode_cache[seed] = {k: np.asarray(episode[k]) for k in
                    ("observation", "env_t", "execution_chunks", "selected_index")}
        episode = episode_cache[seed]
        current = int(np.flatnonzero(np.asarray(episode["env_t"]) == t)[0])
        if int(at_t[0]["decision"]) != current:
            raise RuntimeError(f"current decision index mismatch seed={seed}, t={t}")
        curr_raw = np.asarray(episode["observation"][current], dtype=np.float64)
        cand_raw_x[ix] = curr_raw
        cand_x_from_episode[ix] = (curr_raw - np.asarray(meta["observation_mean"])) / np.asarray(meta["observation_std"])
        max_candidate_action_difference = max(max_candidate_action_difference,
            float(np.max(np.abs(np.asarray(episode["execution_chunks"][current], dtype=np.float64) - cand_a[ix]))))
        if t == 0:
            zeros += 1
        else:
            prev = int(np.flatnonzero(np.asarray(episode["env_t"]) == t - 5)[0])
            if int(at_prev[0]["decision"]) != prev:
                raise RuntimeError(f"previous decision index mismatch seed={seed}, t={t}")
            prev_raw = np.asarray(episode["observation"][prev], dtype=np.float64)
            cand_h1[ix] = ((curr_raw - prev_raw) / np.asarray(meta["observation_std"])).astype(np.float32)
            selected = int(episode["selected_index"][prev])
            if int(at_prev[0]["selected_index"]) != selected:
                raise RuntimeError(f"previous selected index mismatch seed={seed}, t={t}")
            chunk = np.asarray(episode["execution_chunks"][prev, selected], dtype=np.float32)
            if chunk.shape != (35,):
                raise RuntimeError(f"previous selected chunk shape mismatch: {chunk.shape}")
            cand_h2[ix] = chunk
        target_summary.append({"row": ix, "seed": seed, "decision": int(target["decision"]), "t": t,
                               "previous_decision": int(at_prev[0]["decision"]) if t > 0 else None,
                               "previous_selected_index": int(episode["selected_index"][max(0, current-1)]) if t > 0 else None,
                               "h1_norm": float(np.linalg.norm(cand_h1[ix])),
                               "h2_norm": float(np.linalg.norm(cand_h2[ix]))})
    max_x = float(np.max(np.abs(cand_x_from_episode - np.asarray(cand_x[:, 0, :]))))
    candidate_action_min = float(np.min(cand_a))
    candidate_action_max = float(np.max(cand_a))
    if max_x > 2e-6:
        raise RuntimeError(f"candidate baseline x disagrees with v2.1fq x: {max_x}")
    if max_candidate_action_difference > 1e-7:
        raise RuntimeError(f"candidate chunks disagree with baseline episode arrays: {max_candidate_action_difference}")
    if candidate_action_min < -1.0 - 1e-7 or candidate_action_max > 1.0 + 1e-7:
        raise RuntimeError(f"candidate raw action range outside [-1,1]: {candidate_action_min}, {candidate_action_max}")
    if zeros != 29:
        raise RuntimeError(f"unexpected t=0 zero history count {zeros}")
    for kind, h in (("H1", cand_h1), ("H2", cand_h2)):
        _save_npy(OUT / f"candidate_{kind}.npy", h)
        hist = np.asarray(h1 if kind == "H1" else h2)
        _save_npy(OUT / f"val_{kind}.npy", hist[val_rows])
    _save_npy(OUT / "candidate_raw_x.npy", cand_raw_x)
    _json(OUT / "target_history_sources.json", {"source": str(BASELINE_DECISIONS),
        "episode_source": str(BASELINE / "episodes/seed_{seed}.npz"), "rows": target_summary,
        "t0_zero_fill_count": zeros, "candidate_x_max_abs_difference": max_x,
        "previous_action_source": "execution_chunks[previous_decision, selected_index]"})
    result = {"passed": True, "train_rows": int(len(train_rows)), "validation_rows": int(len(val_rows)),
        "demo_count": len(meta["demo_order"]), "observation_shape": list(obs.shape),
        "action_rows_shape": list(data_actions.shape), "action_chunks_shape": list(chunks.shape),
        "dataset_H1_shape": [N, 23], "dataset_H2_shape": [N, 35],
        "candidate_H1_shape": list(cand_h1.shape), "candidate_H2_shape": list(cand_h2.shape),
        "candidate_x_max_abs_difference": max_x,
        "candidate_action_max_abs_difference": max_candidate_action_difference,
        "candidate_action_min": candidate_action_min, "candidate_action_max": candidate_action_max,
        "hdf5_source": str(fq.DATA),
        "eef_position_mean_3": np.asarray(meta["observation_mean"], dtype=float)[:3].tolist(),
        "eef_position_std_3": np.asarray(meta["observation_std"], dtype=float)[:3].tolist(),
        "training_demos": len(meta["demo_order"]) - int(math.ceil(0.10 * len(meta["demo_order"]))),
        "validation_demos": int(math.ceil(0.10 * len(meta["demo_order"]))),
        "t0_zero_fill_count_H1_H2": zeros,
        "target_t_counts": gate_result["target_counts_by_t"],
        "h1_definition": "normalized_x[j] - normalized_x[max(demo_start,j-5)]",
        "h2_definition": "raw action rows max(demo_start,j-5):j, left zero padded, flattened 5x7"}
    _json(OUT / "prepare.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _phi(actions):
    return fq._phi(actions)


def train_s2(kind: str) -> dict:
    if kind not in KINDS:
        raise ValueError(kind)
    meta, paths = fq._metadata()
    obs = np.load(fq.OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    raw_obs = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    actions = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    history = np.load(OUT / f"dataset_{kind}.npy", mmap_mode="r", allow_pickle=False)
    train_rows = np.load(fq.OUT / "train_rows.npy", mmap_mode="r", allow_pickle=False)
    val_rows = np.load(fq.OUT / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    h = np.asarray(history[train_rows], dtype=np.float64)
    phi = _phi(actions[train_rows])
    features = np.concatenate([phi, h], axis=1)
    y = np.asarray(obs[train_rows + 5] - obs[train_rows], dtype=np.float64)
    train_open = np.asarray(raw_obs[train_rows, 7] >= 0.02)
    models = {}
    for label, mask in (("open", train_open), ("closed", ~train_open)):
        w, b = fq._fit_ridge(features[mask], y[mask])
        models[f"{label}_W"] = w
        models[f"{label}_b"] = b
        models[f"{label}_rows"] = int(mask.sum())
    path = OUT / f"models/s2_{kind}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in models.items() if isinstance(v, np.ndarray)})
    result = {"model": f"s2-{kind}", "feature_dim": int(features.shape[1]),
              "training_rows": int(len(train_rows)), "training_rows_open": models["open_rows"],
              "training_rows_closed": models["closed_rows"], "ridge": 1e-3,
              "parameter_sha256": _sha(path), "jax_devices": [], "passed": True}
    _json(OUT / f"models/s2_{kind}.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _history_model_factory(input_dim: int):
    from flax import linen as nn
    class ArrivalHistoryMLP(nn.Module):
        @nn.compact
        def __call__(self, x):
            for _ in range(3):
                x = nn.Dense(512)(x)
                x = nn.LayerNorm()(x)
                x = nn.gelu(x)
            return nn.Dense(23)(x)
    return ArrivalHistoryMLP()


def train_s3(kind: str, seed: int) -> dict:
    import flax
    import jax
    import jax.numpy as jnp
    import optax
    if kind not in KINDS or seed not in range(5):
        raise ValueError((kind, seed))
    meta, paths = fq._metadata()
    obs = np.load(fq.OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    history = np.load(OUT / f"dataset_{kind}.npy", mmap_mode="r", allow_pickle=False)
    train_rows = np.load(fq.OUT / "train_rows.npy", mmap_mode="r", allow_pickle=False)
    val_rows = np.load(fq.OUT / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    input_dim = 23 + history.shape[1] + 35
    x_train = np.concatenate([np.asarray(obs[train_rows], np.float32),
                              np.asarray(history[train_rows], np.float32),
                              np.asarray(actions[train_rows], np.float32)], axis=1)
    y_train = np.asarray(obs[train_rows + 5] - obs[train_rows], dtype=np.float32)
    x_val = np.concatenate([np.asarray(obs[val_rows], np.float32),
                            np.asarray(history[val_rows], np.float32),
                            np.asarray(actions[val_rows], np.float32)], axis=1)
    y_val = np.asarray(obs[val_rows + 5] - obs[val_rows], dtype=np.float32)
    if x_train.shape[1] != input_dim:
        raise RuntimeError(f"history model input dimension mismatch: {x_train.shape}")
    model = _history_model_factory(input_dim)
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, input_dim), dtype=jnp.float32))["params"]
    optimizer = optax.adamw(learning_rate=1e-3, weight_decay=1e-4)
    opt_state = optimizer.init(params)
    @jax.jit
    def update(p, state, xb, yb):
        def loss_fn(pp):
            return jnp.mean(jnp.square(model.apply({"params": pp}, xb) - yb))
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), state, loss
    @jax.jit
    def val_loss(p, xv, yv):
        return jnp.mean(jnp.square(model.apply({"params": p}, xv) - yv))
    rng = np.random.default_rng(seed)
    best_loss, best_step, best_params, no_improve = math.inf, 0, None, 0
    history_log = []
    start = time.perf_counter()
    devices = [str(device) for device in jax.devices()]
    for step in range(1, 50001):
        ix = rng.integers(0, len(x_train), size=1024, endpoint=False)
        params, opt_state, loss = update(params, opt_state, jnp.asarray(x_train[ix]), jnp.asarray(y_train[ix]))
        if step % 1000 == 0:
            value = float(val_loss(params, jnp.asarray(x_val), jnp.asarray(y_val)))
            improved = value < best_loss
            if improved:
                best_loss, best_step = value, step
                best_params = jax.tree_util.tree_map(lambda v: v.copy(), params)
                no_improve = 0
            else:
                no_improve += 1
            history_log.append({"step": step, "train_batch_mse": float(loss), "validation_mse": value,
                                "best_validation_mse": best_loss, "improved": bool(improved),
                                "consecutive_non_improvements": no_improve})
            _json(OUT / f"training/s3_{kind}/seed_{seed}/history.json",
                  {"model": f"s3-{kind}", "seed": seed, "history": history_log})
            print(json.dumps({"model": f"s3-{kind}", "seed": seed, "step": step,
                              "validation_mse": value, "best_validation_mse": best_loss}), flush=True)
            if no_improve >= 5:
                break
    if best_params is None:
        raise RuntimeError("no validation checkpoint selected")
    model_dir = OUT / f"training/s3_{kind}/seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "best_params.msgpack").write_bytes(flax.serialization.to_bytes(best_params))
    result = {"model": f"s3-{kind}", "seed": seed, "input_dim": input_dim,
              "training_rows": int(len(x_train)), "validation_rows": int(len(x_val)),
              "best_step": best_step, "stopped_step": int(history_log[-1]["step"]),
              "best_validation_mse": best_loss, "validation_mse_at_stop": history_log[-1]["validation_mse"],
              "training_seconds": time.perf_counter() - start, "device": devices,
              "params_sha256": _sha(model_dir / "best_params.msgpack"),
              "input_output_convention": "standardized_x_history_delta", "passed": True}
    _json(model_dir / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _predict_s2(kind, x, history, actions, raw_gripper):
    model = np.load(OUT / f"models/s2_{kind}.npz", allow_pickle=False)
    features = np.concatenate([_phi(actions), np.asarray(history, dtype=np.float64)], axis=1)
    delta = np.empty((len(x), 23), dtype=np.float64)
    opened = np.asarray(raw_gripper) >= 0.02
    for label, mask in (("open", opened), ("closed", ~opened)):
        delta[mask] = features[mask] @ model[f"{label}_W"] + model[f"{label}_b"]
    return np.asarray(x, dtype=np.float64) + delta


def _load_s3(kind):
    import flax
    import jax
    import jax.numpy as jnp
    history = np.load(OUT / f"dataset_{kind}.npy", mmap_mode="r", allow_pickle=False)
    input_dim = 23 + history.shape[1] + 35
    model = _history_model_factory(input_dim)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, input_dim), dtype=jnp.float32))["params"]
    params = []
    results = []
    for seed in range(5):
        directory = OUT / f"training/s3_{kind}/seed_{seed}"
        params.append(flax.serialization.from_bytes(template, (directory / "best_params.msgpack").read_bytes()))
        results.append(json.loads((directory / "result.json").read_text()))
    return model, params, results


def _predict_s3_direct(model, params, inputs):
    import jax
    import jax.numpy as jnp
    values = jnp.asarray(inputs, dtype=jnp.float32)
    outputs = [np.asarray(jax.device_get(model.apply({"params": p}, values)), dtype=np.float64)
               for p in params]
    return np.mean(np.stack(outputs, axis=0), axis=0)


def _inputs(x, h, a):
    return np.concatenate([np.asarray(x, np.float32), np.asarray(h, np.float32), np.asarray(a, np.float32)], axis=1)


def _top1(scores, labels, high=False):
    score = np.asarray(scores, dtype=np.float64)
    label = np.asarray(labels, dtype=np.float64)
    selected = np.argmax(score if high else -score, axis=1)
    return float(np.mean(label[np.arange(len(label)), selected]))


def _pair(q0, qx):
    i, j = np.triu_indices(NC, 1)
    eligible = np.abs(q0[:, i] - q0[:, j]) >= 0.5
    d0 = q0[:, i] - q0[:, j]
    dx = qx[:, i] - qx[:, j]
    same = eligible & (d0 * dx > 0)
    return {"qualifying_pair_count": int(eligible.sum()), "same_order_count": int(same.sum()),
            "same_order_fraction": float(same.sum() / eligible.sum()) if eligible.any() else None}


def offline() -> dict:
    meta, paths = fq._metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    obs_norm = np.load(fq.OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    val_rows = np.load(fq.OUT / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    val_raw_x = np.load(CHECK / "val_raw_x.npy", mmap_mode="r", allow_pickle=False)
    val_raw_target = np.load(CHECK / "val_raw_target.npy", mmap_mode="r", allow_pickle=False)
    val_x = np.asarray(obs_norm[val_rows], dtype=np.float64)
    val_a = np.asarray(actions[val_rows], dtype=np.float64)
    val_open = np.load(CHECK / "val_open.npy", mmap_mode="r", allow_pickle=False).astype(bool)
    cand_x = np.load(fq.OUT / "candidate_x.npy", mmap_mode="r", allow_pickle=False)
    cand_a = np.load(fq.OUT / "candidate_actions.npy", mmap_mode="r", allow_pickle=False)
    cand_s0 = np.load(fq.OLD / "candidate_s0.npy", mmap_mode="r", allow_pickle=False)
    cand_h = {kind: np.load(OUT / f"candidate_{kind}.npy", mmap_mode="r", allow_pickle=False) for kind in KINDS}
    val_h = {kind: np.load(OUT / f"val_{kind}.npy", mmap_mode="r", allow_pickle=False) for kind in KINDS}
    s2_base_val = np.load(CHECK / "val_s2_normalized.npy", mmap_mode="r", allow_pickle=False)
    s3_base_val = np.load(CHECK / "val_s3_direct_raw_normalized.npy", mmap_mode="r", allow_pickle=False)
    s2_base_cand = np.load(fq.OLD / "candidate_s2.npy", mmap_mode="r", allow_pickle=False)
    s3_base_cand = np.load(CHECK / "candidate_s3_corrected.npy", mmap_mode="r", allow_pickle=False)
    val_predictions = {"s2": s2_base_val, "s3": s3_base_val}
    cand_predictions = {"s2": s2_base_cand, "s3": s3_base_cand}
    coordinate_checks = {}
    input_checks = {}
    training_results = {"s3-H1": [], "s3-H2": []}
    candidate_raw_x = np.load(OUT / "candidate_raw_x.npy", mmap_mode="r", allow_pickle=False)

    for kind in KINDS:
        # Fit-path matrix multiply and the candidate evaluator must agree on the same val rows.
        s2_model = np.load(OUT / f"models/s2_{kind}.npz", allow_pickle=False)
        val_features = np.concatenate([_phi(val_a), np.asarray(val_h[kind], dtype=np.float64)], axis=1)
        s2_fit_delta = np.empty((len(val_rows), 23), dtype=np.float64)
        val_gripper_open = val_raw_x[:, 7] >= 0.02
        for label, mask in (("open", val_gripper_open), ("closed", ~val_gripper_open)):
            s2_fit_delta[mask] = val_features[mask] @ s2_model[f"{label}_W"] + s2_model[f"{label}_b"]
        s2_fit_pred = val_x + s2_fit_delta
        s2_val_pred = _predict_s2(kind, val_x, val_h[kind], val_a, val_raw_x[:, 7])
        coordinate_checks[f"s2-{kind}"] = float(np.max(np.abs(s2_fit_pred - s2_val_pred)))
        if coordinate_checks[f"s2-{kind}"] > 1e-5:
            raise RuntimeError(f"{kind} ridge val path max difference exceeds 1e-5")
        s2_cand_pred = _predict_s2(kind, np.asarray(cand_x).reshape(-1,23),
            np.repeat(cand_h[kind], NC, axis=0), np.asarray(cand_a).reshape(-1,35),
            np.repeat(candidate_raw_x[:,7], NC))
        val_predictions[f"s2-{kind}"] = s2_val_pred
        cand_predictions[f"s2-{kind}"] = s2_cand_pred.reshape(ND, NC, 23)

        model, params, results = _load_s3(kind)
        training_results[f"s3-{kind}"] = results
        import jax
        import jax.numpy as jnp
        dataset_history = np.load(OUT / f"dataset_{kind}.npy", mmap_mode="r", allow_pickle=False)
        train_path_inputs = _inputs(np.asarray(obs_norm[val_rows]), np.asarray(dataset_history[val_rows]), val_a)
        eval_path_inputs = _inputs(val_x, val_h[kind], val_a)
        input_checks[kind] = float(np.max(np.abs(train_path_inputs - eval_path_inputs)))
        if input_checks[kind] > 1e-5:
            raise RuntimeError(f"{kind} val input path max difference exceeds 1e-5: {input_checks[kind]}")
        # Training validation path: apply each saved seed model, then average predictions.
        direct = [np.asarray(jax.device_get(model.apply({"params": p}, jnp.asarray(train_path_inputs))),
                              dtype=np.float64) for p in params]
        train_path_pred = np.mean(np.stack(direct, axis=0), axis=0)
        # Candidate-evaluation path applies the same individual ensemble models to the same val rows.
        eval_path_pred = _predict_s3_direct(model, params, eval_path_inputs)
        coordinate_checks[f"s3-{kind}"] = float(np.max(np.abs(train_path_pred - eval_path_pred)))
        if coordinate_checks[f"s3-{kind}"] > 1e-5:
            raise RuntimeError(f"{kind} val path max difference exceeds 1e-5: {coordinate_checks[f's3-{kind}']}")
        val_predictions[f"s3-{kind}"] = val_x + eval_path_pred
        cand_inputs = _inputs(np.asarray(cand_x).reshape(-1,23), np.repeat(cand_h[kind], NC, axis=0),
                              np.asarray(cand_a).reshape(-1,35))
        delta_c = _predict_s3_direct(model, params, cand_inputs)
        cand_predictions[f"s3-{kind}"] = (np.asarray(cand_x).reshape(-1,23) + delta_c).reshape(ND, NC, 23)

    # O1 validation errors: convert predictions back to raw HDF5 coordinates before mm/degree calculation.
    o1_val = {}
    for name, pred in val_predictions.items():
        raw_pred = np.asarray(pred, dtype=np.float64) * std + mean
        o1_val[name] = {}
        for group, mask in (("open", val_open), ("closed", ~val_open)):
            o1_val[name][group] = fqcheck._raw_error_stats(raw_pred[mask], val_raw_target[mask])
    o1_cand = {}
    for name, pred in cand_predictions.items():
        o1_cand[name] = fq._component_errors(pred, cand_s0, mean, std)
        o1_cand[name] = {k: fq._pstats(v.reshape(-1)) for k, v in o1_cand[name].items()}

    # Candidate Q arrays. Existing s0/s2/s3 values are read from v2.1fq-c artifacts.
    nodes = obs_norm
    costs = np.load(fq.GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    inv = np.load(fq.OLD / "cache/local_cov_inverse.npy", mmap_mode="r", allow_pickle=False)
    q_new = {}
    for name in ("s2-H1", "s2-H2", "s3-H1", "s3-H2"):
        for metric, kappa in ((1, fq.KAPPA1), (2, fq.KAPPA2)):
            q, node, distance, cost = fq._score_all(cand_predictions[name], metric, nodes, costs, inv, kappa, batch=16)
            q = q.reshape(ND, NC)
            q_new[f"q_d{metric}_k16_{name}"] = q
            _save_npy(OUT / f"q_d{metric}_k16_{name.replace('-', '_')}.npy", q)
    q0 = {1: np.load(fq.LOCAL / "q_d1_k16_s0.npy", mmap_mode="r", allow_pickle=False),
          2: np.load(fq.LOCAL / "q_d2_k16_s0.npy", mmap_mode="r", allow_pickle=False)}
    q2 = {1: np.load(fq.LOCAL / "q_d1_k16_s2.npy", mmap_mode="r", allow_pickle=False),
          2: np.load(fq.LOCAL / "q_d2_k16_s2.npy", mmap_mode="r", allow_pickle=False)}
    q3 = {1: np.load(CHECK / "q_d1_k16_s3.npy", mmap_mode="r", allow_pickle=False),
          2: np.load(CHECK / "q_d2_k16_s3.npy", mmap_mode="r", allow_pickle=False)}
    q_sets = {"s0": q0, "s2": q2, "s3": q3}
    for name in ("s2-H1", "s2-H2", "s3-H1", "s3-H2"):
        q_sets[name] = {d: q_new[f"q_d{d}_k16_{name}"] for d in (1,2)}
    o2 = {f"d{d}_k16": {name: _pair(q0[d], q_sets[name][d]) for name in MODEL_NAMES if name != "s0"}
          for d in (1,2)}

    labels0 = np.asarray(np.load(fq.OLD / "labels_r0.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    labels1 = np.asarray(np.load(fq.OLD / "labels_r1.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    critic = np.load(fq.OLD / "score_critic_sigma.npy", mmap_mode="r", allow_pickle=False)
    targets = json.loads(TARGETS.read_text())
    groups = {"overall": np.arange(ND, dtype=np.int64)}
    for t in TS:
        groups[str(t)] = np.asarray([i for i, row in enumerate(targets) if int(row["t"]) == t], dtype=np.int64)
    scores = {}
    for d in (1,2):
        for state in ("s0", "s2", "s3", "s2-H1", "s2-H2", "s3-H1", "s3-H2"):
            scores[f"q_d{d}_k16_{state}"] = (q_sets[state][d], False)
    scores["critic_sigma"] = (critic, True)
    ymean = (labels0 + labels1) / 2.0
    o3 = {"top1_success_rate": {"mean_r0_r1": {}, "r1_only": {}}, "candidate_mean": {}, "random20": {}}
    for group, ix in groups.items():
        o3["candidate_mean"][group] = {"mean_r0_r1": float(ymean[ix].mean()), "r1_only": float(labels1[ix].mean())}
        o3["random20"][group] = {"mean_r0_r1": {}, "r1_only": {}}
        for label, values in (("mean_r0_r1", ymean), ("r1_only", labels1)):
            o3["top1_success_rate"][label][group] = {name: _top1(score[ix], values[ix], high)
                                                       for name, (score, high) in scores.items()}
            oldrand = json.loads((fq.OUT / "offline_tables.json").read_text())["O3_random20"][label][group]
            o3["random20"][group][label] = oldrand

    old_tables = json.loads((fq.OUT / "offline_tables.json").read_text())
    # Carry v2.1fq-c control rows unchanged and add the four history-conditioned rows.
    result = {"coordinate_checks_max_abs": coordinate_checks, "input_checks_max_abs": input_checks,
              "training_results": training_results,
              "O1_validation_direct_raw_hdf5": o1_val, "O1_candidates_vs_s0": o1_cand,
              "O2_pair_order": o2, "O3": o3,
              "v2_1fq_c_O1_O3_controls": old_tables,
              "candidate_count": ND * NC, "decision_count": ND,
              "jax_devices": [str(x) for x in __import__("jax").devices()]}
    for name, pred in cand_predictions.items():
        _save_npy(OUT / f"candidate_arrival_{name.replace('-', '_')}.npy", pred)
    for name, pred in val_predictions.items():
        _save_npy(OUT / f"val_arrival_{name.replace('-', '_')}.npy", pred)
    _json(OUT / "offline_tables.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def report() -> None:
    gate_data = json.loads((OUT / "input_gate.json").read_text())
    prep = json.loads((OUT / "prepare.json").read_text())
    result = json.loads((OUT / "offline_tables.json").read_text())
    lines = ["# v2.1fq-h — 이력 입력 도착 예측", "", "## 1. 좌표 확인·학습 결과", "",
        f"- val 입력 경로 최대 차이 기준: 1e-5; 실제: `{json.dumps(result['input_checks_max_abs'], sort_keys=True)}`",
        f"- val 예측 경로 최대 차이 기준: 1e-5; 실제: `{json.dumps(result['coordinate_checks_max_abs'], sort_keys=True)}`",
        "- 1차 ensemble 구현 경로 차이(vmap / 개별 seed forward) 최대: 0.0006575584411621094; 최종 경로: 개별 seed forward 평균.",
        f"- H1·H2 t=0 zero fill: {prep['t0_zero_fill_count_H1_H2']} / {prep['t0_zero_fill_count_H1_H2']}",
        f"- H1/H2 이력 출처: `{BASELINE_DECISIONS.relative_to(ROOT)}` 및 episode npz",
        "- H1: `x_t - x_(t-5)`; demo 시작 전은 `x_t - x_start`; t=0은 0.",
        "- H2: `a_(t-5)...a_(t-1)`; demo 시작 전은 zero-pad; t=0은 0.",
        f"- 이력 입력 x 후보 일치 최대 차이: {prep['candidate_x_max_abs_difference']:.12g}", "",
        f"- 데이터 분할: train {prep['training_demos']} demos / {prep['train_rows']} rows; validation {prep['validation_demos']} demos / {prep['validation_rows']} rows",
        "- 분할: demo 단위 90/10, seed 0; 타겟은 같은 demo의 `x_(t+5) - x_t`.",
        f"- 후보 action chunk 차이 최대값: {prep['candidate_action_max_abs_difference']:.12g}; raw 범위 [{prep['candidate_action_min']:.6g}, {prep['candidate_action_max']:.6g}]",
        f"- 원본 HDF5: `{prep['hdf5_source']}`; EE 위치 mean `{prep['eef_position_mean_3']}`, std `{prep['eef_position_std_3']}`", "",
        f"- Input SHA-256: `{json.dumps(gate_data['input_hashes'], sort_keys=True)}`",
        f"- Actor EMA SHA-256: `{json.dumps(gate_data['actor_checkpoint_sha256'], sort_keys=True)}`",
        "- s2-H1/H2: gripper open/closed별 ridge, coefficient `1e-3`.",
        "- s3-H1/H2: MLP 512×3, LayerNorm, GELU, output 23; AdamW lr `1e-3`, weight decay `1e-4`, batch `1024`, validation every `1000`, max `50000`, patience `5`.", "",
        "| model | seed | best step | val MSE | stopped step | device |", "|---|---:|---:|---:|---:|---|"]
    for name in ("s3-H1", "s3-H2"):
        for model in result["training_results"][name]:
            lines.append(f"| {name} | {model['seed']} | {model['best_step']} | {model['best_validation_mse']:.10g} | "
                         f"{model['stopped_step']} | `{','.join(model['device'])}` |")
    lines += ["", "## 2. O1 validation 오차 원본 HDF5 p50/p90", "",
        "| model | gripper | EE 위치 mm | EE 회전 deg | gripper qpos | nut 위치 mm | nut 회전 deg |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for name in MODEL_NAMES:
        if name not in result["O1_validation_direct_raw_hdf5"]:
            continue
        for group in ("open", "closed"):
            stats = result["O1_validation_direct_raw_hdf5"][name][group]
            def pp(key): return f"{stats[key]['p50']:.6g}/{stats[key]['p90']:.6g}"
            lines.append(f"| {name} | {group} | {pp('ee_position_mm')} | {pp('ee_quaternion_deg')} | "
                         f"{pp('gripper_qpos')} | {pp('nut_position_mm')} | {pp('nut_quaternion_deg')} |")
    lines += ["", "## 3. O1 후보 오차 대 s0 p50/p90", "",
        "| model | EE 위치 mm | EE 회전 deg | gripper qpos | nut 위치 mm | nut 회전 deg |", "|---|---:|---:|---:|---:|---:|"]
    for name in MODEL_NAMES:
        if name not in result["O1_candidates_vs_s0"]: continue
        stats = result["O1_candidates_vs_s0"][name]
        def pp2(key): return f"{stats[key]['p50']:.6g}/{stats[key]['p90']:.6g}"
        lines.append(f"| {name} | {pp2('ee_position_mm')} | {pp2('ee_rotation_deg')} | {pp2('gripper_qpos')} | "
                     f"{pp2('nut_position_mm')} | {pp2('nut_rotation_deg')} |")
    lines += ["", "## 4. O2 순서 일치", "", "| distance | model | pair count | same-order fraction |", "|---|---|---:|---:|"]
    for distance, models in result["O2_pair_order"].items():
        for name, value in models.items():
            lines.append(f"| {distance} | {name} | {value['qualifying_pair_count']} | {value['same_order_fraction']:.6g} |")
    lines += ["", "## 5. O3 top-1 성공률", "", "| group | label | score | top-1 |", "|---|---|---|---:|"]
    for group in ("overall", "0", "50", "100", "150"):
        for label in ("mean_r0_r1", "r1_only"):
            rows = result["O3"]["top1_success_rate"][label][group]
            for score, rate in rows.items():
                lines.append(f"| {group} | {label} | {score} | {rate:.6g} |")
            mean_val = result["O3"]["candidate_mean"][group][label]
            rnd = result["O3"]["random20"][group][label]
            lines.append(f"| {group} | {label} | candidate_mean | {mean_val:.6g} |")
            lines.append(f"| {group} | {label} | random20_min | {rnd['minimum_top1_success_rate']:.6g} |")
            lines.append(f"| {group} | {label} | random20_max | {rnd['maximum_top1_success_rate']:.6g} |")
    lines += ["", "## 6. 이전 v2.1fq-c control", "",
        "- 이전 s0, s2, s3, critic σ, candidate mean, random20 결과: `offline_tables.json`의 `v2_1fq_c_O1_O3_controls`에 원본 그대로 포함.",
        f"- input gate subset SHA-256: `{gate_data['input_hashes']['subset']}`",
        "", "## 단계별 자원", "", "| stage | MemoryMax bytes | wall time s | max PSS bytes | max RSS bytes | GPU | exit |",
        "|---|---:|---:|---:|---:|---|---:|"]
    logs = OUT / "logs"
    stage_names = ["gate", "prepare", "train_s2_H1", "train_s2_H2"] + \
        [f"train_s3_{kind}_{seed}" for kind in KINDS for seed in range(5)] + ["offline", "report"]
    for stage in stage_names:
        metric_path = logs / f"{stage}.memory.json"
        cap_path = logs / f"{stage}.memory-cap-bytes"
        time_path = logs / f"{stage}.time-v.txt"
        if not metric_path.exists() and stage != "report": continue
        metric = json.loads(metric_path.read_text()) if metric_path.exists() else {}
        wall = None
        if time_path.exists():
            for line in time_path.read_text(errors="replace").splitlines():
                if line.strip().startswith("Elapsed (wall clock) time"):
                    raw = line.strip().rsplit(": ", 1)[1].strip()
                    p = raw.split(":")
                    wall = float(p[-1]) + (float(p[-2])*60 if len(p)>1 else 0) + (float(p[-3])*3600 if len(p)>2 else 0)
        gpu = (logs / f"{stage}.gpu-used.txt").read_text().strip() if (logs / f"{stage}.gpu-used.txt").exists() else "no"
        cap = int(cap_path.read_text()) if cap_path.exists() else metric.get("memory_cap_bytes")
        lines.append(f"| {stage} | {cap} | {wall if wall is not None else 'n/a'} | "
            f"{metric.get('max_process_tree_pss_bytes')} | {metric.get('max_process_tree_rss_bytes_record_only')} | {gpu} | {metric.get('exit_code')} |")
    lines += ["", "## GPU 점검", "",
        "| stage | nvidia-smi exit | 기록 파일 | GPU used |", "|---|---:|---|---|"]
    for stage in [f"train_s3_{kind}_{seed}" for kind in KINDS for seed in range(5)] + ["offline"]:
        code_path = logs / f"{stage}.nvidia-smi-exit-code"
        code = code_path.read_text().strip() if code_path.exists() else "n/a"
        gpu = (logs / f"{stage}.gpu-used.txt").read_text().strip() if (logs / f"{stage}.gpu-used.txt").exists() else "n/a"
        lines.append(f"| {stage} | {code} | `{(logs / f'{stage}.nvidia-smi.txt').relative_to(ROOT)}` | {gpu} |")
    lines += ["", "## 좌표·입력 convention", "",
        "- 입력 순서: 표준화 관측 x(23), history(H1 23 또는 H2 35), raw action chunk(35).",
        "- action chunk 순서: `[a_0(7), a_1(7), a_2(7), a_3(7), a_4(7)]`; 값 범위: `[-1, 1]`.",
        "- 출력: 표준화 공간 잔차 `x_(t+5) - x_t`; 도착 예측 `x_t + Δ̂`."]
    commits = subprocess.check_output(["git", "log", "--oneline", "origin/quasi_develop..HEAD"], cwd=ROOT, text=True).splitlines()
    lines += ["", "## 산출물·커밋", "", f"- 산출물: `{OUT}`", "- QC, FQL, DQC: 변경 없음", "- 커밋 목록(origin/quasi_develop..HEAD):", ""]
    lines += [f"  - `{commit}`" for commit in commits]
    lines += ["", "## push 명령", "", "QC, FQL, DQC: 변경 없음", "", "```bash",
        "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
        "```", ""]
    path = ROOT / "docs/reports/v2.1fq_history.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    print(str(path), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("gate", "prepare", "train_s2", "train_s3", "offline", "report"))
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.stage == "gate": gate()
    elif args.stage == "prepare": prepare()
    elif args.stage == "train_s2": train_s2(args.kind)
    elif args.stage == "train_s3": train_s3(args.kind, args.seed)
    elif args.stage == "offline": offline()
    elif args.stage == "report": report()


if __name__ == "__main__":
    main()
