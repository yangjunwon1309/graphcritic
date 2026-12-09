#!/usr/bin/env python3
"""Kitchen partial port of the v2.1pm inverse-goal flow pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]
import numpy as np
import v21pf_flow as pf

BASE = ROOT / "outputs/kitchen/v21k/partial"
TRAIN = BASE / "train_graph"
RAW = TRAIN / "raw"
OUT = ROOT / "outputs/kitchen/v21kp"
DATA = OUT / "data"
CANDIDATES = OUT / "candidates"
INVERSE = OUT / "inverse"
BOUNDARY = OUT / "boundary"
LABELS = OUT / "labels_mix"
FLOW = OUT / "flow"
ONLINE = OUT / "online"
EVAL = OUT / "eval"
LOGS = OUT / "logs"
RUN_LOGS = OUT / "run_logs"
REPORT = ROOT / "docs/reports/v2.1kp_kitchen.md"
SCREEN_REPORT = ROOT / "docs/reports/v2.1kp_screen.md"
KB_REPORT = ROOT / "docs/reports/v2.1kb.md"
PROGRESS = ROOT / "docs/reports/v2.1kp_progress.md"
KITCHEN_PY = ROOT / "experiments/kitchen_env/.pixi/envs/default/bin/python"
DATASET_ID = "D4RL/kitchen/partial-v2"
TARGET_TASKS = ("microwave", "kettle", "light switch", "slide cabinet")
WINDOW = 5
OBS_DIM = 59
X_DIM = 28
V_DIM = 25
S_DIM = 53
Z_DIM = 9
ACTION_DIM = 9
ACTION_CHUNK_DIM = 45
TABLE_K = 16
FLOW_COND_DIM = 63
FLOW_STEPS = 10
FLOW_BATCH = 256
FLOW_TOTAL_STEPS = 300_000
FLOW_CHECKPOINTS = tuple(range(50_000, 300_001, 50_000))
FLOW_LABELS = {step: f"{step // 1000}k" for step in FLOW_CHECKPOINTS}
FINE_TUNE_STEPS = 20_000
LABEL_BLOCK = 2048
SEEDS_S1 = tuple(range(1000, 1050))
SEEDS_S2 = tuple(range(1050, 1100))
SEEDS_SCREEN = tuple(range(0, 50))
COLLECT_SEEDS = {1: tuple(range(2000, 2050)), 2: tuple(range(2050, 2100))}
MAX_STEPS = 450
SCORE_CUTOFF = 280
BONUS_THRESH = 0.3
TAU_K = None
KAPPA_K = None
KAPPA_Z = None
_RUNTIME = {}


def _jsonable(value):
    if isinstance(value, dict): return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray): return _jsonable(value.tolist())
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.bool_): return bool(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else ("inf" if x > 0 else "-inf" if x < 0 else None)
    return value


def _write(path: Path, value, *, replace=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_jsonable(value), sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _read_jsonl(path: Path):
    if not Path(path).is_file(): return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _stats(values, *, block=8192):
    total = np.zeros(values.shape[1], dtype=np.float64)
    squares = np.zeros_like(total)
    count = 0
    for lo in range(0, len(values), block):
        x = np.asarray(values[lo:lo + block], dtype=np.float64)
        total += np.sum(x, axis=0, dtype=np.float64)
        squares += np.sum(x * x, axis=0, dtype=np.float64)
        count += len(x)
    mean = total / max(count, 1)
    std = np.sqrt(np.maximum(squares / max(count, 1) - mean * mean, 0.0))
    zero = np.flatnonzero(std < 1e-8).tolist()
    std[std < 1e-8] = 1.0
    return mean, std, zero


def _quat_wxyz_to_mat(quat):
    from v21gf_can2_geometry import quat_to_mat
    q = np.asarray(quat, dtype=np.float64)
    return quat_to_mat(q[..., [1, 2, 3, 0]])


def _rot6d(rotation):
    r = np.asarray(rotation, dtype=np.float64)
    return np.concatenate((r[..., :, 0], r[..., :, 1]), axis=-1)


def _log_rotation(rotation):
    from scipy.spatial.transform import Rotation
    r = np.asarray(rotation, dtype=np.float64)
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(*r.shape[:-2], 3)


def _xk(observation):
    """EDA's 26 components with the kettle wxyz quaternion replaced by rot6d."""
    o = np.asarray(observation, dtype=np.float64)
    single = o.ndim == 1
    o = np.atleast_2d(o)
    # KitchenEnv qpos indices are offset by 9 in the 59D observation.
    pieces = [o[:, 0:9], o[:, 20:22], o[:, 24:26], o[:, 26:28], o[:, 28:29],
              o[:, 29:31], o[:, 31:32], o[:, 32:35]]
    kettle = _quat_wxyz_to_mat(o[:, 35:39])
    pieces.append(_rot6d(kettle))
    result = np.concatenate(pieces, axis=1)
    if result.shape[1] != X_DIM:
        raise RuntimeError(f"Kitchen x_K dimension is {result.shape[1]}, expected {X_DIM}")
    return result[0] if single else result


def _velocity(current, previous):
    cur = np.asarray(current, dtype=np.float64)
    single = cur.ndim == 1
    cur = np.atleast_2d(cur)
    if previous is None:
        result = np.zeros((len(cur), V_DIM), dtype=np.float64)
        return result[0] if single else result
    prev = np.asarray(previous, dtype=np.float64)
    prev = np.atleast_2d(prev)
    linear = _xk(cur)[:, :22] - _xk(prev)[:, :22]
    rc, rp = _quat_wxyz_to_mat(cur[:, 35:39]), _quat_wxyz_to_mat(prev[:, 35:39])
    angular = _log_rotation(rc @ np.swapaxes(rp, -1, -2))
    result = np.concatenate((linear, angular), axis=1)
    return result[0] if single else result


def _z_raw(source, target):
    src, tgt = np.broadcast_arrays(np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64))
    return np.concatenate((tgt[..., 0:7] - src[..., 0:7], tgt[..., 7:9]), axis=-1)


def _normal(values, mean, std):
    return ((np.asarray(values, dtype=np.float64) - np.asarray(mean, dtype=np.float64)) /
            np.asarray(std, dtype=np.float64)).astype(np.float32)


def _feature_indices():
    return np.r_[0:9, 18:39].astype(np.int64)


def _input_gate():
    required = {
        "minari_hdf5": Path.home() / ".minari/datasets/D4RL/kitchen/partial-v2/data/main_data.hdf5",
        # The v2.1k EDA graph artifacts live directly under `partial/`
        # (graph.json, edges_augmented.npy, node_rows.npy, ...), not in a
        # nested `partial/graph/` directory.
        "EDA_graph_dir": BASE,
        "raw_observations": RAW / "observations.npy",
        "raw_actions": RAW / "actions.npy",
        "row_observations": TRAIN / "observations.npy",
        "row_actions": TRAIN / "actions.npy",
        "cost_steps": TRAIN / "cost_steps.npy",
        "goal_frames": TRAIN / "goal_frames.npy",
        "kitchen_env_pix": ROOT / "experiments/kitchen_env/pixi.toml",
        "kitchen_env_python": KITCHEN_PY,
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("required Kitchen inputs missing: " + "; ".join(missing))
    record = {"required_paths": {k: str(v) for k, v in required.items()}, "missing": [],
              "source_sha256": {k: _sha(v) for k, v in required.items()
                                if k in ("minari_hdf5", "cost_steps")},
              "exists": {k: True for k in required}}
    _write(OUT / "input.json", record)
    return record


def _cross_demo_rank16(features, demos, selected, rank=16):
    import jax
    import jax.numpy as jnp
    features = np.asarray(features, dtype=np.float32)
    demos = np.asarray(demos, dtype=np.int32)
    selected = np.asarray(selected, dtype=np.int64)
    device_features = jnp.asarray(features, dtype=jnp.float32)
    device_demo = jnp.asarray(demos, dtype=jnp.int32)
    norm = jnp.sum(device_features * device_features, axis=1)

    @jax.jit
    def top(q, qdemo):
        d2 = (jnp.sum(q * q, axis=1, keepdims=True) + norm[None, :]
              - 2.0 * jnp.matmul(q, device_features.T, precision="highest"))
        d2 = jnp.maximum(d2, 0.0)
        d2 = jnp.where(qdemo[:, None] == device_demo[None, :], jnp.inf, d2)
        return jax.lax.top_k(-d2, rank + 16)[1]

    result = np.empty(len(selected), dtype=np.float64)
    for start in range(0, len(selected), 128):
        rows = selected[start:start + 128]
        candidate_ids = np.asarray(top(jnp.asarray(features[rows]), jnp.asarray(demos[rows])))
        exact = np.linalg.norm(features[rows, None, :].astype(np.float64) -
                               features[candidate_ids].astype(np.float64), axis=2)
        for i, row in enumerate(rows):
            order = np.lexsort((candidate_ids[i], exact[i]))
            result[start + i] = exact[i, order[rank - 1]]
    jax.block_until_ready(device_features)
    return result


def _candidate_table(o_bar, costs, offsets):
    from v21gf_candidates import CandTable, save_candidate_table
    row = np.arange(len(o_bar), dtype=np.int64)
    table_rows, succ_rows = [], []
    for lo0, hi0 in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo0), int(hi0)
        if hi - lo <= WINDOW:
            continue
        ids = np.arange(lo, hi - WINDOW, dtype=np.int64)
        succ = ids + WINDOW
        keep = np.isfinite(costs[succ])
        table_rows.append(ids[keep]); succ_rows.append(succ[keep])
    rows = np.concatenate(table_rows) if table_rows else np.empty(0, dtype=np.int64)
    succ = np.concatenate(succ_rows) if succ_rows else np.empty(0, dtype=np.int64)
    table = CandTable(cand_index=rows, cand_onew=np.asarray(o_bar[rows], dtype=np.float32),
                      cand_C_self=np.asarray(costs[rows], dtype=np.float64),
                      cand_C_succ=np.asarray(costs[succ], dtype=np.float64),
                      cand_succ_index=succ, cand_is_online=np.zeros(len(rows), dtype=bool),
                      kappa=None)
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    digest = save_candidate_table(table, CANDIDATES / "table.npz")
    return table, {"rows": int(len(rows)), "sha256": digest,
                   "eligible_rule": "j+5 in same retained episode and C(j+5) finite"}


def _kp_data():
    started = time.perf_counter()
    _input_gate()
    obs = np.load(TRAIN / "observations.npy", mmap_mode="r", allow_pickle=False)
    acts = np.load(TRAIN / "actions.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(TRAIN / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(TRAIN / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    goal_frames = np.load(TRAIN / "goal_frames.npy", mmap_mode="r", allow_pickle=False)
    n = len(obs)
    DATA.mkdir(parents=True, exist_ok=True)
    x_mm = np.lib.format.open_memmap(DATA / "xK.npy", mode="w+", dtype=np.float32, shape=(n, X_DIM))
    v_mm = np.lib.format.open_memmap(DATA / "velocity.npy", mode="w+", dtype=np.float32, shape=(n, V_DIM))
    z_mm = np.lib.format.open_memmap(DATA / "z_raw.npy", mode="w+", dtype=np.float32, shape=(n, Z_DIM))
    chunks = np.lib.format.open_memmap(DATA / "action_chunks.npy", mode="w+", dtype=np.float32,
                                       shape=(n, ACTION_CHUNK_DIM))
    pair_valid = np.zeros(n, dtype=np.bool_)
    demo_ids = np.empty(n, dtype=np.int32)
    row_demo_offsets = np.asarray(offsets, dtype=np.int64)
    for demo, (lo0, hi0) in enumerate(zip(offsets[:-1], offsets[1:])):
        lo, hi = int(lo0), int(hi0)
        current = np.asarray(obs[lo:hi], dtype=np.float64)
        x = _xk(current)
        x_mm[lo:hi] = x.astype(np.float32)
        v = np.zeros((hi - lo, V_DIM), dtype=np.float64)
        if hi - lo > 1:
            v[1:] = _velocity(current[1:], current[:-1])
        v_mm[lo:hi] = v.astype(np.float32)
        demo_ids[lo:hi] = demo
        if hi - lo > WINDOW:
            ids = np.arange(lo, hi - WINDOW, dtype=np.int64)
            pair_valid[ids] = True
            z_mm[ids] = _z_raw(obs[ids], obs[ids + WINDOW]).astype(np.float32)
            chunks[ids] = np.asarray(acts[ids[:, None] + np.arange(WINDOW)], dtype=np.float32).reshape(-1, ACTION_CHUNK_DIM)
        if hi > hi - WINDOW:
            ids = np.arange(max(lo, hi - WINDOW), hi, dtype=np.int64)
            if len(ids):
                safe = np.minimum(ids[:, None] + np.arange(WINDOW), hi - 1)
                chunks[ids] = np.asarray(acts[safe], dtype=np.float32).reshape(-1, ACTION_CHUNK_DIM)
    for array in (x_mm, v_mm, z_mm, chunks): array.flush()
    np.save(DATA / "pair_valid.npy", pair_valid, allow_pickle=False)
    np.save(DATA / "demo_ids.npy", demo_ids, allow_pickle=False)
    np.save(DATA / "demo_offsets.npy", row_demo_offsets, allow_pickle=False)
    x = np.load(DATA / "xK.npy", mmap_mode="r", allow_pickle=False)
    vel = np.load(DATA / "velocity.npy", mmap_mode="r", allow_pickle=False)
    z = np.load(DATA / "z_raw.npy", mmap_mode="r", allow_pickle=False)
    pair_rows = np.flatnonzero(pair_valid)
    mu_T, sigma_T, zero_T = _stats(x)
    s_raw = np.lib.format.open_memmap(DATA / "state_raw.npy", mode="w+", dtype=np.float32,
                                      shape=(n, X_DIM + V_DIM))
    for lo in range(0, n, 8192):
        hi = min(n, lo + 8192)
        s_raw[lo:hi] = np.concatenate((x[lo:hi], vel[lo:hi]), axis=1)
    s_raw.flush()
    mu_s, sigma_s, zero_s = _stats(s_raw)
    mu_z, sigma_z, zero_z = _stats(z[pair_rows])
    pos_idx = _feature_indices()
    raw_pos = np.asarray(obs[:, pos_idx], dtype=np.float64)
    mu_p, sigma_p, zero_p = _stats(raw_pos)
    tbar = np.lib.format.open_memmap(DATA / "o_bar.npy", mode="w+", dtype=np.float32, shape=(n, X_DIM))
    sbar = np.lib.format.open_memmap(DATA / "s_bar.npy", mode="w+", dtype=np.float32, shape=(n, S_DIM))
    zbar = np.lib.format.open_memmap(DATA / "z_bar.npy", mode="w+", dtype=np.float32, shape=(n, Z_DIM))
    for lo in range(0, n, 8192):
        hi = min(n, lo + 8192)
        tbar[lo:hi] = _normal(x[lo:hi], mu_T, sigma_T)
        sbar[lo:hi] = _normal(s_raw[lo:hi], mu_s, sigma_s)
        zbar[lo:hi] = _normal(z[lo:hi], mu_z, sigma_z)
    tbar.flush(); sbar.flush(); zbar.flush()

    kappa_values = []
    zscale = np.asarray(sigma_z, dtype=np.float64)
    for lo in range(0, len(pair_rows), 8192):
        rows = pair_rows[lo:lo + 8192]
        delta = np.asarray(tbar[rows + WINDOW], dtype=np.float64) - np.asarray(tbar[rows], dtype=np.float64)
        norm = np.linalg.norm(delta, axis=1)
        keep = norm > 1e-8
        if np.any(keep): kappa_values.append(5.0 / norm[keep])
    kappa_K = float(np.median(np.concatenate(kappa_values)))
    kz_values = []
    for lo in range(0, len(pair_rows), 8192):
        rows = pair_rows[lo:lo + 8192]
        diff = np.asarray(z[rows], dtype=np.float64) - np.column_stack((
            np.zeros((len(rows), 7)), np.asarray(obs[rows, 7:9], dtype=np.float64)))
        norm = np.linalg.norm(diff / zscale[None, :], axis=1)
        keep = norm > 1e-8
        if np.any(keep): kz_values.append(5.0 / norm[keep])
    kappa_Z = float(np.median(np.concatenate(kz_values)))

    sample = np.random.default_rng(0).choice(n, size=min(5000, n), replace=False)
    tau_samples = _cross_demo_rank16(tbar, demo_ids, sample, rank=16)
    tau_K = float(np.percentile(tau_samples, 90))

    perturb_rows = np.random.default_rng(0).choice(n, size=min(10_000, n), replace=False)
    eps_noise = np.random.default_rng(1).normal(size=(len(perturb_rows), len(pos_idx)))
    original = np.asarray(obs[perturb_rows], dtype=np.float64)
    pos = (original[:, pos_idx] - mu_p) / sigma_p
    base_t = np.asarray(tbar[perturb_rows], dtype=np.float64)
    sigma = 0.1
    correction = []
    for iteration in range(6):
        changed = original.copy()
        changed[:, pos_idx] = (pos + sigma * eps_noise) * sigma_p + mu_p
        moved_t = _normal(_xk(changed), mu_T, sigma_T).astype(np.float64)
        distance = np.linalg.norm(moved_t - base_t, axis=1)
        median_step = float(np.percentile(kappa_K * distance, 50))
        correction.append({"iteration": iteration, "sigma": float(sigma),
                           "median_kappa_distance": median_step})
        if abs(median_step - 5.0) <= 0.1:
            break
        if median_step <= 0:
            break
        sigma *= 5.0 / median_step

    _candidate_table(tbar, costs, offsets)
    constants = {
        "mu_T": mu_T.tolist(), "sigma_T": sigma_T.tolist(), "mu_s": mu_s.tolist(),
        "sigma_s": sigma_s.tolist(), "mu_z": mu_z.tolist(), "sigma_z": sigma_z.tolist(),
        "mu_p": mu_p.tolist(), "sigma_p_dim": sigma_p.tolist(),
        "tau_K": tau_K, "kappa_K": kappa_K, "kappa_z": kappa_Z,
        "perturb_sigma": float(sigma), "perturb_sigma_calibration": correction,
        "perturbation_rows_seed": 0, "perturbation_noise_seed": 1,
        "dimension_counts": {"x_K": X_DIM, "velocity": V_DIM, "o_bar": X_DIM,
            "s_bar": S_DIM, "z": Z_DIM, "flow_condition": FLOW_COND_DIM,
            "flow_target": Z_DIM, "inverse_input": S_DIM + Z_DIM,
            "inverse_action_chunk": ACTION_CHUNK_DIM},
        "std_replaced_with_one": {"T": zero_T, "s": zero_s, "z": zero_z, "p": zero_p},
        "train_rows": int(n), "pair_rows": int(len(pair_rows)),
        "episodes": int(len(offsets) - 1), "goal_episode_count": int(np.count_nonzero(goal_frames >= 0)),
        "goal_frames": np.asarray(goal_frames, dtype=np.int32).tolist(),
        "dataset_window": WINDOW, "rho": 0.01, "epsilon": 1e-6,
        "solve_K": 60, "solve_sigma": 0.1,
        "input_files": {"observations": str(TRAIN / "observations.npy"),
            "actions": str(TRAIN / "actions.npy"), "cost_steps": str(TRAIN / "cost_steps.npy"),
            "goal_frames": str(TRAIN / "goal_frames.npy")},
        "seconds": time.perf_counter() - started,
    }
    _write(OUT / "constants.json", constants)
    table_meta = json.loads((CANDIDATES / "table.npz.sha256").read_text()) if False else None
    result = {"passed": True, "rows": int(n), "pair_rows": int(len(pair_rows)),
        "candidate_rows": int(len(np.load(CANDIDATES / "table.npz", allow_pickle=False)["cand_index"])),
        "tau_K": tau_K, "kappa_K": kappa_K, "kappa_z": kappa_Z,
        "perturb_sigma": float(sigma), "perturb_sigma_calibration": correction,
        "seconds": time.perf_counter() - started,
        "constants_sha256": _sha(OUT / "constants.json"),
        "candidate_table_sha256": (CANDIDATES / "table.npz.sha256").read_text().strip()}
    _write(DATA / "summary.json", result)
    return result


def _inverse_model():
    from flax import linen as nn
    class InverseMLP(nn.Module):
        @nn.compact
        def __call__(self, x):
            for _ in range(3):
                x = nn.Dense(512)(x)
                x = nn.LayerNorm()(x)
                x = nn.gelu(x)
            return nn.Dense(ACTION_CHUNK_DIM)(x)
    return InverseMLP()


def _boundary_model():
    from flax import linen as nn
    class BoundaryMLP(nn.Module):
        @nn.compact
        def __call__(self, x):
            for _ in range(3):
                x=nn.Dense(512)(x)
                x=nn.LayerNorm()(x)
                x=nn.gelu(x)
            return nn.Dense(1)(x)[...,0]
    return BoundaryMLP()


def _binary_auc(labels, scores):
    labels=np.asarray(labels,dtype=bool);scores=np.asarray(scores,dtype=np.float64)
    positives=int(np.count_nonzero(labels));negatives=len(labels)-positives
    if positives==0 or negatives==0:return None
    order=np.argsort(scores,kind="mergesort");sorted_scores=scores[order]
    ranks=np.arange(1,len(scores)+1,dtype=np.float64)
    lo=0
    while lo<len(order):
        hi=lo+1
        while hi<len(order) and sorted_scores[hi]==sorted_scores[lo]:hi+=1
        if hi-lo>1:ranks[lo:hi]=(lo+1+hi)/2.0
        lo=hi
    positive_rank_sum=float(np.sum(ranks[labels[order]],dtype=np.float64))
    return (positive_rank_sum-positives*(positives+1)/2)/(positives*negatives)


def _boundary_metrics(labels, logits, exit_mask=None):
    labels=np.asarray(labels,dtype=bool);logits=np.asarray(logits,dtype=np.float64)
    pred=logits>=0.0
    pos=labels;neg=~labels
    result={"bce":float(np.mean(np.logaddexp(0.0,logits)-labels*logits)),
        "auc":_binary_auc(labels,logits),
        "positive_accuracy":float(np.mean(pred[pos]==labels[pos])) if np.any(pos) else None,
        "negative_accuracy":float(np.mean(pred[neg]==labels[neg])) if np.any(neg) else None,
        "accuracy":float(np.mean(pred==labels)) if len(labels) else None,
        "positive_count":int(np.count_nonzero(pos)),"negative_count":int(np.count_nonzero(neg))}
    if exit_mask is not None:
        exit_mask=np.asarray(exit_mask,dtype=bool)
        result["exit_pair_accuracy"]=float(np.mean(pred[exit_mask]==labels[exit_mask])) if np.any(exit_mask) else None
        result["exit_pair_count"]=int(np.count_nonzero(exit_mask))
    return result


def _kb_train():
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    started=time.perf_counter()
    pair_valid=np.load(DATA/"pair_valid.npy",mmap_mode="r",allow_pickle=False)
    demo_ids=np.load(DATA/"demo_ids.npy",mmap_mode="r",allow_pickle=False)
    offsets=np.load(DATA/"demo_offsets.npy",mmap_mode="r",allow_pickle=False)
    states=np.load(DATA/"s_bar.npy",mmap_mode="r",allow_pickle=False)
    goals=np.load(DATA/"z_bar.npy",mmap_mode="r",allow_pickle=False)
    costs=np.load(TRAIN/"cost_steps.npy",mmap_mode="r",allow_pickle=False)
    rows=np.flatnonzero(pair_valid)
    labels=np.isfinite(costs[rows+WINDOW])
    exit_mask=np.isfinite(costs[rows]) & ~labels
    order=np.random.default_rng(0).permutation(len(offsets)-1)
    val_demo_count=int(round(0.10*(len(offsets)-1)))
    val_demos=np.zeros(len(offsets)-1,dtype=bool);val_demos[order[:val_demo_count]]=True
    is_val=val_demos[np.asarray(demo_ids[rows],dtype=np.int64)]
    train_rows=rows[~is_val];val_rows=rows[is_val]
    train_labels=labels[~is_val];val_labels=labels[is_val]
    val_exit=exit_mask[is_val]
    positive_count=int(np.count_nonzero(train_labels));negative_count=len(train_labels)-positive_count
    if positive_count==0 or negative_count==0:raise RuntimeError("boundary training requires positive and negative pairs")
    class_weights=np.where(train_labels,len(train_labels)/(2.0*positive_count),
                           len(train_labels)/(2.0*negative_count)).astype(np.float32)
    model=_boundary_model();optimizer=optax.adamw(learning_rate=1e-3)
    params=model.init(jax.random.PRNGKey(0),jnp.zeros((1,S_DIM+Z_DIM),jnp.float32))["params"]
    opt_state=optimizer.init(params);rng=np.random.default_rng(0)
    val_x=np.concatenate((np.asarray(states[val_rows],np.float32),np.asarray(goals[val_rows],np.float32)),axis=1)
    val_y=np.asarray(val_labels,np.float32)
    val_weight=np.where(val_labels,len(val_labels)/(2.0*max(1,int(np.count_nonzero(val_labels)))),
        len(val_labels)/(2.0*max(1,int(np.count_nonzero(~val_labels))))).astype(np.float32)
    val_x_device=jnp.asarray(val_x);val_y_device=jnp.asarray(val_y);val_weight_device=jnp.asarray(val_weight)
    @jax.jit
    def update(params,opt_state,xb,yb,wb):
        def loss_fn(p):
            logits=model.apply({"params":p},xb)
            return jnp.mean(optax.sigmoid_binary_cross_entropy(logits,yb)*wb)
        loss,grads=jax.value_and_grad(loss_fn)(params)
        updates,opt_state=optimizer.update(grads,opt_state,params)
        return optax.apply_updates(params,updates),opt_state,loss
    @jax.jit
    def predict(p,x):return model.apply({"params":p},x)
    records=[];best_loss=math.inf;best_step=0;best_params=None;best_logits=None
    for step in range(1,20_001):
        selected=rng.integers(0,len(train_rows),size=256)
        batch_rows=train_rows[selected]
        xb=np.concatenate((np.asarray(states[batch_rows],np.float32),
                           np.asarray(goals[batch_rows],np.float32)),axis=1)
        params,opt_state,loss=update(params,opt_state,jnp.asarray(xb),
                                     jnp.asarray(train_labels[selected],jnp.float32),
                                     jnp.asarray(class_weights[selected]))
        if step%1000:continue
        logits=np.asarray(predict(params,val_x_device),np.float64)
        per_example_bce=np.logaddexp(0.0,logits)-val_labels*logits
        unweighted_bce=float(np.mean(per_example_bce))
        balanced_bce=float(np.mean(per_example_bce*val_weight))
        metrics=_boundary_metrics(val_labels,logits,val_exit)
        records.append({"step":step,"train_weighted_bce":float(loss),"validation_bce":balanced_bce,
                        "validation_bce_unweighted":unweighted_bce,
                        "validation_auc":metrics["auc"]})
        print(f"KB_train step={step}/20000 validation_bce={balanced_bce:.8g} auc={metrics['auc']}",flush=True)
        if balanced_bce<best_loss:
            best_loss=balanced_bce;best_step=step
            best_params=jax.tree_util.tree_map(lambda x:x.copy(),params);best_logits=logits.copy()
    if best_params is None:raise RuntimeError("boundary classifier produced no validation checkpoint")
    BOUNDARY.mkdir(parents=True,exist_ok=True)
    model_path=BOUNDARY/"b.msgpack";model_path.write_bytes(serial.to_bytes(jax.device_get(best_params)))
    metrics=_boundary_metrics(val_labels,best_logits,val_exit)
    result={"pairs":int(len(rows)),"positive_pairs":int(np.count_nonzero(labels)),
        "negative_pairs":int(np.count_nonzero(~labels)),"boundary_exit_pairs":int(np.count_nonzero(exit_mask)),
        "train_pairs":int(len(train_rows)),"validation_pairs":int(len(val_rows)),
        "train_demos":int(np.count_nonzero(~val_demos)),"validation_demos":int(val_demo_count),
        "best_step":int(best_step),"best_validation_bce":float(best_loss),
        "validation":metrics,"class_weights":{"positive":float(len(train_labels)/(2*positive_count)),
            "negative":float(len(train_labels)/(2*negative_count))},
        "training_steps":20000,"batch_size":256,"seed":0,"seconds":time.perf_counter()-started,
        "checkpoint_sha256":_sha(model_path),"history":records,"devices":[str(d) for d in jax.devices()]}
    _write(BOUNDARY/"train.json",result)
    return result


def _inverse_input_array(rows):
    x = np.load(DATA / "s_bar.npy", mmap_mode="r", allow_pickle=False)
    z = np.load(DATA / "z_bar.npy", mmap_mode="r", allow_pickle=False)
    return np.concatenate((np.asarray(x[rows], dtype=np.float32),
                           np.asarray(z[rows], dtype=np.float32)), axis=1)


def _kp_inverse():
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    started = time.perf_counter()
    offsets = np.load(DATA / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    demo_ids = np.load(DATA / "demo_ids.npy", mmap_mode="r", allow_pickle=False)
    pair_valid = np.load(DATA / "pair_valid.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(DATA / "action_chunks.npy", mmap_mode="r", allow_pickle=False)
    rows = np.flatnonzero(pair_valid)
    rng_split = np.random.default_rng(0)
    demo_order = rng_split.permutation(len(offsets) - 1)
    val_demo_count = int(round(0.10 * (len(offsets) - 1)))
    val_demo = np.zeros(len(offsets) - 1, dtype=bool)
    val_demo[demo_order[:val_demo_count]] = True
    is_val = val_demo[demo_ids[rows]]
    train_rows, val_rows = rows[~is_val], rows[is_val]
    train_x_path, val_x_path = INVERSE / "train_x.npy", INVERSE / "val_x.npy"
    INVERSE.mkdir(parents=True, exist_ok=True)
    train_x = np.lib.format.open_memmap(train_x_path, mode="w+", dtype=np.float32,
                                        shape=(len(train_rows), S_DIM + Z_DIM))
    val_x = np.lib.format.open_memmap(val_x_path, mode="w+", dtype=np.float32,
                                      shape=(len(val_rows), S_DIM + Z_DIM))
    train_y = np.lib.format.open_memmap(INVERSE / "train_y.npy", mode="w+", dtype=np.float32,
                                        shape=(len(train_rows), ACTION_CHUNK_DIM))
    val_y = np.lib.format.open_memmap(INVERSE / "val_y.npy", mode="w+", dtype=np.float32,
                                      shape=(len(val_rows), ACTION_CHUNK_DIM))
    for lo in range(0, len(train_rows), 4096):
        rs = train_rows[lo:lo + 4096]; n = len(rs)
        train_x[lo:lo+n] = _inverse_input_array(rs); train_y[lo:lo+n] = actions[rs]
    for lo in range(0, len(val_rows), 4096):
        rs = val_rows[lo:lo + 4096]; n = len(rs)
        val_x[lo:lo+n] = _inverse_input_array(rs); val_y[lo:lo+n] = actions[rs]
    train_x.flush(); val_x.flush(); train_y.flush(); val_y.flush()
    model = _inverse_model()
    optimizer = optax.adamw(learning_rate=1e-3, weight_decay=1e-4)
    val_x_device, val_y_device = jnp.asarray(val_x), jnp.asarray(val_y)

    @jax.jit
    def update(params, state, xb, yb):
        def loss_fn(p): return jnp.mean(jnp.square(model.apply({"params": p}, xb) - yb))
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    @jax.jit
    def validation(params):
        return jnp.mean(jnp.square(model.apply({"params": params}, val_x_device) - val_y_device))

    records = []
    for seed in range(5):
        params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, S_DIM + Z_DIM), jnp.float32))["params"]
        opt_state = optimizer.init(params)
        rng = np.random.default_rng(seed)
        best, best_step, best_params, misses = math.inf, 0, None, 0
        history = []
        seed_start = time.perf_counter()
        for step in range(1, 50_001):
            ids = rng.integers(0, len(train_x), size=1024)
            params, opt_state, loss = update(params, opt_state, jnp.asarray(train_x[ids]),
                                             jnp.asarray(train_y[ids]))
            if step % 1000: continue
            value = float(validation(params))
            if value < best:
                best, best_step, misses = value, step, 0
                best_params = jax.tree_util.tree_map(lambda leaf: leaf.copy(), params)
            else:
                misses += 1
            history.append({"step": step, "train_mse": float(loss), "val_mse": value,
                            "best_val_mse": best, "consecutive_non_improvements": misses})
            print(f"KP_inverse seed={seed} step={step} val_mse={value:.8g}", flush=True)
            if misses >= 5: break
        path = INVERSE / f"seed_{seed}.msgpack"
        path.write_bytes(serial.to_bytes(jax.device_get(best_params)))
        record = {"seed": seed, "best_step": best_step, "stopped_step": step,
                  "best_val_mse": float(best), "seconds": time.perf_counter() - seed_start,
                  "sha256": _sha(path), "history": history}
        _write(INVERSE / f"seed_{seed}.json", record)
        records.append({k: record[k] for k in ("seed", "best_step", "stopped_step", "best_val_mse", "seconds", "sha256")})
    summary = {"models": records, "train_rows": int(len(train_rows)), "val_rows": int(len(val_rows)),
               "val_demos": int(val_demo_count), "train_demos": int((~val_demo).sum()),
               "seconds": time.perf_counter() - started, "devices": [str(d) for d in jax.devices()]}
    _write(INVERSE / "summary.json", summary)
    return summary


def _load_constants():
    return json.loads((OUT / "constants.json").read_text(encoding="utf-8"))


def _load_table():
    from v21gf_candidates import load_candidate_table
    return load_candidate_table(CANDIDATES / "table.npz")


def _runtime():
    if not _RUNTIME:
        _RUNTIME["constants"]=_load_constants()
        _RUNTIME["table"]=_load_table()
        _RUNTIME["graph_obs"]=np.load(TRAIN / "observations.npy",mmap_mode="r",allow_pickle=False)
    return _RUNTIME


def _teacher(records, *, allow_nearest=True, full_E=False):
    """Kitchen form of the shared v2.1pm node/MAP teacher."""
    from v21gf_candidates import query_candidates
    runtime=_runtime();constants=runtime["constants"];table=runtime["table"];graph_obs=runtime["graph_obs"]
    count = len(records)
    out = {"states": np.zeros((count, S_DIM), np.float32),
           "zhat": np.zeros((count, Z_DIM), np.float32),
           "mprev": np.zeros(count, np.uint8), "valid": np.zeros(count, bool),
           "goals": np.zeros((count, 17, Z_DIM), np.float32),
           "weights": np.zeros((count, 17), np.float32),
           "energy": np.full((count, 17), np.inf, np.float32),
           "map_slot": np.zeros(count, bool), "E_size": np.zeros(count, np.int16),
           "short_size": np.zeros(count, np.int16), "nearest_dist": np.zeros(count),
           "rho": np.zeros(count), "best_motion": np.zeros((count, 7)),
           "nearest_replacement": np.zeros(count, bool), "fallback": np.zeros(count, bool)}
    if not count:
        return out
    current = np.stack([np.asarray(row["observation"], np.float64) for row in records])
    previous_decision = [row.get("previous_decision_observation") for row in records]
    velocity = np.stack([np.asarray(row["velocity"], np.float64) for row in records])
    x = _xk(current)
    s = np.concatenate((x, velocity), axis=1)
    q = _normal(x, constants["mu_T"], constants["sigma_T"])
    out["states"][:] = _normal(s, constants["mu_s"], constants["sigma_s"])
    has_prev = np.asarray([p is not None for p in previous_decision], dtype=bool)
    out["mprev"][:] = has_prev.astype(np.uint8)
    for i in np.flatnonzero(has_prev):
        out["zhat"][i] = _normal(_z_raw(previous_decision[i], current[i]),
                                 constants["mu_z"], constants["sigma_z"])
    queried = query_candidates(q, table, constants["tau_K"], constants["kappa_K"])
    e_mask = np.asarray(queried.in_E, bool)
    short_mask = e_mask & (constants["kappa_K"] * queried.dist16 <= 5.0)
    out["E_size"][:] = e_mask.sum(axis=1)
    out["short_size"][:] = short_mask.sum(axis=1)
    out["nearest_dist"][:] = queried.nearest_dist
    source_mask = e_mask if full_E else short_mask
    valid = np.any(source_mask, axis=1)
    if allow_nearest and not full_E:
        valid |= np.any(e_mask, axis=1)
    out["fallback"][:] = valid & ~np.any(source_mask, axis=1)
    rows = np.flatnonzero(valid)
    if not len(rows):
        return out
    masks = source_mask[rows].copy()
    replace_rows = ~masks.any(axis=1)
    if np.any(replace_rows):
        if not allow_nearest or full_E:
            raise RuntimeError("teacher candidate set is empty without nearest replacement")
        masks[replace_rows, 0] = True
    positions = queried.idx16[rows]
    succ = table.cand_succ_index[positions]
    zc = np.zeros((len(rows), TABLE_K, Z_DIM), dtype=np.float32)
    ar, ac = np.nonzero(masks)
    global_rows = rows[ar]
    target_obs = np.asarray(graph_obs[succ[ar, ac]], dtype=np.float64)
    z_raw = _z_raw(current[global_rows], target_obs)
    zc[ar, ac] = _normal(z_raw, constants["mu_z"], constants["sigma_z"])
    dt = np.asarray(table.cand_onew[positions], np.float64) - q[rows, None, :]
    dz = zc.astype(np.float64) - out["zhat"][rows, None, :].astype(np.float64)
    dt[~masks] = 0.0; dz[~masks] = 0.0
    ga = np.einsum("bpd,bqd->bpq", dt, dt, optimize=True)
    gz = np.einsum("bpd,bqd->bpq", dz, dz, optimize=True)
    both = ~masks[:, :, None] & ~masks[:, None, :]
    ga[both] = 0.0; gz[both] = 0.0
    lin = 5.0 + np.asarray(table.cand_C_succ[positions], np.float64)
    lin[~masks] = 0.0
    pf._enable_pd_x64()
    lam, _obj, _it, _converged, fallback, _pg = pf.solve_pd(
        ga, gz, lin, has_prev[rows].astype(np.float64), masks,
        kappa_t=float(constants["kappa_K"]), kappa_z=float(constants["kappa_z"]),
        rho=0.01, eps=1e-6, sigma=0.1, K_use=60, batch_size=pf.SOLVE_BATCH)
    lam = np.asarray(lam, dtype=np.float64)
    gnorm = np.sqrt(np.maximum(np.diagonal(ga, axis1=1, axis2=2), 0.0))
    znorm = np.sqrt(np.maximum(np.diagonal(gz, axis1=1, axis2=2), 0.0))
    node_energy = lin + constants["kappa_K"] * gnorm + \
        has_prev[rows, None] * constants["kappa_z"] * znorm
    node_energy[~masks] = np.inf
    ga_mix = np.maximum(np.einsum("bi,bij,bj->b", lam, ga, lam, optimize=True), 0.0)
    gz_mix = np.maximum(np.einsum("bi,bij,bj->b", lam, gz, lam, optimize=True), 0.0)
    map_energy = np.einsum("bi,bi->b", lam, lin, optimize=True) + \
        constants["kappa_K"] * np.sqrt(ga_mix) + has_prev[rows] * constants["kappa_z"] * np.sqrt(gz_mix)
    map_ok = np.max(lam, axis=1) < 0.999
    energies = np.full((len(rows), 17), np.inf, np.float64)
    energies[:, :16] = node_energy
    energies[map_ok, 16] = map_energy[map_ok]
    minimum = np.min(energies, axis=1, keepdims=True)
    weights = np.exp(-(energies - minimum))
    weights[~np.isfinite(energies)] = 0.0
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-300)
    goals = np.zeros((len(rows), 17, Z_DIM), np.float32)
    goals[:, :16] = zc
    mixed = np.einsum("bi,bid->bd", lam, zc.astype(np.float64), optimize=True)
    goals[map_ok, 16] = mixed[map_ok].astype(np.float32)
    raw_goals = goals.astype(np.float64) * np.asarray(constants["sigma_z"]) + np.asarray(constants["mu_z"])
    best = np.argmax(weights, axis=1)
    chosen_raw = raw_goals[np.arange(len(rows)), best]
    out["valid"][rows] = True
    out["goals"][rows] = goals
    out["weights"][rows] = weights.astype(np.float32)
    out["energy"][rows] = energies.astype(np.float32)
    out["map_slot"][rows] = map_ok
    out["rho"][rows] = np.asarray(fallback, bool).astype(np.float32)
    out["nearest_replacement"][rows] = replace_rows
    out["best_motion"][rows] = chosen_raw[:, :7]
    return out


def _offline_records(variant: int, sigma: float):
    obs = np.load(TRAIN / "observations.npy", mmap_mode="r", allow_pickle=False)
    velocity = np.load(DATA / "velocity.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(DATA / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    constants = _load_constants()
    valid = np.load(DATA / "pair_valid.npy", mmap_mode="r", allow_pickle=False)
    rows = np.flatnonzero(valid)
    current = np.asarray(obs[rows], dtype=np.float64).copy()
    if variant:
        rng = np.random.default_rng(0 if variant == 1 else 0)
        if variant == 2:
            rng.standard_normal((len(obs), 30))
        noise_all = rng.standard_normal((len(obs), 30))
        noise = noise_all[rows]
        ix = _feature_indices()
        standardized = (current[:, ix] - np.asarray(constants["mu_p"])) / np.asarray(constants["sigma_p_dim"])
        current[:, ix] = (standardized + sigma * noise) * np.asarray(constants["sigma_p_dim"]) + np.asarray(constants["mu_p"])
    demo = np.searchsorted(offsets, rows, side="right") - 1
    start = offsets[demo]
    has_previous = rows - WINDOW >= start
    return rows, current, np.asarray(velocity[rows], dtype=np.float64), rows - WINDOW, has_previous


def _kp_labels():
    import v21gf_transport_data as data
    started = time.perf_counter()
    constants = _load_constants()
    sigma = float(constants["perturb_sigma"])
    n = int(np.load(TRAIN / "observations.npy", mmap_mode="r", allow_pickle=False).shape[0])
    LABELS.mkdir(parents=True, exist_ok=True)
    names_shapes = {"states": (3*n, S_DIM), "zhat": (3*n, Z_DIM), "mprev": (3*n,),
                    "valid": (3*n,), "goals": (3*n, 17, Z_DIM), "weights": (3*n, 17),
                    "energy": (3*n, 17)}
    mm = {name: np.lib.format.open_memmap(LABELS / f"{name}.npy", mode="w+",
               dtype=(np.uint8 if name == "mprev" else bool if name == "valid" else np.float32), shape=shape)
          for name, shape in names_shapes.items()}
    records_meta = []
    map_norms = []
    obs_source=np.load(TRAIN / "observations.npy", mmap_mode="r", allow_pickle=False)
    for variant in range(3):
        rows, current, velocity, previous_rows, has_previous = _offline_records(variant, sigma)
        for lo in range(0, len(rows), LABEL_BLOCK):
            hi = min(len(rows), lo + LABEL_BLOCK)
            block_records=[]
            for j in range(lo, hi):
                prev = np.asarray(obs_source[previous_rows[j]], np.float64) if has_previous[j] else None
                block_records.append({"observation":current[j],"velocity":velocity[j],
                                     "previous_decision_observation":prev})
            out = _teacher(block_records, allow_nearest=True, full_E=False)
            # Rows are contiguous in the source table; write by indexed rows to preserve original row ids.
            target = variant*n + rows[lo:hi]
            for name in mm:
                mm[name][target] = out[name]
            active = np.asarray(out["valid"], bool)
            if np.any(active):
                map_active = active & np.asarray(out["map_slot"], bool)
                if np.any(map_active):
                    raw = np.asarray(out["goals"][map_active, 16], np.float64) * constants["sigma_z"] + constants["mu_z"]
                    map_norms.extend(np.linalg.norm(raw[:, :7], axis=1).tolist())
            records_meta.append({"variant": variant, "start": int(lo), "count": int(hi-lo),
                "valid": int(np.count_nonzero(active)), "E_empty": int(np.count_nonzero(out["E_size"] == 0)),
                "E_s_empty": int(np.count_nonzero((out["E_size"] > 0) & (out["short_size"] == 0))),
                "nearest_replacement": int(np.count_nonzero(out["nearest_replacement"])),
                "map_slot": int(np.count_nonzero(out["map_slot"])),
                "weight_map_p50": float(np.percentile(out["weights"][out["valid"],16],50)) if np.any(out["valid"]) else None})
            print(f"KP_labels variant={variant} rows={hi}/{len(rows)}", flush=True)
    for array in mm.values(): array.flush()
    pmax = float(np.percentile(map_norms, 90)) if map_norms else 0.0
    constants["P_max"] = pmax
    _write(OUT / "constants.json", constants)
    valid_mask=np.asarray(mm["valid"],bool)
    valid_map=np.asarray(mm["weights"][valid_mask,16],np.float64)
    pair_count=int(np.count_nonzero(np.load(DATA / "pair_valid.npy", mmap_mode="r")))
    valid_count=int(np.count_nonzero(mm["valid"]))
    summary = {"rows_per_variant": pair_count,
        "valid_rows": valid_count, "valid_fraction": valid_count/max(1,3*pair_count),
        "MAP_slot_fraction": float(np.mean(valid_map>0)) if len(valid_map) else None,
        "w_MAP_p50": float(np.percentile(valid_map[valid_map>0],50)) if np.any(valid_map>0) else None,
        "P_max": pmax, "batch_records": records_meta, "seconds": time.perf_counter()-started,
        "arrays": {n: str(LABELS/f"{n}.npy") for n in mm}}
    _write(LABELS / "summary.json", summary)
    return summary


def _flow_model():
    import jax
    import jax.numpy as jnp
    from utils.networks import ActorAdaLNZeroVectorField
    model = ActorAdaLNZeroVectorField(hidden_dim=512, action_dim=Z_DIM)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, FLOW_COND_DIM), jnp.float32),
                          actions=jnp.zeros((1, Z_DIM), jnp.float32),
                          times=jnp.zeros((1, 1), jnp.float32))["params"]
    return model, template


def _save_tree(path, tree):
    import flax.serialization as serial
    import jax
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(serial.to_bytes(jax.device_get(tree)))
    tmp.replace(path)
    return _sha(path)


def _kp_flow():
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr
    started = time.perf_counter()
    arrays = {k: np.load(LABELS / f"{k}.npy", mmap_mode="r", allow_pickle=False)
              for k in ("states", "zhat", "mprev", "goals", "weights", "valid")}
    rows = np.flatnonzero(arrays["valid"])
    model, params = _flow_model()
    optimizer = optax.scale_by_adam(); opt_state = optimizer.init(params); ema = params
    key = jax.random.PRNGKey(0); rng = np.random.default_rng(0)
    @jax.jit
    def update(params, ema, opt_state, key, step, condition, goal):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal.shape)
        mixed = (1.-times)*noise + times*goal
        def objective(p):
            pred = model.apply({"params": p}, condition, actions=mixed, times=times)
            return jnp.mean((pred-(goal-noise))**2)
        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(step, total_steps=FLOW_TOTAL_STEPS)
        params = optax.apply_updates(params, jax.tree.map(lambda a: -lr*a, updates))
        decay = DQCAgent.ema_decay(step)
        ema = jax.tree.map(lambda a,b: decay*a+(1.-decay)*b, ema, params)
        return params, ema, opt_state, key, loss
    mse=[]; checkpoints={}; map_count=0
    for step in range(FLOW_TOTAL_STEPS):
        selected = rng.choice(rows, size=FLOW_BATCH)
        cdf=np.cumsum(np.asarray(arrays["weights"][selected],np.float64),axis=1)
        u=rng.random(FLOW_BATCH)[:,None]*cdf[:,-1:]
        slots=np.count_nonzero(cdf<=u,axis=1)
        map_count += int(np.count_nonzero(slots==16))
        target=np.asarray(arrays["goals"][selected,slots],np.float32)
        cond=np.concatenate((np.asarray(arrays["states"][selected],np.float32),
            np.asarray(arrays["mprev"][selected,None]*arrays["zhat"][selected],np.float32),
            np.asarray(arrays["mprev"][selected,None],np.float32)),axis=1)
        params,ema,opt_state,key,loss=update(params,ema,opt_state,key,np.int32(step),jnp.asarray(cond),jnp.asarray(target))
        done=step+1
        if done%10000==0:
            value=float(loss); mse.append({"step":done,"mse":value})
            print(f"KP_flow step={done}/{FLOW_TOTAL_STEPS} mse={value:.8g}",flush=True)
        if done in FLOW_CHECKPOINTS:
            checkpoints[str(done)]=_save_tree(FLOW/f"ema_{done}.msgpack",ema)
    state_sha=_save_tree(FLOW/"training_state.msgpack",(params,ema,opt_state,key))
    result={"steps":FLOW_TOTAL_STEPS,"seconds":time.perf_counter()-started,
        "training_rows":int(len(rows)),"mse_every_10000":mse,"checkpoints":checkpoints,
        "training_state_sha256":state_sha,"map_slot_fraction":map_count/(FLOW_TOTAL_STEPS*FLOW_BATCH),
        "devices":[str(x) for x in jax.devices()]}
    _write(FLOW/"summary.json",result);return result


def _inverse_predictor():
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    model = _inverse_model()
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, S_DIM + Z_DIM), jnp.float32))["params"]
    params = [serial.from_bytes(template, (INVERSE / f"seed_{i}.msgpack").read_bytes()) for i in range(5)]
    @jax.jit
    def predict(x):
        vals = [model.apply({"params": p}, x) for p in params]
        return sum(vals) / len(vals)
    return predict


def _flow_predictor(step: int, flow_dir: Path = FLOW):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    model, template = _flow_model()
    params = serial.from_bytes(template, (flow_dir / f"ema_{int(step)}.msgpack").read_bytes())
    @jax.jit
    def sample(condition, key, noise_scale):
        noise_key = jax.random.split(key, 1)[0]
        z0 = noise_scale * jax.random.normal(noise_key, (Z_DIM,), dtype=jnp.float32)
        def body(i, value):
            t = jnp.full((1, 1), i / FLOW_STEPS, dtype=jnp.float32)
            velocity = model.apply({"params": params}, condition[None, :],
                                   actions=value[None, :], times=t)[0]
            return value + velocity / FLOW_STEPS
        return jax.lax.fori_loop(0, FLOW_STEPS, body, z0)
    @jax.jit
    def sample_all(condition, keys, noise_scale):
        return jax.vmap(lambda key: sample(condition,key,noise_scale))(keys)
    def call(condition, seed, decision, *, noise_scale=1.0, return_all=False):
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
        condition_device=jnp.asarray(condition,jnp.float32)
        if not return_all:
            return np.asarray(sample(condition_device,key,jnp.asarray(noise_scale,jnp.float32)),dtype=np.float32)
        count=int(return_all) if not isinstance(return_all,bool) else 16
        if count<1:raise ValueError("return_all must be False or a positive candidate count")
        keys=[key]+[jax.random.fold_in(key,1000+k) for k in range(1,count)]
        return np.asarray(sample_all(condition_device,jnp.stack(keys),jnp.asarray(noise_scale,jnp.float32)),dtype=np.float32)
    return call


def _boundary_predictor():
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    model=_boundary_model()
    template=model.init(jax.random.PRNGKey(0),jnp.zeros((1,S_DIM+Z_DIM),jnp.float32))["params"]
    params=serial.from_bytes(template,(BOUNDARY/"b.msgpack").read_bytes())
    @jax.jit
    def predict(x):return jax.nn.sigmoid(model.apply({"params":params},x))
    def call(sbar,z_candidates):
        s=np.broadcast_to(np.asarray(sbar,np.float32),(len(z_candidates),S_DIM))
        x=np.concatenate((s,np.asarray(z_candidates,np.float32)),axis=1)
        return np.asarray(predict(jnp.asarray(x)),dtype=np.float64)
    return call


def _kb_select(current, zhat, has_previous, z_candidates, boundary_scores,
               constants, table, graph_obs, *, use_B, seed, decision):
    from v21gf_candidates import query_candidates
    q=_normal(_xk(current),constants["mu_T"],constants["sigma_T"])
    queried=query_candidates(q,table,constants["tau_K"],constants["kappa_K"])
    raw_allowed=np.asarray(boundary_scores,dtype=np.float64)>=0.5
    b_mask_empty=not bool(np.any(raw_allowed))
    a_empty=bool(use_B and b_mask_empty)
    if not use_B:
        allowed=np.arange(len(z_candidates),dtype=np.int64)
    elif b_mask_empty:
        allowed=np.asarray([int(np.argmax(boundary_scores))],dtype=np.int64)
    else:
        allowed=np.flatnonzero(raw_allowed)
    e_mask=np.asarray(queried.in_E[0],dtype=bool)
    positions=np.asarray(queried.idx16[0,e_mask],dtype=np.int64)
    if len(positions):
        successors=table.cand_succ_index[positions]
        target_obs=np.asarray(graph_obs[successors],dtype=np.float64)
        z_raw=_z_raw(np.broadcast_to(np.asarray(current,np.float64),(len(successors),OBS_DIM)),target_obs)
        z_nodes=_normal(z_raw,constants["mu_z"],constants["sigma_z"]).astype(np.float64)
        ebar=np.asarray(queried.energy16[0,e_mask],dtype=np.float64)
        if has_previous:
            ebar+=float(constants["kappa_z"])*np.linalg.norm(z_nodes-np.asarray(zhat,np.float64)[None,:],axis=1)
        distances=np.linalg.norm(np.asarray(z_candidates,np.float64)[:,None,:]-z_nodes[None,:,:],axis=2)
        scores=np.min(ebar[None,:]+float(constants["kappa_z"])*distances,axis=1)
        candidate_scores=scores[allowed]
        shifted=candidate_scores-float(np.min(candidate_scores))
        probabilities=np.exp(-shifted)
        probabilities/=float(np.sum(probabilities))
        uniform=float(np.random.default_rng([int(seed),int(decision)]).random())
        local=min(int(np.searchsorted(np.cumsum(probabilities),uniform,side="right")),len(allowed)-1)
        selected=int(allowed[local]);pmax=float(np.max(probabilities))
    else:
        selected=int(np.min(allowed));pmax=1.0
        scores=np.full(len(z_candidates),np.nan,dtype=np.float64)
    a_size=int(np.count_nonzero(raw_allowed)) if use_B else int(len(z_candidates))
    return selected,{"selected_index":int(selected),"B_k":np.asarray(boundary_scores,np.float64).tolist(),
        "A_size":a_size,"A_empty":bool(a_empty),"B_mask_empty":bool(b_mask_empty),
        "k0_filtered_by_B":bool(not raw_allowed[0]),"selected_B":float(boundary_scores[selected]),
        "E_size":int(np.count_nonzero(e_mask)),"nearest_distance":float(queried.nearest_dist[0]),"p_max":pmax,
        "S_selected":float(scores[selected]) if np.isfinite(scores[selected]) else None,
        "S_min":float(np.nanmin(scores)) if np.any(np.isfinite(scores)) else None,
        "S_max":float(np.nanmax(scores)) if np.any(np.isfinite(scores)) else None,
        "kb_mode":"full" if use_B else "noB"}


def _typed_f64(value):
    x = np.ascontiguousarray(value, dtype="<f8")
    return {"dtype": "<f8", "shape": list(x.shape), "data": x.tobytes()}


def _decode_f64(value, shape):
    if value.get("dtype") != "<f8" or tuple(value.get("shape", ())) != tuple(shape):
        raise ValueError(f"Kitchen protocol mismatch: {value.get('dtype')} {value.get('shape')} != {shape}")
    array = np.frombuffer(value["data"], dtype="<f8")
    if array.size != math.prod(shape):
        raise ValueError("Kitchen float64 payload size mismatch")
    return array.reshape(shape).copy()


def _kitchen_worker(worker_id, task_queue, messages, replies, target_tasks):
    """Environment-only worker. It intentionally imports no torch or jax."""
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    dataset = None; env = None
    def own_memory():
        pss=rss=0
        try:
            with open("/proc/self/smaps_rollup","r",encoding="ascii") as f:
                for line in f:
                    if line.startswith("Pss:"):pss=int(line.split()[1])*1024
                    elif line.startswith("Rss:"):rss=int(line.split()[1])*1024
        except (OSError,ValueError):pass
        return pss,rss
    try:
        import gymnasium as gym
        import gymnasium_robotics
        import minari
        from v21k_kitchen_eval import _kitchen_compat, _target_status
        _kitchen_compat(); gym.register_envs(gymnasium_robotics)
        dataset = minari.load_dataset(DATASET_ID)
        env = dataset.recover_environment()
        if int(env.spec.max_episode_steps) != MAX_STEPS or tuple(env.action_space.shape) != (ACTION_DIM,):
            raise RuntimeError("Kitchen environment specification mismatch")
        ready_pss,ready_rss=own_memory()
        messages.put(("ready", worker_id, {"pss_bytes":ready_pss,"rss_bytes":ready_rss}))
        request_counter = 0
        while True:
            task = task_queue.get()
            if task is None: break
            try:
                seed = int(task["seed"]); output_npz = Path(task["episode_npz"])
                observation, _ = env.reset(seed=seed)
                current = np.asarray(observation["observation"], dtype=np.float64).reshape(OBS_DIM)
                observations = [current.copy()]; actions = []; decisions = []
                goals = {name: None for name in target_tasks}
                status = _target_status(observation, target_tasks)
                for name, done in status.items():
                    if done: goals[name] = 0
                success_frame = 0 if all(status.values()) else None
                previous_env = None
                frames = decisions_count = 0
                done = False; frame_limit = int(task.get("max_frames", MAX_STEPS))
                while not done and frames < frame_limit:
                    request = (worker_id, request_counter); request_counter += 1
                    messages.put(("action", worker_id, request, task["eval_id"], seed,
                                  decisions_count, _typed_f64(current),
                                  None if previous_env is None else _typed_f64(previous_env)))
                    reply = replies.get(timeout=180.0)
                    if reply[0] != request or reply[1] != "ok":
                        raise RuntimeError(f"action response mismatch: {reply[:2]}")
                    chunk = _decode_f64(reply[2], (WINDOW, ACTION_DIM))
                    decisions.append(reply[3]); decisions_count += 1
                    for action in chunk:
                        if done or frames >= frame_limit: break
                        actions.append(action.copy())
                        previous_env = current.copy()
                        observation, _reward, terminated, truncated, _info = env.step(action.astype(env.action_space.dtype, copy=False))
                        current = np.asarray(observation["observation"], dtype=np.float64).reshape(OBS_DIM)
                        observations.append(current.copy()); frames += 1
                        status = _target_status(observation, target_tasks)
                        for name, reached in status.items():
                            if reached and goals[name] is None: goals[name] = frames
                        if all(status.values()) and success_frame is None: success_frame = frames
                        done = bool(terminated or truncated)
                output_npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output_npz, observations=np.asarray(observations, np.float64),
                                    actions=np.asarray(actions, np.float64).reshape(-1, ACTION_DIM))
                goals280 = {k: (v if v is not None and v <= SCORE_CUTOFF else None) for k,v in goals.items()}
                try:
                    import psutil
                    worker_mem=psutil.Process().memory_full_info()
                    worker_pss=int(worker_mem.pss);worker_rss=int(worker_mem.rss)
                except Exception:
                    worker_pss=worker_rss=0
                row = {**task, "success": success_frame is not None, "success_frame": success_frame,
                    "length": frames, "decision_count": decisions_count, "goal_first_frames": goals,
                    "score": sum(v is not None for v in goals.values()),
                    "normalized_score": 25.0 * sum(v is not None for v in goals.values()),
                    "success_280": success_frame is not None and success_frame <= SCORE_CUTOFF,
                    "goal_first_frames_280": goals280,
                    "normalized_score_280": 25.0 * sum(v is not None for v in goals280.values()),
                    "decisions": decisions, "episode_npz": str(output_npz), "worker_id": worker_id,
                    "worker_pss_bytes":worker_pss,"worker_rss_bytes":worker_rss}
                messages.put(("done", worker_id, row))
            except BaseException as exc:
                messages.put(("task_error", worker_id, {"task": task, "type": type(exc).__name__,
                    "error": str(exc), "traceback": traceback.format_exc()}))
                break
    except BaseException as exc:
        messages.put(("worker_error", worker_id, {"type": type(exc).__name__, "error": str(exc),
                                                    "traceback": traceback.format_exc()}))
    finally:
        if env is not None:
            try: env.close()
            except Exception: pass
        messages.put(("stopped", worker_id, None))


def _query_diag(current, table, constants):
    from v21gf_candidates import query_candidates
    q = _normal(_xk(current), constants["mu_T"], constants["sigma_T"])
    result = query_candidates(q, table, constants["tau_K"], constants["kappa_K"])
    return int(result.E_size[0]), float(result.nearest_dist[0])


def _run_tasks(tasks, flow_step, *, flow_dir=FLOW, workers=None, probe=False, kb_mode=None):
    import psutil
    import jax
    import jax.numpy as jnp
    from v21gf_candidates import load_candidate_table
    constants = _load_constants(); table = load_candidate_table(CANDIDATES / "table.npz")
    flow = _flow_predictor(flow_step, flow_dir); inverse = _inverse_predictor()
    boundary=_boundary_predictor() if kb_mode is not None else None
    graph_obs=np.load(TRAIN/"observations.npy",mmap_mode="r",allow_pickle=False) if kb_mode is not None else None
    inverse_input = np.empty((1, S_DIM + Z_DIM), np.float32)
    _ = inverse(jnp.asarray(inverse_input))
    state_cache = {}
    action_seconds = 0.0
    main_pss = int(psutil.Process().memory_full_info().pss)
    context = mp.get_context("spawn"); mp.set_executable(str(KITCHEN_PY))
    task_q, messages = context.Queue(), context.Queue()
    cap=int(os.environ.get("V21K_MEMORY_CAP_BYTES", "0"))
    if workers is None:
        nprobe=2; computed_workers=None
    elif int(workers)==-1:
        p0_path=RUN_LOGS/"p0.json"
        if not p0_path.is_file(): raise RuntimeError("worker PSS calibration KP_P0 is missing")
        p0=json.loads(p0_path.read_text()); pw=int(p0["P_w_bytes"])
        physical=psutil.cpu_count(logical=False) or 1
        computed_workers=min(physical-2,math.floor((0.7*cap-main_pss)/pw)) if physical>2 and pw>0 and cap>0 else 0
        if computed_workers<1: raise RuntimeError(f"W formula yielded {computed_workers}")
        nprobe=computed_workers
    else:
        computed_workers=int(workers);nprobe=int(workers)
    reply_qs = [context.Queue() for _ in range(nprobe)]
    target_tasks = ["microwave", "kettle", "light switch", "slide cabinet"]
    processes = [context.Process(target=_kitchen_worker,
        args=(i, task_q, messages, reply_qs[i], target_tasks), name=f"v21kp-worker-{i}") for i in range(nprobe)]
    old_env = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    # spawn transfers the coordinator's sys.path to the Kitchen interpreter.
    # Put Kitchen's site-packages ahead of bench packages for worker imports.
    kitchen_site = str(KITCHEN_PY.parent.parent / "lib/python3.11/site-packages")
    old_sys_path = sys.path.copy()
    try:
        if kitchen_site not in sys.path:
            sys.path.insert(0, kitchen_site)
        for k,v in {"CUDA_VISIBLE_DEVICES":"", "JAX_PLATFORMS":"cpu", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1"}.items(): os.environ[k]=v
        for p in processes: p.start()
    finally:
        sys.path[:] = old_sys_path
        for k,v in old_env.items():
            if v is None: os.environ.pop(k,None)
            else: os.environ[k]=v
    ready=set(); worker_pss={i:0 for i in range(nprobe)}; worker_rss={i:0 for i in range(nprobe)}
    try:
        while len(ready)<nprobe:
            msg=messages.get(timeout=180)
            if msg[0]=="ready":
                ready.add(msg[1]);worker_pss[msg[1]]=int((msg[2] or {}).get("pss_bytes",0));worker_rss[msg[1]]=int((msg[2] or {}).get("rss_bytes",0))
            elif msg[0]=="worker_error": raise RuntimeError(json.dumps(msg[2]))
        if workers is None:
            # Two zero-frame env workers provide the measured P_w used in the specified W formula.
            probe_tasks=[{"eval_id":"KP_P0_0","seed":9010,"max_frames":0,"episode_npz":str(OUT/"logs/probe0.npz")},
                         {"eval_id":"KP_P0_1","seed":9011,"max_frames":0,"episode_npz":str(OUT/"logs/probe1.npz")}]
            for t in probe_tasks: task_q.put(t)
        else:
            probe_tasks=[]
        for t in tasks: task_q.put(t)
        for _ in processes: task_q.put(None)
        results=[]; stopped=set(); stage_tasks={ (str(t["eval_id"]),int(t["seed"])):t for t in tasks }
        pending_probes=len(probe_tasks)
        while len(stopped)<nprobe:
            msg=messages.get(timeout=180)
            kind,wid,payload=msg[:3]
            if kind=="action":
                _,_,request,eval_id,seed,decision,obs_payload,prev_payload=msg
                try:
                    now=_decode_f64(obs_payload,(OBS_DIM,)); prev_env=None if prev_payload is None else _decode_f64(prev_payload,(OBS_DIM,))
                    key=(str(eval_id),int(seed)); prev_dec=state_cache.get(key)
                    x=_xk(now); vel=_velocity(now,prev_env); sbar=_normal(np.r_[x,vel],constants["mu_s"],constants["sigma_s"])
                    has=prev_dec is not None; zhat=np.zeros(Z_DIM,np.float32) if not has else _normal(_z_raw(prev_dec,now),constants["mu_z"],constants["sigma_z"])
                    cond=np.r_[sbar, zhat*float(has), float(has)].astype(np.float32)
                    start=time.perf_counter()
                    if kb_mode is None:
                        zbar=flow(cond,int(seed),int(decision))
                        kb_trace=None
                    else:
                        z_candidates=flow(cond,int(seed),int(decision),noise_scale=1.2,return_all=16)
                        boundary_scores=boundary(sbar,z_candidates)
                        selected,kb_trace=_kb_select(now,zhat,has,z_candidates,boundary_scores,
                            constants,table,graph_obs,use_B=(kb_mode=="full"),seed=seed,decision=decision)
                        zbar=z_candidates[selected]
                    model_in=np.r_[sbar,zbar].astype(np.float32)[None,:]
                    # Ensemble output is one 45D vector per state; keep every predicted action step.
                    action=np.asarray(inverse(jnp.asarray(model_in)),np.float32).reshape(WINDOW,ACTION_DIM)
                    chunk=np.clip(action,-1.0,1.0).astype(np.float64)
                    if kb_trace is None:esize,near=_query_diag(now,table,constants)
                    else:esize,near=int(kb_trace["E_size"]),float(kb_trace["nearest_distance"])
                    coherence=float(np.linalg.norm(zbar-zhat)) if has else None
                    prev_action=state_cache.get((key,"finger_action"))
                    finger=chunk[0,7:9]
                    sign_change=(bool(np.any(np.sign(finger)!=np.sign(prev_action))) if prev_action is not None else False)
                    state_cache[key]=now.copy(); state_cache[(key,"finger_action")]=finger.copy()
                    trace={"frame":int(decision*WINDOW),"decision":int(decision),"zbar":zbar.tolist(),
                        "E_size":esize,"nearest_distance":near,"coherence":coherence,
                        "gripper_sign_change":sign_change}
                    if kb_trace is not None:trace.update(kb_trace)
                    action_seconds+=time.perf_counter()-start
                    reply_qs[wid].put((request,"ok",_typed_f64(chunk),trace))
                except BaseException as exc:
                    reply_qs[wid].put((request,"error",f"{type(exc).__name__}: {exc}",None))
            elif kind=="done":
                if pending_probes and str(payload.get("eval_id","")).startswith("KP_P0"):
                    pending_probes-=1
                    worker_pss[wid]=max(worker_pss[wid],int(payload.get("worker_pss_bytes",0)))
                    worker_rss[wid]=max(worker_rss[wid],int(payload.get("worker_rss_bytes",0)))
                    try: Path(payload["episode_npz"]).unlink()
                    except Exception: pass
                    continue
                result=payload; result.pop("worker_id",None)
                worker_pss[wid]=max(worker_pss[wid],int(payload.get("worker_pss_bytes",0)))
                worker_rss[wid]=max(worker_rss[wid],int(payload.get("worker_rss_bytes",0)))
                out_path=Path(result["episode_npz"]); result["episode_npz"]=str(out_path)
                _append_jsonl(Path(tasks[0]["jsonl_path"]),result)
                results.append(result)
                key=(str(result["eval_id"]),int(result["seed"]))
                state_cache.pop(key,None);state_cache.pop((key,"finger_action"),None)
            elif kind in ("worker_error","task_error"):
                raise RuntimeError(json.dumps(payload,ensure_ascii=False))
            elif kind=="stopped": stopped.add(wid)
        for p in processes: p.join(timeout=30)
        bad=[(p.name,p.exitcode) for p in processes if p.exitcode!=0]
        if bad: raise RuntimeError(f"Kitchen worker exit codes: {bad}")
        W=computed_workers
        if workers is None:
            pw=max(worker_pss.values(),default=0)
            physical=psutil.cpu_count(logical=False) or 1
            W=min(physical-2,math.floor((0.7*cap-main_pss)/pw)) if physical>2 and pw>0 and cap>0 else 0
            if W<1: raise RuntimeError(f"W formula yielded {W}: P_main={main_pss} P_w={pw} cap={cap}")
        if W is None: W=int(workers)
        return {"results":results,"worker_PSS":worker_pss,"worker_RSS_record_only":worker_rss,
                "P_main":main_pss,"P_w":max(worker_pss.values(),default=0),"W":W,
                "action_seconds":action_seconds,"probe_workers":nprobe if workers is None else 0,
                "jax_devices":[str(d) for d in jax.devices()]}
    finally:
        for p in processes:
            if p.is_alive(): p.terminate()
            p.join(timeout=5)
        try: task_q.close(); messages.close()
        except Exception: pass
        for q in reply_qs:
            try:q.close()
            except Exception:pass


def _progress_line(name, seeds, results):
    count=max(1,len(results));success=sum(bool(x["success"]) for x in results)
    score=float(np.mean([x["normalized_score"] for x in results])) if results else 0.0
    score280=float(np.mean([x["normalized_score_280"] for x in results])) if results else 0.0
    target_names=("microwave","kettle","light switch","slide cabinet")
    rates={goal:float(np.mean([x["goal_first_frames"].get(goal) is not None for x in results])) if results else 0.0
           for goal in target_names}
    line=(f"[{name}, seed {seeds[0]}–{seeds[-1]}] normalized_score={score:.6g}, "
          f"success={success}/{len(results)}, score_280={score280:.6g}, goals="
          +json.dumps(rates,sort_keys=True))
    _append_jsonl(OUT/"progress.jsonl",{"line":line,"name":name,"seed_start":seeds[0],
        "seed_end":seeds[-1],"normalized_score_mean":score,"successes":success,
        "score_280_mean":score280,"goal_completion_rates":rates})
    PROGRESS.parent.mkdir(parents=True,exist_ok=True)
    with PROGRESS.open("a",encoding="utf-8") as f:f.write(line+"\n")
    print(line,flush=True)
    return {"line":line,"normalized_score_mean":score,"successes":success,
            "score_280_mean":score280,"goal_completion_rates":rates}


def _run_evaluation(stage, seeds, flow_step, *, flow_dir=FLOW, collection_round=None,
                    eval_output_directory=None, write_progress=True, kb_mode=None):
    import psutil
    started=time.perf_counter()
    if eval_output_directory is not None:
        target=Path(eval_output_directory)
    elif collection_round is None and stage.startswith("KP_E_r"):
        r=int(stage.split("_r")[1][0]);suffix=stage.split("_")[-1]
        target=ONLINE/f"round_{r}"/f"eval_{suffix}"
    elif collection_round is None:
        target=EVAL/stage
    else:
        target=ONLINE/f"round_{collection_round}"/"collection"
    target.mkdir(parents=True,exist_ok=True)
    jsonl=target/"episodes.jsonl"
    current=_read_jsonl(jsonl)
    existing={int(row["seed"]) for row in current}
    expected=set(map(int,seeds))
    if not existing.issubset(expected): raise RuntimeError(f"unexpected seed in {jsonl}: {sorted(existing-expected)}")
    pending=sorted(expected-existing)
    if not (RUN_LOGS/"p0.json").is_file():
        probe=_run_tasks([],flow_step,flow_dir=flow_dir,workers=None,kb_mode=kb_mode)
        p0={"P_main_bytes":probe["P_main"],"P_w_bytes":probe["P_w"],
            "W":probe["W"],"physical_cores":psutil.cpu_count(logical=False),
            "memory_cap_bytes":int(os.environ.get("V21K_MEMORY_CAP_BYTES","0")),
            "formula":"min(physical cores - 2, floor((0.7*MemoryMax - P_main)/P_w))",
            "probe_workers":2,"probe_episodes_frames":0,"devices":probe["jax_devices"]}
        _write(RUN_LOGS/"p0.json",p0)
    if pending:
        tasks=[]
        for seed in pending:
            tasks.append({"eval_id":stage,"seed":int(seed),"max_frames":MAX_STEPS,
                "episode_npz":str(target/f"seed_{int(seed)}.npz"),"jsonl_path":str(jsonl),
                "flow_step":int(flow_step),"collection_round":collection_round})
        result=_run_tasks(tasks,flow_step,flow_dir=flow_dir,workers=-1,kb_mode=kb_mode)
    else:
        result={"results":[],"worker_PSS":{},"worker_RSS_record_only":{},
            "P_main":int(psutil.Process().memory_full_info().pss),"P_w":0,
            "W":int(json.loads((RUN_LOGS/"p0.json").read_text())["W"]),
            "action_seconds":0.0,"probe_workers":0,"jax_devices":[]}
    rows=_read_jsonl(jsonl)
    indexed={int(row["seed"]):row for row in rows}
    if not expected.issubset(indexed): raise RuntimeError(f"episode records incomplete: {len(indexed)}/{len(expected)}")
    ordered=[indexed[s] for s in sorted(expected)]
    progress=_progress_line(stage,seeds,ordered) if write_progress else None
    wall=time.perf_counter()-started
    diagnostics=[]
    for row in ordered:
        decisions=row.get("decisions",[])
        es=[int(d.get("E_size",0)) for d in decisions]
        co=[float(d["coherence"]) for d in decisions if d.get("coherence") is not None]
        diagnostics.append({"seed":int(row["seed"]),"decision_count":len(decisions),
            "E_empty_fraction":float(np.mean(np.asarray(es)==0)) if es else 0.0,
            "E_size_p50":float(np.percentile(es,50)) if es else 0.0,
            "coherence_p50":float(np.percentile(co,50)) if co else None,
            "gripper_sign_changes":int(sum(bool(d.get("gripper_sign_change")) for d in decisions)),
            "gripper_decision_count":len(decisions),
            "gripper_sign_change_rate":float(sum(bool(d.get("gripper_sign_change")) for d in decisions)/len(decisions)) if decisions else 0.0})
    resources={"stage":stage,"episodes":len(ordered),"new_episodes":len(pending),
        "resumed_episodes":len(expected)-len(pending),"W":result["W"],"wall_seconds":wall,
        "episodes_per_second":len(ordered)/wall if wall else None,
        "main_inference_seconds":result["action_seconds"],
        "inference_occupancy":result["action_seconds"]/wall if wall else None,
        "P_main_bytes":result["P_main"],"P_w_bytes":result["P_w"],
        "worker_PSS_bytes":result["worker_PSS"],"worker_RSS_bytes_record_only":result["worker_RSS_record_only"],
        "memory_cap_bytes":int(os.environ.get("V21K_MEMORY_CAP_BYTES","0")),
        "progress":progress,"diagnostics":diagnostics,"jsonl":str(jsonl),
        "flow_step":flow_step,"flow_sha256":_sha(Path(flow_dir)/f"ema_{flow_step}.msgpack"),
        "kb_mode":kb_mode,
        "devices":result["jax_devices"]}
    _write(target/"resources.json",resources)
    if collection_round is not None:_write(target/"summary.json",resources)
    return resources


def _kp_collect(round_id):
    round_id=int(round_id)
    step=FLOW_TOTAL_STEPS if round_id==1 else FLOW_TOTAL_STEPS+FINE_TUNE_STEPS
    flow_dir=FLOW if round_id==1 else ONLINE/f"round_{round_id-1}"/"flow"
    return _run_evaluation(f"collect_r{round_id}",COLLECT_SEEDS[round_id],step,
                           flow_dir=flow_dir,collection_round=round_id)


def _collection_records(directory):
    records=[]
    for ep in _read_jsonl(Path(directory)/"episodes.jsonl"):
        archive=np.load(ep["episode_npz"],mmap_mode="r",allow_pickle=False)
        obs=archive["observations"]
        decisions=ep.get("decisions",[])
        for i,d in enumerate(decisions):
            frame=min(i*WINDOW,len(obs)-1)
            prev_env=np.asarray(obs[frame-1],np.float64) if frame>0 else None
            prev_dec=np.asarray(obs[max(0,frame-WINDOW)],np.float64) if i>0 else None
            records.append({"seed":int(ep["seed"]),"frame":int(d.get("frame",frame)),
                "decision":int(i),"observation":np.asarray(obs[frame],np.float64),
                "velocity":_velocity(obs[frame],prev_env),"previous_decision_observation":prev_dec,
                "success":bool(ep["success"]),"episode_npz":ep["episode_npz"]})
        archive.close()
    return records


def _perturb_records(records, round_id, variant, constants):
    if not records:return []
    obs=np.stack([r["observation"] for r in records]).astype(np.float64)
    ix=_feature_indices();mu=np.asarray(constants["mu_p"],np.float64);std=np.asarray(constants["sigma_p_dim"],np.float64)
    noise=np.random.default_rng([int(round_id),int(variant)]).normal(size=(len(records),len(ix)))
    scaled=(obs[:,ix]-mu)/std
    obs[:,ix]=(scaled+float(constants["perturb_sigma"])*noise)*std+mu
    return [{**r,"observation":obs[i]} for i,r in enumerate(records)]


def _clip_kitchen_goals(out, constants):
    goals=np.asarray(out["goals"],np.float64)*np.asarray(constants["sigma_z"])+np.asarray(constants["mu_z"])
    limit=float(constants["P_max"])
    norms=np.linalg.norm(goals[...,:7],axis=-1)
    scale=np.minimum(1.,limit/np.maximum(norms,1e-300))
    goals[...,:7]*=scale[...,None]
    goalsbar=(goals-np.asarray(constants["mu_z"]))/np.asarray(constants["sigma_z"])
    slots=np.argmax(np.asarray(out["weights"],np.float64),axis=1)
    best=goals[np.arange(len(slots)),slots]
    out=dict(out);out["goals"]=goalsbar.astype(np.float32);out["best_motion"]=best[:,:7]
    out["clip_ratio"]=np.max(norms/np.maximum(limit,1e-300),axis=1)
    return out


def _kp_cx_labels(round_id):
    round_id=int(round_id);started=time.perf_counter()
    constants=_load_constants();table=_load_table()
    collection=ONLINE/f"round_{round_id}"/"collection"
    records=_collection_records(collection)
    if not records:raise RuntimeError(f"no collection decisions in {collection}")
    # Batch the E0 membership query for all decision states.
    from v21gf_candidates import query_candidates
    obs=np.stack([r["observation"] for r in records])
    q=_normal(_xk(obs),constants["mu_T"],constants["sigma_T"])
    queried=query_candidates(q,table,constants["tau_K"],constants["kappa_K"])
    inside=np.asarray(queried.E_size>0,bool)
    for i,r in enumerate(records):r["graph_inside"]=bool(inside[i]);r["nearest_distance"]=float(queried.nearest_dist[i])
    by_seed={}
    for i,r in enumerate(records):by_seed.setdefault(r["seed"],[]).append((i,r))
    selected_keys=set();departures=[];failed=0;total_cross=0
    for seed,items in by_seed.items():
        ep_row=next((e for e in _read_jsonl(collection/"episodes.jsonl") if int(e["seed"])==seed),None)
        if ep_row is None:continue
        if ep_row["success"]:continue
        failed+=1
        ins=np.asarray([r["graph_inside"] for _,r in items],bool)
        dep=[]
        for j,val in enumerate(ins):
            if val and not np.any(ins[j+1:min(j+4,len(ins))]):dep.append(j)
        departures.extend((seed,j) for j in dep)
        for j in dep:
            for k in range(max(0,j-3),j+1):
                if ins[k]:selected_keys.add(items[k][0])
    crossing=[records[i] for i in sorted(selected_keys)];total_cross=len(crossing)
    outputs=[]
    for lo in range(0,len(crossing),LABEL_BLOCK):
        base=_teacher(crossing[lo:lo+LABEL_BLOCK],allow_nearest=False,full_E=True)
        outputs.append(_clip_kitchen_goals(base,constants))
    def combine(pieces,key,shape,dtype):
        return np.concatenate([p[key] for p in pieces],axis=0) if pieces else np.empty(shape,dtype=dtype)
    original={key:combine(outputs,key,(0,*shape),dtype) for key,shape,dtype in (
        ("states",(S_DIM,),np.float32),("zhat",(Z_DIM,),np.float32),("mprev",(),np.uint8),
        ("valid",(),bool),("goals",(17,Z_DIM),np.float32),("weights",(17,),np.float32),
        ("energy",(17,),np.float32),("map_slot",(),bool),("nearest_dist",(),np.float64),
        ("best_motion",(7,),np.float64),("clip_ratio",(),np.float64))}
    cosine=[];variant_results=[]
    for v in range(1,5):
        pert=_perturb_records(crossing,round_id,v,constants)
        labels=[]
        for lo in range(0,len(pert),LABEL_BLOCK):
            labels.append(_clip_kitchen_goals(_teacher(pert[lo:lo+LABEL_BLOCK],allow_nearest=False,full_E=True),constants))
        vals={key:combine(labels,key,(0,*shape),dtype) for key,shape,dtype in (
            ("valid",(),bool),("best_motion",(7,),np.float64))}
        a=original["best_motion"];b=vals["best_motion"]
        denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        cs=np.zeros(len(a));ok=denom>0;cs[ok]=np.sum(a[ok]*b[ok],axis=1)/denom[ok]
        cs[~vals["valid"]]=0.0
        cosine.append(np.clip(cs,-1.,1.));variant_results.append((pert,labels))
    cosine_mean=np.mean(np.stack(cosine),axis=0) if total_cross else np.empty(0)
    accepted=(cosine_mean>=0.8)&np.asarray(original["valid"],bool)
    accept_idx=np.flatnonzero(accepted);outdir=ONLINE/f"round_{round_id}"/"cx_labels";outdir.mkdir(parents=True,exist_ok=True)
    row_parts={k:[] for k in ("states","zhat","mprev","valid","goals","weights","energy","source","rho")}
    map_flags=[];rho_values=[];dmins=[];source_counter=0
    def add(rows,labels,variant):
        nonlocal source_counter
        valid=np.flatnonzero(labels["valid"])
        for ii in valid:
            r=rows[int(ii)];source_counter+=1
            for name in ("states","zhat","mprev","goals","weights","energy"):
                row_parts[name].append(labels[name][ii])
            row_parts["source"].append((r["seed"],r["frame"],r["decision"],variant))
            row_parts["rho"].append(float(labels["clip_ratio"][ii]))
            map_flags.append(bool(labels["map_slot"][ii]));rho_values.append(float(labels["clip_ratio"][ii]))
            dmins.append(float(constants["kappa_K"]*r["nearest_distance"]))
    for ix in accept_idx:
        base={k:original[k][ix:ix+1] for k in original}
        add([crossing[ix]],base,0)
        for v,(pert,labels) in enumerate(variant_results,start=1):
            piece={k:combine(labels,k,(0,*shape),dtype)[ix:ix+1] for k,shape,dtype in (
                ("states",(S_DIM,),np.float32),("zhat",(Z_DIM,),np.float32),("mprev",(),np.uint8),
                ("valid",(),bool),("goals",(17,Z_DIM),np.float32),("weights",(17,),np.float32),
                ("energy",(17,),np.float32),("map_slot",(),bool),("nearest_dist",(),np.float64),
                ("best_motion",(7,),np.float64),("clip_ratio",(),np.float64))}
            add([pert[ix]],piece,v)
        for v in range(5,9):
            pert=_perturb_records([crossing[ix]],round_id,v,constants)
            lab=_clip_kitchen_goals(_teacher(pert,allow_nearest=False,full_E=True),constants)
            add(pert,lab,v)
    arrays={"states":np.asarray(row_parts["states"],np.float32).reshape(-1,S_DIM),
        "zhat":np.asarray(row_parts["zhat"],np.float32).reshape(-1,Z_DIM),
        "mprev":np.asarray(row_parts["mprev"],np.uint8),"valid":np.ones(len(row_parts["source"]),bool),
        "goals":np.asarray(row_parts["goals"],np.float32).reshape(-1,17,Z_DIM),
        "weights":np.asarray(row_parts["weights"],np.float32).reshape(-1,17),
        "energy":np.asarray(row_parts["energy"],np.float32).reshape(-1,17),
        "source":np.asarray(row_parts["source"],np.int32).reshape(-1,4),
        "rho":np.asarray(row_parts["rho"],np.float32)}
    hashes={}
    for key,value in arrays.items():
        path=outdir/f"{key}.npy";tmp=path.with_suffix(".npy.tmp")
        with tmp.open("wb") as f:np.save(f,value,allow_pickle=False);f.flush();os.fsync(f.fileno())
        tmp.replace(path);hashes[key]=_sha(path)
    pct=lambda vals:np.percentile(np.asarray(vals,np.float64),[10,50,90]).tolist() if len(vals) else None
    all_dmin=[float(constants["kappa_K"]*r["nearest_distance"]) for r in crossing]
    passed_dmin=[float(constants["kappa_K"]*crossing[int(i)]["nearest_distance"]) for i in accept_idx]
    summary={"round":round_id,"failed_episodes":failed,"departure_points":len(departures),
        "crossing_states":total_cross,"accepted_states":int(accepted.sum()),"training_rows":len(arrays["valid"]),
        "kappa_d_min_p10_p50_p90":pct(dmins),"perturbation_cosine_p10_p50_p90":pct(cosine_mean),
        "crossing_kappa_d_min_p50":float(np.percentile(all_dmin,50)) if all_dmin else None,
        "passed_original_kappa_d_min_p50":float(np.percentile(passed_dmin,50)) if passed_dmin else None,
        "P_max":float(constants["P_max"]),"MAP_slot_fraction":float(np.mean(map_flags)) if map_flags else None,
        "rho_p10_p50_p90":pct(rho_values),"array_sha256":hashes,"seconds":time.perf_counter()-started}
    _write(outdir/"summary.json",summary);return summary


def _kp_finetune(round_id):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr
    r=int(round_id);started=time.perf_counter()
    if r not in (1,2):raise ValueError("Kitchen fine-tuning supports rounds 1 and 2")
    out=ONLINE/f"round_{r}"/"flow";out.mkdir(parents=True,exist_ok=True)
    offline={name:np.load(LABELS/f"{name}.npy",mmap_mode="r",allow_pickle=False)
        for name in ("states","zhat","mprev","goals","weights","valid")}
    off_rows=np.flatnonzero(offline["valid"])
    online_groups=[];group_counts={}
    for rr in range(1,r+1):
        ld=ONLINE/f"round_{rr}"/"cx_labels"
        arrays={name:np.load(ld/f"{name}.npy",mmap_mode="r",allow_pickle=False)
                for name in ("states","zhat","mprev","goals","weights","valid")}
        ids=np.flatnonzero(arrays["valid"])
        online_groups.append((arrays,ids));group_counts[str(rr)]=len(ids)
    n_on=sum(group_counts.values())
    if not n_on:raise RuntimeError(f"round {r}: no valid online labels")
    f=min(0.25,50.0*n_on/(FLOW_BATCH*FINE_TUNE_STEPS))
    n_online_batch=max(1,int(round(FLOW_BATCH*f)))
    start_state=(FLOW/"training_state.msgpack") if r==1 else (ONLINE/"round_1"/"flow"/"training_state.msgpack")
    start_step=300000+20000*(r-1);end_step=start_step+20000
    model,template=_flow_model();optimizer=optax.scale_by_adam()
    state_template=(template,template,optimizer.init(template),jax.random.PRNGKey(0))
    params,ema,opt_state,key=serial.from_bytes(state_template,start_state.read_bytes())
    @jax.jit
    def update(params,ema,opt_state,key,local_step,condition,target):
        key,kt,ke=jax.random.split(key,3)
        times=DQCAgent.sample_adaln_flow_times(kt,FLOW_BATCH)
        noise=jax.random.normal(ke,target.shape);mixed=(1.-times)*noise+times*target
        def objective(p):
            pred=model.apply({"params":p},condition,actions=mixed,times=times)
            return jnp.mean((pred-(target-noise))**2)
        loss,grad=jax.value_and_grad(objective)(params)
        updates,opt_state=optimizer.update(grad,opt_state,params)
        lr=actor_warmup_cosine_lr(local_step,peak_lr=3e-5,warmup_steps=500,total_steps=FINE_TUNE_STEPS)
        params=optax.apply_updates(params,jax.tree.map(lambda x:-lr*x,updates))
        decay=DQCAgent.ema_decay(local_step+start_step)
        ema=jax.tree.map(lambda a,b:decay*a+(1.-decay)*b,ema,params)
        return params,ema,opt_state,key,loss
    rng=np.random.default_rng(r);mse=[];map_count=0;sampled=0
    ends=np.cumsum([len(ids) for _,ids in online_groups],dtype=np.int64)
    offsets=np.r_[0,ends[:-1]]
    for step in range(FINE_TUNE_STEPS):
        noff=FLOW_BATCH-n_online_batch
        selected_off=rng.choice(off_rows,size=noff,replace=True)
        batch={name:np.empty((FLOW_BATCH,*offline[name].shape[1:]),dtype=offline[name].dtype)
               for name in ("states","zhat","mprev","goals","weights")}
        for name in batch:batch[name][:noff]=offline[name][selected_off]
        selected_on=rng.integers(0,n_on,size=n_online_batch)
        group_id=np.searchsorted(ends,selected_on,side="right")
        for gi,(arrays,ids) in enumerate(online_groups):
            slots=np.flatnonzero(group_id==gi)
            if not len(slots):continue
            chosen=ids[selected_on[slots]-offsets[gi]]
            for name in batch:batch[name][noff+slots]=arrays[name][chosen]
        cdf=np.cumsum(np.asarray(batch["weights"],np.float64),axis=1)
        u=rng.random(FLOW_BATCH)[:,None]*cdf[:,-1:]
        slot=np.count_nonzero(cdf<=u,axis=1)
        map_count+=int(np.count_nonzero(slot==16));sampled+=FLOW_BATCH
        target=np.asarray(batch["goals"][np.arange(FLOW_BATCH),slot],np.float32)
        cond=np.concatenate((np.asarray(batch["states"],np.float32),
            np.asarray(batch["mprev"][:,None]*batch["zhat"],np.float32),
            np.asarray(batch["mprev"][:,None],np.float32)),axis=1)
        params,ema,opt_state,key,loss=update(params,ema,opt_state,key,np.int32(step),jnp.asarray(cond),jnp.asarray(target))
        done=step+1
        if done%5000==0:
            val=float(loss);mse.append({"global_step":start_step+done,"mse":val})
            print(f"KP_F_{r} step={done}/20000 global={start_step+done} mse={val:.8g}",flush=True)
    ema_sha=_save_tree(out/f"ema_{end_step}.msgpack",ema)
    state_sha=_save_tree(out/"training_state.msgpack",(params,ema,opt_state,key))
    result={"round":r,"steps":FINE_TUNE_STEPS,"global_start":start_step,"global_end":end_step,
        "seconds":time.perf_counter()-started,"N_on":int(n_on),"N_on_by_round":group_counts,
        "N_off":int(len(off_rows)),"f":f,"n_online_batch":n_online_batch,
        "actual_online_fraction":n_online_batch/FLOW_BATCH,"online_row_average_reuse":
            n_online_batch*FINE_TUNE_STEPS/n_on,"mse_every_5000":mse,"EMA_sha256":ema_sha,
        "training_state_sha256":state_sha,"map_slot_fraction":map_count/max(1,sampled),
        "devices":[str(x) for x in jax.devices()]}
    _write(out/"summary.json",result);return result


def _evaluation_summary(path,seeds):
    rows=_read_jsonl(path);by={int(x["seed"]):x for x in rows}
    if not set(seeds).issubset(by):return None
    vals=[by[int(s)] for s in seeds]
    return {"score":float(np.mean([x["normalized_score"] for x in vals])),
        "success":int(sum(bool(x["success"]) for x in vals)),
        "score280":float(np.mean([x["normalized_score_280"] for x in vals])),
        "goals":{g:float(np.mean([x["goal_first_frames"].get(g) is not None for x in vals]))
            for g in TARGET_TASKS}}


def _decision_diagnostic_summary(path):
    rows=_read_jsonl(path)
    sizes=[];coherence=[];sign_changes=0
    for episode in rows:
        for decision in episode.get("decisions",[]):
            sizes.append(int(decision.get("E_size",0)))
            if decision.get("coherence") is not None:
                coherence.append(float(decision["coherence"]))
            sign_changes+=int(bool(decision.get("gripper_sign_change")))
    count=len(sizes)
    return {"decisions":count,"E_empty_fraction":float(np.mean(np.asarray(sizes)==0)) if count else None,
        "E_size_p50":float(np.percentile(sizes,50)) if count else None,
        "coherence_p50":float(np.percentile(coherence,50)) if coherence else None,
        "gripper_sign_change_rate":sign_changes/count if count else None}


def _kb_decision_summary(path):
    decisions=[d for episode in _read_jsonl(path) for d in episode.get("decisions",[])]
    if not decisions:return {"decisions":0,"A_empty_fraction":None,"A_size_p50":None,
        "k0_filtered_by_B_fraction":None,"selected_B_p10":None,"selected_B_p50":None,
        "E_empty_fraction":None,"p_max_p50":None}
    scores=np.asarray([float(d["selected_B"]) for d in decisions],np.float64)
    a_sizes=[];a_empty=[];k0_filtered=[]
    for d in decisions:
        b=np.asarray(d["B_k"],np.float64)
        if d.get("kb_mode")=="full":
            size=int(np.count_nonzero(b>=0.5));empty=(size==0)
        else:
            size=int(len(b));empty=False
        a_sizes.append(size);a_empty.append(empty);k0_filtered.append(bool(b[0]<0.5))
    return {"decisions":len(decisions),
        "A_empty_fraction":float(np.mean(a_empty)),
        "A_size_p50":float(np.percentile(a_sizes,50)),
        "k0_filtered_by_B_fraction":float(np.mean(k0_filtered)),
        "selected_B_p10":float(np.percentile(scores,10)),
        "selected_B_p50":float(np.percentile(scores,50)),
        "E_empty_fraction":float(np.mean([int(d["E_size"])==0 for d in decisions])),
        "p_max_p50":float(np.percentile([float(d["p_max"]) for d in decisions],50))}


def _report_kb():
    rows=[]
    for mode in ("full","noB"):
        s0=_evaluation_summary(EVAL/f"KB_{mode}_s0"/"episodes.jsonl",tuple(range(0,50)))
        s1=_evaluation_summary(EVAL/f"KB_{mode}_s1"/"episodes.jsonl",SEEDS_S1)
        if s0 is None or s1 is None:raise RuntimeError(f"KB evaluation is incomplete: {mode}")
        combined_goals={goal:round((s0["goals"][goal]+s1["goals"][goal])/2,6) for goal in TARGET_TASKS}
        rows.append({"mode":mode,"s0":s0,"s1":s1,
            "combined_score":(s0["score"]+s1["score"])/2,
            "combined_success":s0["success"]+s1["success"],"goals":combined_goals})
    b=json.loads((BOUNDARY/"train.json").read_text())
    lines=["# Graph Critic v2.1kb — Kitchen partial", "", "## 1. 평가", "",
        "| 구성 | seed 0–49 점수 / 성공 / 280 점수 | seed 1000–1049 점수 / 성공 / 280 점수 | 합산 100 에피소드 점수 / 성공 | 목표별 완료율 (합산) |",
        "|---|---:|---:|---:|---|"]
    for row in rows:
        a,c=row["s0"],row["s1"]
        goals=json.dumps(row["goals"],sort_keys=True,separators=(",",":"))
        lines.append(f"| KB_{row['mode']} | {a['score']:.4f} / {a['success']}/50 / {a['score280']:.4f} | "
            f"{c['score']:.4f} / {c['success']}/50 / {c['score280']:.4f} | "
            f"{row['combined_score']:.4f} / {row['combined_success']}/100 | {goals} |")
    lines.extend(["", "| 참고 구성 | seed 0–49 점수 / 성공 | seed 1000–1049 점수 / 성공 | 합산 점수 / 성공 |",
        "|---|---:|---:|---:|",
        "| v2.1kp offline 300k (K=1) | 58.0 / 11 | 68.0 / 21 | 63.0 / 32 |",
        "| 이전 GC N=32 300k | 78.5 / 31 | 69.5 / 25 | 74.0 / 56 |",
        "", "## 2. B 학습 기록", "",
        "| 쌍 수 | 양성 | 음성 | 이탈 쌍 | train 쌍 | 검증 쌍 | best step | 검증 BCE | AUC | 양성 정확도 | 음성 정확도 | 이탈 쌍 정확도 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    val=b["validation"]
    def fmt(v):return "—" if v is None else f"{float(v):.6f}"
    lines.append(f"| {b['pairs']} | {b['positive_pairs']} | {b['negative_pairs']} | {b['boundary_exit_pairs']} | "
        f"{b['train_pairs']} | {b['validation_pairs']} | {b['best_step']} | {fmt(b['best_validation_bce'])} | "
        f"{fmt(val['auc'])} | {fmt(val['positive_accuracy'])} | {fmt(val['negative_accuracy'])} | "
        f"{fmt(val['exit_pair_accuracy'])} |")

    lines.extend(["", "## 3. 결정 진단", "",
        "| 구성 | seed | 결정 수 | A 빈 비율 | |A| p50 | k=0 B 제외 비율 | 선택 B p10 | 선택 B p50 | E 빈 비율 | p_max p50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for mode in ("full","noB"):
        for suffix,seeds in (("s0",tuple(range(0,50))),("s1",SEEDS_S1)):
            path=EVAL/f"KB_{mode}_{suffix}"/"episodes.jsonl"
            d=_kb_decision_summary(path)
            lines.append(f"| KB_{mode} | {suffix} | {d['decisions']} | {fmt(d['A_empty_fraction'])} | "
                f"{fmt(d['A_size_p50'])} | {fmt(d['k0_filtered_by_B_fraction'])} | "
                f"{fmt(d['selected_B_p10'])} | {fmt(d['selected_B_p50'])} | "
                f"{fmt(d['E_empty_fraction'])} | {fmt(d['p_max_p50'])} |")

    stages=["KB_train","KB_E_full_s0","KB_E_full_s1","KB_E_noB_s0","KB_E_noB_s1"]
    if (RUN_LOGS/"KB_report.stage.json").is_file() and (RUN_LOGS/"KB_report.watch.json").is_file():
        stages.append("KB_report")
    lines.extend(["", "## 4. 단계별 시간·메모리", "",
        "| 단계 | W | episodes/s | wall s | MemoryMax bytes | 최대 PSS bytes | 최대 RSS bytes (기록) | 종료 코드 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for stage in stages:
        rec=json.loads((RUN_LOGS/f"{stage}.stage.json").read_text())
        watch=json.loads((RUN_LOGS/f"{stage}.watch.json").read_text())
        result=rec.get("result",{});exit_path=OUT/"logs"/f"{stage}.exit-code"
        exit_code=int(exit_path.read_text().strip()) if exit_path.exists() else watch.get("exit_code","—")
        lines.append(f"| {stage} | {result.get('W','—')} | {fmt(result.get('episodes_per_second'))} | "
            f"{float(rec.get('wall_seconds',0)):.3f} | {watch.get('memory_cap_bytes','—')} | "
            f"{watch.get('max_process_tree_pss_bytes','—')} | "
            f"{watch.get('max_process_tree_rss_bytes_record_only','—')} | {exit_code} |")
    commits=subprocess.run(["git","log","--oneline","origin/v2.1oc..HEAD"],cwd=ROOT,
        check=False,text=True,capture_output=True).stdout.strip()
    lines.extend(["", "## 5. 커밋 목록 (보고서 커밋 전)", "", commits or "변경 없음", "",
        "## push 명령", "", "```bash",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc",
        "```",""])
    KB_REPORT.parent.mkdir(parents=True,exist_ok=True);KB_REPORT.write_text("\n".join(lines),encoding="utf-8")
    return {"report":str(KB_REPORT),"bytes":KB_REPORT.stat().st_size,"evaluations":len(rows)}


def _report():
    policies=[]
    for step in FLOW_CHECKPOINTS:
        label=FLOW_LABELS[step]
        policies.append((f"offline {label}",EVAL/f"KP_E_off_{label}_s1"/"episodes.jsonl",
                         SEEDS_S1,EVAL/f"KP_E_off_{label}_s2"/"episodes.jsonl",SEEDS_S2))
    for r in (1,2):
        policies.append((f"pi{r}",ONLINE/f"round_{r}"/"eval_s1"/"episodes.jsonl",SEEDS_S1,
                         ONLINE/f"round_{r}"/"eval_s2"/"episodes.jsonl",SEEDS_S2))
    lines=["# Graph Critic v2.1kp — Kitchen partial", "", "## 1. 결과", "",
      "| 정책 | seed 1000–1049 점수 / 성공 / 280점수 | seed 1050–1099 점수 / 성공 / 280점수 | 목표별 완료율 (s1) |",
      "|---|---:|---:|---|"]
    for name,p1,s1,p2,s2 in policies:
        a=_evaluation_summary(p1,s1);b=_evaluation_summary(p2,s2)
        if a is None and b is None:continue
        def cell(x):
            return "—" if x is None else f"{x['score']:.4f} / {x['success']}/50 / {x['score280']:.4f}"
        goals="—" if a is None else json.dumps(a["goals"],sort_keys=True)
        lines.append(f"| {name} | {cell(a)} | {cell(b)} | {goals} |")
    lines.extend(["", "참고(v2.1k, 다른 방법, seed 1000–1049): BC 300k 51.0 / 0%; GSR 250k 44.5 / 16%; "
      "GC N=32 300k 69.5 / 50%; GC 200k 72.0 / 48%.","", "## 2. 상수", ""])
    if (DATA/"summary.json").exists():
        d=json.loads((DATA/"summary.json").read_text());c=_load_constants()
        lines.append(f"τ_K={c['tau_K']:.12g}; κ_K={c['kappa_K']:.12g}; κ_z={c['kappa_z']:.12g}; "
            f"perturb_sigma={c['perturb_sigma']:.12g}; candidate_rows={d['candidate_rows']}; "
            f"P_max={c.get('P_max',float('nan')):.12g}.")
        lines.append("섭동 보정: "+json.dumps(c["perturb_sigma_calibration"],separators=(",",":")))
    lines.extend(["", "## 3. inverse, 라벨, flow", ""])
    if (INVERSE/"summary.json").is_file():
        inv=json.loads((INVERSE/"summary.json").read_text())
        lines.extend(["| seed | best step | val MSE | seconds | sha256 |","|---:|---:|---:|---:|---|"])
        for x in inv["models"]:lines.append(f"| {x['seed']} | {x['best_step']} | {x['best_val_mse']:.8g} | {x['seconds']:.3f} | {x['sha256']} |")
    label_summary_path=LABELS/"summary.json"
    if label_summary_path.is_file():
        d=json.loads(label_summary_path.read_text());batches=d.get("batch_records",[])
        total=sum(int(x["count"]) for x in batches)
        valid=sum(int(x["valid"]) for x in batches)
        e_empty=sum(int(x["E_empty"]) for x in batches)
        e_s_empty=sum(int(x["E_s_empty"]) for x in batches)
        replacements=sum(int(x["nearest_replacement"]) for x in batches)
        map_slots=sum(int(x["map_slot"]) for x in batches)
        lines.extend(["", "| 행 수 | valid 행 | valid 비율 | E 빈 비율 | E_s 빈 비율 | 대체 행 | MAP 슬롯 비율 | w_MAP p50 | P_max | 초 |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        lines.append(f"| {total} | {valid} | {valid/max(1,total):.8f} | {e_empty/max(1,total):.8f} | "
          f"{e_s_empty/max(1,total):.8f} | {replacements} | {map_slots/max(1,valid):.8f} | "
          f"{d.get('w_MAP_p50') if d.get('w_MAP_p50') is not None else '—'} | "
          f"{d.get('P_max','—')} | {d.get('seconds',0):.3f} |")
    flow_summary_path=FLOW/"summary.json"
    if flow_summary_path.is_file():
        d=json.loads(flow_summary_path.read_text())
        lines.extend(["", f"flow steps={d.get('steps','—')}; training_rows={d.get('training_rows','—')}; "
          f"seconds={float(d.get('seconds',0)):.3f}; map_slot_fraction={d.get('map_slot_fraction','—')}; "
          f"training_state_sha256={d.get('training_state_sha256','—')}.", "",
          "| flow step | MSE | EMA sha256 |", "|---:|---:|---|"])
        for x in d.get("mse_every_10000",[]):
            step=int(x["step"]);lines.append(f"| {step} | {float(x['mse']):.8g} | {d.get('checkpoints',{}).get(str(step),'—')} |")
    lines.extend(["", "## 4. 온라인 수집·교차 라벨·미세조정", ""])
    lines.extend(["| round | 수집 score | 수집 성공 | score 280 | W | CX 실패 episode | 이탈 | 교차 상태 | 통과 상태 | 학습 행 | κd_min p50 | MAP 슬롯 비율 | "
      "N_on | f | online batch | 실제 online 비율 | 행 평균 재사용 | flow seconds | EMA sha256 | MSE 5k 기록 |",
      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"])
    for r in (1,2):
        base=ONLINE/f"round_{r}"
        collection=base/"collection"/"episodes.jsonl"
        collected=_evaluation_summary(collection,COLLECT_SEEDS[r])
        cx_path=base/"cx_labels"/"summary.json"
        ft_path=base/"flow"/"summary.json"
        cx=json.loads(cx_path.read_text()) if cx_path.is_file() else {}
        ft=json.loads(ft_path.read_text()) if ft_path.is_file() else {}
        score="—" if collected is None else f"{collected['score']:.4f}"
        success="—" if collected is None else f"{collected['success']}/50"
        score280="—" if collected is None else f"{collected['score280']:.4f}"
        mse=json.dumps(ft.get("mse_every_5000",[]),separators=(",",":"))
        lines.append(f"| {r} | {score} | {success} | {score280} | "
          f"{json.loads((base/'collection'/'resources.json').read_text()).get('W','—') if (base/'collection'/'resources.json').is_file() else '—'} | "
          f"{cx.get('failed_episodes','—')} | {cx.get('departure_points','—')} | {cx.get('crossing_states','—')} | "
          f"{cx.get('accepted_states','—')} | {cx.get('training_rows','—')} | {cx.get('crossing_kappa_d_min_p50','—')} | "
          f"{cx.get('MAP_slot_fraction','—')} | {ft.get('N_on','—')} | {ft.get('f','—')} | "
          f"{ft.get('n_online_batch','—')} | {ft.get('actual_online_fraction','—')} | "
          f"{ft.get('online_row_average_reuse','—')} | {ft.get('seconds','—')} | {ft.get('EMA_sha256','—')} | `{mse}` |")
    lines.extend(["", "## 5. 결정 진단", ""])
    for p in sorted(EVAL.glob("KP_E_*/resources.json")):
        d=json.loads(p.read_text());summary=_decision_diagnostic_summary(Path(d["jsonl"]))
        lines.append(f"{p.relative_to(ROOT)}: `{json.dumps(summary,separators=(',',':'))}`")
    for p in sorted(ONLINE.glob("round_*/eval_*/resources.json")):
        d=json.loads(p.read_text());summary=_decision_diagnostic_summary(Path(d["jsonl"]))
        lines.append(f"{p.relative_to(ROOT)}: `{json.dumps(summary,separators=(',',':'))}`")
    lines.extend(["", "## 6. 시간·메모리·커밋", "",
      "| 단계 | W | episodes/s | wall s | MemoryMax bytes | 최대 PSS bytes | 최대 RSS bytes (기록) | exit |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for p in sorted(RUN_LOGS.glob("*.stage.json")):
        rec=json.loads(p.read_text());watch=RUN_LOGS/f"{rec['stage']}.watch.json"
        w=json.loads(watch.read_text()) if watch.exists() else {}
        stage_result=rec.get("result",{})
        workers=stage_result.get("W","—")
        rate=stage_result.get("episodes_per_second")
        rate_text="—" if rate is None else f"{float(rate):.4f}"
        lines.append(f"| {rec['stage']} | {workers} | {rate_text} | {rec.get('wall_seconds',0):.3f} | "
            f"{w.get('memory_cap_bytes','—')} | {w.get('max_process_tree_pss_bytes','—')} | "
            f"{w.get('max_process_tree_rss_bytes_record_only','—')} | {w.get('exit_code','—')} |")
    try:
        commits=subprocess.run(["git","log","--oneline","origin/v2.1oc..HEAD"],cwd=ROOT,
            check=False,text=True,capture_output=True).stdout.strip()
    except Exception:commits=""
    lines.extend(["", "커밋 목록(보고서 커밋 전):", "", commits or "변경 없음", "",
      "## push 명령", "", "```bash",
      "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc",
      "```",""])
    REPORT.parent.mkdir(parents=True,exist_ok=True);REPORT.write_text("\n".join(lines),encoding="utf-8")
    return {"report":str(REPORT),"bytes":REPORT.stat().st_size,"policy_rows":len(policies)}


def _report_screen():
    policies=[]
    for step in FLOW_CHECKPOINTS:
        label=FLOW_LABELS[step]
        policies.append((f"offline {label}",f"off_{label}",step,FLOW))
    for r,step in ((1,320000),(2,340000)):
        policies.append((f"π{r}",f"r{r}",step,ONLINE/f"round_{r}"/"flow"))

    rows=[]
    for name,key,step,flow_dir in policies:
        screen=_evaluation_summary(EVAL/f"screen_{key}"/"episodes.jsonl",SEEDS_SCREEN)
        if screen is None:
            raise RuntimeError(f"screen evaluation is incomplete: {name}")
        if key.startswith("off_"):
            old_path=EVAL/f"KP_E_{key}_s1"/"episodes.jsonl"
        else:
            r=int(key[1:])
            old_path=ONLINE/f"round_{r}"/"eval_s1"/"episodes.jsonl"
        old=_evaluation_summary(old_path,SEEDS_S1)
        if old is None:
            raise RuntimeError(f"existing seed 1000–1049 evaluation is missing: {name}")
        combined_score=(screen["score"]+old["score"])/2.0
        combined_success=screen["success"]+old["success"]
        rows.append({"name":name,"key":key,"step":step,"screen":screen,"old":old,
                     "combined_score":combined_score,"combined_success":combined_success})

    lines=["# Graph Critic v2.1kp — screening-seed evaluation", "", "## 1. 평가 결과", "",
        "| 정책 | seed 0–49 점수 / 성공 / 280점수 | seed 1000–1049 점수 / 성공 (기존) | 합산 100 에피소드 점수 평균 / 성공 | 목표별 완료율 (seed 0–49) |",
        "|---|---:|---:|---:|---|"]
    for row in rows:
        a,b=row["screen"],row["old"]
        goals=json.dumps(a["goals"],sort_keys=True,separators=(",",":"))
        lines.append(f"| {row['name']} | {a['score']:.4f} / {a['success']}/50 / {a['score280']:.4f} | "
            f"{b['score']:.4f} / {b['success']}/50 | {row['combined_score']:.4f} / {row['combined_success']}/100 | {goals} |")

    offline=[row for row in rows if row["key"].startswith("off_") and row["step"]>=100000]
    avg_score=float(np.mean([row["combined_score"] for row in offline]))
    avg_success=sum(row["combined_success"] for row in offline)
    best=max(offline,key=lambda row:row["combined_score"])
    lines.append(f"| offline 100k–300k 평균 (5개) | — | — | {avg_score:.4f} / {avg_success}/500 | — |")
    lines.append(f"| offline 최고 (step {best['step']}) | — | — | {best['combined_score']:.4f} / {best['combined_success']}/100 | — |")

    ref=[("GC N=32","50k",44.0,10.0),("GC N=32","100k",64.0,32.0),
         ("GC N=32","150k",69.0,40.0),("GC N=32","200k",77.0,60.0),
         ("GC N=32","250k",72.5,50.0),("GC N=32","300k",78.5,62.0),
         ("GC N=32 평균","100k–300k",72.2,48.8),
         ("BC 평균","100k–300k",50.0,0.4),("GSR 평균","100k–300k",37.5,11.2)]
    lines.extend(["", "## 2. 참고 상수 (v2.1k, seed 0–49)", "",
        "| 정책 | checkpoint | 점수 | 성공률 (%) |","|---|---:|---:|---:|"])
    for policy,checkpoint,score,success in ref:
        lines.append(f"| {policy} | {checkpoint} | {score:.1f} | {success:.1f} |")

    lines.extend(["", "## 3. 평가 단계 시간·메모리", "",
        "| 단계 | W | episodes/s | wall s | MemoryMax bytes | 최대 PSS bytes | 최대 RSS bytes (기록) | 종료 코드 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    screen_stages=[f"KP_E_screen_off_{FLOW_LABELS[step]}" for step in FLOW_CHECKPOINTS]+[
        "KP_E_screen_r1","KP_E_screen_r2"]
    for stage in screen_stages:
        stage_file=RUN_LOGS/f"{stage}.stage.json"
        watch_file=RUN_LOGS/f"{stage}.watch.json"
        exit_file=OUT/"logs"/f"{stage}.exit-code"
        if not stage_file.is_file() or not watch_file.is_file():
            raise RuntimeError(f"stage resource record is missing: {stage}")
        rec=json.loads(stage_file.read_text());watch=json.loads(watch_file.read_text())
        result=rec.get("result",{})
        exit_code=int(exit_file.read_text().strip()) if exit_file.is_file() else watch.get("exit_code","—")
        lines.append(f"| {stage} | {result.get('W','—')} | {result.get('episodes_per_second',0):.4f} | "
            f"{rec.get('wall_seconds',0):.3f} | {watch.get('memory_cap_bytes','—')} | "
            f"{watch.get('max_process_tree_pss_bytes','—')} | "
            f"{watch.get('max_process_tree_rss_bytes_record_only','—')} | {exit_code} |")
    try:
        commits=subprocess.run(["git","log","--oneline","origin/v2.1oc..HEAD"],cwd=ROOT,
            check=False,text=True,capture_output=True).stdout.strip()
    except Exception:commits=""
    lines.extend(["", "## 4. 커밋 목록 (보고서 커밋 전)", "", commits or "변경 없음", "",
        "## push 명령", "", "```bash",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc",
        "```",""])
    SCREEN_REPORT.parent.mkdir(parents=True,exist_ok=True)
    SCREEN_REPORT.write_text("\n".join(lines),encoding="utf-8")
    return {"report":str(SCREEN_REPORT),"bytes":SCREEN_REPORT.stat().st_size,
            "evaluation_rows":len(rows),"screen_episodes":len(rows)*len(SEEDS_SCREEN)}


STAGE_ORDER=(
    ["KP_data","KP_inverse","KP_labels","KP_flow"]+
    [f"KP_E_off_{FLOW_LABELS[step]}_s1" for step in FLOW_CHECKPOINTS]+
    ["KP_E_off_300k_s2","KP_collect_1","KP_CX_L_1","KP_F_1","KP_E_r1_s1","KP_E_r1_s2",
     "KP_collect_2","KP_CX_L_2","KP_F_2","KP_E_r2_s1","KP_E_r2_s2","KP_report"]+
    [f"KP_E_screen_off_{FLOW_LABELS[step]}" for step in FLOW_CHECKPOINTS]+
    ["KP_E_screen_r1","KP_E_screen_r2","KP_screen_report","KB_train",
     "KB_E_full_s0","KB_E_full_s1","KB_E_noB_s0","KB_E_noB_s1","KB_report"])


def _stage_artifact(stage):
    if stage=="KP_data":return DATA/"summary.json"
    if stage=="KP_inverse":return INVERSE/"summary.json"
    if stage=="KP_labels":return LABELS/"summary.json"
    if stage=="KP_flow":return FLOW/"summary.json"
    if stage.startswith("KP_E_off_"):return EVAL/stage/"resources.json"
    if stage.startswith("KP_E_screen_"):
        suffix=stage.removeprefix("KP_E_screen_")
        return EVAL/f"screen_{suffix}"/"resources.json"
    if stage.startswith("KP_E_r"):
        r=int(stage.split("_r")[1][0]);suffix=stage.split("_")[-1]
        return ONLINE/f"round_{r}"/f"eval_{suffix}"/"resources.json"
    if stage.startswith("KP_collect_"):
        r=int(stage.rsplit("_",1)[1]);return ONLINE/f"round_{r}"/"collection"/"resources.json"
    if stage.startswith("KP_CX_L_"):
        r=int(stage.rsplit("_",1)[1]);return ONLINE/f"round_{r}"/"cx_labels"/"summary.json"
    if stage.startswith("KP_F_"):
        r=int(stage.rsplit("_",1)[1]);return ONLINE/f"round_{r}"/"flow"/"summary.json"
    if stage=="KP_report":return REPORT
    if stage=="KP_screen_report":return SCREEN_REPORT
    if stage=="KB_train":return BOUNDARY/"train.json"
    if stage.startswith("KB_E_"):
        name=stage.removeprefix("KB_E_")
        return EVAL/f"KB_{name}"/"resources.json"
    if stage=="KB_report":return KB_REPORT
    raise ValueError(stage)


def _execute_stage(stage):
    started=time.perf_counter()
    if stage=="KP_data":result=_kp_data()
    elif stage=="KP_inverse":result=_kp_inverse()
    elif stage=="KP_labels":result=_kp_labels()
    elif stage=="KP_flow":result=_kp_flow()
    elif stage.startswith("KP_E_off_"):
        tail=stage.removeprefix("KP_E_off_");parts=tail.split("_");suffix=parts[-1];value=parts[0]
        step=int(value[:-1])*1000 if value.endswith("k") else int(value)
        result=_run_evaluation(stage,SEEDS_S1 if suffix=="s1" else SEEDS_S2,step)
    elif stage.startswith("KP_E_screen_off_"):
        suffix=stage.removeprefix("KP_E_screen_")
        value=suffix.removeprefix("off_")
        step=int(value[:-1])*1000 if value.endswith("k") else int(value)
        result=_run_evaluation(stage,SEEDS_SCREEN,step,
            eval_output_directory=EVAL/f"screen_{suffix}",write_progress=False)
    elif stage=="KP_collect_1":result=_kp_collect(1)
    elif stage=="KP_collect_2":result=_kp_collect(2)
    elif stage.startswith("KP_CX_L_"):result=_kp_cx_labels(int(stage.rsplit("_",1)[1]))
    elif stage.startswith("KP_F_"):result=_kp_finetune(int(stage.rsplit("_",1)[1]))
    elif stage.startswith("KP_E_r"):
        r=int(stage.split("_r")[1][0]);suffix=stage.split("_")[-1]
        flow_step=300000+20000*r;flow_dir=ONLINE/f"round_{r}"/"flow"
        result=_run_evaluation(stage,SEEDS_S1 if suffix=="s1" else SEEDS_S2,flow_step,flow_dir=flow_dir)
    elif stage in ("KP_E_screen_r1","KP_E_screen_r2"):
        r=int(stage[-1]);flow_step=300000+20000*r;flow_dir=ONLINE/f"round_{r}"/"flow"
        result=_run_evaluation(stage,SEEDS_SCREEN,flow_step,flow_dir=flow_dir,
            eval_output_directory=EVAL/f"screen_r{r}",write_progress=False)
    elif stage=="KP_report":result=_report()
    elif stage=="KP_screen_report":result=_report_screen()
    elif stage=="KB_train":result=_kb_train()
    elif stage.startswith("KB_E_"):
        name=stage.removeprefix("KB_E_");mode,seed_name=name.rsplit("_",1)
        if mode not in ("full","noB") or seed_name not in ("s0","s1"):
            raise ValueError(f"unsupported KB evaluation stage {stage}")
        seeds=tuple(range(0,50)) if seed_name=="s0" else SEEDS_S1
        result=_run_evaluation(stage,seeds,300000,kb_mode=mode,
            eval_output_directory=EVAL/f"KB_{name}",write_progress=False)
    elif stage=="KB_report":result=_report_kb()
    else:raise ValueError(stage)
    artifact=_stage_artifact(stage)
    record={"stage":stage,"status":"completed","artifact":str(artifact),
        "wall_seconds":time.perf_counter()-started,"result":result}
    _write(RUN_LOGS/f"{stage}.stage.json",record)
    return record


def _main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=STAGE_ORDER)
    args=parser.parse_args()
    try:
        result=_execute_stage(args.stage)
        print(json.dumps(_jsonable(result),indent=2,sort_keys=True),flush=True)
        return 0
    except BaseException as exc:
        _write(RUN_LOGS/f"{args.stage}.failure.json",{"stage":args.stage,"status":"failed",
            "error_type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc()})
        raise


if __name__=="__main__":
    raise SystemExit(_main())



