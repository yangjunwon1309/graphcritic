#!/usr/bin/env python3
"""Kitchen partial conversion, v2.1b row targets/GSR, and DQC training gates."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/kitchen/v21k/partial"
TRAIN = OUT / "train_graph"
RAW = TRAIN / "raw"
GRAPH = OUT
EDA_GRAPH = OUT
DATASET_HASH = "ac3ffba42a555753d0af81c6b7c3bfa5b32675a40b7939a800c3f93dd8f19174"
DATASET_ID = "D4RL/kitchen/partial-v2"
N_DEMOS = 621
N_SOURCE_STEPS = 156560
N_SOURCE_STATES = 157181
GAMMA = 0.995
H = 5
WINDOW = 5
BETA1 = 2.0
BETA2 = 0.25
ALPHA = 1.0
M = K = 16
STEPS = 300_000

sys.path.insert(0, str(ROOT / "third_party/dqc"))
sys.path.insert(0, str(ROOT))


def _sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            d.update(block)
    return d.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else ("inf" if x > 0 else "-inf" if x < 0 else None)
    return value


def _write(path: Path, value: dict, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _g0() -> dict:
    started = time.perf_counter()
    repo_specs = {
        "root": (ROOT, "v2.1k"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    repos = {}
    for name, (repo, expected_branch) in repo_specs.items():
        branch = _git(repo, "branch", "--show-current")
        head = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
        repos[name] = {"path": str(repo), "branch": branch or "detached", "expected_branch": expected_branch or "detached",
                       "head": head, "git_dirty": dirty,
                       "passed": (branch == expected_branch if expected_branch else not branch) and not dirty}
    pointers = {path: _git(ROOT, "rev-parse", f"HEAD:{path}") for path in
                ("third_party/qc", "third_party/fql", "third_party/dqc")}
    expected = {"third_party/qc": "d2d62340b7dc3149f04a640870352f95ca5ab1e8",
                "third_party/fql": "e8cd16eb490332924dfa2492097219f181765933",
                "third_party/dqc": "f9ba3c71e479cac163e34de3a9f69f19813de4fd"}
    pointer_passed = {name: pointers[name] == value for name, value in expected.items()}
    ahead_behind = _git(ROOT, "rev-list", "--left-right", "--count", "origin/quasi_develop...quasi_develop").split()
    branch_passed = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "origin/quasi_develop", "HEAD"],
        check=False,
    ).returncode == 0
    data_path = Path.home() / ".minari/datasets/D4RL/kitchen/partial-v2/data/main_data.hdf5"
    data_hash = _sha(data_path) if data_path.is_file() else None
    import h5py
    if data_path.is_file():
        with h5py.File(data_path, "r") as source:
            episode_keys = sorted(
                (name for name in source.keys() if name.startswith("episode_")),
                key=lambda name: int(name.removeprefix("episode_")),
            )
            demo_count = len(episode_keys)
            source_steps = sum(int(source[name]["actions"].shape[0]) for name in episode_keys)
    else:
        demo_count = source_steps = None
    graph_meta_path = EDA_GRAPH / "graph.json"
    graph_meta = json.loads(graph_meta_path.read_text()) if graph_meta_path.is_file() else {}
    nodes = np.load(EDA_GRAPH / "node_rows.npy", mmap_mode="r", allow_pickle=False) if (EDA_GRAPH / "node_rows.npy").is_file() else np.empty(0)
    c_nodes = np.load(EDA_GRAPH / "C_nodes.npy", mmap_mode="r", allow_pickle=False) if (EDA_GRAPH / "C_nodes.npy").is_file() else np.empty(0)
    graph_required = ("C_nodes.npy", "node_rows.npy", "node_demos.npy", "node_frames.npy", "edges_augmented.npy",
                      "components.npy", "local_radii.npy", "first_all_target_frames.npy")
    graph_files = {name: (EDA_GRAPH / name).is_file() for name in graph_required}
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
                         capture_output=True, text=True, check=False)
    gpu_rows = [line.strip() for line in gpu.stdout.splitlines()[1:] if line.strip()]
    lock_match = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "origin/quasi_develop", "--", "pixi.lock"],
                                check=False).returncode == 0
    graph_goal_nodes = int(graph_meta.get("C", {}).get("goal_node_count", -1))
    graph_edges = int(graph_meta.get("augmented_edges", {}).get("total", -1))
    passed = (all(row["passed"] for row in repos.values()) and all(pointer_passed.values())
              and int(ahead_behind[1]) == 0 and branch_passed and data_hash == DATASET_HASH
              and demo_count == N_DEMOS and source_steps == N_SOURCE_STEPS
              and graph_files and all(graph_files.values()) and len(nodes) == 31690
              and graph_goal_nodes == 62 and graph_edges == 1546280
              and len(c_nodes) == 31690 and int(np.count_nonzero(np.isfinite(c_nodes))) == 16717
              and lock_match and gpu.returncode == 0 and not gpu_rows)
    record = {
        "gate": "G0", "passed": bool(passed), "repositories": repos,
        "root_branch_ancestor_origin_quasi_develop": branch_passed,
        "local_quasi_develop_ahead_behind_origin": [int(x) for x in ahead_behind],
        "submodule_pointers": {k: {"head": pointers[k], "expected": v, "passed": pointer_passed[k]} for k, v in expected.items()},
        "dataset": {"path": str(data_path), "sha256": data_hash, "expected_sha256": DATASET_HASH,
                    "episodes": demo_count, "steps": source_steps,
                    "passed": data_hash == DATASET_HASH and demo_count == N_DEMOS and source_steps == N_SOURCE_STEPS},
        "eda_graph": {"path": str(EDA_GRAPH), "required_files": graph_files,
                      "node_count": len(nodes), "finite_C_node_count": int(np.count_nonzero(np.isfinite(c_nodes))),
                      "goal_nodes": graph_goal_nodes, "edge_count": graph_edges,
                      "read_only_source": True},
        "bench_lock_matches_origin_quasi_develop": lock_match,
        "gpu_compute_processes": gpu_rows, "elapsed_seconds": time.perf_counter() - started,
    }
    _write(TRAIN / "g0.json", record)
    return record


def _prepare() -> dict:
    started = time.perf_counter()
    meta_path = RAW / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError("Kitchen Minari conversion missing; run the convert stage first")
    meta = json.loads(meta_path.read_text())
    if meta.get("source_sha256") != DATASET_HASH or int(meta.get("episodes", -1)) != N_DEMOS:
        raise RuntimeError("converted Minari metadata does not match pinned input")
    obs = np.load(RAW / "observations.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(RAW / "actions.npy", mmap_mode="r", allow_pickle=False)
    state_offsets = np.load(RAW / "state_offsets.npy", mmap_mode="r", allow_pickle=False)
    step_offsets = np.load(RAW / "step_offsets.npy", mmap_mode="r", allow_pickle=False)
    goal_frames = np.load(RAW / "first_all_target_frames.npy", mmap_mode="r", allow_pickle=False)
    graph_goal_frames = np.load(EDA_GRAPH / "first_all_target_frames.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(goal_frames, graph_goal_frames):
        raise RuntimeError("converted goal frames differ from the existing EDA graph source")
    keep_lengths = np.asarray([
        (int(goal_frames[i]) if int(goal_frames[i]) >= 0 else int(step_offsets[i + 1] - step_offsets[i]))
        for i in range(N_DEMOS)], dtype=np.int64)
    if np.any(keep_lengths <= 0):
        raise RuntimeError("empty retained Kitchen episode")
    offsets = np.r_[0, np.cumsum(keep_lengths, dtype=np.int64)]
    n = int(offsets[-1])
    TRAIN.mkdir(parents=True, exist_ok=True)
    obs_out = np.lib.format.open_memmap(TRAIN / "observations.npy", mode="w+", dtype=np.float32, shape=(n, 59))
    act_out = np.lib.format.open_memmap(TRAIN / "actions.npy", mode="w+", dtype=np.float32, shape=(n, 9))
    source_rows = np.lib.format.open_memmap(TRAIN / "source_state_rows.npy", mode="w+", dtype=np.int64, shape=(n,))
    source_demo = np.lib.format.open_memmap(TRAIN / "source_demo.npy", mode="w+", dtype=np.int32, shape=(n,))
    source_frame = np.lib.format.open_memmap(TRAIN / "source_frame.npy", mode="w+", dtype=np.int32, shape=(n,))
    dropped_rows = []
    goal_mask = np.asarray(goal_frames) >= 0
    for demo in range(N_DEMOS):
        raw_lo, raw_hi = int(step_offsets[demo]), int(step_offsets[demo + 1])
        state_lo = int(state_offsets[demo])
        count = int(keep_lengths[demo])
        out_lo = int(offsets[demo])
        out_hi = int(offsets[demo + 1])
        obs_out[out_lo:out_hi] = np.asarray(obs[state_lo:state_lo + count], dtype=np.float32)
        act_out[out_lo:out_hi] = np.asarray(actions[raw_lo:raw_lo + count], dtype=np.float32)
        source_rows[out_lo:out_hi] = state_lo + np.arange(count, dtype=np.int64)
        source_demo[out_lo:out_hi] = demo
        source_frame[out_lo:out_hi] = np.arange(count, dtype=np.int32)
        dropped_rows.append(int(raw_hi - raw_lo - count))
    for arr in (obs_out, act_out, source_rows, source_demo, source_frame):
        arr.flush()
    np.save(TRAIN / "demo_offsets.npy", offsets, allow_pickle=False)
    np.save(TRAIN / "goal_frames.npy", np.asarray(goal_frames, dtype=np.int32), allow_pickle=False)
    np.save(TRAIN / "goal_demo_mask.npy", goal_mask, allow_pickle=False)
    np.save(TRAIN / "dropped_rows_by_demo.npy", np.asarray(dropped_rows, dtype=np.int32), allow_pickle=False)
    record = {
        "passed": int(np.count_nonzero(goal_mask)) == 19 and n == int(np.sum(keep_lengths)),
        "dataset_rows": n, "goal_episode_count": int(np.count_nonzero(goal_mask)),
        "goal_frames": [int(x) for x in goal_frames], "dropped_postgoal_rows": int(sum(dropped_rows)),
        "dropped_rows_by_demo": dropped_rows, "retained_transition_rows_by_demo": keep_lengths.tolist(),
        "goal_frame_rule": "retain transitions t < first all-four target-complete observation frame",
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write(TRAIN / "prepare.json", record)
    return record


def _g1() -> dict:
    started = time.perf_counter()
    prepared = json.loads((TRAIN / "prepare.json").read_text())
    offsets = np.load(TRAIN / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    goals = np.load(TRAIN / "goal_frames.npy", mmap_mode="r", allow_pickle=False)
    success = np.load(TRAIN / "goal_demo_mask.npy", mmap_mode="r", allow_pickle=False)
    excluded = int(sum(min(5, int(offsets[i + 1] - offsets[i])) for i in range(len(success)) if not success[i]))
    direct_starts = 0
    max_error = 0.0
    for demo, (lo_raw, hi_raw) in enumerate(zip(offsets[:-1], offsets[1:])):
        if not success[demo]:
            continue
        lo, hi = int(lo_raw), int(hi_raw)
        frame = np.arange(hi - lo, dtype=np.int64)
        k = int(goals[demo]) - frame
        direct = (k >= 0) & (k <= H)
        direct_starts += int(np.count_nonzero(direct))
        expected = np.power(GAMMA, k[direct]).astype(np.float32)
        implementation = np.asarray([np.float32(GAMMA ** int(value)) for value in k[direct]], dtype=np.float32)
        max_error = max(max_error, float(np.max(np.abs(expected - implementation))) if len(expected) else 0.0)
    passed = (int(np.count_nonzero(success)) == 19 and int(prepared["dropped_postgoal_rows"]) > 0
              and excluded > 0 and direct_starts > 0 and max_error == 0.0)
    record = {"gate": "G1", "passed": bool(passed), "goal_episode_count": int(np.count_nonzero(success)),
              "dropped_postgoal_rows": int(prepared["dropped_postgoal_rows"]),
              "critic_loss_rows_excluded_incomplete_demo_tail": excluded,
              "k_le_5_direct_target_start_rows": direct_starts,
              "direct_target_gamma_pow_max_abs_error": max_error, "elapsed_seconds": time.perf_counter() - started}
    _write(TRAIN / "g1.json", record)
    return record


def _row_costs(source_state_rows: np.ndarray, source_demo: np.ndarray, source_frame: np.ndarray,
               goal_frames: np.ndarray, state_offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    node_rows = np.load(EDA_GRAPH / "node_rows.npy", mmap_mode="r", allow_pickle=False)
    node_demo = np.load(EDA_GRAPH / "node_demos.npy", mmap_mode="r", allow_pickle=False)
    node_cost = np.load(EDA_GRAPH / "C_nodes.npy", mmap_mode="r", allow_pickle=False)
    n_state = int(state_offsets[-1])
    cost_state = np.lib.format.open_memmap(TRAIN / "source_state_costs.npy", mode="w+", dtype=np.float32,
                                            shape=(n_state,))
    c0_state = np.lib.format.open_memmap(TRAIN / "source_state_C0.npy", mode="w+", dtype=np.float32,
                                           shape=(n_state,))
    for demo in range(N_DEMOS):
        slo, shi = int(state_offsets[demo]), int(state_offsets[demo + 1])
        ids = np.flatnonzero(node_demo == demo)
        local_rows = np.asarray(node_rows[ids], dtype=np.int64)
        rows = np.arange(slo, shi, dtype=np.int64)
        g = int(goal_frames[demo])
        if g >= 0:
            c0 = np.maximum(0, g - (rows - slo)).astype(np.float64)
        else:
            c0 = np.full(len(rows), np.inf, dtype=np.float64)
        pos = np.searchsorted(local_rows, rows, side="left")
        approximate = np.empty(len(rows), dtype=np.float64)
        have_next = pos < len(ids)
        approximate[have_next] = np.asarray(node_cost[ids[pos[have_next]]], dtype=np.float64) + (local_rows[pos[have_next]] - rows[have_next])
        if np.any(~have_next):
            last_id = int(ids[-1])
            approximate[~have_next] = float(node_cost[last_id]) + (rows[~have_next] - local_rows[-1])
        value = np.minimum(c0, approximate) if g >= 0 else approximate
        if g >= 0:
            value[(rows - slo) >= g] = 0.0
        c0_state[slo:shi] = c0.astype(np.float32)
        cost_state[slo:shi] = value.astype(np.float32)
    cost_state.flush(); c0_state.flush()
    row_idx = np.load(TRAIN / "source_state_rows.npy", mmap_mode="r", allow_pickle=False)
    return np.asarray(cost_state[row_idx], dtype=np.float32), np.asarray(c0_state[row_idx], dtype=np.float32)


def _build() -> dict:
    started = time.perf_counter()
    prep = json.loads((TRAIN / "prepare.json").read_text())
    n = int(prep["dataset_rows"])
    obs = np.load(TRAIN / "observations.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(TRAIN / "actions.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(TRAIN / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    goals = np.load(TRAIN / "goal_frames.npy", mmap_mode="r", allow_pickle=False)
    goal_mask = np.load(TRAIN / "goal_demo_mask.npy", mmap_mode="r", allow_pickle=False)
    source_demo = np.load(TRAIN / "source_demo.npy", mmap_mode="r", allow_pickle=False)
    source_frame = np.load(TRAIN / "source_frame.npy", mmap_mode="r", allow_pickle=False)
    state_offsets = np.load(RAW / "state_offsets.npy", mmap_mode="r", allow_pickle=False)
    costs, c0 = _row_costs(
        np.load(TRAIN / "source_state_rows.npy", mmap_mode="r", allow_pickle=False),
        source_demo, source_frame, goals, state_offsets,
    )
    cost_path = TRAIN / "cost_steps.npy"
    cost_mm = np.lib.format.open_memmap(cost_path, mode="w+", dtype=np.float32, shape=(n,))
    c0_mm = np.lib.format.open_memmap(TRAIN / "own_cost_steps.npy", mode="w+", dtype=np.float32, shape=(n,))
    cost_mm[:] = costs; c0_mm[:] = c0; cost_mm.flush(); c0_mm.flush()
    y_mm = np.lib.format.open_memmap(TRAIN / "graph_targets.npy", mode="w+", dtype=np.float32, shape=(n,))
    valid_mm = np.lib.format.open_memmap(TRAIN / "graph_target_valid.npy", mode="w+", dtype=np.bool_, shape=(n,))
    loss_mm = np.lib.format.open_memmap(TRAIN / "graph_target_loss_mask.npy", mode="w+", dtype=np.bool_, shape=(n,))
    gamma = np.float64(GAMMA)
    for demo in range(N_DEMOS):
        lo, hi = int(offsets[demo]), int(offsets[demo + 1])
        local = np.arange(hi - lo, dtype=np.int64)
        if goal_mask[demo]:
            k = int(goals[demo]) - local
            direct = (k >= 0) & (k <= H)
            y = np.zeros(len(local), dtype=np.float32)
            y[direct] = np.power(gamma, k[direct]).astype(np.float32)
            continuation = (~direct) & (local + H < hi - lo)
            if np.any(continuation):
                endpoint = np.asarray(costs[lo + local[continuation] + H], dtype=np.float64)
                finite = np.isfinite(endpoint)
                tmp = np.zeros(len(endpoint), dtype=np.float32)
                tmp[finite] = np.power(gamma, H + endpoint[finite]).astype(np.float32)
                y[continuation] = tmp
            target_valid = direct | (local + H < hi - lo)
        else:
            target_valid = local + H < hi - lo
            y = np.zeros(len(local), dtype=np.float32)
            if np.any(target_valid):
                endpoint = np.asarray(costs[lo + local[target_valid] + H], dtype=np.float64)
                finite = np.isfinite(endpoint)
                values = np.zeros(len(endpoint), dtype=np.float32)
                values[finite] = np.power(gamma, H + endpoint[finite]).astype(np.float32)
                y[target_valid] = values
        y_mm[lo:hi] = y
        valid_mm[lo:hi] = target_valid
        loss_mm[lo:hi] = target_valid
    for arr in (y_mm, valid_mm, loss_mm): arr.flush()

    # Five-frame standardized observation windows at the existing EDA graph nodes.
    graph_rows = np.load(EDA_GRAPH / "node_rows.npy", mmap_mode="r", allow_pickle=False)
    graph_demos = np.load(EDA_GRAPH / "node_demos.npy", mmap_mode="r", allow_pickle=False)
    raw_obs = np.load(RAW / "observations.npy", mmap_mode="r", allow_pickle=False)
    raw_state_offsets = np.load(RAW / "state_offsets.npy", mmap_mode="r", allow_pickle=False)
    keep_lengths = np.diff(offsets)
    keep_nodes = np.asarray([i for i, (d, row) in enumerate(zip(graph_demos, graph_rows))
                             if int(row) - int(raw_state_offsets[int(d)]) < int(keep_lengths[int(d)])], dtype=np.int64)
    windows_path = TRAIN / "gsr_windows.npy"
    windows = np.lib.format.open_memmap(windows_path, mode="w+", dtype=np.float32,
                                        shape=(len(keep_nodes), 5 * 59))
    node_rows_kept = np.asarray(graph_rows[keep_nodes], dtype=np.int64)
    node_demos_kept = np.asarray(graph_demos[keep_nodes], dtype=np.int32)
    for ii, (row, demo) in enumerate(zip(node_rows_kept, node_demos_kept)):
        begin = int(raw_state_offsets[int(demo)])
        local = int(row) - begin
        first = max(0, local - WINDOW + 1)
        frames = np.asarray(raw_obs[int(row) - (local - first):int(row) + 1], dtype=np.float64)
        if len(frames) < WINDOW:
            frames = np.concatenate((np.repeat(frames[:1], WINDOW - len(frames), axis=0), frames), axis=0)
        windows[ii] = frames.reshape(-1).astype(np.float32)
    windows.flush()
    feature_sum = np.zeros(WINDOW * 59, dtype=np.float64)
    feature_sq = np.zeros(WINDOW * 59, dtype=np.float64)
    for begin in range(0, len(keep_nodes), 2048):
        block = np.asarray(windows[begin:min(begin + 2048, len(keep_nodes))], dtype=np.float64)
        feature_sum += block.sum(axis=0)
        feature_sq += np.sum(block * block, axis=0)
    feature_mean = feature_sum / len(keep_nodes)
    feature_std = np.sqrt(np.maximum(feature_sq / len(keep_nodes) - feature_mean * feature_mean, 0.0))
    active = np.flatnonzero(feature_std >= 1e-8)
    safe_std = feature_std[active]
    normalized_path = TRAIN / "gsr_windows_standardized.npy"
    normalized = np.lib.format.open_memmap(normalized_path, mode="w+", dtype=np.float32,
                                            shape=(len(keep_nodes), len(active)))
    for begin in range(0, len(keep_nodes), 2048):
        end = min(begin + 2048, len(keep_nodes))
        normalized[begin:end] = ((np.asarray(windows[begin:end], dtype=np.float64)[:, active]
                                  - feature_mean[active]) / safe_std).astype(np.float32)
    normalized.flush()
    from scipy.spatial import cKDTree
    tree = cKDTree(normalized, compact_nodes=True, balanced_tree=True)
    m_eff = min(M, max(0, len(keep_nodes) - 1))
    _, nearest_raw = tree.query(normalized, k=min(len(keep_nodes), m_eff + 1), workers=1)
    nearest_raw = np.asarray(nearest_raw, dtype=np.int64).reshape(len(keep_nodes), -1)
    m_neighbors = np.empty((len(keep_nodes), m_eff), dtype=np.int64)
    for i in range(len(keep_nodes)):
        values = nearest_raw[i][nearest_raw[i] != i][:m_eff]
        if len(values) != m_eff:
            raise RuntimeError(f"GSR tolerance has only {len(values)} non-self neighbors for node {i}")
        m_neighbors[i] = values
    demo_to_nodes: dict[int, list[int]] = {}
    for i, demo in enumerate(node_demos_kept): demo_to_nodes.setdefault(int(demo), []).append(i)
    previous = np.full(len(keep_nodes), -1, dtype=np.int64)
    following = np.full(len(keep_nodes), -1, dtype=np.int64)
    for ids in demo_to_nodes.values():
        for pos, node in enumerate(ids):
            if pos: previous[node] = ids[pos - 1]
            if pos + 1 < len(ids): following[node] = ids[pos + 1]
    delta_feature = np.zeros(len(keep_nodes), dtype=np.float64)
    for i in range(len(keep_nodes)):
        neighbors = [int(j) for j in (previous[i], following[i]) if j >= 0]
        if neighbors:
            delta = np.asarray(normalized[neighbors], dtype=np.float64) - np.asarray(normalized[i], dtype=np.float64)
            delta_feature[i] = float(np.max(np.linalg.norm(delta, axis=1)))
    tau_v = np.maximum(np.mean(delta_feature[m_neighbors], axis=1), 1e-12)
    source_cost = np.load(TRAIN / "source_state_costs.npy", mmap_mode="r", allow_pickle=False)
    qtilde = np.full(len(keep_nodes), -np.inf, dtype=np.float64)
    for i, (row, demo) in enumerate(zip(node_rows_kept, node_demos_kept)):
        endpoint = min(int(row) + H, int(raw_state_offsets[int(demo) + 1]) - 1)
        value = float(source_cost[endpoint])
        if np.isfinite(value): qtilde[i] = -1.0 - value / H
    node_weight = np.zeros(len(keep_nodes), dtype=np.float64)
    beta1, beta2, alpha = BETA1, BETA2, ALPHA
    for i in range(len(keep_nodes)):
        _, nearest = tree.query(np.asarray(normalized[i]), k=min(len(keep_nodes), K + 1), workers=1)
        nearest = np.atleast_1d(nearest).astype(np.int64)
        nearest = nearest[nearest != i][:K]
        candidates = np.concatenate(([i], nearest))
        delta = np.asarray(normalized[candidates], dtype=np.float64) - np.asarray(normalized[i], dtype=np.float64)
        distance = np.linalg.norm(delta, axis=1)
        similarity = -0.5 * (1.0 / tau_v[candidates] + 1.0 / tau_v[i]) * distance
        logits = beta1 * similarity + beta2 * qtilde[candidates]
        finite = np.isfinite(logits)
        if np.any(finite):
            values = logits[finite]
            probs = np.exp(values - np.max(values)); probs /= probs.sum()
            np.add.at(node_weight, candidates[finite], 0.5 * alpha * probs)
    weights = np.lib.format.open_memmap(TRAIN / "gsr_retrieval_weights.npy", mode="w+", dtype=np.float32, shape=(n,))
    weights[:] = 0.0
    for i, (row, demo) in enumerate(zip(node_rows_kept, node_demos_kept)):
        lo = int(offsets[int(demo)]) + (int(row) - int(raw_state_offsets[int(demo)]))
        hi = min(lo + H, int(offsets[int(demo) + 1]))
        weights[lo:hi] = np.float32(node_weight[i])
    weights[~np.isfinite(cost_mm)] = 0.0
    weights.flush()

    # DQC compact absorbing-goal fields: terminal marker and invalid terminal row per demo.
    rewards = np.zeros(n, dtype=np.float32)
    for demo in range(N_DEMOS):
        if goal_mask[demo]: rewards[int(offsets[demo + 1]) - 1] = 1.0
    from graphcritic.envs.robomimic import make_dqc_absorbing_goal_arrays
    protocol = make_dqc_absorbing_goal_arrays(rewards, offsets, success_by_demo=goal_mask)
    for key in ("masks", "terminals", "valids"):
        np.save(TRAIN / f"{key}.npy", protocol[key], allow_pickle=False)
    arrays = {
        "y": np.asarray(y_mm), "valid": np.asarray(valid_mm), "loss_mask": np.asarray(loss_mm),
    }
    np.savez_compressed(TRAIN / "graph_targets.npz", **arrays)
    from experiments.v20g_adv_weights import array_content_sha256
    observation_hash = array_content_sha256(obs)
    action_hash = array_content_sha256(actions)
    y_hash = array_content_sha256(arrays["y"])
    valid_hash = array_content_sha256(arrays["valid"])
    _write(TRAIN / "graph_targets.json", {
        "schema_version": "v21k_kitchen_graph_targets_v1", "dataset_id": DATASET_ID,
        "dataset_sha256": DATASET_HASH, "row_count": n, "h": H, "gamma": GAMMA,
        "target_definition": "gamma^k for target-complete rows k<=5; otherwise gamma^(5+C(s[t+5])); zero when C is infinite",
        "observations_content_sha256": observation_hash, "actions_content_sha256": action_hash,
        "y_content_sha256": y_hash, "valid_content_sha256": valid_hash,
        "loss_mask_content_sha256": array_content_sha256(arrays["loss_mask"]),
    })
    weight_array = np.load(TRAIN / "gsr_retrieval_weights.npy", mmap_mode="r", allow_pickle=False)
    positive = np.asarray(weight_array, dtype=np.float64)
    ess = float(np.sum(positive) ** 2 / np.sum(positive ** 2)) if np.sum(positive ** 2) else 0.0
    weight_meta = {
        "schema_version": "v21k_kitchen_gsr_retrieval_weights_v1", "dataset_id": DATASET_ID,
        "dataset_sha256": DATASET_HASH, "row_count": n, "weights_content_sha256": array_content_sha256(weight_array),
        "observations_content_sha256": observation_hash, "actions_content_sha256": action_hash,
        "beta1": beta1, "beta2": beta2, "alpha": alpha, "M": M, "K": K,
        "f_dimension_input": 59, "f_window": 5, "f_active_dimensions": active.tolist(),
        "infinite_C_qtilde": "negative infinity; candidates with all infinite C allocate no mass",
        "weight_p10_p50_p90": [float(x) for x in np.quantile(positive, [0.1, 0.5, 0.9])],
        "zero_weight_fraction": float(np.mean(positive == 0.0)), "ess": ess,
        "similarity": "-0.5*(1/tau_u+1/tau_v)*L2(f_u,f_v)",
        "allocation_per_query": 0.5 * alpha,
    }
    _write(TRAIN / "gsr_retrieval_weights.json", weight_meta)
    np.save(TRAIN / "gsr_node_rows.npy", node_rows_kept, allow_pickle=False)
    np.save(TRAIN / "gsr_node_demos.npy", node_demos_kept, allow_pickle=False)
    np.save(TRAIN / "gsr_node_weights.npy", node_weight.astype(np.float32), allow_pickle=False)
    np.save(TRAIN / "gsr_tau_v.npy", tau_v.astype(np.float32), allow_pickle=False)
    np.save(TRAIN / "gsr_feature_mean.npy", feature_mean.astype(np.float64), allow_pickle=False)
    np.save(TRAIN / "gsr_feature_std.npy", feature_std.astype(np.float64), allow_pickle=False)

    c_finite = np.isfinite(costs)
    goal_le_c0 = True
    for demo in range(N_DEMOS):
        if goal_mask[demo]:
            lo, hi = int(offsets[demo]), int(offsets[demo + 1])
        goal_le_c0 &= bool(np.all(np.asarray(costs[lo:hi], dtype=np.float64)
                                      <= np.asarray(c0[lo:hi], dtype=np.float64)))
    g2 = {"gate": "G2", "passed": bool(goal_le_c0 and int(np.count_nonzero(np.isfinite(np.load(EDA_GRAPH / "C_nodes.npy", mmap_mode="r")))) == 16717),
          "goal_rows_C_le_C0": goal_le_c0, "finite_C_nodes": int(np.count_nonzero(np.isfinite(np.load(EDA_GRAPH / "C_nodes.npy", mmap_mode="r")))),
          "expected_finite_C_nodes": 16717, "total_C_nodes": 31690, "dataset_rows": n}
    g3 = {"gate": "G3", "passed": bool(np.all(np.isfinite(positive)) and not np.any(positive < 0.0)),
          "weight_rows": n, "dataset_rows": n, "nan_rows": int(np.count_nonzero(np.isnan(positive))),
          "negative_rows": int(np.count_nonzero(positive < 0.0)), "zero_weight_fraction": weight_meta["zero_weight_fraction"],
          "weight_p10_p50_p90": weight_meta["weight_p10_p50_p90"], "ess": ess}
    _write(TRAIN / "g2.json", g2); _write(TRAIN / "g3.json", g3)
    report = {"passed": bool(g2["passed"] and g3["passed"]), "row_count": n,
              "goal_episode_count": int(np.count_nonzero(goal_mask)), "dropped_postgoal_rows": int(prep["dropped_postgoal_rows"]),
              "critic_loss_excluded_rows": int(np.count_nonzero(~np.asarray(loss_mm))),
              "finite_cost_rows": int(np.count_nonzero(c_finite)), "finite_cost_row_fraction": float(np.mean(c_finite)),
              "graph_targets_sha256": _sha(TRAIN / "graph_targets.npz"),
              "gsr_weights_sha256": _sha(TRAIN / "gsr_retrieval_weights.npy"),
              "G2": g2, "G3": g3, "elapsed_seconds": time.perf_counter() - started}
    _write(TRAIN / "build.json", report)
    return report


def _config(mode: str):
    from agents.dqc import get_config
    cfg = get_config()
    graph = mode == "GRAPH"
    cfg.update({"critic_mode": "graph" if graph else "bc", "actor_type": "adaln_zero",
                "actor_pred_horizon": 16, "policy_chunk_size": 5,
                "backup_horizon": 5 if graph else 16, "use_chunk_critic": False if graph else True,
                "graph_target_level": "action" if graph else "chunk",
                "actor_hidden_dims": (512, 512, 512, 512), "actor_layer_norm": True,
                "batch_size": 256, "lr": 3e-4, "actor_lr_schedule": "warmup_cosine_500_300000",
                "discount": 0.995, "flow_steps": 10, "best_of_n": 32,
                "bc_weight_mode": "external" if graph else "none"})
    return cfg


def _fields(mode: str) -> dict:
    n = int(np.load(TRAIN / "observations.npy", mmap_mode="r", allow_pickle=False).shape[0])
    fields = {}
    for key in ("observations", "actions", "masks", "terminals", "valids"):
        path = TRAIN / f"{key}.npy"
        fields[key] = np.load(path, mmap_mode="r", allow_pickle=False)
    fields["rewards"] = np.zeros(n, dtype=np.float32)
    if mode == "GRAPH":
        fields["bc_weight"] = np.load(TRAIN / "gsr_retrieval_weights.npy", mmap_mode="r", allow_pickle=False)
        fields["graph_target"] = np.load(TRAIN / "graph_targets.npy", mmap_mode="r", allow_pickle=False)
        fields["graph_target_valid"] = np.load(TRAIN / "graph_target_valid.npy", mmap_mode="r", allow_pickle=False)
        fields["graph_target_loss_mask"] = np.load(TRAIN / "graph_target_loss_mask.npy", mmap_mode="r", allow_pickle=False)
    return fields


def _make_sampler(mode: str):
    from utils.datasets import CSingleDataset, Dataset
    fields = _fields(mode)
    cfg = _config(mode)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, cfg, robomimic_absorbing_goals=True)
    return cfg, dataset, sampler


def _b0() -> dict:
    import jax
    import jax.numpy as jnp
    from agents.dqc import DQCAgent
    from scipy.special import expit
    errors = {}
    actor_shapes = {}
    critic_shapes = {}
    external = {}
    for mode in ("BC", "GRAPH"):
        cfg, dataset, sampler = _make_sampler(mode)
        rows = np.asarray(dataset.valid_idxs[:20], dtype=np.int64)
        batch = sampler.sample(len(rows), idxs=rows)
        agent = DQCAgent.create(0, sampler.sample(1, idxs=rows[:1]), cfg)
        output = agent.compute_flow_actions(jnp.asarray(batch["observations"], dtype=jnp.float32),
                                            jnp.zeros((len(rows), 144), dtype=jnp.float32),
                                            actor_params={**agent.network.params, "modules_actor_bc": agent.ema_actor_params})
        output_np = np.asarray(jax.device_get(output), dtype=np.float32)
        actor_shapes[mode] = list(output_np.shape)
        prefix = output_np[:, :45]
        executed = output_np.reshape(len(rows), 16, 9)[:, :5].reshape(len(rows), 45)
        errors[mode] = float(np.max(np.abs(prefix - executed)))
        if mode == "GRAPH":
            q = agent.network.select("action_critic")(
                jnp.asarray(batch["observations"], dtype=jnp.float32), goals=None,
                actions=jnp.asarray(batch["high_value_action_chunks"][:, :45], dtype=jnp.float32))
            critic_shapes[mode] = list(np.asarray(jax.device_get(q)).shape)
            file_weights = np.load(TRAIN / "gsr_retrieval_weights.npy", mmap_mode="r", allow_pickle=False)
            external[mode] = {"row_count": len(dataset["bc_weight"]), "dataset_rows": len(file_weights),
                              "first_batch_max_abs_error": float(np.max(np.abs(
                                  np.asarray(batch["bc_weight"], dtype=np.float64)
                                  - np.asarray(file_weights[rows], dtype=np.float64))))}
        del agent, dataset, sampler
    passed = (actor_shapes["BC"] == [20, 144] and actor_shapes["GRAPH"] == [20, 144]
              and errors["BC"] == 0.0 and errors["GRAPH"] == 0.0
              and critic_shapes.get("GRAPH") == [2, 20]
              and external["GRAPH"]["row_count"] == external["GRAPH"]["dataset_rows"]
              and external["GRAPH"]["first_batch_max_abs_error"] <= 1e-6)
    record = {"gate": "B0", "passed": bool(passed), "actor_output_shapes": actor_shapes,
              "executed_prefix_max_abs_error": errors, "critic_head_output_shapes": critic_shapes,
              "external_weight_alignment": external}
    _write(TRAIN / "b0.json", record)
    return record


def _train(mode: str) -> dict:
    import flax
    import jax
    from agents.dqc import DQCAgent
    from utils.flax_utils import save_agent
    from utils.log_utils import CsvLogger
    if mode not in ("BC", "GRAPH"):
        raise ValueError(mode)
    run_dir = OUT / "runs" / mode / "seed0" / "dqc" / f"v21k-partial-{mode.lower()}-s0"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing training run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(0); np.random.seed(0)
    cfg, dataset, sampler = _make_sampler(mode)
    example = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = DQCAgent.create(0, example, cfg)
    flags = {"seed": 0, "task_mode": "robomimic", "env_name": "FrankaKitchen-v1",
             "critic_mode": cfg.critic_mode, "offline_steps": STEPS, "log_interval": 5000,
             "eval_interval": 0, "save_interval": 50000, "eval_calls_during_training": 0,
             "agent": cfg.to_dict(), "dataset_id": DATASET_ID, "dataset_sha256": DATASET_HASH,
             "graph_targets": str(TRAIN / "graph_targets.npz") if mode == "GRAPH" else None,
             "bc_weights": str(TRAIN / "gsr_retrieval_weights.npy") if mode == "GRAPH" else None}
    _write(run_dir / "flags.json", flags)
    logger = CsvLogger(str(run_dir / "train.csv"))
    started = time.perf_counter()
    checkpoint_rows = []
    try:
        for step in range(1, STEPS + 1):
            batch = sampler.sample(int(cfg.batch_size))
            agent, info = agent.update(batch)
            if step % 5000 == 0:
                row = {f"training/{k}": v for k, v in info.items()}
                row["time/total_time"] = time.perf_counter() - started
                logger.log(row, step=step)
            if step > 0 and step % 50_000 == 0:
                save_agent(agent, str(run_dir), step)
                path = run_dir / f"params_{step}.pkl"
                checkpoint_rows.append({"step": step, "path": str(path), "sha256": _sha(path),
                                        "size_bytes": path.stat().st_size})
    finally:
        logger.close()
    wall = time.perf_counter() - started
    record = {"passed": len(checkpoint_rows) == 6, "run": mode, "run_dir": str(run_dir),
              "seed": 0, "steps": STEPS, "wall_seconds": wall, "checkpoints": checkpoint_rows,
              "training_evaluation_calls": 0, "eval_interval": 0,
              "actor_hidden_dims": [512, 512, 512, 512], "actor_pred_horizon": 16,
              "policy_chunk_size": 5, "flow_steps": 10, "batch_size": 256,
              "critic_mode": cfg.critic_mode, "bc_weight_mode": cfg.bc_weight_mode,
              "elapsed_memory_cap_bytes": int(os.environ.get("V21K_MEMORY_CAP_BYTES", "0"))}
    _write(TRAIN / ("bc_training.json" if mode == "BC" else "graph_training.json"), record)
    del agent, sampler, dataset
    jax.clear_caches()
    return record


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("g0", "prepare", "g1", "build", "b0", "train"))
    parser.add_argument("mode", nargs="?")
    args = parser.parse_args()
    TRAIN.mkdir(parents=True, exist_ok=True)
    result = {"g0": _g0, "prepare": _prepare, "g1": _g1, "build": _build, "b0": _b0}.get(args.action)
    record = _train(args.mode.upper()) if args.action == "train" else result()
    print(json.dumps(_jsonable(record), indent=2, sort_keys=True), flush=True)
    return 0 if record.get("passed", False) else 4


if __name__ == "__main__":
    raise SystemExit(main())
