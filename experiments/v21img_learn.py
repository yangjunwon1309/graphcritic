#!/usr/bin/env python3
"""EMB-side stages for DIRECT v2.1img Square."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Queue
import socket
import struct
import sys
from threading import Thread
import time
from collections import deque

ROOT = Path(os.environ.get("GRAPHCRITIC_ROOT", Path(__file__).resolve().parents[1])).resolve()
BOOST = Path("/home/yjw/graphcritic/outputs/robomimic/v21img/boost_src")
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "third_party/dqc"),
                str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql"), str(BOOST)]
OUT = Path(os.environ.get("V21IMG_ROOT", ROOT / "outputs/robomimic/v21img")).resolve()
SOURCE = {
    "sqwo": ROOT / "outputs/robomimic/square_mh/v21gf_o",
    "sqwb": ROOT / "outputs/robomimic/square_mh/v21gf_wb",
}
SUBSET = {
    "sqwo": ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5",
    "sqwb": ROOT / "outputs/robomimic/square_mh/v21wb/data/wb_subset.hdf5",
}
CAMERAS = ("agentview", "robot0_eye_in_hand")
STEPS = 100_000
BATCH = 256
CHECKPOINTS = (25_000, 50_000, 75_000, 100_000)
RESUME_EVERY = 5_000
TOKEN_PREFETCH_DEPTH = 4


def _ordered_token_rows(tokens, row_ids):
    """Read rows in sorted memmap order and restore their sampled order."""
    import numpy as np

    ids = np.asarray(row_ids, dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    sorted_rows = np.asarray(tokens[ids[order]], dtype=np.float16)
    rows = np.empty_like(sorted_rows)
    rows[order] = sorted_rows
    return rows


def _nested_tensor_tree_equal(torch, left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _nested_tensor_tree_equal(torch, left[key], right[key]) for key in left)
    if torch.is_tensor(left) and torch.is_tensor(right):
        return torch.equal(left.detach().cpu(), right.detach().cpu())
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            _nested_tensor_tree_equal(torch, a, b) for a, b in zip(left, right))
    return left == right


class _TokenBatchPrefetcher:
    """Read only a small number of token batches from a memmap in a worker."""

    def __init__(self, tokens, *, depth=TOKEN_PREFETCH_DEPTH, pin_memory=True):
        import torch

        self.tokens = tokens
        self.depth = int(depth)
        self.pin_memory = bool(pin_memory)
        self.requests = Queue(maxsize=self.depth)
        self.ready = Queue(maxsize=self.depth)
        self._torch = torch
        self._thread = Thread(target=self._reader, name="v21img-token-prefetch", daemon=True)
        self._thread.start()

    def submit(self, step, row_ids):
        import numpy as np

        ids = np.asarray(row_ids, dtype=np.int64).copy()
        self.requests.put((int(step), ids))

    def _reader(self):
        import numpy as np

        while True:
            request = self.requests.get()
            if request is None:
                return
            step, row_ids = request
            try:
                rows = _ordered_token_rows(self.tokens, row_ids)
                host = self._torch.empty(rows.shape, dtype=self._torch.float16,
                                         pin_memory=self.pin_memory)
                np.copyto(host.numpy(), rows)
                self.ready.put((step, host, None))
            except BaseException as exc:
                self.ready.put((step, None, exc))

    def get(self, expected_step):
        step, host, error = self.ready.get()
        if step != int(expected_step):
            raise RuntimeError(f"prefetched token batch order mismatch: {step}!={expected_step}")
        if error is not None:
            raise RuntimeError(f"token prefetch failed at step {step}: {error}") from error
        return host

    def close(self):
        self.requests.put(None)
        self._thread.join()


def _draw_training_plan(torch, generator, *, rows, device, policy, noise_dim,
                        batch=BATCH):
    """Draw explicit-generator values in the same per-step order as training."""
    picks = torch.randint(rows, (batch,), device=device, generator=generator)
    scale = 0.85 + 0.15 * torch.rand(batch, device=device, generator=generator)
    span = 1.0 - scale
    cx = (2 * torch.rand(batch, device=device, generator=generator) - 1) * span
    cy = (2 * torch.rand(batch, device=device, generator=generator) - 1) * span
    map_unit = (torch.rand((batch, 1), device=device, generator=generator)
                if policy == "final" else None)
    noise = torch.randn((batch, noise_dim), device=device, generator=generator)
    return {"picks": picks, "crop": torch.stack((scale, cx, cy), dim=1),
            "map_unit": map_unit, "noise": noise,
            "generator_state_after": generator.get_state().detach().cpu().clone()}


def _task_dir(task: str) -> Path:
    if task not in SOURCE:
        raise ValueError(f"unsupported Square dataset {task}")
    return OUT / task


def _state_path(task: str) -> Path:
    """Use the canonical state array stored with the v21img task artifacts."""
    return SOURCE[task] / "graph" / "states.npy"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _write_npy(path: Path, value) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def _write_npz(path: Path, **values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        import numpy as np
        np.savez_compressed(stream, **values)


def _input_paths(task: str) -> list[Path]:
    source = SOURCE[task]
    graph = source / "graph"
    paths = [SUBSET[task], source / "constants.json", _state_path(task),
             *(graph / f"{name}.npy" for name in ("actions", "offsets", "val_demo"))]
    return paths


def _done(stage_dir: Path, stage: str, inputs: list[Path], config: dict,
          outputs: list[Path]) -> dict | None:
    marker = stage_dir / f"{stage}.done.json"
    if not marker.is_file():
        if stage_dir.exists() and any(stage_dir.iterdir()):
            raise RuntimeError(f"incomplete stage output exists; refusing overwrite: {stage_dir}")
        return None
    value = _json(marker)
    expected_inputs = {}
    for path in inputs:
        if path.is_file():
            expected_inputs[str(path)] = _sha(path)
            continue
        cleanup_summary = path.parent / "cleanup_summary.json"
        archived_sha = None
        if path.name == "tokens.npy" and cleanup_summary.is_file():
            archived_sha = _json(cleanup_summary).get("token_sha256_before_delete")
        saved_sha = value.get("inputs_sha256", {}).get(str(path))
        if archived_sha is None or archived_sha != saved_sha:
            raise RuntimeError(f"completed {stage} input missing or hash mismatch: {path}")
        expected_inputs[str(path)] = saved_sha
    if value.get("inputs_sha256") != expected_inputs or value.get("config") != config:
        raise RuntimeError(f"completed {stage} marker input/config mismatch: {marker}")
    for path in outputs:
        digest = value.get("outputs_sha256", {}).get(str(path))
        if not path.is_file() or digest != _sha(path):
            raise RuntimeError(f"completed {stage} output missing or hash mismatch: {path}")
    return value


def _finish(stage_dir: Path, stage: str, inputs: list[Path], config: dict,
            outputs: list[Path], summary: dict, started: float) -> dict:
    value = {"stage": stage, "inputs_sha256": {str(p): _sha(p) for p in inputs},
             "config": config, "outputs_sha256": {str(p): _sha(p) for p in outputs},
             "summary": summary, "wall_time_s": time.perf_counter() - started}
    _write_json(stage_dir / f"{stage}.done.json", value)
    print(json.dumps({"stage": stage, "status": "complete", "summary": summary,
                      "wall_time_s": value["wall_time_s"]}, sort_keys=True), flush=True)
    return value


def _load_source(task: str):
    import numpy as np
    source = SOURCE[task]
    graph = source / "graph"
    states = np.load(_state_path(task), mmap_mode="r", allow_pickle=False)
    actions = np.load(graph / "actions.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.asarray(np.load(graph / "offsets.npy", mmap_mode="r", allow_pickle=False), dtype=np.int64)
    val_demo = np.asarray(np.load(graph / "val_demo.npy", mmap_mode="r", allow_pickle=False), dtype=bool)
    constants = _json(source / "constants.json")
    return states, actions, offsets, val_demo, constants


def _phases(actions, offsets):
    import numpy as np
    from boost.perception.object_pose_graph.grasp import stable_close_phase
    result = np.zeros(len(actions), dtype=np.uint8)
    transitions_by_demo = []
    for tid, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        lo, hi = int(lo), int(hi)
        closed, transitions = stable_close_phase(-np.asarray(actions[lo:hi, 6]), threshold=0.0)
        idx = np.flatnonzero(closed)
        if not len(idx):
            result[lo:hi] = 0
            transitions_by_demo.append({"trial": tid, "close": None, "open": None})
            continue
        start = int(idx[0])
        opened = np.flatnonzero(~closed[start:])
        end = start + int(opened[0]) if len(opened) else hi - lo
        result[lo:lo + start] = 0
        result[lo + start:lo + end] = 1
        result[lo + end:hi] = 2
        transitions_by_demo.append({"trial": tid, "close": start, "open": end if end < hi-lo else None,
                                    "stable_transitions": transitions})
    return result, transitions_by_demo


def _alignment_coordinates(phase, offsets):
    import numpy as np
    u_rows = np.full(len(phase), np.nan, dtype=np.float64)
    eligible, counts_by_trial, missing = [], [], {}
    for tid, (lo0, hi0) in enumerate(zip(offsets[:-1], offsets[1:])):
        lo, hi = int(lo0), int(hi0)
        local_phase = np.asarray(phase[lo:hi], dtype=np.uint8)
        counts = [int(np.count_nonzero(local_phase == value)) for value in range(3)]
        counts_by_trial.append(counts)
        if any(count == 0 for count in counts):
            missing[str(tid)] = [value for value, count in enumerate(counts) if count == 0]
            continue
        for value in range(3):
            rows = np.flatnonzero(local_phase == value)
            start, end = int(rows[0]), int(rows[-1])
            u_rows[lo + rows] = value + (rows.astype(np.float64) - start) / max(1, end - start)
        eligible.append(tid)
    if len(eligible) < 2:
        raise RuntimeError("aligned head has fewer than two demos with all three phases")
    return u_rows, np.asarray(eligible, dtype=np.int64), counts_by_trial, missing


def _motion_arrays(states, actions, offsets, node_trial, node_row):
    import numpy as np
    from scipy.spatial.transform import Rotation
    n = len(states)
    zhat = np.zeros((n, 7), dtype=np.float32)
    mprev = np.zeros(n, dtype=np.float32)
    future = np.zeros((n, 7), dtype=np.float32)
    future_valid = np.zeros(n, dtype=bool)
    previous_valid = np.zeros(n, dtype=bool)
    for lo0, hi0 in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo0), int(hi0)
        previous_valid[lo + 1:hi] = True
        current_r = Rotation.from_quat(np.asarray(states[lo:hi, 3:7], dtype=np.float64))
        for t in range(lo, hi):
            local = t - lo
            if local >= 5:
                old = current_r[local-5]
                zhat[t, :3] = old.inv().apply(states[t, :3] - states[t-5, :3])
                zhat[t, 3:6] = (old.inv() * current_r[local]).as_rotvec()
                zhat[t, 6] = actions[t-1, 6]
                mprev[t] = 1.0
            if local + 5 < hi - lo:
                r0 = current_r[local]
                future[t, :3] = r0.inv().apply(states[t+5, :3] - states[t, :3])
                future[t, 3:6] = (r0.inv() * current_r[local+5]).as_rotvec()
                future[t, 6] = actions[t+4, 6]
                future_valid[t] = True
    node_z = np.zeros((len(node_trial), 7), dtype=np.float32)
    node_valid = np.zeros(len(node_trial), dtype=bool)
    for k, (tid, row) in enumerate(zip(node_trial, node_row)):
        lo = int(offsets[int(tid)])
        index = lo + int(row)
        if future_valid[index]:
            node_z[k] = future[index]
            node_valid[k] = True
    valid_z = node_z[node_valid].astype(np.float64)
    if not len(valid_z):
        raise RuntimeError("graph has no node with a five-frame successor")
    z_mean = valid_z.mean(axis=0)
    z_std = valid_z.std(axis=0)
    z_std[z_std < 1e-6] = 1.0
    use = np.flatnonzero(future_valid & previous_valid)
    distances = np.linalg.norm((future[use].astype(np.float64) -
        np.column_stack((np.zeros((len(use), 6)), actions[use-1, 6])))/z_std, axis=1)
    distances = distances[distances > 1e-8]
    if not len(distances):
        raise RuntimeError("cannot compute kappa_z")
    kappa_z = float(np.median(5.0 / distances))
    return zhat, mprev, node_z, node_valid, z_mean, z_std, kappa_z


def graph(task: str, graph_dir: Path | None = None) -> dict:
    import numpy as np
    import torch
    from torch.nn import functional as F
    from boost.perception.image_graph_theia_t.graph import _cost_rows, _graph_costs
    from boost.perception.image_graph_theia_t.graph_gsr import _local_tolerances
    from boost.perception.policy_learning.dual import (
        _dual_bridges, _brute_check, _inequality_check, COMPONENTS,
    )
    from boost.perception.policy_learning.graph_train import _knn, _row_tau_kappa
    from boost.perception.policy_learning.dual_nolw import AlignNoLeftHead
    from boost.perception.policy_learning.tcn_head import (
        BATCH as ALIGN_BATCH, CHECKPOINT_STEPS as ALIGN_CHECKPOINTS,
        LEARNING_RATE as ALIGN_LR, LOG_INTERVAL as ALIGN_LOG, SEED as ALIGN_SEED,
        STEPS as ALIGN_STEPS, TEMPERATURE as ALIGN_TEMP, _effective_rank,
    )
    from boost.perception.policy_learning.tcn_variants import _sample_aligned_batch

    started = time.perf_counter()
    root = _task_dir(task)
    out = Path(graph_dir) if graph_dir is not None else root / "graph"
    out.mkdir(parents=True, exist_ok=True)
    stage_dir = out
    source_paths = _input_paths(task) + [root / n for n in
        ("pooled_agent.npy", "pooled_wrist.npy", "proprio.npy", "hand_p.npy", "hand_R.npy", "grip_q.npy")]
    g1_reference = Path("/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v1/dual_nolw/a1.5/graph/summary.json")
    if g1_reference.is_file():
        source_paths.append(g1_reference)
    config = {"nodes": "each demo rows 0,5,10,...,last", "align_steps": 20_000,
              "align_batch": 128, "align_lr": 3e-4, "align_temperature": 0.1,
              "c_psi_candidates": [1.0, 1.25, 1.5, 2.0, 3.0], "bridge_weight": 5.0}
    outputs = [out / n for n in ("nodes.npz", "psi_rows.npy", "psi_nodes.npy", "phi_rows.npy",
        "phi_nodes.npy", "D_raw_psi.npy", "D_psi.npy", "D_raw_phi.npy", "D_phi.npy",
        "edges_csr.npz", "node_cost.npy", "cost_rows.npy", "candidates.npz", "tau_kappa.json",
        "z_stats.npz", "node_z.npy", "node_z_valid.npy", "head_norm.npz", "head_final.pt",
        "head_log.csv", "pca_agentview.npz", "pca_wrist.npz", "summary.json")]
    cached = _done(stage_dir, "graph", source_paths, config, outputs)
    if cached is not None:
        return cached["summary"]
    if any(path.exists() for path in outputs):
        raise RuntimeError("partial graph output exists without a valid done marker")
    states, actions, offsets, val_demo, constants = _load_source(task)
    pooled_agent = np.load(root / "pooled_agent.npy", mmap_mode="r", allow_pickle=False)
    pooled_wrist = np.load(root / "pooled_wrist.npy", mmap_mode="r", allow_pickle=False)
    hand_p = np.load(root / "hand_p.npy", mmap_mode="r", allow_pickle=False)
    hand_R = np.load(root / "hand_R.npy", mmap_mode="r", allow_pickle=False)
    grip_q = np.load(root / "grip_q.npy", mmap_mode="r", allow_pickle=False)
    n = len(states)
    if any(len(x) != n for x in (actions, pooled_agent, pooled_wrist, hand_p, hand_R, grip_q)):
        raise RuntimeError("S1 row arrays do not match source states/actions")
    phase, transition_rows = _phases(actions, offsets)
    node_trial_list, node_row_list, node_order_list, node_phase_list, node_grip_list = [], [], [], [], []
    for tid, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        count = int(hi-lo)
        picked = np.unique(np.r_[np.arange(0, count, 5, dtype=np.int64), count-1])
        global_ids = int(lo) + picked
        node_trial_list.extend([tid] * len(picked)); node_row_list.extend(picked.tolist())
        node_order_list.extend(range(len(picked))); node_phase_list.extend(phase[global_ids].tolist())
        node_grip_list.extend(grip_q[global_ids].tolist())
    node_trial = np.asarray(node_trial_list, dtype=np.int32)
    node_row = np.asarray(node_row_list, dtype=np.int64)
    node_order = np.asarray(node_order_list, dtype=np.int64)
    node_phase = np.asarray(node_phase_list, dtype=np.uint8)
    node_grip = np.asarray(node_grip_list, dtype=np.float32)
    trial_names = np.asarray([f"demo_{i}" for i in range(len(offsets)-1)])

    from sklearn.decomposition import PCA
    psi_rows_parts, psi_nodes_parts, pca_stats = [], [], []
    node_global = np.asarray(offsets[node_trial], dtype=np.int64) + node_row
    for values in (pooled_agent, pooled_wrist):
        xn = np.asarray(values[node_global], dtype=np.float32)
        xr = np.asarray(values, dtype=np.float32)
        mean = xn.mean(axis=0, dtype=np.float64)
        std = xn.std(axis=0, dtype=np.float64); std[std < 1e-8] = 1.0
        pca = PCA(n_components=64, svd_solver="randomized", random_state=0)
        pn = pca.fit_transform((xn-mean)/std).astype(np.float32)
        pr = pca.transform((xr-mean)/std).astype(np.float32)
        center = pn.mean(axis=0, dtype=np.float64).astype(np.float32)
        psi_nodes_parts.append(pn-center); psi_rows_parts.append(pr-center)
        pca_stats.append((mean.astype(np.float32), std.astype(np.float32),
                          pca.components_.astype(np.float32), center,
                          pca.explained_variance_ratio_.astype(np.float32)))
    psi_rows = np.concatenate(psi_rows_parts, axis=1).astype(np.float32)
    psi_nodes = np.concatenate(psi_nodes_parts, axis=1).astype(np.float32)

    raw_pooled = np.concatenate((np.asarray(pooled_agent, dtype=np.float32),
                                 np.asarray(pooled_wrist, dtype=np.float32)), axis=1)
    input_mean = np.stack([raw_pooled[:, i*768:(i+1)*768].mean(axis=0, dtype=np.float64)
                           for i in range(2)]).astype(np.float32)
    input_std = np.stack([raw_pooled[:, i*768:(i+1)*768].std(axis=0, dtype=np.float64)
                          for i in range(2)]).astype(np.float32)
    input_std[input_std < 1e-6] = 1.0
    normalized = np.concatenate([(raw_pooled[:, i*768:(i+1)*768]-input_mean[i])/input_std[i]
                                 for i in range(2)], axis=1).astype(np.float32)
    if not torch.cuda.is_available():
        raise RuntimeError("alignment head requires CUDA")
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    device = torch.device("cuda:0")
    model = AlignNoLeftHead().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=ALIGN_LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    row_trial = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
    row_ids = np.concatenate([np.arange(int(hi-lo), dtype=np.int64) for lo, hi in zip(offsets[:-1], offsets[1:])])
    metadata_u, train_ids, phase_counts, missing_phase = _alignment_coordinates(phase, offsets)
    rows_by_tid = {int(tid): np.arange(int(offsets[tid]), int(offsets[tid+1]), dtype=np.int64) for tid in train_ids}
    features_t = torch.from_numpy(normalized).to(device=device, dtype=torch.float32)
    rng = np.random.default_rng(0)
    records, loss_sum, align_sum, count = [], 0.0, 0.0, 0
    for step in range(1, ALIGN_STEPS + 1):
        ii, jj, negatives, _ = _sample_aligned_batch(rng, rows_by_tid, metadata_u, train_ids)
        selected = np.concatenate((ii, jj, negatives.reshape(-1)))
        z = model(features_t[torch.as_tensor(selected, device=device)])
        zi, zj = z[:ALIGN_BATCH], z[ALIGN_BATCH:2*ALIGN_BATCH]
        zn = z[2*ALIGN_BATCH:].reshape(ALIGN_BATCH, 4, 128)
        sp = -torch.sum((zi-zj)**2, dim=1)
        sn = -torch.sum((zi[:,None,:]-zn)**2, dim=2)
        loss = F.cross_entropy(torch.cat((sp[:,None], sn), dim=1)/ALIGN_TEMP,
                               torch.zeros(ALIGN_BATCH, dtype=torch.long, device=device))
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        loss_sum += float(loss.detach().cpu()); align_sum += float((sp > sn.max(dim=1).values).float().mean().detach().cpu()); count += 1
        if step % 1000 == 0:
            records.append({"step": step, "loss": loss_sum/count,
                            "positive_beats_max_negative_fraction": align_sum/count})
            loss_sum = align_sum = 0.0; count = 0
        if step in ALIGN_CHECKPOINTS:
            print(f"{task} graph align_head step={step}/{ALIGN_STEPS}", flush=True)
    model.eval()
    with torch.no_grad():
        phi_rows = np.concatenate([model(features_t[lo:min(n,lo+2048)]).cpu().numpy()
                                   for lo in range(0,n,2048)]).astype(np.float32)
    phi_nodes = phi_rows[node_global].copy()
    train_z = phi_rows[np.isin(row_trial, train_ids)]
    dim_std = train_z.std(axis=0, dtype=np.float64)
    from boost.perception.policy_learning.tcn_head import _effective_rank
    erank = _effective_rank(train_z)
    lowstd = int(np.sum(dim_std < 1e-4))
    if lowstd >= 64 or erank < 8:
        raise RuntimeError(f"alignment collapse hard check failed: low_std={lowstd} rank={erank}")
    nodes = {"trial": node_trial, "row": node_row, "node_order": node_order,
             "phase": node_phase, "right_gripper_q": node_grip, "trial_names": trial_names}
    knn_psi, _ = _knn(psi_nodes); raw_psi, d_psi = _local_tolerances(psi_nodes, knn_psi, nodes)
    knn_phi, _ = _knn(phi_nodes); raw_phi, d_phi = _local_tolerances(phi_nodes, knn_phi, nodes)
    zhat, mprev, node_z, node_z_valid, z_mean, z_std, kappa_z = _motion_arrays(
        states, actions, offsets, node_trial, node_row)
    nodes["node_z_valid"] = node_z_valid
    tau_kappa = _row_tau_kappa(phi_rows, row_trial, row_ids)
    target_g1 = 0.772
    g1_ref = Path("/home/yjw/data/boost/derived/prep_gray_combined_v1/policy_v1/dual_nolw/a1.5/graph/summary.json")
    g1_node_count = g1_bridge_count = None
    if g1_ref.is_file():
        g1 = _json(g1_ref)
        g1_node_count = g1.get("node_count")
        bridge_stats = g1.get("bridge_stats", {})
        g1_bridge_count = bridge_stats.get("cross_trial_bridge_count")
        target_g1 = bridge_stats.get("cross_trial_bridge_node_fraction", target_g1)
    c_values = [1.5]
    first_pairs, first_result = None, None
    pair_details = []
    for c_psi in c_values:
        arrays = {"nodes": nodes, "align_features": phi_nodes, "align_tolerance": d_phi,
                  "physical_features": psi_nodes, "physical_tolerance": d_psi,
                  "node_grip": node_grip}
        pairs, rho, reject, limiting, workers, eligible = _dual_bridges(arrays, c_psi)
        cross = pairs[node_trial[pairs[:,0]] != node_trial[pairs[:,1]]] if len(pairs) else pairs
        linked = np.unique(cross.reshape(-1)) if len(cross) else np.zeros(0, dtype=np.int64)
        fraction = len(linked)/max(1,len(node_trial))
        pair_details.append({"c_psi": c_psi, "bridge_count": int(len(pairs)),
                             "cross_trial_bridge_node_fraction": float(fraction)})
        first_pairs, first_result = (pairs, (rho,reject,limiting,workers,eligible,arrays))
        if abs(fraction-target_g1) <= 0.15:
            break
    else:
        c_values = [1.0,1.25,1.5,2.0,3.0]
        pair_details = []
        candidates = []
        for c_psi in c_values:
            arrays = {"nodes": nodes, "align_features": phi_nodes, "align_tolerance": d_phi,
                      "physical_features": psi_nodes, "physical_tolerance": d_psi,
                      "node_grip": node_grip}
            pairs, rho, reject, limiting, workers, eligible = _dual_bridges(arrays, c_psi)
            cross = pairs[node_trial[pairs[:,0]] != node_trial[pairs[:,1]]] if len(pairs) else pairs
            linked = np.unique(cross.reshape(-1)) if len(cross) else np.zeros(0, dtype=np.int64)
            fraction = len(linked)/max(1,len(node_trial))
            detail = {"c_psi": c_psi, "bridge_count": int(len(pairs)),
                      "cross_trial_bridge_node_fraction": float(fraction)}
            pair_details.append(detail)
            candidates.append((abs(fraction-target_g1), c_psi, pairs, rho, reject, limiting, workers, eligible, arrays))
        _, chosen, first_pairs, rho, reject, limiting, workers, eligible, arrays = min(candidates, key=lambda x:(x[0],x[1]))
        first_result = (rho,reject,limiting,workers,eligible,arrays)
    chosen = float(pair_details[0]["c_psi"] if len(pair_details)==1 else min(pair_details,key=lambda x:abs(x["cross_trial_bridge_node_fraction"]-target_g1))["c_psi"])
    if first_result is None: raise RuntimeError("no image graph candidate was evaluated")
    rho,reject,limiting,workers,eligible,arrays = first_result
    brute = _brute_check(arrays, first_pairs, chosen)
    inequality = _inequality_check(arrays, first_pairs, chosen)
    if not brute.get("exact_match") or not inequality:
        raise RuntimeError(f"graph hard bridge checks failed: brute={brute} inequality={inequality}")
    graph_obj, node_cost, _ = _graph_costs({"node_row": node_row, "node_trial": node_trial}, first_pairs)
    cost_rows, candidate_trial, candidate_row, cost_stats = _cost_rows({
        "row_trial": row_trial, "row_ids": row_ids, "node_trial": node_trial,
        "node_row": node_row, "trial_names": trial_names, "trial_sizes": np.diff(offsets)}, node_cost)
    hard = {"brute_check": brute, "inequality_check": bool(inequality),
            "all_costs_finite": bool(cost_stats["all_costs_finite"]),
            "all_costs_le_own": bool(cost_stats["all_costs_le_own"])}
    if not all((brute.get("exact_match"), inequality, hard["all_costs_finite"], hard["all_costs_le_own"])):
        raise RuntimeError(f"graph hard cost check failed: {hard}")
    cross = first_pairs[node_trial[first_pairs[:,0]] != node_trial[first_pairs[:,1]]] if len(first_pairs) else first_pairs
    linked = np.unique(cross.reshape(-1)) if len(cross) else np.zeros(0,dtype=np.int64)
    summary = {"node_count": int(len(node_row)), "demo_count": int(len(offsets)-1), "row_count": int(n),
        "bridge_count": int(len(first_pairs)), "same_demo_bridge_count": int(len(first_pairs)-len(cross)),
        "cross_demo_bridge_count": int(len(cross)), "cross_trial_bridge_node_fraction": float(len(linked)/max(1,len(node_row))),
        "c_psi": chosen, "c_psi_candidates": pair_details, "g1_reference_node_count": g1_node_count,
        "g1_reference_cross_trial_bridge_count": g1_bridge_count, "g1_reference_cross_trial_bridge_node_fraction": target_g1,
        "first_rejection_counts": [int(x) for x in reject], "rho_limiting_counts": [int(x) for x in limiting],
        "workers": int(workers), "brute_check": brute, "inequality_check": bool(inequality),
        "row_cost": cost_stats, "tau": float(tau_kappa["tau_cross_trial_16th_neighbor_p90"]),
        "kappa": float(tau_kappa["kappa_median_5_over_f_delta_5"]), "kappa_z": kappa_z,
        "align_head": {"loss_log": records, "low_std_dimensions": lowstd, "effective_rank": float(erank),
                       "std_p10_p50_p90": np.percentile(dim_std,[10,50,90]).tolist(), "hard_check": "pass"},
        "z_normalization": {"mean": z_mean.tolist(), "std": z_std.tolist()},
        "alignment_phase_counts_by_trial": phase_counts,
        "alignment_missing_phase_trials": missing_phase,
        "alignment_eligible_trial_count": int(len(train_ids)),
        "hard_checks": hard}
    temp = out / f".graph.tmp.{os.getpid()}"
    temp.mkdir()
    try:
        _write_npz(temp/"nodes.npz", **nodes)
        for name, value in (("psi_rows.npy",psi_rows),("psi_nodes.npy",psi_nodes),("phi_rows.npy",phi_rows),
                            ("phi_nodes.npy",phi_nodes),("D_raw_psi.npy",raw_psi),("D_psi.npy",d_psi),
                            ("D_raw_phi.npy",raw_phi),("D_phi.npy",d_phi),("node_cost.npy",node_cost),
                            ("cost_rows.npy",cost_rows),("node_z.npy",node_z),("node_z_valid.npy",node_z_valid),
                            ("zhat.npy",zhat),("mprev.npy",mprev),("phase.npy",phase)):
            _write_npy(temp/name,value)
        from scipy.sparse import save_npz
        save_npz(temp/"edges_csr.npz",graph_obj)
        _write_npz(temp/"candidates.npz",trial=candidate_trial,row=candidate_row)
        _write_npz(temp/"tau_kappa.npz",tau=np.asarray(summary["tau"]),kappa=np.asarray(summary["kappa"]),kappa_z=np.asarray(kappa_z))
        _write_npz(temp/"z_stats.npz",mean=z_mean,std=z_std)
        _write_npz(temp/"head_norm.npz",mean=input_mean,std=input_std)
        for i, label in enumerate(("agentview","wrist")):
            mean,std,components,center,variance=pca_stats[i]
            _write_npz(temp/f"pca_{label}.npz",mean=mean,std=std,components=components,center=center,explained_variance_ratio=variance)
        with (temp/"head_final.pt").open("xb") as stream: torch.save(model.state_dict(),stream)
        with (temp/"head_log.csv").open("x",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=("step","loss","positive_beats_max_negative_fraction"))
            writer.writeheader(); writer.writerows(records)
        _write_json(temp/"summary.json",summary)
        for path in temp.iterdir():
            os.replace(path,out/path.name)
    finally:
        try: temp.rmdir()
        except OSError: pass
    outputs = [out / p.name for p in out.iterdir() if p.is_file() and p.name != "graph.done.json"]
    result = _finish(out,"graph",source_paths,config,outputs,summary,started)
    return summary


def labels(task: str, graph_dir: Path | None = None, rows_path: Path | None = None) -> dict:
    import numpy as np
    import torch
    from boost.perception.policy_learning.v2_labels_abs_fullE import _fullE_targets
    started=time.perf_counter()
    root=_task_dir(task); graph_dir=Path(graph_dir) if graph_dir is not None else root/"graph"
    out=graph_dir.parent/"labels" if graph_dir != root/"graph" else root/"labels"
    if rows_path is not None:
        out=graph_dir.parent/"labels_subset"
    out.mkdir(parents=True,exist_ok=True)
    source_paths=_input_paths(task)+[graph_dir/n for n in ("nodes.npz","phi_rows.npy","phi_nodes.npy","node_cost.npy","node_z.npy","node_z_valid.npy","z_stats.npz","tau_kappa.npz")]
    if rows_path is not None: source_paths.append(rows_path)
    config={"function":"v2_labels_abs_fullE._fullE_targets unmodified","query_rows":"all",
            "fallback":"G1 fullE rule","label_slots":65,"goal_shape":8}
    names=("candidate_ids.npy","weights.npy","map_weights.npy","map_slot.npy","candidate_count.npy","energy.npy","summary.json")
    outputs=[out/n for n in names]
    cached=_done(out,"labels",source_paths,config,outputs)
    if cached is not None:return cached["summary"]
    if any(p.exists() for p in outputs):raise RuntimeError("partial labels output exists")
    states,actions,offsets,val_demo,constants=_load_source(task)
    with np.load(graph_dir/"nodes.npz",allow_pickle=False) as saved:nodes={k:saved[k].copy() for k in saved.files}
    phi=np.load(graph_dir/"phi_rows.npy",mmap_mode="r",allow_pickle=False)
    phi_nodes=np.load(graph_dir/"phi_nodes.npy",mmap_mode="r",allow_pickle=False)
    node_cost=np.load(graph_dir/"node_cost.npy",mmap_mode="r",allow_pickle=False)
    node_z=np.load(graph_dir/"node_z.npy",mmap_mode="r",allow_pickle=False)
    node_valid=np.load(graph_dir/"node_z_valid.npy",mmap_mode="r",allow_pickle=False)
    with np.load(graph_dir/"z_stats.npz") as zf:z_mean,z_std=zf["mean"],zf["std"]
    with np.load(graph_dir/"tau_kappa.npz") as tf:tau,kappa,kappa_z=float(tf["tau"]),float(tf["kappa"]),float(tf["kappa_z"])
    row_trial=np.repeat(np.arange(len(offsets)-1,dtype=np.int32),np.diff(offsets))
    row_ids=np.concatenate([np.arange(int(hi-lo),dtype=np.int64) for lo,hi in zip(offsets[:-1],offsets[1:])])
    zhat=np.load(graph_dir/"zhat.npy",mmap_mode="r",allow_pickle=False)
    mprev=np.load(graph_dir/"mprev.npy",mmap_mode="r",allow_pickle=False)
    grip=np.load(_task_dir(task)/"grip_q.npy",mmap_mode="r",allow_pickle=False)
    if rows_path is not None:
        selected=np.asarray(np.load(rows_path,allow_pickle=False),dtype=np.int64)
        if selected.ndim != 1 or np.any(selected < 0) or np.any(selected >= len(states)):
            raise ValueError("invalid label row selection")
        phi=phi[selected]; row_trial=row_trial[selected]; row_ids=row_ids[selected]
        zhat=zhat[selected]; mprev=mprev[selected]; grip=grip[selected]
    result=_fullE_targets(np.asarray(phi,dtype=np.float32),row_trial,row_ids,np.asarray(grip,dtype=np.float64),
        np.asarray(zhat,dtype=np.float32),np.asarray(mprev,dtype=np.float32),np.asarray(phi_nodes,dtype=np.float32),
        nodes,np.asarray(node_cost,dtype=np.float64),np.asarray(node_z,dtype=np.float32),np.asarray(node_valid,dtype=bool),
        np.zeros((len(node_cost),10),dtype=np.float32),np.asarray(z_mean,dtype=np.float64),np.asarray(z_std,dtype=np.float64),
        tau,kappa,kappa_z,torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    counts=np.asarray(result["candidate_count"],dtype=np.int64)
    primary=np.asarray(result["candidate_count_primary"],dtype=np.int64)
    before_cap=np.asarray(result["candidate_count_before_cap"],dtype=np.int64)
    summary={"row_count":len(row_trial),"candidate_count_p50_p90":np.percentile(counts,[50,90]).tolist(),
        "candidate_count_mean":float(np.mean(counts)),
        "candidate_count_primary_p50_p90":np.percentile(primary,[50,90]).tolist(),
        "candidate_count_before_cap_p50_p90":np.percentile(before_cap,[50,90]).tolist(),
        "fallback_grip_count":int(result["fallback_grip_count"]),
        "fallback_nearest_count":int(result["fallback_nearest_count"]),
        "other_candidate_fraction":float(result["other_candidate_fraction"]),
        "other_weight_mass_mean":float(result["other_weight_mass_mean"]),
        "max_weight_other_trial_fraction":float(result["max_weight_other_trial_fraction"]),
        "map_slot_fraction":float(result["map_slot_fraction"]),
        "solver_fallback_count":int(result["solver_fallback_count"]),
        "solver_not_converged_count":int(result["solver_not_converged_count"])}
    temp=out/f".labels.tmp.{os.getpid()}";temp.mkdir()
    try:
        for name,key in (("candidate_ids.npy","candidate_ids"),("weights.npy","weights"),
            ("map_weights.npy","map_weights"),("map_slot.npy","map_slot"),
            ("candidate_count.npy","candidate_count"),("energy.npy","energy")):
            _write_npy(temp/name,result[key])
        _write_json(temp/"summary.json",summary)
        for p in temp.iterdir():os.replace(p,out/p.name)
    finally:
        try:temp.rmdir()
        except OSError:pass
    _finish(out,"labels",source_paths,config,outputs,summary,started)
    return summary


def _rpc_read(conn):
    import numpy as np
    header=json.loads(conn.recv_bytes().decode("utf-8")); arrays=[]
    for desc in header.get("arrays",[]):
        raw=conn.recv_bytes(); dtype=np.dtype(desc["dtype"])
        arr=np.frombuffer(raw,dtype=dtype).reshape(desc["shape"]).copy(); arrays.append(arr)
    return header,arrays


def _rpc_write(conn, header: dict, arrays=()):
    import numpy as np
    descr=[]; normalized=[]
    for arr in arrays:
        value=np.ascontiguousarray(arr)
        descr.append({"dtype":value.dtype.str,"shape":list(value.shape)})
        normalized.append(value)
    header=dict(header);header["arrays"]=descr
    conn.send_bytes(json.dumps(header,separators=(",",":"),allow_nan=False).encode("utf-8"))
    for value in normalized:conn.send_bytes(memoryview(value).cast("B"))


def _pool_tiny_grid(model, images, grid: int):
    """Pool Theia-tiny's 14x14 spatial tokens into a row-major grid."""
    import numpy as np
    import torch
    from boost.perception.image_graph_theia_t.embedding import _forward_batch
    if grid == 2:
        return _forward_batch(model, [x for x in images])
    if grid != 7:
        raise ValueError(f"unsupported pooling grid: {grid}")
    tensor = torch.from_numpy(np.stack(images)).to(device="cuda", dtype=torch.uint8)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        tokens = model.forward_feature(tensor)
    if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (196, 192):
        raise RuntimeError(f"Theia-tiny grid-7 input shape mismatch: {tuple(tokens.shape)}")
    spatial = tokens.float().reshape(len(images), 14, 14, 192)
    parts = [spatial[:, row * 2:(row + 1) * 2, col * 2:(col + 1) * 2].mean(dim=(1, 2))
             for row in range(7) for col in range(7)]
    return torch.cat(parts, dim=1).cpu().numpy().astype(np.float16, copy=False)


def _phi_head(input_dim: int, hidden: tuple[int, int]):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(input_dim, hidden[0]), nn.ReLU(),
                         nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
                         nn.Linear(hidden[1], 128))


def _load_rpc_context(task: str, operation: str, graph_dir: Path | None = None,
                      grid: int = 2, policy_dir: Path | None = None):
    import numpy as np
    import torch
    from boost.perception.image_graph_theia_t.embedding import load_theia_model
    context={"tiny":None,"base":None,"grid":int(grid)}
    root=_task_dir(task)
    graph_dir=Path(graph_dir) if graph_dir is not None else root/"graph"
    policy_root=Path(policy_dir) if policy_dir is not None else root
    if operation in ("pooled","teacher") or operation.startswith("eval_"):
        context["tiny"]=load_theia_model()
    if operation=="tokens" or operation.startswith("eval_final_") or operation.startswith("eval_bc_"):
        from boost.perception.policy_learning.v3_stages import _load_base_model
        context["base"]=_load_base_model()
    if operation=="teacher":
        config_path=graph_dir/"head_config.json"
        if config_path.is_file():
            head_config=_json(config_path)
            hidden=tuple(map(int,head_config.get("hidden",[512,256])))
            input_dim=int(head_config["input_dim"])
            if head_config["grid"] != grid:
                raise ValueError(f"teacher grid {grid} disagrees with head configuration: {head_config}")
            head=_phi_head(input_dim,hidden).cuda()
        else:
            from boost.perception.policy_learning.dual_nolw import AlignNoLeftHead
            head=AlignNoLeftHead().cuda()
        checkpoint=torch.load(graph_dir/"head_final.pt",map_location="cuda",weights_only=True)
        head.load_state_dict(checkpoint.get("model", checkpoint));head.eval()
        context["head"]=head
        context["nodes"]={k:v for k,v in np.load(graph_dir/"nodes.npz",allow_pickle=False).items()}
        context["phi_nodes"]=np.load(graph_dir/"phi_nodes.npy",mmap_mode="r",allow_pickle=False)
        context["node_cost"]=np.load(graph_dir/"node_cost.npy",mmap_mode="r",allow_pickle=False)
        context["node_z"]=np.load(graph_dir/"node_z.npy",mmap_mode="r",allow_pickle=False)
        context["node_z_valid"]=np.load(graph_dir/"node_z_valid.npy",mmap_mode="r",allow_pickle=False)
        with np.load(graph_dir/"head_norm.npz") as z:context["head_mean"],context["head_std"]=z["mean"],z["std"]
        with np.load(graph_dir/"z_stats.npz") as z:context["z_mean"],context["z_std"]=z["mean"],z["std"]
        with np.load(graph_dir/"tau_kappa.npz") as z:context["tau"],context["kappa"],context["kappa_z"]=float(z["tau"]),float(z["kappa"]),float(z["kappa_z"])
    if operation.startswith("eval_final_") or operation.startswith("eval_bc_"):
        policy="final" if operation.startswith("eval_final_") else "bc"
        step=int(operation.rsplit("_",1)[1])
        from boost.perception.policy_learning.v3_head import HeadTokenPool
        from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField
        pool=HeadTokenPool().cuda().eval(); flow=ConditionalFlowVectorField(225 if policy=="final" else 217,8 if policy=="final" else 112).cuda().eval()
        selected_policy_dir=policy_root if policy_dir is not None else root/policy
        ckpt=torch.load(selected_policy_dir/f"ema_{step}.pt",map_location="cuda",weights_only=True)
        pool.load_state_dict(ckpt["pool"]);flow.load_state_dict(ckpt["flow"])
        context.update({"pool":pool,"flow":flow,"policy":policy,"step":step,"task":task,
                        "policy_dir":selected_policy_dir})
        with np.load(graph_dir/"pca_wrist.npz") as z:context["pca_wrist"]={k:z[k] for k in z.files}
        with np.load(selected_policy_dir/"norm.npz") as z:context["norm"]={k:z[k] for k in z.files}
        with np.load(graph_dir/"z_stats.npz") as z:context["z_stats"]={k:z[k] for k in z.files}
    return context


def _condition_check(context: dict, arrays: list) -> dict:
    import numpy as np
    import torch
    from boost.perception.image_graph_theia_t.embedding import _forward_batch
    images, proprio, rows = arrays[:3]
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    images = np.asarray(images, dtype=np.uint8)
    prop = np.asarray(proprio, dtype=np.float32)
    token = torch.from_numpy(images[:, 0]).to("cuda", dtype=torch.uint8)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        tokens = context["base"].forward_feature(token)
        h = context["pool"](tokens.float())
    wrist_pool = _forward_batch(context["tiny"], [frame for frame in images[:, 1]])
    p = context["pca_wrist"]
    wrist = ((wrist_pool.astype(np.float32) - p["mean"]) / p["std"]) @ p["components"].T - p["center"]
    norm = context["norm"]
    wrist_norm = (wrist - norm["wrist_mean"]) / norm["wrist_std"]
    prop_norm = (prop - norm["proprio_mean"]) / norm["proprio_std"]
    actual_parts = [h, torch.as_tensor(wrist_norm, device="cuda"), torch.as_tensor(prop_norm, device="cuda")]
    root = _task_dir(context["task"])
    expected_token_map = np.load(root / "tokens.npy", mmap_mode="r", allow_pickle=False)
    cached_tokens = torch.from_numpy(np.asarray(expected_token_map[rows], dtype=np.float32)).to("cuda")
    with torch.inference_mode():
        expected_h = context["pool"](cached_tokens)
    psi = np.load(root / "graph/psi_rows.npy", mmap_mode="r", allow_pickle=False)
    wrist_raw = np.asarray(psi[rows, 64:128], dtype=np.float32)
    expected_wrist = (wrist_raw - norm["wrist_mean"]) / norm["wrist_std"]
    proprio_cache = np.load(root / "proprio.npy", mmap_mode="r", allow_pickle=False)
    expected_prop = (np.asarray(proprio_cache[rows], dtype=np.float32) - norm["proprio_mean"]) / norm["proprio_std"]
    expected_parts = [expected_h, torch.as_tensor(expected_wrist, device="cuda"),
                      torch.as_tensor(expected_prop, device="cuda")]
    block_names = ["head_tokens", "wrist_pca", "proprio"]
    if context["policy"] == "final":
        zstats = context["z_stats"]
        states, actions, offsets, _, _ = _load_source(context["task"])
        trial_ids = np.searchsorted(offsets[1:], rows, side="right")
        if np.any(rows < offsets[trial_ids] + 5):
            raise ValueError("condition check requires rows at least five steps into a demo")
        current = np.asarray(states[rows], dtype=np.float64)
        previous = np.asarray(states[rows - 5], dtype=np.float64)
        from scipy.spatial.transform import Rotation
        old_rotation = Rotation.from_quat(previous[:, 3:7])
        now_rotation = Rotation.from_quat(current[:, 3:7])
        reconstructed = np.zeros((len(rows), 7), dtype=np.float32)
        reconstructed[:, :3] = old_rotation.inv().apply(current[:, :3] - previous[:, :3]).astype(np.float32)
        reconstructed[:, 3:6] = (old_rotation.inv() * now_rotation).as_rotvec().astype(np.float32)
        reconstructed[:, 6] = np.asarray(actions[rows - 1, 6], dtype=np.float32)
        actual_m = np.ones((len(rows), 1), dtype=np.float32)
        actual_zbar = (reconstructed - zstats["mean"]) / zstats["std"]
        actual_zbar = np.where(actual_m > 0, actual_zbar, 0.0)
        zhat = np.load(root / "graph/zhat.npy", mmap_mode="r", allow_pickle=False)
        mprev = np.load(root / "graph/mprev.npy", mmap_mode="r", allow_pickle=False)
        expected_m = np.asarray(mprev[rows], dtype=np.float32).reshape(-1, 1)
        expected_zbar = (np.asarray(zhat[rows], dtype=np.float32) - zstats["mean"]) / zstats["std"]
        expected_zbar = np.where(expected_m > 0, expected_zbar, 0.0)
        actual_parts.extend((torch.as_tensor(actual_zbar, device="cuda"),
                             torch.as_tensor(actual_m, device="cuda")))
        expected_parts.extend((torch.as_tensor(expected_zbar, device="cuda"),
                               torch.as_tensor(expected_m, device="cuda")))
        block_names.extend(("zhat", "mprev"))
    block_max = {name: float(torch.max(torch.abs(a - e)).item())
                 for name, a, e in zip(block_names, actual_parts, expected_parts)}
    wrist_delta = torch.abs(actual_parts[1] - expected_parts[1])
    wrist_flat_index = int(torch.argmax(wrist_delta).item())
    wrist_row, wrist_dim = divmod(wrist_flat_index, int(wrist_delta.shape[1]))
    actual = torch.cat(actual_parts, dim=1)
    expected = torch.cat(expected_parts, dim=1)
    delta = float(torch.max(torch.abs(actual - expected)).item())
    return {"condition_max_abs_delta": delta, "rows": rows.tolist(),
            "block_max_abs_delta": block_max,
            "wrist_max_delta_location": {"row_index": wrist_row, "row": int(rows[wrist_row]),
                                         "dim": wrist_dim,
                                         "actual": float(actual_parts[1][wrist_row, wrist_dim].item()),
                                         "expected": float(expected_parts[1][wrist_row, wrist_dim].item())},
            "condition_dim": int(actual.shape[1]), "motion_source": "saved-state t-5 and action[t-1]",
            "limit": 5e-2,
            "passed": bool(delta <= 5e-2)}


def _server_request(task: str, operation: str, context: dict, arrays: list,
                    header: dict | None = None):
    import numpy as np
    import torch
    if operation=="pooled":
        selected_grid = int((header or {}).get("grid", context.get("grid", 2)))
        return {},[_pool_tiny_grid(context["tiny"],[x for x in arrays[0]], selected_grid)]
    if operation=="tokens":
        images=arrays[0]
        image=torch.from_numpy(images).to("cuda",dtype=torch.uint8)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):value=context["base"].forward_feature(image)
        if tuple(value.shape[1:])!=(196,768):raise RuntimeError(f"base token shape {tuple(value.shape)}")
        return {},[value.float().cpu().numpy().astype(np.float16)]
    if operation=="teacher":
        from boost.perception.policy_learning.v2_labels_abs_fullE import _fullE_targets
        check = (header or {}).get("op") == "phi_features"
        images = np.asarray(arrays[0])
        if not check:
            images = images[None]
        # Each row uses the same two-camera forward as a teacher decision.
        parts = []
        for pair in images:
            pooled = _pool_tiny_grid(context["tiny"], list(pair), context["grid"])
            feat = ((pooled.astype(np.float32) - context["head_mean"]) / context["head_std"]).reshape(1, -1)
            with torch.inference_mode():
                parts.append(context["head"](torch.as_tensor(feat, device="cuda")).cpu().numpy())
        phi = np.concatenate(parts)
        if check:
            return {"peak_cuda_bytes": torch.cuda.max_memory_allocated()}, [phi]
        zhat,mprev,grip=arrays[1],arrays[2],arrays[3]
        result=_fullE_targets(phi,np.asarray([-1],np.int32),np.asarray([0],np.int64),np.asarray([float(grip[0])]),
            np.asarray(zhat,dtype=np.float32).reshape(1,7),np.asarray([float(mprev[0])],dtype=np.float32),
            np.asarray(context["phi_nodes"],dtype=np.float32),context["nodes"],np.asarray(context["node_cost"],dtype=np.float64),
            np.asarray(context["node_z"],dtype=np.float32),np.asarray(context["node_z_valid"],dtype=bool),
            np.zeros((len(context["node_cost"]),10),dtype=np.float32),np.asarray(context["z_mean"],dtype=np.float64),
            np.asarray(context["z_std"],dtype=np.float64),context["tau"],context["kappa"],context["kappa_z"],torch.device("cuda"))
        header={"candidate_count":int(result["candidate_count"][0]),"map_slot":bool(result["map_slot"][0])}
        return header,[result["candidate_ids"],result["map_weights"],result["weights"],result["energy"]]
    if operation.startswith("eval_final_") or operation.startswith("eval_bc_"):
        from boost.perception.image_graph_theia_t.embedding import _forward_batch
        from boost.perception.policy_learning.v3_head import HeadTokenPool
        from boost.perception.policy_learning.flow_model import flow_sample
        images,proprio,zhat,mprev,meta=arrays
        images=np.asarray(images,dtype=np.uint8)
        agent=images
        # Base-token input is the first camera, while Theia-tiny pooled wrist is used for PCA.
        token=torch.from_numpy(agent[:,0]).to("cuda",dtype=torch.uint8)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            tokens=context["base"].forward_feature(token)
            h=context["pool"](tokens.float())
        wrist_pool=_forward_batch(context["tiny"],[x for x in agent[:,1]])
        p=context["pca_wrist"]
        wrist=((wrist_pool.astype(np.float32)-p["mean"])/p["std"])@p["components"].T-p["center"]
        norm=context["norm"]
        pnorm=(proprio.astype(np.float32)-norm["proprio_mean"])/norm["proprio_std"]
        if context["policy"]=="final":
            zstats=context["z_stats"]
            zbar=((zhat.astype(np.float32)-zstats["mean"])/zstats["std"]).astype(np.float32)
            zbar=np.where(mprev[:,None]>0,zbar,0.0)
            cond=torch.cat((h,torch.as_tensor(wrist,device="cuda"),torch.as_tensor(pnorm,device="cuda"),
                torch.as_tensor(zbar,device="cuda"),torch.as_tensor(mprev[:,None],device="cuda")),dim=1)
            seed=int(meta[0,0]);decision=int(meta[0,1])
            noise=np.random.default_rng([seed,decision]).standard_normal((1,8)).astype(np.float32)
            init=torch.as_tensor(noise,device="cuda")
            out=flow_sample(context["flow"],cond,steps=10,initial=init).cpu().numpy().astype(np.float32)
            return {},[out]
        cond=torch.cat((h,torch.as_tensor(wrist,device="cuda"),torch.as_tensor(pnorm,device="cuda")),dim=1)
        seed=int(meta[0,0]);decision=int(meta[0,1])
        noise=np.random.default_rng([seed,decision]).standard_normal((1,112)).astype(np.float32)
        out=flow_sample(context["flow"],cond,steps=10,initial=torch.as_tensor(noise,device="cuda")).cpu().numpy().astype(np.float32)
        return {},[out.reshape(1,16,7)]
    raise ValueError(operation)


def serve(task: str, operation: str, socket_path: str, *, grid: int = 2,
          graph_dir: Path | None = None, policy_dir: Path | None = None) -> int:
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():raise RuntimeError("EMB RPC requires CUDA")
    path=Path(socket_path)
    try:path.unlink()
    except FileNotFoundError:pass
    path.parent.mkdir(parents=True,exist_ok=True)
    listener=__import__("multiprocessing.connection",fromlist=["Listener"]).Listener(str(path),family="AF_UNIX")
    context=_load_rpc_context(task,operation,graph_dir=graph_dir,grid=grid,policy_dir=policy_dir)
    print(json.dumps({"rpc_ready":str(path),"operation":operation,"gpu":torch.cuda.get_device_name(0)}),flush=True)
    try:
        while True:
            conn=listener.accept()
            try:
                while True:
                    header,arrays=_rpc_read(conn)
                    if header.get("op")=="shutdown":
                        _rpc_write(conn,{"ok":True});return 0
                    try:
                        if header.get("op")=="condition_check":
                            result,outputs=_condition_check(context,arrays),[]
                        else:
                            result,outputs=_server_request(task,operation,context,arrays,header)
                        _rpc_write(conn,{"ok":True,**result},outputs)
                    except BaseException as exc:
                        _rpc_write(conn,{"ok":False,"error_type":type(exc).__name__,"error":str(exc)})
                        raise
            except (EOFError,ConnectionResetError):
                pass
            finally:conn.close()
    finally:
        listener.close()
        try:path.unlink()
        except FileNotFoundError:pass


def train(task: str, policy: str, *, graph_dir: Path | None = None,
          labels_dir: Path | None = None, out_dir: Path | None = None,
          steps: int = STEPS, checkpoint_steps: tuple[int, ...] | None = None,
          resume: bool = True) -> dict:
    import numpy as np
    import torch
    from boost.perception.policy_learning.v3_head import HeadTokenPool, token_grid_affine_crop
    from boost.perception.policy_learning.flow_model import ConditionalFlowVectorField
    from boost.perception.policy_learning.v3_stages import _learning_rate, _ema_decay, _flow_loss, _write_checkpoint_once

    root = _task_dir(task)
    out = Path(out_dir) if out_dir is not None else root / policy
    out.mkdir(parents=True, exist_ok=True)
    graph_dir = Path(graph_dir) if graph_dir is not None else root / "graph"
    labels_dir = Path(labels_dir) if labels_dir is not None else root / "labels"
    goals_path = labels_dir / "goals.npy"
    if not goals_path.is_file():
        goals_path = labels_dir.parent / "goals" / "goals.npy"
    tokens_path = root / "tokens.npy"
    states, actions, offsets, _, _ = _load_source(task)
    checkpoint_steps = tuple(int(x) for x in (checkpoint_steps if checkpoint_steps is not None
                                               else CHECKPOINTS if steps == STEPS else (steps,)))
    if not checkpoint_steps or any(x < 1 or x > steps for x in checkpoint_steps):
        raise ValueError(f"invalid checkpoint steps: {checkpoint_steps} for {steps}")
    sources = _input_paths(task) + [tokens_path, root / "proprio.npy", graph_dir / "psi_rows.npy",
        graph_dir / "zhat.npy", graph_dir / "mprev.npy"]
    if policy == "final":
        sources += [goals_path, labels_dir / "weights.npy"]
    legacy_config = {"policy": policy, "pool": "HeadTokenPool", "flow": "ConditionalFlowVectorField",
        "condition_dim": 225 if policy == "final" else 217,
        "output_dim": 8 if policy == "final" else 112, "steps": int(steps), "batch": 256,
        "seed": 0, "checkpoints": list(checkpoint_steps),
        "token_access": "sorted random memmap gather, fp16 to device",
        "crop": "G1 token-grid affine crop", "graph_dir": str(graph_dir.resolve()),
        "labels_dir": str(labels_dir.resolve()), "resume_every_checkpoint": bool(resume)}
    config = {**legacy_config,
        "token_access": "memmap worker prefetch 4 pinned fp16 batches, nonblocking GPU copy",
        "resume_state_interval": RESUME_EVERY}
    resume_path = out / "resume_state.pt"
    outputs = [out / f"ema_{s}.pt" for s in checkpoint_steps] + [out / "norm.npz", out / "summary.json"]
    if resume:
        outputs.append(resume_path)
    marker = out / f"train_{policy}.done.json"
    if marker.is_file():
        return _done(out, f"train_{policy}", sources, config, outputs)["summary"]
    if not tokens_path.is_file():
        raise FileNotFoundError(tokens_path)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("flow training requires CUDA")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    # This stage runs in a fresh process; allocator peak counters already start at zero.
    # Some CUDA 12.8/driver combinations reject resetPeakMemoryStats during first context
    # creation even though subsequent allocations work, so avoid the unnecessary reset.
    tokens = np.load(tokens_path, mmap_mode="r", allow_pickle=False)
    if tokens.shape != (len(states), 196, 768) or tokens.dtype != np.float16:
        raise RuntimeError(f"tokens shape/dtype {tokens.shape}/{tokens.dtype}")
    psi = np.load(graph_dir / "psi_rows.npy", mmap_mode="r", allow_pickle=False)
    proprio = np.load(root / "proprio.npy", mmap_mode="r", allow_pickle=False)
    zhat = np.load(graph_dir / "zhat.npy", mmap_mode="r", allow_pickle=False)
    mprev = np.load(graph_dir / "mprev.npy", mmap_mode="r", allow_pickle=False)
    wrist_raw = np.asarray(psi[:, 64:128], dtype=np.float32)
    wrist_mean = wrist_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    wrist_std = wrist_raw.std(axis=0, dtype=np.float64).astype(np.float32)
    wrist_std[wrist_std < 1e-6] = 1
    prop_raw = np.asarray(proprio, dtype=np.float32)
    prop_mean = prop_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    prop_std = prop_raw.std(axis=0, dtype=np.float64).astype(np.float32)
    prop_std[prop_std < 1e-6] = 1
    wrist_gpu = torch.as_tensor((wrist_raw - wrist_mean) / wrist_std, device=device, dtype=torch.float32)
    prop_gpu = torch.as_tensor((prop_raw - prop_mean) / prop_std, device=device, dtype=torch.float32)
    zstats = np.load(graph_dir / "z_stats.npz")
    zmean = torch.as_tensor(zstats["mean"], device=device, dtype=torch.float32)
    zstd = torch.as_tensor(zstats["std"], device=device, dtype=torch.float32)
    zhat_gpu = torch.as_tensor(np.asarray(zhat, dtype=np.float32), device=device)
    mprev_gpu = torch.as_tensor(np.asarray(mprev, dtype=np.float32), device=device)
    pool = HeadTokenPool().to(device)
    flow = ConditionalFlowVectorField(config["condition_dim"], config["output_dim"]).to(device)
    optimizer = torch.optim.Adam([*pool.parameters(), *flow.parameters()], lr=0.0,
                                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    ema_pool = {k: v.detach().clone() for k, v in pool.state_dict().items()}
    ema_flow = {k: v.detach().clone() for k, v in flow.state_dict().items()}
    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    beta_dist = torch.distributions.Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
    if policy == "final":
        goals = np.load(goals_path, mmap_mode="r", allow_pickle=False)
        weights = np.load(labels_dir / "weights.npy", mmap_mode="r", allow_pickle=False)
        goals_gpu = torch.as_tensor(np.asarray(goals, dtype=np.float32), device=device)
        weights_gpu = torch.as_tensor(np.asarray(weights, dtype=np.float32), device=device)
        targets_gpu = mask_gpu = None
    else:
        goals_gpu = weights_gpu = None
        target_chunks = np.zeros((len(states), 16, 7), dtype=np.float32)
        valid = np.zeros((len(states), 16), dtype=np.float32)
        for lo0, hi0 in zip(offsets[:-1], offsets[1:]):
            lo, hi = int(lo0), int(hi0)
            for row in range(lo, hi):
                count = min(16, hi - row)
                target_chunks[row, :count] = actions[row:row + count]
                target_chunks[row, count:] = actions[hi - 1]
                valid[row, :count] = 1
        targets_gpu = torch.as_tensor(target_chunks.reshape(len(states), 112), device=device)
        mask_gpu = torch.as_tensor(np.repeat(valid, 7, axis=1), device=device)

    source_sha = {str(path): _sha(path) for path in sources}
    fingerprint = hashlib.sha256(json.dumps({"inputs": source_sha, "config": config},
                                            sort_keys=True).encode()).hexdigest()
    legacy_fingerprint = hashlib.sha256(json.dumps({"inputs": source_sha, "config": legacy_config},
                                                   sort_keys=True).encode()).hexdigest()
    loss_records: list[dict] = []
    elapsed_before = 0.0
    selected_map_count = sample_count = prior_peak_gpu = 0
    start_step = 1
    resume_mode = "fresh"
    if resume and resume_path.is_file():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        saved_fingerprint = saved.get("fingerprint")
        if saved_fingerprint not in (fingerprint, legacy_fingerprint) or saved.get("policy") != policy:
            raise RuntimeError(f"resume-state input/config mismatch: {resume_path}")
        pool.load_state_dict(saved["pool"])
        flow.load_state_dict(saved["flow"])
        ema_pool = {key: value.to(device=device).clone() for key, value in saved["ema_pool"].items()}
        ema_flow = {key: value.to(device=device).clone() for key, value in saved["ema_flow"].items()}
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        torch.cuda.set_rng_state_all(saved["cuda_rng_states"])
        start_step = int(saved["step"]) + 1
        elapsed_before = float(saved.get("elapsed_s", 0.0))
        loss_records = list(saved.get("loss_records", []))
        selected_map_count = int(saved.get("selected_map_count", 0))
        sample_count = int(saved.get("sample_count", 0))
        prior_peak_gpu = int(saved.get("peak_gpu_bytes", 0))
        resume_mode = ("state_migrated" if saved_fingerprint == legacy_fingerprint
                       else saved.get("resume_mode", "state"))
        if start_step - 1 in checkpoint_steps:
            checkpoint = out / f"ema_{start_step - 1}.pt"
            expected = {"pool": ema_pool, "flow": ema_flow}
            if checkpoint.is_file():
                check = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if set(check) != set(expected) or any(
                        not _nested_tensor_tree_equal(torch, check[k], expected[k]) for k in expected):
                    raise RuntimeError(f"resume checkpoint disagrees with EMA state: {checkpoint}")
            else:
                _write_checkpoint_once(checkpoint, expected)
        print(f"{task} {policy} resume_step={start_step - 1} resume_mode={resume_mode} "
              f"elapsed_seconds={elapsed_before:.1f}", flush=True)
    elif resume:
        available_steps = [value for value in checkpoint_steps if (out / f"ema_{value}.pt").is_file()]
        if available_steps:
            resume_step = max(available_steps)
            checkpoint_path = out / f"ema_{resume_step}.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if set(checkpoint) != {"pool", "flow"}:
                raise RuntimeError(f"EMA-only resume checkpoint has invalid keys: {checkpoint_path}")
            pool.load_state_dict(checkpoint["pool"])
            flow.load_state_dict(checkpoint["flow"])
            ema_pool = {key: value.to(device=device).clone() for key, value in checkpoint["pool"].items()}
            ema_flow = {key: value.to(device=device).clone() for key, value in checkpoint["flow"].items()}
            start_step = resume_step + 1
            resume_mode = "ema_only_optimizer_and_rng_reset"
            print(f"{task} {policy} resume_step={resume_step} resume_mode={resume_mode}", flush=True)
        elif any(path.exists() for path in outputs if path != resume_path):
            raise RuntimeError(f"training outputs exist without a resume state: {out}")
    elif not resume and any(path.exists() for path in outputs):
        raise RuntimeError(f"training output already exists: {out}")
    if start_step > steps + 1:
        raise RuntimeError(f"resume step exceeds configured steps: {start_step - 1}>{steps}")

    started = time.perf_counter()
    interval = started
    last = start_step - 1
    prefetcher = _TokenBatchPrefetcher(tokens, depth=TOKEN_PREFETCH_DEPTH, pin_memory=True)
    plans = deque()
    next_plan_step = start_step
    in_flight = []

    def enqueue_plan(plan_step):
        plan = _draw_training_plan(torch, generator, rows=len(states), device=device,
                                   policy=policy, noise_dim=config["output_dim"], batch=BATCH)
        ids = plan["picks"].detach().cpu().numpy().astype(np.int64)
        prefetcher.submit(plan_step, ids)
        plans.append(plan)

    for _ in range(min(TOKEN_PREFETCH_DEPTH, max(0, steps - start_step + 1))):
        enqueue_plan(next_plan_step)
        next_plan_step += 1

    for step in range(start_step, steps + 1):
        plan = plans.popleft()
        host_tokens = prefetcher.get(step)
        if next_plan_step <= steps:
            enqueue_plan(next_plan_step)
            next_plan_step += 1
        picks = plan["picks"]
        token_batch = host_tokens.to(device=device, dtype=torch.float32, non_blocking=True)
        copy_done = torch.cuda.Event()
        copy_done.record(torch.cuda.current_stream(device))
        in_flight.append((copy_done, host_tokens))
        in_flight = [(event, host) for event, host in in_flight if not event.query()]
        token_aug = token_grid_affine_crop(token_batch, plan["crop"])
        h = pool(token_aug)
        cond_parts = [h, wrist_gpu[picks], prop_gpu[picks]]
        selected_map_step = 0
        if policy == "final":
            mb = mprev_gpu[picks, None]
            zb = torch.where(mb > 0, (zhat_gpu[picks] - zmean) / zstd,
                             torch.zeros_like(zhat_gpu[picks]))
            cond_parts += [zb * mb, mb]
            probs = weights_gpu[picks]
            cumulative = torch.cumsum(probs, dim=1)
            u = plan["map_unit"] * cumulative[:, -1:]
            slots = torch.sum(cumulative <= u, dim=1).clamp(max=64)
            target = goals_gpu[picks, slots]
            selected_map_step = int(torch.count_nonzero(slots == 64).item())
        else:
            target = targets_gpu[picks]
        condition = torch.cat(cond_parts, dim=1)
        noise = plan["noise"]
        beta = beta_dist.sample((BATCH, 1))
        times = 0.999 * (1 - beta)
        mixed = (1 - times) * noise + times * target
        prediction = flow(condition, mixed, times)
        if policy == "bc":
            loss_mask = mask_gpu[picks]
            loss = (torch.sum(((prediction - (target - noise)) ** 2) * loss_mask, dim=1)
                    / torch.clamp(loss_mask.sum(dim=1), min=1)).mean()
            mse = loss
        else:
            loss, mse = _flow_loss(prediction, target, noise)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite {policy} loss at {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step - 1)
        optimizer.step()
        decay = _ema_decay(step - 1)
        with torch.no_grad():
            for key, value in pool.state_dict().items():
                ema_pool[key].mul_(decay).add_(value, alpha=1 - decay)
            for key, value in flow.state_dict().items():
                ema_flow[key].mul_(decay).add_(value, alpha=1 - decay)
        sample_count += BATCH
        selected_map_count += selected_map_step
        resume_1000 = start_step > 1 and step == start_step + 999
        if step == 1000 or step % 5000 == 0 or step == steps or resume_1000:
            seconds = (time.perf_counter() - interval) / (step - last)
            elapsed = elapsed_before + time.perf_counter() - started
            remaining = elapsed / step * (steps - step)
            record = {"step": step, "loss": float(loss.detach().cpu()), "mse": float(mse.detach().cpu()),
                      "step_seconds": seconds, "eta_seconds": remaining}
            if resume_1000:
                record["resume_steps"] = 1000
            if policy == "final":
                record["map_slot_sample_fraction"] = selected_map_count / max(1, sample_count)
            loss_records.append(record)
            suffix = (f" map_slot_sample_fraction={selected_map_count / max(1, sample_count):.6f}"
                      if policy == "final" else "")
            if resume_1000:
                suffix += " resume_1000=1"
            print(f"{task} {policy} step={step}/{steps} mse={float(mse.detach().cpu()):.8g} "
                  f"step_seconds={seconds:.5f} eta_seconds={remaining:.1f}{suffix}", flush=True)
            interval = time.perf_counter()
            last = step
        checkpoint_state = None
        if step in checkpoint_steps:
            checkpoint_state = {"pool": {k: v.detach().cpu().clone() for k, v in ema_pool.items()},
                                "flow": {k: v.detach().cpu().clone() for k, v in ema_flow.items()}}
        if resume and (step % RESUME_EVERY == 0 or step in checkpoint_steps or step == steps):
            resume_state = {"format": 1, "policy": policy, "step": step, "fingerprint": fingerprint,
                "resume_mode": resume_mode,
                "pool": {k: v.detach().cpu().clone() for k, v in pool.state_dict().items()},
                "flow": {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()},
                "ema_pool": ({k: v.clone() for k, v in checkpoint_state["pool"].items()}
                             if checkpoint_state is not None else
                             {k: v.detach().cpu().clone() for k, v in ema_pool.items()}),
                "ema_flow": ({k: v.clone() for k, v in checkpoint_state["flow"].items()}
                             if checkpoint_state is not None else
                             {k: v.detach().cpu().clone() for k, v in ema_flow.items()}),
                "optimizer": optimizer.state_dict(),
                "generator_state": plan["generator_state_after"],
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": [value.cpu() for value in torch.cuda.get_rng_state_all()],
                "loss_records": loss_records, "selected_map_count": selected_map_count,
                "sample_count": sample_count,
                "elapsed_s": elapsed_before + time.perf_counter() - started,
                "peak_gpu_bytes": max(prior_peak_gpu, int(torch.cuda.max_memory_allocated(device)))}
            temporary = resume_path.with_name(f"{resume_path.name}.tmp")
            with temporary.open("wb") as stream:
                torch.save(resume_state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, resume_path)
            dir_fd = os.open(out, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
            readback = torch.load(resume_path, map_location="cpu", weights_only=False)
            if readback.get("step") != step or readback.get("fingerprint") != fingerprint:
                raise RuntimeError(f"resume-state readback mismatch at step {step}: {resume_path}")
            print(f"{task} {policy} resume_state={step} bytes={resume_path.stat().st_size} "
                  f"sha256={_sha(resume_path)} readback=pass", flush=True)
        if checkpoint_state is not None:
            path = out / f"ema_{step}.pt"
            if path.is_file():
                existing = torch.load(path, map_location="cpu", weights_only=True)
                if set(existing) != set(checkpoint_state) or any(
                        not torch.equal(existing[key], checkpoint_state[key]) for key in checkpoint_state):
                    raise RuntimeError(f"refusing checkpoint overwrite with different state: {path}")
            else:
                _write_checkpoint_once(path, checkpoint_state)
            check = torch.load(path, map_location="cpu", weights_only=True)
            if set(check) != {"pool", "flow"}:
                raise RuntimeError(f"checkpoint readback keys {list(check)}")
            print(f"{task} {policy} checkpoint={step} bytes={path.stat().st_size} "
                  f"sha256={_sha(path)} readback=pass", flush=True)
    prefetcher.close()

    norm_path = out / "norm.npz"
    if norm_path.is_file():
        with np.load(norm_path, allow_pickle=False) as saved:
            matches = (np.array_equal(saved["wrist_mean"], wrist_mean)
                and np.array_equal(saved["wrist_std"], wrist_std)
                and np.array_equal(saved["proprio_mean"], prop_mean)
                and np.array_equal(saved["proprio_std"], prop_std))
        if not matches:
            raise RuntimeError(f"existing normalization does not match training inputs: {norm_path}")
    else:
        _write_npz(norm_path, wrist_mean=wrist_mean, wrist_std=wrist_std,
                   proprio_mean=prop_mean, proprio_std=prop_std)
    total_wall = elapsed_before + time.perf_counter() - started
    summary = {"policy": policy, "row_count": len(states), "train_rows": len(states),
        "steps": int(steps), "batch": BATCH, "condition_dim": config["condition_dim"],
        "output_dim": config["output_dim"], "loss_and_timing": loss_records,
        "wall_time_s": total_wall, "device": torch.cuda.get_device_name(0),
        "gpu_peak_allocated_bytes": max(prior_peak_gpu, int(torch.cuda.max_memory_allocated(device))),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "map_slot_sample_fraction": selected_map_count / max(1, sample_count) if policy == "final" else None,
        "checkpoint_sha256": {str(s): _sha(out / f"ema_{s}.pt") for s in checkpoint_steps},
        "resume_state": str(resume_path) if resume else None,
        "resume_mode": resume_mode, "resume_state_interval": RESUME_EVERY,
        "token_prefetch_depth": TOKEN_PREFETCH_DEPTH}
    _write_json(out / "summary.json", summary)
    _finish(out, f"train_{policy}", sources, config, outputs, summary, started)
    return summary


def cleanup(task: str) -> dict:
    import torch
    root=_task_dir(task);path=root/"tokens.npy";started=time.perf_counter()
    output=root/"cleanup_summary.json"
    eval_markers=[root/f"eval_{policy}_{step}.done.json" for policy in ("final","bc") for step in CHECKPOINTS]
    inputs=_input_paths(task)+[root/"tokens_summary.json",root/"graph/nodes.npz"]+eval_markers
    for policy in ("final","bc"):
        inputs += [root/policy/f"ema_{step}.pt" for step in CHECKPOINTS]
    config={"delete_tokens_after_all_evaluations":True,"checkpoint_readback":list(CHECKPOINTS)}
    cached=_done(root,"cleanup",inputs,config,[output])
    if cached is not None:return cached["summary"]
    if not path.is_file():raise FileNotFoundError(f"cleanup requires token cache: {path}")
    missing=[str(marker) for marker in eval_markers if not marker.is_file()]
    if missing:raise RuntimeError(f"cleanup requires all eight complete evaluation markers: {missing}")
    for policy in ("final","bc"):
        for step in CHECKPOINTS:
            ck=root/policy/f"ema_{step}.pt"
            state=torch.load(ck,map_location="cpu",weights_only=True)
            if set(state)!={"pool","flow"}:raise RuntimeError(f"invalid checkpoint readback {ck}")
    token_sha=_sha(path);bytes_before=path.stat().st_size
    path.unlink()
    summary={"task":task,"tokens_deleted":True,"bytes":bytes_before,"token_sha256_before_delete":token_sha,
        "checkpoint_readback":"pass","eval_markers":[str(x) for x in eval_markers],
        "wall_time_s":time.perf_counter()-started}
    _write_json(output,summary);_finish(root,"cleanup",inputs,config,[output],summary,started)
    return summary


def main() -> int:
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    s=sub.add_parser("serve");s.add_argument("task",choices=tuple(SOURCE));s.add_argument("operation");s.add_argument("socket")
    s.add_argument("--grid",type=int,choices=(2,7),default=2);s.add_argument("--graph-dir",type=Path)
    s.add_argument("--policy-dir",type=Path)
    for name in ("graph","labels","train_final","train_bc","cleanup"):
        q=sub.add_parser(name);q.add_argument("task",choices=tuple(SOURCE));q.add_argument("--grid",type=int,choices=(2,7),default=2);q.add_argument("--graph-dir",type=Path);q.add_argument("--rows",type=Path)
        if name.startswith("train_"):
            q.add_argument("--labels-dir",type=Path);q.add_argument("--out-dir",type=Path)
            q.add_argument("--steps",type=int,default=STEPS)
            q.add_argument("--checkpoints",type=int,nargs="+",default=list(CHECKPOINTS))
            q.add_argument("--no-resume",action="store_true")
    a=p.parse_args()
    if a.command=="serve":return serve(a.task,a.operation,a.socket,grid=a.grid,graph_dir=a.graph_dir,policy_dir=a.policy_dir)
    if a.command=="graph":graph(a.task,a.graph_dir)
    elif a.command=="labels":labels(a.task,a.graph_dir,a.rows)
    elif a.command=="train_final":train(a.task,"final",graph_dir=a.graph_dir,labels_dir=a.labels_dir,
        out_dir=a.out_dir,steps=a.steps,checkpoint_steps=tuple(a.checkpoints),resume=not a.no_resume)
    elif a.command=="train_bc":train(a.task,"bc",graph_dir=a.graph_dir,labels_dir=a.labels_dir,
        out_dir=a.out_dir,steps=a.steps,checkpoint_steps=tuple(a.checkpoints),resume=not a.no_resume)
    elif a.command=="cleanup":print(json.dumps(cleanup(a.task),sort_keys=True))
    return 0


if __name__=="__main__":raise SystemExit(main())
