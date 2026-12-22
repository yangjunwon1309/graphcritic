#!/usr/bin/env python3
"""Image-only graph search for DIRECT v2.1img-g2.

All outputs live under outputs/robomimic/v21img/graph_g2.  This module keeps
imports lazy so the stage supervisor does not load either torch or JAX.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/v21img"
G2 = OUT / "graph_g2"
SOURCE = {"sqwo": ROOT / "outputs/robomimic/square_mh/v21gf_o",
          "sqwb": ROOT / "outputs/robomimic/square_mh/v21gf_wb"}
TASKS = ("sqwo", "sqwb")
EXPECTED_ROWS = {"sqwo": 48765, "sqwb": 44676}
STATE_SHA = {
    "sqwo": "3c46f08fb96b751339d2cf1dc9b74c170b1fbbb29726254cb1bc879ac864794a",
    "sqwb": "62da227c3aa0bfc99c56720487280f2fab3adaa81230a58aec2a1c1d149634f4",
}
EMB = Path("/home/yjw/BOOST/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python")
SIM = ROOT / ".pixi/envs/bench/bin/python"
SIM_SCRIPT = ROOT / "experiments/v21img_sim.py"
LEARN_SCRIPT = ROOT / "experiments/v21img_learn.py"
BOOST_SRC = OUT / "boost_src"
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "third_party/dqc"),
                str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql"), str(BOOST_SRC)]
STEPS = 20_000
BATCH = 128
CHECKPOINTS = (2_000, 5_000, 10_000, 20_000)
LOG_EVERY = 1_000
TEMPERATURE = 0.1
LR = 3e-4
TAU_PERCENTILES = (90, 75, 50, 25)
C_PSI = (1.5, 1.0, 0.75, 0.5, 0.35, 0.25)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def save_npy(path: Path, array) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("xb") as stream:
        np.save(stream, array, allow_pickle=False)


def save_npz(path: Path, **arrays) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def task_root(task: str) -> Path:
    if task not in TASKS:
        raise ValueError(task)
    return G2 / task


def _stage(root: Path, name: str, inputs: list[Path], config: dict,
           outputs: list[Path]) -> dict | None:
    marker = root / f"{name}.done.json"
    if marker.is_file():
        saved = read_json(marker)
        hashes = {str(p): sha(p) for p in inputs}
        if saved.get("inputs_sha256") != hashes or saved.get("config") != config:
            raise RuntimeError(f"{name} input/config mismatch: {marker}")
        for path in outputs:
            if not path.is_file() or saved.get("outputs_sha256", {}).get(str(path)) != sha(path):
                raise RuntimeError(f"{name} output hash mismatch: {path}")
        print(json.dumps({"stage": name, "status": "skip_verified", "summary": saved["summary"]}), flush=True)
        return saved["summary"]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise RuntimeError(f"incomplete {name} output exists; refusing overwrite: {existing[:10]}")
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{name} inputs missing: {missing[:10]}")
    return None


def _finish(root: Path, name: str, inputs: list[Path], config: dict,
            outputs: list[Path], summary: dict, started: float) -> dict:
    value = {"stage": name, "inputs_sha256": {str(p): sha(p) for p in inputs},
             "config": config, "outputs_sha256": {str(p): sha(p) for p in outputs},
             "summary": summary, "wall_time_s": time.perf_counter() - started}
    write_json(root / f"{name}.done.json", value)
    print(json.dumps({"stage": name, "status": "complete", "marker": str(root / f"{name}.done.json"),
                      "wall_time_s": value["wall_time_s"]}, sort_keys=True), flush=True)
    return value


def _state_path(task: str) -> Path:
    return SOURCE[task] / "graph" / "states.npy"


def _source_inputs(task: str) -> list[Path]:
    source = SOURCE[task]
    graph = source / "graph"
    return [_state_path(task), source / "constants.json", source / "normalized23.npy",
            *(graph / f"{name}.npy" for name in ("actions", "offsets", "val_demo")),
            *(OUT / task / f"{name}.npy" for name in
              ("pooled_agent", "pooled_wrist", "proprio", "hand_p", "hand_R", "grip_q"))]


def _load(task: str):
    import numpy as np
    source = SOURCE[task]
    graph = source / "graph"
    state_path = _state_path(task)
    if sha(state_path) != STATE_SHA[task]:
        raise RuntimeError(f"{task} states SHA does not match the v2.1img report")
    states = np.load(state_path, mmap_mode="r", allow_pickle=False)
    actions = np.load(graph / "actions.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.asarray(np.load(graph / "offsets.npy", allow_pickle=False), dtype=np.int64)
    val_demo = np.asarray(np.load(graph / "val_demo.npy", allow_pickle=False), dtype=bool)
    normalized = np.load(source / "normalized23.npy", mmap_mode="r", allow_pickle=False)
    if states.shape != (EXPECTED_ROWS[task], 37) or actions.shape != (EXPECTED_ROWS[task], 7):
        raise RuntimeError(f"{task} source shape mismatch: {states.shape}, {actions.shape}")
    if len(offsets) != 151 or int(offsets[-1]) != len(states) or len(val_demo) != 150:
        raise RuntimeError(f"{task} trial layout mismatch")
    return states, actions, offsets, val_demo, normalized


def _rows(task: str):
    import numpy as np
    _states, _actions, offsets, _val, _norm = _load(task)
    row_trial = np.repeat(np.arange(150, dtype=np.int32), np.diff(offsets))
    row_local = np.arange(int(offsets[-1]), dtype=np.int64) - np.repeat(offsets[:-1], np.diff(offsets))
    return row_trial, row_local


def _phase_u(task: str):
    import numpy as np
    sys.path.insert(0, str(ROOT / "experiments"))
    import v21img_learn
    _states, actions, offsets, _val, _norm = _load(task)
    phase, transitions = v21img_learn._phases(actions, offsets)
    u = np.zeros(len(phase), dtype=np.float64)
    counts = []
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        local = phase[int(lo):int(hi)]
        counts.append([int(np.count_nonzero(local == p)) for p in range(3)])
        for p in range(3):
            indices = np.flatnonzero(local == p)
            if len(indices):
                u[int(lo) + indices] = p + (indices - indices[0]) / max(1, indices[-1] - indices[0])
    return phase, u, counts, transitions


def _node_layout(offsets):
    import numpy as np
    trial, local, order = [], [], []
    for tid, (lo0, hi0) in enumerate(zip(offsets[:-1], offsets[1:])):
        count = int(hi0 - lo0)
        picked = np.unique(np.r_[np.arange(0, count, 5, dtype=np.int64), count - 1])
        trial.extend([tid] * len(picked)); local.extend(picked.tolist()); order.extend(range(len(picked)))
    return (np.asarray(trial, dtype=np.int32), np.asarray(local, dtype=np.int64),
            np.asarray(order, dtype=np.int64))


def _rotation_matrix_numpy(q):
    import numpy as np
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q.T
    out = np.empty((len(q), 3, 3), dtype=np.float64)
    out[:, 0, 0] = 1 - 2 * (y*y + z*z); out[:, 0, 1] = 2 * (x*y - z*w); out[:, 0, 2] = 2 * (x*z + y*w)
    out[:, 1, 0] = 2 * (x*y + z*w); out[:, 1, 1] = 1 - 2 * (x*x + z*z); out[:, 1, 2] = 2 * (y*z - x*w)
    out[:, 2, 0] = 2 * (x*z - y*w); out[:, 2, 1] = 2 * (y*z + x*w); out[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return out


def _distance_numpy(states, re, rn, query: int, candidates):
    import numpy as np
    ids = np.asarray(candidates, dtype=np.int64)
    qa, qb = int(query), ids
    relpa = rn[qa].T @ (states[qa, :3] - states[qa, 16:19])
    relpb = np.einsum("nji,nj->ni", rn[qb], states[qb, :3] - states[qb, 16:19])
    relRa = rn[qa].T @ re[qa]
    relRb = np.einsum("nji,njk->nik", rn[qb], re[qb])
    tr_rel = np.sum(relRb * relRa[None], axis=(1, 2))
    tr_nut = np.sum(rn[qb] * rn[qa][None], axis=(1, 2))
    angle_rel = np.arccos(np.clip((tr_rel - 1.0) * 0.5, -1.0, 1.0))
    angle_nut = np.arccos(np.clip((tr_nut - 1.0) * 0.5, -1.0, 1.0))
    d_rel = np.linalg.norm(relpb - relpa[None], axis=1)
    d_nut = np.linalg.norm(states[qb, 16:19] - states[qa, 16:19], axis=1)
    d_w = np.abs((states[qb, 7] - states[qb, 8]) - (states[qa, 7] - states[qa, 8]))
    return np.sqrt((d_rel / .025)**2 + (angle_rel / math.radians(15))**2 +
                   (d_nut / .025)**2 + (angle_nut / math.radians(15))**2 + (d_w / .005)**2)


def tables(task: str) -> dict:
    import numpy as np
    import torch
    started = time.perf_counter()
    root = task_root(task) / "tables"
    root.mkdir(parents=True, exist_ok=True)
    outputs = [root / name for name in ("near_row.npy", "near_D.npy", "sameu_row.npy", "sameu_D.npy", "u.npy", "phase.npy", "summary.json")]
    inputs = _source_inputs(task)
    config = {"block_rows": 512, "trial_count": 150, "distance_scales": [0.025, 15, 0.025, 15, 0.005],
              "near_metric": "five state differences from v21img_graphcheck", "sameu": "minimum absolute u"}
    cached = _stage(root, "tables", inputs, config, outputs)
    if cached is not None:
        return cached
    verification = distance_check(task)
    if not torch.cuda.is_available():
        raise RuntimeError("pose-distance table requires CUDA")
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    states, _actions, offsets, _val, _norm = _load(task)
    phase, u, _phase_counts, _transitions = _phase_u(task)
    n = len(states)
    device = torch.device("cuda:0")
    x = torch.as_tensor(np.asarray(states, dtype=np.float64), device=device)
    def rot_t(q):
        q = q / torch.clamp(torch.linalg.vector_norm(q, dim=1, keepdim=True), min=1e-12)
        xx, yy, zz, ww = q.unbind(1)
        return torch.stack((
            1-2*(yy*yy+zz*zz), 2*(xx*yy-zz*ww), 2*(xx*zz+yy*ww),
            2*(xx*yy+zz*ww), 1-2*(xx*xx+zz*zz), 2*(yy*zz-xx*ww),
            2*(xx*zz-yy*ww), 2*(yy*zz+xx*ww), 1-2*(xx*xx+yy*yy)), dim=1).reshape(-1,3,3)
    re = rot_t(x[:, 3:7]); rn = rot_t(x[:, 19:23])
    near_row = np.lib.format.open_memmap(root / "near_row.npy", mode="w+", dtype=np.int32, shape=(n, 150))
    near_dist = np.lib.format.open_memmap(root / "near_D.npy", mode="w+", dtype=np.float32, shape=(n, 150))
    same_row = np.lib.format.open_memmap(root / "sameu_row.npy", mode="w+", dtype=np.int32, shape=(n, 150))
    same_dist = np.lib.format.open_memmap(root / "sameu_D.npy", mode="w+", dtype=np.float32, shape=(n, 150))
    u_t = torch.as_tensor(u, device=device, dtype=torch.float64)
    block_rows = int(os.environ.get("V21IMG_G2_TABLE_BLOCK", "512"))
    for lo in range(0, n, block_rows):
        hi = min(n, lo + block_rows)
        ids = torch.arange(lo, hi, device=device)
        a_re, a_rn = re[ids], rn[ids]
        query_trial = np.searchsorted(offsets, np.arange(lo, hi), side="right") - 1
        a_relp = torch.einsum("bij,bj->bi", a_rn.transpose(1,2), x[ids, :3]-x[ids, 16:19])
        a_relR = a_rn.transpose(1,2) @ a_re
        for tid in range(150):
            b0, b1 = int(offsets[tid]), int(offsets[tid + 1])
            bid = torch.arange(b0, b1, device=device)
            b_rn, b_re = rn[bid], re[bid]
            b_relp = torch.einsum("bij,bj->bi", b_rn.transpose(1,2), x[bid, :3]-x[bid, 16:19])
            b_relR = b_rn.transpose(1,2) @ b_re
            d_rel = torch.linalg.vector_norm(a_relp[:,None,:]-b_relp[None,:,:], dim=2)
            tr_rel = torch.einsum("bic,jic->bj", a_relR, b_relR)
            tr_nut = torch.einsum("bic,jic->bj", a_rn, b_rn)
            angle_rel = torch.acos(torch.clamp((tr_rel-1.0)*0.5,-1.0,1.0))
            angle_nut = torch.acos(torch.clamp((tr_nut-1.0)*0.5,-1.0,1.0))
            d_nut = torch.linalg.vector_norm(x[ids,None,16:19]-x[None,bid,16:19],dim=2)
            d_w = torch.abs((x[ids,None,7]-x[ids,None,8])-(x[None,bid,7]-x[None,bid,8]))
            distance = torch.sqrt((d_rel/.025)**2+(angle_rel/math.radians(15))**2+
                                  (d_nut/.025)**2+(angle_nut/math.radians(15))**2+(d_w/.005)**2)
            best_d, best_i = torch.min(distance, dim=1)
            u_gap = torch.abs(u_t[ids,None]-u_t[None,bid])
            same_i = torch.argmin(u_gap, dim=1)
            row_array = torch.arange(b0,b1,device=device,dtype=torch.long)
            same_d = distance[torch.arange(len(ids),device=device),same_i]
            block_near_row = row_array[best_i].cpu().numpy()
            block_near_dist = best_d.float().cpu().numpy()
            block_same_row = row_array[same_i].cpu().numpy()
            block_same_dist = same_d.float().cpu().numpy()
            self_mask = query_trial == tid
            block_near_row[self_mask] = -1; block_near_dist[self_mask] = np.inf
            block_same_row[self_mask] = -1; block_same_dist[self_mask] = np.inf
            near_row[lo:hi,tid] = block_near_row
            near_dist[lo:hi,tid] = block_near_dist
            same_row[lo:hi,tid] = block_same_row
            same_dist[lo:hi,tid] = block_same_dist
        if lo % 8192 == 0:
            print(f"{task} tables rows={hi}/{n}", flush=True)
    for arr in (near_row, near_dist, same_row, same_dist): arr.flush()
    save_npy(root / "u.npy", np.asarray(u, dtype=np.float64))
    save_npy(root / "phase.npy", np.asarray(phase, dtype=np.uint8))
    # Direct NumPy check: sampled query rows, all 150 demo columns, including each nearest row.
    re_np = _rotation_matrix_numpy(states[:,3:7]); rn_np = _rotation_matrix_numpy(states[:,19:23])
    sample = np.sort(np.random.default_rng(0).choice(n, 200, replace=False))
    max_near = max_same = 0.0
    for query in sample:
        for tid in range(150):
            b0,b1=int(offsets[tid]),int(offsets[tid+1])
            if int(np.searchsorted(offsets,query,side="right")-1)==tid:
                if near_row[query,tid] != -1 or same_row[query,tid] != -1:
                    raise RuntimeError("self-demo table slot is not -1")
                continue
            candidates=np.arange(b0,b1,dtype=np.int64)
            dd=_distance_numpy(states,re_np,rn_np,int(query),candidates)
            best=int(np.argmin(dd)); sid=int(np.argmin(np.abs(u[candidates]-u[query])))
            max_near=max(max_near,abs(float(near_dist[query,tid])-float(dd[best])))
            max_same=max(max_same,abs(float(same_dist[query,tid])-float(dd[sid])))
    if max(max_near,max_same)>1e-2:
        raise RuntimeError(f"NumPy distance check failed: near={max_near} sameu={max_same}")
    summary={"task":task,"rows":n,"table_shape":[n,150],"self_trial_row":-1,
             "self_trial_distance":"inf","numpy_check_rows":200,"near_D_max_abs":max_near,
             "sameu_D_max_abs":max_same,"phase_count_by_trial":_phase_counts,
             "transitions_by_trial":_transitions, "distance_check":verification,
             "actual_block_rows":block_rows,"peak_cuda_bytes":torch.cuda.max_memory_allocated()}
    save_json_path=root/"summary.json"
    write_json(save_json_path,summary)
    _finish(root,"tables",inputs,config,outputs,summary,started)
    return summary


def save_json_path(path: Path, value: dict) -> None:
    write_json(path, value)


def _split_demos():
    import numpy as np
    permutation = np.random.default_rng(0).permutation(150)
    return np.sort(permutation[30:]), np.sort(permutation[:30])


def _query_sets(offsets, row_trial, heldout_demos, train_demos):
    import numpy as np
    eligible = np.arange(len(row_trial), dtype=np.int64)
    # Use per-trial bounds so a +5 row can never cross a demonstration boundary.
    good = np.zeros(len(row_trial), dtype=bool)
    for lo0, hi0 in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo0), int(hi0)
        good[lo:max(lo, hi-5)] = True
    held = eligible[good[eligible] & np.isin(row_trial[eligible], heldout_demos)]
    train = eligible[good[eligible] & np.isin(row_trial[eligible], train_demos)]
    if len(held) < 2000 or len(train) < 2000:
        raise RuntimeError(f"A split has too few query rows: held={len(held)} train={len(train)}")
    q_hold = np.sort(np.random.default_rng(0).choice(held, 2000, replace=False))
    q_train = np.sort(np.random.default_rng(0).choice(train, 2000, replace=False))
    return q_hold, q_train


def _pair_good(states, u, left, right):
    import numpy as np
    left = np.asarray(left, dtype=np.int64).reshape(-1)
    right = np.asarray(right, dtype=np.int64).reshape(-1)
    d = _pair_differences(states, u, left, right)
    opened = np.asarray(states[left, 7] >= 0.02)
    good_open = (d["d_p_rel_mm"] <= 60.0) & (d["d_R_rel_deg"] <= 30.0)
    good_closed = (d["d_p_nut_mm"] <= 60.0) & (d["d_R_nut_deg"] <= 30.0)
    return np.where(opened, good_open, good_closed)


def _pair_differences(states, u, left, right):
    import numpy as np
    i, j = np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)
    re, rn = _rotation_matrix_numpy(states[:, 3:7]), _rotation_matrix_numpy(states[:, 19:23])
    relp = np.einsum('nji,nj->ni', rn, np.asarray(states[:, :3]) - np.asarray(states[:, 16:19]))
    relr = np.einsum('nji,njk->nik', rn, re)
    def angle(rot):
        return np.degrees(np.arccos(np.clip((np.sum(rot[i] * rot[j], axis=(1, 2)) - 1) / 2, -1, 1)))
    return {'d_p_rel_mm': np.linalg.norm(relp[i] - relp[j], axis=1) * 1000,
            'd_R_rel_deg': angle(relr),
            'd_p_nut_mm': np.linalg.norm(states[i, 16:19] - states[j, 16:19], axis=1) * 1000,
            'd_R_nut_deg': angle(rn),
            'd_w_mm': np.abs((states[i, 7] - states[i, 8]) - (states[j, 7] - states[j, 8])) * 1000,
            'd_u': np.abs(np.asarray(u)[i] - np.asarray(u)[j])}


def _score_embedding(task: str, feature_rows, node_global, node_trial, train_demos,
                     query_hold, query_train, states, normalized, u, grip_q) -> dict:
    import numpy as np
    from scipy.spatial.distance import cdist
    row_trial, _ = _rows(task)
    train_node_mask = np.isin(node_trial, np.asarray(train_demos, dtype=np.int64))
    candidates = np.flatnonzero(train_node_mask)
    cand_rows = np.asarray(node_global[candidates], dtype=np.int64)
    cand_trial = np.asarray(node_trial[candidates], dtype=np.int64)

    def nearest(features, queries):
        selected = np.empty((len(queries), 5), dtype=np.int64)
        candidate_features = np.asarray(features[cand_rows], dtype=np.float64)
        for lo in range(0, len(queries), 64):
            q = queries[lo:lo + 64]
            distances = cdist(features[q], candidate_features)
            allowed = (cand_trial[None] != row_trial[q, None]) & (
                np.abs(grip_q[q, None] - grip_q[cand_rows][None]) < 0.24)
            distances[~allowed] = np.inf
            if np.any(allowed.sum(axis=1) < 5):
                raise RuntimeError("A query has fewer than five eligible neighbors")
            # Stable sorting also defines the order for identical cached features.
            selected[lo:lo + len(q)] = cand_rows[np.argsort(distances, axis=1, kind="stable")[:, :5]]
        return selected

    def measure(queries, selected):
        correct = _pair_good(states, u, np.repeat(queries, 5), selected.ravel()).reshape(-1, 5)
        opened = states[queries, 7] >= .02
        return {group: float(correct[mask].mean())
                for group, mask in (("open", opened), ("closed", ~opened))}

    def one_group(queries):
        return measure(queries, nearest(feature_rows, queries))

    held_neighbors = nearest(feature_rows, query_hold)
    held_feature = measure(query_hold, held_neighbors)
    pose_path = task_root(task) / "pose_scores.json"
    if not pose_path.is_file():
        write_json(pose_path, {"heldout": measure(query_hold, nearest(normalized, query_hold)),
                               "train": measure(query_train, nearest(normalized, query_train))})
    reference = read_json(pose_path)
    pose_rate, train_pose_rate = reference["heldout"], reference["train"]
    differences = _pair_differences(states, u, query_hold, held_neighbors[:, 0])
    opened = states[query_hold, 7] >= .02
    neighbor_differences = {
        group: {name: np.percentile(values[mask], [50, 90]).tolist()
                for name, values in differences.items()}
        for group, mask in (("open", opened), ("closed", ~opened))
    }

    train_feature = one_group(query_train)
    ratio = {name: (held_feature[name] / pose_rate[name] if pose_rate[name] else None)
             for name in ("open", "closed")}
    train_ratio = {name: (train_feature[name] / train_pose_rate[name] if train_pose_rate[name] else None)
                   for name in ("open", "closed")}
    values = [v for v in ratio.values() if v is not None]
    return {"heldout_feature_correct_fraction": held_feature, "heldout_pose_correct_fraction": pose_rate,
            "heldout_ratio_over_pose": ratio, "train_feature_correct_fraction": train_feature,
            "train_pose_correct_fraction": train_pose_rate,"train_ratio_over_pose_reference": train_ratio,
            "nearest_external_differences": neighbor_differences,
            "score": min(values) if values else None,
            "heldout_query_count": len(query_hold), "train_query_count": len(query_train)}


def _pca_settings():
    return [{"grid": grid, "dim": dim, "variance_match": scale}
            for grid in (2, 7) for dim in (64, 128, 256) for scale in (False, True)]


def _setting_key(config: dict) -> str:
    if "M" in config:
        return f"g{config['grid']}_m{config['M']}_k{config['K']}_wd{config['weight_decay']}_h{'-'.join(map(str, config['hidden']))}"
    return f"g{int(config['grid'])}_d{int(config['dim'])}_vm{int(bool(config['variance_match']))}"


def _pca_rows(task: str, config: dict, fit_demos, destination: Path) -> dict:
    import numpy as np
    from sklearn.decomposition import PCA
    states, _actions, offsets, _val, normalized = _load(task)
    feature_names = _pooled_paths(task, config["grid"])
    node_trial, node_local, _order = _node_layout(offsets)
    node_global = offsets[node_trial] + node_local
    fit_mask = np.isin(node_trial, np.asarray(fit_demos, dtype=np.int64))
    fit_global = node_global[fit_mask]
    dim = int(config["dim"])
    rows_out = np.lib.format.open_memmap(destination / "psi_rows.npy", mode="w+", dtype=np.float32,
                                         shape=(len(states), dim * 2))
    nodes_out = np.empty((len(node_global), dim * 2), dtype=np.float32)
    pca_info = []
    for camera_index, path in enumerate(feature_names):
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if raw.shape[0] != len(states):
            raise RuntimeError(f"{path} row count mismatch")
        raw_fit = np.asarray(raw[fit_global], dtype=np.float32)
        mean = raw_fit.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = raw_fit.std(axis=0, dtype=np.float64).astype(np.float32)
        std[std < 1e-8] = 1.0
        pca = PCA(n_components=dim, svd_solver="randomized", random_state=0)
        pca.fit((raw_fit - mean) / std)
        raw_nodes = np.asarray(raw[node_global], dtype=np.float32)
        pn = pca.transform((raw_nodes - mean) / std).astype(np.float32)
        center = pn[fit_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
        pn -= center
        axis_scale = pn[fit_mask].std(axis=0, dtype=np.float64).astype(np.float32) if config["variance_match"] else np.ones(dim, dtype=np.float32)
        axis_scale[axis_scale < 1e-8] = 1.0
        pn /= axis_scale
        nodes_out[:, camera_index*dim:(camera_index+1)*dim] = pn
        for lo in range(0, len(states), 2048):
            hi = min(len(states), lo + 2048)
            projected = pca.transform((np.asarray(raw[lo:hi], dtype=np.float32) - mean) / std).astype(np.float32)
            projected = (projected - center) / axis_scale
            rows_out[lo:hi, camera_index*dim:(camera_index+1)*dim] = projected
        pca_info.append({"mean": mean, "std": std, "components": pca.components_.astype(np.float32),
                         "center": center, "axis_scale": axis_scale,
                         "explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float32)})
    rows_out.flush(); del rows_out
    save_npy(destination / "psi_nodes.npy", nodes_out)
    for cam, item in zip(("agentview", "wrist"), pca_info):
        save_npz(destination / f"pca_{cam}.npz", **item)
    return {"node_global": node_global, "node_trial": node_trial, "node_local": node_local,
            "fit_node_count": len(fit_global), "pca_info": pca_info,
            "normalized": normalized}


def _run_stage(*args: str) -> None:
    subprocess.run(["bash", str(ROOT / "experiments/v21img_g2_run.sh"), *map(str, args)],
                   cwd=ROOT, check=True)


def _ensure_grid(grid: int) -> None:
    if grid == 7:
        for task in TASKS:
            if not (task_root(task) / "pooled7.done.json").is_file():
                _run_stage("pooled7", task)


def psi_task(task: str, config: dict) -> dict:
    import numpy as np

    started = time.perf_counter()
    fit_demos, heldout = _split_demos()
    destination = task_root(task) / "psi" / _setting_key(config)
    outputs = [destination / name for name in
               ("psi_rows.npy", "psi_nodes.npy", "pca_agentview.npz", "pca_wrist.npz", "summary.json")]
    inputs = _source_inputs(task) + [task_root(task) / "tables/u.npy"] + list(_pooled_paths(task, config["grid"]))
    stage_config = {**config, "train_demo_ids": fit_demos.tolist(), "pca_solver": "randomized", "random_state": 0}
    cached = _stage(destination, "psi", inputs, stage_config, outputs)
    if cached is not None:
        return cached
    destination.mkdir(parents=True, exist_ok=True)
    states, _actions, offsets, _val, normalized = _load(task)
    row_trial, _ = _rows(task)
    queries, train_queries = _query_sets(offsets, row_trial, heldout, fit_demos)
    u = np.load(task_root(task) / "tables/u.npy", allow_pickle=False)
    grip = np.load(OUT / task / "grip_q.npy", mmap_mode="r", allow_pickle=False)
    metadata = _pca_rows(task, config, fit_demos, destination)
    features = np.load(destination / "psi_rows.npy", mmap_mode="r", allow_pickle=False)
    score = _score_embedding(task, features, metadata["node_global"], metadata["node_trial"],
                             fit_demos, queries, train_queries, states, normalized, u, grip)
    summary = {"task": task, "config": config, **score, "fit_node_count": metadata["fit_node_count"],
               "pca_variance_ratio_sum": [float(np.sum(x["explained_variance_ratio"]))
                                         for x in metadata["pca_info"]],
               "wall_time_s": time.perf_counter() - started}
    write_json(destination / "summary.json", summary)
    _finish(destination, "psi", inputs, stage_config, outputs, summary, started)
    return summary


def psi(bar: float) -> dict:
    records = []
    for config in _pca_settings():
        record = _pca_record(config)
        key = record["key"]
        records.append(record)
        print(f"ψ {key} score={record['score']:.6f} bar={bar:.6f}", flush=True)
        if record["score"] >= bar:
            return record
    return max(records, key=lambda r: r["score"])


def _phi_config(config: dict, baseline: bool = False) -> dict:
    if baseline:
        return {"baseline": "G1 progression-positive, four progression negatives",
                "grid": 2, "M": 0, "K": 1, "weight_decay": 0.0, "hidden": [512, 256]}
    return {"grid": int(config["grid"]), "M": int(config["M"]), "K": int(config["K"]),
            "weight_decay": float(config["weight_decay"]), "hidden": [int(x) for x in config["hidden"]]}


def _pooled_paths(task: str, grid: int):
    root = task_root(task) if grid == 7 else OUT / task
    if grid == 7:
        return root / "pooled7_agent.npy", root / "pooled7_wrist.npy"
    if grid != 2:
        raise ValueError(f"unsupported grid {grid}")
    return root / "pooled_agent.npy", root / "pooled_wrist.npy"


def _feature_chunk(agent, wrist, ids, means, stds):
    import torch
    a = (agent[ids].float() - means[0]) / stds[0]
    w = (wrist[ids].float() - means[1]) / stds[1]
    return torch.cat((a, w), dim=1)


def _model_output_rows(model, agent, wrist, means, stds, n: int, device, batch: int = 2048):
    import numpy as np
    import torch
    output = np.empty((n, 128), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for lo in range(0, n, batch):
            hi = min(n, lo + batch)
            ids = torch.arange(lo, hi, device=device)
            output[lo:hi] = model(_feature_chunk(agent, wrist, ids, means, stds)).cpu().numpy()
    return output


def _score_head(task, phi_rows, node_global, node_trial, train_demos,
                query_hold, query_train, states, normalized, u, grip):
    return _score_embedding(task, phi_rows, node_global, node_trial, train_demos,
                            query_hold, query_train, states, normalized, u, grip)


def phi(task: str, config: dict | None = None, *, baseline: bool = False,
        fit_demos=None, output_dir: Path | None = None, final: bool = False,
        final_step: int | None = None) -> dict:
    import numpy as np
    import torch
    from torch.nn import functional as F
    started = time.perf_counter()
    config = _phi_config(config or {"grid": 2, "M": 12, "K": 5, "weight_decay": 0.0, "hidden": [512,256]}, baseline)
    if fit_demos is None:
        train_demos, heldout = _split_demos()
        fit_demos = train_demos
        score_demos = train_demos
    else:
        fit_demos = np.asarray(fit_demos, dtype=np.int64)
        score_demos = fit_demos
        heldout = np.zeros(0, dtype=np.int64)
    if output_dir is None:
        key = "baseline_g1" if baseline else _setting_key(config)
        output_dir = task_root(task) / "phi" / key
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    states, actions, offsets, _val, normalized = _load(task)
    row_trial, _row_local = _rows(task)
    phase, u, phase_counts, _transitions = _phase_u(task)
    if heldout.size:
        query_hold, query_train = _query_sets(offsets, row_trial, heldout, fit_demos)
    else:
        query_hold = query_train = np.empty(0, dtype=np.int64)
    nodes_trial, nodes_local, _node_order = _node_layout(offsets)
    node_global = offsets[nodes_trial] + nodes_local
    grip = np.load(OUT / task / "grip_q.npy", mmap_mode="r", allow_pickle=False)
    table_dir = task_root(task) / "tables"
    near_row_path, near_d_path = table_dir / "near_row.npy", table_dir / "near_D.npy"
    same_row_path, same_d_path = table_dir / "sameu_row.npy", table_dir / "sameu_D.npy"
    pool_paths = _pooled_paths(task, int(config["grid"]))
    input_paths = _source_inputs(task) + [table_dir / n for n in ("u.npy", "near_row.npy", "near_D.npy", "sameu_row.npy", "sameu_D.npy")] + list(pool_paths)
    train_steps = int(final_step) if final and final_step is not None else STEPS
    if final and train_steps not in CHECKPOINTS:
        raise ValueError(f"final head step must be one of {CHECKPOINTS}: {train_steps}")
    config_record = {**config, "seed": 0, "steps": train_steps, "batch": BATCH, "temperature": TEMPERATURE,
                     "lr": LR, "fit_demo_ids": np.asarray(fit_demos).tolist(), "baseline": bool(baseline), "final_full_data": bool(final)}
    outputs = ([output_dir / "head_final.pt", output_dir / "head_config.json", output_dir / "head_norm.npz"] if final else
               [output_dir / f"checkpoint_{step}.pt" for step in CHECKPOINTS] + [output_dir / "train_log.csv", output_dir / "summary.json"])
    cached = _stage(output_dir, "phi", input_paths, config_record, outputs)
    if cached is not None:
        return cached
    if not torch.cuda.is_available():
        raise RuntimeError("phi training requires CUDA")
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    pooled_agent_path, pooled_wrist_path = pool_paths
    # Load the saved fp16 pools once onto CUDA; only selected batches become fp32.
    agent_np = np.load(pooled_agent_path, mmap_mode="r", allow_pickle=False)
    wrist_np = np.load(pooled_wrist_path, mmap_mode="r", allow_pickle=False)
    agent = torch.from_numpy(np.array(agent_np, dtype=np.float16, copy=True)).to(device=device)
    wrist = torch.from_numpy(np.array(wrist_np, dtype=np.float16, copy=True)).to(device=device)
    fit_row_mask = np.isin(row_trial, np.asarray(fit_demos, dtype=np.int64))
    norm_means, norm_stds = [], []
    for raw in (agent_np, wrist_np):
        subset = np.asarray(raw[fit_row_mask], dtype=np.float32)
        mean = subset.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = subset.std(axis=0, dtype=np.float64).astype(np.float32)
        std[std < 1e-6] = 1.0
        norm_means.append(torch.as_tensor(mean, device=device)); norm_stds.append(torch.as_tensor(std, device=device))
    eligible = np.asarray([tid for tid, counts in enumerate(phase_counts)
                           if tid in set(map(int, fit_demos)) and all(int(x) > 0 for x in counts)], dtype=np.int64)
    if len(eligible) < 2:
        raise RuntimeError("aligned head has fewer than two phase-complete training demos")
    if not baseline and int(config["M"]) > len(eligible) - 1:
        raise RuntimeError(f"M={config['M']} exceeds phase-complete trial pool {len(eligible)-1}")
    if baseline:
        from boost.perception.policy_learning.tcn_variants import _sample_aligned_batch
        rows_by_tid = {int(t): np.arange(int(offsets[t]), int(offsets[t+1]), dtype=np.int64) for t in eligible}
        rng = np.random.default_rng(0)
    else:
        near_rows = torch.from_numpy(np.asarray(np.load(near_row_path, mmap_mode="r", allow_pickle=False), dtype=np.int64)).to(device)
        near_ds = torch.from_numpy(np.asarray(np.load(near_d_path, mmap_mode="r", allow_pickle=False), dtype=np.float32)).to(device)
        same_rows = torch.from_numpy(np.asarray(np.load(same_row_path, mmap_mode="r", allow_pickle=False), dtype=np.int64)).to(device)
        same_ds = torch.from_numpy(np.asarray(np.load(same_d_path, mmap_mode="r", allow_pickle=False), dtype=np.float32)).to(device)
        u_t = torch.as_tensor(np.asarray(u, dtype=np.float32), device=device)
        eligible_t = torch.as_tensor(eligible, device=device, dtype=torch.long)
        offsets_t = torch.as_tensor(offsets, device=device, dtype=torch.long)
        gen = torch.Generator(device=device); gen.manual_seed(0)
    input_dim = int(agent.shape[1] + wrist.shape[1])
    hidden = tuple(map(int, config["hidden"]))
    model = torch.nn.Sequential(torch.nn.Linear(input_dim, hidden[0]), torch.nn.ReLU(),
                                torch.nn.Linear(hidden[0], hidden[1]), torch.nn.ReLU(),
                                torch.nn.Linear(hidden[1], 128)).to(device)
    if float(config["weight_decay"]) == 0.0:
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9,0.999), weight_decay=0.0)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9,0.999), weight_decay=float(config["weight_decay"]))
    records=[]; metrics_by_step={}
    eligible_np = np.asarray(eligible, dtype=np.int64)
    def sample_progress(demo_ids):
        lengths = offsets_t[demo_ids + 1] - offsets_t[demo_ids]
        draws = torch.rand((BATCH, 2), device=device, generator=gen)
        return offsets_t[demo_ids, None] + (draws * lengths[:, None]).long()

    metrics_device = torch.zeros(5, device=device)
    for step in range(1, train_steps + 1):
        if baseline:
            ii, jj, neg, _ = _sample_aligned_batch(rng, rows_by_tid, u, eligible_np)
            ids_np = np.concatenate((ii, jj, neg.reshape(-1)))
            ids_t = torch.as_tensor(ids_np, device=device, dtype=torch.long)
            feat = _feature_chunk(agent,wrist,ids_t,norm_means,norm_stds)
            z = model(feat)
            zi,zj=z[:BATCH],z[BATCH:2*BATCH]
            zn=z[2*BATCH:].reshape(BATCH,4,128)
            sp=-torch.sum((zi-zj)**2,dim=1); sn=-torch.sum((zi[:,None,:]-zn)**2,dim=2)
            pose_sn=sn[:,:0]
            progress_sn=sn
        else:
            tid_index=torch.randint(len(eligible), (BATCH,), device=device, generator=gen)
            anchor_tid=eligible_t[tid_index]
            lengths=offsets_t[anchor_tid+1]-offsets_t[anchor_tid]
            anchors=offsets_t[anchor_tid]+torch.floor(torch.rand((BATCH,),device=device,generator=gen)*lengths).long()
            d=near_ds[anchors][:,eligible_t].clone()
            d[torch.arange(BATCH,device=device),tid_index]=float("inf")
            k=min(int(config["K"]),len(eligible)-1)
            top=torch.topk(d,k=k,largest=False,dim=1).indices
            pick=torch.randint(k,(BATCH,),device=device,generator=gen)
            positive_tid=eligible_t[top[torch.arange(BATCH,device=device),pick]]
            positive_rows=near_rows[anchors,positive_tid]
            positive_d=near_ds[anchors,positive_tid]
            if torch.any(positive_rows < 0): raise RuntimeError("positive nearest row is missing")
            if int(config["M"]) > 0:
                keys=torch.rand((BATCH,len(eligible)),device=device,generator=gen)
                keys[torch.arange(BATCH,device=device),tid_index]=float("-inf")
                neg_idx=torch.topk(keys,k=int(config["M"]),largest=True,dim=1).indices
                neg_tid=eligible_t[neg_idx]
                pose_rows=same_rows[anchors[:,None],neg_tid]
                pose_d=same_ds[anchors[:,None],neg_tid]
                pose_valid=(pose_rows>=0)&(pose_d>=positive_d[:,None]+1.0)
            else:
                pose_rows=torch.empty((BATCH,0),device=device,dtype=torch.long)
                pose_valid=torch.empty((BATCH,0),device=device,dtype=torch.bool)
            progress_rows = torch.cat((sample_progress(anchor_tid), sample_progress(positive_tid)), dim=1)
            progress_valid = (u_t[progress_rows] - u_t[anchors, None]).abs() >= .25
            ids_t=torch.cat((anchors[:,None],positive_rows[:,None],pose_rows,progress_rows),dim=1).reshape(-1)
            feat=_feature_chunk(agent,wrist,ids_t,norm_means,norm_stds)
            z=model(feat).reshape(BATCH,2+int(config["M"])+4,128)
            zi,zj=z[:,0],z[:,1]
            sp=-torch.sum((zi-zj)**2,dim=1)
            pose_sn=-torch.sum((zi[:,None,:]-z[:,2:2+int(config["M"])])**2,dim=2)
            pose_sn=pose_sn.masked_fill(~pose_valid,float("-inf"))
            progress_z=z[:,2+int(config["M"]):]
            progress_sn=-torch.sum((zi[:,None,:]-progress_z)**2,dim=2)
            progress_sn = progress_sn.masked_fill(~progress_valid, -torch.inf)
        logits = torch.cat((sp[:, None], pose_sn, progress_sn), dim=1) / TEMPERATURE
        losses = F.cross_entropy(logits, torch.zeros(BATCH, device=device, dtype=torch.long), reduction="none")
        valid = torch.isfinite(logits[:, 1:]).any(dim=1)
        loss = losses.sum() / valid.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            progress_max = progress_sn.max(dim=1).values
            progress_valid = torch.isfinite(progress_max)
            if not baseline:
                pose_max = pose_sn.max(dim=1).values
                pose_valid = torch.isfinite(pose_max)
                metrics_device[1] += ((sp > pose_max) & pose_valid).sum()
                metrics_device[2] += pose_valid.sum()
            metrics_device[0] += loss
            metrics_device[3] += ((sp > progress_max) & progress_valid).sum()
            metrics_device[4] += progress_valid.sum()
        if step % LOG_EVERY == 0:
            loss_total, pose_wins, pose_count, progress_wins, progress_count = metrics_device.tolist()
            record = {"step": step, "loss": loss_total / LOG_EVERY,
                      "positive_beats_pose_negative_fraction": pose_wins / pose_count if pose_count else None,
                      "positive_beats_progress_negative_fraction": progress_wins / progress_count if progress_count else None}
            records.append(record)
            print(json.dumps({"task": task, "phi": _setting_key(config), **record}), flush=True)
            metrics_device.zero_()
        if step in CHECKPOINTS and (not final or step == train_steps):
            ckpt_path=output_dir/"head_final.pt" if final else output_dir/f"checkpoint_{step}.pt"
            tmp=ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.tmp")
            with tmp.open("xb") as stream:
                torch.save({"model":model.state_dict(),"config":config,"step":step},stream)
                stream.flush();os.fsync(stream.fileno())
            os.replace(tmp,ckpt_path)
            if final:
                write_json(output_dir/"head_config.json", {"input_dim": input_dim, "hidden": list(hidden),
                            "grid": int(config["grid"]), "s_star": train_steps})
                save_npz(output_dir/"head_norm.npz", mean=np.stack([x.detach().cpu().numpy() for x in norm_means]),
                         std=np.stack([x.detach().cpu().numpy() for x in norm_stds]))
            if heldout.size and not final:
                phi_rows=_model_output_rows(model,agent,wrist,norm_means,norm_stds,len(states),device)
                score=_score_head(task,phi_rows,node_global,nodes_trial,score_demos,query_hold,query_train,
                                  states,normalized,u,grip)
                from boost.perception.policy_learning.tcn_head import _effective_rank
                train_phi = phi_rows[fit_row_mask]
                score["effective_rank"] = _effective_rank(train_phi)
                score["low_std_dimensions"] = int(np.count_nonzero(train_phi.std(axis=0) < 1e-4))
                metrics_by_step[str(step)]=score
                print(json.dumps({"task":task,"phi_step":step,"score":score["score"]}),flush=True)
    best_step=(train_steps if final else max((int(step) for step in metrics_by_step),
                key=lambda step: float(metrics_by_step[str(step)]["score"] or -math.inf)) if metrics_by_step else train_steps)
    score=metrics_by_step.get(str(best_step),{})
    summary={"task":task,"config":config,"fit_demo_ids":np.asarray(fit_demos).tolist(),
             "eligible_phase_complete_demo_ids":eligible.tolist(),"metrics_by_checkpoint":metrics_by_step,
             "s_star":best_step,"score":score.get("score"),"selected_metrics":score,
             "training_log":records,"peak_cuda_bytes":torch.cuda.max_memory_allocated(),
             "wall_time_s":time.perf_counter()-started}
    if not final:
        with (output_dir/"train_log.csv").open("x",newline="",encoding="utf-8") as stream:
            names=("step","loss","positive_beats_pose_negative_fraction","positive_beats_progress_negative_fraction")
            writer=csv.DictWriter(stream,fieldnames=names);writer.writeheader();writer.writerows(records)
        write_json(output_dir/"summary.json",summary)
    _finish(output_dir,"phi",input_paths,config_record,outputs,summary,started)
    return summary


def _final_psi(task: str, config: dict, graph_dir: Path) -> dict:
    import numpy as np
    started=time.perf_counter();graph_dir=Path(graph_dir);graph_dir.mkdir(parents=True,exist_ok=True)
    inputs=_source_inputs(task)+list(_pooled_paths(task,int(config["grid"])))
    cfg={**config,"fit_demo_ids":list(range(150)),"pca_solver":"randomized","random_state":0}
    outputs=[graph_dir/name for name in ("psi_rows.npy","psi_nodes.npy","pca_agentview.npz","pca_wrist.npz","psi_summary.json")]
    cached=_stage(graph_dir,"psi_final",inputs,cfg,outputs)
    if cached is not None:return cached
    meta=_pca_rows(task,config,np.arange(150,dtype=np.int64),graph_dir)
    rows=np.load(graph_dir/"psi_rows.npy",mmap_mode="r",allow_pickle=False)
    summary={"task":task,"config":config,"row_shape":list(rows.shape),
             "node_count":len(meta["node_global"]),"fit_demo_count":150,
             "pca_variance_ratio_sum":[float(np.sum(x["explained_variance_ratio"])) for x in meta["pca_info"]]}
    write_json(graph_dir/"psi_summary.json",summary)
    _finish(graph_dir,"psi_final",inputs,cfg,outputs,summary,started)
    return summary


def _tau_quantiles(features, row_trial, row_local) -> dict:
    import numpy as np
    from scipy.spatial.distance import cdist
    from boost.perception.policy_learning.graph_train import _row_tau_kappa
    sample=np.sort(np.random.default_rng(0).choice(len(features),min(5000,len(features)),replace=False))
    d16=[]
    for lo in range(0,len(sample),128):
        ids=sample[lo:lo+128]
        d=cdist(np.asarray(features[ids],dtype=np.float32),np.asarray(features,dtype=np.float32),metric="euclidean").astype(np.float32)
        d[row_trial[ids,None]==row_trial[None,:]]=np.inf
        d16.extend(np.partition(d,15,axis=1)[:,15].astype(np.float64).tolist())
    base=_row_tau_kappa(features,row_trial,row_local)
    values={str(p):float(np.percentile(d16,p)) for p in TAU_PERCENTILES}
    if abs(values["90"]-float(base["tau_cross_trial_16th_neighbor_p90"]))>1e-5:
        raise RuntimeError(f"tau p90 does not reproduce the original function: {values['90']} vs {base}")
    return {"percentiles":values,"kappa":float(base["kappa_median_5_over_f_delta_5"]),
            "sample_count":len(sample),"distance_count":len(d16)}


def _b1_metrics(states, u, node_global, node_trial, pairs) -> dict:
    import numpy as np
    if not len(pairs):return {"cross_bridge_count":0,"correct_count":0,"correct_fraction":None}
    cross=node_trial[pairs[:,0]]!=node_trial[pairs[:,1]]
    selected=pairs[cross]
    if not len(selected):return {"cross_bridge_count":0,"correct_count":0,"correct_fraction":None}
    d=_pair_differences(states,u,node_global[selected[:,0]],node_global[selected[:,1]])
    correct=(d["d_p_rel_mm"]<=60)&(d["d_R_rel_deg"]<=30)&(d["d_p_nut_mm"]<=60)&(d["d_R_nut_deg"]<=30)
    return {"cross_bridge_count":int(len(selected)),"correct_count":int(correct.sum()),
            "correct_fraction":float(correct.mean()),
            "delta_p_rel_mm_p50_p90":np.percentile(d["d_p_rel_mm"],[50,90]).tolist(),
            "delta_R_rel_deg_p50_p90":np.percentile(d["d_R_rel_deg"],[50,90]).tolist(),
            "delta_p_nut_mm_p50_p90":np.percentile(d["d_p_nut_mm"],[50,90]).tolist(),
            "delta_R_nut_deg_p50_p90":np.percentile(d["d_R_nut_deg"],[50,90]).tolist()}


def _cost_start_ratio(cost_rows, node_trial, node_local) -> float:
    import numpy as np
    vals=[]
    for tid in np.unique(node_trial):
        own=int(np.max(node_local[node_trial==tid]))
        row=cost_rows[(cost_rows["trial_id"]==int(tid))&(cost_rows["row"]==0)]
        if len(row)!=1:raise RuntimeError(f"missing start row cost for trial {tid}")
        vals.append(float(row[0]["cost"])/max(1,own))
    return float(np.median(vals))


def _attempt_root(attempt: int) -> Path:
    return G2 / f"attempt_{attempt:02d}"


def _graph_dir(attempt: int, task: str) -> Path:
    return _attempt_root(attempt) / task / "graph"


def _selection(attempt: int) -> dict:
    return read_json(_attempt_root(attempt) / "selection.json")


def graph_fit(task: str, attempt: int) -> None:
    import numpy as np

    selection = _selection(attempt)
    destination = _graph_dir(attempt, task)
    _final_psi(task, selection["psi"]["config"], destination)
    phi(task, selection["phi"]["config"], fit_demos=np.arange(150),
        output_dir=destination, final=True, final_step=selection["phi"]["s_star"])


def _bridge_inputs(task: str, attempt: int) -> dict:
    import numpy as np
    import torch
    from v21img_learn import _phi_head
    from boost.perception.image_graph_theia_t.graph_gsr import _local_tolerances
    from boost.perception.policy_learning.graph_train import _knn

    graphdir = _graph_dir(attempt, task)
    existing = OUT / task / "graph"
    states, _actions, offsets, _val, _normalized = _load(task)
    row_trial, row_local = _rows(task)
    u = np.load(task_root(task) / "tables/u.npy", allow_pickle=False)
    with np.load(existing / "nodes.npz", allow_pickle=False) as saved:
        nodes = {name: saved[name].copy() for name in saved.files}
    node_global = offsets[nodes["trial"]] + nodes["row"]
    psi_nodes = np.load(graphdir / "psi_nodes.npy", mmap_mode="r", allow_pickle=False)
    raw_psi, d_psi = _local_tolerances(psi_nodes, _knn(psi_nodes)[0], nodes)
    config = read_json(graphdir / "head_config.json")
    device = torch.device("cuda:0")
    if not (graphdir / "phi_rows.npy").is_file():
        agent, wrist = [torch.from_numpy(np.load(p, allow_pickle=False)).to(device)
                        for p in _pooled_paths(task, config["grid"])]
        with np.load(graphdir / "head_norm.npz", allow_pickle=False) as saved:
            means = [torch.as_tensor(x, device=device) for x in saved["mean"]]
            stds = [torch.as_tensor(x, device=device) for x in saved["std"]]
        model = _phi_head(config["input_dim"], tuple(config["hidden"])).to(device)
        checkpoint = torch.load(graphdir / "head_final.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        phi_rows = _model_output_rows(model, agent, wrist, means, stds, len(states), device)
        save_npy(graphdir / "phi_rows.npy", phi_rows)
        del agent, wrist, model
        torch.cuda.empty_cache()
    phi_rows = np.load(graphdir / "phi_rows.npy", mmap_mode="r", allow_pickle=False)
    if not (graphdir / "phi_nodes.npy").is_file():
        save_npy(graphdir / "phi_nodes.npy", phi_rows[node_global])
    phi_nodes = np.load(graphdir / "phi_nodes.npy", mmap_mode="r", allow_pickle=False)
    raw_phi, d_phi = _local_tolerances(phi_nodes, _knn(phi_nodes)[0], nodes)
    arrays = {"nodes": nodes, "align_features": phi_nodes, "align_tolerance": d_phi,
              "physical_features": psi_nodes, "physical_tolerance": d_psi,
              "node_grip": nodes["right_gripper_q"]}
    return {"states": states, "offsets": offsets, "row_trial": row_trial, "row_local": row_local,
            "u": u, "graphdir": graphdir, "node_global": node_global, "arrays": arrays,
            "raw_phi": raw_phi, "raw_psi": raw_psi, "phi_rows": phi_rows}


def graph_bridges(attempt: int) -> dict:
    import numpy as np
    from scipy.sparse import save_npz as scipy_save_npz
    from boost.perception.image_graph_theia_t.graph import _cost_rows, _graph_costs
    from boost.perception.policy_learning.dual import _dual_bridges, _brute_check, _inequality_check

    started = time.perf_counter()
    root = _attempt_root(attempt)
    output = root / "bridges.json"
    if output.is_file():
        return read_json(output)
    inputs = {task: _bridge_inputs(task, attempt) for task in TASKS}
    trials = {}
    chosen = None
    for alpha in C_PSI:
        trials[str(alpha)] = {}
        selected = {}
        for task, data in inputs.items():
            arrays = data["arrays"]
            nodes = arrays["nodes"]
            trial, local = nodes["trial"], nodes["row"]
            pairs, _rho, rejection, limiting, workers, _eligible = _dual_bridges(arrays, alpha)
            brute = _brute_check(arrays, pairs, alpha)
            inequalities = _inequality_check(arrays, pairs, alpha)
            if not brute["exact_match"] or not inequalities:
                raise RuntimeError(f"{task} cψ={alpha}: bridge hard check failed {brute}, {inequalities}")
            reverse, node_cost, _goals = _graph_costs({"node_trial": trial, "node_row": local}, pairs)
            costs, candidate_trial, candidate_row, stats = _cost_rows(
                {"row_trial": data["row_trial"], "row_ids": data["row_local"], "node_trial": trial,
                 "node_row": local, "trial_names": nodes["trial_names"], "trial_sizes": np.diff(data["offsets"])},
                node_cost)
            b1 = _b1_metrics(data["states"], data["u"], data["node_global"], trial, pairs)
            b2 = _cost_start_ratio(costs, trial, local)
            passed = (b1["cross_bridge_count"] >= 100 and b1["correct_fraction"] >= .90 and b2 >= .70)
            metrics = {"B1": b1, "B2": b2, "passed": bool(passed), "bridge_count": len(pairs),
                       "first_rejection_counts": rejection.tolist(), "rho_limiting_counts": limiting.tolist(),
                       "workers": workers, "brute": brute, "inequality_check": inequalities, "cost_stats": stats}
            trials[str(alpha)][task] = metrics
            print(json.dumps({"task": task, "c_psi": alpha, "B1": b1, "B2": b2, "passed": passed}), flush=True)
            selected[task] = (reverse, node_cost, costs, candidate_trial, candidate_row)
        if all(m["passed"] for m in trials[str(alpha)].values()):
            chosen = alpha
            break

    if chosen is not None:
        for task, data in inputs.items():
            graphdir = data["graphdir"]
            reverse, node_cost, costs, candidate_trial, candidate_row = selected[task]
            for name, value in (("D_raw_phi.npy", data["raw_phi"]), ("D_raw_psi.npy", data["raw_psi"]),
                                ("D_phi.npy", data["arrays"]["align_tolerance"]),
                                ("D_psi.npy", data["arrays"]["physical_tolerance"]),
                                ("node_cost.npy", node_cost), ("cost_rows.npy", costs)):
                if not (graphdir / name).is_file():
                    save_npy(graphdir / name, value)
            if not (graphdir / "edges_csr.npz").is_file():
                scipy_save_npz(graphdir / "edges_csr.npz", reverse)
            if not (graphdir / "candidates.npz").is_file():
                save_npz(graphdir / "candidates.npz", trial=candidate_trial, row=candidate_row)
            existing = OUT / task / "graph"
            for name in ("nodes.npz", "z_stats.npz", "node_z.npy", "node_z_valid.npy",
                         "zhat.npy", "mprev.npy", "phase.npy"):
                link = graphdir / name
                if not link.exists():
                    link.symlink_to(existing / name)
            rows_path = graphdir.parent / "b3_rows.npy"
            if not rows_path.is_file():
                save_npy(rows_path, _check_queries(data["offsets"]))
    summary = {"chosen_c_psi": chosen, "c_psi_candidates": trials,
               "wall_time_s": time.perf_counter() - started}
    write_json(output, summary)
    return summary


def graph_tau(task: str, attempt: int) -> dict:
    import numpy as np

    graphdir = _graph_dir(attempt, task)
    output = graphdir / "tau_quantiles.json"
    if output.is_file():
        return read_json(output)
    row_trial, row_local = _rows(task)
    features = np.load(graphdir / "phi_rows.npy", mmap_mode="r", allow_pickle=False)
    record = _tau_quantiles(features, row_trial, row_local)
    write_json(output, record)
    return record


def _tau_graph(task: str, attempt: int, percentile: int) -> Path:
    import numpy as np

    graphdir = _graph_dir(attempt, task)
    tau_graph = graphdir.parent / f"p{percentile}" / "graph"
    tau_graph.mkdir(parents=True, exist_ok=True)
    for name in ("nodes.npz", "phi_rows.npy", "phi_nodes.npy", "node_cost.npy", "node_z.npy",
                 "node_z_valid.npy", "z_stats.npz", "zhat.npy", "mprev.npy"):
        link = tau_graph / name
        if not link.exists():
            link.symlink_to(graphdir / name)
    _write_tau(task, graphdir, tau_graph, percentile)
    return tau_graph


def _write_tau(task: str, source: Path, destination: Path, percentile: int) -> None:
    import numpy as np

    path = destination / "tau_kappa.npz"
    if path.is_file():
        return
    quantiles = read_json(source / "tau_quantiles.json")
    with np.load(OUT / task / "graph/tau_kappa.npz", allow_pickle=False) as old:
        save_npz(path, tau=np.asarray(quantiles["percentiles"][str(percentile)]),
                 kappa=np.asarray(quantiles["kappa"]), kappa_z=old["kappa_z"])


def labels(task: str, graphdir: Path, rows: Path | None = None) -> None:
    args = ["--rows", str(rows)] if rows is not None else []
    _run_stage("label-rows", task, "--graph-dir", str(graphdir), *args)
    _run_stage("goal-rows", task, "--graph-dir", str(graphdir), *args)


def _goal_metrics(task: str, graphdir: Path) -> dict:
    import numpy as np

    weights = np.load(graphdir.parent / "labels_subset/weights.npy", mmap_mode="r", allow_pickle=False)
    goals = np.load(graphdir.parent / "goals_subset/goals.npy", mmap_mode="r", allow_pickle=False)
    constants = read_json(SOURCE[task] / "constants.json")
    best = goals[np.arange(len(weights)), weights.argmax(axis=1)].astype(np.float64)
    raw = best * np.asarray(constants["sigma_z"]) + np.asarray(constants["mu_z"])
    movement = np.percentile(np.linalg.norm(raw[:, :3], axis=1) * 1000, [50, 90]).tolist()
    rotation = np.percentile(np.degrees(np.linalg.norm(raw[:, 3:6], axis=1)), [50, 90]).tolist()
    return {"movement_mm_p50_p90": movement, "rotation_deg_p50_p90": rotation,
            "passed": movement[0] <= 30 and movement[1] <= 80 and rotation[0] <= 10 and rotation[1] <= 40}


def graph(attempt: int) -> dict:
    root = _attempt_root(attempt)
    output = root / "summary.json"
    if output.is_file():
        return read_json(output)
    for task in TASKS:
        destination = _graph_dir(attempt, task)
        if not (destination / "phi.done.json").is_file() or not (destination / "psi_final.done.json").is_file():
            _run_stage("graph-fit", task, "--attempt", str(attempt))
    if not (root / "bridges.json").is_file():
        _run_stage("graph-bridges", "--attempt", str(attempt))
    bridges = read_json(root / "bridges.json")
    summary = {"attempt": attempt, **bridges, "tau_candidates": {}, "chosen_tau_percentile": None,
               "passed": False}
    if bridges["chosen_c_psi"] is not None:
        for task in TASKS:
            if not (_graph_dir(attempt, task) / "tau_quantiles.json").is_file():
                _run_stage("graph-tau", task, "--attempt", str(attempt))
        for percentile in TAU_PERCENTILES:
            results = {}
            for task in TASKS:
                view = _tau_graph(task, attempt, percentile)
                labels(task, view, _graph_dir(attempt, task).parent / "b3_rows.npy")
                results[task] = _goal_metrics(task, view)
                results[task]["tau"] = read_json(_graph_dir(attempt, task) / "tau_quantiles.json")[
                    "percentiles"][str(percentile)]
                print(json.dumps({"task": task, "B3_percentile": percentile, **results[task]}), flush=True)
            summary["tau_candidates"][str(percentile)] = results
            if all(m["passed"] for m in results.values()):
                summary["chosen_tau_percentile"] = percentile
                for task in TASKS:
                    graphdir = _graph_dir(attempt, task)
                    _write_tau(task, graphdir, graphdir, percentile)
                    labels(task, graphdir)
                summary["passed"] = True
                break
    write_json(output, summary)
    _append(G2 / "progress.md", f"- B attempt={attempt} cψ={summary['chosen_c_psi']} "
            f"τ percentile={summary['chosen_tau_percentile']} pass={summary['passed']}")
    return summary


def distance_check(task: str) -> dict:
    import numpy as np
    from scipy.spatial import cKDTree

    states, _actions, offsets, _val, _norm = _load(task)
    root = OUT / task / "graph"
    with np.load(root / "nodes.npz", allow_pickle=False) as nodes:
        node_trial = nodes["trial"]
        node_rows = offsets[node_trial] + nodes["row"]
    features = np.load(root / "phi_rows.npy", mmap_mode="r", allow_pickle=False)
    node_features = np.load(root / "phi_nodes.npy", mmap_mode="r", allow_pickle=False)
    queries = _check_queries(offsets)
    trials = np.searchsorted(offsets, queries, side="right") - 1
    k = int(np.bincount(node_trial).max()) + 1
    _, candidates = cKDTree(node_features).query(features[queries], k=k, workers=1)
    external = node_trial[candidates] != trials[:, None]
    if not np.all(external.any(axis=1)):
        raise RuntimeError(f"{task}: no external neighbor for a check query")
    neighbors = node_rows[candidates[np.arange(len(queries)), external.argmax(axis=1)]]
    _phase, u, _counts, _transitions = _phase_u(task)
    differences = _pair_differences(states, u, queries, neighbors)
    median = float(np.median(differences["d_R_rel_deg"][states[queries, 7] >= 0.02]))
    expected = {"sqwo": 68.04, "sqwb": 71.76}[task]
    result = {"task": task, "open_relative_rotation_deg_p50": median,
              "expected_deg": expected, "absolute_difference_deg": abs(median - expected)}
    print(json.dumps(result), flush=True)
    if not result["absolute_difference_deg"] <= 0.1:
        raise RuntimeError(f"{task}: distance formula check failed: {result}")
    return result


def _check_queries(offsets):
    import numpy as np

    eligible = np.concatenate([np.arange(lo, hi - 5) for lo, hi in zip(offsets[:-1], offsets[1:])])
    return np.random.default_rng(0).choice(eligible, size=2000, replace=False)


INITIAL_PHI = {"grid": 2, "M": 12, "K": 5, "weight_decay": 0.0, "hidden": [512, 256]}


def _append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def phi_score(config: dict, baseline: bool) -> dict:
    key = "baseline_g1" if baseline else _setting_key(config)
    journal = G2 / "search.jsonl"
    if journal.is_file():
        for line in journal.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["key"] == key:
                return record
    results = {task: read_json(task_root(task) / "phi" / key / "summary.json") for task in TASKS}
    scores = {step: min(results[task]["metrics_by_checkpoint"][str(step)]["score"] for task in TASKS)
              for step in CHECKPOINTS}
    best = max(CHECKPOINTS, key=scores.__getitem__)
    record = {"key": key, "config": config, "s_star": best, "score": scores[best],
              "step_scores": scores,
              "metrics": {task: results[task]["metrics_by_checkpoint"][str(best)] for task in TASKS},
              "wall_time_s": sum(result["wall_time_s"] for result in results.values())}
    _append(journal, json.dumps(record, sort_keys=True, allow_nan=False))
    _append(G2 / "progress.md", f"- φ {key} score={scores[best]:.6f} s*={best} " +
            json.dumps(record["metrics"], sort_keys=True))
    print(json.dumps(record, sort_keys=True), flush=True)
    return record


PHI_AXES = (("grid", (2, 7)), ("M", (12, 28, 60)), ("K", (5, 1, 10)),
            ("weight_decay", (0.0, .01, .1)), ("hidden", ([512, 256], [1024, 512])))


def _phi_history() -> dict:
    path = G2 / "search.jsonl"
    if not path.is_file():
        return {}
    records = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    return {record["key"]: record for record in records}


def _ensure_phi(config: dict, records: dict) -> dict:
    key = _setting_key(config)
    if key not in records:
        _ensure_grid(config["grid"])
        for task in TASKS:
            destination = task_root(task) / "phi" / key
            if not (destination / "phi.done.json").is_file():
                _run_stage("phi", task, "--config", json.dumps(config))
        _run_stage("phi-score", "--config", json.dumps(config))
        records.update(_phi_history())
    return records[key]


def search(bar: float, current: dict) -> tuple[dict, dict]:
    records = _phi_history()
    incumbent = _ensure_phi(current, records)
    eligible = [r for r in records.values() if r["key"] != "baseline_g1" and r["score"] >= bar]
    if eligible:
        return max(eligible, key=lambda r: r["score"]), current
    while True:
        changed = False
        for name, values in PHI_AXES:
            options = [_ensure_phi({**current, name: value}, records)
                       for value in values if value != current[name]]
            best = max(options, key=lambda r: r["score"])
            if best["score"] >= bar:
                return best, best["config"]
            if best["score"] >= incumbent["score"] + .01:
                incumbent = best
                current = best["config"]
                changed = True
        if not changed:
            best = max((r for r in records.values() if r["key"] != "baseline_g1"),
                       key=lambda r: r["score"])
            return best, current


def teacher(attempt: int) -> dict:
    root = _attempt_root(attempt)
    path = root / "teacher.json"
    if path.is_file():
        return read_json(path)
    selection = _selection(attempt)
    results = {}
    for task, minimum in (("sqwo", 21), ("sqwb", 29)):
        graphdir = _graph_dir(attempt, task)
        directory = graphdir.parent / "eval_teacher"
        if not (directory / "eval_teacher.done.json").is_file():
            _run_stage("eval-teacher", task, "--graph-dir", str(graphdir),
                       "--grid", str(selection["phi"]["config"]["grid"]))
        results[task] = read_json(directory / "summary.json")
        _append(G2 / "progress.md", f"- C attempt={attempt} task={task} "
                f"success={results[task]['successes']}/50 minimum={minimum}")
        if results[task]["successes"] < minimum:
            break
    complete = {"results": results, "passed": len(results) == 2 and results["sqwb"]["successes"] >= 29}
    write_json(path, complete)
    return complete


C_PHI = (1.0, .75, .5, .35, .25)


def _sweep_root(config: dict) -> Path:
    return G2 / "sweep" / _setting_key(config)


def _reuse_files(source: Path, destination: Path, names: tuple[str, ...]) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
        link = destination / name
        if not link.exists():
            link.symlink_to(source / name)


FIXED_PHI_FILES = ("head_final.pt", "head_config.json", "head_norm.npz", "phi_rows.npy", "phi_nodes.npy")
PSI_FILES = ("psi_rows.npy", "psi_nodes.npy", "pca_agentview.npz", "pca_wrist.npz")
MOTION_FILES = ("nodes.npz", "node_z.npy", "node_z_valid.npy", "z_stats.npz", "zhat.npy", "mprev.npy", "phase.npy")


def sweep_base(task: str, config: dict) -> None:
    import numpy as np
    from boost.perception.policy_learning.dual import _dual_bridges, _brute_check, _inequality_check
    from boost.perception.image_graph_theia_t.graph_gsr import _local_tolerances
    from boost.perception.policy_learning.graph_train import _knn

    root = _sweep_root(config) / task
    graphdir = root / "features"
    inputs = [graphdir / name for name in FIXED_PHI_FILES + PSI_FILES] + [
        OUT / task / "graph/nodes.npz", task_root(task) / "tables/u.npy"]
    output = root / "base_pairs.npz"
    if _stage(root, "base", inputs, config, [output]) is not None:
        return

    started = time.perf_counter()
    states, _, offsets, _, _ = _load(task)
    with np.load(OUT / task / "graph/nodes.npz", allow_pickle=False) as source:
        nodes = {key: source[key].copy() for key in source.files}
    phi = np.load(graphdir / "phi_nodes.npy", mmap_mode="r", allow_pickle=False)
    psi = np.load(graphdir / "psi_nodes.npy", mmap_mode="r", allow_pickle=False)
    fixed = G2 / "sweep" / task / "phi_tolerance.npz"
    if not fixed.is_file():
        raw_phi, tol_phi = _local_tolerances(phi, _knn(phi)[0], nodes)
        save_npz(fixed, raw=raw_phi, smooth=tol_phi)
    with np.load(fixed, allow_pickle=False) as values:
        raw_phi, tol_phi = values["raw"], values["smooth"]
    raw_psi, tol_psi = _local_tolerances(psi, _knn(psi)[0], nodes)
    arrays = {"nodes": nodes, "node_grip": nodes["right_gripper_q"],
              "align_features": phi, "physical_features": psi,
              "align_tolerance": tol_phi, "physical_tolerance": tol_psi}
    pairs, _, _, _, workers, _ = _dual_bridges(arrays, 1.5)
    brute = _brute_check(arrays, pairs, 1.5)
    if not brute["exact_match"] or not _inequality_check(arrays, pairs, 1.5):
        raise RuntimeError(f"{task}: invalid base bridge set: {brute}")
    i, j = pairs.T
    # Evaluate each distance ratio once at the same precision as the inequality check.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_phi = (np.linalg.norm(phi[i] - phi[j], axis=1).astype(np.float64)
                     / np.minimum(tol_phi[i], tol_phi[j]))
        ratio_psi = (np.linalg.norm(psi[i] - psi[j], axis=1).astype(np.float64)
                     / np.minimum(tol_psi[i], tol_psi[j]))
    cross = nodes["trial"][i] != nodes["trial"][j]
    u = np.load(task_root(task) / "tables/u.npy", allow_pickle=False)
    global_nodes = offsets[nodes["trial"]] + nodes["row"]
    differences = _pair_differences(states, u, global_nodes[i], global_nodes[j])
    correct = ((differences["d_p_rel_mm"] <= 60) & (differences["d_R_rel_deg"] <= 30)
               & (differences["d_p_nut_mm"] <= 60) & (differences["d_R_nut_deg"] <= 30))
    save_npz(output, pairs=pairs, ratio_phi=ratio_phi, ratio_psi=ratio_psi, cross=cross, correct=correct,
             D_phi=tol_phi, D_psi=tol_psi, D_raw_phi=raw_phi, D_raw_psi=raw_psi)
    _finish(root, "base", inputs, config, [output],
            {"task": task, "bridge_count": len(pairs), "workers": workers, "brute": brute}, started)


def _filtered_pairs(base, c_phi: float, c_psi: float):
    return (base["ratio_phi"] < c_phi) & (base["ratio_psi"] < c_psi)


def _sweep_graph(task: str, config: dict, c_phi: float, c_psi: float, base: dict):
    import numpy as np
    from boost.perception.image_graph_theia_t.graph import _cost_rows, _graph_costs
    from boost.perception.policy_learning.dual import _brute_check, _inequality_check

    _, _, offsets, _, _ = _load(task)
    row_trial, row_local = _rows(task)
    with np.load(OUT / task / "graph/nodes.npz", allow_pickle=False) as source:
        nodes = {key: source[key].copy() for key in source.files}
    graphdir = _sweep_root(config) / task / "features"
    mask = _filtered_pairs(base, c_phi, c_psi)
    pairs = base["pairs"][mask]
    arrays = {"nodes": nodes, "node_grip": nodes["right_gripper_q"],
              "align_features": np.load(graphdir / "phi_nodes.npy", mmap_mode="r", allow_pickle=False),
              "physical_features": np.load(graphdir / "psi_nodes.npy", mmap_mode="r", allow_pickle=False),
              "align_tolerance": base["D_phi"] * c_phi,
              "physical_tolerance": base["D_psi"]}
    brute = _brute_check(arrays, pairs, c_psi)
    if not brute["exact_match"] or not _inequality_check(arrays, pairs, c_psi):
        raise RuntimeError(f"{task}: filtered bridge check failed cφ={c_phi} cψ={c_psi}: {brute}")
    trial, local = nodes["trial"], nodes["row"]
    edge_csr, node_cost, _ = _graph_costs({"node_trial": trial, "node_row": local}, pairs)
    costs, candidate_trial, candidate_row, cost_stats = _cost_rows(
        {"node_trial": trial, "node_row": local, "row_trial": row_trial, "row_ids": row_local,
         "trial_names": nodes["trial_names"], "trial_sizes": np.diff(offsets)}, node_cost)
    cross = mask & base["cross"]
    count = int(cross.sum())
    correct_count = int((cross & base["correct"]).sum())
    b1 = correct_count / count if count else None
    b2 = cost_stats["C_start_over_trial_length_median"]
    passed = count >= 100 and b1 >= .90 and b2 >= .70
    metrics = {"cross_count": count, "same_count": int(mask.sum()) - count,
               "correct_count": correct_count, "B1": b1, "B2": b2, "passed": passed,
               "brute_check": brute, "all_costs_finite": cost_stats["all_costs_finite"],
               "all_costs_le_own": cost_stats["all_costs_le_own"]}
    return metrics, (edge_csr, node_cost, costs, candidate_trial, candidate_row)


def sweep_task(task: str, config: dict) -> None:
    import numpy as np

    root = _sweep_root(config) / task
    output = root / "scores.json"
    if output.is_file():
        return
    source = root / "base_pairs.npz"
    with np.load(source, allow_pickle=False) as saved:
        base = {name: saved[name] for name in saved.files}
    results = []
    for c_phi in C_PHI:
        for c_psi in C_PSI:
            metrics, _graph = _sweep_graph(task, config, c_phi, c_psi, base)
            results.append({"c_phi": c_phi, "c_psi": c_psi, **metrics})
            print(json.dumps({"task": task, **results[-1]}), flush=True)
    write_json(output, {"task": task, "results": results})


def sweep_materialize(task: str, attempt: int) -> None:
    import numpy as np
    from scipy.sparse import save_npz as scipy_save_npz

    selection = _selection(attempt)
    config = selection["psi"]["config"]
    root = _sweep_root(config) / task
    graphdir = _graph_dir(attempt, task)
    _reuse_files(root / "features", graphdir, FIXED_PHI_FILES + PSI_FILES)
    _reuse_files(OUT / task / "graph", graphdir, MOTION_FILES)
    with np.load(root / "base_pairs.npz", allow_pickle=False) as saved:
        base = {name: saved[name] for name in saved.files}
    metrics, outputs = _sweep_graph(task, config, selection["c_phi"], selection["c_psi"], base)
    if not metrics["passed"]:
        raise RuntimeError(f"{task}: selected sweep graph fails B1 or B2")
    csr, node_cost, costs, candidate_trial, candidate_row = outputs
    for name, array in (("node_cost.npy", node_cost), ("cost_rows.npy", costs),
                        *( (f"{name}.npy", base[name]) for name in ("D_phi", "D_psi", "D_raw_phi", "D_raw_psi") )):
        if not (graphdir / name).is_file():
            save_npy(graphdir / name, array)
    if not (graphdir / "edges_csr.npz").is_file():
        scipy_save_npz(graphdir / "edges_csr.npz", csr)
    if not (graphdir / "candidates.npz").is_file():
        save_npz(graphdir / "candidates.npz", trial=candidate_trial, row=candidate_row)
    query_path = graphdir.parent / "b3_rows.npy"
    if not query_path.is_file():
        _, _, offsets, _, _ = _load(task)
        save_npy(query_path, _check_queries(offsets))
    # τ and κ depend only on the fixed φ rows. Reuse the first completed computation.
    for earlier in range(2, attempt):
        source = _graph_dir(earlier, task)
        if ((source / "tau_quantiles.json").is_file()
                and (source / "phi_rows.npy").resolve() == (graphdir / "phi_rows.npy").resolve()):
            target = graphdir / "tau_quantiles.json"
            if not target.exists():
                target.symlink_to(source / "tau_quantiles.json")
            break
    graph_tau(task, attempt)
    write_json(graphdir / "sweep_graph.done.json", metrics)


def _b3_sweep(attempt: int) -> dict:
    root = _attempt_root(attempt)
    path = root / "summary.json"
    if path.is_file():
        return read_json(path)
    for task in TASKS:
        if not (_graph_dir(attempt, task) / "sweep_graph.done.json").is_file():
            _run_stage("sweep-materialize", task, "--attempt", str(attempt))
    selection = _selection(attempt)
    results = {}
    chosen = None
    for percentile in TAU_PERCENTILES:
        results[str(percentile)] = {}
        for task in TASKS:
            graphdir = _graph_dir(attempt, task)
            view = _tau_graph(task, attempt, percentile)
            labels(task, view, graphdir.parent / "b3_rows.npy")
            metrics = _goal_metrics(task, view)
            metrics["tau"] = read_json(graphdir / "tau_quantiles.json")["percentiles"][str(percentile)]
            results[str(percentile)][task] = metrics
            print(json.dumps({"task": task, "B3_percentile": percentile, **metrics}), flush=True)
        if all(m["passed"] for m in results[str(percentile)].values()):
            chosen = percentile
            for task in TASKS:
                graphdir = _graph_dir(attempt, task)
                _write_tau(task, graphdir, graphdir, chosen)
                labels(task, graphdir)
            break
    record = {"attempt": attempt, "chosen_tau_percentile": chosen, "tau_candidates": results,
              "chosen_c_phi": selection["c_phi"], "chosen_c_psi": selection["c_psi"],
              "passed": chosen is not None}
    write_json(path, record)
    _append(G2 / "progress.md", f"- B3 attempt={attempt} τ percentile={chosen} pass={record['passed']}")
    return record


def _sweep_table(config: dict, rows: list[dict]) -> list[str]:
    lines = ["", f"### ψ {_setting_key(config)}", "",
             "| cφ | cψ | sqwo 시연 간 | sqwo B1 | sqwo B2 | sqwb 시연 간 | sqwb B1 | sqwb B2 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        parts = [str(row["c_phi"]), str(row["c_psi"])]
        for task in TASKS:
            value = row[task]
            parts += [str(value["cross_count"]), f"{value['B1']:.6f}" if value["B1"] is not None else "—",
                      f"{value['B2']:.6f}"]
        lines.append("| " + " | ".join(parts) + " |")
    return lines


def _sweep_for_pca(pca: dict) -> list[dict]:
    config = pca["config"]
    key = pca["key"]
    root = _sweep_root(config)
    complete = root / "summary.json"
    if complete.is_file():
        return read_json(complete)["results"]
    for task in TASKS:
        dest = root / task / "features"
        _reuse_files(_graph_dir(1, task), dest, FIXED_PHI_FILES)
        if key == "g2_d64_vm0":
            _reuse_files(_graph_dir(1, task), dest, PSI_FILES)
        elif not (dest / "psi_final.done.json").is_file():
            _run_stage("sweep-psi-fit", task, "--config", json.dumps(config))
        if not (root / task / "base.done.json").is_file():
            _run_stage("sweep-base", task, "--config", json.dumps(config))
        if not (root / task / "scores.json").is_file():
            _run_stage("sweep-task", task, "--config", json.dumps(config))
    per_task = {task: read_json(root / task / "scores.json")["results"] for task in TASKS}
    results = [{"c_phi": a["c_phi"], "c_psi": a["c_psi"], "sqwo": a, "sqwb": b,
                "cross_min": min(a["cross_count"], b["cross_count"]),
                "passed": a["passed"] and b["passed"]}
               for a, b in zip(per_task["sqwo"], per_task["sqwb"], strict=True)]
    _append(G2 / "progress.md", "\n".join(_sweep_table(config, results)))
    write_json(complete, {"config": config, "results": results})
    return results


def _pca_record(config: dict) -> dict:
    _ensure_grid(config["grid"])
    key = _setting_key(config)
    metrics = {}
    for task in TASKS:
        destination = task_root(task) / "psi" / key
        if not (destination / "psi.done.json").is_file():
            _run_stage("psi-task", task, "--config", json.dumps(config))
        metrics[task] = read_json(destination / "summary.json")
    return {"key": key, "config": config, "score": min(m["score"] for m in metrics.values()), "metrics": metrics}


def run_all() -> dict:
    gate_path = G2 / "gate.json"
    if gate_path.is_file():
        return read_json(gate_path)
    fixed = _selection(1)["phi"]
    if fixed["key"] != _setting_key(INITIAL_PHI) or round(fixed["score"], 6) != 1.022279:
        raise RuntimeError("existing 150-demo head does not match the fixed φ selection")
    attempt = 2
    c_attempts = 0
    previous_c_cross = None
    eligible_psi = []
    published_attempt = None
    passed = False
    for config in _pca_settings():
        pca = _pca_record(config)
        print(f"ψ {pca['key']} score={pca['score']:.6f} bar=0.800000", flush=True)
        if pca["score"] < .8:
            continue
        eligible_psi.append(pca["key"])
        results = _sweep_for_pca(pca)
        eligible = [row for row in results if row["passed"]]
        remaining = sorted((row for row in eligible if previous_c_cross is None
                            or 2 * row["cross_min"] <= previous_c_cross),
                           key=lambda row: row["cross_min"], reverse=True)
        if eligible and not remaining:
            _append(G2 / "progress.md", f"- C 제외 ψ={pca['key']} "
                    f"최소 브릿지={min(row['cross_min'] for row in eligible)} "
                    f"상한={previous_c_cross // 2}")
        while remaining and c_attempts < 4:
            candidate = remaining[0]
            while (_attempt_root(attempt) / "superseded.json").is_file():
                attempt += 1
            print(json.dumps({"psi": pca["key"], "attempt": attempt, "selection": candidate}), flush=True)
            root = _attempt_root(attempt)
            selection = {"phi": fixed, "psi": pca, "bar": .8, "c_phi": candidate["c_phi"],
                         "c_psi": candidate["c_psi"], "cross_min": candidate["cross_min"]}
            if not (root / "selection.json").is_file():
                write_json(root / "selection.json", selection)
            elif _selection(attempt) != selection:
                raise RuntimeError(f"attempt {attempt} selection differs on resume")
            passed_b3 = _b3_sweep(attempt)["passed"]
            attempt += 1
            if not passed_b3:
                break
            published_attempt = attempt - 1
            c_attempts += 1
            passed = teacher(published_attempt)["passed"]
            previous_c_cross = candidate["cross_min"]
            if passed:
                break
            remaining = [row for row in remaining[1:] if row["cross_min"] * 2 <= candidate["cross_min"]]
        if passed or c_attempts >= 4:
            break

    if published_attempt is not None:
        for task in TASKS:
            for name in ("graph", "labels", "goals", "eval_teacher"):
                source = _graph_dir(published_attempt, task).parent / name
                dest = task_root(task) / name
                if source.is_dir() and not dest.exists():
                    dest.symlink_to(source, target_is_directory=True)
    reason = "passed" if passed else "C_attempt_limit" if c_attempts == 4 else "psi_exhausted"
    gate = {"passed": passed, "reason": reason, "fixed_phi": fixed["key"], "fixed_s_star": fixed["s_star"],
            "eligible_psi": eligible_psi, "attempts": attempt - 1, "C_attempts": c_attempts,
            "published_attempt": published_attempt,
            "superseded_attempts": [int(path.parent.name.split("_")[1])
                                    for path in sorted(G2.glob("attempt_*/superseded.json"))]}
    write_json(gate_path, gate)
    _append(G2 / "progress.md", f"- Gate {json.dumps(gate, sort_keys=True)}")
    return gate


def _format_value(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, (list, tuple)):
        return " / ".join(_format_value(item) for item in value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _report_table(columns: tuple[str, ...], rows) -> list[str]:
    return ["", "| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|",
            *("| " + " | ".join(map(_format_value, row)) + " |" for row in rows), ""]


def _labels_summary(path: Path) -> tuple:
    value = read_json(path)
    fallback = (value["fallback_grip_count"] + value["fallback_nearest_count"]) / value["row_count"]
    return value["candidate_count_p50_p90"], fallback, value["map_slot_fraction"], value["other_weight_mass_mean"]


def _old_image_subset(task: str, query) -> tuple:
    import numpy as np

    root = OUT / task
    _states, _actions, offsets, _val, _normalized = _load(task)
    with np.load(root / "graph/nodes.npz", allow_pickle=False) as nodes:
        node_trial = nodes["trial"]
        node_row = nodes["row"]
        node_grip = nodes["right_gripper_q"]
    with np.load(root / "graph/tau_kappa.npz", allow_pickle=False) as constants:
        tau = float(constants["tau"])
    trial = np.searchsorted(offsets, query, side="right") - 1
    grip = np.load(root / "grip_q.npy", mmap_mode="r", allow_pickle=False)[query].astype(np.float64)
    labels = root / "labels"
    weights = np.load(labels / "weights.npy", mmap_mode="r", allow_pickle=False)[query]
    ids = np.load(labels / "candidate_ids.npy", mmap_mode="r", allow_pickle=False)[query]
    counts = np.load(labels / "candidate_count.npy", mmap_mode="r", allow_pickle=False)[query]
    map_slot = np.load(labels / "map_slot.npy", mmap_mode="r", allow_pickle=False)[query]
    first = ids[:, 0]
    phi = np.load(root / "graph/phi_rows.npy", mmap_mode="r", allow_pickle=False)[query]
    phi_node = np.load(root / "graph/phi_nodes.npy", mmap_mode="r", allow_pickle=False)[first]
    distance = np.linalg.norm(phi.astype(np.float64) - phi_node, axis=1).astype(np.float32)
    nonfuture = (node_trial[first] == trial) & (node_row[first] <= query - offsets[trial])
    # FullE only falls back when every primary candidate is excluded. The first
    # saved candidate then fails at least one primary condition.
    fallback = (distance > tau) | (np.abs(grip - node_grip[first]) >= .24) | nonfuture
    if np.any(fallback & (counts != 1)):
        raise RuntimeError(f"{task}: saved image fallback cannot be reconstructed")
    other = node_trial[ids] != trial[:, None]
    return (np.percentile(counts, [50, 90]).tolist(), float(fallback.mean()), float(map_slot.mean()),
            float(np.sum(weights[:, :ids.shape[1]] * other, axis=1, dtype=np.float64).mean()))


def _teacher_fallback(path: Path) -> float | None:
    explicit = []
    for episode in sorted(path.glob("sim_truth_seed_*.json")):
        for decision in read_json(episode)["decisions"]:
            policy = decision.get("policy", {})
            if isinstance(policy.get("fallback"), bool):
                explicit.append(policy["fallback"])
            elif "fallback_grip_count" in policy and "fallback_nearest_count" in policy:
                explicit.append(bool(policy["fallback_grip_count"] + policy["fallback_nearest_count"]))
    return sum(explicit) / len(explicit) if explicit else None


def _previous_bridge_reference(task: str) -> dict:
    import numpy as np
    from scipy.sparse import load_npz, triu

    states, _actions, offsets, _val, _normalized = _load(task)
    u = np.load(task_root(task) / "tables/u.npy", allow_pickle=False)
    old = OUT / task / "graph"
    with np.load(old / "nodes.npz", allow_pickle=False) as nodes:
        trial = nodes["trial"]
        glob = offsets[trial] + nodes["row"]
    edges = triu(load_npz(old / "edges_csr.npz"), k=1).tocoo()
    image = _b1_metrics(states, u, glob, trial, np.column_stack((edges.row, edges.col)))
    pose_root = SOURCE[task].parent / ("v21b" if task == "sqwo" else "v21wb") / "graph"
    pose_nodes = np.load(pose_root / "node_rows.npy", allow_pickle=False)
    pose_pairs = np.load(pose_root / "component_edges_upper.npy", allow_pickle=False)
    pose_trial = np.searchsorted(offsets, pose_nodes, side="right") - 1
    return {"image": image, "pose": _b1_metrics(states, u, pose_nodes, pose_trial, pose_pairs)}


def _saved_successes(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    data = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    selected = {int(row["seed"]): bool(row["success"]) for row in data if 1000 <= int(row["seed"]) <= 1049}
    return sum(selected.values()), len(selected)


def _publish_first_graph() -> dict:
    attempt = 2
    selection = _selection(attempt)
    result = read_json(_attempt_root(attempt) / "summary.json")
    if (selection["psi"]["key"], selection["c_phi"], selection["c_psi"],
            result["chosen_tau_percentile"]) != ("g2_d64_vm0", .35, 1.5, 25):
        raise RuntimeError("the first completed graph differs from the requested graph")
    evaluations = {}
    for task in TASKS:
        base = _graph_dir(attempt, task).parent
        record = read_json(base / "eval_teacher/eval_teacher.done.json")
        evaluations[task] = record["summary"]
        if evaluations[task]["episodes"] != 50 or evaluations[task]["seeds"] != list(range(1000, 1050)):
            raise RuntimeError(f"{task} has incomplete teacher evaluation")
    if evaluations["sqwo"]["successes"] != 20:
        raise RuntimeError("the saved sqwo success count differs from 20/50")
    for task in TASKS:
        base = _graph_dir(attempt, task).parent
        for name in ("graph", "labels", "goals", "eval_teacher"):
            dest = task_root(task) / name
            if not dest.exists():
                dest.symlink_to(base / name, target_is_directory=True)
    path = G2 / "gate.json"
    value = {"passed": False, "reason": "user_selected_first_graph; sqwo_below_C_gate",
             "published_attempt": attempt, "attempts": 1, "C_attempts": 1,
             "teacher_dataset_runs": 2, "seeds": [1000, 1049],
             "successes": {task: evaluations[task]["successes"] for task in TASKS},
             "thresholds": {"sqwo": 21, "sqwb": 29}}
    if not path.exists():
        write_json(path, value)
        _append(G2 / "progress.md", "- Gate " + json.dumps(value, sort_keys=True))
    elif value != read_json(path):
        raise RuntimeError("existing G2 gate differs from the recorded first-graph result")
    return value


def _resource_rows() -> list[tuple]:
    import re
    from collections import defaultdict

    groups = defaultdict(lambda: {"runs": 0, "seconds": 0., "pss": 0, "gpu": [], "errors": 0})
    for path in sorted((G2 / "logs").glob("*.memory.json")):
        value = read_json(path)
        name = path.name.removesuffix(".memory.json")
        log = path.with_name(name + ".log").read_text(encoding="utf-8", errors="replace")
        stage = value["stage"]
        stage = re.sub(r"-(sqwo|sqwb|all|--attempt|--baseline)$", "", stage)
        row = groups[stage]
        row["runs"] += 1
        row["pss"] = max(row["pss"], value["maximum_process_tree_pss_bytes"])
        row["errors"] += int(value["exit_code"] != 0)
        match = re.search(r"Elapsed \(wall clock\) time .*?: ([0-9:.]+)", log)
        if match:
            row["seconds"] += sum(float(part) * 60**index
                                  for index, part in enumerate(reversed(match[1].split(":"))))
        gpu_path = path.with_name(name + ".gpu-mib.txt")
        if gpu_path.is_file():
            row["gpu"].extend(int(line.strip()) for line in gpu_path.read_text().splitlines() if line.strip().isdigit())
    return [(name, v["runs"], v["seconds"], v["pss"] / (1 << 30),
             max(v["gpu"], default=None), v["errors"]) for name, v in sorted(groups.items())]


def report() -> Path:
    import numpy as np

    gate = _publish_first_graph()
    attempt = gate["published_attempt"]
    selection = _selection(attempt)
    phi_record, pca = selection["phi"], selection["psi"]
    root = _attempt_root(attempt)
    b3 = read_json(root / "summary.json")
    older = read_json(OUT / "graph_check/report_summary.json")
    sweep = read_json(_sweep_root(pca["config"]) / "summary.json")["results"]
    chosen = next(row for row in sweep if (row["c_phi"], row["c_psi"]) ==
                  (selection["c_phi"], selection["c_psi"]))
    lines = ["# DIRECT v2.1img-g2", "",
             "## 1. 최종 판정과 설정", "",
             f"- **미통과**. sqwo **20/50**, 기준 21/50, 1회 미달. "
             f"sqwb **{gate['successes']['sqwb']}/50**, 기준 29/50.",
             f"- φ `{phi_record['key']}`, A 점수 {phi_record['score']:.9f}, s* {phi_record['s_star']:,}.",
             f"- ψ `{pca['key']}`, A 점수 {pca['score']:.9f}, cφ {chosen['c_phi']}, "
             f"cψ {chosen['c_psi']}, τ 백분위 {b3['chosen_tau_percentile']}.",
             f"- 브릿지 30개 조합 × {len(list((G2 / 'sweep').glob('*/summary.json')))} ψ. "
             "선택 그래프 1개 구성, C 데이터별 1회.", "",
             "## 2. 기준 비교"]
    previous = {task: _previous_bridge_reference(task) for task in TASKS}
    criterion_rows = []
    for task in TASKS:
        old = older["g1"][task]
        prior = previous[task]
        result = b3["tau_candidates"]["25"][task]
        image, pose = (old["labels"][key]["map_target"] for key in ("image", "pose"))
        criterion_rows += [
            (task, "A φ / ψ ≥ 0.80", [_phi_history()["baseline_g1"]["metrics"][task]["score"],
                                        _pca_record_read_only(task, _pca_settings()[0])["score"]],
             [phi_record["metrics"][task]["score"], pca["metrics"][task]["score"]], [1, 1]),
            (task, "B1 정확도 / 수 ≥ 0.90 / 100",
             [prior["image"]["correct_fraction"], prior["image"]["cross_bridge_count"]],
             [chosen[task]["B1"], chosen[task]["cross_count"]],
             [prior["pose"]["correct_fraction"], prior["pose"]["cross_bridge_count"]]),
            (task, "B2 시작 C/C_own ≥ 0.70", old["costs"]["image"]["start_C_over_Cown_median"],
             chosen[task]["B2"], old["costs"]["pose"]["start_C_over_Cown_median"]),
            (task, "B3 이동 mm ≤ 30 / 80", image["translation_mm"], result["movement_mm_p50_p90"],
             pose["translation_mm"]),
            (task, "B3 회전 ° ≤ 10 / 40", image["rotation_deg"], result["rotation_deg_p50_p90"],
             pose["rotation_deg"]),
            (task, f"C 성공 ≥ {gate['thresholds'][task]} /50", older["gate"]["successes"][task],
             gate["successes"][task], older["g2"][task]["successes"]),
        ]
    lines += _report_table(("데이터", "기준", "이전 이미지", "이번 이미지", "pose"), criterion_rows)
    lines += ["## 3. φ 점수", "", "비율 순서는 sqwo 열림·닫힘, sqwb 열림·닫힘이다."]
    records = _phi_history().values()
    def measures(metrics: dict, field: str) -> list:
        return [metrics[t][field][state] for t in TASKS for state in ("open", "closed")]
    lines += _report_table(("설정", "점수", "2k / 5k / 10k / 20k", "s*", "보류 맞는 비율",
                            "pose 비율", "보류 / pose", "학습 시연 맞는 비율", "유효 rank sqwo / sqwb"),
                           [(r["key"], r["score"], [r["step_scores"][str(step)] for step in CHECKPOINTS], r["s_star"],
                             measures(r["metrics"], "heldout_feature_correct_fraction"),
                             measures(r["metrics"], "heldout_pose_correct_fraction"),
                             measures(r["metrics"], "heldout_ratio_over_pose"),
                             measures(r["metrics"], "train_feature_correct_fraction"),
                             [r["metrics"][task]["effective_rank"] for task in TASKS]) for r in records])
    lines += ["## 4. 저장된 ψ 점수"]
    pca_rows = []
    for config in _pca_settings():
        key = _setting_key(config)
        values = [_pca_record_read_only(task, config) for task in TASKS]
        scores = [v["score"] if v else None for v in values]
        if any(v is not None for v in scores):
            pca_rows.append((key, *scores, min(scores) if all(v is not None for v in scores) else None,
                             int((_sweep_root(config) / "summary.json").exists())))
    lines += _report_table(("ψ", "sqwo", "sqwb", "결합 A", "30개 조합 계산"), pca_rows)
    lines += ["## 5. 보류 시연 최근접 이웃", "", "각 셀은 p50 / p90이다."]
    fields = ("d_p_rel_mm", "d_R_rel_deg", "d_p_nut_mm", "d_R_nut_deg", "d_w_mm", "d_u")
    lines += _report_table(("데이터", "특징", "그리퍼", "Δp_rel mm", "ΔR_rel °", "Δp_nut mm",
                            "ΔR_nut °", "Δw mm", "Δu 절댓값"),
                           [(task, label, phase, *(record["metrics"][task]["nearest_external_differences"][phase][k]
                                                   for k in fields))
                            for task in TASKS for label, record in (("φ", phi_record), ("ψ", pca))
                            for phase in ("open", "closed")])
    lines += ["## 6. cφ × cψ 및 τ", ""]
    for config in _pca_settings():
        path = _sweep_root(config) / "summary.json"
        if path.is_file():
            lines += _sweep_table(config, read_json(path)["results"])
    lines += ["", "### 첫 그래프의 τ 비교", "",
              "각 데이터에서 4.1의 동일한 질의 2,000개를 사용했다. "
              "pose 점검은 최고 가중치 목표와 최고 가중치 MAP 비율을 저장했다. "
              "pose의 후보 수·대체율·MAP 칸 생성률·다른 시연 가중치 평균은 기록에 없다."]
    for task in TASKS:
        prior = older["g1"][task]
        query = np.load(root / task / "b3_rows.npy", allow_pickle=False)
        if not np.array_equal(query, prior["query_rows"]):
            raise RuntimeError(f"{task} B3 query rows differ from the graph check")
        rows = []
        for percentile in (25, 50, 75, 90):
            metrics = b3["tau_candidates"][str(percentile)][task]
            paths = root / task / f"p{percentile}" / "labels_subset/summary.json"
            rows.append((percentile, metrics["tau"], *_labels_summary(paths),
                         metrics["movement_mm_p50_p90"], metrics["rotation_deg_p50_p90"]))
        image, pose = (prior["labels"][key]["map_target"] for key in ("image", "pose"))
        rows += [("이전 이미지", None, *_old_image_subset(task, query), image["translation_mm"], image["rotation_deg"]),
                 ("pose 점검", None, None, None, None, None, pose["translation_mm"], pose["rotation_deg"])]
        lines += ["", f"#### {task}"]
        lines += _report_table(("τ 백분위 / 참조", "τ", "후보 수 p50/p90", "최근접 대체율", "MAP 칸 생성률",
                                "다른 시연 가중치 평균", "목표 이동 mm p50/p90", "목표 회전 ° p50/p90"), rows)
        lines += [f"pose 최고 가중치 MAP 비율 {prior['labels']['pose']['map_slot_fraction']:.6f}."]
    lines += ["", "### 전체 행 라벨 비교", "",
              "최근접 대체율은 그리퍼 조건을 적용한 대체와 적용하지 않은 대체를 합한 비율이다."]
    label_rows = [(task, label, read_json(path)["row_count"], *_labels_summary(path))
                  for task in TASKS for label, path in
                  (("이전 이미지", OUT / task / "labels/summary.json"),
                   ("이번 이미지", root / task / "labels/summary.json"))]
    lines += _report_table(("데이터", "그래프", "행 수", "후보 수 p50/p90", "최근접 대체율",
                            "MAP 칸 생성률", "다른 시연 가중치 평균"), label_rows)
    lines += ["## 7. 교사 평가", ""]
    c_rows = []
    fallback_rows = []
    for task in TASKS:
        current = root / task / "eval_teacher"
        value = read_json(current / "summary.json")
        c_rows.append((task, "기존 평가 재사용" if task == "sqwo" else "추가 평가",
                       value["successes"], value["episodes"], value["success_length_p50"],
                       value["grasp_ever_count"], value["grasp_ever_fraction"],
                       value["condition_check"]["max_distance_over_tau"]))
        f0, f1 = _teacher_fallback(OUT / task / "eval_teacher"), _teacher_fallback(current)
        if f0 is not None or f1 is not None:
            fallback_rows.append((task, f0, f1))
    lines += _report_table(("데이터", "실행 상태", "성공", "전체", "성공 길이 p50",
                            "잡기 도달", "잡기 도달 비율", "8행 최대 거리/τ"), c_rows)
    if fallback_rows:
        lines += _report_table(("데이터", "이전 결정 대체율", "이번 결정 대체율"), fallback_rows)
    else:
        lines += ["이전과 이번 교사 결정 로그에 최근접 대체 여부는 기록되지 않았다.", ""]
    lines += ["## 8. 저장된 pose 교사 기록", ""]
    ref = ROOT / "outputs/robomimic/v21ab"
    ref_rows = []
    for task in TASKS:
        result = _saved_successes(ref / task / "teacher/eval/0_s1/episodes.jsonl")
        if result is None:
            result = _saved_successes(G2 / "reference" / task / "episodes.jsonl")
        g3 = _saved_successes(OUT / "graph_check/g3" / task / "episodes.jsonl")
        ref_rows.append((task, result, g3))
    lines += _report_table(("데이터", "v2.1ab 성공/기록 수", "점검 G3 성공/기록 수"), ref_rows)
    if any(row[1] is None for row in ref_rows):
        lines += ["v2.1ab 원본 평가 기록은 노트북에 없었으며 데스크톱 SSH 인증이 거부됐다.", ""]
    lines += ["## 9. 확인 및 자원"]
    checks = []
    for task in TASKS:
        distance = read_json(task_root(task) / "tables/summary.json")
        pool = read_json(task_root(task) / "pooled7_summary.json")
        checks.append((task, distance["rows"], distance["distance_check"]["open_relative_rotation_deg_p50"],
                       distance["distance_check"]["absolute_difference_deg"], distance["near_D_max_abs"],
                       distance["sameu_D_max_abs"], pool["2x2_relative_error_max"],
                       int(sha(_state_path(task)) == STATE_SHA[task])))
    lines += _report_table(("데이터", "행 수", "기준 재현 회전 p50 °", "기준 차 °", "near_D 최대 오차",
                            "sameu_D 최대 오차", "풀링 2×2 상대 오차 최대", "SHA 일치"), checks)
    lines += _report_table(("단계", "범위 실행 수", "wall time 합계 s", "최대 PSS GiB", "최대 GPU MiB",
                            "비정상 종료 수"), _resource_rows())
    lines += [
        "GPU 열은 2초 간격의 장치 메모리 기록이다. 이전 φ 학습은 체크포인트별 단계 기록에 CUDA 할당량을 저장했다.",
        "", "### 결정 및 수정 기록", "",
        "- 원래 상태 경로에 사본을 복원하고 두 SHA-256을 확인했다.",
        "- φ CUDA 장치 초기화 순서를 수정해 baseline부터 이어서 실행했다.",
        "- 실행 중 런처 파일 교체 시 종료 파싱 오류가 1회 발생했다. 마친 2×2 PCA를 재사용했다.",
        "- cφ×cψ 검사는 가장 넓은 브릿지의 비율을 캐시하고 같은 쌍에서 줄였다.",
        "- C 재시도 상한을 ψ 사이에도 적용했다. attempt_03 중간 결과는 보존했다.",
        "- 사용자 지정으로 ψ와 브릿지 탐색을 종료하고 첫 그래프의 sqwb 평가만 추가했다.",
        "- 제어기 종료 과정에서 이미 시작된 7×7·64차원 ψ 채점이 완료됐다. 이 결과의 브릿지와 교사 실행은 0회다.",
        "- φ와 첫 ψ의 전체 150개 재학습 산출물, 4개 τ의 두 데이터 2,000행 라벨 및 목표를 재사용했다.",
        "- 정책 학습 실행 횟수 0.",
        "", "### 코드 커밋",
    ]
    commits = subprocess.check_output(["git", "log", "--format=%h%x09%s", "987b89a..HEAD"],
                                      cwd=ROOT, text=True).splitlines()
    lines += _report_table(("커밋", "제목"), (row.split("\t", 1) for row in reversed(commits)))
    output = ROOT / "docs/reports/v2.1img_graph_g2.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output


def _pca_record_read_only(task: str, config: dict) -> dict | None:
    path = task_root(task) / "psi" / _setting_key(config) / "summary.json"
    return read_json(path) if path.is_file() else None


FINAL_C_PHI, FINAL_C_PSI, FINAL_TAU_PERCENTILE = .38, 1.5, 50


def _fixed_graph_dir(task: str) -> Path:
    return G2 / "final" / task / "graph"


def final_build(task: str) -> None:
    import numpy as np
    from scipy.sparse import save_npz as save_sparse_npz

    first = _graph_dir(2, task)
    graphdir = _fixed_graph_dir(task)
    config = _selection(2)["psi"]["config"]
    base_path = _sweep_root(config) / task / "base_pairs.npz"
    sources = FIXED_PHI_FILES + PSI_FILES + MOTION_FILES + (
        "D_phi.npy", "D_psi.npy", "D_raw_phi.npy", "D_raw_psi.npy", "tau_quantiles.json")
    inputs = [base_path, _attempt_root(2) / "selection.json", first.parent / "b3_rows.npy",
              *(first / name for name in sources)]
    outputs = [graphdir / name for name in (*sources, "bridges.npy", "edges_csr.npz", "node_cost.npy",
                "cost_rows.npy", "candidates.npz", "tau_kappa.npz", "summary.json")]
    parameters = {"c_phi": FINAL_C_PHI, "c_psi": FINAL_C_PSI, "tau_percentile": FINAL_TAU_PERCENTILE}
    if _stage(graphdir, "final_graph", inputs, parameters, outputs) is not None:
        return
    started = time.perf_counter()
    with np.load(base_path, allow_pickle=False) as saved:
        base = {name: saved[name] for name in saved.files}
    stats, (edges, node_cost, costs, candidate_trial, candidate_row) = _sweep_graph(
        task, config, FINAL_C_PHI, FINAL_C_PSI, base)
    _reuse_files(first, graphdir, sources)
    save_npy(graphdir / "bridges.npy", base["pairs"][_filtered_pairs(base, FINAL_C_PHI, FINAL_C_PSI)])
    save_sparse_npz(graphdir / "edges_csr.npz", edges)
    save_npy(graphdir / "node_cost.npy", node_cost)
    save_npy(graphdir / "cost_rows.npy", costs)
    save_npz(graphdir / "candidates.npz", trial=candidate_trial, row=candidate_row)
    _write_tau(task, first, graphdir, FINAL_TAU_PERCENTILE)
    summary = {"task": task, **parameters, **stats}
    write_json(graphdir / "summary.json", summary)
    _finish(graphdir, "final_graph", inputs, parameters, outputs, summary, started)


def final_run() -> None:
    for task in TASKS:
        graphdir = _fixed_graph_dir(task)
        _run_stage("final-build", task)
        labels(task, graphdir)
        labels(task, graphdir, _graph_dir(2, task).parent / "b3_rows.npy")
        checks = _goal_metrics(task, graphdir)
        write_json(graphdir.parent / "b3.json", checks)
        _append(G2 / "progress.md", f"- 최종 {task} B3 {json.dumps(checks)}")
    for task in TASKS:
        _run_stage("eval-teacher", task, "--graph-dir", str(_fixed_graph_dir(task)), "--grid", "2")


def final_report() -> Path:
    import numpy as np

    output = ROOT / "docs/reports/v2.1img_graph_g2.md"
    previous = output.read_text(encoding="utf-8")
    heading = "\n## 최종 그래프\n"
    if heading in previous:
        raise RuntimeError("최종 그래프 section already exists")
    previous_summary = read_json(_attempt_root(2) / "summary.json")
    results = {}
    for task in TASKS:
        first = _graph_dir(2, task)
        final = _fixed_graph_dir(task)
        for name, graphdir in (("첫 그래프", first), ("최종 그래프", final)):
            parent = graphdir.parent
            summary_name = "sweep_graph.done.json" if graphdir == first else "summary.json"
            bridges = read_json(graphdir / summary_name)
            b3 = (previous_summary["tau_candidates"]["25"][task] if graphdir == first else
                  read_json(parent / "b3.json"))
            teacher_summary = read_json(parent / "eval_teacher/eval_teacher.done.json")["summary"]
            if teacher_summary["seeds"] != list(range(1000, 1050)) or teacher_summary["episodes"] != 50:
                raise RuntimeError(f"{task} {name} has incomplete teacher data")
            with np.load(graphdir / "tau_kappa.npz", allow_pickle=False) as data:
                tau = float(data["tau"])
            results[task, name] = (bridges, b3, teacher_summary, tau,
                                   _labels_summary(parent / "labels/summary.json"))
    lines = ["", "## 최종 그래프", "",
             "- 전체 150개 시연으로 맞춘 첫 그래프의 φ·ψ를 재사용했다.",
             "- 고정값은 cφ=0.38, cψ=1.5, τ 50백분위다. 첫 그래프는 cφ=0.35, cψ=1.5, τ 25백분위다.",
             "- 산출물은 `outputs/robomimic/v21img/graph_g2/final/<data>/`에 있다.",
             "- B3는 두 그래프 모두 동일한 2,000행에서 최고 가중치 목표를 집계했다.",
             "- 라벨 표는 전체 행 기준이며, 최근접 대체율은 그리퍼 조건을 적용한 대체와 적용하지 않은 대체를 합했다."]
    lines += _report_table(("데이터", "그래프", "시연 내 브릿지", "시연 간 브릿지", "B1 정확도", "B2 C/C_own",
                            "τ", "B3 이동 mm p50/p90", "B3 회전 ° p50/p90"),
                           [(task, name, b["same_count"], b["cross_count"], b["B1"], b["B2"], tau,
                             g["movement_mm_p50_p90"], g["rotation_deg_p50_p90"])
                            for (task, name), (b, g, _, tau, _) in results.items()])
    lines += _report_table(("데이터", "그래프", "후보 수 p50/p90", "최근접 대체율", "MAP 칸 생성률",
                            "다른 시연 가중치 평균"),
                           [(task, name, *values[-1]) for (task, name), values in results.items()])
    lines += _report_table(("데이터", "그래프", "성공 / 50", "잡기 / 50", "성공 길이 p50", "8행 최대 거리/τ"),
                           [(task, name, ev["successes"], ev["grasp_ever_count"], ev["success_length_p50"],
                             ev["condition_check"]["max_distance_over_tau"])
                            for (task, name), (_, _, ev, _, _) in results.items()])
    output.write_text(previous.rstrip() + "\n" + "\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("distance-check", "tables", "phi", "phi-score", "psi", "psi-task", "search",
                                             "graph", "graph-fit", "graph-bridges", "graph-tau", "labels", "teacher", "run", "sweep-psi-fit",
                                             "sweep-base", "sweep-task", "sweep-materialize", "report",
                                             "final-build", "final-run", "final-report"))
    parser.add_argument("task", choices=TASKS, nargs="?")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--config", type=json.loads, default=INITIAL_PHI)
    parser.add_argument("--bar", type=float, default=.80)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--rows", type=Path)
    args = parser.parse_args()
    if args.command in ("distance-check", "tables"):
        {"distance-check": distance_check, "tables": tables}[args.command](args.task)
    elif args.command == "phi":
        phi(args.task, args.config, baseline=args.baseline)
    elif args.command == "phi-score":
        phi_score(args.config, args.baseline)
    elif args.command == "psi-task":
        psi_task(args.task, args.config)
    elif args.command == "search":
        record, current = search(args.bar, args.config)
        write_json(G2 / "phi_selection.json", {"selected": record, "current": current, "bar": args.bar})
        _append(G2 / "progress.md", f"- A φ={record['key']} score={record['score']:.6f} s*={record['s_star']} bar={args.bar:.6f}")
    elif args.command == "graph":
        root = _attempt_root(args.attempt)
        if not (root / "selection.json").is_file():
            head = read_json(G2 / "phi_selection.json")
            write_json(root / "selection.json", {"phi": head["selected"], "current": head["current"],
                       "psi": read_json(G2 / "psi_selection.json"), "bar": head["bar"]})
        graph(args.attempt)
    elif args.command == "graph-fit":
        graph_fit(args.task, args.attempt)
    elif args.command == "graph-bridges":
        graph_bridges(args.attempt)
    elif args.command == "graph-tau":
        graph_tau(args.task, args.attempt)
    elif args.command == "labels":
        labels(args.task, args.graph_dir or _graph_dir(args.attempt, args.task), args.rows)
    elif args.command == "teacher":
        teacher(args.attempt)
    elif args.command == "run":
        run_all()
    elif args.command == "report":
        print(report())
    elif args.command == "final-build":
        final_build(args.task)
    elif args.command == "final-run":
        final_run()
    elif args.command == "final-report":
        print(final_report())
    elif args.command == "sweep-psi-fit":
        _final_psi(args.task, args.config, _sweep_root(args.config) / args.task / "features")
    elif args.command == "sweep-base":
        sweep_base(args.task, args.config)
    elif args.command == "sweep-task":
        sweep_task(args.task, args.config)
    elif args.command == "sweep-materialize":
        sweep_materialize(args.task, args.attempt)
    else:
        record = psi(args.bar)
        write_json(G2 / "psi_selection.json", record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
