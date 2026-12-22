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
    print(json.dumps({"stage": name, "status": "complete", "summary": summary,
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
        _ensure_grid(config["grid"])
        key = _setting_key(config)
        metrics = {}
        for task in TASKS:
            destination = task_root(task) / "psi" / key
            if not (destination / "psi.done.json").is_file():
                _run_stage("psi-task", task, "--config", json.dumps(config))
            metrics[task] = read_json(destination / "summary.json")
        record = {"key": key, "config": config,
                  "score": min(m["score"] for m in metrics.values()), "metrics": metrics}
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


def _goal_metrics(task: str, prepared: dict, tau: float, query_rows: np.ndarray) -> dict:
    import numpy as np
    import torch
    import v21gf_data as data
    from boost.perception.policy_learning.v2_labels_abs_fullE import _fullE_targets
    data.TASK="square"
    states,actions,offsets,_val,_normalized=_load(task)
    nodes=prepared["nodes"]; node_global=prepared["node_global"]
    q=np.asarray(query_rows,dtype=np.int64)
    query_trial=prepared["row_trial"][q]
    query_local=prepared["row_local"][q]
    grip=np.load(OUT/task/"grip_q.npy",mmap_mode="r",allow_pickle=False)
    labels=_fullE_targets(np.asarray(prepared["phi_rows"][q],dtype=np.float32),query_trial,query_local,
        np.asarray(grip[q],dtype=np.float64),np.asarray(prepared["zhat"][q],dtype=np.float32),
        np.asarray(prepared["mprev"][q],dtype=np.float32),np.asarray(prepared["phi_nodes"],dtype=np.float32),nodes,
        np.asarray(prepared["node_cost"],dtype=np.float64),np.asarray(prepared["node_z"],dtype=np.float32),
        np.asarray(prepared["node_z_valid"],dtype=bool),np.zeros((len(nodes["trial"]),10),dtype=np.float32),
        np.asarray(prepared["z_mean"],dtype=np.float64),np.asarray(prepared["z_std"],dtype=np.float64),
        float(tau),float(prepared["kappa"]),float(prepared["kappa_z"]),torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    constants=read_json(SOURCE[task]/"constants.json")
    mean=np.asarray(constants["mu_z"],dtype=np.float32);std=np.asarray(constants["sigma_z"],dtype=np.float32)
    counts=np.asarray(labels["candidate_count"],dtype=np.int64)
    normalized_goals=np.zeros((len(q),65,8),dtype=np.float32)
    for r,count in enumerate(counts):
        cand=np.asarray(labels["candidate_ids"][r,:count],dtype=np.int64)
        successor=node_global[cand]+5
        if np.any(successor>=len(states)):raise RuntimeError("candidate target successor outside row array")
        raw=data.goal(np.asarray(states[q[r:r+1]],dtype=np.float64).repeat(count,axis=0),
                      np.asarray(states[successor],dtype=np.float64)).astype(np.float32)
        normalized_goals[r,:count]=(raw-mean)/std
        if bool(labels["map_slot"][r]):
            normalized_goals[r,64]=np.einsum("i,ij->j",np.asarray(labels["map_weights"][r,:count],dtype=np.float64),
                                             normalized_goals[r,:count].astype(np.float64)).astype(np.float32)
    best=np.argmax(np.asarray(labels["weights"],dtype=np.float64),axis=1)
    weighted=normalized_goals[np.arange(len(q)),best]
    raw_weighted=weighted*std.astype(np.float64)+mean.astype(np.float64)
    translation=np.linalg.norm(raw_weighted[:,:3],axis=1)*1000.0
    rotation=np.degrees(np.linalg.norm(raw_weighted[:,3:6],axis=1))
    return {"query_count":len(q),"candidate_count_p50_p90":np.percentile(counts,[50,90]).tolist(),
            "weighted_translation_mm_p50_p90":np.percentile(translation,[50,90]).tolist(),
            "weighted_rotation_deg_p50_p90":np.percentile(rotation,[50,90]).tolist(),
            "candidate_fallback_grip_count":int(labels["fallback_grip_count"]),
            "candidate_fallback_nearest_count":int(labels["fallback_nearest_count"])}


def graph(psi_config: dict, phi_config: dict, s_star: dict, attempt: int) -> dict:
    import numpy as np
    import torch
    from scipy.sparse import save_npz as scipy_save_npz
    from boost.perception.image_graph_theia_t.graph import _cost_rows, _graph_costs
    from boost.perception.image_graph_theia_t.graph_gsr import _local_tolerances
    from boost.perception.policy_learning.dual import _dual_bridges, _brute_check, _inequality_check
    from boost.perception.policy_learning.graph_train import _knn
    from v21img_learn import _motion_arrays
    started = time.perf_counter()
    all_data = {}
    for task in TASKS:
        taskdir = G2 / f"attempt_{attempt:02d}" / task
        graphdir = taskdir / "graph"
        graphdir.mkdir(parents=True, exist_ok=True)
        _final_psi(task, psi_config, graphdir)
        step = int(s_star[task])
        phi_summary = phi(task, phi_config, fit_demos=np.arange(150, dtype=np.int64),
                          output_dir=graphdir, final=True, final_step=step)
        states, actions, offsets, _val, normalized = _load(task)
        row_trial, row_local = _rows(task)
        phase, u, _phase_counts, _transitions = _phase_u(task)
        node_trial, node_local, node_order = _node_layout(offsets)
        node_global = offsets[node_trial] + node_local
        node_grip = np.asarray(np.load(OUT / task / "grip_q.npy", mmap_mode="r", allow_pickle=False)[node_global], dtype=np.float32)
        nodes = {"trial": node_trial, "row": node_local, "node_order": node_order,
                 "right_gripper_q": node_grip, "node_trial": node_trial, "node_row": node_local,
                 "trial_names": np.asarray([f"demo_{i}" for i in range(150)]),
                 "trial_sizes": np.diff(offsets).astype(np.int64)}
        psi_nodes = np.load(graphdir / "psi_nodes.npy", mmap_mode="r", allow_pickle=False)
        raw_psi, d_psi = _local_tolerances(psi_nodes, _knn(psi_nodes)[0], nodes)
        phi_model_config = read_json(graphdir / "head_config.json")
        from v21img_learn import _phi_head
        agent_path, wrist_path = _pooled_paths(task, int(phi_config["grid"]))
        agent_np = np.load(agent_path, mmap_mode="r", allow_pickle=False)
        wrist_np = np.load(wrist_path, mmap_mode="r", allow_pickle=False)
        device = torch.device("cuda:0")
        agent = torch.from_numpy(np.array(agent_np, dtype=np.float16, copy=True)).to(device)
        wrist = torch.from_numpy(np.array(wrist_np, dtype=np.float16, copy=True)).to(device)
        with np.load(graphdir / "head_norm.npz", allow_pickle=False) as z:
            means = [torch.as_tensor(z["mean"][i], device=device) for i in range(2)]
            stds = [torch.as_tensor(z["std"][i], device=device) for i in range(2)]
        model = _phi_head(int(phi_model_config["input_dim"]), tuple(map(int, phi_model_config["hidden"]))).to(device)
        checkpoint = torch.load(graphdir / "head_final.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"]); model.eval()
        phi_rows = _model_output_rows(model, agent, wrist, means, stds, len(states), device)
        del agent, wrist, model
        phi_nodes = phi_rows[node_global].copy()
        raw_phi, d_phi = _local_tolerances(phi_nodes, _knn(phi_nodes)[0], nodes)
        save_npy(graphdir / "phi_rows.npy", phi_rows)
        save_npy(graphdir / "phi_nodes.npy", phi_nodes)
        tau_info = _tau_quantiles(phi_rows, row_trial, row_local)
        zhat, mprev, node_z, node_z_valid, z_mean, z_std, kappa_z = _motion_arrays(
            states, actions, offsets, node_trial, node_local)
        all_data[task] = {"taskdir": taskdir, "graphdir": graphdir, "states": states, "offsets": offsets,
            "row_trial": row_trial, "row_local": row_local, "phase": phase, "u": u, "nodes": nodes,
            "node_global": node_global, "node_trial": node_trial, "node_local": node_local,
            "node_order": node_order, "node_grip": node_grip, "psi_nodes": psi_nodes,
            "phi_rows": phi_rows, "phi_nodes": phi_nodes, "raw_psi": raw_psi, "D_psi": d_psi,
            "raw_phi": raw_phi, "D_phi": d_phi, "tau_info": tau_info, "zhat": zhat,
            "mprev": mprev, "node_z": node_z, "node_z_valid": node_z_valid,
            "z_mean": z_mean, "z_std": z_std, "kappa_z": kappa_z,
            "phi_summary": phi_summary, "normalized": normalized}

    bridge_candidates = {}
    for alpha in C_PSI:
        per_task = {}
        for task in TASKS:
            data = all_data[task]
            arrays = {"nodes": data["nodes"], "align_features": data["phi_nodes"],
                      "align_tolerance": data["D_phi"], "physical_features": data["psi_nodes"],
                      "physical_tolerance": data["D_psi"], "node_grip": data["node_grip"]}
            pairs, rho, reject, limiting, workers, eligible = _dual_bridges(arrays, float(alpha))
            reverse, node_cost, _goals = _graph_costs(
                {"node_row": data["node_local"], "node_trial": data["node_trial"]}, pairs)
            costs, candidate_trial, candidate_row, cost_stats = _cost_rows({
                "row_trial": data["row_trial"], "row_ids": data["row_local"],
                "node_trial": data["node_trial"], "node_row": data["node_local"],
                "trial_names": data["nodes"]["trial_names"], "trial_sizes": np.diff(data["offsets"])}, node_cost)
            b1 = _b1_metrics(data["states"], data["u"], data["node_global"], data["node_trial"], pairs)
            b2 = _cost_start_ratio(costs, data["node_trial"], data["node_local"])
            per_task[task] = {"pairs": pairs, "rho": rho, "reject": reject, "limiting": limiting,
                "workers": workers, "eligible": eligible, "reverse": reverse, "node_cost": node_cost,
                "cost_rows": costs, "candidate_trial": candidate_trial, "candidate_row": candidate_row,
                "cost_stats": cost_stats, "b1": b1, "b2_start_ratio_median": b2}
        bridge_candidates[str(alpha)] = per_task

    chosen_c = None
    for alpha in C_PSI:
        passed = True
        for task in TASKS:
            item = bridge_candidates[str(alpha)][task]
            passed &= (item["b1"]["cross_bridge_count"] >= 100 and
                       item["b1"]["correct_fraction"] is not None and item["b1"]["correct_fraction"] >= 0.90 and
                       item["b2_start_ratio_median"] >= 0.70)
        if passed:
            chosen_c = float(alpha)
            break
    summary = {"attempt": attempt, "psi_config": psi_config, "phi_config": phi_config, "s_star": s_star,
        "c_psi_candidates": {alpha: {task: {"B1": item["b1"], "B2_start_C_over_Cown_median": item["b2_start_ratio_median"]}
                                      for task, item in values.items()}
                             for alpha, values in bridge_candidates.items()},
        "chosen_c_psi": chosen_c, "B1_B2_passed": chosen_c is not None}
    if chosen_c is None:
        write_json(G2 / f"attempt_{attempt:02d}" / "summary.json", summary)
        return summary

    tau_trials_by_task = {}
    train_demos, heldout = _split_demos()
    for task in TASKS:
        data = all_data[task]
        item = bridge_candidates[str(chosen_c)][task]
        query_hold, _ = _query_sets(data["offsets"], data["row_trial"], heldout, train_demos)
        prepared = {**data, "node_cost": item["node_cost"], "kappa": data["tau_info"]["kappa"]}
        records = {}
        for percentile in TAU_PERCENTILES:
            tau = float(data["tau_info"]["percentiles"][str(percentile)])
            measured = _goal_metrics(task, prepared, tau, query_hold)
            p = measured["weighted_translation_mm_p50_p90"]
            r = measured["weighted_rotation_deg_p50_p90"]
            records[str(percentile)] = {"tau": tau, "metrics": measured,
                "passed": bool(p[0] <= 30 and p[1] <= 80 and r[0] <= 10 and r[1] <= 40)}
        tau_trials_by_task[task] = records
    chosen_pct = next((p for p in TAU_PERCENTILES
                       if all(tau_trials_by_task[t][str(p)]["passed"] for t in TASKS)), None)
    summary["tau_candidates"] = tau_trials_by_task
    summary["chosen_tau_percentile"] = chosen_pct
    summary["B3_passed"] = chosen_pct is not None
    if chosen_pct is None:
        write_json(G2 / f"attempt_{attempt:02d}" / "summary.json", summary)
        return summary

    for task in TASKS:
        data = all_data[task]
        graphdir = data["graphdir"]
        item = bridge_candidates[str(chosen_c)][task]
        arrays = {"nodes": data["nodes"], "align_features": data["phi_nodes"],
                  "align_tolerance": data["D_phi"], "physical_features": data["psi_nodes"],
                  "physical_tolerance": data["D_psi"], "node_grip": data["node_grip"]}
        brute = _brute_check(arrays, item["pairs"], chosen_c)
        inequality = _inequality_check(arrays, item["pairs"], chosen_c)
        hard = {"brute_check": brute, "inequality_check": bool(inequality),
                "all_costs_finite": bool(item["cost_stats"]["all_costs_finite"]),
                "all_costs_le_own": bool(item["cost_stats"]["all_costs_le_own"])}
        if not all((brute.get("exact_match"), inequality, hard["all_costs_finite"], hard["all_costs_le_own"])):
            raise RuntimeError(f"graph hard check failed for {task}: {hard}")
        tau = float(data["tau_info"]["percentiles"][str(chosen_pct)])
        same_pairs = data["node_trial"][item["pairs"][:, 0]] == data["node_trial"][item["pairs"][:, 1]] if len(item["pairs"]) else np.zeros(0, dtype=bool)
        summary_task = {"task": task, "node_count": len(data["node_trial"]), "bridge_count": len(item["pairs"]),
            "same_demo_bridge_count": int(np.count_nonzero(same_pairs)),
            "cross_demo_bridge_count": int(np.count_nonzero(~same_pairs)),
            "cross_demo_correct_fraction": item["b1"]["correct_fraction"], "B1": item["b1"],
            "c_psi": chosen_c, "first_rejection_counts": item["reject"].tolist(),
            "rho_limiting_counts": item["limiting"].tolist(), "workers": item["workers"],
            "brute_check": brute, "inequality_check": bool(inequality), "cost_stats": item["cost_stats"],
            "tau": tau, "tau_percentile": chosen_pct, "tau_candidates": data["tau_info"]["percentiles"],
            "kappa": data["tau_info"]["kappa"], "kappa_z": data["kappa_z"],
            "z_normalization": {"mean": data["z_mean"].tolist(), "std": data["z_std"].tolist()},
            "hard_checks": hard, "B3": tau_trials_by_task[task][str(chosen_pct)]["metrics"]}
        graph_outputs = [graphdir / name for name in ("nodes.npz", "D_raw_phi.npy", "D_phi.npy", "D_raw_psi.npy", "D_psi.npy",
            "edges_csr.npz", "node_cost.npy", "cost_rows.npy", "candidates.npz", "tau_kappa.npz", "z_stats.npz",
            "node_z.npy", "node_z_valid.npy", "zhat.npy", "mprev.npy", "summary.json")]
        existing_graph_files = [p for p in graph_outputs if p.exists()]
        if (graphdir / "graph.done.json").is_file():
            cached = read_json(graphdir / "graph.done.json")
            if cached.get("summary") != summary_task:
                raise RuntimeError(f"existing graph marker differs from selected G2 config: {graphdir}")
            continue
        if existing_graph_files:
            raise RuntimeError(f"partial final graph files exist in {graphdir}: {[str(p) for p in existing_graph_files[:10]]}")
        temp = graphdir / f".graph.tmp.{os.getpid()}"
        temp.mkdir()
        nodes_save = {"trial": data["node_trial"], "row": data["node_local"],
            "node_order": data["node_order"], "right_gripper_q": data["node_grip"],
            "trial_names": np.asarray([f"demo_{i}" for i in range(150)]),
            "node_z_valid": data["node_z_valid"]}
        from v21img_learn import _write_npz
        _write_npz(temp / "nodes.npz", **nodes_save)
        for name, value in (("D_raw_phi.npy", data["raw_phi"]), ("D_phi.npy", data["D_phi"]),
                            ("D_raw_psi.npy", data["raw_psi"]), ("D_psi.npy", data["D_psi"]),
                            ("node_cost.npy", item["node_cost"]), ("cost_rows.npy", item["cost_rows"]),
                            ("node_z.npy", data["node_z"]), ("node_z_valid.npy", data["node_z_valid"]),
                            ("zhat.npy", data["zhat"]), ("mprev.npy", data["mprev"])):
            save_npy(temp / name, value)
        save_npz(temp / "candidates.npz", trial=item["candidate_trial"], row=item["candidate_row"])
        save_npz(temp / "tau_kappa.npz", tau=np.asarray(tau), kappa=np.asarray(data["tau_info"]["kappa"]),
                 kappa_z=np.asarray(data["kappa_z"]))
        save_npz(temp / "z_stats.npz", mean=data["z_mean"], std=data["z_std"])
        scipy_save_npz(temp / "edges_csr.npz", item["reverse"])
        write_json(temp / "summary.json", summary_task)
        for path in temp.iterdir():
            os.replace(path, graphdir / path.name)
        temp.rmdir()
        graph_inputs = _source_inputs(task) + [graphdir / n for n in
            ("head_final.pt", "head_config.json", "head_norm.npz", "phi_rows.npy", "phi_nodes.npy",
             "psi_rows.npy", "psi_nodes.npy", "pca_agentview.npz", "pca_wrist.npz")]
        graph_config = {"psi_config": psi_config, "phi_config": phi_config, "s_star": step,
                        "c_psi": chosen_c, "tau_percentile": chosen_pct}
        _finish(graphdir, "graph", graph_inputs, graph_config, graph_outputs, summary_task, started)
    summary["passed"] = True
    summary["wall_time_s"] = time.perf_counter() - started
    write_json(G2 / f"attempt_{attempt:02d}" / "summary.json", summary)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("distance-check", "tables", "phi", "phi-score", "psi", "psi-task", "search"))
    parser.add_argument("task", choices=TASKS, nargs="?")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--config", type=json.loads, default=INITIAL_PHI)
    parser.add_argument("--bar", type=float, default=.80)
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
    else:
        record = psi(args.bar)
        write_json(G2 / "psi_selection.json", record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
