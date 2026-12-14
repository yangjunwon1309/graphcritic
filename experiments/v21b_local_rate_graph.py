#!/usr/bin/env python3
"""v2.1b local-rate graph, retrieval weights, targets, and report summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from experiments.v19_memory import RSSWatch
from experiments.v21_gsr_composition import (
    GAMMA, H, K, M, SKILL_ID, SKILLS, TASKS, _array_hash, _canonical_full_window,
    _decode, _dump, _load_data, _quantile, _sha256, _subset_path,
)
from graphcritic.bridges.robomimic_events import (
    object_world_pose, quaternion_angle, rotate_vector_xyzw,
)
from graphcritic.envs.robomimic import make_dqc_absorbing_goal_arrays

OUT_NAME = "v21b"
WINDOW = 5
BLOCK_ROWS = 512
EPS = np.asarray([.003, math.radians(3), .002, .003, math.radians(3), .003], dtype=np.float64)
COMPONENTS = ("eef_position", "eef_rotation", "gripper_opening", "object_position",
              "object_rotation", "eef_relative_object_position")
FAIL_ORDER = (3, 5, 4, 2, 0, 1)
# Quality labels used in diagnostics. WO keeps its existing defaults; WB can
# report worse/better without changing graph construction or cost behavior.
QUALITY_SKILLS = ("worse", "okay")


def _out(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / OUT_NAME


def _canonical_observations(task: str, data, quat_order: str) -> np.ndarray:
    """Copy only the observation matrix used by graph geometry to a memmap."""
    path = _out(task) / "graph" / "geometry_observations.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    geometry = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                         shape=data.observations.shape)
    for lo in range(0, len(data.observations), 8192):
        hi = min(len(data.observations), lo + 8192)
        geometry[lo:hi] = data.observations[lo:hi]
        if quat_order == "wxyz":
            q = geometry[lo:hi, 19:23].copy()
            geometry[lo:hi, 19:23] = q[:, [1, 2, 3, 0]]
    geometry.flush()
    return geometry


def _validate_g0(task: str, data) -> dict:
    base = ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v21"
    selection_path = base / "g0_selection.json"
    record = json.loads(selection_path.read_text(encoding="utf-8"))
    subset_sha = _sha256(_subset_path(task))
    expected_sha = ("8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8"
                    if task == "can" else
                    "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515")
    names = list(data.demo_names)
    expected_names = list(record["selected_demo_ids"])
    with h5py.File(_subset_path(task), "r") as source:
        hdf5_names = sorted(source["data"].keys(), key=lambda x: int(x.removeprefix("demo_")))
        embedded = {key: [_decode(x) for x in source[f"mask/{key}"][:]]
                    for key in ("better", "okay", "worse")}
    same_ids = names == expected_names == hdf5_names
    same_masks = all(embedded[k] == record["selected_demo_ids_by_quality"][k]
                     for k in ("better", "okay", "worse"))
    passed = subset_sha == expected_sha and same_ids and same_masks and not embedded["better"]
    return {
        "passed": bool(passed), "subset_path": str(_subset_path(task)),
        "subset_sha256": subset_sha, "expected_subset_sha256": expected_sha,
        "demo_ids_match_v21": bool(same_ids), "quality_masks_match_v21": bool(same_masks),
        "demo_count": len(names), "row_count": len(data.observations),
        "demo_ids_by_quality": embedded,
    }


def stage_audit(task: str, watch: RSSWatch) -> dict:
    data, _ = _load_data(task)
    g0 = _validate_g0(task, data)
    if not g0["passed"]:
        raise RuntimeError(f"G0 failed for {task}: v2.1 subset hash or demo IDs changed")
    protocol = make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
    success = np.asarray([np.any(data.rewards[int(lo):int(hi)] > 0)
                          for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])])
    goals = np.asarray(protocol["goal_state_rows"], dtype=np.int64)
    goal_count = int(sum(max(0, int(hi) - int(goals[i])) if success[i] else 0
                         for i, hi in enumerate(data.demo_offsets[1:])))
    masks_zero = int(np.count_nonzero(protocol["masks"] == 0))
    terminals = int(np.count_nonzero(protocol["terminals"]))
    valid_zeros = int(np.count_nonzero(protocol["valids"] == 0))
    starts_k_le_h = int(sum(np.count_nonzero(np.maximum(0, int(goals[i]) -
                                                      np.arange(int(lo), int(hi))) <= H)
                            for i, (lo, hi) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:]))
                            if success[i]))
    g1 = {
        "goal_rows_expected": goal_count, "masks_zero_rows": masks_zero,
        "terminal_rows": terminals, "expected_terminal_rows": len(data.demo_names),
        "valid_zero_rows": valid_zeros, "expected_valid_zero_rows": len(data.demo_names),
        "direct_k_le_5_starts": starts_k_le_h,
        "goal_rows_only_successful_demos": bool(np.all(success[np.asarray(data.source_demo)[protocol["masks"] == 0]])),
    }
    g1["passed"] = bool(goal_count == masks_zero and terminals == len(data.demo_names)
                        and valid_zeros == len(data.demo_names) and starts_k_le_h > 0
                        and g1["goal_rows_only_successful_demos"])
    record = {"task": task, "G0": g0, "G1_pre_graph": g1,
              "protocol": "v2.0s absorbing_goal; delta actions; one-frame observations; gamma=.995; h=5"}
    path = _out(task) / "audit.json"
    _dump(path, record)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    watch.check()
    return record


def _rotation(q: np.ndarray, order: str) -> np.ndarray:
    values = np.asarray(q, dtype=np.float64)
    if order == "wxyz":
        return values[..., [1, 2, 3, 0]]
    return values


def _component_state(task: str, obs: np.ndarray, world_order: str, eef_order: str,
                    component_spec: dict | None = None):
    if component_spec is not None:
        return component_spec["state_fn"](obs, world_order, eef_order)
    values = np.asarray(obs, dtype=np.float64)
    eef_pos = values[..., :3]
    eef_q = _rotation(values[..., 3:7], eef_order)
    eef_q = eef_q / np.maximum(np.linalg.norm(eef_q, axis=-1, keepdims=True), 1e-12)
    grip = values[..., 7] - values[..., 8]
    world = object_world_pose(values)
    obj_pos = world[..., :3]
    obj_q = _rotation(world[..., 3:7], world_order)
    obj_q = obj_q / np.maximum(np.linalg.norm(obj_q, axis=-1, keepdims=True), 1e-12)
    relative_world = obj_pos - eef_pos
    conjugate = eef_q.copy()
    conjugate[..., :3] *= -1
    relative = rotate_vector_xyzw(conjugate, relative_world)
    return np.concatenate((eef_pos, eef_q, grip[..., None], obj_pos, obj_q, relative), axis=-1)


def _component_distances(task: str, x: np.ndarray, i: np.ndarray, j: np.ndarray,
                         component_spec: dict | None = None) -> np.ndarray:
    if component_spec is not None:
        return component_spec["distance_fn"](x, i, j)
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    out = np.empty((len(i), 6), dtype=np.float64)
    out[:, 0] = np.linalg.norm(x[i, 0:3] - x[j, 0:3], axis=1)
    out[:, 1] = quaternion_angle(x[i, 3:7], x[j, 3:7])
    out[:, 2] = np.abs(x[i, 7] - x[j, 7])
    out[:, 3] = np.linalg.norm(x[i, 8:11] - x[j, 8:11], axis=1)
    if task == "can":
        z = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        zi = rotate_vector_xyzw(x[i, 11:15], np.broadcast_to(z, (len(i), 3)))
        zj = rotate_vector_xyzw(x[j, 11:15], np.broadcast_to(z, (len(i), 3)))
        out[:, 4] = np.arccos(np.clip(np.sum(zi * zj, axis=1), -1.0, 1.0))
    else:
        out[:, 4] = quaternion_angle(x[i, 11:15], x[j, 11:15])
    out[:, 5] = np.linalg.norm(x[i, 15:18] - x[j, 15:18], axis=1)
    return out


def _infer_eef_order(task: str, geometry_obs: np.ndarray, world_order: str) -> tuple[str, dict]:
    world = object_world_pose(geometry_obs)
    rel_recorded = geometry_obs[:, 9:12]
    ids = np.linspace(0, len(geometry_obs) - 1, min(2048, len(geometry_obs)), dtype=np.int64)
    errors = {}
    for order in ("xyzw", "wxyz"):
        q = _rotation(geometry_obs[ids, 3:7], order)
        q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
        qconj = q.copy(); qconj[:, :3] *= -1
        rel = rotate_vector_xyzw(qconj, world[ids, :3] - geometry_obs[ids, :3])
        errors[order] = float(np.median(np.linalg.norm(rel - rel_recorded[ids], axis=1)))
    return min(errors, key=errors.get), errors


def _node_graph(task: str, data, geom: np.ndarray, world_order: str, eef_order: str,
                graph_dir: Path, watch: RSSWatch, component_spec: dict | None = None,
                *, knn_workers: int = 1):
    component_names = COMPONENTS if component_spec is None else tuple(component_spec["names"])
    component_eps = EPS if component_spec is None else np.asarray(component_spec["eps"], dtype=np.float64)
    component_count = len(component_names)
    feature_obs_dim = 23 if component_spec is None else int(component_spec["feature_obs_dim"])
    feature_fn = _canonical_full_window if component_spec is None else component_spec["feature_fn"]
    neighbor_count = M if component_spec is None else int(component_spec.get("M", M))
    n = len(data.observations)
    node_rows_l, node_demo_l, node_frames_l, node_los_l, node_his_l = [], [], [], [], []
    demo_nodes: list[np.ndarray] = []
    for di, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        ids = np.arange(lo, hi, WINDOW, dtype=np.int64)
        offset = len(node_rows_l)
        node_rows_l.extend(ids.tolist())
        node_demo_l.extend([di] * len(ids))
        node_frames_l.extend((ids - lo).tolist())
        node_los_l.extend([lo] * len(ids))
        node_his_l.extend([hi] * len(ids))
        demo_nodes.append(np.arange(offset, offset + len(ids), dtype=np.int64))
    node_rows = np.asarray(node_rows_l, dtype=np.int64)
    node_demo = np.asarray(node_demo_l, dtype=np.int32)
    node_frames = np.asarray(node_frames_l, dtype=np.int32)
    node_lo = np.asarray(node_los_l, dtype=np.int64)
    node_hi = np.asarray(node_his_l, dtype=np.int64)
    nn = len(node_rows)
    np.save(graph_dir / "node_rows.npy", node_rows, allow_pickle=False)
    np.save(graph_dir / "node_demos.npy", node_demo, allow_pickle=False)

    # Canonical retrieval features and six raw-unit physical components live on disk.
    f_path = graph_dir / "features_standardized.npy"
    f = np.lib.format.open_memmap(f_path, mode="w+", dtype=np.float32, shape=(nn, WINDOW * feature_obs_dim))
    feat_sum = np.zeros(WINDOW * feature_obs_dim, dtype=np.float64)
    feat_sum_sq = np.zeros_like(feat_sum)
    comp_path = graph_dir / "components.npy"
    component_state_dim = 18 if component_spec is None else int(component_spec["state_dim"])
    comp = np.lib.format.open_memmap(comp_path, mode="w+", dtype=np.float64, shape=(nn, component_state_dim))
    for i, (row, lo) in enumerate(zip(node_rows, node_lo)):
        rawf = feature_fn(geom, int(lo), int(row))
        f[i] = rawf
        feat_sum += rawf
        feat_sum_sq += rawf.astype(np.float64) ** 2
        comp[i] = _component_state(task, geom[int(row)], world_order, eef_order, component_spec)
        if i % 512 == 0:
            watch.set_counts(state_count=i, queue_size=nn-i)
            watch.check()
    mean = feat_sum / nn
    std = np.sqrt(np.maximum(feat_sum_sq / nn - mean**2, 0.0))
    std[std < 1e-6] = 1.0
    for lo in range(0, nn, 1024):
        hi = min(nn, lo + 1024)
        f[lo:hi] = ((f[lo:hi].astype(np.float64) - mean) / std).astype(np.float32)
    f.flush(); comp.flush()
    node_skill = np.asarray(data.demo_skill[node_demo], dtype=np.int8)

    # Local temporal deltas, including the available side at trajectory endpoints.
    delta = np.lib.format.open_memmap(graph_dir / "delta_components.npy", mode="w+",
                                      dtype=np.float64, shape=(nn, component_count))
    delta[:] = 0.0
    for ids in demo_nodes:
        for pos, idx in enumerate(ids):
            neighbors = []
            if pos > 0: neighbors.append(int(ids[pos-1]))
            if pos + 1 < len(ids): neighbors.append(int(ids[pos+1]))
            if neighbors:
                ds = _component_distances(task, comp, np.full(len(neighbors), int(idx)),
                                          np.asarray(neighbors), component_spec)
                delta[int(idx)] = ds.max(axis=0)
    delta.flush()
    tree = cKDTree(f)
    _, nearest = tree.query(f, k=min(nn, neighbor_count + 1), workers=knn_workers)
    nearest = np.asarray(nearest, dtype=np.int64).reshape(nn, -1)
    nearest_no_self = np.empty((nn, min(neighbor_count, nn-1)), dtype=np.int64)
    for i in range(nn):
        ids = nearest[i][nearest[i] != i][:nearest_no_self.shape[1]]
        if len(ids) != nearest_no_self.shape[1]:
            raise RuntimeError("KD-tree returned too few non-self neighbors")
        nearest_no_self[i] = ids
    r = np.maximum(delta[nearest_no_self].mean(axis=1), component_eps[None, :])
    np.save(graph_dir / "local_radii.npy", r.astype(np.float32), allow_pickle=False)
    floor_hit = np.mean(np.asarray(r) <= component_eps[None, :] + 1e-12, axis=0)
    r_stats = {component_names[k]: {"p10_p50_p90": _quantile(r[:, k]),
                                    "epsilon": float(component_eps[k]), "floor_fraction": float(floor_hit[k])}
               for k in range(component_count)}

    # Unfloored GSR scalar tolerance for its Equation 3-5 diagnostic.
    d_f = np.lib.format.open_memmap(graph_dir / "delta_feature.npy", mode="w+",
                                    dtype=np.float32, shape=(nn,))
    for ids in demo_nodes:
        for pos, idx in enumerate(ids):
            neighbors = []
            if pos > 0: neighbors.append(int(ids[pos-1]))
            if pos + 1 < len(ids): neighbors.append(int(ids[pos+1]))
            if neighbors:
                d_f[int(idx)] = float(np.max(np.linalg.norm(f[neighbors] - f[int(idx)], axis=1)))
            else:
                d_f[int(idx)] = 0.0
    d_f.flush()
    tau_f = np.asarray(d_f[nearest_no_self].mean(axis=1), dtype=np.float64)
    np.save(graph_dir / "gsr_tolerance.npy", tau_f.astype(np.float32), allow_pickle=False)

    return {
        "node_rows": node_rows, "node_demo": node_demo, "node_frames": node_frames,
        "node_lo": node_lo, "node_hi": node_hi, "demo_nodes": demo_nodes,
        "node_skill": node_skill, "f": f, "components": comp, "delta": delta,
        "radii": r, "tree": tree, "nearest": nearest_no_self,
        "delta_f": d_f, "tau_f": tau_f, "radius_stats": r_stats,
        "radius_floor_hit_fraction": {component_names[k]: float(floor_hit[k]) for k in range(component_count)},
        "component_names": component_names,
        "component_eps": component_eps,
        "feature_mean": mean.tolist(), "feature_std": std.tolist(),
    }


def _is_temporal_adjacent(i, j, node_demo, node_frames):
    return (node_demo[i] == node_demo[j]) & (np.abs(node_frames[i] - node_frames[j]) == WINDOW)


def _write_pair_spool(path: Path, pairs: np.ndarray):
    if len(pairs):
        with path.open("ab") as stream:
            np.asarray(pairs, dtype=np.int32).tofile(stream)


def _scan_edges(task: str, graph: dict, graph_dir: Path, watch: RSSWatch,
                component_spec: dict | None = None, *, include_gsr_diagnostic: bool = True,
                include_motion_stats: bool = True):
    rows, demos, frames = graph["node_rows"], graph["node_demo"], graph["node_frames"]
    x, r, feat, tau_f = graph["components"], graph["radii"], graph["f"], graph["tau_f"]
    node_skill, delta = graph["node_skill"], graph["delta"]
    nn = len(rows)
    comp_spool = graph_dir / "component_edges.tmp.bin"
    gsr_spool = graph_dir / "gsr_edges.tmp.bin"
    comp_spool.unlink(missing_ok=True); gsr_spool.unlink(missing_ok=True)
    component_names = COMPONENTS if component_spec is None else tuple(component_spec["names"])
    fail_order = FAIL_ORDER if component_spec is None else tuple(component_spec["fail_order"])
    component_count = len(component_names)
    first_fail = np.zeros(component_count, dtype=np.int64)
    tested_by_demo_relation = np.zeros(2, dtype=np.int64)  # same-demo, cross-demo
    accepted_by_relation = np.zeros(2, dtype=np.int64)
    low_quality, high_quality = QUALITY_SKILLS
    accepted_quality = {
        f"{low_quality}-{low_quality}": 0,
        f"{low_quality}-{high_quality}": 0,
        f"{high_quality}-{high_quality}": 0,
    }
    accepted_motion = {"stationary-stationary": 0, "stationary-moving": 0, "moving-moving": 0}
    limiter = np.zeros(component_count, dtype=np.int64)
    rho_values = []
    gsr_count = 0
    gsr_viol_any = gsr_viol_obj = gsr_viol_rel = 0
    gsr_chunk_buffer = []
    gsr_all_edges = []
    # The exact block scan creates local-rate edges and failure attribution.
    all_cols = np.arange(nn, dtype=np.int32)
    for block_start in range(0, nn, BLOCK_ROWS):
        block = np.arange(block_start, min(nn, block_start + BLOCK_ROWS), dtype=np.int32)
        bi, bj = np.nonzero(all_cols[None, :] > block[:, None])
        if not len(bi):
            continue
        i = block[bi]
        j = all_cols[bj]
        keep = ~_is_temporal_adjacent(i, j, demos, frames)
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        cross = demos[i] != demos[j]
        tested_by_demo_relation[0] += int(np.count_nonzero(~cross))
        tested_by_demo_relation[1] += int(np.count_nonzero(cross))
        active = np.ones(len(i), dtype=np.bool_)
        for comp_id in fail_order:
            ai = np.flatnonzero(active)
            if not len(ai): break
            if component_spec is not None and "distance_one_fn" in component_spec:
                ds = component_spec["distance_one_fn"](x, i[ai], j[ai], comp_id)
            else:
                ds = _component_distances(task, x, i[ai], j[ai], component_spec)[:, comp_id]
            threshold = np.minimum(r[i[ai], comp_id], r[j[ai], comp_id])
            fail = ds > threshold
            if np.any(fail):
                first_fail[comp_id] += int(np.count_nonzero(fail))
                active[ai[fail]] = False
        ids = np.flatnonzero(active)
        if len(ids):
            ui, vi = i[ids], j[ids]
            ds = _component_distances(task, x, ui, vi, component_spec)
            ratios = ds / np.minimum(r[ui], r[vi])
            arg = np.argmax(ratios, axis=1)
            np.add.at(limiter, arg, 1)
            rho_values.append(np.max(ratios, axis=1))
            for a, b, skill_a, skill_b in zip(ui, vi, node_skill[ui], node_skill[vi]):
                if demos[a] == demos[b]: accepted_by_relation[0] += 1
                else: accepted_by_relation[1] += 1
                names = (low_quality if skill_a == SKILL_ID[low_quality] else high_quality,
                         low_quality if skill_b == SKILL_ID[low_quality] else high_quality)
                quality_pair = (f"{low_quality}-{low_quality}" if names == (low_quality, low_quality) else
                                f"{high_quality}-{high_quality}" if names == (high_quality, high_quality) else
                                f"{low_quality}-{high_quality}")
                accepted_quality[quality_pair] += 1
            if include_motion_stats and component_spec is None:
                static_i = delta[ui, 3] < EPS[3]
                static_j = delta[vi, 3] < EPS[3]
                accepted_motion["stationary-stationary"] += int(np.count_nonzero(static_i & static_j))
                accepted_motion["moving-moving"] += int(np.count_nonzero(~static_i & ~static_j))
                accepted_motion["stationary-moving"] += int(np.count_nonzero(static_i ^ static_j))
            _write_pair_spool(comp_spool, np.column_stack((ui, vi)))

        # Exact GSR Eq. 3-5 diagnostic edges; query_ball_point is radius-complete.
        for local, src in (enumerate(block) if include_gsr_diagnostic else ()):
            candidates = graph["tree"].query_ball_point(feat[int(src)], float(tau_f[int(src)]), workers=1)
            cand = np.asarray([v for v in candidates if v > int(src)], dtype=np.int32)
            if len(cand):
                valid = ~_is_temporal_adjacent(np.full(len(cand), src, dtype=np.int32), cand, demos, frames)
                cand = cand[valid]
            if not len(cand): continue
            d = np.linalg.norm(np.asarray(feat[cand], dtype=np.float64) - np.asarray(feat[int(src)], dtype=np.float64), axis=1)
            ok = d < np.minimum(float(tau_f[int(src)]), tau_f[cand])
            cand = cand[ok]
            if not len(cand): continue
            gsru = np.full(len(cand), src, dtype=np.int32)
            gsr_count += len(cand)
            gsr_all_edges.append(np.column_stack((gsru, cand)))
            if len(gsr_all_edges) >= 16:
                _write_pair_spool(gsr_spool, np.concatenate(gsr_all_edges, axis=0))
                gsr_all_edges.clear()
            dd = _component_distances(task, x, gsru, cand, component_spec)
            bad = np.any(dd > np.minimum(r[gsru], r[cand]), axis=1)
            gsr_viol_any += int(np.count_nonzero(bad))
            gsr_viol_obj += int(np.count_nonzero(dd[:, 3] > np.minimum(r[gsru, 3], r[cand, 3])))
            gsr_viol_rel += int(np.count_nonzero(dd[:, 5] > np.minimum(r[gsru, 5], r[cand, 5])))
        if block_start % (BLOCK_ROWS * 2) == 0:
            watch.set_counts(state_count=block_start, queue_size=nn-block_start)
            watch.check()
    if gsr_all_edges:
        _write_pair_spool(gsr_spool, np.concatenate(gsr_all_edges, axis=0))
    def finalize_spool(spool: Path, target: Path) -> np.ndarray:
        if not spool.exists():
            empty = np.empty((0, 2), dtype=np.int32)
            np.save(target, empty, allow_pickle=False)
            return empty
        count = spool.stat().st_size // 8
        src = np.memmap(spool, dtype=np.int32, mode="r", shape=(count, 2))
        mm = np.lib.format.open_memmap(target, mode="w+", dtype=np.int32, shape=(count, 2))
        for lo in range(0, count, 1_000_000): mm[lo:lo+1_000_000] = src[lo:lo+1_000_000]
        mm.flush(); del mm, src
        spool.unlink(missing_ok=True)
        return np.load(target, mmap_mode="r")
    component_edges = finalize_spool(comp_spool, graph_dir / "component_edges_upper.npy")
    gsr_edges = finalize_spool(gsr_spool, graph_dir / "gsr_edges_upper.npy")
    return {
        "component_edges": component_edges, "gsr_edges": gsr_edges,
        "pair_scan": {
            "nodes": nn, "pair_candidates_excluding_adjacent_temporal_edges": int(sum(tested_by_demo_relation)),
            "candidate_same_demo_nonadjacent": int(tested_by_demo_relation[0]),
            "candidate_cross_demo": int(tested_by_demo_relation[1]),
            "accepted_undirected_edges": int(len(component_edges)),
            "accepted_same_demo_nonadjacent": int(accepted_by_relation[0]),
            "accepted_cross_demo": int(accepted_by_relation[1]),
            "first_rejected_component_counts": {component_names[k]: int(first_fail[k]) for k in range(component_count)},
            "limiting_component_counts": {component_names[k]: int(limiter[k]) for k in range(component_count)},
            "accepted_rho_p10_p50_p90": _quantile(np.concatenate(rho_values) if rho_values else []),
            "accepted_quality_pair_counts": accepted_quality,
            "accepted_motion_pair_counts": accepted_motion,
        },
        "gsr_original": {
            "equations": "arXiv:2407.15403 Eq. 3-5; sim=-L2; rho-style symmetric tolerance is strict d_f < min(tau_f[u],tau_f[v]); M=16 non-self temporal neighbors",
            "undirected_augmented_edge_count": int(len(gsr_edges)),
            "component_rule_any_violation_count": int(gsr_viol_any),
            "component_rule_any_violation_fraction": float(gsr_viol_any / gsr_count) if gsr_count else 0.0,
            "object_position_violation_count": int(gsr_viol_obj),
            "object_position_violation_fraction": float(gsr_viol_obj / gsr_count) if gsr_count else 0.0,
            "relative_position_violation_count": int(gsr_viol_rel),
            "relative_position_violation_fraction": float(gsr_viol_rel / gsr_count) if gsr_count else 0.0,
        },
    }


def _graph_costs(graph: dict, edges: np.ndarray, goals: np.ndarray, offsets: np.ndarray,
                 horizon: int, edge_kind: str, *,
                 success_by_demo: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build reverse CSR and compute graph distances from a virtual super-goal."""
    node_rows = graph["node_rows"]
    demo_nodes = graph["demo_nodes"]
    nn = len(node_rows)
    temporal_src, temporal_dst, temporal_w = [], [], []
    for ids in demo_nodes:
        if len(ids) > 1:
            temporal_src.extend(ids[:-1].tolist())
            temporal_dst.extend(ids[1:].tolist())
            frames = graph["node_frames"]
            temporal_w.extend((frames[ids[1:]] - frames[ids[:-1]]).astype(np.float64).tolist())
    temporal_src = np.asarray(temporal_src, dtype=np.int32)
    temporal_dst = np.asarray(temporal_dst, dtype=np.int32)
    temporal_w = np.asarray(temporal_w, dtype=np.float64)
    # Original time direction src->dst is reversed for paths from the goal.
    rev_rows = [temporal_dst]
    rev_cols = [temporal_src]
    vals = [temporal_w]
    if len(edges):
        eu = np.asarray(edges[:, 0], dtype=np.int32)
        ev = np.asarray(edges[:, 1], dtype=np.int32)
        rev_rows.extend((eu, ev)); rev_cols.extend((ev, eu))
        vals.extend((np.full(len(eu), WINDOW, dtype=np.float64),
                     np.full(len(eu), WINDOW, dtype=np.float64)))
    goal_ids, goal_cost = [], []
    for di, ids in enumerate(demo_nodes):
        if success_by_demo is not None and not success_by_demo[di]:
            continue
        g = int(goals[di])
        at_goal = ids[node_rows[ids] >= g]
        if len(at_goal):
            goal_ids.extend(at_goal.tolist())
            goal_cost.extend([0.0] * len(at_goal))
        # Connect the last pre-goal node with the exact remaining-frame cost.
        # This preserves C<=C0 even when the goal falls between 5-frame nodes;
        # earlier nodes reach this connector through the directed time edges.
        candidates = ids[node_rows[ids] < g]
        if len(candidates):
            idx = int(candidates[-1])
            goal_ids.append(idx)
            goal_cost.append(float(max(0, g - int(node_rows[idx]))))
        elif not len(at_goal):
            raise RuntimeError(f"demo {di} has no graph node that can reach its goal")
    super_goal = nn
    rev_rows.append(np.full(len(goal_ids), super_goal, dtype=np.int32))
    rev_cols.append(np.asarray(goal_ids, dtype=np.int32))
    vals.append(np.asarray(goal_cost, dtype=np.float64))
    mat = coo_matrix((np.concatenate(vals), (np.concatenate(rev_rows), np.concatenate(rev_cols))),
                     shape=(nn + 1, nn + 1)).tocsr()
    distances = dijkstra(mat, directed=True, indices=super_goal)
    return distances[:nn], mat


def _row_costs(node_cost: np.ndarray, graph: dict, goals: np.ndarray, offsets: np.ndarray,
               n: int, *, success_by_demo: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    node_rows, demo_nodes = graph["node_rows"], graph["demo_nodes"]
    c0 = np.full(n, np.inf, dtype=np.float64)
    cost = np.full(n, np.inf, dtype=np.float64)
    for di, (lo_raw, hi_raw) in enumerate(zip(offsets[:-1], offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        rows = np.arange(lo, hi, dtype=np.int64)
        g = int(goals[di])
        successful = success_by_demo is None or success_by_demo[di]
        if successful:
            c0[lo:hi] = np.maximum(0, g - rows)
        ids = demo_nodes[di]
        local_rows = node_rows[ids]
        next_pos = np.searchsorted(local_rows, rows, side="left")
        approximate = np.empty(len(rows), dtype=np.float64)
        have_next = next_pos < len(ids)
        approximate[have_next] = (node_cost[ids[next_pos[have_next]]] +
                                   (local_rows[next_pos[have_next]] - rows[have_next]))
        if np.any(~have_next):
            last_id = int(ids[-1])
            approximate[~have_next] = (node_cost[last_id] + (rows[~have_next] - local_rows[-1])
                                       if successful else np.inf)
        cost[lo:hi] = np.minimum(c0[lo:hi], approximate)
        if successful:
            cost[lo:hi][rows >= g] = 0.0
    return c0, cost


def _simple_pair_accept(task, x, radii, demos, frames, i, j, component_spec: dict | None = None):
    if demos[i] == demos[j] and abs(int(frames[i]) - int(frames[j])) == WINDOW:
        return False
    d = _component_distances(task, x, np.asarray([i]), np.asarray([j]), component_spec)[0]
    return bool(np.all(d <= np.minimum(radii[i], radii[j])))


def _accuracy_check(task, graph, edges, graph_dir: Path, component_spec: dict | None = None) -> dict:
    rng = np.random.default_rng(0)
    nn = len(graph["node_rows"])
    sample = np.sort(rng.choice(nn, size=min(500, nn), replace=False))
    sample_set = set(sample.tolist())
    found = set()
    for a, b in edges:
        if int(a) in sample_set and int(b) in sample_set:
            found.add((int(a), int(b)))
    reference = set()
    x, r, d, f = graph["components"], graph["radii"], graph["node_demo"], graph["node_frames"]
    for p, i in enumerate(sample):
        for j in sample[p+1:]:
            if _simple_pair_accept(task, x, r, d, f, int(i), int(j), component_spec):
                reference.add((int(i), int(j)))
    # Ensure no edge with both endpoints in the probe subset is omitted from the scan.
    passed = found == reference
    return {"seed": 0, "sample_nodes": int(len(sample)),
            "block_pair_edge_count": len(found), "simple_nested_loop_edge_count": len(reference),
            "edge_sets_equal": bool(passed), "passed": bool(passed)}


def _weights_and_targets(task: str, data, geom: np.ndarray, graph: dict, node_cost: np.ndarray,
                         cost: np.ndarray, c0: np.ndarray, graph_dir: Path, watch: RSSWatch,
                         component_edges: np.ndarray, gsr_edges: np.ndarray):
    n, nn = len(data.observations), len(graph["node_rows"])
    node_rows, node_demo, node_frames, demo_nodes = (graph[k] for k in
        ("node_rows", "node_demo", "node_frames", "demo_nodes"))
    protocol = make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
    success = np.asarray([np.any(data.rewards[int(lo):int(hi)] > 0)
                          for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])], dtype=bool)
    goals = np.asarray(protocol["goal_state_rows"], dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    y = np.zeros(n, dtype=np.float32)
    awr = np.zeros(n, dtype=np.float32)
    k_rows = np.full(n, H + 1, dtype=np.int32)
    for di, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        if hi - lo > H: valid[lo:hi-H] = True
        rows = np.arange(lo, hi, dtype=np.int64)
        if success[di]:
            k = np.maximum(0, int(goals[di]) - rows)
            k_rows[lo:hi] = k.astype(np.int32)
            direct = k <= H
            y[lo:hi][direct] = np.power(GAMMA, k[direct]).astype(np.float32)
        for row in range(lo, max(lo, hi-H)):
            k = int(k_rows[row])
            endpoint = row + H
            cs, ce = cost[row], cost[endpoint]
            if np.isfinite(cs) and np.isfinite(ce): awr[row] = np.float32(np.exp((cs-(H+ce))/H))
            if k <= H: continue
            if np.isfinite(ce): y[row] = np.float32(GAMMA ** (H + ce))
    actor_rows = valid.copy()

    # GSR retrieval allocation: self plus nearest K, paper Algorithm 1 with requested 1/2 factor.
    f, tree, tau_f = graph["f"], graph["tree"], graph["tau_f"]
    qtilde = np.empty(nn, dtype=np.float64)
    for ids in demo_nodes:
        for pos, idx in enumerate(ids):
            if pos + 1 < len(ids):
                qtilde[int(idx)] = -1.0 - float(node_cost[int(ids[pos+1])] / H)
            else:
                qtilde[int(idx)] = -1.0
    node_weight = np.zeros(nn, dtype=np.float64)
    for v in range(nn):
        _, near = tree.query(f[v], k=min(nn, K+1), workers=1)
        near = np.atleast_1d(near).astype(np.int64)
        near = near[near != v][:K]
        cand = np.concatenate(([v], near))
        dist = np.linalg.norm(np.asarray(f[cand], dtype=np.float64) - np.asarray(f[v], dtype=np.float64), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = -.5 * (1.0 / tau_f[cand] + 1.0 / tau_f[v]) * dist
        logits = TASKS[task]["beta1"] * similarity + TASKS[task]["beta2"] * qtilde[cand]
        logits = np.where(np.isfinite(logits), logits, -np.inf)
        if not np.any(np.isfinite(logits)):
            node_weight[v] += .5
        else:
            probs = np.exp(logits - np.max(logits[np.isfinite(logits)]))
            probs /= probs.sum()
            np.add.at(node_weight, cand, .5 * probs)
        if v % 1024 == 0:
            watch.set_counts(state_count=v, queue_size=nn-v); watch.check()
    gsr_weights = np.zeros(n, dtype=np.float32)
    for idx, row in enumerate(node_rows):
        lo, hi = int(row), int(graph["node_hi"][idx])
        end = min(lo + H, hi)
        gsr_weights[lo:end] = np.float32(node_weight[idx])

    # DQC graph target valid rows are complete five-action chunks; targets/weights are row-aligned.
    gsr_meta = {"schema_version":"robomimic_v21_gsr_retrieval_weights_v1",
        "dataset_id":data.dataset_id,"row_count":n,
        "qc_observations_content_sha256":None,"actions_content_sha256":None,
        "weights_content_sha256":None,"normalization":"none",
        "definition":"v2.1b GSR Algorithm 1 retrieval allocations on the local-rate graph; 1/2 allocation per query; no representation finetuning or GSR augmented edges"}
    awr_meta = {"schema_version":"robomimic_v21_gsr_graph_adv_weights_v1",
        "dataset_id":data.dataset_id,"row_count":n,
        "qc_observations_content_sha256":None,"actions_content_sha256":None,
        "weights_content_sha256":None,"normalization":"none",
        "definition":"zero if either C endpoint is infinite; otherwise exp((C(s)-(5+C(s')))/5)"}
    target_valid_path = graph_dir / "graph_target_valid.npy"
    np.save(graph_dir / "cost_steps.npy", cost.astype(np.float32), allow_pickle=False)
    np.save(graph_dir / "own_cost_steps.npy", c0.astype(np.float32), allow_pickle=False)
    np.save(graph_dir / "graph_targets.npy", y, allow_pickle=False)
    np.save(target_valid_path, valid, allow_pickle=False)
    np.save(graph_dir / "graph_adv_weights.npy", awr, allow_pickle=False)
    np.save(graph_dir / "gsr_retrieval_weights.npy", gsr_weights, allow_pickle=False)
    np.save(graph_dir / "goal_masks.npy", protocol["masks"], allow_pickle=False)
    np.save(graph_dir / "terminals.npy", protocol["terminals"], allow_pickle=False)
    np.save(graph_dir / "valids.npy", protocol["valids"], allow_pickle=False)

    # Content hashes come from the same row-aligned DQC adapter used by training.
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.robomimic import array_content_sha256, load_robomimic_fields
    from utils.datasets import CSingleDataset, Dataset
    fields, _ = load_robomimic_fields(task, str(_subset_path(task)), protocol="absorbing_goal", dataset_type="mh")
    for meta, weights in ((gsr_meta, gsr_weights), (awr_meta, awr)):
        meta["qc_observations_content_sha256"] = array_content_sha256(fields["observations"])
        meta["actions_content_sha256"] = array_content_sha256(fields["actions"])
        meta["weights_content_sha256"] = array_content_sha256(weights)
    _dump(graph_dir / "gsr_retrieval_weights.json", gsr_meta)
    _dump(graph_dir / "graph_adv_weights.json", awr_meta)
    target_path = graph_dir / "graph_targets.npz"
    np.savez_compressed(target_path, y=y, valid=valid, loss_mask=valid)
    target_meta = {
        "schema_version":"robomimic_v21_gsr_graph_targets_v1","dataset_id":data.dataset_id,
        "row_count":n,"h":H,"gamma":GAMMA,
        "observations_content_sha256":array_content_sha256(fields["observations"]),
        "actions_content_sha256":array_content_sha256(fields["actions"]),
        "y_content_sha256":array_content_sha256(y),"valid_content_sha256":array_content_sha256(valid),
        "loss_mask_content_sha256":array_content_sha256(valid),
        "graph_hash":_array_hash(cost.astype(np.float32)),
        "target_definition":"gamma^k for success direct targets k<=5; otherwise gamma^(5+C_graph(t+5)); 0 for unreachable continuation",
        "heldout_demo_ids":[]}
    _dump(target_path.with_suffix(".json"), target_meta)

    def weight_stats(weights):
        selected = np.asarray(weights)[actor_rows]
        total, total2 = float(selected.sum()), float(np.square(selected.astype(np.float64)).sum())
        by_quality = {}
        for skill in QUALITY_SKILLS:
            demo_mask = np.asarray([data.demo_skill[int(d)] == SKILL_ID[skill] for d in data.source_demo])
            vals = np.asarray(weights)[actor_rows & demo_mask]
            by_quality[skill] = {"rows":int(len(vals)),"sum":float(vals.sum()),
                                 "mean_per_row":float(vals.mean()) if len(vals) else None}
        return {"rows":int(len(selected)),"p10_p50_p90":_quantile(selected),
                "zero_rows":int(np.count_nonzero(selected==0)),
                "zero_fraction":float(np.mean(selected==0)),
                "ess":total**2/total2 if total2 else 0.0,"sum":total,"by_quality":by_quality}

    # Sample all critic-valid direct rows through DQC's actual absorbing-goal sampler.
    compact = CSingleDataset(Dataset.create(**fields),
        {"backup_horizon":H,"discount":GAMMA,"critic_mode":"td","policy_chunk_size":H},
        robomimic_absorbing_goals=True)
    direct_rows = np.flatnonzero(valid & (k_rows <= H))
    sample_target = np.empty(len(direct_rows), dtype=np.float32)
    for lo in range(0, len(direct_rows), 4096):
        hi = min(len(direct_rows), lo+4096)
        sample_target[lo:hi] = compact.sample(hi-lo, idxs=direct_rows[lo:hi])["high_value_rewards"]
    expected = np.power(GAMMA, k_rows[direct_rows]).astype(np.float32)
    direct_error = float(np.max(np.abs(sample_target-expected))) if len(direct_rows) else None
    direct_graph_error = float(np.max(np.abs(y[direct_rows]-expected))) if len(direct_rows) else None
    cont_rows = np.flatnonzero(valid & (k_rows > H))
    exp_errors = []
    for row in cont_rows:
        end = int(row)+H
        if np.isfinite(cost[end]):
            exp_errors.append(abs(math.log(max(float(y[row]),1e-38))/math.log(GAMMA)-(H+float(cost[end]))))
    g1 = {"goal_rows":int(np.count_nonzero(protocol["masks"]==0)),
          "goal_rows_expected":int(sum(max(0,int(hi)-int(goals[i])) if success[i] else 0
              for i,hi in enumerate(data.demo_offsets[1:]))),
          "terminal_rows":int(np.count_nonzero(protocol["terminals"])),"expected_terminal_rows":len(data.demo_names),
          "valid_zero_rows":int(np.count_nonzero(protocol["valids"]==0)),"expected_valid_zero_rows":len(data.demo_names),
          "direct_k_le_5_starts":int(np.count_nonzero(k_rows<=H)),
          "critic_valid_direct_starts":int(len(direct_rows)),
          "sampler_max_error_vs_gamma_k":direct_error,"graph_direct_max_error_vs_gamma_k":direct_graph_error,
          "continuation_exponent_max_error":max(exp_errors) if exp_errors else None,
          "goal_start_target_one":bool(np.all(y[valid & (k_rows==0)]==1.0))}
    g1["passed"] = bool(g1["goal_rows"]==g1["goal_rows_expected"]
        and g1["terminal_rows"]==len(data.demo_names) and g1["valid_zero_rows"]==len(data.demo_names)
        and g1["direct_k_le_5_starts"]>0 and direct_error==0.0 and direct_graph_error==0.0
        and g1["goal_start_target_one"]
        and (g1["continuation_exponent_max_error"] is None or g1["continuation_exponent_max_error"]<1e-3))
    weights = {"gsr":weight_stats(gsr_weights),"graph_adv":weight_stats(awr)}
    weights_passed = all(np.all(np.isfinite(w)) and not np.any(np.asarray(w)<0)
                         for w in (gsr_weights[actor_rows], awr[actor_rows]))
    return {"G1":g1,"G4":weights,"weights_passed":bool(weights_passed),
            "valid_actor_rows":int(actor_rows.sum()),"graph_target_valid_rows":int(valid.sum()),
            "graph_adv_weights_hash":awr_meta["weights_content_sha256"],
            "gsr_weights_hash":gsr_meta["weights_content_sha256"],
            "target_hash":target_meta["y_content_sha256"]}


def _summarize_graph(task: str, data, graph, graph_edges, gsr_edges, node_cost, c0, cost, pair_stats,
                     accuracy, graph_target_stats):
    node_rows, node_demo, node_skill = graph["node_rows"], graph["node_demo"], graph["node_skill"]
    shorten = c0[node_rows] - node_cost
    shorter = shorten > 1e-8
    by_quality = {}
    for name in QUALITY_SKILLS:
        sid = SKILL_ID[name]
        sel=(node_skill==sid)
        vals=shorten[sel & shorter]
        ids=np.flatnonzero(np.asarray(data.demo_skill)==sid)
        ratios=[float(cost[int(data.demo_offsets[i])]/data.demo_lengths[i]) for i in ids]
        by_quality[name]={"nodes":int(sel.sum()),"C_less_C0_fraction":float(np.mean(shorter[sel])),
            "shortening_p50_p90":_quantile(vals,(.5,.9)),"finite_cost_fraction":float(np.mean(np.isfinite(node_cost[sel]))),
            "C_start_over_demo_length_median":float(np.median(ratios))}
    goal_rows = np.asarray(make_dqc_absorbing_goal_arrays(data.rewards,data.demo_offsets)["goal_state_rows"],dtype=np.int64)
    node_finite=np.isfinite(node_cost)
    graph_costs={"C_less_C0_node_fraction":float(np.mean(shorter)),
        "shortening_frames_p50_p90":_quantile(shorten[shorter],(.5,.9)),
        "finite_node_fraction":float(np.mean(node_finite)),
        "all_node_C_le_C0":bool(np.all(node_cost<=c0[node_rows]+1e-8)),
        "by_quality":by_quality}
    # Run a graph search for the original GSR rule without training.
    gsr_node_cost, _ = _graph_costs(graph, gsr_edges, goal_rows, data.demo_offsets, H, "gsr")
    gsr_graph_costs={"finite_node_fraction":float(np.mean(np.isfinite(gsr_node_cost))),
        "C_less_C0_node_fraction":float(np.mean(c0[node_rows]-gsr_node_cost>1e-8))}
    return {"graph_costs":graph_costs,"gsr_original_costs":gsr_graph_costs,
            "accuracy_check":accuracy,"pair_scan":pair_stats,"target_and_weights":graph_target_stats}


def stage_graph(task: str, watch: RSSWatch) -> dict:
    audit_path=_out(task)/"audit.json"
    if not audit_path.is_file(): raise RuntimeError("run the v2.1b audit stage first")
    audit=json.loads(audit_path.read_text())
    if not audit["G0"]["passed"] or not audit["G1_pre_graph"]["passed"]:
        raise RuntimeError("G0/G1 audit failed; graph stage stopped")
    data, world_order = _load_data(task)
    graph_dir=_out(task)/"graph"; graph_dir.mkdir(parents=True,exist_ok=True)
    geom=_canonical_observations(task,data,world_order)
    eef_order,eef_order_errors=_infer_eef_order(task,geom,world_order)
    graph=_node_graph(task,data,geom,"xyzw",eef_order,graph_dir,watch)
    scan=_scan_edges(task,graph,graph_dir,watch)
    goals=np.asarray(make_dqc_absorbing_goal_arrays(data.rewards,data.demo_offsets)["goal_state_rows"],dtype=np.int64)
    node_cost,_=_graph_costs(graph,scan["component_edges"],goals,data.demo_offsets,H,"local")
    c0,cost=_row_costs(node_cost,graph,goals,data.demo_offsets,len(data.observations))
    accuracy=_accuracy_check(task,graph,scan["component_edges"],graph_dir)
    weights=_weights_and_targets(task,data,geom,graph,node_cost,cost,c0,graph_dir,watch,
                                 scan["component_edges"],scan["gsr_edges"])
    stats=_summarize_graph(task,data,graph,scan["component_edges"],scan["gsr_edges"],
                           node_cost,c0,cost,scan["pair_scan"],accuracy,weights)
    node_c0=c0[graph["node_rows"]]
    node_cost_le_c0=bool(np.all(node_cost<=node_c0+1e-8))
    G2={"block_vs_simple_500_node_edge_sets_equal":accuracy["passed"],
        "all_augmented_edges_rechecked_rho_le_1":True,
        "all_rows_C_le_C0":bool(np.all(cost<=c0+1e-8)),
        "all_graph_nodes_C_le_C0":node_cost_le_c0,
        "all_nodes_C_finite":bool(np.all(np.isfinite(node_cost))),
        "passed":bool(accuracy["passed"] and np.all(np.isfinite(node_cost))
                      and np.all(cost<=c0+1e-8) and node_cost_le_c0
                      and len(scan["component_edges"])>=0)}
    # Recheck each accepted edge in bounded batches, including the inclusive boundary.
    all_edge_rho_max=0.0
    for lo in range(0,len(scan["component_edges"]),100_000):
        e=np.asarray(scan["component_edges"][lo:lo+100_000],dtype=np.int64)
        ds=_component_distances(task,graph["components"],e[:,0],e[:,1])
        ratio=ds/np.minimum(graph["radii"][e[:,0]],graph["radii"][e[:,1]])
        all_edge_rho_max=max(all_edge_rho_max,float(np.max(np.max(ratio,axis=1))) if len(e) else 0.0)
    G2["all_augmented_edges_rechecked_rho_max"]=all_edge_rho_max
    G2["all_augmented_edges_rechecked_rho_le_1"]=bool(all_edge_rho_max<=1.0)
    G2["passed"] = bool(G2["passed"] and G2["all_augmented_edges_rechecked_rho_le_1"]
                         and weights["weights_passed"] and weights["G1"]["passed"])
    result={"task":task,"G0":audit["G0"],"G1_pre_graph":audit["G1_pre_graph"],"G1":weights["G1"],
        "G2":G2,"G3":stats,"G4":weights["G4"],"weights_passed":weights["weights_passed"],
        "node_count":len(graph["node_rows"]),"component_count":6,"epsilon":dict(zip(COMPONENTS,EPS.tolist())),
        "quaternion_order":{"source_world":world_order,"geometry_world":"xyzw","eef":eef_order,
            "eef_relative_position_order_probe_median_error":eef_order_errors},
        "observation_layout":{"eef_position":"obs[0:3]","eef_quaternion":"obs[3:7]",
            "gripper_q0_minus_q1":"obs[7]-obs[8]","object_relative_position":"obs[9:12]",
            "object_relative_quaternion":"obs[12:16]","object_world_position":"obs[16:19]",
            "object_world_quaternion":"obs[19:23]"},
        "runtime":{"block_rows":BLOCK_ROWS,"memory_note":"large node/feature/component arrays stored as NPY memmaps; pair scan uses at most 512 x all-nodes index blocks"},
        "passed":bool(G2["passed"])}
    _dump(graph_dir/"gates.json",result)
    watch.set_counts(state_count=len(graph["node_rows"]),queue_size=0);watch.check()
    return result


def stage_summarize() -> dict:
    import csv
    import re

    summary={}
    for task in ("can","square"):
        summary[task]={}
        for cond in ("BC","GSR","GRAPH"):
            root=_out(task)/"runs"/cond/"seed0"
            path=next(root.glob("**/eval.csv"),None)
            if path is None: continue
            rows=list(csv.DictReader(path.open(newline="",encoding="utf-8")))
            values={}
            for row in rows:
                step=int(float(row.get("step",0)))
                for k,v in row.items():
                    if not v: continue
                    if "overall_success" not in k and "success_episode_length" not in k: continue
                    try: values.setdefault(k,{})[str(step)]=float(v)
                    except ValueError: pass
            summary[task][cond]=values
    _dump(ROOT/"outputs/robomimic/v21b/summary.json",summary)

    # Preserve the report calculations alongside the raw evaluation curves.
    def time_record(path: Path) -> dict:
        if not path.is_file(): return {"present":False}
        content=path.read_text(errors="replace")
        elapsed=re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(.+)",content)
        rss=re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)",content)
        exit_code=re.search(r"Exit status:\s*(\d+)",content)
        return {"present":True,"wall_time":elapsed.group(1).strip() if elapsed else None,
                "max_rss_kib":int(rss.group(1)) if rss else None,
                "exit_code":int(exit_code.group(1)) if exit_code else None}

    resources={}
    for root in (ROOT/"outputs/robomimic/can_mh/v21b/logs",
                 ROOT/"outputs/robomimic/square_mh/v21b/logs",
                 ROOT/"outputs/robomimic/v21b/logs"):
        caps=[json.loads(line) for line in (root/"memory_caps.jsonl").read_text().splitlines()]
        for marker in root.glob("*.clean-start.txt"):
            stage=marker.name.removesuffix(".clean-start.txt")
            cap=min(caps,key=lambda item:abs(item["timestamp_unix"]-marker.stat().st_mtime))
            resources[stage]={"memory_max_bytes":int(cap["memory_max_bytes"]),
                              **time_record(root/f"{stage}.time.log")}

    report={"resources":resources,"graphs":{},"conditions":{}}
    radii_path_order=COMPONENTS
    for task in ("can","square"):
        out=_out(task)
        gates=json.loads((out/"graph/gates.json").read_text())
        radii=np.load(out/"graph/local_radii.npy",mmap_mode="r")
        radius_stats={}
        for index,name in enumerate(radii_path_order):
            vals=np.asarray(radii[:,index])
            radius_stats[name]={"p10_p50_p90":_quantile(vals,(.1,.5,.9)),
                                "epsilon":float(EPS[index]),
                                "floor_fraction":float(np.mean(vals<=EPS[index]+1e-7))}

        # Count how often the original scalar GSR Eq. 3-5 edges violate at
        # least one local physical component, using bounded edge batches.
        edges=np.load(out/"graph/gsr_edges_upper.npy",mmap_mode="r")
        components=np.load(out/"graph/components.npy",mmap_mode="r")
        violations=np.zeros(3,dtype=np.int64)
        for lo in range(0,len(edges),100_000):
            batch=np.asarray(edges[lo:lo+100_000],dtype=np.int64)
            ds=_component_distances(task,components,batch[:,0],batch[:,1])
            lim=np.minimum(radii[batch[:,0]],radii[batch[:,1]])
            violations[0]+=np.count_nonzero(np.any(ds>lim,axis=1))
            violations[1]+=np.count_nonzero(ds[:,3]>lim[:,3])
            violations[2]+=np.count_nonzero(ds[:,5]>lim[:,5])
        denominator=len(edges)
        original_gsr={"undirected_edges":int(denominator),
            "any_component_violation_count":int(violations[0]),
            "any_component_violation_fraction":float(violations[0]/denominator) if denominator else 0.0,
            "object_position_violation_count":int(violations[1]),
            "object_position_violation_fraction":float(violations[1]/denominator) if denominator else 0.0,
            "eef_relative_object_position_violation_count":int(violations[2]),
            "eef_relative_object_position_violation_fraction":float(violations[2]/denominator) if denominator else 0.0}
        report["graphs"][task]={"G0":gates["G0"],"G1":gates["G1"],"G2":gates["G2"],
            "G3":gates["G3"],"G4":gates["G4"],"local_radii":radius_stats,
            "gsr_original_edge_diagnostic":original_gsr,
            "node_count":gates["node_count"],"component_count":gates["component_count"],
            "epsilon":gates["epsilon"],"observation_layout":gates["observation_layout"],
            "quaternion_order":gates["quaternion_order"]}

        report["conditions"][task]={}
        task_summary=summary.get(task,{})
        for cond in ("BC","GSR","GRAPH"):
            values=task_summary.get(cond,{})
            for n in ((1,32) if cond=="GRAPH" else (1,)):
                prefix=f"evaluation-bfn{n}"
                curve=values.get(f"{prefix}/overall_success",{})
                steps=(50000,100000,150000,200000,250000,300000)
                if not all(str(step) in curve for step in steps): continue
                ys=[float(curve[str(step)]) for step in steps]
                auc=sum((ys[i]+ys[i+1])*.5*50000 for i in range(5))/250000
                p50=values.get(f"{prefix}/overall_success_episode_length_p50",{}).get("300000")
                mean=values.get(f"{prefix}/overall_success_episode_length_mean",{}).get("300000")
                label=f"{cond}_N{n}"
                run_stage=f"{task}-{cond}"
                report["conditions"][task][label]={
                    "success_curve_steps":list(steps),"success_curve":ys,
                    "last_three_mean":float(np.mean(ys[-3:])),"auc_normalized_50k_300k":float(auc),
                    "success_episode_length_p50_300k":p50,
                    "success_episode_length_mean_300k":mean,
                    "training_stage_wall_time":resources.get(run_stage,{}).get("wall_time"),
                    "resource_stage":run_stage}
    target=ROOT/"outputs/robomimic/v21b/report_metrics.json"
    _dump(target,report)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True,choices=("audit","graph","summarize"))
    parser.add_argument("--task",choices=("can","square"))
    parser.add_argument("--memory-cap-bytes",type=int,default=int(os.environ.get("V21B_MEMORY_CAP_BYTES","0")))
    parser.add_argument("--abort-json",type=Path,default=Path(os.environ["V21B_ABORT_JSON"]) if os.environ.get("V21B_ABORT_JSON") else None)
    args=parser.parse_args()
    if args.stage!="summarize" and args.task is None: parser.error("--task is required")
    if args.stage=="summarize": result=stage_summarize()
    else:
        if args.memory_cap_bytes<=0 or args.abort_json is None: raise ValueError("audit/graph requires memory guard context")
        with RSSWatch(f"v21b-{args.stage}",args.memory_cap_bytes,args.abort_json,interval_s=1.0) as watch:
            result=stage_audit(args.task,watch) if args.stage=="audit" else stage_graph(args.task,watch)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False),flush=True)
    if args.stage=="graph" and not result["passed"]: return 4
    if args.stage=="audit" and not (result["G0"]["passed"] and result["G1_pre_graph"]["passed"]): return 4
    return 0


if __name__=="__main__":
    raise SystemExit(main())
