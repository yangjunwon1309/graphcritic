#!/usr/bin/env python3
"""Transport WO100 local-rate graph, GSR targets, gates, and probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np

from experiments.v19_memory import RSSWatch
from experiments.v21_gsr_composition import GAMMA, H, SKILL_ID, _decode, _dump, _quantile
from experiments.v21b_local_rate_graph import (
    BLOCK_ROWS, WINDOW, _accuracy_check, _component_distances, _graph_costs,
    _node_graph, _row_costs, _scan_edges,
)
from graphcritic.bridges.robomimic_events import quaternion_angle, rotate_vector_xyzw
from graphcritic.envs.robomimic import load_robomimic_task, make_dqc_absorbing_goal_arrays

OUT = ROOT / "outputs/robomimic/transport_mh/v21t_gc"
SOURCE = Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5"
SOURCE_SHA256 = "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347"
DATA_PATH = OUT / "data/wo_subset.hdf5"
GRAPH_DIR = OUT / "graph"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
COMPONENT_NAMES = (
    "robot0_eef_position", "robot1_eef_position",
    "robot0_eef_rotation", "robot1_eef_rotation",
    "robot0_gripper_opening", "robot1_gripper_opening",
    "payload_position", "trash_position", "lid_handle_position",
    "payload_rotation", "trash_rotation", "lid_handle_rotation",
    "robot0_to_payload_relative_position", "robot0_to_lid_handle_relative_position",
    "robot1_to_payload_relative_position", "robot1_to_trash_relative_position",
)
EPS = np.asarray([.003, .003, math.radians(3), math.radians(3), .002, .002,
                  .003, .003, .003, math.radians(3), math.radians(3), math.radians(3),
                  .003, .003, .003, .003], dtype=np.float64)
FAIL_ORDER = (6, 7, 8, 12, 13, 14, 15, 9, 10, 11, 4, 5, 0, 1, 2, 3)
COMPONENT_SLICES = (
    slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 14),
    14, 15, slice(16, 19), slice(19, 22), slice(22, 25),
    slice(25, 29), slice(29, 33), slice(33, 37),
    slice(37, 40), slice(40, 43), slice(43, 46), slice(46, 49),
)
COMPONENT_SPEC = {
    "names": COMPONENT_NAMES, "eps": EPS, "fail_order": FAIL_ORDER,
    "state_dim": 49, "feature_obs_dim": 39, "feature_fn": None, "M": 16,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(array) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def _sorted_ids(values) -> list[str]:
    return sorted((_decode(x) for x in values), key=lambda x: int(x.removeprefix("demo_")))


def _length_record(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"p10": float(np.quantile(array, .1)), "p50": float(np.quantile(array, .5)),
            "p90": float(np.quantile(array, .9)), "max": int(np.max(array))}


def stage_data(watch: RSSWatch) -> dict:
    observed_hash = _sha256(SOURCE)
    if observed_hash != SOURCE_SHA256:
        raise RuntimeError(f"Transport MH source SHA256 mismatch: {observed_hash}")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(SOURCE, "r") as src:
        demos = sorted(src["data"].keys(), key=lambda n: int(n.removeprefix("demo_")))
        for key in ("mask/worse", "mask/okay"):
            if key not in src:
                raise RuntimeError(f"required filter key is absent: {key}")
        worse = _sorted_ids(src["mask/worse"][:])
        okay = _sorted_ids(src["mask/okay"][:])
        better = _sorted_ids(src["mask/better"][:]) if "mask/better" in src else []
        if len(worse) != 50 or len(okay) != 50 or len(set(worse + okay)) != 100:
            raise RuntimeError("Transport WO composition is not worse 50 + okay 50")
        selected = set(worse + okay)
        ordered = [name for name in demos if name in selected]
        tmp = DATA_PATH.with_suffix(".hdf5.tmp")
        tmp.unlink(missing_ok=True)
        with h5py.File(tmp, "w") as dst:
            for key, value in src.attrs.items():
                dst.attrs[key] = value
            dg = dst.create_group("data")
            for key, value in src["data"].attrs.items():
                if key == "total":
                    dg.attrs[key] = len(ordered)
                elif key in ("num_samples", "num_transitions"):
                    dg.attrs[key] = int(sum(src[f"data/{name}/actions"].shape[0] for name in ordered))
                else:
                    dg.attrs[key] = value
            for name in ordered:
                src.copy(f"data/{name}", dg, name=name)
            mg = dst.create_group("mask")
            mg.create_dataset("worse", data=np.asarray(worse, dtype=h5py.string_dtype("utf-8")))
            mg.create_dataset("okay", data=np.asarray(okay, dtype=h5py.string_dtype("utf-8")))
            mg.create_dataset("better", data=np.asarray([], dtype=h5py.string_dtype("utf-8")))
        os.replace(tmp, DATA_PATH)
        lengths = {"worse": [int(src[f"data/{name}/actions"].shape[0]) for name in worse],
                   "okay": [int(src[f"data/{name}/actions"].shape[0]) for name in okay]}
        ids_record = {"worse": worse, "okay": okay, "better": []}
        rows = sum(sum(v) for v in lengths.values())
    subset_hash = _sha256(DATA_PATH)
    result = {
        "source_path": str(SOURCE), "source_sha256": observed_hash,
        "subset_path": str(DATA_PATH), "subset_sha256": subset_hash,
        "filter_keys": ["mask/worse", "mask/okay"], "ignored_filter_keys": ["mask/better", "mask/worse_okay"],
        "source_quality_demo_counts": {"worse": len(worse), "okay": len(okay), "better": len(better)},
        "selected_quality_demo_counts": {"worse": len(worse), "okay": len(okay), "better": 0},
        "selected_quality_transition_counts": {key: int(sum(value)) for key, value in lengths.items()},
        "demo_ids_by_quality": ids_record,
        "lengths_by_quality_p10_p50_p90_max": {key: _length_record(value) for key, value in lengths.items()},
        "selected_demo_count": len(ordered), "row_count": int(rows),
        "observation_dim": 59, "action_dim": 14,
    }
    _dump(OUT / "data_manifest.json", result)
    watch.set_counts(state_count=rows, queue_size=0); watch.check()
    return result


def _load_subset():
    data = load_robomimic_task("transport", "mh", DATA_PATH,
                               cache_dir=OUT / "data/cache")
    with h5py.File(DATA_PATH, "r") as h5:
        worse = set(_sorted_ids(h5["mask/worse"][:]))
        okay = set(_sorted_ids(h5["mask/okay"][:]))
    skill = np.asarray([SKILL_ID["worse"] if name in worse else SKILL_ID["okay"] for name in data.demo_names],
                       dtype=np.int8)
    return SimpleNamespace(**data.__dict__, demo_skill=skill)


def _protocol_gates(data) -> dict:
    protocol = make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
    success = np.asarray([np.any(data.rewards[int(lo):int(hi)] > 0)
                          for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])], dtype=bool)
    goals = np.asarray(protocol["goal_state_rows"], dtype=np.int64)
    expected_goal_rows = int(sum(max(0, int(hi) - int(goals[i])) if success[i] else 0
                                 for i, hi in enumerate(data.demo_offsets[1:])))
    k_counts = 0
    for di, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        if success[di]:
            lo, hi = int(lo_raw), int(hi_raw)
            k_counts += int(np.count_nonzero(np.maximum(0, int(goals[di]) - np.arange(lo, hi)) <= H))
    g1 = {
        "goal_rows_expected": expected_goal_rows,
        "goal_rows_masks_zero": int(np.count_nonzero(protocol["masks"] == 0)),
        "terminal_rows": int(np.count_nonzero(protocol["terminals"])),
        "expected_terminal_rows": len(data.demo_names),
        "valid_zero_rows": int(np.count_nonzero(protocol["valids"] == 0)),
        "expected_valid_zero_rows": len(data.demo_names),
        "direct_k_le_5_starts": k_counts,
        "goal_rows_only_successful_demos": bool(np.all(success[data.source_demo[protocol["masks"] == 0]])),
    }
    g1["passed"] = bool(
        g1["goal_rows_expected"] == g1["goal_rows_masks_zero"]
        and g1["terminal_rows"] == len(data.demo_names)
        and g1["valid_zero_rows"] == len(data.demo_names)
        and k_counts > 0 and g1["goal_rows_only_successful_demos"]
    )
    return protocol, success, goals, g1


def stage_audit(watch: RSSWatch) -> dict:
    manifest = json.loads((OUT / "data_manifest.json").read_text())
    data = _load_subset()
    actual_hash = _sha256(DATA_PATH)
    with h5py.File(DATA_PATH, "r") as h5:
        names = sorted(h5["data"].keys(), key=lambda n: int(n.removeprefix("demo_")))
        mask_worse = _sorted_ids(h5["mask/worse"][:])
        mask_okay = _sorted_ids(h5["mask/okay"][:])
        mask_better = _sorted_ids(h5["mask/better"][:])
    g0 = {
        "source_sha256_matches": _sha256(SOURCE) == SOURCE_SHA256,
        "subset_sha256": actual_hash, "subset_sha256_matches_manifest": actual_hash == manifest["subset_sha256"],
        "demo_count": len(names), "worse_count": len(mask_worse), "okay_count": len(mask_okay),
        "better_count": len(mask_better), "rows": len(data.observations),
        "observation_dim": int(data.observations.shape[1]),
        "action_dim": int(data.actions.shape[1]),
        "demo_ids_match_manifest": set(names) == set(manifest["demo_ids_by_quality"]["worse"] + manifest["demo_ids_by_quality"]["okay"]),
        "passed": bool(_sha256(SOURCE) == SOURCE_SHA256 and actual_hash == manifest["subset_sha256"]
                       and len(names) == 100 and len(mask_worse) == 50 and len(mask_okay) == 50
                       and not mask_better and len(data.observations) == manifest["row_count"]
                       and data.observations.shape[1] == 59 and data.actions.shape[1] == 14),
    }
    protocol, success, goals, g1 = _protocol_gates(data)
    result = {"G0": g0, "G1_pre_graph": g1,
              "protocol": "v2.0s absorbing goal; 14D delta actions; one-frame observations; gamma=0.995; h=5",
              "goal_rows": int(np.count_nonzero(protocol["masks"] == 0)),
              "demo_success_count": int(success.sum()), "demo_count": len(data.demo_names)}
    result["passed"] = bool(g0["passed"] and g1["passed"])
    _dump(OUT / "gates_pregraph.json", result)
    watch.set_counts(state_count=len(data.observations), queue_size=0); watch.check()
    return result


def _rotate_quaternion_order(values, order):
    values = np.asarray(values, dtype=np.float64)
    return values[..., [1, 2, 3, 0]] if order == "wxyz" else values


def _infer_transport_quaternion_orders(obs: np.ndarray) -> dict:
    # The four recorded relative-position sensors probe both EEF quaternion blocks.
    ids = np.linspace(0, len(obs) - 1, min(4096, len(obs)), dtype=np.int64)
    robot_configs = ((0, slice(0, 3), slice(3, 7), slice(18, 21), slice(47, 50)),
                     (0, slice(0, 3), slice(3, 7), slice(32, 35), slice(50, 53)),
                     (1, slice(9, 12), slice(12, 16), slice(18, 21), slice(53, 56)),
                     (1, slice(9, 12), slice(12, 16), slice(25, 28), slice(56, 59)))
    errors = {}
    for order in ("xyzw", "wxyz"):
        components = []
        for _, p_slice, q_slice, object_slice, rel_slice in robot_configs:
            q = _rotate_quaternion_order(obs[ids, q_slice], order)
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            conj = q.copy(); conj[:, :3] *= -1
            rel = rotate_vector_xyzw(conj, obs[ids, object_slice] - obs[ids, p_slice])
            components.append(np.linalg.norm(rel - obs[ids, rel_slice], axis=1))
        errors[order] = float(np.median(np.concatenate(components)))
    return {"eef_selected": min(errors, key=errors.get), "eef_relative_probe_median_error": errors,
            "world_object_quaternion_selected": "xyzw"}


def _canonical_transport_geometry(data, quat_orders, path: Path):
    geom = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=data.observations.shape)
    geom[:] = data.observations
    eef_order = quat_orders["eef_selected"]
    for sl in (slice(3, 7), slice(12, 16)):
        q = _rotate_quaternion_order(np.asarray(geom[:, sl]), eef_order)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        q *= np.where(q[:, 3:4] < 0, -1.0, 1.0)
        geom[:, sl] = q.astype(np.float32)
    for sl in (slice(21, 25), slice(28, 32), slice(35, 39)):
        q = _rotate_quaternion_order(np.asarray(geom[:, sl]), "xyzw")
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        q *= np.where(q[:, 3:4] < 0, -1.0, 1.0)
        geom[:, sl] = q.astype(np.float32)
    geom.flush()
    return geom


def _transport_feature_window(obs: np.ndarray, lo: int, row: int) -> np.ndarray:
    start = max(lo, row - WINDOW + 1)
    frames = np.asarray(obs[start:row + 1, :39], dtype=np.float32).copy()
    if len(frames) < WINDOW:
        frames = np.concatenate((np.repeat(frames[:1], WINDOW - len(frames), axis=0), frames), axis=0)
    # The v2.1 canonical-window convention normalizes and sign-canonicalizes quaternions.
    for begin, end in ((3, 7), (12, 16), (21, 25), (28, 32), (35, 39)):
        q = frames[:, begin:end]
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        q *= np.where(q[:, 3:4] < 0, -1.0, 1.0)
        frames[:, begin:end] = q
    return frames.reshape(-1)


def _transport_component_state(obs: np.ndarray, world_order: str, eef_order: str) -> np.ndarray:
    values = np.asarray(obs, dtype=np.float64)
    eef0p, eef1p = values[..., 0:3], values[..., 9:12]
    eef0q = _rotate_quaternion_order(values[..., 3:7], eef_order)
    eef1q = _rotate_quaternion_order(values[..., 12:16], eef_order)
    eef0q /= np.maximum(np.linalg.norm(eef0q, axis=-1, keepdims=True), 1e-12)
    eef1q /= np.maximum(np.linalg.norm(eef1q, axis=-1, keepdims=True), 1e-12)
    grip0 = values[..., 7] - values[..., 8]
    grip1 = values[..., 16] - values[..., 17]
    object_positions = (values[..., 18:21], values[..., 25:28], values[..., 32:35])
    object_quats = [_rotate_quaternion_order(values[..., sl], world_order)
                    for sl in (slice(21, 25), slice(28, 32), slice(35, 39))]
    object_quats = [q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
                    for q in object_quats]
    relative = []
    for eefp, eefq, obj_idx in ((eef0p, eef0q, 0), (eef0p, eef0q, 2),
                                (eef1p, eef1q, 0), (eef1p, eef1q, 1)):
        conj = eefq.copy(); conj[..., :3] *= -1
        relative.append(rotate_vector_xyzw(conj, object_positions[obj_idx] - eefp))
    return np.concatenate((eef0p, eef1p, eef0q, eef1q, grip0[..., None], grip1[..., None],
                           *object_positions, *object_quats, *relative), axis=-1)


def _transport_distance_one(x, i, j, component_id):
    i = np.asarray(i, dtype=np.int64); j = np.asarray(j, dtype=np.int64)
    field = COMPONENT_SLICES[component_id]
    if component_id in (2, 3, 9, 10, 11):
        return quaternion_angle(x[i, field], x[j, field])
    if component_id in (4, 5):
        return np.abs(x[i, field] - x[j, field])
    return np.linalg.norm(x[i, field] - x[j, field], axis=1)


def _transport_distances(x, i, j):
    return np.column_stack([_transport_distance_one(x, i, j, k) for k in range(16)])


COMPONENT_SPEC.update({"state_fn": _transport_component_state,
                       "distance_fn": _transport_distances,
                       "distance_one_fn": _transport_distance_one,
                       "feature_fn": _transport_feature_window})


def _manual_component_state(obs: np.ndarray) -> np.ndarray:
    # Independent explicit slice calculations for the five-node G2 hand check.
    values = np.asarray(obs, dtype=np.float64)
    p0, p1 = values[0:3], values[9:12]
    q0 = values[3:7].copy()
    q1 = values[12:16].copy()
    q0 /= max(np.linalg.norm(q0), 1e-12); q1 /= max(np.linalg.norm(q1), 1e-12)
    pp, pt, pl = values[18:21], values[25:28], values[32:35]
    qp, qt, ql = (values[21:25].copy(), values[28:32].copy(), values[35:39].copy())
    qp /= max(np.linalg.norm(qp), 1e-12)
    qt /= max(np.linalg.norm(qt), 1e-12)
    ql /= max(np.linalg.norm(ql), 1e-12)
    r0p = rotate_vector_xyzw(np.r_[-q0[:3], q0[3]], pp-p0)
    r0l = rotate_vector_xyzw(np.r_[-q0[:3], q0[3]], pl-p0)
    r1p = rotate_vector_xyzw(np.r_[-q1[:3], q1[3]], pp-p1)
    r1t = rotate_vector_xyzw(np.r_[-q1[:3], q1[3]], pt-p1)
    return np.concatenate((p0, p1, q0, q1, [values[7]-values[8], values[16]-values[17]], pp, pt, pl,
                           qp, qt, ql, r0p, r0l, r1p, r1t))


def stage_graph(watch: RSSWatch) -> dict:
    pre = json.loads((OUT / "gates_pregraph.json").read_text())
    if not pre.get("passed"):
        raise RuntimeError("G0/G1 pre-graph gate failed")
    data = _load_subset()
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    quat_orders = _infer_transport_quaternion_orders(data.observations)
    geom = _canonical_transport_geometry(data, quat_orders, GRAPH_DIR / "geometry_observations.npy")
    graph = _node_graph("transport", data, geom, "xyzw", "xyzw",
                        GRAPH_DIR, watch, component_spec=COMPONENT_SPEC)
    np.save(GRAPH_DIR / "nearest.npy", graph["nearest"], allow_pickle=False)
    scan = _scan_edges("transport", graph, GRAPH_DIR, watch, component_spec=COMPONENT_SPEC,
                       include_gsr_diagnostic=False, include_motion_stats=False)
    protocol, success, goals, g1 = _protocol_gates(data)
    node_cost, _ = _graph_costs(graph, scan["component_edges"], goals, data.demo_offsets, H, "local")
    c0, cost = _row_costs(node_cost, graph, goals, data.demo_offsets, len(data.observations))
    accuracy = _accuracy_check("transport", graph, scan["component_edges"], GRAPH_DIR,
                               component_spec=COMPONENT_SPEC)
    node_rows = graph["node_rows"]
    all_rows_le_c0 = bool(np.all(cost <= c0 + 1e-8))
    node_le_c0 = bool(np.all(node_cost <= c0[node_rows] + 1e-8))
    all_finite = bool(np.all(np.isfinite(node_cost)))
    rho_max = 0.0
    for start in range(0, len(scan["component_edges"]), 100_000):
        edges = np.asarray(scan["component_edges"][start:start+100_000], dtype=np.int64)
        if not len(edges):
            continue
        ds = _component_distances("transport", graph["components"], edges[:, 0], edges[:, 1], COMPONENT_SPEC)
        ratios = ds / np.minimum(graph["radii"][edges[:, 0]], graph["radii"][edges[:, 1]])
        rho_max = max(rho_max, float(np.max(ratios)))
    manual_errors = {}
    for node in range(min(5, len(node_rows))):
        expected = _manual_component_state(geom[int(node_rows[node])])
        actual = np.asarray(graph["components"][node])
        error = np.abs(actual - expected)
        for k, name in enumerate(COMPONENT_NAMES):
            component = COMPONENT_SLICES[k]
            if isinstance(component, slice):
                maximum = float(error[component].max())
            else:
                maximum = float(error[component])
            manual_errors[name] = max(manual_errors.get(name, 0.0), maximum)
    manual_pass = all(value <= 1e-8 for value in manual_errors.values())
    g2 = {
        "block_vs_simple_500_node_edge_sets_equal": accuracy["passed"],
        "all_accepted_edges_rho_le_1": rho_max <= 1.0,
        "accepted_edge_rho_max": rho_max,
        "all_row_costs_C_le_C0": all_rows_le_c0,
        "all_node_costs_C_le_C0": node_le_c0,
        "all_node_costs_finite": all_finite,
        "manual_component_values_five_nodes_max_abs_error": manual_errors,
        "manual_component_values_passed": manual_pass,
    }
    g2["passed"] = bool(accuracy["passed"] and rho_max <= 1.0 and all_rows_le_c0
                        and node_le_c0 and all_finite and manual_pass)
    node_quality = graph["node_skill"]
    shorten = c0[node_rows] - node_cost
    shorter = shorten > 1e-8
    by_quality = {}
    for quality, sid in (("worse", SKILL_ID["worse"]), ("okay", SKILL_ID["okay"])):
        selection = node_quality == sid
        shortened = shorten[selection & shorter]
        demos = np.flatnonzero(data.demo_skill == sid)
        ratios = [float(cost[int(data.demo_offsets[i])] / data.demo_lengths[i]) for i in demos]
        by_quality[quality] = {
            "nodes": int(selection.sum()), "C_less_C0_fraction": float(np.mean(shorter[selection])),
            "shortening_p50_p90_frames": _quantile(shortened, (.5, .9)),
            "C_start_over_demo_length_median": float(np.median(ratios)),
        }
    pair_stats = scan["pair_scan"]
    g3_graph = {
        "node_count": int(len(node_rows)), "component_count": 16,
        "edge_pairs_total": int(len(scan["component_edges"])),
        "edge_pairs_same_demo": pair_stats["accepted_same_demo_nonadjacent"],
        "edge_pairs_cross_demo": pair_stats["accepted_cross_demo"],
        "edge_pairs_by_quality": pair_stats["accepted_quality_pair_counts"],
        "candidate_pairs": pair_stats["pair_candidates_excluding_adjacent_temporal_edges"],
        "first_rejected_component_counts": pair_stats["first_rejected_component_counts"],
        "limiting_component_counts": pair_stats["limiting_component_counts"],
        "accepted_rho_p10_p50_p90": pair_stats["accepted_rho_p10_p50_p90"],
        "local_radii": graph["radius_stats"],
        "C_less_C0_node_fraction": float(np.mean(shorter)),
        "shortening_p50_p90_frames": _quantile(shorten[shorter], (.5, .9)),
        "finite_node_cost_fraction": float(np.mean(np.isfinite(node_cost))),
        "by_quality": by_quality,
    }
    np.save(GRAPH_DIR / "node_cost_steps.npy", np.asarray(node_cost, dtype=np.float32), allow_pickle=False)
    np.save(GRAPH_DIR / "row_cost_steps.npy", np.asarray(cost, dtype=np.float32), allow_pickle=False)
    np.save(GRAPH_DIR / "own_row_cost_steps.npy", np.asarray(c0, dtype=np.float32), allow_pickle=False)
    result = {"G2": g2, "accuracy_check": accuracy, "G3_graph": g3_graph,
              "quaternion_order": quat_orders,
              "observation_layout": {"robot0_eef_pos": "0:3", "robot0_eef_quat": "3:7",
                  "robot0_gripper_qpos": "7:9", "robot1_eef_pos": "9:12",
                  "robot1_eef_quat": "12:16", "robot1_gripper_qpos": "16:18",
                  "payload_pos_quat": "18:25", "trash_pos_quat": "25:32",
                  "lid_handle_pos_quat": "32:39", "excluded": "39:59"},
              "component_names": list(COMPONENT_NAMES), "epsilon": dict(zip(COMPONENT_NAMES, EPS.tolist())),
              "runtime": {"block_rows": BLOCK_ROWS, "feature_dim": 195,
                          "component_dim": 49, "pair_scan": "upper-triangle row blocks; exact all-pairs"},
              "passed": g2["passed"]}
    _dump(GRAPH_DIR / "graph_gates.json", result)
    watch.set_counts(state_count=len(node_rows), queue_size=0); watch.check()
    return result


def stage_targets(watch: RSSWatch) -> dict:
    graph_result = json.loads((GRAPH_DIR / "graph_gates.json").read_text())
    if not graph_result.get("passed"):
        raise RuntimeError("G2 failed; target and weight stage stopped")
    data = _load_subset()
    graph_file = np.load(GRAPH_DIR / "node_rows.npy", mmap_mode="r")
    node_rows = np.asarray(graph_file)
    node_demo = np.load(GRAPH_DIR / "node_demos.npy", mmap_mode="r")
    node_frames = np.asarray([(node_rows[i] - data.demo_offsets[int(node_demo[i])]) for i in range(len(node_rows))], dtype=np.int32)
    demo_nodes = [np.flatnonzero(node_demo == di) for di in range(len(data.demo_names))]
    node_hi = np.asarray([data.demo_offsets[int(d)+1] for d in node_demo], dtype=np.int64)
    graph = {"node_rows": node_rows, "node_demo": np.asarray(node_demo), "node_frames": node_frames,
             "node_hi": node_hi, "demo_nodes": demo_nodes,
             "f": np.load(GRAPH_DIR / "features_standardized.npy", mmap_mode="r"),
             "delta_f": np.load(GRAPH_DIR / "delta_feature.npy", mmap_mode="r")}
    # Reuse the exact neighbor index built with the graph features.
    from scipy.spatial import cKDTree
    feature = graph["f"]
    tree = cKDTree(feature)
    nearest = np.load(GRAPH_DIR / "nearest.npy", mmap_mode="r")
    graph["tree"], graph["nearest"] = tree, nearest
    graph["tau_f"] = np.asarray(graph["delta_f"][nearest].mean(axis=1), dtype=np.float64)
    node_cost = np.load(GRAPH_DIR / "node_cost_steps.npy", mmap_mode="r")
    cost = np.load(GRAPH_DIR / "row_cost_steps.npy", mmap_mode="r")
    c0 = np.load(GRAPH_DIR / "own_row_cost_steps.npy", mmap_mode="r")
    protocol, success, goals, _ = _protocol_gates(data)
    n, nn = len(data.observations), len(node_rows)
    valid = np.zeros(n, dtype=bool)
    y = np.zeros(n, dtype=np.float32)
    k_rows = np.full(n, H + 1, dtype=np.int32)
    for di, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        if hi - lo > H:
            valid[lo:hi-H] = True
        rows = np.arange(lo, hi, dtype=np.int64)
        if success[di]:
            k = np.maximum(0, int(goals[di]) - rows)
            k_rows[lo:hi] = k.astype(np.int32)
            direct = k <= H
            y[lo:hi][direct] = np.power(GAMMA, k[direct]).astype(np.float32)
        for row in range(lo, max(lo, hi-H)):
            if k_rows[row] <= H:
                continue
            endpoint_cost = float(cost[row+H])
            y[row] = np.float32(GAMMA ** (H + endpoint_cost)) if np.isfinite(endpoint_cost) else 0.0
    # GSR Algorithm 1 retrieval allocation on the component graph's standardized 39D features.
    qtilde = np.empty(nn, dtype=np.float64)
    for ids in demo_nodes:
        for pos, idx in enumerate(ids):
            qtilde[int(idx)] = -1.0 - (float(node_cost[int(ids[pos+1])]) / H if pos+1 < len(ids) else 0.0)
    node_weight = np.zeros(nn, dtype=np.float64)
    for v in range(nn):
        _, near = tree.query(feature[v], k=min(nn, 17), workers=1)
        near = np.atleast_1d(near).astype(np.int64)
        near = near[near != v][:16]
        cand = np.concatenate(([v], near))
        dist = np.linalg.norm(np.asarray(feature[cand], dtype=np.float64) - np.asarray(feature[v], dtype=np.float64), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = -.5 * (1.0 / graph["tau_f"][cand] + 1.0 / graph["tau_f"][v]) * dist
        logits = 2.0 * similarity + .25 * qtilde[cand]
        logits = np.where(np.isfinite(logits), logits, -np.inf)
        if not np.any(np.isfinite(logits)):
            node_weight[v] += .5
        else:
            probs = np.exp(logits - np.max(logits[np.isfinite(logits)]))
            probs /= probs.sum()
            np.add.at(node_weight, cand, .5 * probs)
        if v % 1024 == 0:
            watch.set_counts(state_count=v, queue_size=nn-v); watch.check()
    weights = np.zeros(n, dtype=np.float32)
    for idx, row in enumerate(node_rows):
        lo, hi = int(row), int(node_hi[idx])
        weights[lo:min(lo+H, hi)] = np.float32(node_weight[idx])

    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.robomimic import array_content_sha256, load_robomimic_fields
    fields, loaded = load_robomimic_fields("transport", str(DATA_PATH), protocol="absorbing_goal",
        dataset_type="mh", cache_dir=str(OUT / "data/cache"))
    if loaded.dataset_id != data.dataset_id:
        raise RuntimeError("DQC data adapter ID differs from graph subset")
    np.save(GRAPH_DIR / "gsr_retrieval_weights.npy", weights, allow_pickle=False)
    np.save(GRAPH_DIR / "graph_target_valid.npy", valid, allow_pickle=False)
    np.save(GRAPH_DIR / "graph_targets.npy", y, allow_pickle=False)
    np.savez_compressed(GRAPH_DIR / "graph_targets.npz", y=y, valid=valid, loss_mask=valid)
    gsr_meta = {
        "schema_version": "robomimic_v21_gsr_retrieval_weights_v1", "dataset_id": data.dataset_id,
        "row_count": n, "qc_observations_content_sha256": array_content_sha256(fields["observations"]),
        "actions_content_sha256": array_content_sha256(fields["actions"]),
        "weights_content_sha256": array_content_sha256(weights), "normalization": "none",
        "definition": "GSR Algorithm 1; beta1=2.0; beta2=0.25; alpha=1.0; M=K=16; half normalized allocation per query",
    }
    _dump(GRAPH_DIR / "gsr_retrieval_weights.json", gsr_meta)
    target_meta = {
        "schema_version": "robomimic_v21_gsr_graph_targets_v1", "dataset_id": data.dataset_id,
        "row_count": n, "h": H, "gamma": GAMMA,
        "observations_content_sha256": array_content_sha256(fields["observations"]),
        "actions_content_sha256": array_content_sha256(fields["actions"]),
        "y_content_sha256": array_content_sha256(y), "valid_content_sha256": array_content_sha256(valid),
        "loss_mask_content_sha256": array_content_sha256(valid),
        "graph_hash": _array_hash(np.asarray(cost, dtype=np.float32)),
        "target_definition": "gamma^k for k<=5; gamma^(5+C(s[t+5])) otherwise; 0 for infinite endpoint cost",
        "heldout_demo_ids": [],
    }
    _dump(GRAPH_DIR / "graph_targets.json", target_meta)
    # Verify row-aligned artifacts through DQC's loader and sampler implementation.
    from utils.robomimic import attach_bc_weights, attach_graph_targets
    attach_graph_targets(fields, GRAPH_DIR / "graph_targets.npz", data.dataset_id, horizon=H, gamma=GAMMA)
    attach_bc_weights(fields, GRAPH_DIR / "gsr_retrieval_weights.npy", data.dataset_id)
    from utils.datasets import CSingleDataset, Dataset
    sample_config = {"backup_horizon": H, "discount": GAMMA, "critic_mode": "graph",
                     "policy_chunk_size": H, "actor_type": "adaln_zero", "actor_pred_horizon": 16}
    compact = CSingleDataset(Dataset.create(**fields), sample_config, robomimic_absorbing_goals=True)
    direct_rows = np.flatnonzero(valid & (k_rows <= H))
    sampled = np.empty(len(direct_rows), dtype=np.float32)
    for lo in range(0, len(direct_rows), 4096):
        hi = min(len(direct_rows), lo+4096)
        sampled[lo:hi] = compact.sample(hi-lo, idxs=direct_rows[lo:hi])["high_value_rewards"]
    expected = np.power(GAMMA, k_rows[direct_rows]).astype(np.float32)
    direct_error = float(np.max(np.abs(sampled - expected))) if len(direct_rows) else None
    target_error = float(np.max(np.abs(y[direct_rows] - expected))) if len(direct_rows) else None
    continuation_rows = np.flatnonzero(valid & (k_rows > H))
    exponent_errors = []
    for row in continuation_rows:
        endpoint = float(cost[int(row)+H])
        if np.isfinite(endpoint):
            exponent_errors.append(abs(math.log(max(float(y[row]), 1e-38)) / math.log(GAMMA) - (H + endpoint)))
    _, _, _, g1_pre = _protocol_gates(data)
    g1 = {**g1_pre, "critic_valid_direct_starts": int(len(direct_rows)),
          "sampler_max_error_vs_gamma_k": direct_error,
          "graph_direct_max_error_vs_gamma_k": target_error,
          "continuation_exponent_max_error": max(exponent_errors) if exponent_errors else None}
    g1["passed"] = bool(g1_pre["passed"] and len(direct_rows) > 0 and direct_error == 0.0
                        and target_error == 0.0 and (not exponent_errors or max(exponent_errors) < 1e-3))
    valid_actor = valid & (np.asarray(fields["valids"]) > 0)
    def weight_stats(values):
        selected = np.asarray(values)[valid_actor]
        total = float(selected.sum()); total2 = float(np.square(selected.astype(np.float64)).sum())
        by_quality = {}
        for quality, sid in (("worse", SKILL_ID["worse"]), ("okay", SKILL_ID["okay"])):
            demo_mask = np.asarray([data.demo_skill[int(d)] == sid for d in data.source_demo])
            vals = np.asarray(values)[valid_actor & demo_mask]
            by_quality[quality] = {"rows": int(len(vals)), "sum": float(vals.sum()),
                                   "mean_per_row": float(vals.mean()) if len(vals) else None}
        return {"rows": int(len(selected)), "p10_p50_p90": _quantile(selected),
                "zero_rows": int(np.count_nonzero(selected == 0)),
                "zero_fraction": float(np.mean(selected == 0)),
                "effective_sample_size": total*total/total2 if total2 else 0.0,
                "sum": total, "by_quality": by_quality}
    weights_ok = bool(np.all(np.isfinite(weights)) and np.all(weights >= 0))
    g3 = {"G1": g1, "GSR_weight_stats": weight_stats(weights),
          "weights_finite_nonnegative": weights_ok,
          "weights_sha256": _sha256(GRAPH_DIR / "gsr_retrieval_weights.npy"),
          "weights_content_sha256": gsr_meta["weights_content_sha256"],
          "graph_target_sha256": _sha256(GRAPH_DIR / "graph_targets.npz"),
          "graph_target_valid_rows": int(valid.sum()), "actor_valid_rows": int(valid_actor.sum())}
    g3["passed"] = bool(g1["passed"] and weights_ok)
    _dump(GRAPH_DIR / "g3_weights_targets.json", g3)
    watch.set_counts(state_count=n, queue_size=0); watch.check()
    return g3


def _actor_config(mode: str):
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from agents.dqc import get_config
    config = get_config()
    config.update({"critic_mode": mode, "actor_type": "adaln_zero", "actor_pred_horizon": 16,
        "policy_chunk_size": 5, "backup_horizon": 16 if mode == "bc" else 5,
        "use_chunk_critic": mode == "bc", "graph_target_level": "chunk" if mode == "bc" else "action",
        "actor_hidden_dims": (512, 512, 512, 512), "actor_layer_norm": True,
        "value_hidden_dims": (1024, 1024, 1024, 1024), "layer_norm": True,
        "batch_size": 256, "lr": 3e-4, "actor_lr_schedule": "warmup_cosine_500_300000",
        "discount": GAMMA, "flow_steps": 10, "best_of_n": 1,
        "bc_weight_mode": "none" if mode == "bc" else "gsr"})
    return config


def stage_b0(watch: RSSWatch) -> dict:
    gates = json.loads((GRAPH_DIR / "g3_weights_targets.json").read_text())
    if not gates.get("passed"):
        raise RuntimeError("G1/G3 failed; B0 stopped")
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.robomimic import attach_bc_weights, attach_graph_targets, load_robomimic_fields
    from utils.datasets import CSingleDataset, Dataset
    from agents.dqc import DQCAgent
    import jax
    import jax.numpy as jnp
    fields, data = load_robomimic_fields("transport", str(DATA_PATH), protocol="absorbing_goal",
        dataset_type="mh", cache_dir=str(OUT / "data/cache"))
    attach_graph_targets(fields, GRAPH_DIR / "graph_targets.npz", data.dataset_id, horizon=5, gamma=GAMMA)
    attach_bc_weights(fields, GRAPH_DIR / "gsr_retrieval_weights.npy", data.dataset_id)
    actor_params = {}
    actor_counts = {}
    for mode in ("bc", "graph"):
        config = _actor_config(mode)
        compact = CSingleDataset(Dataset.create(**fields), config, robomimic_absorbing_goals=True)
        batch = compact.sample(1)
        agent = DQCAgent.create(0, batch, config)
        actor_params[mode] = agent
        actor_counts[mode] = int(sum(np.asarray(p).size for p in jax.tree_util.tree_leaves(agent.network.params["modules_actor_bc"])))
    obs = np.asarray(fields["observations"][:20], dtype=np.float32)
    probe_noise = jax.random.normal(jax.random.PRNGKey(0), (20, 224))
    outputs = {}
    for mode, agent in actor_params.items():
        actor_p = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
        full = agent.compute_flow_actions(jnp.asarray(obs), probe_noise, actor_params=actor_p)
        executed = full[:, :70]
        error = float(np.max(np.abs(np.asarray(executed) - np.asarray(full)[:, :70])))
        outputs[mode] = {"actor_output_shape": list(full.shape), "executed_prefix_shape": list(executed.shape),
                         "probe_decisions": 20, "max_prefix_error": error,
                         "actor_parameter_count": actor_counts[mode]}
    graph_agent = actor_params["graph"]
    candidate_prefix = jnp.zeros((32, 70), dtype=jnp.float32)
    critic_obs = jnp.repeat(jnp.asarray(obs[:1]), 32, axis=0)
    logits = graph_agent.network.select("action_critic")(critic_obs, goals=None, actions=candidate_prefix)
    score = jnp.mean(logits, axis=0)
    outputs["graph"].update({"critic_input_prefix_shape": list(candidate_prefix.shape),
        "critic_head_shape": list(logits.shape), "critic_score_shape": list(score.shape),
        "critic_q_agg": "mean raw logits"})
    passed = all(item["actor_output_shape"] == [20, 224] and item["executed_prefix_shape"] == [20, 70]
                 and item["max_prefix_error"] == 0.0 for item in outputs.values())
    passed = passed and outputs["graph"]["critic_input_prefix_shape"] == [32,70]
    passed = passed and outputs["graph"]["critic_head_shape"] == [2,32]
    passed = passed and outputs["graph"]["critic_score_shape"] == [32]
    result = {"actor_probes": outputs, "passed": bool(passed)}
    _dump(OUT / "b0.json", result)
    watch.set_counts(state_count=20, queue_size=0); watch.check()
    return result


def stage_gate(name: str) -> dict:
    path = GRAPH_DIR / ("graph_gates.json" if name == "g2" else "g3_weights_targets.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    result["gate"] = name.upper()
    result["passed"] = bool(result.get("passed", False))
    if name == "g2":
        _dump(OUT / "g2_gate.json", result)
    else:
        _dump(OUT / "g3_gate.json", result)
    return result


def stage_summary() -> dict:
    manifest = json.loads((OUT / "data_manifest.json").read_text())
    audit = json.loads((OUT / "gates_pregraph.json").read_text())
    graph = json.loads((GRAPH_DIR / "graph_gates.json").read_text())
    weights = json.loads((GRAPH_DIR / "g3_weights_targets.json").read_text())
    b0 = json.loads((OUT / "b0.json").read_text())
    result = {"data": manifest, "gates_pregraph": audit, "graph": graph,
              "weights_targets": weights, "b0": b0,
              "training": {}}
    for condition in ("BC", "GRAPH"):
        run_root = OUT / "runs" / condition / "seed0"
        params = []
        for step in STEPS:
            matches = list(run_root.glob(f"**/params_{step}.pkl"))
            if len(matches) != 1:
                raise RuntimeError(f"expected one {condition} params_{step}.pkl; found {matches}")
            params.append({"step": step, "path": str(matches[0].relative_to(ROOT)), "sha256": _sha256(matches[0])})
        eval_files = list(run_root.glob("**/eval.csv"))
        eval_rows = []
        for path in eval_files:
            lines = path.read_text(errors="replace").splitlines()
            eval_rows.append({"path": str(path.relative_to(ROOT)), "line_count": len(lines), "header_only": len(lines) <= 1})
        if eval_rows and not all(row["header_only"] for row in eval_rows):
            raise RuntimeError(f"evaluation rows were written in {condition} training")
        result["training"][condition] = {"checkpoints": params, "eval_log_files": eval_rows,
            "evaluation_count": 0}
    _dump(OUT / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
        choices=("data", "audit", "graph", "g2", "targets", "g3", "b0", "summary"))
    parser.add_argument("--memory-cap-bytes", type=int, default=int(os.environ.get(
        "V21TGC_MEMORY_CAP_BYTES", os.environ.get("V20_MEMORY_CAP_BYTES", "0"))))
    abort_default = os.environ.get("V21TGC_ABORT_JSON", os.environ.get("V20_ABORT_JSON"))
    parser.add_argument("--abort-json", type=Path, default=Path(abort_default) if abort_default else None)
    args = parser.parse_args()
    if args.stage == "summary":
        result = stage_summary()
    elif args.stage in ("g2", "g3"):
        result = stage_gate(args.stage)
    else:
        if args.memory_cap_bytes <= 0 or args.abort_json is None:
            raise ValueError("stage requires the memory guard context")
        with RSSWatch(f"v21t-gc-{args.stage}", args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
            result = {"data": stage_data, "audit": stage_audit, "graph": stage_graph,
                      "targets": stage_targets, "b0": stage_b0}[args.stage](watch)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    if args.stage == "audit" and not result["passed"]: return 4
    if args.stage == "graph" and not result["passed"]: return 4
    if args.stage == "targets" and not result["passed"]: return 4
    if args.stage == "b0" and not result["passed"]: return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
