#!/usr/bin/env python3
"""Tool Hang PH graph, GSR weights, action-level targets, and gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np

from experiments.v21_gsr_composition import GAMMA, H, _dump, _quantile
from experiments.v21b_local_rate_graph import (
    BLOCK_ROWS, WINDOW, _accuracy_check, _graph_costs, _node_graph,
    _row_costs, _scan_edges,
)
from graphcritic.bridges.robomimic_events import quaternion_angle, rotate_vector_xyzw
from graphcritic.envs.robomimic import load_robomimic_task, make_dqc_absorbing_goal_arrays

OUT = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th_gc"
SOURCE = Path.home() / ".robomimic/tool_hang/ph/low_dim_v15.hdf5"
SOURCE_SHA256 = "c5cb01b119a109a3d4842ca515906e86f1f35a8ee1a333d22b3503c1a513a8f4"
SCREEN = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th/eval/screen"
SUMMARY = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th/summary.json"
GRAPH_DIR = OUT / "graph"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
OBJECTS = ("base", "frame", "tool")
OBJECT_POS = (slice(16, 19), slice(30, 33), slice(44, 47))
OBJECT_QUAT = (slice(19, 23), slice(33, 37), slice(47, 51))
REL_POS = (slice(9, 12), slice(23, 26), slice(37, 40))
COMPONENT_NAMES = (
    "eef_position", "eef_rotation", "gripper_opening",
    "base_position", "frame_position", "tool_position",
    "base_rotation", "frame_rotation", "tool_rotation",
    "eef_to_base_relative_position", "eef_to_frame_relative_position",
    "eef_to_tool_relative_position",
)
COMPONENT_SLICES = (
    slice(0, 3), slice(3, 7), 7,
    slice(8, 11), slice(11, 14), slice(14, 17),
    slice(17, 21), slice(21, 25), slice(25, 29),
    slice(29, 32), slice(32, 35), slice(35, 38),
)
EPS = np.asarray(
    [.003, math.radians(3), .002, .003, .003, .003,
     math.radians(3), math.radians(3), math.radians(3), .003, .003, .003],
    dtype=np.float64,
)
FAIL_ORDER = (3, 4, 5, 9, 10, 11, 6, 7, 8, 2, 0, 1)
COMPONENT_SPEC = {
    "names": COMPONENT_NAMES, "eps": EPS, "fail_order": FAIL_ORDER,
    "state_dim": 38, "feature_obs_dim": 30, "feature_fn": None, "M": 16,
}


class StageProgressWatch:
    """Compatibility progress hook; PSS enforcement is in the outer process watcher."""
    def set_counts(self, *, state_count=None, queue_size=None) -> None:
        pass

    def check(self) -> None:
        pass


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


def _rotate_order(q, order: str):
    value = np.asarray(q, dtype=np.float64)
    return value[..., [1, 2, 3, 0]] if order == "wxyz" else value


def _data():
    return load_robomimic_task("tool_hang", "ph", SOURCE, cache_dir=OUT / "data/cache")


def _protocol(data):
    arrays = make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
    success = np.asarray([
        np.any(data.rewards[int(lo):int(hi)] > 0.0)
        for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])
    ], dtype=bool)
    return arrays, success, np.asarray(arrays["goal_state_rows"], dtype=np.int64)


def _stage_gate(watch: RSSWatch) -> dict:
    observed_hash = _sha256(SOURCE)
    with h5py.File(SOURCE, "r") as source:
        demos = sorted(source["data"].keys(), key=lambda name: int(name.removeprefix("demo_")))
        first = source[f"data/{demos[0]}"]
        obs_dim = sum(int(first[f"obs/{key}"].shape[-1])
                      for key in ("robot0_eef_pos", "robot0_eef_quat",
                                  "robot0_gripper_qpos", "object"))
        action_dim = int(first["actions"].shape[-1])
        lengths = [int(source[f"data/{name}/actions"].shape[0]) for name in demos]
        object_dim = int(first["obs/object"].shape[-1])
    data = _data()
    protocol, success, goals = _protocol(data)
    goal_rows_expected = int(sum(
        max(0, int(hi) - int(goals[i])) if success[i] else 0
        for i, hi in enumerate(data.demo_offsets[1:])
    ))
    masks_zero = int(np.count_nonzero(protocol["masks"] == 0))
    terminals = int(np.count_nonzero(protocol["terminals"]))
    valid_zero = int(np.count_nonzero(protocol["valids"] == 0))
    direct_starts = int(sum(
        np.count_nonzero(np.maximum(0, int(goals[i]) - np.arange(int(lo), int(hi))) <= H)
        for i, (lo, hi) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:]))
        if success[i]
    ))
    g0 = {
        "source_path": str(SOURCE), "source_sha256": observed_hash,
        "expected_source_sha256": SOURCE_SHA256, "sha256_matches": observed_hash == SOURCE_SHA256,
        "demo_count": len(demos), "observation_dim": int(obs_dim), "action_dim": action_dim,
        "object_block_dim": object_dim, "demo_count_expected": 200,
        "observation_dim_expected": 53, "action_dim_expected": 7,
        "demo_ids_match_loader": demos == list(data.demo_names),
        "hdf5_lengths_match_loader": lengths == data.demo_lengths.tolist(),
    }
    g0["passed"] = bool(
        g0["sha256_matches"] and len(demos) == 200 and obs_dim == 53 and action_dim == 7
        and object_dim == 44 and g0["demo_ids_match_loader"] and g0["hdf5_lengths_match_loader"]
    )
    g1 = {
        "goal_rows_expected": goal_rows_expected, "goal_rows_masks_zero": masks_zero,
        "terminal_rows": terminals, "expected_terminal_rows": len(data.demo_names),
        "valid_zero_rows": valid_zero, "expected_valid_zero_rows": len(data.demo_names),
        "direct_k_le_5_starts": direct_starts,
        "goal_rows_only_successful_demos": bool(
            np.all(success[np.asarray(data.source_demo)[protocol["masks"] == 0]])
        ),
    }
    g1["passed"] = bool(
        goal_rows_expected == masks_zero and terminals == len(data.demo_names)
        and valid_zero == len(data.demo_names) and direct_starts > 0
        and g1["goal_rows_only_successful_demos"]
    )
    length = np.asarray(data.demo_lengths, dtype=np.int64)
    data_record = {
        "demo_count": len(data.demo_names), "row_count": len(data.observations),
        "observation_dim": int(data.observations.shape[1]),
        "action_dim": int(data.actions.shape[1]), "demo_length_min": int(length.min()),
        "demo_length_p10": float(np.quantile(length, .10)),
        "demo_length_p50": float(np.quantile(length, .50)),
        "demo_length_p90": float(np.quantile(length, .90)),
        "demo_length_max": int(length.max()), "successful_demos": int(success.sum()),
    }
    layout = {
        "robot0_eef_pos": "obs[0:3]", "robot0_eef_quat": "obs[3:7]",
        "robot0_gripper_qpos": "obs[7:9]", "base_pos": "obs[16:19]",
        "base_quat": "obs[19:23]", "frame_pos": "obs[30:33]",
        "frame_quat": "obs[33:37]", "tool_pos": "obs[44:47]",
        "tool_quat": "obs[47:51]", "excluded_progress_flags": "obs[51:53]",
        "excluded_relative_sensors": ["obs[9:16]", "obs[23:30]", "obs[37:44]"],
        "E2_reference": "docs/reports/v2.1t_task_prep.md:132-145",
    }
    result = {
        "G0": g0, "G1_pre_graph": g1, "data": data_record,
        "object_layout": layout,
        "protocol": "absorbing_goal; delta actions; one-frame observations; gamma=0.995; h=5",
        "passed": bool(g0["passed"] and g1["passed"]),
    }
    _dump(OUT / "gates_pregraph.json", result)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    watch.check()
    return result


def stage_recount(watch: RSSWatch) -> dict:
    gates = json.loads((OUT / "gates_pregraph.json").read_text())
    if not gates.get("G0", {}).get("passed"):
        raise RuntimeError("G0 failed; BC recount stopped")
    if not SUMMARY.is_file():
        raise FileNotFoundError(SUMMARY)
    summary = json.loads(SUMMARY.read_text())
    rows, checks = [], []
    for step in STEPS:
        path = SCREEN / f"actor_{step:06d}_n1.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        record = json.loads(path.read_text())
        if int(record.get("checkpoint_step", -1)) != step or len(record.get("episode_results", [])) != 50:
            raise RuntimeError(f"BC screen record mismatch: {path}")
        if int(record.get("horizon", -1)) != 1000:
            raise RuntimeError(f"BC screen horizon mismatch: {path}")
        episode_rows = []
        for item in record["episode_results"]:
            length = int(item["length"])
            success = bool(item["success"])
            episode_rows.append({
                "episode_index": int(item["episode_index"]), "seed": int(item["seed"]),
                "success_1000": success, "t_star": length if success else None,
                "success_700": bool(success and length <= 700),
            })
        old_count = sum(item["success_1000"] for item in episode_rows)
        new_count = sum(item["success_700"] for item in episode_rows)
        selected_lengths = [item["t_star"] for item in episode_rows if item["success_700"]]
        old = next((item for item in summary["evaluations"] if int(item["step"]) == step), None)
        if old is None or int(old["episodes"]) != 50:
            raise RuntimeError(f"BC summary entry missing for checkpoint {step}")
        rows.append({
            "step": step, "episodes": 50, "success_700_count": new_count,
            "success_700_rate": new_count / 50.0, "success_1000_count": old_count,
            "success_1000_rate": old_count / 50.0,
            "success_700_t_star_p50": float(np.median(selected_lengths)) if selected_lengths else None,
            "success_700_to_1000_count": old_count - new_count,
            "source_json": str(path.relative_to(ROOT)), "episode_results": episode_rows,
        })
        checks.append({
            "step": step, "source_success_1000": old_count,
            "source_summary_success_1000": int(round(float(old["success_rate"]) * 50)),
            "matches_summary": old_count == int(round(float(old["success_rate"]) * 50)),
        })
    if not all(item["matches_summary"] for item in checks):
        raise RuntimeError(f"BC screen per-episode results do not match summary: {checks}")

    def average(selected):
        p50_values = [item["success_700_t_star_p50"] for item in selected
                      if item["success_700_t_star_p50"] is not None]
        return {
            "checkpoint_count": len(selected),
            "checkpoints_with_success_700": len(p50_values),
            "mean_success_700_rate": float(np.mean([item["success_700_rate"] for item in selected])),
            "mean_success_700_t_star_p50": float(np.mean(p50_values)) if p50_values else None,
        }

    ranked = sorted(rows, key=lambda item: (item["success_700_rate"], item["step"]), reverse=True)
    result = {
        "success_termination_evidence": {
            "evaluation_file": "third_party/dqc/utils/evaluation.py",
            "loop_lines": "102-125", "step_counter_line": 129,
            "success_metric_lines": "147-155",
            "recorded_trajectory_length": "experiments/v21t_toolhang_bc_eval.py:236-239",
            "source_json_unchanged": True,
        },
        "checkpoints": checks, "evaluations": rows,
        "mean_all_six": average(rows),
        "mean_100k_to_300k": average([row for row in rows if row["step"] >= 100_000]),
        "highest_700": ranked[0]["step"], "top3_700": [row["step"] for row in ranked[:3]],
    }
    _dump(OUT / "bc_screen_recount.json", result)
    watch.set_counts(state_count=300, queue_size=0)
    watch.check()
    return result


def _infer_eef_order(obs: np.ndarray) -> dict:
    ids = np.linspace(0, len(obs) - 1, min(2048, len(obs)), dtype=np.int64)
    errors = {}
    for order in ("xyzw", "wxyz"):
        q = _rotate_order(obs[ids, 3:7], order)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        conjugate = q.copy()
        conjugate[:, :3] *= -1
        per_object = {}
        all_errors = []
        for name, position_slice, relative_slice in zip(OBJECTS, OBJECT_POS, REL_POS):
            predicted = rotate_vector_xyzw(
                conjugate, obs[ids, position_slice] - obs[ids, 0:3]
            )
            current = np.linalg.norm(predicted - obs[ids, relative_slice], axis=1)
            all_errors.append(current)
            per_object[name] = float(np.median(current))
        errors[order] = {
            "per_object_median": per_object,
            "combined_median": float(np.median(np.concatenate(all_errors))),
        }
    return {
        "eef_selected": min(errors, key=lambda order: errors[order]["combined_median"]),
        "eef_relative_probe": errors,
        "object_world_selected": "xyzw",
    }


def _canonical_geometry(data, quat_info: dict, path: Path):
    geometry = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=data.observations.shape
    )
    order = quat_info["eef_selected"]
    for lo in range(0, len(data.observations), 8192):
        hi = min(len(data.observations), lo + 8192)
        geometry[lo:hi] = data.observations[lo:hi]
        q = _rotate_order(np.asarray(geometry[lo:hi, 3:7]), order)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        q *= np.where(q[:, 3:4] < 0, -1.0, 1.0)
        geometry[lo:hi, 3:7] = q.astype(np.float32)
        for sl in OBJECT_QUAT:
            q = np.asarray(geometry[lo:hi, sl], dtype=np.float64)
            q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            q *= np.where(q[:, 3:4] < 0, -1.0, 1.0)
            geometry[lo:hi, sl] = q.astype(np.float32)
    geometry.flush()
    return geometry


def _feature_window(obs: np.ndarray, lo: int, row: int) -> np.ndarray:
    start = max(lo, row - WINDOW + 1)
    source = np.asarray(obs[start:row + 1], dtype=np.float32)
    chosen = np.concatenate(
        (source[:, 0:9], source[:, 16:23], source[:, 30:37], source[:, 44:51]), axis=-1
    ).copy()
    if len(chosen) < WINDOW:
        chosen = np.concatenate(
            (np.repeat(chosen[:1], WINDOW - len(chosen), axis=0), chosen), axis=0
        )
    for begin, end in ((3, 7), (12, 16), (19, 23), (26, 30)):
        q = chosen[:, begin:end]
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        q *= np.where(q[:, 3:4] < 0, -1.0, 1.0)
        chosen[:, begin:end] = q
    return chosen.reshape(-1)


def _component_state(obs: np.ndarray, world_order: str, eef_order: str) -> np.ndarray:
    value = np.asarray(obs, dtype=np.float64)
    eef_p = value[..., 0:3]
    eef_q = _rotate_order(value[..., 3:7], eef_order)
    eef_q /= np.maximum(np.linalg.norm(eef_q, axis=-1, keepdims=True), 1e-12)
    grip = value[..., 7] - value[..., 8]
    positions = [value[..., sl] for sl in OBJECT_POS]
    quats = [_rotate_order(value[..., sl], world_order) for sl in OBJECT_QUAT]
    quats = [q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12) for q in quats]
    conjugate = eef_q.copy()
    conjugate[..., :3] *= -1
    relatives = [rotate_vector_xyzw(conjugate, position - eef_p) for position in positions]
    return np.concatenate((eef_p, eef_q, grip[..., None], *positions, *quats, *relatives), axis=-1)


def _distance_one(x, i, j, component_id):
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    field = COMPONENT_SLICES[component_id]
    if component_id in (1, 6, 7, 8):
        return quaternion_angle(x[i, field], x[j, field])
    if component_id == 2:
        return np.abs(x[i, field] - x[j, field])
    return np.linalg.norm(x[i, field] - x[j, field], axis=1)


def _distances(x, i, j):
    return np.column_stack([_distance_one(x, i, j, k) for k in range(len(COMPONENT_NAMES))])


def _manual_component_state(obs: np.ndarray) -> np.ndarray:
    value = np.asarray(obs, dtype=np.float64)
    eef_p = value[0:3].copy()
    eef_q = value[3:7].copy()
    eef_q /= max(np.linalg.norm(eef_q), 1e-12)
    positions = [value[sl].copy() for sl in OBJECT_POS]
    quats = [value[sl].copy() for sl in OBJECT_QUAT]
    quats = [q / max(np.linalg.norm(q), 1e-12) for q in quats]
    conjugate = np.r_[-eef_q[:3], eef_q[3]]
    relatives = [rotate_vector_xyzw(conjugate, position - eef_p) for position in positions]
    return np.concatenate(
        (eef_p, eef_q, [value[7] - value[8]], *positions, *quats, *relatives)
    )


COMPONENT_SPEC.update({
    "state_fn": _component_state, "distance_fn": _distances,
    "distance_one_fn": _distance_one, "feature_fn": _feature_window,
})


def stage_graph(watch: RSSWatch) -> dict:
    pre = json.loads((OUT / "gates_pregraph.json").read_text())
    if not pre.get("passed"):
        raise RuntimeError("G0/G1 pregraph gate failed; graph stage stopped")
    original = _data()
    data = SimpleNamespace(
        **original.__dict__, demo_skill=np.zeros(len(original.demo_names), dtype=np.int8)
    )
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    quat_info = _infer_eef_order(data.observations)
    geometry = _canonical_geometry(data, quat_info, GRAPH_DIR / "geometry_observations.npy")
    graph = _node_graph(
        "tool_hang", data, geometry, "xyzw", quat_info["eef_selected"],
        GRAPH_DIR, watch, component_spec=COMPONENT_SPEC,
    )
    np.save(GRAPH_DIR / "nearest.npy", graph["nearest"], allow_pickle=False)
    scan = _scan_edges(
        "tool_hang", graph, GRAPH_DIR, watch, component_spec=COMPONENT_SPEC,
        include_gsr_diagnostic=False, include_motion_stats=False,
    )
    _, _, goals = _protocol(data)
    node_cost, _ = _graph_costs(
        graph, scan["component_edges"], goals, data.demo_offsets, H, "local"
    )
    c0, cost = _row_costs(node_cost, graph, goals, data.demo_offsets, len(data.observations))
    accuracy = _accuracy_check(
        "tool_hang", graph, scan["component_edges"], GRAPH_DIR,
        component_spec=COMPONENT_SPEC,
    )
    node_rows = graph["node_rows"]
    rho_max = 0.0
    for lo in range(0, len(scan["component_edges"]), 100_000):
        batch = np.asarray(scan["component_edges"][lo:lo + 100_000], dtype=np.int64)
        if not len(batch):
            continue
        distances = _distances(graph["components"], batch[:, 0], batch[:, 1])
        ratios = distances / np.minimum(graph["radii"][batch[:, 0]], graph["radii"][batch[:, 1]])
        rho_max = max(rho_max, float(np.max(ratios)))
    manual_errors = {name: 0.0 for name in COMPONENT_NAMES}
    for node in range(min(5, len(node_rows))):
        expected = _manual_component_state(geometry[int(node_rows[node])])
        actual = np.asarray(graph["components"][node])
        error = np.abs(actual - expected)
        for component, name in zip(COMPONENT_SLICES, COMPONENT_NAMES):
            amount = float(np.max(error[component])) if isinstance(component, slice) else float(error[component])
            manual_errors[name] = max(manual_errors[name], amount)
    manual_pass = all(value <= 1e-8 for value in manual_errors.values())
    rows_le_c0 = bool(np.all(cost <= c0 + 1e-8))
    nodes_le_c0 = bool(np.all(node_cost <= c0[node_rows] + 1e-8))
    finite_nodes = bool(np.all(np.isfinite(node_cost)))
    g2 = {
        "500_node_block_vs_nested_loop_edge_sets_equal": bool(accuracy["passed"]),
        "500_node_block_edge_count": int(accuracy["block_pair_edge_count"]),
        "500_node_nested_loop_edge_count": int(accuracy["simple_nested_loop_edge_count"]),
        "accepted_edge_rho_max": rho_max, "accepted_edges_rho_le_1": bool(rho_max <= 1.0),
        "all_rows_C_le_C0": rows_le_c0, "all_nodes_C_le_C0": nodes_le_c0,
        "all_nodes_C_finite": finite_nodes,
        "manual_component_max_abs_error_five_nodes": manual_errors,
        "manual_component_check_passed": manual_pass,
    }
    g2["passed"] = bool(
        accuracy["passed"] and rho_max <= 1.0 and rows_le_c0 and nodes_le_c0
        and finite_nodes and manual_pass
    )
    np.save(GRAPH_DIR / "node_cost_steps.npy", np.asarray(node_cost, dtype=np.float32), allow_pickle=False)
    np.save(GRAPH_DIR / "row_cost_steps.npy", np.asarray(cost, dtype=np.float32), allow_pickle=False)
    np.save(GRAPH_DIR / "own_row_cost_steps.npy", np.asarray(c0, dtype=np.float32), allow_pickle=False)
    np.save(GRAPH_DIR / "cost_steps.npy", np.asarray(cost, dtype=np.float32), allow_pickle=False)
    shortening = c0[node_rows] - node_cost
    shortened = shortening > 1e-8
    ratios = [
        float(cost[int(lo)] / int(hi - lo))
        for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])
    ]
    graph_report = {
        "node_count": int(len(node_rows)),
        "candidate_pairs_nonadjacent": int(scan["pair_scan"]["pair_candidates_excluding_adjacent_temporal_edges"]),
        "accepted_edge_pairs": int(scan["pair_scan"]["accepted_undirected_edges"]),
        "accepted_same_demo_pairs": int(scan["pair_scan"]["accepted_same_demo_nonadjacent"]),
        "accepted_cross_demo_pairs": int(scan["pair_scan"]["accepted_cross_demo"]),
        "accepted_rho_p10_p50_p90": scan["pair_scan"]["accepted_rho_p10_p50_p90"],
        "local_radii": graph["radius_stats"],
        "first_rejected_component_counts": scan["pair_scan"]["first_rejected_component_counts"],
        "accepted_limiting_component_counts": scan["pair_scan"]["limiting_component_counts"],
        "nodes_C_less_C0_fraction": float(np.mean(shortened)),
        "shortening_p50_p90_frames": _quantile(shortening[shortened], (.5, .9)),
        "finite_cost_nodes_fraction": float(np.mean(np.isfinite(node_cost))),
        "C_start_over_demo_length_median": float(np.median(ratios)),
        "demo_C_start_over_length": ratios,
    }
    result = {
        "G2": g2, "accuracy_check": accuracy, "graph_report": graph_report,
        "quaternion_order": quat_info, "observation_layout": pre["object_layout"],
        "component_names": list(COMPONENT_NAMES),
        "epsilon": {name: float(value) for name, value in zip(COMPONENT_NAMES, EPS)},
        "runtime": {
            "block_rows": BLOCK_ROWS, "feature_dim": WINDOW * COMPONENT_SPEC["feature_obs_dim"],
            "component_state_dim": COMPONENT_SPEC["state_dim"],
            "pair_scan": "single-process upper-triangle row blocks; exact all-pairs",
        },
        "passed": g2["passed"],
    }
    _dump(GRAPH_DIR / "graph_gates.json", result)
    watch.set_counts(state_count=len(node_rows), queue_size=0)
    watch.check()
    return result


def _cost_graph(data):
    node_rows = np.load(GRAPH_DIR / "node_rows.npy", mmap_mode="r")
    node_demos = np.load(GRAPH_DIR / "node_demos.npy", mmap_mode="r")
    node_cost = np.load(GRAPH_DIR / "node_cost_steps.npy", mmap_mode="r")
    cost = np.load(GRAPH_DIR / "row_cost_steps.npy", mmap_mode="r")
    features = np.load(GRAPH_DIR / "features_standardized.npy", mmap_mode="r")
    delta_feature = np.load(GRAPH_DIR / "delta_feature.npy", mmap_mode="r")
    nearest = np.load(GRAPH_DIR / "nearest.npy", mmap_mode="r")
    from scipy.spatial import cKDTree
    tree = cKDTree(features)
    tau_f = np.asarray(delta_feature[nearest].mean(axis=1), dtype=np.float64)
    demo_nodes = [
        np.flatnonzero(np.asarray(node_demos) == demo_id)
        for demo_id in range(len(data.demo_names))
    ]
    node_hi = np.asarray([data.demo_offsets[int(demo) + 1] for demo in node_demos], dtype=np.int64)
    return {
        "node_rows": np.asarray(node_rows), "node_demo": np.asarray(node_demos),
        "node_hi": node_hi, "demo_nodes": demo_nodes, "f": features,
        "delta_f": delta_feature, "tree": tree, "nearest": nearest, "tau_f": tau_f,
        "node_cost": node_cost, "cost": cost,
    }


def stage_targets(watch: RSSWatch) -> dict:
    gate = json.loads((GRAPH_DIR / "graph_gates.json").read_text())
    if not gate.get("passed"):
        raise RuntimeError("G2 failed; target stage stopped")
    data = _data()
    graph = _cost_graph(data)
    node_rows, node_demos = graph["node_rows"], graph["node_demo"]
    node_cost, cost = graph["node_cost"], graph["cost"]
    n, nn = len(data.observations), len(node_rows)
    protocol, success, goals = _protocol(data)
    valid = np.zeros(n, dtype=bool)
    targets = np.zeros(n, dtype=np.float32)
    k_rows = np.full(n, H + 1, dtype=np.int32)
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        if hi - lo > H:
            valid[lo:hi - H] = True
        rows = np.arange(lo, hi, dtype=np.int64)
        if success[demo_id]:
            k = np.maximum(0, int(goals[demo_id]) - rows)
            k_rows[lo:hi] = k.astype(np.int32)
            direct = k <= H
            targets[lo:hi][direct] = np.power(GAMMA, k[direct]).astype(np.float32)
        for row in range(lo, max(lo, hi - H)):
            if k_rows[row] <= H:
                continue
            endpoint_cost = float(cost[row + H])
            targets[row] = np.float32(
                GAMMA ** (H + endpoint_cost) if np.isfinite(endpoint_cost) else 0.0
            )

    qtilde = np.empty(nn, dtype=np.float64)
    for ids in graph["demo_nodes"]:
        for pos, idx in enumerate(ids):
            qtilde[int(idx)] = -1.0 - (
                float(node_cost[int(ids[pos + 1])]) / H if pos + 1 < len(ids) else 0.0
            )
    node_weight = np.zeros(nn, dtype=np.float64)
    for node in range(nn):
        _, near = graph["tree"].query(graph["f"][node], k=min(nn, 17), workers=1)
        near = np.atleast_1d(near).astype(np.int64)
        near = near[near != node][:16]
        candidates = np.concatenate(([node], near))
        distances = np.linalg.norm(
            np.asarray(graph["f"][candidates], dtype=np.float64)
            - np.asarray(graph["f"][node], dtype=np.float64), axis=1
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = -0.5 * (
                1.0 / graph["tau_f"][candidates] + 1.0 / graph["tau_f"][node]
            ) * distances
        logits = 2.0 * similarity + 0.25 * qtilde[candidates]
        logits = np.where(np.isfinite(logits), logits, -np.inf)
        if not np.any(np.isfinite(logits)):
            node_weight[node] += 0.5
        else:
            probability = np.exp(logits - np.max(logits[np.isfinite(logits)]))
            probability /= probability.sum()
            np.add.at(node_weight, candidates, 0.5 * probability)
        if node % 1024 == 0:
            watch.set_counts(state_count=node, queue_size=nn - node)
            watch.check()
    weights = np.zeros(n, dtype=np.float32)
    for idx, row in enumerate(node_rows):
        weights[int(row):min(int(row) + H, int(graph["node_hi"][idx]))] = np.float32(node_weight[idx])

    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.robomimic import (
        array_content_sha256, attach_bc_weights, attach_graph_targets, load_robomimic_fields,
    )
    fields, loaded = load_robomimic_fields(
        "tool_hang", str(SOURCE), protocol="absorbing_goal", dataset_type="ph",
        cache_dir=str(OUT / "data/cache"),
    )
    if loaded.dataset_id != data.dataset_id:
        raise RuntimeError("DQC data adapter ID differs from graph data")
    np.save(GRAPH_DIR / "graph_targets.npy", targets, allow_pickle=False)
    np.save(GRAPH_DIR / "graph_target_valid.npy", valid, allow_pickle=False)
    np.savez_compressed(GRAPH_DIR / "graph_targets.npz", y=targets, valid=valid, loss_mask=valid)
    np.save(GRAPH_DIR / "gsr_retrieval_weights.npy", weights, allow_pickle=False)
    weights_meta = {
        "schema_version": "robomimic_v21_gsr_retrieval_weights_v1",
        "dataset_id": data.dataset_id, "row_count": n,
        "qc_observations_content_sha256": array_content_sha256(fields["observations"]),
        "actions_content_sha256": array_content_sha256(fields["actions"]),
        "weights_content_sha256": array_content_sha256(weights), "normalization": "none",
        "definition": "GSR Algorithm 1; beta1=2.0; beta2=0.25; alpha=1.0; M=K=16; half normalized allocation per query",
    }
    _dump(GRAPH_DIR / "gsr_retrieval_weights.json", weights_meta)
    targets_meta = {
        "schema_version": "robomimic_v21_gsr_graph_targets_v1",
        "dataset_id": data.dataset_id, "row_count": n, "h": H, "gamma": GAMMA,
        "observations_content_sha256": array_content_sha256(fields["observations"]),
        "actions_content_sha256": array_content_sha256(fields["actions"]),
        "y_content_sha256": array_content_sha256(targets),
        "valid_content_sha256": array_content_sha256(valid),
        "loss_mask_content_sha256": array_content_sha256(valid),
        "graph_hash": _array_hash(np.asarray(cost, dtype=np.float32)),
        "target_definition": "gamma^k for k<=5; gamma^(5+C(s[t+5])) otherwise; 0 for infinite endpoint cost",
        "heldout_demo_ids": [],
    }
    _dump(GRAPH_DIR / "graph_targets.json", targets_meta)
    attach_graph_targets(fields, GRAPH_DIR / "graph_targets.npz", data.dataset_id, horizon=H, gamma=GAMMA)
    attach_bc_weights(fields, GRAPH_DIR / "gsr_retrieval_weights.npy", data.dataset_id)
    from utils.datasets import CSingleDataset, Dataset
    config = {
        "backup_horizon": H, "discount": GAMMA, "critic_mode": "graph",
        "policy_chunk_size": H, "actor_type": "adaln_zero", "actor_pred_horizon": 16,
    }
    sampler = CSingleDataset(
        Dataset.create(**fields), config, robomimic_absorbing_goals=True
    )
    direct_rows = np.flatnonzero(valid & (k_rows <= H))
    sampler_error = 0.0
    for lo in range(0, len(direct_rows), 2048):
        ids = direct_rows[lo:lo + 2048]
        sampled = sampler.sample(len(ids), idxs=ids)["high_value_rewards"]
        expected = np.power(GAMMA, k_rows[ids]).astype(np.float32)
        sampler_error = max(sampler_error, float(np.max(np.abs(sampled - expected))))
    target_error = (
        float(np.max(np.abs(
            targets[direct_rows] - np.power(GAMMA, k_rows[direct_rows]).astype(np.float32)
        ))) if len(direct_rows) else None
    )
    continuation_rows = np.flatnonzero(valid & (k_rows > H))
    exponent_errors = []
    for row in continuation_rows:
        endpoint_cost = float(cost[int(row) + H])
        if np.isfinite(endpoint_cost):
            exponent_errors.append(abs(
                math.log(max(float(targets[row]), 1e-38)) / math.log(GAMMA)
                - (H + endpoint_cost)
            ))
    pre = json.loads((OUT / "gates_pregraph.json").read_text())
    g1 = {
        **pre["G1_pre_graph"],
        "critic_valid_direct_starts": int(len(direct_rows)),
        "sampler_max_error_vs_gamma_k": sampler_error,
        "graph_direct_max_error_vs_gamma_k": target_error,
        "continuation_exponent_max_error": max(exponent_errors) if exponent_errors else None,
    }
    g1["passed"] = bool(
        pre["G1_pre_graph"]["passed"] and len(direct_rows) > 0
        and sampler_error == 0.0 and target_error == 0.0
        and (not exponent_errors or max(exponent_errors) < 1e-3)
    )
    actor_valid = valid & (np.asarray(fields["valids"]) > 0)
    selected_weights = weights[actor_valid]
    total = float(np.sum(selected_weights, dtype=np.float64))
    total2 = float(np.sum(np.square(selected_weights.astype(np.float64)), dtype=np.float64))
    g3 = {
        "finite": bool(np.all(np.isfinite(weights))),
        "nonnegative": bool(np.all(weights >= 0)),
        "actor_valid_rows": int(actor_valid.sum()),
        "weight_p10_p50_p90": _quantile(selected_weights),
        "effective_sample_size": total * total / total2 if total2 else 0.0,
        "weight_sum": total, "weight_zero_rows": int(np.count_nonzero(selected_weights == 0)),
        "weights_sha256": _sha256(GRAPH_DIR / "gsr_retrieval_weights.npy"),
        "weights_content_sha256": weights_meta["weights_content_sha256"],
        "targets_sha256": _sha256(GRAPH_DIR / "graph_targets.npz"),
        "targets_content_sha256": targets_meta["y_content_sha256"],
        "G1": g1,
    }
    g3["passed"] = bool(g1["passed"] and g3["finite"] and g3["nonnegative"])
    result = {
        "G1": g1, "G3": g3, "graph_target_valid_rows": int(valid.sum()),
        "actor_valid_rows": int(actor_valid.sum()), "passed": g3["passed"],
    }
    _dump(GRAPH_DIR / "g3_weights_targets.json", result)
    watch.set_counts(state_count=n, queue_size=0)
    watch.check()
    return result


def _agent_config():
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from agents.dqc import get_config
    config = get_config()
    config.update({
        "critic_mode": "graph", "actor_type": "adaln_zero",
        "actor_pred_horizon": 16, "policy_chunk_size": 5, "backup_horizon": 5,
        "use_chunk_critic": False, "graph_target_level": "action",
        "actor_hidden_dims": (512, 512, 512, 512), "actor_layer_norm": True,
        "value_hidden_dims": (1024, 1024, 1024, 1024), "layer_norm": True,
        "batch_size": 256, "lr": 3e-4,
        "actor_lr_schedule": "warmup_cosine_500_300000", "discount": GAMMA,
        "flow_steps": 10, "best_of_n": 1, "bc_weight_mode": "external",
    })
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
    fields, loaded = load_robomimic_fields(
        "tool_hang", str(SOURCE), protocol="absorbing_goal", dataset_type="ph",
        cache_dir=str(OUT / "data/cache"),
    )
    attach_graph_targets(fields, GRAPH_DIR / "graph_targets.npz", loaded.dataset_id, horizon=H, gamma=GAMMA)
    attach_bc_weights(fields, GRAPH_DIR / "gsr_retrieval_weights.npy", loaded.dataset_id)
    config = _agent_config()
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    batch_rows = np.asarray(dataset.valid_idxs[:256], dtype=np.int64)
    batch = sampler.sample(len(batch_rows), idxs=batch_rows)
    agent = DQCAgent.create(0, batch, config)
    observations = jnp.asarray(np.asarray(fields["observations"][:20], dtype=np.float32))
    seed = jax.random.PRNGKey(0)
    noise = jax.random.normal(jax.random.split(seed, 1)[0], (20, 112))
    actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
    full = np.asarray(agent.compute_flow_actions(
        observations, noise, actor_params=actor_params
    ))
    selected = np.asarray(agent.sample_actions(
        observations=observations, seed=seed, best_of_n_override=1
    ))
    critic_prefix = jnp.zeros((32, 35), dtype=jnp.float32)
    critic_obs = jnp.repeat(observations[:1], 32, axis=0)
    logits = np.asarray(agent.network.select("action_critic")(
        critic_obs, goals=None, actions=critic_prefix
    ))
    weights = np.asarray(batch["bc_weight"], dtype=np.float64)
    expected_weights = np.asarray(fields["bc_weight"])[batch_rows].astype(np.float64)
    weight_error = float(np.max(np.abs(weights - expected_weights)))
    from utils.robomimic import make_robomimic_env
    env = make_robomimic_env(
        "tool_hang", seed=0, dataset_type="ph", dataset_path=str(SOURCE)
    )
    try:
        horizon = int(env.max_episode_length)
    finally:
        env.close()
    result = {
        "actor_output_shape": list(full.shape),
        "executed_prefix_shape": list(selected.shape),
        "executed_prefix_max_abs_error": float(np.max(np.abs(full[:, :35] - selected))),
        "action_dim": int(loaded.actions.shape[-1]), "decisions_in_probe": 20,
        "critic_input_prefix_shape": [32, 35], "critic_head_shape": list(logits.shape),
        "critic_score_shape": list(np.mean(logits, axis=0).shape),
        "bc_weight_mode": config["bc_weight_mode"],
        "weight_rows": int(len(fields["bc_weight"])),
        "dataset_rows": int(len(fields["observations"])),
        "first_batch_weight_max_abs_error": weight_error,
        "eval_interval": 0, "eval_episodes": 0, "video_episodes": 0,
        "environment_horizon": horizon,
    }
    result["passed"] = bool(
        result["actor_output_shape"] == [20, 112]
        and result["executed_prefix_shape"] == [20, 35]
        and result["executed_prefix_max_abs_error"] == 0.0
        and result["action_dim"] == 7
        and result["critic_input_prefix_shape"] == [32, 35]
        and result["critic_head_shape"] == [2, 32]
        and result["critic_score_shape"] == [32]
        and result["weight_rows"] == result["dataset_rows"]
        and weight_error <= 1e-6
        and result["eval_interval"] == result["eval_episodes"] == result["video_episodes"] == 0
        and horizon == 1000
    )
    _dump(OUT / "b0.json", result)
    watch.set_counts(state_count=20, queue_size=0)
    watch.check()
    return result


def stage_checkpoint_audit(watch: StageProgressWatch) -> dict:
    save_root = OUT / "runs/GRAPH/seed0"
    checkpoints = []
    run_dirs = set()
    for step in STEPS:
        matches = list(save_root.rglob(f"params_{step}.pkl"))
        if len(matches) != 1:
            raise RuntimeError(f"expected one checkpoint at step {step}; found {len(matches)}")
        path = matches[0]
        run_dirs.add(path.parent)
        checkpoints.append({
            "step": step,
            "path": str(path.relative_to(ROOT)),
            "sha256": _sha256(path),
        })
    if len(run_dirs) != 1:
        raise RuntimeError(f"checkpoint files span run directories: {sorted(map(str, run_dirs))}")
    run_dir = run_dirs.pop()
    flags_path = run_dir / "flags.json"
    if not flags_path.is_file():
        raise FileNotFoundError(flags_path)
    flags = json.loads(flags_path.read_text())
    agent = flags.get("agent", {})
    expected_flags = {
        "run_group": "v21t-th-gc-tool-hang-ph-graph-s0",
        "seed": 0,
        "env_name": "tool_hang-ph-low_dim",
        "task_mode": "robomimic",
        "robomimic_task": "tool_hang",
        "robomimic_dataset_type": "ph",
        "robomimic_protocol": "absorbing_goal",
        "offline_steps": 300_000,
        "save_interval": 50_000,
        "eval_interval": 0,
        "eval_episodes": 0,
        "video_episodes": 0,
        "critic_mode": "graph",
        "agent.backup_horizon": 5,
        "agent.policy_chunk_size": 5,
        "agent.actor_pred_horizon": 16,
        "agent.use_chunk_critic": False,
        "agent.graph_target_level": "action",
        "agent.bc_weight_mode": "external",
    }
    observed_flags = {key: flags.get(key) for key in expected_flags if not key.startswith("agent.")}
    observed_flags.update({
        key: agent.get(key.removeprefix("agent."))
        for key in expected_flags if key.startswith("agent.")
    })
    mismatches = {
        key: {"expected": value, "observed": observed_flags.get(key)}
        for key, value in expected_flags.items() if observed_flags.get(key) != value
    }
    dataset_path = Path(str(flags.get("robomimic_dataset_path", ""))).expanduser().resolve()
    if dataset_path != SOURCE.resolve():
        mismatches["robomimic_dataset_path"] = {
            "expected": str(SOURCE.resolve()), "observed": str(dataset_path)
        }
    eval_files = []
    evaluation_rows = 0
    for path in run_dir.rglob("eval.csv"):
        lines = path.read_text(errors="replace").splitlines()
        rows = max(0, len(lines) - 1)
        evaluation_rows += rows
        eval_files.append({
            "path": str(path.relative_to(ROOT)),
            "line_count": len(lines),
            "data_rows": rows,
        })
    timing_files = list(run_dir.rglob("evaluation_wall_times.jsonl"))
    timing_rows = sum(
        len([line for line in path.read_text().splitlines() if line.strip()])
        for path in timing_files
    )
    resource_path = OUT / "logs/graph-train.resources.json"
    resources = json.loads(resource_path.read_text())
    if mismatches or evaluation_rows != 0 or timing_rows != 0 or resources.get("exit_code") != 0:
        raise RuntimeError(
            f"checkpoint/training audit failed: flags={mismatches}, "
            f"evaluation_rows={evaluation_rows}, evaluation_timing_rows={timing_rows}, "
            f"stage_exit={resources.get('exit_code')}"
        )
    result = {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "flags_path": str(flags_path.relative_to(ROOT)),
        "flags": observed_flags,
        "dataset_path": str(dataset_path),
        "checkpoints": checkpoints,
        "eval_files": eval_files,
        "evaluation_rows": evaluation_rows,
        "evaluation_timing_rows": timing_rows,
        "training_wall_seconds": resources["wall_seconds"],
        "memory_max_bytes": resources["memory_max_bytes"],
        "max_process_tree_pss_bytes": resources["max_process_tree_pss_bytes"],
        "max_process_tree_rss_bytes": resources["max_process_tree_rss_bytes"],
        "stage_exit_code": resources["exit_code"],
        "passed": True,
    }
    _dump(OUT / "training.json", result)
    watch.set_counts(state_count=len(checkpoints), queue_size=0)
    watch.check()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=(
        "gate", "recount", "graph", "targets", "b0", "checkpoint-audit",
    ))
    parser.add_argument("--memory-cap-bytes", type=int, default=int(
        os.environ.get("V21TTHGC_MEMORY_CAP_BYTES", "0")
    ))
    parser.add_argument("--abort-json", type=Path, default=Path(os.environ.get(
        "V21TTHGC_ABORT_JSON", str(OUT / "logs/abort.json")
    )))
    args = parser.parse_args()
    if args.memory_cap_bytes <= 0:
        raise ValueError("stage requires the per-stage MemoryMax from the stage runner")
    stages = {
        "gate": _stage_gate, "recount": stage_recount, "graph": stage_graph,
        "targets": stage_targets, "b0": stage_b0,
        "checkpoint-audit": stage_checkpoint_audit,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    watch = StageProgressWatch()
    result = stages[args.stage](watch)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    if args.stage == "recount":
        return 0
    passed = bool(result.get("passed", False))
    return 0 if passed else 4


if __name__ == "__main__":
    raise SystemExit(main())
