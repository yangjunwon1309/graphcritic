#!/usr/bin/env python3
"""S1–S3 diagnostics for the v2.0 robomimic MH single-object graph."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
QC_ROOT = ROOT / "third_party" / "qc"
for entry in (str(ROOT), str(QC_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import linregress, spearmanr

from graphcritic.bridges.robomimic_events import (
    DemoEvent,
    WINDOW,
    cell_match,
    detect_events,
    object_cell,
    physical_time_reference_rates,
    quaternion_angle,
    robot_frame,
    stationary_nodes,
    trailing_windows,
)
from graphcritic.bridges.single_object_graph import (
    build_single_object_graph,
    direct_start_cost,
    graph_route_summary,
    heldout_better_demos,
    make_discounted_targets,
    node_potentials,
    save_primitive_table,
    save_single_object_graph,
    save_v20_targets,
    select_discount,
)
from graphcritic.envs.robomimic import RobomimicMH, load_robomimic_mh, pose_error_against_simulator
from graphcritic.io import load_targets
from experiments.v19_memory import RSSWatch


SKILL_NAMES = {0: "better", 1: "okay", 2: "worse"}
PHASE_NAMES = {0: "approach", 1: "transport", 2: "other"}


def _json_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _out_dir(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20"


def _load_events(path: Path) -> tuple[DemoEvent, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return tuple(DemoEvent(**item) for item in raw)


def _transition_alignment(data: RobomimicMH) -> dict:
    from envs.robomimic_utils import get_dataset, make_env

    env = make_env(data.env_name, seed=0)
    try:
        qc = get_dataset(env, data.env_name)
    finally:
        env.close()
    checks = {
        "observations": np.array_equal(np.asarray(qc["observations"], dtype=np.float32), data.observations),
        "next_observations": np.array_equal(np.asarray(qc["next_observations"], dtype=np.float32), data.next_observations),
        "actions": np.array_equal(np.asarray(qc["actions"], dtype=np.float32), data.actions),
        "rewards": np.array_equal(np.asarray(qc["rewards"], dtype=np.float32).reshape(-1), data.rewards),
        "terminals": np.array_equal(np.asarray(qc["terminals"], dtype=bool).reshape(-1), data.terminals),
        "masks": np.array_equal(np.asarray(qc["masks"], dtype=np.float32).reshape(-1), 1.0 - data.terminals.astype(np.float32)),
    }
    return {"row_count": len(data.observations), "qc_row_count": len(qc["observations"]),
            "checks": checks, "passed": all(checks.values())}


def _event_json(events: tuple[DemoEvent, ...]) -> list[dict]:
    return [_json_safe(asdict(event)) for event in events]


def stage_s1(task: str, watch: RSSWatch) -> int:
    started = time.perf_counter()
    data = load_robomimic_mh(task)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    alignment = _transition_alignment(data)
    pose = pose_error_against_simulator(data, samples_per_demo=4, seed=0)
    events = detect_events(data)
    coverage = sum(event.detected for event in events) / len(events)
    results = {
        "stage": "S1",
        "task": task,
        "path": str(data.path),
        "dataset_id": data.dataset_id,
        "sha256": data.dataset_id.rsplit(":", 1)[-1],
        "rows": int(len(data.observations)),
        "demos": int(len(data.demo_names)),
        "observation_dim": int(data.observations.shape[1]),
        "action_dim": int(data.actions.shape[1]),
        "qc_alignment": alignment,
        "pose_check": pose,
        "event_detection": {
            "detected": int(sum(event.detected for event in events)),
            "total": len(events),
            "fraction": float(coverage),
            "missing_demo_ids": [event.demo_id for event in events if not event.detected],
        },
        "episode_lengths": {
            name: np.quantile(data.demo_lengths[data.demo_skill == skill], [0.1, 0.5, 0.9]).tolist()
            for skill, name in SKILL_NAMES.items()
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = _out_dir(task)
    _json_write(output / "s1.json", _json_safe(results))
    _json_write(output / "events.json", _event_json(events))
    passed = (
        alignment["passed"]
        and pose["position_error_m_max"] < 0.001
        and coverage >= 0.95
    )
    results["gate_passed"] = bool(passed)
    _json_write(output / "s1.json", _json_safe(results))
    watch.check()
    return 0 if passed else 2


def _reset_starts(env_name: str, count: int = 50) -> np.ndarray:
    from envs.robomimic_utils import make_env

    env = make_env(env_name, seed=0)
    starts = []
    try:
        for seed in range(count):
            # The QC robomimic wrapper ignores reset(options=...), but its
            # seed method controls the underlying reset sampling.
            env.seed(seed)
            obs, _ = env.reset()
            starts.append(np.asarray(obs, dtype=np.float32))
    finally:
        env.close()
    return np.stack(starts)


def _quantiles(values: np.ndarray) -> list[float | None]:
    rows = np.asarray(values, dtype=np.float64)
    rows = rows[np.isfinite(rows)]
    if not len(rows):
        return [None, None, None]
    return [float(v) for v in np.quantile(rows, [0.1, 0.5, 0.9])]


def _d1_summary(data: RobomimicMH, events: tuple[DemoEvent, ...], graph, heldout: np.ndarray) -> tuple[dict, dict]:
    starts = _reset_starts(data.env_name, 50)
    c_start = []
    cell_match_count = 0
    vocab_cells = set(graph.primitive_table.start_cell)
    for obs in starts:
        value, matched = direct_start_cost(data, graph, obs)
        c_start.append(value)
        cell_match_count += int(matched)
    c_start_arr = np.asarray(c_start, dtype=np.float64)
    gamma = select_discount(c_start_arr)
    skill_medians = {}
    for skill, name in SKILL_NAMES.items():
        lengths = np.asarray(data.demo_lengths[data.demo_skill == skill], dtype=np.float64)
        skill_medians[name] = float(np.median(lengths))
    reduction = graph.self_cost_steps - graph.cost_steps
    usable = graph.included_rows & np.isfinite(graph.cost_steps) & np.isfinite(graph.self_cost_steps)
    reduced = usable & (reduction > 1e-8)
    starts_summary = {
        "count": int(len(starts)),
        "cell_match_count": int(cell_match_count),
        "cell_match_fraction": cell_match_count / len(starts),
        "reachable_count": int(np.count_nonzero(np.isfinite(c_start_arr))),
        "c_start_p10_p50_p90": _quantiles(c_start_arr),
        "skill_median_demo_frames": skill_medians,
        "c_start_p50_over_skill_median": {
            name: float(np.nanmedian(c_start_arr) / median) for name, median in skill_medians.items()
        },
        "gamma_selection": gamma,
        "cell_vocabulary_count": len(vocab_cells),
    }
    d1 = {
        "task": data.task,
        "demo_count_by_skill": {name: int(np.count_nonzero(data.demo_skill == skill)) for skill, name in SKILL_NAMES.items()},
        "episode_length_frames_by_skill_p10_p50_p90": {
            name: _quantiles(data.demo_lengths[data.demo_skill == skill])
            for skill, name in SKILL_NAMES.items()
        },
        "start_cell_demo_count_p10_p50_p90": _quantiles(np.asarray(list(_cell_demo_counts(data, events).values()))),
        "stationary_nodes": int(sum(np.count_nonzero(stationary_nodes(
            data.observations[int(data.demo_offsets[e.demo_id]):int(data.demo_offsets[e.demo_id + 1])], e
        ) & graph.included_rows[int(data.demo_offsets[e.demo_id]):int(data.demo_offsets[e.demo_id + 1])])
            for e in events if e.detected)),
        "stationary_nodes_with_finite_phi": int(np.count_nonzero(graph.has_potential)),
        "potential_rate_over_stationary": float(np.count_nonzero(graph.has_potential) / max(1, sum(
            np.count_nonzero(stationary_nodes(data.observations[int(data.demo_offsets[e.demo_id]):int(data.demo_offsets[e.demo_id + 1])], e)
                             & graph.included_rows[int(data.demo_offsets[e.demo_id]):int(data.demo_offsets[e.demo_id + 1])])
            for e in events if e.detected
        ))),
        "g0_to_graph_cost_decreased_fraction": float(np.count_nonzero(reduced) / max(1, np.count_nonzero(usable))),
        "cost_reduction_p50_p90_frames": _quantiles(reduction[reduced])[-2:],
        "start_states": starts_summary,
        "route_summary": graph_route_summary(graph, data),
        "heldout_better_demo_ids": np.asarray(heldout, dtype=np.int64).tolist(),
    }
    return d1, starts_summary


def _cell_demo_counts(data: RobomimicMH, events: tuple[DemoEvent, ...]) -> dict[tuple[int, ...], int]:
    counts: dict[tuple[int, ...], int] = {}
    for event in events:
        if event.detected and event.start_cell is not None:
            counts[event.start_cell] = counts.get(event.start_cell, 0) + 1
    return counts


def stage_s2(task: str, watch: RSSWatch) -> int:
    started = time.perf_counter()
    data = load_robomimic_mh(task)
    events = _load_events(_out_dir(task) / "events.json")
    heldout = heldout_better_demos(data, fraction=0.10, seed=0)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    graph = build_single_object_graph(data, events, excluded_demos=heldout)
    d1, starts = _d1_summary(data, events, graph, heldout)
    gamma = float(starts["gamma_selection"]["gamma_selected"])
    loss_override = graph.included_rows
    targets = make_discounted_targets(data, graph, gamma, h=WINDOW, loss_mask_override=loss_override)
    output = _out_dir(task)
    graph_dir = output / "graph"
    save_single_object_graph(graph, graph_dir / "graph")
    save_primitive_table(graph.primitive_table, output / "primitives.npz")
    target_hash = save_v20_targets(targets, graph_dir / "targets.npz", graph_metadata=graph.metadata)
    # G0 is a report-only baseline using each row's own demonstration tail.
    import dataclasses
    g0_graph_hash = __import__("hashlib").sha256((graph.graph_hash + ":G0").encode()).hexdigest()
    g0_graph = dataclasses.replace(graph, cost_steps=graph.self_cost_steps,
                                   graph_hash=g0_graph_hash, has_potential=np.zeros_like(graph.has_potential))
    g0_targets = make_discounted_targets(data, g0_graph, gamma, h=WINDOW, loss_mask_override=graph.included_rows)
    g0_hash = save_v20_targets(g0_targets, graph_dir / "g0_targets.npz", graph_metadata={"graph_hash": g0_graph_hash})
    loaded = load_targets(graph_dir / "targets.npz", expected_dataset_id=data.dataset_id, require_loss_mask=True)
    if loaded.graph_hash != graph.graph_hash or loaded.h != WINDOW or loaded.kind != "discounted":
        raise ValueError("v2.0 QC target reload validation failed")
    finite = targets.loss_mask
    c_y = targets.y[finite]
    target_summary = {
        "graph_hash": graph.graph_hash,
        "target_content_hash": target_hash,
        "g0_target_content_hash": g0_hash,
        "dataset_id": data.dataset_id,
        "gamma": gamma,
        "h": WINDOW,
        "rows": int(len(targets.y)),
        "valid_fraction": float(np.mean(targets.valid)),
        "loss_mask_fraction": float(np.mean(targets.loss_mask)),
        "capped_fraction": float(np.mean(targets.source[finite] == 2)) if np.any(finite) else None,
        "y_mean_p50_p90_max": [float(np.mean(c_y)), *_quantiles(c_y)[1:], float(np.max(c_y))] if len(c_y) else [],
        "y_normalized_p10_p50_p90": [float(x) for x in np.quantile(c_y * (1.0 - gamma), [0.1, 0.5, 0.9])] if len(c_y) else [],
    }
    output_summary = {
        "stage": "S2-D1",
        "task": task,
        "elapsed_seconds": time.perf_counter() - started,
        "graph": graph.metadata,
        "d1": d1,
        "targets": target_summary,
    }
    _json_write(output / "s2.json", _json_safe(output_summary))
    watch.check()
    return 0


def _canonical_robot_windows(obs: np.ndarray) -> np.ndarray:
    rows = robot_frame(obs).astype(np.float64)
    quat = rows[:, 3:7]
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
    quat *= np.where(quat[:, 3:4] < 0.0, -1.0, 1.0)
    rows[:, 3:7] = quat
    return trailing_windows(rows, WINDOW).reshape(len(rows), -1)


def _canonical_robot_window(frames: np.ndarray) -> np.ndarray:
    """Canonicalized flattened robot window ending at the final provided frame."""
    rows = robot_frame(frames).astype(np.float64)
    if rows.ndim != 2 or len(rows) == 0:
        raise ValueError("robot window must contain at least one observation")
    rows = rows[-WINDOW:].copy()
    quat = rows[:, 3:7]
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
    quat *= np.where(quat[:, 3:4] < 0.0, -1.0, 1.0)
    rows[:, 3:7] = quat
    if len(rows) < WINDOW:
        rows = np.concatenate((np.repeat(rows[:1], WINDOW - len(rows), axis=0), rows), axis=0)
    return rows.reshape(-1)


def _closest_data_cost(
    data: RobomimicMH,
    graph,
    object_tree: cKDTree,
    training_rows: np.ndarray,
    training_windows: np.ndarray,
    window_mean: np.ndarray,
    window_std: np.ndarray,
    obs: np.ndarray,
    query_window: np.ndarray | None = None,
) -> tuple[float | None, int | None]:
    target = np.asarray(obs, dtype=np.float64)
    xyz = target[9:12]
    candidate_local = object_tree.query_ball_point(xyz, 0.04)
    if not candidate_local:
        return None, None
    candidate_rows = training_rows[np.asarray(candidate_local, dtype=np.int64)]
    poses = data.observations[candidate_rows, 9:16]
    keep = np.linalg.norm(poses[:, :3] - target[9:12][None, :], axis=1) <= 0.04
    if data.task == "square" and np.any(keep):
        angles = quaternion_angle(poses[:, 3:7], np.broadcast_to(target[12:16], poses[:, 3:7].shape))
        keep &= angles <= math.radians(15.0)
    candidate_rows = candidate_rows[keep]
    if not len(candidate_rows):
        return None, None
    local_ids = np.searchsorted(training_rows, candidate_rows)
    query_window = _canonical_robot_window(target[None]) if query_window is None else np.asarray(query_window, dtype=np.float64)
    query_norm = (query_window - window_mean) / window_std
    delta = (training_windows[local_ids] - query_norm[None, :]).astype(np.float64)
    nearest = int(local_ids[int(np.argmin(np.einsum("ij,ij->i", delta, delta)))])
    row = int(training_rows[nearest])
    value = float(graph.cost_steps[row])
    return (value if np.isfinite(value) else None), row


def _phase_for_row(obs: np.ndarray, event: DemoEvent, row: int) -> int:
    if event.close_start is not None and row < event.close_start:
        return 0
    if row < event.first_success:
        return 1
    return 2


def _g1_for_task(data: RobomimicMH, events: tuple[DemoEvent, ...], graph, heldout: np.ndarray,
                 watch: RSSWatch) -> dict:
    training_rows = np.flatnonzero(graph.included_rows & np.isfinite(graph.cost_steps)).astype(np.int64)
    training_windows = _canonical_robot_windows(data.observations[training_rows])
    window_mean = training_windows.mean(axis=0, dtype=np.float64)
    window_std = training_windows.std(axis=0, dtype=np.float64)
    window_std[window_std < 1e-6] = 1.0
    train_obj = data.observations[training_rows, 9:12].astype(np.float64)
    object_tree = cKDTree(train_obj)
    # The stored train windows are normalized once; object matching and robot
    # ranking then use disjoint, explicit metrics.
    training_windows_norm = (training_windows - window_mean) / window_std
    # _closest_data_cost expects normalized windows and the same feature stats.
    tree_local_rows = training_rows
    c_start_outputs = []
    episode_rho: list[float] = []
    episode_slope: list[float] = []
    all_points = 0
    unmatched = 0
    delta_by_phase: dict[int, list[float]] = {0: [], 1: [], 2: []}
    grasp_delta: list[float] = []
    primitive_cells = set(graph.primitive_table.start_cell)
    stationary_candidate_count = 0
    stationary_matched_cell_count = 0
    stationary_finite_phi_count = 0
    stationary_selected_tau: list[float] = []
    row_diagnostics = []
    for demo_id in np.asarray(heldout, dtype=np.int64):
        event = events[int(demo_id)]
        lo, hi = map(int, data.demo_offsets[int(demo_id):int(demo_id) + 2])
        obs = data.observations[lo:hi]
        stationary = stationary_nodes(obs, event)
        sampled = np.arange(0, len(obs), WINDOW, dtype=np.int64)
        times: list[int] = []
        costs: list[float] = []
        phases: list[int] = []
        match_rows: list[int | None] = []
        for row in sampled:
            if stationary[int(row)]:
                stationary_candidate_count += 1
                if object_cell(obs[int(row), 9:16], data.task) in primitive_cells:
                    stationary_matched_cell_count += 1
                val, _, selected_tau = node_potentials(
                    data.task, obs[int(row):int(row) + 1], np.asarray([True]), graph.primitive_table, graph.rates,
                )
                cost_value = float(val[0]) if np.isfinite(val[0]) else None
                if cost_value is not None:
                    stationary_finite_phi_count += 1
                    stationary_selected_tau.append(float(selected_tau[0]))
                match_row = None
            else:
                cost_value, match_row = _closest_data_cost(
                    data, graph, object_tree, tree_local_rows, training_windows_norm,
                    window_mean, window_std, obs[int(row)],
                    query_window=_canonical_robot_window(obs[max(0, int(row) - WINDOW + 1):int(row) + 1]),
                )
            times.append(int(row))
            phases.append(_phase_for_row(obs[int(row)], event, int(row)))
            costs.append(float(cost_value) if cost_value is not None else float("nan"))
            match_rows.append(match_row)
        finite = np.isfinite(costs)
        unmatched += int(np.count_nonzero(~finite))
        all_points += len(costs)
        t = np.asarray(times, dtype=np.float64)[finite]
        c = np.asarray(costs, dtype=np.float64)[finite]
        if len(c) >= 3 and np.std(c) > 0:
            rho = spearmanr(c, t).statistic
            episode_rho.append(float(rho) if np.isfinite(rho) else 0.0)
            episode_slope.append(float(linregress(t, c).slope))
        for j in range(1, len(costs)):
            if not (np.isfinite(costs[j - 1]) and np.isfinite(costs[j])):
                continue
            delta = float(costs[j] - costs[j - 1])
            phase = phases[j - 1]
            delta_by_phase[phase].append(delta)
            if event.close_start is not None and times[j - 1] < event.close_start <= times[j]:
                grasp_delta.append(delta)
        row_diagnostics.append({
            "demo_id": int(demo_id),
            "skill": "better",
            "sampled_time": times,
            "C": [float(x) if np.isfinite(x) else None for x in costs],
            "phase": [PHASE_NAMES[x] for x in phases],
            "matched_data_row": match_rows,
            "close_start": event.close_start,
        })
        watch.set_counts(state_count=all_points, queue_size=0)
        watch.check()
    phase_summary = {}
    approach_positive = 1.0
    for phase, values in delta_by_phase.items():
        arr = np.asarray(values, dtype=np.float64)
        phase_summary[PHASE_NAMES[phase]] = {
            "n": int(len(arr)),
            "mean_delta_per_chunk": float(np.mean(arr)) if len(arr) else None,
            "median_delta_per_chunk": float(np.median(arr)) if len(arr) else None,
            "positive_fraction": float(np.mean(arr > 0.0)) if len(arr) else None,
        }
        if phase == 0 and len(arr):
            approach_positive = float(np.mean(arr > 0.0))
    return {
        "heldout_demo_count": len(heldout),
        "sample_interval_frames": WINDOW,
        "sampled_state_count": all_points,
        "unmatched_state_count": unmatched,
        "unmatched_fraction": float(unmatched / max(1, all_points)),
        "stationary_queries": stationary_candidate_count,
        "stationary_cell_match_count": stationary_matched_cell_count,
        "stationary_finite_phi_count": stationary_finite_phi_count,
        "stationary_finite_phi_fraction": stationary_finite_phi_count / max(1, stationary_candidate_count),
        "stationary_selected_tau_p10_p50_p90": _quantiles(np.asarray(stationary_selected_tau)),
        "episode_spearman_p10_p50_p90": [float(x) for x in np.quantile(episode_rho, [0.1, 0.5, 0.9])] if episode_rho else [None] * 3,
        "episode_slope_steps_per_frame_p10_p50_p90": [float(x) for x in np.quantile(episode_slope, [0.1, 0.5, 0.9])] if episode_slope else [None] * 3,
        "phase_delta": phase_summary,
        "approach_positive_fraction": approach_positive,
        "grasp_transition_delta_p10_p50_p90": [float(x) for x in np.quantile(grasp_delta, [0.1, 0.5, 0.9])] if grasp_delta else [None] * 3,
        "episodes": row_diagnostics,
        "training_node_count": len(training_rows),
    }


def stage_s3(task: str, watch: RSSWatch) -> int:
    started = time.perf_counter()
    data = load_robomimic_mh(task)
    events = _load_events(_out_dir(task) / "events.json")
    heldout = heldout_better_demos(data, fraction=0.10, seed=0)
    graph = build_single_object_graph(data, events, excluded_demos=heldout)
    diagnostics = _g1_for_task(data, events, graph, heldout, watch)
    passed = (
        diagnostics["episode_spearman_p10_p50_p90"][1] is not None
        and diagnostics["episode_spearman_p10_p50_p90"][1] <= -0.8
        and diagnostics["approach_positive_fraction"] <= 0.25
    )
    result = {
        "stage": "S3-G1",
        "task": task,
        "graph_hash": graph.graph_hash,
        "gate_passed": bool(passed),
        "gate": {"spearman_median_max": -0.8, "approach_positive_fraction_max": 0.25},
        "diagnostics": diagnostics,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _json_write(_out_dir(task) / "g1.json", _json_safe(result))
    watch.check()
    return 0 if passed else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("s1", "s2", "s3"), required=True)
    parser.add_argument("--task", choices=("can", "square"), required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    args = parser.parse_args()
    output = _out_dir(args.task)
    output.mkdir(parents=True, exist_ok=True)
    abort_json = output / f"memory_abort_{args.stage}.json"
    with RSSWatch(f"v20-{args.task}-{args.stage}", args.memory_cap_bytes, abort_json, interval_s=1.0) as watch:
        if args.stage == "s1":
            return stage_s1(args.task, watch)
        if args.stage == "s2":
            return stage_s2(args.task, watch)
        return stage_s3(args.task, watch)


if __name__ == "__main__":
    raise SystemExit(main())
