#!/usr/bin/env python3
"""Memory-capped v2.0c robomimic MH stages."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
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

from graphcritic.bridges.robomimic_events import (
    FIRST_MOVE_M, SETTLE_FRAMES, WINDOW, _closing_segment_starts, _opening,
    detect_events, rotate_vector_xyzw,
)
from graphcritic.envs.robomimic import RobomimicMH, load_robomimic_mh
from experiments.v19_memory import RSSWatch


SKILLS = {0: "better", 1: "okay", 2: "worse"}
EVENT_THRESHOLD = 0.80


def _out(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20c"


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _quantiles(values) -> list[float | None]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    return [float(v) for v in np.quantile(array, [0.1, 0.5, 0.9])] if len(array) else [None] * 3


def _alignment(data: RobomimicMH) -> dict:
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


def _event_rows(data: RobomimicMH, demo_id: int, event) -> tuple[np.ndarray, np.ndarray, int | None, np.ndarray]:
    lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
    obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
    opening = _opening(obs[:, 7:9])
    pos = obs[:, 9:12]
    disp = np.full(len(obs), np.nan, dtype=np.float64)
    if len(obs) > WINDOW:
        disp[WINDOW:] = np.linalg.norm(pos[WINDOW:] - pos[:-WINDOW], axis=1)
    return obs, disp, event.first_move, _closing_segment_starts(opening)


def _data_consistency(data: RobomimicMH, events_b) -> dict:
    obs = np.asarray(data.observations, dtype=np.float64)
    object_pos = obs[:, 9:12]
    eef_pos = obs[:, :3]
    delta_world = object_pos - eef_pos
    relative_raw = obs[:, 16:19]
    q_xyzw = obs[:, 3:7]
    hypotheses: dict[str, np.ndarray] = {
        "world_direct": relative_raw,
        "world_inverse": -relative_raw,
        "eef_xyzw_rotation_direct": rotate_vector_xyzw(q_xyzw, relative_raw),
        "eef_xyzw_rotation_inverse": -rotate_vector_xyzw(q_xyzw, relative_raw),
        "eef_xyzw_inverse_rotation_direct": rotate_vector_xyzw(np.column_stack((-q_xyzw[:, :3], q_xyzw[:, 3])), relative_raw),
        "eef_xyzw_inverse_rotation_inverse": -rotate_vector_xyzw(np.column_stack((-q_xyzw[:, :3], q_xyzw[:, 3])), relative_raw),
    }
    q_wxyz_reordered = q_xyzw[:, [1, 2, 3, 0]]
    hypotheses.update({
        "eef_wxyz_rotation_direct": rotate_vector_xyzw(q_wxyz_reordered, relative_raw),
        "eef_wxyz_rotation_inverse": -rotate_vector_xyzw(q_wxyz_reordered, relative_raw),
        "eef_wxyz_inverse_rotation_direct": rotate_vector_xyzw(np.column_stack((-q_wxyz_reordered[:, :3], q_wxyz_reordered[:, 3])), relative_raw),
        "eef_wxyz_inverse_rotation_inverse": -rotate_vector_xyzw(np.column_stack((-q_wxyz_reordered[:, :3], q_wxyz_reordered[:, 3])), relative_raw),
    })
    hypothesis_errors = {
        key: np.linalg.norm(value - delta_world, axis=1)
        for key, value in hypotheses.items()
    }
    best_name = min(hypothesis_errors, key=lambda key: float(np.quantile(hypothesis_errors[key], .5)))
    chosen_world = hypotheses[best_name]
    chosen_error = hypothesis_errors[best_name]
    convention = {
        "world_direct": "world-frame translation, EEF-to-object direction",
        "world_inverse": "world-frame translation, object-to-EEF direction",
        "eef_xyzw_rotation_direct": "EEF-frame translation, xyzw EEF quaternion, R_eef @ rel, EEF-to-object direction",
        "eef_xyzw_rotation_inverse": "EEF-frame translation, xyzw EEF quaternion, R_eef @ rel, object-to-EEF direction",
        "eef_xyzw_inverse_rotation_direct": "EEF-frame translation, xyzw EEF quaternion, R_eef.T @ rel, EEF-to-object direction",
        "eef_xyzw_inverse_rotation_inverse": "EEF-frame translation, xyzw EEF quaternion, R_eef.T @ rel, object-to-EEF direction",
        "eef_wxyz_rotation_direct": "EEF-frame translation, wxyz EEF quaternion, R_eef @ rel, EEF-to-object direction",
        "eef_wxyz_rotation_inverse": "EEF-frame translation, wxyz EEF quaternion, R_eef @ rel, object-to-EEF direction",
        "eef_wxyz_inverse_rotation_direct": "EEF-frame translation, wxyz EEF quaternion, R_eef.T @ rel, EEF-to-object direction",
        "eef_wxyz_inverse_rotation_inverse": "EEF-frame translation, wxyz EEF quaternion, R_eef.T @ rel, object-to-EEF direction",
    }[best_name]
    transport_changes = []
    window_count = 0
    for event in events_b:
        if event.grasp_row is None:
            continue
        lo, hi = map(int, data.demo_offsets[event.demo_id:event.demo_id + 2])
        local_obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
        local_rel = local_obs[:, 16:19]
        local_q = local_obs[:, 3:7]
        if best_name.startswith("world_"):
            rel = local_rel
        elif "wxyz" in best_name:
            local_q = local_q[:, [1, 2, 3, 0]]
            if "inverse_rotation" in best_name:
                local_q = np.column_stack((-local_q[:, :3], local_q[:, 3]))
            rel = rotate_vector_xyzw(local_q, local_rel)
        else:
            if "inverse_rotation" in best_name:
                local_q = np.column_stack((-local_q[:, :3], local_q[:, 3]))
            rel = rotate_vector_xyzw(local_q, local_rel)
        if best_name.endswith("inverse"):
            rel = -rel
        # Use only the part after a detected grasp and before success/end.
        begin = int(event.grasp_row)
        stop = min(int(event.first_success), len(local_obs) - 1)
        if stop - begin < WINDOW:
            continue
        delta = np.linalg.norm(rel[begin + WINDOW:stop + 1] - rel[begin:stop + 1 - WINDOW], axis=1)
        transport_changes.extend(delta.tolist())
        window_count += len(delta)
    return {
        "object_observation_layout": [
            {"field": "object position", "slice": "obs[9:12]", "dim": 3},
            {"field": "object quaternion (xyzw)", "slice": "obs[12:16]", "dim": 4},
            {"field": "relative translation", "slice": "obs[16:19]", "dim": 3},
            {"field": "relative quaternion (xyzw)", "slice": "obs[19:23]", "dim": 4},
        ],
        "relative_translation_coordinate_and_direction": convention,
        "best_coordinate_hypothesis": best_name,
        "best_hypothesis_error_m_p50_p99": [float(np.quantile(chosen_error, .5)), float(np.quantile(chosen_error, .99))],
        "all_coordinate_hypothesis_errors_m_p50_p99": {
            name: [float(np.quantile(error, .5)), float(np.quantile(error, .99))]
            for name, error in hypothesis_errors.items()
        },
        "world_eef_object_distance_m_p50_p99": [
            float(np.quantile(np.linalg.norm(delta_world, axis=1), .5)),
            float(np.quantile(np.linalg.norm(delta_world, axis=1), .99)),
        ],
        "transport_relative_position_change_per_5frame_window_m_p50_p90": _quantiles(transport_changes)[1:],
        "transport_window_count": window_count,
    }


def _sample_demo_csvs(data: RobomimicMH, output: Path, selected_events) -> list[str]:
    rng = np.random.default_rng(0)
    paths = []
    by_id = {event.demo_id: event for event in selected_events}
    for skill, name in SKILLS.items():
        ids = np.flatnonzero(data.demo_skill == skill)
        selected = np.sort(rng.choice(ids, size=min(4, len(ids)), replace=False))
        for demo_id in selected:
            lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
            obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
            event = by_id[int(demo_id)]
            opening = _opening(obs[:, 7:9])
            pos = obs[:, 9:12]
            eef_dist = np.linalg.norm(obs[:, :3] - pos, axis=1)
            disp = np.full(len(obs), np.nan)
            if len(obs) > WINDOW:
                disp[WINDOW:] = np.linalg.norm(pos[WINDOW:] - pos[:-WINDOW], axis=1)
            path = output / "event_samples" / f"{name}_{int(demo_id):03d}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("frame", "gripper_opening_q0_minus_q1", "object_displacement_5frame_m",
                                 "eef_object_distance_world_m", "settling_frame", "first_move_frame",
                                 "closing_start_frame", "grasp_frame"))
                for frame in range(len(obs)):
                    writer.writerow((frame, f"{opening[frame]:.9g}",
                                     "" if not np.isfinite(disp[frame]) else f"{disp[frame]:.9g}",
                                     f"{eef_dist[frame]:.9g}", event.settling_frame or "",
                                     event.first_move or "", event.close_start if event.close_start is not None else "",
                                     event.grasp_row if event.grasp_row is not None else ""))
            paths.append(str(path.relative_to(ROOT)))
    return paths


def stage_s1(task: str, watch: RSSWatch) -> int:
    started = time.perf_counter()
    data = load_robomimic_mh(task)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    alignment = _alignment(data)
    events_a = detect_events(data, definition="A", ignore_initial_settling=True)
    events_b = detect_events(data, definition="B", ignore_initial_settling=True)
    frac_a = float(np.mean([e.grasp_row is not None for e in events_a]))
    frac_b = float(np.mean([e.grasp_row is not None for e in events_b]))
    selected = "A" if frac_a >= EVENT_THRESHOLD else "B"
    selected_events = events_a if selected == "A" else events_b
    coverage = frac_a if selected == "A" else frac_b
    qpos = np.asarray(data.observations[:, 7:9], dtype=np.float64)
    opening = _opening(qpos)
    order = {"closing_start_before_first_move": 0, "first_move_before_closing_start": 0,
             "simultaneous": 0, "missing_closing_or_move": 0}
    first_close_values, first_move_values = [], []
    settling_values, pre_settle_max_values = [], []
    for demo_id, selected_event in enumerate(selected_events):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
        close_segments = _closing_segment_starts(_opening(obs[:, 7:9]))
        close = int(close_segments[0]) if len(close_segments) else None
        move_end = selected_event.first_move
        if selected_event.settling_frame is not None:
            settling_values.append(selected_event.settling_frame)
        if selected_event.pre_settle_max_displacement is not None:
            pre_settle_max_values.append(selected_event.pre_settle_max_displacement)
        if close is not None:
            first_close_values.append(float(close))
        if move_end is not None:
            first_move_values.append(float(move_end))
        if close is None or move_end is None:
            order["missing_closing_or_move"] += 1
        elif close < move_end:
            order["closing_start_before_first_move"] += 1
        elif move_end < close:
            order["first_move_before_closing_start"] += 1
        else:
            order["simultaneous"] += 1
    data_checks = _data_consistency(data, events_b)
    csv_paths = _sample_demo_csvs(data, _out(task), selected_events)
    output = _out(task)
    _write_json(output / "events.json", [asdict(e) for e in selected_events])
    excluded_by_skill = {}
    undetected_by_skill = {}
    for skill, name in SKILLS.items():
        skill_events = [e for e in selected_events if e.worker_skill == skill]
        excluded_by_skill[name] = int(sum(not e.detected for e in skill_events))
        undetected_by_skill[name] = int(sum(e.grasp_row is None for e in skill_events))
    result = {
        "stage": "S1-v2.0c", "task": task, "dataset": str(data.path),
        "dataset_id": data.dataset_id, "dataset_sha256": data.dataset_id.rsplit(":", 1)[-1],
        "rows": len(data.observations), "demos": len(data.demo_names),
        "observation_dim": int(data.observations.shape[1]), "action_dim": int(data.actions.shape[1]),
        "qc_alignment": alignment,
        "v20_simulator_pose_replay": "not run; v2.0 large replay error retained as an uninvestigated simulator/demo convention mismatch per instruction",
        "data_consistency": data_checks,
        "settling": {
            "definition": "first ten consecutive per-frame object displacements <1 mm; frame is the end of that run",
            "found_count": len(settling_values), "not_found_count": len(data.demo_names) - len(settling_values),
            "settling_frame_p10_p50_p90": _quantiles(settling_values),
            "pre_settle_max_displacement_m_p50": float(np.quantile(pre_settle_max_values, .5)) if pre_settle_max_values else None,
        },
        "gripper_qpos": {
            "definition": "opening = q0 - q1", "q0_min_max_p10_p50_p90": [float(qpos[:, 0].min()), float(qpos[:, 0].max()), *_quantiles(qpos[:, 0])],
            "q1_min_max_p10_p50_p90": [float(qpos[:, 1].min()), float(qpos[:, 1].max()), *_quantiles(qpos[:, 1])],
            "opening_min_max_p10_p50_p90": [float(opening.min()), float(opening.max()), *_quantiles(opening)],
        },
        "event_order": {
            "counts": order,
            "closing_start_frame_p10_p50_p90": _quantiles(first_close_values),
            "settled_first_object_move_frame_p10_p50_p90": _quantiles(first_move_values),
        },
        "grasp_detection": {
            "definition_A": {"detected": int(sum(e.grasp_row is not None for e in events_a)), "usable_pregrasp": int(sum(e.detected for e in events_a)), "total": len(events_a), "fraction": frac_a},
            "definition_B": {"detected": int(sum(e.grasp_row is not None for e in events_b)), "usable_pregrasp": int(sum(e.detected for e in events_b)), "total": len(events_b), "fraction": frac_b},
            "selected": selected, "threshold": EVENT_THRESHOLD,
            "selected_detected": int(sum(e.grasp_row is not None for e in selected_events)),
            "selected_usable_pregrasp": int(sum(e.detected for e in selected_events)),
            "selected_fraction": coverage,
            "primitive_excluded_by_skill": excluded_by_skill,
            "predicate_undetected_by_skill": undetected_by_skill,
            "gate_passed": bool(alignment["passed"] and coverage >= EVENT_THRESHOLD),
            "A_events": [asdict(e) for e in events_a], "B_events": [asdict(e) for e in events_b],
        },
        "episode_lengths_frames_p10_p50_p90_by_skill": {
            name: _quantiles(data.demo_lengths[data.demo_skill == skill]) for skill, name in SKILLS.items()
        },
        "sample_csv_paths": csv_paths,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write_json(output / "s1.json", result)
    watch.check()
    return 0 if result["grasp_detection"]["gate_passed"] else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("s1", "s2", "s3"), required=True)
    parser.add_argument("--task", choices=("can", "square"), required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    args = parser.parse_args()
    output = _out(args.task)
    output.mkdir(parents=True, exist_ok=True)
    abort = output / f"memory_abort_{args.stage}.json"
    with RSSWatch(f"v20c-{args.task}-{args.stage}", args.memory_cap_bytes, abort, interval_s=1.0) as watch:
        if args.stage == "s1":
            return stage_s1(args.task, watch)
        raise RuntimeError("v2.0c S2/S3 implementation has not been enabled yet")


if __name__ == "__main__":
    raise SystemExit(main())
