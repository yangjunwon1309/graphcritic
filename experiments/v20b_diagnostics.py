#!/usr/bin/env python3
"""Memory-capped v2.0b robomimic MH stages."""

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
    FIRST_MOVE_M,
    WINDOW,
    _closing_segment_starts,
    _opening,
    detect_events,
)
from graphcritic.envs.robomimic import RobomimicMH, load_robomimic_mh
from experiments.v19_memory import RSSWatch


SKILLS = {0: "better", 1: "okay", 2: "worse"}


def _out(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20b"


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


def _event_rows(data: RobomimicMH, demo_id: int) -> tuple[np.ndarray, np.ndarray, int | None, np.ndarray]:
    lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
    obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
    opening = _opening(obs[:, 7:9])
    pos = obs[:, 9:12]
    move_end = None
    disp = np.full(len(obs), np.nan, dtype=np.float64)
    if len(obs) > WINDOW:
        window_disp = np.linalg.norm(pos[WINDOW:] - pos[:-WINDOW], axis=1)
        disp[WINDOW:] = window_disp
        hit = np.flatnonzero(window_disp > FIRST_MOVE_M)
        if len(hit):
            move_end = int(hit[0] + WINDOW)
    close_starts = _closing_segment_starts(opening)
    first_close = int(close_starts[0]) if len(close_starts) else None
    return obs, disp, move_end, (close_starts if first_close is not None else close_starts)


def _data_consistency(data: RobomimicMH, events_b) -> dict:
    obs = np.asarray(data.observations, dtype=np.float64)
    # robomimic object low_dim layout: pose(7), object-to-eef translation(3),
    # object-to-eef quaternion(4). The stored translation points object→EEF.
    relative = obs[:, 16:19]
    position_error = np.linalg.norm(obs[:, 9:12] + relative - obs[:, :3], axis=1)
    transport_changes = []
    for event in events_b:
        if event.grasp_row is None:
            continue
        lo, hi = map(int, data.demo_offsets[event.demo_id:event.demo_id + 2])
        local = data.observations[lo:hi, 16:19].astype(np.float64)
        stop = min(int(event.first_success), len(local) - 1)
        begin = int(event.grasp_row)
        if stop - begin < WINDOW:
            continue
        delta = np.linalg.norm(local[begin + WINDOW:stop + 1] - local[begin:stop + 1 - WINDOW], axis=1)
        transport_changes.extend(delta.tolist())
    return {
        "object_observation_layout": [
            {"field": "object position", "slice": "obs[9:12]", "dim": 3},
            {"field": "object quaternion (xyzw)", "slice": "obs[12:16]", "dim": 4},
            {"field": "object-to-eef relative position", "slice": "obs[16:19]", "dim": 3},
            {"field": "object-to-eef relative quaternion", "slice": "obs[19:23]", "dim": 4},
        ],
        "position_plus_relative_minus_eef_error_m_p50_p99": [
            float(np.quantile(position_error, .5)), float(np.quantile(position_error, .99))
        ],
        "transport_relative_position_change_per_5frame_window_m_p50_p90": _quantiles(transport_changes)[1:],
        "transport_window_count": len(transport_changes),
    }


def _sample_demo_csvs(data: RobomimicMH, output: Path) -> list[str]:
    rng = np.random.default_rng(0)
    paths = []
    for skill, name in SKILLS.items():
        ids = np.flatnonzero(data.demo_skill == skill)
        selected = np.sort(rng.choice(ids, size=min(4, len(ids)), replace=False))
        for demo_id in selected:
            lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
            obs = data.observations[lo:hi].astype(np.float64)
            opening = _opening(obs[:, 7:9])
            pos = obs[:, 9:12]
            eef_dist = np.linalg.norm(obs[:, :3] - pos, axis=1)
            disp = np.full(len(obs), np.nan)
            if len(obs) > WINDOW:
                disp[WINDOW:] = np.linalg.norm(pos[WINDOW:] - pos[:-WINDOW], axis=1)
            csv_path = output / "event_samples" / f"{name}_{int(demo_id):03d}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("frame", "gripper_opening_q0_minus_q1", "object_displacement_5frame_m", "eef_object_distance_m"))
                for frame in range(len(obs)):
                    writer.writerow((frame, f"{opening[frame]:.9g}", "" if not np.isfinite(disp[frame]) else f"{disp[frame]:.9g}", f"{eef_dist[frame]:.9g}"))
            paths.append(str(csv_path.relative_to(ROOT)))
    return paths


def stage_s1(task: str, watch: RSSWatch) -> int:
    started = time.perf_counter()
    data = load_robomimic_mh(task)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    alignment = _alignment(data)
    events_a = detect_events(data, definition="A")
    events_b = detect_events(data, definition="B")
    # Detection is the approved frame predicate itself. Primitive coverage is
    # tracked separately because a grasp at the start of a demo may lack the
    # required five-frame pre-window.
    frac_a = float(np.mean([e.grasp_row is not None for e in events_a]))
    frac_b = float(np.mean([e.grasp_row is not None for e in events_b]))
    selected = "A" if frac_a >= .95 else "B"
    selected_events = events_a if selected == "A" else events_b
    coverage = frac_a if selected == "A" else frac_b
    qpos = np.asarray(data.observations[:, 7:9], dtype=np.float64)
    opening = _opening(qpos)
    order = {"closing_start_before_first_move": 0, "first_move_before_closing_start": 0,
             "simultaneous": 0, "missing_closing_or_move": 0}
    first_close_values, first_move_values = [], []
    for demo_id in range(len(data.demo_names)):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = data.observations[lo:hi].astype(np.float64)
        _, _, move_end, close_segments = _event_rows(data, demo_id)
        close = int(close_segments[0]) if len(close_segments) else None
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
    transport = _data_consistency(data, events_b)
    csv_paths = _sample_demo_csvs(data, _out(task))
    selected_json = [asdict(e) for e in selected_events]
    output = _out(task)
    _write_json(output / "events.json", selected_json)
    result = {
        "stage": "S1-v2.0b", "task": task, "dataset": str(data.path),
        "dataset_id": data.dataset_id, "dataset_sha256": data.dataset_id.rsplit(":", 1)[-1],
        "rows": len(data.observations), "demos": len(data.demo_names),
        "observation_dim": int(data.observations.shape[1]), "action_dim": int(data.actions.shape[1]),
        "qc_alignment": alignment,
        "v20_simulator_pose_replay": "removed by instruction; v2.0 discrepancy likely came from simulator/demo frame convention or model reconstruction mismatch; not investigated further",
        "data_consistency": transport,
        "gripper_qpos": {
            "definition": "opening = q0 - q1", "q0_min_max_p10_p50_p90": [float(qpos[:, 0].min()), float(qpos[:, 0].max()), *_quantiles(qpos[:, 0])],
            "q1_min_max_p10_p50_p90": [float(qpos[:, 1].min()), float(qpos[:, 1].max()), *_quantiles(qpos[:, 1])],
            "opening_min_max_p10_p50_p90": [float(opening.min()), float(opening.max()), *_quantiles(opening)],
        },
        "event_order": {
            "counts": order,
            "closing_start_frame_p10_p50_p90": _quantiles(first_close_values),
            "first_object_move_frame_p10_p50_p90": _quantiles(first_move_values),
        },
        "grasp_detection": {
            "definition_A": {"detected": int(sum(e.grasp_row is not None for e in events_a)), "usable_pregrasp": int(sum(e.detected for e in events_a)), "total": len(events_a), "fraction": frac_a},
            "definition_B": {"detected": int(sum(e.grasp_row is not None for e in events_b)), "usable_pregrasp": int(sum(e.detected for e in events_b)), "total": len(events_b), "fraction": frac_b},
            "selected": selected, "selected_detected": int(sum(e.grasp_row is not None for e in selected_events)),
            "selected_usable_pregrasp": int(sum(e.detected for e in selected_events)),
            "selected_fraction": coverage, "gate_passed": bool(alignment["passed"] and coverage >= .95),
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
    with RSSWatch(f"v20b-{args.task}-{args.stage}", args.memory_cap_bytes, abort, interval_s=1.0) as watch:
        if args.stage == "s1":
            return stage_s1(args.task, watch)
        raise RuntimeError("v2.0b S2/S3 implementation has not been enabled yet")


if __name__ == "__main__":
    raise SystemExit(main())
