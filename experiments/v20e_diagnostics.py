#!/usr/bin/env python3
"""Memory-capped v2.0e reset-jump and pre-movement diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
QC_ROOT = ROOT / "third_party" / "qc"
if str(QC_ROOT) not in sys.path:
    sys.path.insert(0, str(QC_ROOT))

from experiments import v20d_diagnostics as v20d
from experiments.v19_memory import RSSWatch
from graphcritic.bridges.robomimic_events import WINDOW, quaternion_angle
from graphcritic.envs.robomimic import load_robomimic_mh


def output_dir(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20e"


# Reuse the direct h5py contract inspector while writing only into v20e.
v20d._output = output_dir


def _position_std_m(position: np.ndarray) -> float:
    values = np.asarray(position, dtype=np.float64)
    if len(values) == 0:
        return 0.0
    return float(np.linalg.norm(np.std(values, axis=0)))


def _movement_and_nodes(obs: np.ndarray, s0: int) -> tuple[int | None, list[int]]:
    values = np.asarray(obs, dtype=np.float64)
    position = values[:, 9:12]
    quat = values[:, 12:16]
    first_move = None
    for end in range(max(s0, 0) + WINDOW, len(values)):
        start = end - WINDOW
        if start < s0:
            continue
        if np.linalg.norm(position[end] - position[start]) >= 0.005:
            first_move = end
            break

    pre_nodes: list[int] = []
    for end in range(WINDOW, len(values), WINDOW):
        start = end - WINDOW
        if start < s0 or first_move is None or end >= first_move:
            continue
        pos_span = float(np.max(np.linalg.norm(position[start:end + 1] - position[start], axis=1)))
        rot_span = float(np.max(quaternion_angle(
            np.broadcast_to(quat[start], quat[start:end + 1].shape), quat[start:end + 1]
        )))
        if pos_span < 0.003 and rot_span < np.deg2rad(3.0):
            pre_nodes.append(end)
    return first_move, pre_nodes


def _teleport_index(obs: np.ndarray) -> tuple[int, float | None]:
    position = np.asarray(obs, dtype=np.float64)[:, 9:12]
    stop = min(len(position) - 1, 20)
    if stop < 1:
        return 0, None
    deltas = np.linalg.norm(np.diff(position[:stop + 1], axis=0), axis=1)
    candidates = np.flatnonzero(deltas > 0.05)
    if not len(candidates):
        return 0, None
    transition = int(candidates[-1])
    return transition + 1, float(deltas[transition])


def stage_s1(task: str, watch: RSSWatch) -> dict:
    data = load_robomimic_mh(task)
    alignment = v20d._qc_alignment(data)
    rows = []
    jumps: list[float] = []
    post_start_std: list[float] = []
    s0_values: list[int] = []
    for demo_id, demo_name in enumerate(data.demo_names):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
        jump_frame, jump_distance = _teleport_index(obs)
        s0 = jump_frame + 3
        s0_values.append(s0)
        if jump_distance is not None:
            jumps.append(jump_distance)
        first_move, nodes = _movement_and_nodes(obs, s0)
        if s0 < len(obs):
            post_start_std.append(_position_std_m(obs[s0:min(len(obs), s0 + 10), 9:12]))
        else:
            post_start_std.append(float("nan"))
        success = np.flatnonzero(data.rewards[lo:hi] > 0.0)
        rows.append({
            "demo_id": demo_id,
            "demo_name": demo_name,
            "skill": v20d.SKILLS[int(data.demo_skill[demo_id])],
            "length": int(hi - lo),
            "last_early_jump_destination_frame": jump_frame,
            "last_early_jump_distance_m": jump_distance,
            "valid_start_frame": s0,
            "first_move_frame": first_move,
            "pre_move_node_count": len(nodes),
            "pre_move_node_frames": nodes,
            "first_success_frame": int(success[0]) if len(success) else int(hi - lo),
            "success_detected": bool(len(success)),
        })

    by_skill = {}
    for skill in v20d.SKILLS:
        selected = [row for row in rows if row["skill"] == skill]
        moves = [row["first_move_frame"] for row in selected if row["first_move_frame"] is not None]
        by_skill[skill] = {
            "demo_count": len(selected),
            "movement_detected": len(moves),
            "first_move_frame_p10_p50_p90": [float(x) for x in np.quantile(moves, [0.1, 0.5, 0.9])] if moves else None,
            "pre_move_nodes_per_demo_p10_p50_p90": [
                float(x) for x in np.quantile([row["pre_move_node_count"] for row in selected], [0.1, 0.5, 0.9])
            ],
        }

    move_rows = [row for row in rows if row["first_move_frame"] is not None]
    has_nodes = [row for row in rows if row["pre_move_node_count"] > 0]
    movement_rate = len(move_rows) / len(rows) if rows else 0.0
    node_demo_rate = len(has_nodes) / len(rows) if rows else 0.0
    s0_median = float(np.median(s0_values)) if s0_values else None
    move_median = float(np.median([r["first_move_frame"] for r in move_rows])) if move_rows else None
    gates = {
        "transition_alignment": bool(alignment["passed"]),
        "movement_detection_at_least_80_percent": movement_rate >= 0.80,
        "pre_move_node_demo_coverage_at_least_80_percent": node_demo_rate >= 0.80,
        "first_move_median_at_least_s0_median_plus_20": bool(
            move_median is not None and s0_median is not None and move_median >= s0_median + 20
        ),
    }
    result = {
        "task": task,
        "dataset_id": data.dataset_id,
        "dataset_sha256": v20d._sha256(data.path),
        "demo_count": len(rows),
        "transition_alignment": alignment,
        "rules": {
            "early_jump_search_transitions": "adjacent position transitions whose destination frame is <=20; use last displacement >5 cm",
            "valid_start_frame": "last early jump destination frame + 3 (or 3 if no jump)",
            "ignored_before_s0": "excluded from stationary/movement/source-node/V2-rate calculations; retained in temporal edges and C_own",
            "first_move": "first 5-transition window starting at s0 or later with displacement >=5 mm; report endpoint frame",
            "pre_move_nodes": "5-frame chunk-boundary windows wholly at/after s0, ending before first move, position span <3 mm, orientation span <3 degrees",
        },
        "early_jump": {
            "demos_with_jump": len(jumps),
            "jstar_frame_p10_p50_p90": [float(x) for x in np.quantile([r["last_early_jump_destination_frame"] for r in rows], [0.1, 0.5, 0.9])],
            "jump_destination_frame_p10_p50_p90_when_present": [float(x) for x in np.quantile([r["last_early_jump_destination_frame"] for r in rows if r["last_early_jump_distance_m"] is not None], [0.1, 0.5, 0.9])] if jumps else None,
            "pre_post_position_difference_p50_m": float(np.median(jumps)) if jumps else None,
        },
        "valid_start_frame_p10_p50_p90": [float(x) for x in np.quantile(s0_values, [0.1, 0.5, 0.9])],
        "post_s0_first_10_frame_position_std_norm_p50_m": float(np.nanmedian(post_start_std)) if post_start_std else None,
        "first_move_detected": len(move_rows),
        "first_move_detection_rate": movement_rate,
        "demos_with_pre_move_node": len(has_nodes),
        "pre_move_node_demo_rate": node_demo_rate,
        "pre_move_nodes_per_demo_p10_p50_p90": [float(x) for x in np.quantile([r["pre_move_node_count"] for r in rows], [0.1, 0.5, 0.9])],
        "s0_frame_p50": s0_median,
        "first_move_frame_p50": move_median,
        "by_skill": by_skill,
        "gates": gates,
        "gate_passed": bool(all(gates.values())),
        "demos": rows,
        "excluded_demos_from_source_candidates": [r["demo_id"] for r in rows if r["first_move_frame"] is None],
    }
    out = output_dir(task)
    out.mkdir(parents=True, exist_ok=True)
    (out / "s1_valid_start.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    watch.check()
    return result


def stage_reset_probe(task: str, watch: RSSWatch, count: int = 50, steps: int = 10) -> dict:
    from envs.robomimic_utils import make_env

    data = load_robomimic_mh(task)
    env = make_env(data.env_name, seed=0)
    action_dim = int(np.prod(env.action_space.shape))
    traces = []
    try:
        for seed in range(count):
            env.seed(seed)
            obs, _ = env.reset()
            observations = [np.asarray(obs, dtype=np.float64).copy()]
            for _ in range(steps):
                step_result = env.step(np.zeros(action_dim, dtype=np.float32))
                observations.append(np.asarray(step_result[0], dtype=np.float64).copy())
            trace = np.stack(observations)
            pos = trace[:, 9:12]
            quat = trace[:, 12:16]
            deltas = np.linalg.norm(np.diff(pos, axis=0), axis=1)
            stable_frame = None
            for end in range(WINDOW, len(trace)):
                start = end - WINDOW
                pos_span = float(np.max(np.linalg.norm(pos[start:end + 1] - pos[start], axis=1)))
                rot_span = float(np.max(quaternion_angle(
                    np.broadcast_to(quat[start], quat[start:end + 1].shape), quat[start:end + 1]
                )))
                if pos_span < 0.003 and rot_span < np.deg2rad(3.0):
                    stable_frame = end
                    break
            traces.append({
                "seed": seed,
                "position_m": pos.tolist(),
                "object_quaternion_xyzw": quat.tolist(),
                "per_step_position_delta_m": deltas.tolist(),
                "max_per_step_delta_m": float(np.max(deltas)) if len(deltas) else 0.0,
                "stable_frame_index_after_reset": stable_frame,
                "stable_observation": trace[stable_frame].tolist() if stable_frame is not None else trace[-1].tolist(),
            })
            if seed % 10 == 0:
                watch.set_counts(state_count=seed + 1, queue_size=0)
                watch.check()
    finally:
        env.close()
    max_deltas = np.asarray([r["max_per_step_delta_m"] for r in traces], dtype=np.float64)
    all_deltas = np.asarray([v for r in traces for v in r["per_step_position_delta_m"]], dtype=np.float64)
    stable = [r["stable_frame_index_after_reset"] for r in traces if r["stable_frame_index_after_reset"] is not None]
    result = {
        "task": task,
        "reset_seeds": list(range(count)),
        "zero_action_steps_per_seed": steps,
        "stationary_rule": "first 5-transition trailing window with position span <3 mm and orientation span <3 degrees; if absent use final observed state",
        "position_delta_over_all_steps_p50_p90_m": [float(x) for x in np.quantile(all_deltas, [0.5, 0.9])],
        "per_seed_max_delta_p50_p90_m": [float(x) for x in np.quantile(max_deltas, [0.5, 0.9])],
        "seeds_with_any_delta_over_5cm": int(np.count_nonzero(max_deltas > 0.05)),
        "stable_frame_detected_count": len(stable),
        "stable_frame_index_p10_p50_p90": [float(x) for x in np.quantile(stable, [0.1, 0.5, 0.9])] if stable else None,
        "traces": traces,
        "c_start": None,
        "c_start_note": "No source pre-movement nodes exist at this stage; C_start cannot be evaluated until S1 provides source potentials.",
    }
    out = output_dir(task)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reset_zero_action.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    watch.set_counts(state_count=count * (steps + 1), queue_size=0)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("contract", "s1", "reset"))
    parser.add_argument("--task", choices=("can", "square"), required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    args = parser.parse_args()
    with RSSWatch(args.stage, args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
        if args.stage == "contract":
            result = v20d.stage_contract(args.task, watch)
        elif args.stage == "s1":
            result = stage_s1(args.task, watch)
        else:
            result = stage_reset_probe(args.task, watch)
    print(json.dumps({k: v for k, v in result.items() if k != "demos" and k != "traces"}, indent=2, allow_nan=False))
    return 0 if args.stage != "s1" or result["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
