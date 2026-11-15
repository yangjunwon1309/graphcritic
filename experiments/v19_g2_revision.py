#!/usr/bin/env python3
"""Failure analysis and clearance sensitivity for v1.9 cube transplantation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from graphcritic.bridges.primitives import CubePrimitive, load_cube_primitives
from graphcritic.envs.ogbench_cube import split_observation
from v19_memory import RSSWatch

EE_CENTER = np.asarray([0.425, 0.0], dtype=np.float64)
SAFE_X = (0.30, 0.55)
SAFE_Y = (-0.30, 0.30)


def _ee_path(observations: np.ndarray, primitive: CubePrimitive) -> np.ndarray:
    rows = np.asarray(observations[primitive.raw_start : primitive.raw_end + 1, 12:14], dtype=np.float64)
    if len(rows) != len(primitive.path_xy):
        raise ValueError(
            f"primitive {primitive.primitive_id}: EE/cube path lengths differ "
            f"({len(rows)} vs {len(primitive.path_xy)})"
        )
    return rows / 10.0 + EE_CENTER


def _load_observations(dataset: Path) -> np.ndarray:
    with np.load(dataset, allow_pickle=False) as archive:
        return np.asarray(archive["observations"], dtype=np.float32)


def _stats(values: list[float] | np.ndarray, *, scale: float = 1.0) -> dict:
    array = np.asarray(values, dtype=np.float64) * scale
    if not len(array):
        return {"n": 0, "min": None, "p10": None, "p50": None, "p90": None, "max": None}
    return {
        "n": int(len(array)), "min": float(np.min(array)),
        "p10": float(np.quantile(array, .1)), "p50": float(np.quantile(array, .5)),
        "p90": float(np.quantile(array, .9)), "max": float(np.max(array)),
    }


def _replay_trace(env, primitive: CubePrimitive, transplant_xy: np.ndarray | None) -> dict:
    env.reset(seed=primitive.primitive_id + (0 if transplant_xy is None else 100_000))
    unwrapped = env.unwrapped
    qpos = np.asarray(primitive.start_qpos, dtype=np.float64).copy()
    qvel = np.asarray(primitive.start_qvel, dtype=np.float64).copy()
    if transplant_xy is not None:
        other = 1 - primitive.cube
        qpos[14 + 7 * other : 16 + 7 * other] = transplant_xy
        qpos[16 + 7 * other] = 0.01996
        qvel[14 + 6 * other : 20 + 6 * other] = 0.0
    unwrapped.set_state(qpos, qvel)
    obs = np.asarray(unwrapped.compute_observation(), dtype=np.float32)
    _, initial_objects = split_observation(obs[None, :])
    initial_other_xy = initial_objects[0, 1 - primitive.cube, :3].copy()
    previous_contact = bool(obs[18] > 0.5)
    ever_contact = previous_contact
    first_contact_drop = None
    done = False
    steps = 0
    for action in primitive.actions:
        obs, _, terminated, truncated, _ = env.step(np.clip(action, -1.0, 1.0))
        steps += 1
        contact = bool(obs[18] > 0.5)
        ever_contact |= contact
        if previous_contact and not contact and first_contact_drop is None:
            first_contact_drop = steps
        previous_contact = contact
        done = bool(terminated or truncated)
        if done:
            break
    _, final_objects = split_observation(np.asarray(obs, dtype=np.float32)[None, :])
    target_error = float(np.linalg.norm(
        final_objects[0, primitive.cube, :3] - primitive.end_objects[primitive.cube, :3]
    ))
    other_delta = float(np.linalg.norm(final_objects[0, 1 - primitive.cube, :3] - initial_other_xy))
    return {
        "success": bool(target_error <= 0.04),
        "target_error_m": target_error,
        "other_cube_displacement_m": other_delta,
        "other_stayed_put": bool(other_delta < 0.01),
        "steps_applied": steps,
        "action_count": int(len(primitive.actions)),
        "terminated_early": bool(done and steps < len(primitive.actions)),
        "ever_contact": ever_contact,
        "first_contact_drop_step": first_contact_drop,
        "contact_broke_before_final_action": bool(
            first_contact_drop is not None and first_contact_drop < len(primitive.actions)
        ),
    }


def _historical_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def analyze(dataset: Path, primitives_path: Path, rows_path: Path, out: Path,
            rss_watch: RSSWatch | None = None) -> dict:
    import gymnasium
    import ogbench  # noqa: F401

    rows = _historical_rows(rows_path)
    failed = [row for row in rows if not row["transplanted"].get("success", False)]
    succeeded = [row for row in rows if row["transplanted"].get("success", False)]
    ids = np.asarray(sorted({int(row["transplanted"]["primitive_id"]) for row in rows}), dtype=np.int64)
    primitives = {p.primitive_id: p for p in load_cube_primitives(primitives_path, ids)}
    observations = _load_observations(dataset)

    def path_metrics(selected: list[dict]) -> dict:
        endpoint_cm = []
        cube_gap_cm = []
        ee_gap_cm = []
        contact_drop = []
        contact_drop_step = []
        for index, row in enumerate(selected):
            if rss_watch is not None:
                rss_watch.set_counts(state_count=index, queue_size=0)
                rss_watch.check()
            tr = row["transplanted"]
            primitive = primitives[int(tr["primitive_id"])]
            other_xy = np.asarray(tr.get("transplant_xy"), dtype=np.float64)
            ee = _ee_path(observations, primitive)
            cube_gap_cm.append(float(np.min(np.linalg.norm(primitive.path_xy - other_xy[None, :], axis=1)) * 100))
            ee_gap_cm.append(float(np.min(np.linalg.norm(ee - other_xy[None, :], axis=1)) * 100))
            endpoint_cm.append(float(tr.get("target_error_m", np.nan) * 100))
            trace = _replay_trace(env, primitive, other_xy)
            contact_drop.append(bool(trace["contact_broke_before_final_action"]))
            if trace["first_contact_drop_step"] is not None:
                contact_drop_step.append(float(trace["first_contact_drop_step"]))
        return {
            "n": len(selected),
            "moved_cube_endpoint_error_cm": _stats(endpoint_cm),
            "other_cube_to_moved_cube_path_min_distance_cm": _stats(cube_gap_cm),
            "other_cube_to_effector_xy_path_min_distance_cm": _stats(ee_gap_cm),
            "contact_broke_before_final_action_count": int(sum(contact_drop)),
            "contact_broke_before_final_action_rate": float(np.mean(contact_drop)) if contact_drop else None,
            "first_contact_drop_step": _stats(contact_drop_step),
        }

    env = gymnasium.make("cube-double-singletask-task1-v0")
    try:
        analysis = {
            "failed": path_metrics(failed),
            "succeeded": path_metrics(succeeded),
        }
    finally:
        env.close()
    result = {
        "spec_version": "v1.9b",
        "source_rows": str(rows_path.resolve()),
        "dataset": str(dataset.resolve()),
        "primitive_artifact": str(primitives_path.resolve()),
        "failure_types": {
            name: sum(row["transplanted"].get("failure_type") == name for row in failed)
            for name in ("moved_cube_missed_target", "other_cube_moved", "no_safe_location")
        },
        "analysis": analysis,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    return result


def _selected_ids(primitives_path: Path, *, count_per_cube: int, seed: int) -> list[int]:
    with np.load(primitives_path, allow_pickle=False) as archive:
        cubes = np.asarray(archive["cube"], dtype=np.uint8)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for cube in (0, 1):
        rows = np.flatnonzero(cubes == cube)
        if len(rows) < count_per_cube:
            raise ValueError(f"need {count_per_cube} primitives for cube {cube}, found {len(rows)}")
        selected.extend(int(x) for x in rng.choice(rows, size=count_per_cube, replace=False))
    rng.shuffle(selected)
    return selected


def _safe_transplant_xy(primitive: CubePrimitive, effector_path: np.ndarray,
                        rng: np.random.Generator, radius_m: float) -> np.ndarray | None:
    full_path = np.concatenate((np.asarray(primitive.path_xy, dtype=np.float64), effector_path), axis=0)
    for _ in range(10_000):
        xy = np.asarray([rng.uniform(*SAFE_X), rng.uniform(*SAFE_Y)], dtype=np.float64)
        if float(np.min(np.linalg.norm(full_path - xy[None, :], axis=1))) + 1e-12 < radius_m:
            continue
        return xy
    return None


def audit(dataset: Path, primitives_path: Path, out: Path, *, radius_cm: float,
          seed: int, count_per_cube: int, rss_watch: RSSWatch | None = None) -> dict:
    import gymnasium
    import ogbench  # noqa: F401

    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    ids = _selected_ids(primitives_path, count_per_cube=count_per_cube, seed=seed)
    primitives = load_cube_primitives(primitives_path, ids)
    observations = _load_observations(dataset)
    env = gymnasium.make("cube-double-singletask-task1-v0")
    rows_path = out.with_name(f"{out.stem}.rows.jsonl")
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    same_summary: dict[int, list[bool]] = {0: [], 1: []}
    transplant_summary: dict[int, list[bool]] = {0: [], 1: []}
    no_safe = 0
    try:
        with rows_path.open("w", encoding="utf-8") as stream:
            for index, primitive in enumerate(primitives):
                if rss_watch is not None:
                    rss_watch.set_counts(state_count=index, queue_size=0)
                    rss_watch.check()
                same = _replay_trace(env, primitive, transplant_xy=None)
                same_row = {"primitive_id": primitive.primitive_id, "cube": primitive.cube, **same}
                same_summary[primitive.cube].append(bool(same["success"]))
                ee_path = _ee_path(observations, primitive)
                location = _safe_transplant_xy(primitive, ee_path, rng, radius_cm / 100.0)
                if location is None:
                    no_safe += 1
                    transplanted_row = {
                        "primitive_id": primitive.primitive_id, "cube": primitive.cube,
                        "success": False, "failure_type": "no_safe_location",
                    }
                else:
                    transplanted = _replay_trace(env, primitive, transplant_xy=location)
                    failure_type = None
                    if not transplanted["success"]:
                        failure_type = "moved_cube_missed_target"
                    elif not transplanted["other_stayed_put"]:
                        failure_type = "other_cube_moved"
                    transplanted_row = {
                        "primitive_id": primitive.primitive_id, "cube": primitive.cube,
                        "transplant_xy": location.tolist(), **transplanted,
                        "success": bool(transplanted["success"] and transplanted["other_stayed_put"]),
                        "failure_type": failure_type,
                        "min_distance_to_cube_path_m": float(np.min(np.linalg.norm(
                            primitive.path_xy - location[None, :], axis=1
                        ))),
                        "min_distance_to_effector_path_m": float(np.min(np.linalg.norm(
                            ee_path - location[None, :], axis=1
                        ))),
                    }
                transplant_summary[primitive.cube].append(bool(transplanted_row.get("success", False)))
                stream.write(json.dumps({"same": same_row, "transplanted": transplanted_row}, sort_keys=True) + "\n")
                stream.flush()
    finally:
        env.close()
    def summarize(values: dict[int, list[bool]]) -> dict:
        result = {}
        for cube in (0, 1):
            arr = np.asarray(values[cube], dtype=bool)
            result[str(cube)] = {"n": int(len(arr)), "successes": int(arr.sum()),
                                 "success_rate": float(arr.mean()) if len(arr) else None}
        both = np.asarray(values[0] + values[1], dtype=bool)
        result["all"] = {"n": int(len(both)), "successes": int(both.sum()),
                         "success_rate": float(both.mean()) if len(both) else None}
        return result
    same = summarize(same_summary)
    transplanted = summarize(transplant_summary)
    same_rate = float(same["all"]["success_rate"] or 0.0)
    transplant_rate = float(transplanted["all"]["success_rate"] or 0.0)
    result = {
        "spec_version": "v1.9b", "dataset": str(dataset.resolve()),
        "primitive_artifact": str(primitives_path.resolve()),
        "seed": int(seed), "count_per_cube": int(count_per_cube),
        "radius_cm": float(radius_cm), "path_rule": "moved_cube_path_union_effector_xy_path_all_frames_including_approach",
        "same_context": same, "transplanted_context": transplanted,
        "transplant_success_over_same_ratio": transplant_rate / same_rate if same_rate else None,
        "no_safe_transplant_location": int(no_safe),
        "per_primitive_rows_jsonl": str(rows_path.resolve()),
        "elapsed_seconds": float(time.perf_counter() - started),
        "gate_threshold": 0.9,
        "gate_passed": bool(same_rate > 0 and transplant_rate >= .9 * same_rate),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in (
        "radius_cm", "same_context", "transplanted_context", "transplant_success_over_same_ratio",
        "no_safe_transplant_location", "elapsed_seconds", "gate_passed",
    )}, sort_keys=True))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    analyze_p = sub.add_parser("analyze")
    audit_p = sub.add_parser("audit")
    for command in (analyze_p, audit_p):
        command.add_argument("--cube-double-dataset", type=Path, required=True)
        command.add_argument("--primitives", type=Path, required=True)
        command.add_argument("--memory-cap-bytes", type=int, required=True)
        command.add_argument("--out", type=Path, required=True)
    analyze_p.add_argument("--rows", type=Path, required=True)
    audit_p.add_argument("--radius-cm", type=float, choices=(6.0, 8.0, 10.0), required=True)
    audit_p.add_argument("--seed", type=int, default=1)
    audit_p.add_argument("--count-per-cube", type=int, default=100)
    args = parser.parse_args()
    with RSSWatch(f"G2-revision-{args.mode}", args.memory_cap_bytes,
                  args.out.with_name(f"memory_abort_{args.mode}.json")) as watch:
        if args.mode == "analyze":
            analyze(args.cube_double_dataset, args.primitives, args.rows, args.out, watch)
        else:
            audit(args.cube_double_dataset, args.primitives, args.out, radius_cm=args.radius_cm,
                  seed=args.seed, count_per_cube=args.count_per_cube, rss_watch=watch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
