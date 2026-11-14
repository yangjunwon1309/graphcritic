#!/usr/bin/env python3
"""Open-loop same-context and transplanted-context replay audit (v1.9 G2″)."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from graphcritic.bridges.layout_graph import CLEARANCE_M
from graphcritic.bridges.primitives import CubePrimitive, load_cube_primitives
from graphcritic.envs.ogbench_cube import split_observation
from v19_memory import RSSWatch


def _safe_transplant_xy(primitive: CubePrimitive, rng: np.random.Generator) -> np.ndarray | None:
    path = np.asarray(primitive.path_xy, dtype=np.float64)
    destination = np.asarray(primitive.end_target_xy, dtype=np.float64)
    for _ in range(5000):
        xy = np.asarray([rng.uniform(0.30, 0.55), rng.uniform(-0.30, 0.30)], dtype=np.float64)
        if np.min(np.linalg.norm(path - xy[None, :], axis=1)) < CLEARANCE_M:
            continue
        if np.linalg.norm(destination - xy) < CLEARANCE_M:
            continue
        return xy
    return None


def _replay(env, primitive: CubePrimitive, *, transplant_xy: np.ndarray | None) -> dict:
    unwrapped = env.unwrapped
    env.reset(seed=primitive.primitive_id + (0 if transplant_xy is None else 100_000))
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
    done = False
    steps = 0
    for action in primitive.actions:
        obs, _, terminated, truncated, _ = env.step(np.clip(action, -1.0, 1.0))
        steps += 1
        done = bool(terminated or truncated)
        if done:
            break
    _, final_objects = split_observation(np.asarray(obs, dtype=np.float32)[None, :])
    target_error = float(np.linalg.norm(final_objects[0, primitive.cube, :3] - primitive.end_objects[primitive.cube, :3]))
    other_delta = float(np.linalg.norm(final_objects[0, 1 - primitive.cube, :3] - initial_other_xy))
    return {
        "success": bool(target_error <= 0.04),
        "target_error_m": target_error,
        "other_cube_displacement_m": other_delta,
        "other_stayed_put": bool(other_delta < 0.01),
        "steps_applied": steps,
        "action_count": int(len(primitive.actions)),
        "terminated_early": bool(done and steps < len(primitive.actions)),
    }


def run_audit(dataset: Path, primitive_path: Path, out: Path, *, sample_count: int = 200, seed: int = 0,
              rss_watch: RSSWatch | None = None) -> dict:
    import ogbench  # noqa: F401 — registers cube-double environments
    import gymnasium

    rng = np.random.default_rng(seed)
    with np.load(primitive_path, allow_pickle=False) as archive:
        primitive_cubes = np.asarray(archive["cube"], dtype=np.uint8)
    selected_ids: list[int] = []
    for cube in (0, 1):
        rows = np.flatnonzero(primitive_cubes == cube)
        count = sample_count // 2
        if len(rows) < count:
            raise ValueError(f"G2″ requires {count} primitives for cube {cube}, found {len(rows)}")
        selected = rng.choice(len(rows), size=count, replace=False)
        selected_ids.extend(int(rows[int(i)]) for i in selected)
    rng.shuffle(selected_ids)
    sampled = load_cube_primitives(primitive_path, selected_ids)
    env = gymnasium.make("cube-double-singletask-task1-v0")
    same_rows: list[dict] = []
    transplanted_rows: list[dict] = []
    no_placement = 0
    row_path = out.with_name(f"{out.stem}.rows.jsonl")
    row_path.parent.mkdir(parents=True, exist_ok=True)
    row_stream = row_path.open("w", encoding="utf-8")
    try:
        for sample_index, primitive in enumerate(sampled):
            if rss_watch is not None:
                rss_watch.set_counts(state_count=sample_index, queue_size=0)
                rss_watch.check()
            same = _replay(env, primitive, transplant_xy=None)
            same_row = {"primitive_id": primitive.primitive_id, "cube": primitive.cube, **same}
            same_rows.append(same_row)
            location = _safe_transplant_xy(primitive, rng)
            if location is None:
                no_placement += 1
                transplanted_row = {"primitive_id": primitive.primitive_id, "cube": primitive.cube,
                                    "success": False, "failure_type": "no_safe_location"}
                transplanted_rows.append(transplanted_row)
                row_stream.write(json.dumps({"same": same_row, "transplanted": transplanted_row}, sort_keys=True) + "\n")
                row_stream.flush()
                continue
            transplanted = _replay(env, primitive, transplant_xy=location)
            failure = None
            if not transplanted["success"]:
                failure = "moved_cube_missed_target"
            elif not transplanted["other_stayed_put"]:
                failure = "other_cube_moved"
            transplanted_row = {"primitive_id": primitive.primitive_id, "cube": primitive.cube,
                                "transplant_xy": location.tolist(), **transplanted,
                                "success": bool(transplanted["success"] and transplanted["other_stayed_put"]),
                                "failure_type": failure}
            transplanted_rows.append(transplanted_row)
            row_stream.write(json.dumps({"same": same_row, "transplanted": transplanted_row}, sort_keys=True) + "\n")
            row_stream.flush()
    finally:
        env.close()
        row_stream.close()
    def summarize(rows: list[dict], cube: int | None = None) -> dict:
        selected = [row for row in rows if cube is None or row["cube"] == cube]
        success = sum(bool(row.get("success", False)) for row in selected)
        return {"n": len(selected), "successes": int(success), "success_rate": success / len(selected) if selected else None}
    same = {"all": summarize(same_rows), "cube0": summarize(same_rows, 0), "cube1": summarize(same_rows, 1)}
    transplanted = {"all": summarize(transplanted_rows), "cube0": summarize(transplanted_rows, 0),
                    "cube1": summarize(transplanted_rows, 1)}
    same_rate = float(same["all"]["success_rate"] or 0.0)
    transplant_rate = float(transplanted["all"]["success_rate"] or 0.0)
    result = {
        "spec_version": "v1.9",
        "dataset": str(dataset.resolve()),
        "primitive_artifact": str(primitive_path.resolve()),
        "seed": seed,
        "sampled_primitives": len(sampled),
        "same_context": same,
        "transplanted_context": transplanted,
        "transplant_success_over_same_ratio": transplant_rate / same_rate if same_rate else None,
        "no_safe_transplant_location": no_placement,
        "per_primitive_rows_jsonl": str(row_path.resolve()),
        "failure_types": {
            str(cube): {
                kind: sum(row.get("failure_type") == kind for row in transplanted_rows if row["cube"] == cube)
                for kind in ("moved_cube_missed_target", "other_cube_moved", "no_safe_location")
            } for cube in (0, 1)
        },
        "gate_threshold": 0.9,
        "gate_passed": bool(same_rate > 0 and transplant_rate >= 0.9 * same_rate),
        "paired_rows": {"same": same_rows, "transplanted": transplanted_rows},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with RSSWatch("S3-G2-double-prime", args.memory_cap_bytes,
                  args.out.with_name("memory_abort_g2.json")) as watch:
        result = run_audit(args.cube_double_dataset, args.primitives, args.out,
                           sample_count=args.sample_count, seed=args.seed, rss_watch=watch)
    print(json.dumps({key: result[key] for key in (
        "sampled_primitives", "same_context", "transplanted_context",
        "transplant_success_over_same_ratio", "failure_types", "gate_passed",
    )}, sort_keys=True))
    return 0 if result["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
