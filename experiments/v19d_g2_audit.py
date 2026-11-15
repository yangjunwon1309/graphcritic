#!/usr/bin/env python3
"""Height-aware non-interference replay audit for v1.9d."""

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
from graphcritic.bridges.layout_graph import STACKED_ON_0, STACKED_ON_1
from graphcritic.bridges.primitives import load_cube_primitives
from v19_g2_revision import _historical_rows, _replay_trace, _stats
from v19_memory import RSSWatch

EE_CENTER = np.asarray([0.425, 0.0], dtype=np.float64)
SAFE_X = (0.30, 0.55)
SAFE_Y = (-0.30, 0.30)
CLEARANCE_M = 0.06


def _paths_and_low_mask(observations: np.ndarray, primitive) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.asarray(observations[primitive.raw_start : primitive.raw_end + 1], dtype=np.float32)
    if len(rows) != len(primitive.path_xy):
        raise ValueError(f"primitive {primitive.primitive_id}: observation/path rows do not align")
    moved_idx = (19, 20, 21) if primitive.cube == 0 else (28, 29, 30)
    other_idx = (28, 29, 30) if primitive.cube == 0 else (19, 20, 21)
    moved_z = rows[:, moved_idx[2]] / 10.0
    other_z = rows[:, other_idx[2]] / 10.0
    effector_z = rows[:, 14] / 10.0
    other_top = other_z + 0.02
    low = ((moved_z - 0.02) < (other_top + 0.02)) | (effector_z < (other_top + 0.04))
    effector_xy = rows[:, 12:14] / 10.0 + EE_CENTER
    low_cube = np.asarray(primitive.path_xy, dtype=np.float64)[low]
    low_effector = effector_xy[low]
    high_cube = np.asarray(primitive.path_xy, dtype=np.float64)[~low]
    return np.concatenate((low_cube, low_effector), axis=0), high_cube, effector_xy


def _is_stack_placement(primitive) -> bool:
    expected = STACKED_ON_0 if primitive.cube == 1 else STACKED_ON_1
    return int(primitive.end_support) == expected


def _candidate_safe(primitive, location: np.ndarray, low_path: np.ndarray) -> bool:
    other = 1 - primitive.cube
    if not _is_stack_placement(primitive):
        destination = np.asarray(primitive.end_objects[primitive.cube, :2], dtype=np.float64)
        if np.linalg.norm(destination - location) < CLEARANCE_M:
            return False
        if len(low_path) and np.min(np.linalg.norm(low_path - location[None, :], axis=1)) < CLEARANCE_M:
            return False
    else:
        destination = np.asarray(primitive.start_objects[other, :2], dtype=np.float64)
        if np.linalg.norm(destination - location) > 0.01:
            return False
    return True


def _safe_locations(primitive, low_path: np.ndarray, high_cube_path: np.ndarray,
                    rng: np.random.Generator, *, attempts: int = 5000) -> tuple[np.ndarray | None, np.ndarray | None]:
    if _is_stack_placement(primitive):
        fixed = np.asarray(primitive.start_objects[1 - primitive.cube, :2], dtype=np.float64)
        is_under = bool(len(high_cube_path) and
                        np.min(np.linalg.norm(high_cube_path - fixed[None, :], axis=1)) < CLEARANCE_M)
        return fixed, fixed if is_under else None
    ordinary = None
    under = None
    for _ in range(attempts):
        point = np.asarray([rng.uniform(*SAFE_X), rng.uniform(*SAFE_Y)], dtype=np.float64)
        if not _candidate_safe(primitive, point, low_path):
            continue
        if ordinary is None:
            ordinary = point
        if (len(high_cube_path)
                and float(np.min(np.linalg.norm(high_cube_path - point[None, :], axis=1))) < CLEARANCE_M):
            under = point
            break
    return ordinary, under


def _summary(rows: list[dict], *, same_context: bool = False) -> dict:
    errors = np.asarray([float(row.get("target_error_m", np.nan)) * 100 for row in rows], dtype=np.float64)
    endpoint = np.isfinite(errors) & (errors <= 4.0)
    stayed = np.asarray([bool(row.get("other_stayed_put", False)) for row in rows], dtype=bool)
    success = endpoint if same_context else endpoint & stayed
    early = np.asarray([bool(row.get("contact_broke_before_final_action", False)) for row in rows], dtype=bool)
    finite = errors[np.isfinite(errors)]
    return {
        "n": int(len(rows)), "successes": int(success.sum()),
        "success_rate": float(success.mean()) if len(success) else None,
        "early_contact_break_count": int(early.sum()),
        "early_contact_break_rate": float(early.mean()) if len(early) else None,
        "endpoint_error_cm": _stats(finite),
    }


def run(dataset: Path, primitives_path: Path, historical_rows: Path, one_mm_rows: Path,
        out: Path, *, seed: int = 1, count_per_cube: int = 100,
        rss_watch: RSSWatch | None = None) -> dict:
    import gymnasium
    import ogbench  # noqa: F401 - registers cube-double environments

    started = time.perf_counter()
    historical = _historical_rows(historical_rows)
    controls = _historical_rows(one_mm_rows)
    if len(historical) != 2 * count_per_cube or len(controls) != len(historical):
        raise ValueError("expected aligned fixed-seed historical and 1 mm control rows")
    if [int(row["same"]["primitive_id"]) for row in historical] != [
            int(row["same"]["primitive_id"]) for row in controls]:
        raise ValueError("historical and 1 mm rows use different primitive ordering")
    ids = [int(row["same"]["primitive_id"]) for row in historical]
    primitives = load_cube_primitives(primitives_path, ids)
    with np.load(dataset, allow_pickle=False) as archive:
        observations = np.asarray(archive["observations"], dtype=np.float32)
    rng = np.random.default_rng(seed + 1900)
    env = gymnasium.make("cube-double-singletask-task1-v0")
    new_rows = []
    under_rows = []
    no_safe = 0
    no_under = 0
    try:
        for index, primitive in enumerate(primitives):
            if rss_watch is not None:
                rss_watch.set_counts(state_count=index, queue_size=0)
                rss_watch.check()
            low_path, high_cube, _ = _paths_and_low_mask(observations, primitive)
            ordinary, under = _safe_locations(primitive, low_path, high_cube, rng)
            chosen = under if under is not None else ordinary
            if chosen is None:
                no_safe += 1
                row = {"primitive_id": primitive.primitive_id, "cube": primitive.cube,
                       "success": False, "failure_type": "no_safe_location"}
            else:
                replay = _replay_trace(env, primitive, chosen)
                row = {"primitive_id": primitive.primitive_id, "cube": primitive.cube,
                       "transplant_xy": chosen.tolist(), **replay,
                       "success": bool(replay["success"] and replay["other_stayed_put"]),
                       "under_high_carry_path": bool(under is not None and np.array_equal(chosen, under))}
                if under is None:
                    no_under += 1
            new_rows.append(row)
            if under is not None:
                replay_under = _replay_trace(env, primitive, under)
                under_rows.append({"primitive_id": primitive.primitive_id, "cube": primitive.cube,
                                   "transplant_xy": under.tolist(), **replay_under,
                                   "success": bool(replay_under["success"] and replay_under["other_stayed_put"]),
                                   "under_high_carry_path": True})
    finally:
        env.close()
    same_rows = [row["same"] for row in historical]
    old_rows = [row["transplanted"] for row in historical]
    one_mm = [row["one_mm_control"] for row in controls]
    contexts = {
        "same_context": _summary(same_rows, same_context=True),
        "one_mm_control": _summary(one_mm),
        "transplant_old_full_xy_rule": _summary(old_rows),
        "transplant_new_height_aware_rule": _summary(new_rows),
        "transplant_new_rule_under_high_cube_carry_path": _summary(under_rows),
    }
    denominator = contexts["one_mm_control"]["success_rate"]
    numerator = contexts["transplant_new_height_aware_rule"]["success_rate"]
    result = {
        "spec_version": "v1.9d", "dataset": str(dataset.resolve()),
        "primitive_artifact": str(primitives_path.resolve()),
        "historical_rows": str(historical_rows.resolve()), "one_mm_rows": str(one_mm_rows.resolve()),
        "seed": int(seed), "count_per_cube": int(count_per_cube),
        "clearance_m": CLEARANCE_M,
        "low_frame_rule": "(moved_cube_bottom < other_cube_top + 2cm) or (effector_z < other_cube_top + 4cm)",
        "context_summaries": contexts,
        "new_transplant_over_one_mm_success_ratio": numerator / denominator if denominator else None,
        "no_safe_location": int(no_safe), "no_under_carry_location": int(no_under),
        "new_rows_jsonl": str(out.with_suffix(".rows.jsonl").resolve()),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".rows.jsonl").open("w", encoding="utf-8") as stream:
        for hist, control, moved in zip(historical, controls, new_rows, strict=True):
            stream.write(json.dumps({"same": hist["same"], "one_mm_control": control["one_mm_control"],
                                    "transplant_old": hist["transplanted"], "transplant_new": moved},
                                   sort_keys=True) + "\n")
            stream.flush()
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"contexts": contexts,
                      "new_transplant_over_one_mm_success_ratio": result["new_transplant_over_one_mm_success_ratio"],
                      "no_safe_location": no_safe, "no_under_carry_location": no_under,
                      "elapsed_seconds": result["elapsed_seconds"]}, sort_keys=True))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--historical-rows", type=Path, required=True)
    parser.add_argument("--one-mm-rows", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count-per-cube", type=int, default=100)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with RSSWatch("S2-G2-double-prime-height-aware", args.memory_cap_bytes,
                  args.out.with_name("memory_abort_g2.json"), interval_s=1.0) as watch:
        run(args.cube_double_dataset, args.primitives, args.historical_rows, args.one_mm_rows,
            args.out, seed=args.seed, count_per_cube=args.count_per_cube, rss_watch=watch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
