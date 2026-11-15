#!/usr/bin/env python3
"""Add the 1 mm context control to the fixed v1.9b seed-1 replay sample."""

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
from graphcritic.bridges.primitives import load_cube_primitives
from graphcritic.envs.ogbench_cube import split_observation
from v19_g2_revision import _historical_rows, _replay_trace, _stats
from v19_memory import RSSWatch


def _summary(rows: list[dict], *, require_other_stays: bool) -> dict:
    errors = [float(row.get("target_error_m", np.nan)) * 100 for row in rows]
    endpoint_success = [bool(float(row.get("target_error_m", np.inf)) <= .04) for row in rows]
    other_stayed = [bool(float(row.get("other_cube_displacement_m", np.inf)) < .01) for row in rows]
    success = [endpoint_success[i] and (other_stayed[i] if require_other_stays else True)
               for i in range(len(rows))]
    early = [bool(row.get("contact_broke_before_final_action", False)) for row in rows]
    return {
        "n": len(rows), "successes": int(sum(success)),
        "success_rate": float(np.mean(success)) if rows else None,
        "other_cube_stayed_rate": float(np.mean(other_stayed)) if rows else None,
        "early_contact_break_count": int(sum(early)),
        "early_contact_break_rate": float(np.mean(early)) if rows else None,
        "endpoint_error_cm": _stats(errors),
    }


def run(dataset: Path, primitives_path: Path, historical_rows: Path, out: Path,
        *, seed: int = 1, memory_watch: RSSWatch | None = None) -> dict:
    import gymnasium
    import ogbench  # noqa: F401

    started = time.perf_counter()
    historical = _historical_rows(historical_rows)
    if len(historical) != 200:
        raise ValueError(f"expected the fixed 200-row seed-1 sample, got {len(historical)}")
    ids = [int(row["same"]["primitive_id"]) for row in historical]
    cubes = [int(row["same"]["cube"]) for row in historical]
    if sorted(cubes.count(cube) for cube in (0, 1)) != [100, 100]:
        raise ValueError("historical seed-1 sample must contain 100 primitives per cube")
    primitives = load_cube_primitives(primitives_path, ids)
    env = gymnasium.make("cube-double-singletask-task1-v0")
    rng = np.random.default_rng(seed)
    control_rows = []
    try:
        for index, (primitive, prior) in enumerate(zip(primitives, historical, strict=True)):
            if memory_watch is not None:
                memory_watch.set_counts(state_count=index, queue_size=0)
                memory_watch.check()
            same = prior["same"]
            transplant = prior["transplanted"]
            other = 1 - primitive.cube
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            offset = 0.001 * np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
            original_xy = np.asarray(primitive.start_objects[other, :2], dtype=np.float64)
            shifted_xy = original_xy + offset
            replayed = _replay_trace(env, primitive, shifted_xy)
            control = {"primitive_id": primitive.primitive_id, "cube": primitive.cube,
                       "context_offset_m": offset.tolist(), **replayed}
            control["success"] = bool(replayed["success"] and replayed["other_stayed_put"])
            control_rows.append(control)
    finally:
        env.close()

    same_rows = [row["same"] for row in historical]
    transplant_rows = [row["transplanted"] for row in historical]
    summaries = {
        "same_context": _summary(same_rows, require_other_stays=False),
        "one_mm_control": _summary(control_rows, require_other_stays=True),
        "transplanted_r6cm": _summary(transplant_rows, require_other_stays=True),
    }
    base = summaries["one_mm_control"]["success_rate"]
    moved = summaries["transplanted_r6cm"]["success_rate"]
    result = {
        "spec_version": "v1.9c", "dataset": str(dataset.resolve()),
        "primitive_artifact": str(primitives_path.resolve()),
        "historical_seed1_rows": str(historical_rows.resolve()),
        "seed": int(seed), "sample_count": len(historical), "count_per_cube": 100,
        "success_definition": {
            "same_context": "moved endpoint within 4 cm (as in the original v1.9 audit)",
            "one_mm_control_and_transplant": "moved endpoint within 4 cm and other-cube displacement below 1 cm",
        },
        "contexts": summaries,
        "transplanted_over_one_mm_success_ratio": moved / base if base else None,
        "per_primitive_rows_jsonl": str(out.with_suffix(".rows.jsonl").resolve()),
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".rows.jsonl").open("w", encoding="utf-8") as stream:
        for prior, control in zip(historical, control_rows, strict=True):
            stream.write(json.dumps({"same": prior["same"],
                                     "one_mm_control": control,
                                     "transplanted_r6cm": prior["transplanted"]}, sort_keys=True) + "\n")
            stream.flush()
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"contexts": summaries,
                      "transplanted_over_one_mm_success_ratio": result["transplanted_over_one_mm_success_ratio"],
                      "elapsed_seconds": result["elapsed_seconds"]}, sort_keys=True))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--historical-rows", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with RSSWatch("G2-double-prime-one-mm-control", args.memory_cap_bytes,
                  args.out.with_name("memory_abort_g2_control.json"), interval_s=1.0) as watch:
        run(args.cube_double_dataset, args.primitives, args.historical_rows,
            args.out, seed=args.seed, memory_watch=watch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
