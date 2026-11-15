#!/usr/bin/env python3
"""Memory-bounded task layout potential builder for Graph Critic v1.9."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from graphcritic.bridges.layout_graph import (
    GRID_M,
    layout_goal_set,
    reverse_layout_dijkstra_compact,
)
from graphcritic.envs.ogbench_cube import cube_double_goals
from v19_memory import RSSWatch


def _rows_to_xy_cells(observations: np.ndarray) -> np.ndarray:
    values = np.asarray(observations, dtype=np.float32)
    xy = np.empty((len(values), 2, 2), dtype=np.int32)
    xy[:, 0, :] = np.rint((values[:, [19, 20]] / 10.0 + np.asarray([0.425, 0.0])) / GRID_M).astype(np.int32)
    xy[:, 1, :] = np.rint((values[:, [28, 29]] / 10.0 + np.asarray([0.425, 0.0])) / GRID_M).astype(np.int32)
    return xy


def _evaluation_start_cells(task: int) -> np.ndarray:
    import gymnasium
    import ogbench  # noqa: F401 - registers the benchmark environments

    env = gymnasium.make(f"cube-double-singletask-task{task}-v0")
    rows = []
    try:
        for seed in range(50):
            observation, _ = env.reset(seed=seed)
            rows.append(_rows_to_xy_cells(np.asarray(observation, np.float32)[None, :])[0])
    finally:
        env.close()
    return np.asarray(rows, dtype=np.int32)


def _task_cells_and_goals(dataset_path: Path, primitive_path: Path, task: int):
    with np.load(primitive_path, allow_pickle=False) as p:
        primitive_count = len(p["primitive_id"])
        all_start = np.asarray(p["start_cell"], dtype=np.int32)
        all_end = np.asarray(p["end_cell"], dtype=np.int32)
        all_cube = np.asarray(p["cube"], dtype=np.uint8)
        all_end_support = np.asarray(p["end_support"], dtype=np.uint8)
        full_path_points = int(np.asarray(p["path_offsets"], dtype=np.int64)[-1])
        raw_start = np.asarray(p["raw_start"], dtype=np.int64)
        raw_end = np.asarray(p["raw_end"], dtype=np.int64)
        full_effector_path_points = int(np.sum(raw_end - raw_start + 1))
        release_post = np.asarray(p["release_raw_state_ids"], dtype=np.int64)
        release_before = np.asarray(p["release_boundary_raw_state_ids"], dtype=np.int64)

    with np.load(dataset_path, allow_pickle=False) as archive:
        observations = np.asarray(archive["observations"], dtype=np.float32)
        event_rows = np.concatenate((release_before, release_post))
        release_cells = _rows_to_xy_cells(observations[event_rows])
    del observations
    reset_cells = _evaluation_start_cells(task)
    goals_xyz = cube_double_goals()[task]
    goals_xy = np.rint(goals_xyz[:, :2] / GRID_M).astype(np.int32)
    goal_rows = np.asarray(sorted(layout_goal_set(goals_xyz[:, :2], task=task)), dtype=np.int32).reshape(-1, 2, 3)
    extra0 = np.concatenate((release_cells[:, 0], reset_cells[:, 0], goals_xy[0:1]), axis=0)
    extra1 = np.concatenate((release_cells[:, 1], reset_cells[:, 1], goals_xy[1:2]), axis=0)
    return (primitive_count, full_path_points, full_effector_path_points, all_cube, all_start,
            all_end, all_end_support, extra0, extra1, goal_rows, reset_cells)


def _load_selected_primitive_columns(path: Path, selected: np.ndarray, dataset_path: Path | None = None,
                                    *, height_aware_noninterference: bool = False):
    with np.load(path, allow_pickle=False) as p:
        cube_all = np.asarray(p["cube"], dtype=np.uint8)
        start_all = np.asarray(p["start_cell"], dtype=np.int32)
        end_all = np.asarray(p["end_cell"], dtype=np.int32)
        ss_all = np.asarray(p["start_support"], dtype=np.uint8)
        es_all = np.asarray(p["end_support"], dtype=np.uint8)
        length_all = np.asarray(p["length_frames"], dtype=np.int32)
        raw_start_all = np.asarray(p["raw_start"], dtype=np.int64)
        raw_end_all = np.asarray(p["raw_end"], dtype=np.int64)
        original_offsets = np.asarray(p["path_offsets"], dtype=np.int64)
        all_path_xy = np.asarray(p["path_xy"], dtype=np.float32)
        n_path = int(np.sum(original_offsets[selected + 1] - original_offsets[selected]))
        offsets = np.zeros(len(selected) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(original_offsets[selected + 1] - original_offsets[selected])
        selected_paths = np.empty((n_path, 2), dtype=np.float32)
        cursor = 0
        for out_i, primitive_id in enumerate(selected):
            first = int(original_offsets[primitive_id])
            last = int(original_offsets[primitive_id + 1])
            count = last - first
            selected_paths[cursor:cursor + count] = all_path_xy[first:last]
            cursor += count
        selected_effector = None
        selected_low_paths = None
        selected_low_offsets = None
        selected_low_effector = None
        if dataset_path is not None:
            with np.load(dataset_path, allow_pickle=False) as dataset:
                observations = np.asarray(dataset["observations"], dtype=np.float32)
            selected_effector = np.empty_like(selected_paths)
            low_path_parts = []
            low_ee_parts = []
            low_counts = np.zeros(len(selected), dtype=np.int64)
            cursor = 0
            for out_i, primitive_id in enumerate(selected):
                first = int(raw_start_all[primitive_id])
                last = int(raw_end_all[primitive_id]) + 1
                count = last - first
                segment = observations[first:last]
                ee_xy = segment[:, 12:14] / 10.0 + np.asarray([0.425, 0.0], dtype=np.float32)
                selected_effector[cursor:cursor + count] = ee_xy
                if height_aware_noninterference:
                    cube = int(cube_all[primitive_id])
                    moved_idx = (19, 20, 21) if cube == 0 else (28, 29, 30)
                    other_idx = (28, 29, 30) if cube == 0 else (19, 20, 21)
                    moved_z = segment[:, moved_idx[2]] / 10.0
                    other_z = segment[:, other_idx[2]] / 10.0
                    ee_z = segment[:, 14] / 10.0
                    # Cube centers are 2 cm above their bottoms; each cube is 4 cm high.
                    other_top_z = other_z + np.float32(0.02)
                    cube_low = (moved_z - np.float32(0.02)) < (other_top_z + np.float32(0.02))
                    ee_low = ee_z < (other_top_z + np.float32(0.04))
                    low = cube_low | ee_low
                    low_counts[out_i] = int(np.count_nonzero(low))
                    low_path_parts.append(selected_paths[cursor:cursor + count][low].copy())
                    low_ee_parts.append(ee_xy[low].copy())
                cursor += count
            if height_aware_noninterference:
                selected_low_offsets = np.zeros(len(selected) + 1, dtype=np.int64)
                selected_low_offsets[1:] = np.cumsum(low_counts)
                selected_low_paths = (np.concatenate(low_path_parts, axis=0) if low_path_parts
                                      else np.empty((0, 2), dtype=np.float32))
                selected_low_effector = (np.concatenate(low_ee_parts, axis=0) if low_ee_parts
                                         else np.empty((0, 2), dtype=np.float32))
            del observations
        return (
            cube_all[selected].copy(), start_all[selected].copy(), end_all[selected].copy(),
            ss_all[selected].copy(), es_all[selected].copy(), length_all[selected].copy(),
            selected_paths, offsets, selected_effector,
            selected_low_paths, selected_low_offsets, selected_low_effector,
        )


def _full_state_count(all_cube, all_start, all_end, all_end_support, extra0, extra1, goals) -> int:
    stack0 = all_end[(all_cube == 1) & (all_end_support == 1)]
    stack1 = all_end[(all_cube == 0) & (all_end_support == 2)]
    cells0 = np.unique(np.concatenate((all_start[all_cube == 0], all_end[all_cube == 0], stack0,
                                      extra0, goals[:, 0, :2]), axis=0), axis=0)
    cells1 = np.unique(np.concatenate((all_start[all_cube == 1], all_end[all_cube == 1], stack1,
                                      extra1, goals[:, 1, :2]), axis=0), axis=0)
    return int(len(cells0) * 4 * len(cells1) * 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--transplant-penalty", type=float, default=10.5)
    parser.add_argument("--include-effector-path", action="store_true",
                        help="include the recorded EE XY trajectory in non-interference checks")
    parser.add_argument("--height-aware-noninterference", action="store_true",
                        help="block only low-height cube/effector XY path frames")
    parser.add_argument("--clearance-m", type=float, default=0.06)
    parser.add_argument("--destination-only-noninterference", action="store_true",
                        help="ignore primitive paths; retain destination clearance and support constraints only")
    parser.add_argument("--primitive-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--stage", default="S2-layout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.primitive_fraction <= 1:
        parser.error("--primitive-fraction must be in (0,1]")
    if args.height_aware_noninterference and not args.include_effector_path:
        parser.error("--height-aware-noninterference requires --include-effector-path")
    args.out.mkdir(parents=True, exist_ok=True)
    abort_path = args.out / "memory_abort.json"
    with RSSWatch(args.stage, args.memory_cap_bytes, abort_path) as watch:
        started = time.perf_counter()
        n_all, full_path_points, full_effector_path_points, all_cube, all_start, all_end, all_end_support, extra0, extra1, goals, reset_cells = _task_cells_and_goals(
            args.cube_double_dataset, args.primitives, args.task
        )
        n_selected = n_all if args.primitive_fraction == 1 else max(1, int(np.floor(n_all * args.primitive_fraction)))
        if n_selected == n_all:
            selected = np.arange(n_all, dtype=np.int64)
        else:
            selected = np.sort(np.random.default_rng(args.seed).choice(n_all, size=n_selected, replace=False))
        primitive = _load_selected_primitive_columns(
            args.primitives, selected,
            args.cube_double_dataset if args.include_effector_path else None,
            height_aware_noninterference=args.height_aware_noninterference,
        )
        watch.check()
        watch.mark_baseline()
        solution = reverse_layout_dijkstra_compact(
            primitive_cube=primitive[0], primitive_start_cell=primitive[1], primitive_end_cell=primitive[2],
            primitive_start_support=primitive[3], primitive_end_support=primitive[4],
            primitive_length_frames=primitive[5], path_xy=primitive[6], path_offsets=primitive[7],
            effector_path_xy=primitive[8],
            low_path_xy=primitive[9], low_path_offsets=primitive[10],
            low_effector_path_xy=primitive[11],
            extra_cells_0=extra0, extra_cells_1=extra1, goal_layouts=goals,
            transplant_penalty=args.transplant_penalty, clearance_m=args.clearance_m, rss_watch=watch,
            destination_only_noninterference=args.destination_only_noninterference,
        )
        watch.check()
        np.savez_compressed(
            args.out / "layout_graph.npz",
            state_indices=solution.state_indices,
            C_layout=solution.c_layout,
        )
        full_count = _full_state_count(all_cube, all_start, all_end, all_end_support, extra0, extra1, goals)
        elapsed = time.perf_counter() - started
        process_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        metadata = {
            "spec_version": "v1.9", "task": int(args.task),
            "dataset": str(args.cube_double_dataset.resolve()),
            "primitives": str(args.primitives.resolve()),
            "primitive_count_full": int(n_all), "primitive_count_used": int(n_selected),
            "primitive_path_points_full": int(full_path_points),
            "primitive_path_points_used": int(len(primitive[6])),
            "effector_path_points_full": int(full_effector_path_points),
            "effector_path_points_used": int(len(primitive[8])) if primitive[8] is not None else 0,
            "primitive_fraction": float(args.primitive_fraction), "sample_seed": int(args.seed),
            "grid_m": GRID_M, "clearance_m": float(args.clearance_m),
            "noninterference_path": "cube_union_effector_xy" if args.include_effector_path else "cube_only",
            "destination_only_noninterference": bool(args.destination_only_noninterference),
            "height_aware_noninterference": bool(args.height_aware_noninterference),
            "low_frame_rule": (
                "(moved_cube_bottom < other_cube_top + 0.02m) or "
                "(effector_z < other_cube_top + 0.04m); 4cm cube height"
                if args.height_aware_noninterference else None
            ),
            "low_path_points_used": int(len(primitive[9])) if primitive[9] is not None else 0,
            "blocked_cells_per_primitive_full_path_p50": (
                float(np.quantile(solution.full_path_forbidden_cell_counts, .5))
                if solution.full_path_forbidden_cell_counts is not None else None
            ),
            "blocked_cells_per_primitive_full_path_p90": (
                float(np.quantile(solution.full_path_forbidden_cell_counts, .9))
                if solution.full_path_forbidden_cell_counts is not None else None
            ),
            "blocked_cells_per_primitive_height_aware_p50": (
                float(np.quantile(solution.forbidden_cell_counts, .5))
                if solution.forbidden_cell_counts is not None else None
            ),
            "blocked_cells_per_primitive_height_aware_p90": (
                float(np.quantile(solution.forbidden_cell_counts, .9))
                if solution.forbidden_cell_counts is not None else None
            ),
            "transplant_penalty_steps": float(args.transplant_penalty),
            "state_encoding": "(((cell0*4+support0)*n_cell1+cell1)*4+support1)",
            "cell_xy_0": solution.cell_xy_0.tolist(), "cell_xy_1": solution.cell_xy_1.tolist(),
            "n_cell_0": int(len(solution.cell_xy_0)), "n_cell_1": int(len(solution.cell_xy_1)),
            "state_count": int(solution.state_count), "projected_full_state_count": int(full_count),
            "reachable_layout_count": int(solution.reachable_layout_count),
            "evaluated_edges": int(solution.evaluated_edges),
            "max_queue_size": int(solution.max_queue_size), "goal_count": int(solution.goal_count),
            "evaluation_reset_count": int(len(reset_cells)), "goal_layout_count": int(len(goals)),
            "max_rss_bytes": int(max(watch.max_rss_bytes, process_peak)),
            "max_rss_gib": float(max(watch.max_rss_bytes, process_peak) / (1024 ** 3)),
            "search_max_rss_bytes": int(watch.max_rss_bytes),
            "search_max_rss_gib": float(watch.max_rss_bytes / (1024 ** 3)),
            "baseline_rss_bytes": int(watch.baseline_rss_bytes),
            "elapsed_seconds": float(elapsed),
            "output_arrays": ["state_indices", "C_layout"],
        }
        metadata_path = args.out / "layout_graph.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MemoryError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(75)
