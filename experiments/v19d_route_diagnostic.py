#!/usr/bin/env python3
"""Recover an optimal primitive sequence from a reset layout using saved costs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np
from graphcritic.bridges.layout_graph import GRID_M, STACKED_ON_0, STACKED_ON_1, support_states, xy_to_cell
from graphcritic.envs.ogbench_cube import split_observation
from v19_memory import RSSWatch


def _cell_ids_allow_missing(vocab: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cells = np.asarray(vocab, dtype=np.int32)
    points = np.asarray(query, dtype=np.int32).reshape(-1, 2)
    xmin, ymin = int(np.min(cells[:, 0])), int(np.min(cells[:, 1]))
    stride = int(np.max(cells[:, 1])) - ymin + 1
    keys = (cells[:, 0].astype(np.int64) - xmin) * stride + (cells[:, 1].astype(np.int64) - ymin)
    query_keys = (points[:, 0].astype(np.int64) - xmin) * stride + (points[:, 1].astype(np.int64) - ymin)
    indices = np.searchsorted(keys, query_keys)
    found = indices < len(keys)
    found &= keys[np.minimum(indices, len(keys) - 1)] == query_keys
    indices = indices.astype(np.int32, copy=False)
    indices[~found] = -1
    return indices, found


def _find_cost(layout, cells0, cells1, state_indices, costs):
    ids, found = _cell_ids_allow_missing(cells0, np.asarray([layout[0][:2]], dtype=np.int32))
    id1, found1 = _cell_ids_allow_missing(cells1, np.asarray([layout[1][:2]], dtype=np.int32))
    if not bool(found[0] and found1[0]):
        return None, None
    code = (((int(ids[0]) * 4 + int(layout[0][2])) * len(cells1) + int(id1[0])) * 4 + int(layout[1][2]))
    pos = int(np.searchsorted(state_indices, code))
    if pos >= len(state_indices) or int(state_indices[pos]) != code:
        return code, None
    return code, float(costs[pos])


def _primitive_transition(layout, primitive, low_path, full_cube_path, full_ee):
    k = int(primitive["cube"])
    other = 1 - k
    if layout[k][:2] != tuple(int(x) for x in primitive["start_cell"]):
        return None
    if layout[k][2] != int(primitive["start_support"]):
        return None
    if layout[other][2] == (STACKED_ON_0 if k == 0 else STACKED_ON_1):
        return None
    destination = tuple(int(x) for x in primitive["end_cell"])
    other_xy = np.asarray(layout[other][:2], dtype=np.float64) * GRID_M
    destination_xy = np.asarray(destination, dtype=np.float64) * GRID_M
    end_support = int(primitive["end_support"])
    expected_stack = STACKED_ON_0 if k == 1 else STACKED_ON_1
    next_layout = list(layout)
    next_layout[k] = (*destination, end_support)
    if end_support in (STACKED_ON_0, STACKED_ON_1):
        if end_support != expected_stack or tuple(layout[other][:2]) != destination:
            return None
        # Preserve the existing stack-approach exception using the complete paths.
        cube_gaps = np.linalg.norm(full_cube_path - other_xy[None, :], axis=1)
        ee_gaps = np.linalg.norm(full_ee - other_xy[None, :], axis=1)
        near = (cube_gaps < 0.06) | (ee_gaps < 0.06)
        close = np.flatnonzero(near)
        if len(close) and (close[0] == 0 or close[-1] != len(near) - 1 or not np.all(np.diff(close) == 1)):
            return None
        if not len(cube_gaps) or cube_gaps[-1] > 0.02 + 1e-12:
            return None
    else:
        if np.linalg.norm(destination_xy - other_xy) < 0.06:
            return None
        if len(low_path) and np.min(np.linalg.norm(low_path - other_xy[None, :], axis=1)) < 0.06:
            return None
    return tuple(next_layout)


def run(dataset: Path, primitives_path: Path, layout_dir: Path, *, task: int, seed: int = 0,
        rss_watch: RSSWatch | None = None) -> dict:
    import gymnasium
    import ogbench  # noqa: F401

    meta = json.loads((layout_dir / "layout_graph.json").read_text())
    with np.load(layout_dir / "layout_graph.npz", allow_pickle=False) as archive:
        state_indices = np.asarray(archive["state_indices"], dtype=np.int64)
        costs = np.asarray(archive["C_layout"], dtype=np.float32)
    cells0 = np.asarray(meta["cell_xy_0"], dtype=np.int32)
    cells1 = np.asarray(meta["cell_xy_1"], dtype=np.int32)
    env = gymnasium.make(f"cube-double-singletask-task{task}-v0")
    try:
        obs, _ = env.reset(seed=seed)
    finally:
        env.close()
    robot, objects = split_observation(np.asarray(obs, dtype=np.float32)[None, :])
    supports = support_states(objects[0], bool(obs[18] > .5), robot[0, 12:15])
    layout = tuple((*xy_to_cell(objects[0, cube, :2], GRID_M), int(supports[cube])) for cube in (0, 1))
    initial_layout = layout
    start_code, start_cost = _find_cost(layout, cells0, cells1, state_indices, costs)
    if start_cost is None:
        return {"task": task, "seed": seed, "status": "out_of_vocabulary_or_unreachable",
                "layout": layout, "layout_code": start_code}

    with np.load(primitives_path, allow_pickle=False) as p:
        cube = np.asarray(p["cube"], dtype=np.uint8)
        start_cell = np.asarray(p["start_cell"], dtype=np.int32)
        end_cell = np.asarray(p["end_cell"], dtype=np.int32)
        start_support = np.asarray(p["start_support"], dtype=np.uint8)
        end_support = np.asarray(p["end_support"], dtype=np.uint8)
        length = np.asarray(p["length_frames"], dtype=np.int32)
        raw_start = np.asarray(p["raw_start"], dtype=np.int64)
        raw_end = np.asarray(p["raw_end"], dtype=np.int64)
        offsets = np.asarray(p["path_offsets"], dtype=np.int64)
        paths = np.asarray(p["path_xy"], dtype=np.float32)
    with np.load(dataset, allow_pickle=False) as archive:
        observations = np.asarray(archive["observations"], dtype=np.float32)

    route = []
    seen = set()
    for _ in range(100):
        if rss_watch is not None:
            rss_watch.set_counts(state_count=len(route), queue_size=0)
            rss_watch.check()
        code, current_cost = _find_cost(layout, cells0, cells1, state_indices, costs)
        if current_cost is None:
            return {"task": task, "seed": seed, "status": "route_cost_missing", "route": route}
        if current_cost <= 1e-4:
            return {"task": task, "seed": seed, "status": "goal_reached",
                    "start_layout": initial_layout, "final_layout": layout,
                    "start_layout_cost_steps": start_cost,
                    "primitive_count": len(route), "first_moved_cube": route[0]["cube"] if route else None,
                    "route": route}
        if code in seen:
            return {"task": task, "seed": seed, "status": "cycle", "route": route}
        seen.add(code)
        chosen = None
        for primitive_id in range(len(cube)):
            k = int(cube[primitive_id])
            if tuple(layout[k][:2]) != tuple(int(x) for x in start_cell[primitive_id]) or layout[k][2] != int(start_support[primitive_id]):
                continue
            first, last = int(offsets[primitive_id]), int(offsets[primitive_id + 1])
            full_cube = paths[first:last].astype(np.float64)
            rows = observations[int(raw_start[primitive_id]):int(raw_end[primitive_id]) + 1]
            if len(rows) != len(full_cube):
                raise ValueError("primitive raw observations and XY path do not align")
            other_idx = (28, 29, 30) if k == 0 else (19, 20, 21)
            moved_idx = (19, 20, 21) if k == 0 else (28, 29, 30)
            moved_z = rows[:, moved_idx[2]] / 10.0
            other_z = rows[:, other_idx[2]] / 10.0
            ee_z = rows[:, 14] / 10.0
            other_top = other_z + .02
            low = ((moved_z - .02) < (other_top + .02)) | (ee_z < (other_top + .04))
            low_cube = full_cube[low]
            ee_xy = rows[:, 12:14] / 10.0 + np.asarray([.425, 0.0])
            low_path = np.concatenate((low_cube, ee_xy[low]), axis=0)
            successor = _primitive_transition(
                layout,
                {"cube": k, "start_cell": start_cell[primitive_id], "end_cell": end_cell[primitive_id],
                 "start_support": start_support[primitive_id], "end_support": end_support[primitive_id]},
                low_path, full_cube, ee_xy,
            )
            if successor is None:
                continue
            _, next_cost = _find_cost(successor, cells0, cells1, state_indices, costs)
            if next_cost is None:
                continue
            edge = float(length[primitive_id]) + 10.5
            if abs(current_cost - (edge + next_cost)) <= 2e-3:
                chosen = {"primitive_id": int(primitive_id), "cube": k,
                          "length_frames": int(length[primitive_id]), "C_next_steps": next_cost,
                          "layout_after": successor}
                layout = successor
                route.append(chosen)
                break
        if chosen is None:
            return {"task": task, "seed": seed, "status": "no_optimal_outgoing_primitive",
                    "start_layout": layout, "start_layout_cost_steps": start_cost, "route": route}
    return {"task": task, "seed": seed, "status": "route_limit_exceeded", "route": route}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--layout-graph", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with RSSWatch("S4-task1-optimal-layout-route", args.memory_cap_bytes,
                  args.out.with_name("memory_abort_route.json"), interval_s=1.0) as watch:
        result = run(args.cube_double_dataset, args.primitives, args.layout_graph,
                     task=args.task, seed=args.seed, rss_watch=watch)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
