#!/usr/bin/env python3
"""Build one v1.9 graph and QC target using a compact layout potential."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from graphcritic.bridges.cube_graph import build_cube_graph_with_layout_potential
from graphcritic.bridges.layout_graph import GRID_M, support_states
from v19_memory import RSSWatch


def _cell_ids_allow_missing(vocab: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cells = np.asarray(vocab, dtype=np.int32)
    points = np.asarray(query, dtype=np.int32).reshape(-1, 2)
    xmin = int(np.min(cells[:, 0])); ymin = int(np.min(cells[:, 1]))
    stride = int(np.max(cells[:, 1])) - ymin + 1
    keys = (cells[:, 0].astype(np.int64) - xmin) * stride + (cells[:, 1].astype(np.int64) - ymin)
    point_keys = (points[:, 0].astype(np.int64) - xmin) * stride + (points[:, 1].astype(np.int64) - ymin)
    index = np.searchsorted(keys, point_keys)
    found = index < len(keys)
    found &= keys[np.minimum(index, len(keys) - 1)] == point_keys
    index = index.astype(np.int32, copy=False)
    index[~found] = -1
    return index, found


def _release_layouts(observation: np.ndarray) -> np.ndarray:
    obs = np.asarray(observation, dtype=np.float32)
    objects = np.zeros((len(obs), 2, 7), dtype=np.float64)
    objects[:, 0, :3] = obs[:, [19, 20, 21]] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    objects[:, 1, :3] = obs[:, [28, 29, 30]] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    objects[:, :, 3] = 1.0
    result = np.zeros((len(obs), 2, 3), dtype=np.int32)
    result[:, :, :2] = np.rint(objects[:, :, :2] / GRID_M).astype(np.int32)
    for row in range(len(obs)):
        result[row, :, 2] = support_states(objects[row], bool(obs[row, 18] > 0.5), obs[row, 12:15])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--layout-graph", type=Path, required=True)
    parser.add_argument("--reference-graph", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--transplant-penalty", type=float, default=10.5)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with RSSWatch(f"S4-combined-graph-task{args.task}", args.memory_cap_bytes,
                  args.out / "memory_abort.json") as watch:
        layout_meta = json.loads((args.layout_graph / "layout_graph.json").read_text())
        with np.load(args.layout_graph / "layout_graph.npz", allow_pickle=False) as layout:
            state_indices = np.asarray(layout["state_indices"], dtype=np.int64)
            c_layout = np.asarray(layout["C_layout"], dtype=np.float32)
        if state_indices.shape != c_layout.shape:
            raise ValueError("layout state indices and C_layout arrays differ in shape")
        cells0 = np.asarray(layout_meta["cell_xy_0"], dtype=np.int32)
        cells1 = np.asarray(layout_meta["cell_xy_1"], dtype=np.int32)
        n1 = len(cells1)

        with np.load(args.primitives, allow_pickle=False) as p:
            raw_to_state = np.asarray(p["raw_state_to_graph_state"], dtype=np.int64)
            release_source = np.asarray(p["release_boundary_raw_state_ids"], dtype=np.int64)
            release_post = np.asarray(p["release_raw_state_ids"], dtype=np.int64)
        with np.load(args.reference_graph / "graph.npz", allow_pickle=False) as graph:
            graph_states = np.asarray(graph["node_state_ids"], dtype=np.int64)
        graph_states.sort()
        source_state = raw_to_state[release_source]
        source_pos = np.searchsorted(graph_states, source_state)
        source_is_graph = source_pos < len(graph_states)
        source_is_graph &= graph_states[np.minimum(source_pos, len(graph_states) - 1)] == source_state
        eligible = np.flatnonzero(source_is_graph)

        with np.load(args.cube_double_dataset, allow_pickle=False) as dataset:
            raw_observations = np.asarray(dataset["observations"], dtype=np.float32)
            event_obs = raw_observations[release_post[eligible]]
        event_layout = _release_layouts(event_obs)
        del event_obs, raw_observations
        id0, found0 = _cell_ids_allow_missing(cells0, event_layout[:, 0, :2])
        id1, found1 = _cell_ids_allow_missing(cells1, event_layout[:, 1, :2])
        found = found0 & found1
        code = (((id0.astype(np.int64) * 4 + event_layout[:, 0, 2]) * n1 + id1) * 4 + event_layout[:, 1, 2])
        position = np.searchsorted(state_indices, code)
        in_layout = position < len(state_indices)
        in_layout &= state_indices[np.minimum(position, len(state_indices) - 1)] == code
        costs = np.full(len(eligible), np.inf, dtype=np.float32)
        valid = found & in_layout
        costs[valid] = c_layout[position[valid]]
        finite = np.isfinite(costs)
        costs[finite] += np.float32(args.transplant_penalty)
        kept = np.flatnonzero(source_is_graph)
        source_values = source_state[kept]
        order = np.argsort(source_values, kind="stable")
        source_sorted = source_values[order]
        cost_sorted = costs[order]
        unique_source, first = np.unique(source_sorted, return_index=True)
        selected_cost = np.minimum.reduceat(cost_sorted, first)
        potential_path = args.out / "layout_potential.npz"
        np.savez_compressed(
            potential_path, state_ids=unique_source.astype(np.int64),
            cost_steps=selected_cost.astype(np.float64),
            potential_kind=np.full(len(unique_source), 2, dtype=np.uint8),
        )
        potential_meta = {
            "spec_version": "v1.9", "task": args.task,
            "release_event_count": int(len(release_source)),
            "release_event_graph_nodes": int(len(eligible)),
            "unique_potential_nodes": int(len(unique_source)),
            "unreachable_layout_event_count": int(np.count_nonzero(~finite)),
            "transplant_penalty_steps": float(args.transplant_penalty),
        }
        (args.out / "layout_potential.json").write_text(json.dumps(potential_meta, indent=2, sort_keys=True) + "\n")
        watch.check()
        result = build_cube_graph_with_layout_potential(
            args.cube_double_dataset, args.reference_graph, potential_path, args.out,
            task=args.task, gamma=args.gamma, transplant_penalty=args.transplant_penalty,
        )
        result["layout_potential_summary"] = potential_meta
        (args.out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        watch.check()
        print(json.dumps({key: result[key] for key in (
            "task", "graph_hash", "graph_reachable_fraction", "target_valid_fraction",
            "target_loss_mask_fraction", "target_gamma", "route_type_node_counts", "layout_potential_summary",
        )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
