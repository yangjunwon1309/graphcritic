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
from graphcritic.bridges.cube_graph import build_cube_graph_with_layout_potential, load_cube_context
from graphcritic.bridges.layout_graph import GRID_M, support_states
from graphcritic.bridges.windows import puzzle_state_windows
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


def _node_stationary_mask(ctx: dict, node_ids: np.ndarray) -> np.ndarray:
    """Return nodes with a contact-free, <1 cm, table/stacked trailing window."""
    states = np.asarray(ctx["states"], dtype=np.float32)
    objects = np.asarray(ctx["objects"], dtype=np.float64)
    frame = np.concatenate((
        objects[:, :, :3].reshape(len(objects), 6).astype(np.float32),
        (states[:, 18:19] > 0.5).astype(np.float32),
    ), axis=1)
    windows = puzzle_state_windows(
        frame, ctx["transitions"], ctx["terminal_state_index"], window=5,
    ).reshape(len(states), 5, 7)[np.asarray(node_ids, dtype=np.int64)]
    positions = windows[:, :, :6].reshape(len(windows), 5, 2, 3).astype(np.float64)
    no_contact = np.all(windows[:, :, 6] == 0.0, axis=1)
    movement = np.max(np.linalg.norm(positions - positions[:, :1], axis=-1), axis=1)
    stationary = np.all(movement < 0.01, axis=1)

    z = positions[:, :, :, 2]
    xy_gap = np.linalg.norm(positions[:, :, 0, :2] - positions[:, :, 1, :2], axis=-1)
    z01 = z[:, :, 0] - z[:, :, 1]
    z10 = -z01
    stacked0 = (xy_gap < 0.02) & (z01 >= 0.03) & (z01 <= 0.05)
    stacked1 = (xy_gap < 0.02) & (z10 >= 0.03) & (z10 <= 0.05)
    supported0 = (z[:, :, 0] < 0.03) | stacked0
    supported1 = (z[:, :, 1] < 0.03) | stacked1
    table_or_stacked = np.all(supported0 & supported1, axis=1)
    return no_contact & stationary & table_or_stacked


def _layout_costs(layouts: np.ndarray, cells0: np.ndarray, cells1: np.ndarray,
                  state_indices: np.ndarray, layout_cost: np.ndarray) -> np.ndarray:
    id0, found0 = _cell_ids_allow_missing(cells0, layouts[:, 0, :2])
    id1, found1 = _cell_ids_allow_missing(cells1, layouts[:, 1, :2])
    n1 = len(cells1)
    code = (((id0.astype(np.int64) * 4 + layouts[:, 0, 2]) * n1 + id1) * 4 + layouts[:, 1, 2])
    result = np.full(len(layouts), np.inf, dtype=np.float32)
    found = found0 & found1
    if np.any(found) and len(state_indices):
        pos = np.searchsorted(state_indices, code[found])
        valid_pos = pos < len(state_indices)
        valid_pos &= state_indices[np.minimum(pos, len(state_indices) - 1)] == code[found]
        rows = np.flatnonzero(found)
        result[rows[valid_pos]] = layout_cost[pos[valid_pos]]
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
    parser.add_argument("--potential-scope", choices=("release", "release+stationary"), default="release")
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
        event_cost = _layout_costs(event_layout, cells0, cells1, state_indices, c_layout)
        event_finite = np.isfinite(event_cost)
        event_cost[event_finite] += np.float32(args.transplant_penalty)
        event_source = source_state[eligible]
        potential_sources = [event_source]
        potential_costs = [event_cost]

        stationary_candidate_count = 0
        stationary_potential_count = 0
        if args.potential_scope == "release+stationary":
            ctx = load_cube_context(args.cube_double_dataset)
            node_ids = np.asarray(ctx["graph_node_state_ids"], dtype=np.int64)
            stationary = _node_stationary_mask(ctx, node_ids)
            stationary_ids = node_ids[stationary]
            stationary_candidate_count = int(len(stationary_ids))
            node_layout = np.zeros((len(stationary_ids), 2, 3), dtype=np.int32)
            node_objects = ctx["objects"][stationary_ids]
            node_layout[:, :, :2] = np.rint(node_objects[:, :, :2] / GRID_M).astype(np.int32)
            for row, state_id in enumerate(stationary_ids):
                node_layout[row, :, 2] = support_states(
                    node_objects[row], contact=False, robot_xyz=ctx["robot"][state_id, 12:15]
                )
            stationary_cost = _layout_costs(node_layout, cells0, cells1, state_indices, c_layout)
            stationary_finite = np.isfinite(stationary_cost)
            stationary_potential_count = int(np.count_nonzero(stationary_finite))
            stationary_cost[stationary_finite] += np.float32(args.transplant_penalty)
            potential_sources.append(stationary_ids)
            potential_costs.append(stationary_cost)
            del ctx, node_layout, node_objects, stationary_cost, stationary_finite, stationary

        source_values = np.concatenate(potential_sources)
        cost_values = np.concatenate(potential_costs)
        order = np.argsort(source_values, kind="stable")
        source_sorted = source_values[order]
        cost_sorted = cost_values[order]
        unique_source, first = np.unique(source_sorted, return_index=True)
        selected_cost = np.minimum.reduceat(cost_sorted, first)
        # Keep the source kind aligned with the minimum-cost seed.
        selected_kind = np.full(len(unique_source), 2, dtype=np.uint8)
        finite = np.isfinite(selected_cost)
        event_unique = np.unique(event_source[np.isfinite(event_cost)])
        potential_path = args.out / "layout_potential.npz"
        np.savez_compressed(
            potential_path, state_ids=unique_source.astype(np.int64),
            cost_steps=selected_cost.astype(np.float64),
            potential_kind=selected_kind,
        )
        potential_meta = {
            "spec_version": "v1.9", "task": args.task,
            "release_event_count": int(len(release_source)),
            "release_event_graph_nodes": int(len(eligible)),
            "placement_event_potential_nodes": int(len(event_unique)),
            "noncontact_stationary_candidate_nodes": stationary_candidate_count,
            "noncontact_stationary_potential_nodes": stationary_potential_count,
            "unique_potential_nodes": int(np.count_nonzero(finite)),
            "unreachable_layout_event_count": int(np.count_nonzero(~event_finite)),
            "transplant_penalty_steps": float(args.transplant_penalty),
            "potential_scope": args.potential_scope,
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
