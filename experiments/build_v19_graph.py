#!/usr/bin/env python3
"""Build one v1.9 two-layer cube graph and QC target from v1.8b nodes."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from graphcritic.bridges.cube_graph import build_cube_graph_with_layout_potential, load_cube_context
from graphcritic.bridges.layout_graph import layout_from_state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--layout-graph", type=Path, required=True)
    parser.add_argument("--reference-graph", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--transplant-penalty", type=float, default=10.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ctx = load_cube_context(args.cube_double_dataset)
    with np.load(args.primitives, allow_pickle=False) as p:
        raw_to_state = np.asarray(p["raw_state_to_graph_state"], dtype=np.int64)
        release_source = np.asarray(p["release_boundary_raw_state_ids"], dtype=np.int64)
        release_post = np.asarray(p["release_raw_state_ids"], dtype=np.int64)
    with np.load(args.layout_graph, allow_pickle=False) as layout:
        states0 = np.asarray(layout["cube_states_0"], dtype=np.int32)
        states1 = np.asarray(layout["cube_states_1"], dtype=np.int32)
        cost_by_pair = np.asarray(layout["cost_by_pair"], dtype=np.float64)
    state_maps = (
        {tuple(map(int, row)): i for i, row in enumerate(states0)},
        {tuple(map(int, row)): i for i, row in enumerate(states1)},
    )
    if cost_by_pair.shape != (len(states0), len(states1)):
        raise ValueError("layout state vocabularies do not match the cost table")
    with np.load(args.reference_graph / "graph.npz", allow_pickle=False) as graph:
        graph_states = set(map(int, np.asarray(graph["node_state_ids"], dtype=np.int64)))
    selected: dict[int, float] = {}
    event_layout_unreachable = 0
    event_nodes = 0
    for raw_source, raw_after in zip(release_source, release_post, strict=True):
        source_state = int(raw_to_state[int(raw_source)])
        if source_state not in graph_states:
            continue
        event_nodes += 1
        post_state = int(raw_to_state[int(raw_after)])
        layout_key = layout_from_state(
            ctx["objects"][post_state], bool(ctx["states"][post_state, 18] > 0.5),
            ctx["states"][post_state, 12:15],
        )
        i = state_maps[0].get(tuple(layout_key[0]))
        j = state_maps[1].get(tuple(layout_key[1]))
        value = float(cost_by_pair[i, j]) if i is not None and j is not None else float("inf")
        if not np.isfinite(value):
            event_layout_unreachable += 1
        else:
            value += float(args.transplant_penalty)
        selected[source_state] = min(selected.get(source_state, float("inf")), value)
    state_ids = np.asarray(sorted(selected), dtype=np.int64)
    potential = np.asarray([selected[int(state)] for state in state_ids], dtype=np.float64)
    potential_kind = np.full(len(state_ids), 2, dtype=np.uint8)
    args.out.mkdir(parents=True, exist_ok=True)
    potential_path = args.out / "layout_potential.npz"
    np.savez_compressed(potential_path, state_ids=state_ids, cost_steps=potential, potential_kind=potential_kind)
    potential_meta = {
        "spec_version": "v1.9", "task": args.task,
        "release_event_count": len(release_source), "release_event_graph_nodes": event_nodes,
        "unique_potential_nodes": len(state_ids), "unreachable_layout_event_count": event_layout_unreachable,
        "transplant_penalty_steps": args.transplant_penalty,
    }
    (args.out / "layout_potential.json").write_text(json.dumps(potential_meta, indent=2, sort_keys=True) + "\n")
    result = build_cube_graph_with_layout_potential(
        args.cube_double_dataset, args.reference_graph, potential_path, args.out,
        task=args.task, gamma=args.gamma, transplant_penalty=args.transplant_penalty,
    )
    result["layout_potential_summary"] = potential_meta
    (args.out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in (
        "task", "graph_hash", "graph_reachable_fraction", "target_valid_fraction",
        "target_loss_mask_fraction", "target_gamma", "route_type_node_counts", "layout_potential_summary",
    )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
