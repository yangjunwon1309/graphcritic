#!/usr/bin/env python3
"""Build a task-specific lazy object-layout graph from extracted primitives."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from graphcritic.bridges.cube_graph import load_cube_context
from graphcritic.bridges.layout_graph import layout_goal_set, reverse_layout_dijkstra
from graphcritic.bridges.primitives import load_cube_primitives


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--transplant-penalty", type=float, default=10.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ctx = load_cube_context(args.cube_double_dataset)
    primitives = load_cube_primitives(args.primitives)
    goals = layout_goal_set(ctx["goals"][args.task][:, :2], task=args.task)
    solution = reverse_layout_dijkstra(primitives, goals, transplant_penalty=args.transplant_penalty)
    ordered = sorted(solution.costs.items())
    layouts = np.asarray([layout for layout, _ in ordered], dtype=np.int32).reshape(-1, 2, 3)
    costs = np.asarray([cost for _, cost in ordered], dtype=np.float64)
    goal_flag = np.asarray([layout in solution.goals for layout, _ in ordered], dtype=bool)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "layout_graph.npz", layouts=layouts, cost_steps=costs, is_goal=goal_flag)
    metadata = {
        "spec_version": "v1.9",
        "task": args.task,
        "dataset": str(args.cube_double_dataset.resolve()),
        "dataset_sha256": ctx["dataset_hash"],
        "primitives": str(args.primitives.resolve()),
        "primitive_count": len(primitives),
        "grid_m": 0.02,
        "clearance_m": 0.06,
        "transplant_penalty_steps": args.transplant_penalty,
        "goal_layout_count": len(goals),
        "generated_layout_node_count": len(solution.costs),
        "goal_reachable_layout_count": int(np.count_nonzero(np.isfinite(costs))),
        "layout_edge_evaluations": solution.evaluated_edges,
        "max_layout_nodes": 2_000_000,
        "goal_definition": "grid center within 4cm minus half cell diagonal; task5 cube1 stacked_on_0",
        "cost_definition": "reverse shortest path; primitive frames + transplant penalty 10.5",
    }
    (args.out / "layout_graph.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
