#!/usr/bin/env python3
"""Resolve a v1.8b node graph using an externally built v1.9e potential."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphcritic.bridges.cube_graph import build_cube_graph_with_layout_potential
from v19_memory import RSSWatch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--reference-graph", type=Path, required=True)
    parser.add_argument("--layout-potential", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=(1, 2), required=True)
    parser.add_argument("--gamma", type=float, required=True)
    parser.add_argument("--transplant-penalty", type=float, default=10.5)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.layout_potential.parent / "potential_diagnostics.json"
    potential_report = json.loads(report_path.read_text())
    if int(potential_report["task"]) != args.task:
        raise ValueError("potential task does not match requested graph task")
    with RSSWatch(f"v19e-combined-graph-task{args.task}", args.memory_cap_bytes,
                  args.out / "memory_abort.json", interval_s=1.0) as watch:
        result = build_cube_graph_with_layout_potential(
            args.cube_double_dataset, args.reference_graph, args.layout_potential,
            args.out, task=args.task, gamma=args.gamma,
            transplant_penalty=args.transplant_penalty,
        )
        result["layout_potential_summary"] = {
            key: potential_report.get(key) for key in (
                "stationary_graph_nodes", "stationary_nodes_with_finite_potential",
                "fallback_stationary_nodes", "fallback_fraction_all_stationary",
                "selected_dtheta_p50_p90", "potential_state_count_including_release_events",
                "release_event_potential_nodes",
            )
        }
        (args.out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        watch.set_counts(state_count=0, queue_size=0)
        watch.check()
    print(json.dumps({key: result.get(key) for key in (
        "task", "graph_hash", "graph_reachable_fraction", "target_valid_fraction",
        "target_loss_mask_fraction", "target_gamma", "route_type_node_counts",
        "layout_potential_summary",
    )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
