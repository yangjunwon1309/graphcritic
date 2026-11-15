#!/usr/bin/env python3
"""Apply the predeclared linear state/primitive RSS extrapolation for v1.9."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from v19_memory import RSSWatch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--premeasure", type=Path, required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    abort_path = args.out.with_name("memory_abort_estimate.json")
    with RSSWatch("S2-premeasure-extrapolation", args.memory_cap_bytes, abort_path) as watch:
        sample = json.loads((args.premeasure / "layout_graph.json").read_text())
        state_n = int(sample["state_count"])
        full_state_n = int(sample["projected_full_state_count"])
        primitive_n = int(sample["primitive_count_used"])
        full_primitive_n = int(sample["primitive_count_full"])
        if min(state_n, primitive_n) <= 0:
            raise ValueError("premeasure state and primitive counts must be positive")
        baseline = int(sample["baseline_rss_bytes"])
        observed_peak = int(sample.get("search_max_rss_bytes", sample["max_rss_bytes"]))
        process_peak = int(sample["max_rss_bytes"])
        prepared_peak_overhead = max(0, process_peak - baseline)
        sample_state_bytes = 32 * state_n
        full_state_bytes = 32 * full_state_n
        bit_width = (max(int(sample["n_cell_0"]), int(sample["n_cell_1"])) + 7) // 8
        primitive_work_bytes = full_primitive_n * (24 + bit_width)
        path_extra_bytes = max(
            0, int(sample["primitive_path_points_full"]) - int(sample["primitive_path_points_used"])
        ) * 8
        effector_path_extra_bytes = max(
            0, int(sample.get("effector_path_points_full", 0)) - int(sample.get("effector_path_points_used", 0))
        ) * 8
        input_column_extra = max(0, full_primitive_n - primitive_n) * 14
        csr_bytes = (2 * max(int(sample["n_cell_0"]), int(sample["n_cell_1"])) * 4 + 1) * 8
        cell_tree_bytes = 128 * (int(sample["n_cell_0"]) + int(sample["n_cell_1"]))
        estimated = int(
            baseline + prepared_peak_overhead + full_state_bytes + primitive_work_bytes + path_extra_bytes
            + effector_path_extra_bytes + input_column_extra + csr_bytes + cell_tree_bytes
        )
        threshold = int(args.memory_cap_bytes * 0.70)
        result = {
            "stage": "S2-premeasure-extrapolation",
            "sample_state_count": state_n,
            "projected_full_state_count": full_state_n,
            "sample_primitive_count": primitive_n,
            "full_primitive_count": full_primitive_n,
            "sample_max_rss_bytes": observed_peak,
            "whole_process_max_rss_bytes": int(sample["max_rss_bytes"]),
            "sample_baseline_rss_bytes": baseline,
            "sample_preparation_peak_overhead_bytes": prepared_peak_overhead,
            "sample_state_memory_model_bytes": sample_state_bytes,
            "full_state_memory_model_bytes": full_state_bytes,
            "full_primitive_work_bytes": primitive_work_bytes,
            "additional_full_path_bytes": path_extra_bytes,
            "additional_full_effector_path_bytes": effector_path_extra_bytes,
            "additional_full_input_column_bytes": input_column_extra,
            "csr_offsets_bytes": csr_bytes,
            "cell_tree_bytes_estimate": cell_tree_bytes,
            "estimated_full_max_rss_bytes": estimated,
            "estimated_full_max_rss_gib": estimated / (1024 ** 3),
            "memory_cap_bytes": int(args.memory_cap_bytes),
            "stop_threshold_70pct_bytes": threshold,
            "gate_passed": bool(estimated <= threshold),
            "formula": "prepared_baseline + 32*full_state_count + full_primitive_count*(24+ceil(max_cell_vocab/8)) + 8*(full_cube_path_points-sample_cube_path_points) + 8*(full_ee_path_points-sample_ee_path_points) + 14*(full_primitives-sample_primitives) + CSR + cell_tree_estimate",
        }
        watch.set_counts(state_count=state_n, queue_size=0)
        watch.check()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True))
        return 0 if result["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
