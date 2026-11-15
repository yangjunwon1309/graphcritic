#!/usr/bin/env python3
"""Measure v1.9e layout-cost variation and pre-contact approach trends."""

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
from scipy.stats import spearmanr

from graphcritic.bridges.cube_graph import _graph_hash, load_cube_context
from experiments.build_v19_graph import _node_stationary_mask
from experiments.v19e_potential import _layout_rows
from v19_memory import RSSWatch


def _summarize(graph_dir: Path, dataset: Path, task: int, watch: RSSWatch) -> dict:
    ctx = load_cube_context(dataset)
    meta = json.loads((graph_dir / "graph.json").read_text())
    with np.load(graph_dir / "graph.npz", allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    actual_hash = _graph_hash({k: v for k, v in meta.items() if k != "graph_hash"}, arrays)
    if actual_hash != meta.get("graph_hash"):
        raise ValueError(f"task {task} graph hash mismatch")
    node_ids = np.asarray(arrays["node_state_ids"], dtype=np.int64)
    node_cost = np.asarray(arrays["cost_steps"], dtype=np.float64)
    if not np.array_equal(node_ids, ctx["graph_node_state_ids"]):
        raise ValueError(f"task {task} graph node table differs from the dataset")
    stationary = _node_stationary_mask(ctx, node_ids)
    layouts = _layout_rows(ctx["objects"][node_ids], ctx["robot"][node_ids])

    use = np.flatnonzero(stationary)
    grouped_layouts, inverse = np.unique(layouts[use].reshape(len(use), 6), axis=0, return_inverse=True)
    group_counts = np.bincount(inverse, minlength=len(grouped_layouts))
    all_groups = group_counts >= 2
    finite_group_stds: list[float] = []
    group_order = np.argsort(inverse, kind="stable")
    group_offsets = np.r_[0, np.cumsum(group_counts, dtype=np.int64)]
    for group in np.flatnonzero(all_groups):
        members = use[group_order[group_offsets[group]:group_offsets[group + 1]]]
        values = node_cost[members]
        values = values[np.isfinite(values)]
        if len(values) >= 2:
            finite_group_stds.append(float(np.std(values, dtype=np.float64)))
        if (group & 2047) == 0:
            watch.set_counts(state_count=int(group), queue_size=0)
            watch.check()
    stds = np.asarray(finite_group_stds, dtype=np.float64)

    # Chunk-boundary stationary nodes are paired with the next rising edge of
    # the grasp/contact signal in the same episode.
    trans = ctx["transitions"]
    ep_starts = np.r_[0, np.flatnonzero(trans.episode_id[1:] != trans.episode_id[:-1]) + 1]
    ep_ends = np.r_[ep_starts[1:], trans.n_rows]
    contact_onsets: dict[int, np.ndarray] = {}
    for episode, (lo, hi) in enumerate(zip(ep_starts, ep_ends, strict=True)):
        contact = np.asarray(ctx["states"][int(lo):int(hi), 18] > 0.5, dtype=bool)
        onset = np.flatnonzero(contact[1:] & ~contact[:-1]) + 1
        if len(contact) and contact[0]:
            onset = np.r_[0, onset]
        contact_onsets[episode] = onset.astype(np.int64)
    boundary = np.asarray(ctx["boundary"], dtype=bool)[node_ids]
    approach_mask = stationary & boundary
    remaining: list[int] = []
    approach_cost: list[float] = []
    approach_episode = ctx["state_episode"][node_ids]
    node_time = ctx["state_time"][node_ids]
    for row in np.flatnonzero(approach_mask):
        onsets = contact_onsets[int(approach_episode[row])]
        pos = int(np.searchsorted(onsets, node_time[row], side="right"))
        if pos >= len(onsets):
            continue
        delta = int(onsets[pos] - node_time[row])
        if 0 < delta <= 40 and np.isfinite(node_cost[row]):
            remaining.append(delta)
            approach_cost.append(float(node_cost[row]))
    rem = np.asarray(remaining, dtype=np.float64)
    cvals = np.asarray(approach_cost, dtype=np.float64)
    rho = float(spearmanr(rem, cvals).statistic) if len(rem) >= 2 else None
    bins = []
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 41)):
        mask = (rem >= lo) & (rem < hi)
        bins.append({
            "remaining_frames_bin": f"{lo}-{min(hi, 40)}",
            "count": int(np.count_nonzero(mask)),
            "C_mean": float(np.mean(cvals[mask])) if np.any(mask) else None,
        })
    return {
        "task": int(task), "graph_hash": actual_hash,
        "stationary_node_count": int(len(use)),
        "layout_group_count": int(len(grouped_layouts)),
        "groups_with_at_least_2_nodes": int(np.count_nonzero(all_groups)),
        "groups_with_at_least_2_finite_C": int(len(stds)),
        "within_layout_C_std_p50_p90": [
            float(np.quantile(stds, .5)) if len(stds) else None,
            float(np.quantile(stds, .9)) if len(stds) else None,
        ],
        "within_layout_C_std_lt_1_fraction": float(np.mean(stds < 1.0)) if len(stds) else None,
        "approach_node_count": int(len(rem)),
        "remaining_frames_vs_C_spearman": rho,
        "approach_bins": bins,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=(1, 2), required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"spec_version": "v1.9e", "graph_root": str(args.graph_root.resolve()), "tasks": {}}
    with RSSWatch("v19e-D5-diagnostics", args.memory_cap_bytes,
                  args.out.with_name("memory_abort_d5.json"), interval_s=1.0) as watch:
        watch.set_counts(state_count=0, queue_size=0)
        result["tasks"][str(args.task)] = _summarize(
            args.graph_root / f"task{args.task}", args.cube_double_dataset, args.task, watch
        )
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({task: {
        "groups_ge2": value["groups_with_at_least_2_nodes"],
        "std_p50_p90": value["within_layout_C_std_p50_p90"],
        "std_lt1": value["within_layout_C_std_lt_1_fraction"],
        "approach_spearman": value["remaining_frames_vs_C_spearman"],
        "approach_bins": value["approach_bins"],
    } for task, value in result["tasks"].items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
