#!/usr/bin/env python3
"""Direct layout start costs, historical node-match comparison, and targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(ROOT / "third_party" / "qc"), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np
from graphcritic.bridges.cube_graph import (
    _graph_hash,
    _lift_node_costs,
    _robot_windows,
    _target_set,
    load_cube_context,
)
from graphcritic.bridges.layout_graph import GRID_M, support_states, xy_to_cell
from graphcritic.envs.ogbench_cube import split_observation
from graphcritic.io import save_targets
from v19_diagnostics import _start_matches
from v19_memory import RSSWatch


def _cell_lookup(vocab: np.ndarray, cell: tuple[int, int]) -> int | None:
    values = np.asarray(vocab, dtype=np.int32)
    xmin, ymin = int(values[:, 0].min()), int(values[:, 1].min())
    stride = int(values[:, 1].max()) - ymin + 1
    keys = (values[:, 0].astype(np.int64) - xmin) * stride + (values[:, 1].astype(np.int64) - ymin)
    query = (int(cell[0]) - xmin) * stride + (int(cell[1]) - ymin)
    pos = int(np.searchsorted(keys, query))
    if pos >= len(values) or int(keys[pos]) != query:
        return None
    return pos


def _start_layout_code(observation: np.ndarray, cells0: np.ndarray,
                       cells1: np.ndarray) -> tuple[int | None, list[list[int]]]:
    obs = np.asarray(observation, dtype=np.float32)
    robot, objects = split_observation(obs[None, :])
    layouts: list[list[int]] = []
    ids: list[int] = []
    supports = support_states(objects[0], contact=bool(obs[18] > 0.5), robot_xyz=robot[0, 12:15])
    for cube in (0, 1):
        cell = xy_to_cell(objects[0, cube, :2], GRID_M)
        vocab = cells0 if cube == 0 else cells1
        cell_id = _cell_lookup(vocab, cell)
        layouts.append([cell[0], cell[1], int(supports[cube])])
        if cell_id is None:
            ids.append(-1)
        else:
            ids.append(int(cell_id))
    if min(ids) < 0:
        return None, layouts
    code = (((ids[0] * 4 + int(supports[0])) * len(cells1) + ids[1]) * 4 + int(supports[1]))
    return int(code), layouts


def _direct_starts(task: int, episodes: int, layout_dir: Path,
                   rss_watch: RSSWatch | None = None) -> dict:
    import gymnasium
    import ogbench  # noqa: F401

    meta = json.loads((layout_dir / "layout_graph.json").read_text())
    with np.load(layout_dir / "layout_graph.npz", allow_pickle=False) as archive:
        state_indices = np.asarray(archive["state_indices"], dtype=np.int64)
        costs = np.asarray(archive["C_layout"], dtype=np.float64)
    cells0 = np.asarray(meta["cell_xy_0"], dtype=np.int32)
    cells1 = np.asarray(meta["cell_xy_1"], dtype=np.int32)
    env = gymnasium.make(f"cube-double-singletask-task{task}-v0")
    samples = []
    try:
        for seed in range(episodes):
            if rss_watch is not None:
                rss_watch.set_counts(state_count=seed, queue_size=0)
                rss_watch.check()
            obs, _ = env.reset(seed=seed)
            code, layout = _start_layout_code(np.asarray(obs), cells0, cells1)
            if code is None:
                samples.append({"seed": seed, "status": "out_of_vocabulary", "layout": layout})
                continue
            pos = int(np.searchsorted(state_indices, code))
            if pos >= len(state_indices) or int(state_indices[pos]) != code:
                samples.append({"seed": seed, "status": "unreachable", "layout": layout,
                                "layout_code": code})
                continue
            c_layout = float(costs[pos])
            if not np.isfinite(c_layout):
                samples.append({"seed": seed, "status": "unreachable", "layout": layout,
                                "layout_code": code})
                continue
            samples.append({"seed": seed, "status": "reachable", "layout": layout,
                            "layout_code": code, "C_layout_steps": c_layout,
                            "C_start_steps": c_layout + 10.5})
    finally:
        env.close()
    status = [row["status"] for row in samples]
    finite = np.asarray([row["C_start_steps"] for row in samples if row["status"] == "reachable"], dtype=np.float64)
    n_oov = sum(item == "out_of_vocabulary" for item in status)
    n_unreachable = sum(item == "unreachable" for item in status)
    return {
        "task": int(task), "episodes": int(episodes),
        "reachable": int(len(finite)), "reachable_rate": float(len(finite) / episodes),
        "unreachable": int(n_unreachable), "unreachable_rate": float(n_unreachable / episodes),
        "out_of_vocabulary": int(n_oov), "out_of_vocabulary_rate": float(n_oov / episodes),
        "unreachable_plus_oov_rate": float((n_unreachable + n_oov) / episodes),
        "C_start_steps": {key: float(np.quantile(finite, q)) if len(finite) else None
                          for key, q in (("p10", .1), ("p50", .5), ("p90", .9))},
        "samples": samples,
    }


def _quantile_summary(values: np.ndarray, gamma: float) -> dict:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    normalized = finite * (1.0 - gamma)
    return {
        "mean": float(np.mean(finite)) if len(finite) else None,
        "p50": float(np.quantile(finite, .5)) if len(finite) else None,
        "p90": float(np.quantile(finite, .9)) if len(finite) else None,
        "max": float(np.max(finite)) if len(finite) else None,
        "normalized_y_times_1_minus_gamma_p10_p50_p90": {
            key: float(np.quantile(normalized, q)) if len(normalized) else None
            for key, q in (("p10", .1), ("p50", .5), ("p90", .9))
        },
    }


def run(dataset: Path, graph_root: Path, layout_root: Path, old_graph_root: Path,
        checkpoint: Path, out: Path, *, episodes: int = 50,
        rss_watch: RSSWatch | None = None) -> dict:
    ctx = load_cube_context(dataset)
    checkpoint_meta = json.loads((checkpoint / "metadata.json").read_text())
    mean = np.asarray(checkpoint_meta["state_mean"], dtype=np.float32)
    std = np.asarray(checkpoint_meta["state_std"], dtype=np.float32)
    if mean.shape != (19,) or std.shape != (19,) or checkpoint_meta.get("input_part") != "robot":
        raise ValueError("v1.9c requires the fixed 19D robot-only d_theta checkpoint")
    windows = _robot_windows(ctx, mean, std)
    result: dict = {
        "spec_version": "v1.9c", "dataset": str(dataset.resolve()),
        "dtheta_checkpoint": str(checkpoint.resolve()), "tasks": {},
        "qc_td_success_step_p50_reference": {"1": 64.0, "2": 140.0},
    }
    for task in (1, 2):
        if rss_watch is not None:
            rss_watch.set_counts(state_count=task - 1, queue_size=0)
            rss_watch.check()
        direct = _direct_starts(task, episodes, layout_root / f"task{task}", rss_watch)
        old = _start_matches(ctx, task, old_graph_root / f"task{task}", windows,
                             mean, std, episodes, rss_watch)
        old_nodes = {int(row["node_state_id"]) for row in old["samples"] if "node_state_id" in row}
        old["distinct_matched_graph_nodes"] = len(old_nodes)
        old["C50_over_TD_success_p50"] = (
            old["C_steps"]["p50"] / (64.0 if task == 1 else 140.0)
            if old["C_steps"]["p50"] is not None else None
        )
        c50 = direct["C_start_steps"]["p50"]
        gammas = (0.99, 0.995, 0.999)
        ideal = float(np.exp(-1.0 / c50)) if c50 is not None and c50 > 0 else None
        selected_gamma = min(gammas, key=lambda value: abs(value - ideal)) if ideal is not None else 0.99
        direct["gamma_rule"] = {"C_start_p50": c50, "ideal_exp_minus_1_over_C": ideal,
                                "candidates": list(gammas), "selected": selected_gamma}
        direct["C_start_p50_over_TD_success_p50"] = (
            c50 / (64.0 if task == 1 else 140.0) if c50 is not None else None
        )
        direct["old_node_match_comparison"] = old

        graph_dir = graph_root / f"task{task}"
        graph_meta = json.loads((graph_dir / "graph.json").read_text())
        graph_result_path = graph_dir / "result.json"
        graph_result = json.loads(graph_result_path.read_text())
        with np.load(graph_dir / "graph.npz", allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        actual = _graph_hash({key: value for key, value in graph_meta.items() if key != "graph_hash"}, arrays)
        if actual != graph_meta.get("graph_hash"):
            raise ValueError(f"v1.9c task {task} graph hash mismatch")
        state_cost = _lift_node_costs(ctx, task, arrays["cost_steps"].astype(np.float64))
        target = _target_set(ctx, task, state_cost, graph_meta["graph_hash"], graph_meta["dataset_id"],
                             kind="discounted", h=5, gamma=float(selected_gamma))
        target_hash = save_targets(
            target, graph_dir / "targets.npz",
            target_provenance={"kind": "learned", "spec_version": "v1.9c",
                               "graph_hash": graph_meta["graph_hash"]},
        )
        target_values = target.y[target.loss_mask]
        direct["target"] = {
            "gamma": float(selected_gamma), "target_hash": target_hash,
            "valid_fraction": float(np.mean(target.valid)),
            "loss_mask_fraction": float(np.mean(target.loss_mask)),
            "capped_loss_mask_fraction": float(np.mean(target.source[target.loss_mask] == 2)),
            **_quantile_summary(target_values, float(selected_gamma)),
            "route_type_node_fractions": graph_result.get("route_type_node_fractions", {}),
            "route_type_node_counts": graph_result.get("route_type_node_counts", {}),
        }
        graph_result.update({
            "target_gamma": float(selected_gamma), "target_hash": target_hash,
            "target_valid_fraction": direct["target"]["valid_fraction"],
            "target_loss_mask_fraction": direct["target"]["loss_mask_fraction"],
            "target_capped_loss_mask_fraction": direct["target"]["capped_loss_mask_fraction"],
            "target_mean": direct["target"]["mean"], "target_p50": direct["target"]["p50"],
            "target_p90": direct["target"]["p90"], "target_max": direct["target"]["max"],
        })
        graph_result_path.write_text(json.dumps(graph_result, indent=2, sort_keys=True) + "\n")
        result["tasks"][str(task)] = direct

    gates = {}
    for task in (1, 2):
        row = result["tasks"][str(task)]
        gates[f"task{task}_unreachable_plus_oov_le_0.05"] = row["unreachable_plus_oov_rate"] <= 0.05
    c50 = result["tasks"]["1"]["C_start_steps"]["p50"]
    gates["task1_C_start_p50_over_TD_success_p50_le_3"] = c50 is not None and c50 / 64.0 <= 3.0
    result["G4_gates"] = gates
    result["G4_passed"] = bool(all(gates.values()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--layout-root", type=Path, required=True)
    parser.add_argument("--old-match-graph-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--report-only", action="store_true",
                        help="write failed G4 gates but exit successfully for report-only workflows")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with RSSWatch("S4c-direct-start-diagnostics", args.memory_cap_bytes,
                  args.out.with_name("memory_abort_g4.json"), interval_s=1.0) as watch:
        result = run(args.cube_double_dataset, args.graph_root, args.layout_root,
                     args.old_match_graph_root, args.checkpoint, args.out,
                     episodes=args.episodes, rss_watch=watch)
    print(json.dumps({"tasks": {key: {
        "reachable_rate": value["reachable_rate"],
        "unreachable_plus_oov_rate": value["unreachable_plus_oov_rate"],
        "C_start_steps": value["C_start_steps"],
        "old_match_rate": value["old_node_match_comparison"]["match_rate"],
        "gamma": value["gamma_rule"]["selected"],
    } for key, value in result["tasks"].items()}, "G4_gates": result["G4_gates"],
        "G4_passed": result["G4_passed"]}, sort_keys=True))
    return 0 if result["G4_passed"] or args.report_only else 2


if __name__ == "__main__":
    raise SystemExit(main())
