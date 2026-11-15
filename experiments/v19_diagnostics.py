#!/usr/bin/env python3
"""v1.9 start-cost/G4 diagnostics and QC target finalization."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
QC_ROOT = ROOT / "third_party" / "qc"
for entry in (str(ROOT), str(QC_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np
from graphcritic.bridges.cube_graph import _graph_hash, _lift_node_costs, _robot_windows, _target_set, load_cube_context
from graphcritic.bridges.layout_graph import GRID_M, xy_to_cell
from graphcritic.io import save_targets
from graphcritic.envs.ogbench_cube import split_observation
from v19_memory import RSSWatch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _restore_and_eval_td(run_dir: Path, dataset: Path, episodes: int = 50,
                         rss_watch: RSSWatch | None = None) -> dict:
    import jax
    import jax.numpy as jnp
    import gymnasium
    import ogbench  # noqa: F401 — registers the environment
    from agents import agents
    from agents.acfql import get_config
    from envs.ogbench_utils import make_ogbench_env_and_datasets
    from utils.flax_utils import restore_agent_with_file

    flags = json.loads((run_dir / "flags.json").read_text())
    env_name = flags["env_name"]
    train_env, eval_env, train_data, _ = make_ogbench_env_and_datasets(
        env_name, dataset_path=str(dataset), compact_dataset=False
    )
    config = get_config()
    config.update(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    agent = agents[config["agent_name"]].create(
        int(flags["seed"]), jnp.asarray(train_data["observations"][0]),
        jnp.asarray(train_data["actions"][0]), config,
    )
    checkpoint = run_dir / "params_300000.pkl"
    agent = restore_agent_with_file(agent, checkpoint)
    rng = jax.random.PRNGKey(1801)
    action_dim = int(train_data["actions"].shape[-1])
    successful_steps = []
    details = []
    for seed in range(episodes):
        if rss_watch is not None:
            rss_watch.set_counts(state_count=seed, queue_size=0)
            rss_watch.check()
        observation, _ = eval_env.reset(seed=seed)
        queue: list[np.ndarray] = []
        steps = 0
        success_step = None
        done = False
        while not done:
            if not queue:
                rng, sample_rng = jax.random.split(rng)
                flat = np.asarray(agent.sample_actions(observations=jnp.asarray(observation), rng=sample_rng), dtype=np.float32).reshape(-1, action_dim)
                queue.extend(flat)
            observation, reward, terminated, truncated, _ = eval_env.step(np.clip(queue.pop(0), -1.0, 1.0))
            steps += 1
            if success_step is None and float(reward) >= -1e-8:
                success_step = steps
            done = bool(terminated or truncated)
        if success_step is not None:
            successful_steps.append(success_step)
        details.append({"seed": seed, "success_step": success_step, "episode_steps": steps})
    eval_env.close()
    train_env.close()
    values = np.asarray(successful_steps, dtype=np.float64)
    return {
        "run_dir": str(run_dir.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "episodes": episodes,
        "success_count": len(values),
        "success_step_p10_p50_p90": {
            key: float(np.quantile(values, q)) if len(values) else None
            for key, q in (("p10", .1), ("p50", .5), ("p90", .9))
        },
        "episodes_detail": details,
    }


def _start_matches(ctx: dict, task: int, graph_dir: Path, robot_windows: np.ndarray,
                   mean: np.ndarray, std: np.ndarray, episodes: int,
                   rss_watch: RSSWatch | None = None) -> dict:
    import gymnasium
    import ogbench  # noqa: F401
    graph_meta = json.loads((graph_dir / "graph.json").read_text())
    with np.load(graph_dir / "graph.npz", allow_pickle=False) as graph:
        arrays = {key: np.asarray(graph[key]) for key in graph.files}
    actual_hash = _graph_hash({key: value for key, value in graph_meta.items() if key != "graph_hash"}, arrays)
    if actual_hash != graph_meta.get("graph_hash"):
        raise ValueError(f"task {task} v1.9 graph hash mismatch")
    node_ids = arrays["node_state_ids"].astype(np.int64)
    costs = arrays["cost_steps"].astype(np.float64)
    # G4 follows v1.8c's two-stage match: first restrict by object state, then
    # select the nearest normalized robot window. In v1.9 the object state for
    # this diagnostic is the upper-layer pair of XY cells. Support/contact is
    # deliberately not folded into this cell key; it would turn this into an
    # exact full-layout match and reject reset states whose cells are present.
    node_objects = ctx["objects"][node_ids]
    node_cells = np.rint(node_objects[:, :, :2] / GRID_M).astype(np.int64)
    env = gymnasium.make(f"cube-double-singletask-task{task}-v0")
    samples = []
    try:
        for seed in range(episodes):
            if rss_watch is not None:
                rss_watch.set_counts(state_count=seed, queue_size=0)
                rss_watch.check()
            observation, _ = env.reset(seed=seed)
            obs = np.asarray(observation, dtype=np.float32)
            start_robot, objects = split_observation(obs[None, :])
            start_cells = np.asarray(
                [xy_to_cell(objects[0, cube, :2], GRID_M) for cube in range(2)],
                dtype=np.int64,
            )
            local_matches = np.flatnonzero(np.all(node_cells == start_cells[None, ...], axis=(1, 2)))
            if len(local_matches) == 0:
                samples.append({"seed": seed, "status": "unmatched",
                                "layout_cells": start_cells.tolist()})
                continue
            normalized = ((start_robot[0].astype(np.float64) - mean) / std).astype(np.float32)
            query = np.tile(normalized, 5)
            delta = robot_windows[node_ids[local_matches]].astype(np.float64) - query[None, :]
            nearest = int(np.argmin(np.einsum("ij,ij->i", delta, delta)))
            selected_local = int(local_matches[nearest])
            c = float(costs[selected_local])
            if not np.isfinite(c):
                samples.append({"seed": seed, "status": "unreachable",
                                "node_state_id": int(node_ids[selected_local]),
                                "layout_cells": start_cells.tolist()})
            else:
                samples.append({"seed": seed, "status": "matched_reachable", "node_state_id": int(node_ids[selected_local]),
                                "layout_cells": start_cells.tolist(), "C_steps": c,
                                "robot_window_euclidean": float(np.linalg.norm(delta[nearest]))})
    finally:
        env.close()
    statuses = [row["status"] for row in samples]
    matched = sum(value != "unmatched" for value in statuses)
    unreachable = sum(value == "unreachable" for value in statuses)
    finite = np.asarray([row["C_steps"] for row in samples if row["status"] == "matched_reachable"], dtype=np.float64)
    return {
        "graph_hash": graph_meta["graph_hash"], "b_star": int(graph_meta["b_max"]),
        "episodes": episodes, "matched": matched, "match_rate": matched / episodes,
        "unmatched": episodes - matched, "unreachable": unreachable,
        "unreachable_rate_all": unreachable / episodes,
        "unreachable_rate_matched": unreachable / matched if matched else None,
        "reachable_C_count": len(finite),
        "C_steps": {key: float(np.quantile(finite, q)) if len(finite) else None
                    for key, q in (("p10", .1), ("p50", .5), ("p90", .9))},
        "samples": samples,
    }


def run_starts(dataset: Path, graph_root: Path, checkpoint: Path, task1_td: Path,
               task2_td: Path, out: Path, episodes: int = 50,
               rss_watch: RSSWatch | None = None) -> dict:
    ctx = load_cube_context(dataset)
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    mean = np.asarray(metadata["state_mean"], dtype=np.float32)
    std = np.asarray(metadata["state_std"], dtype=np.float32)
    if mean.shape != (19,) or std.shape != (19,) or metadata.get("input_part") != "robot":
        raise ValueError("v1.9 requires the fixed 19D robot-only d_theta checkpoint")
    windows = _robot_windows(ctx, mean, std)
    task_result = {}
    td_result = {}
    for task, run in ((1, task1_td), (2, task2_td)):
        if rss_watch is not None:
            rss_watch.set_counts(state_count=task - 1, queue_size=0)
            rss_watch.check()
        task_result[str(task)] = _start_matches(
            ctx, task, graph_root / f"task{task}", windows, mean, std, episodes, rss_watch
        )
        td_result[str(task)] = _restore_and_eval_td(run, dataset, episodes, rss_watch)
    expected = (0.99, 0.995, 0.999)
    for task in (1, 2):
        c50 = task_result[str(task)]["C_steps"]["p50"]
        if c50 is None or c50 <= 0:
            chosen = None
        else:
            ideal = float(np.exp(-1.0 / c50))
            chosen = min(expected, key=lambda gamma: abs(gamma - ideal))
            task_result[str(task)]["gamma_rule"] = {"C_start_p50": c50, "ideal_exp_minus_1_over_C": ideal,
                                                      "candidates": list(expected), "selected": chosen}
    ratio1 = None
    ratios = {}
    for task in (1, 2):
        c50 = task_result[str(task)]["C_steps"]["p50"]
        td50 = td_result[str(task)]["success_step_p10_p50_p90"]["p50"]
        ratios[str(task)] = c50 / td50 if c50 is not None and td50 else None
    ratio1 = ratios["1"]
    gates = {
        "task1_match_rate": task_result["1"]["match_rate"] >= .9,
        "task2_match_rate": task_result["2"]["match_rate"] >= .9,
        "task1_unreachable_rate": task_result["1"]["unreachable_rate_all"] <= .05,
        "task2_unreachable_rate": task_result["2"]["unreachable_rate_all"] <= .05,
        "task1_C50_over_TD_success_p50_le_3": ratio1 is not None and ratio1 <= 3.0,
    }
    result = {
        "spec_version": "v1.9", "dataset": str(dataset.resolve()),
        "dtheta_checkpoint": str(checkpoint.resolve()), "dtheta_params_sha256": _sha256(checkpoint / "params.msgpack"),
        "tasks": task_result, "qc_td_success_steps": td_result,
        "C50_over_TD_success_p50": ratios,
        "task1_C50_over_TD_success_p50": ratio1,
        "G4_gates": gates, "G4_passed": all(gates.values()),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    for task in (1, 2):
        rule = task_result[str(task)].get("gamma_rule")
        gamma = float(rule["selected"]) if rule is not None else 0.99
        graph_dir = graph_root / f"task{task}"
        graph_meta = json.loads((graph_dir / "graph.json").read_text())
        with np.load(graph_dir / "graph.npz", allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        node_cost = arrays["cost_steps"].astype(np.float64)
        state_cost = _lift_node_costs(ctx, task, node_cost)
        target = _target_set(ctx, task, state_cost, graph_meta["graph_hash"], graph_meta["dataset_id"],
                             kind="discounted", h=5, gamma=gamma)
        target_hash = save_targets(target, graph_dir / "targets.npz",
                                   target_provenance={"kind": "learned", "spec_version": "v1.9",
                                                      "graph_hash": graph_meta["graph_hash"]})
        result_path = graph_dir / "result.json"
        graph_result = json.loads(result_path.read_text())
        target_stats = target.y[target.loss_mask]
        target_summary = {
            "gamma": gamma, "gamma_selected_by_start_cost_rule": rule is not None,
            "target_hash": target_hash, "valid_fraction": float(np.mean(target.valid)),
            "loss_mask_fraction": float(np.mean(target.loss_mask)),
            "capped_loss_mask_fraction": float(np.mean(target.source[target.loss_mask] == 2)),
            "mean": float(np.mean(target_stats)), "p50": float(np.quantile(target_stats, .5)),
            "p90": float(np.quantile(target_stats, .9)), "max": float(np.max(target_stats)),
        }
        graph_result.update({
            "target_gamma": gamma, "target_hash": target_hash,
            "target_valid_fraction": target_summary["valid_fraction"],
            "target_loss_mask_fraction": target_summary["loss_mask_fraction"],
            "target_capped_loss_mask_fraction": target_summary["capped_loss_mask_fraction"],
            "target_mean": target_summary["mean"], "target_p50": target_summary["p50"],
            "target_p90": target_summary["p90"], "target_max": target_summary["max"],
        })
        result_path.write_text(json.dumps(graph_result, indent=2, sort_keys=True) + "\n")
        task_result[str(task)]["target"] = target_summary
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task1-td-run", type=Path, required=True)
    parser.add_argument("--task2-td-run", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with RSSWatch("S4-G4-diagnostics", args.memory_cap_bytes,
                  args.out.with_name("memory_abort_g4.json")) as watch:
        result = run_starts(args.cube_double_dataset, args.graph_root, args.checkpoint,
                            args.task1_td_run, args.task2_td_run, args.out, args.episodes, watch)
    print(json.dumps({"tasks": {key: {
        "match_rate": value["match_rate"], "unreachable_rate_all": value["unreachable_rate_all"],
        "C_steps": value["C_steps"], "gamma": value.get("gamma_rule", {}).get("selected"),
    } for key, value in result["tasks"].items()}, "task1_C50_over_TD_success_p50": result["task1_C50_over_TD_success_p50"],
        "G4_gates": result["G4_gates"], "G4_passed": result["G4_passed"]}, sort_keys=True))
    return 0 if result["G4_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
