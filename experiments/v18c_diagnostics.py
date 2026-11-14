#!/usr/bin/env python3
"""Diagnostics and target-only artifact generation for Graph Critic v1.8c.

No command in this file trains a model.  The ``eval`` mode restores an existing
QC checkpoint and steps only the requested evaluation environment episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QC_ROOT = ROOT / "third_party" / "qc"
for entry in (str(ROOT), str(QC_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def diagnose_starts(dataset: Path, graph_root: Path, checkpoint: Path, out: Path, n_episodes: int) -> dict:
    import gymnasium

    from graphcritic.bridges.cube_graph import _robot_windows, load_cube_context
    from graphcritic.bridges.object_state import cube_object_threshold_match
    from graphcritic.envs.ogbench_cube import split_observation

    metadata = json.loads((checkpoint / "metadata.json").read_text())
    mean = np.asarray(metadata["state_mean"], dtype=np.float32)
    std = np.asarray(metadata["state_std"], dtype=np.float32)
    if metadata.get("input_part") != "robot" or mean.shape != (19,) or std.shape != (19,):
        raise ValueError("v1.8c start matching requires the fixed 19D robot-only d_theta checkpoint")
    ctx = load_cube_context(dataset)
    task_results = {}
    for task in (1, 4):
        graph_dir = graph_root / f"task{task}"
        graph_meta = json.loads((graph_dir / "graph.json").read_text())
        with np.load(graph_dir / "graph.npz", allow_pickle=False) as graph:
            graph_arrays = {key: np.array(graph[key], copy=True) for key in graph.files}
        from graphcritic.bridges.cube_graph import _graph_hash

        stored_graph_hash = graph_meta.get("graph_hash")
        computed_graph_hash = _graph_hash({k: v for k, v in graph_meta.items() if k != "graph_hash"}, graph_arrays)
        if stored_graph_hash != computed_graph_hash:
            raise ValueError(f"task {task} graph hash mismatch: {stored_graph_hash} != {computed_graph_hash}")
        node_ids = graph_arrays["node_state_ids"].astype(np.int64)
        if not np.array_equal(node_ids, ctx["graph_node_state_ids"]):
            raise ValueError(f"task {task} graph node IDs do not match dataset state table")
        node_objects = ctx["objects"][node_ids]
        node_contact = ctx["states"][node_ids, 18] > 0.5
        node_robot_windows = _robot_windows(ctx, mean, std)[node_ids]
        node_cost = graph_arrays["cost_steps"].astype(np.float64)
        # The dataset alias contains ``play``; Gym's singletask environment ID
        # omits the dataset type in the same way as QC's OGBench loader.
        env_name = f"cube-double-singletask-task{task}-v0"
        env = gymnasium.make(env_name)
        samples = []
        for seed in range(n_episodes):
            observation, _ = env.reset(seed=seed)
            obs = np.asarray(observation, dtype=np.float32)
            start_robot, start_objects = split_observation(obs[None, :])
            start_contact = bool(obs[18] > 0.5)
            position_delta = node_objects[:, :, :3] - start_objects[0, :, :3]
            d_xy = np.max(np.linalg.norm(position_delta[:, :, :2], axis=-1), axis=1)
            d_z = np.max(np.abs(position_delta[:, :, 2]), axis=1)
            position_candidates = np.flatnonzero(
                (d_xy <= 0.04) & (d_z <= 0.01) & (node_contact == start_contact)
            )
            if not len(position_candidates):
                samples.append({"seed": seed, "status": "unmatched"})
                continue
            rotational_match = np.asarray(cube_object_threshold_match(
                node_objects[position_candidates],
                start_objects[0],
                delta_xy=0.04,
                delta_z=0.01,
                delta_rot=np.deg2rad(15.0),
                contact=node_contact[position_candidates],
                contact_prime=start_contact,
            ), dtype=bool)
            matching = position_candidates[rotational_match]
            if not len(matching):
                samples.append({"seed": seed, "status": "unmatched"})
                continue
            normalized = ((start_robot[0].astype(np.float64) - mean) / std).astype(np.float32)
            start_window = np.tile(normalized, 5)
            delta = node_robot_windows[matching].astype(np.float64) - start_window[None, :]
            nearest_position = int(np.argmin(np.einsum("ij,ij->i", delta, delta)))
            local = int(matching[nearest_position])
            cost = float(node_cost[local])
            if not np.isfinite(cost):
                samples.append({"seed": seed, "status": "unreachable", "node_state_id": int(node_ids[local])})
            else:
                samples.append({
                    "seed": seed,
                    "status": "matched_reachable",
                    "node_state_id": int(node_ids[local]),
                    "C_steps": cost,
                    "robot_window_euclidean": float(np.linalg.norm(delta[nearest_position])),
                })
        env.close()
        statuses = [sample["status"] for sample in samples]
        reachable_costs = np.asarray([sample["C_steps"] for sample in samples if sample["status"] == "matched_reachable"], dtype=np.float64)
        matched_count = sum(status != "unmatched" for status in statuses)
        unreachable_count = sum(status == "unreachable" for status in statuses)
        task_results[str(task)] = {
            "graph_hash": stored_graph_hash,
            "b_star": int(graph_meta["b_max"]),
            "episodes": n_episodes,
            "object_match_count": int(matched_count),
            "object_match_rate": float(matched_count / n_episodes),
            "unmatched_count": int(n_episodes - matched_count),
            "unreachable_count": int(unreachable_count),
            "unreachable_rate_all": float(unreachable_count / n_episodes),
            "unreachable_rate_given_match": float(unreachable_count / matched_count) if matched_count else None,
            "reachable_C_steps": {
                "n": int(len(reachable_costs)),
                "p10": float(np.quantile(reachable_costs, 0.10)) if len(reachable_costs) else None,
                "p50": float(np.quantile(reachable_costs, 0.50)) if len(reachable_costs) else None,
                "p90": float(np.quantile(reachable_costs, 0.90)) if len(reachable_costs) else None,
            },
            "samples": samples,
        }
    result = {
        "diagnostic": "v1.8c_D1_start_state_cost",
        "dataset": str(dataset.resolve()),
        "dataset_sha256": _sha256(dataset),
        "dtheta_checkpoint": str(checkpoint.resolve()),
        "dtheta_params_sha256": _sha256(checkpoint / "params.msgpack"),
        "match": {"delta_xy_m": 0.04, "delta_z_m": 0.01, "delta_rot_deg": 15.0, "contact_match": "obs[18] > 0.5"},
        "start_window": "normalized start robot observation repeated five times",
        "nearest_feature_metric": "Euclidean distance in flattened normalized 5x19 robot window",
        "tasks": task_results,
    }
    _write_json(out, result)
    return result


def evaluate_checkpoint(run_dir: Path, dataset: Path, out: Path, n_episodes: int = 50) -> dict:
    import jax
    import jax.numpy as jnp
    import ml_collections
    import gymnasium

    from agents import agents
    from agents.acfql import get_config
    from envs.ogbench_utils import make_ogbench_env_and_datasets
    from utils.flax_utils import restore_agent_with_file

    flags = json.loads((run_dir / "flags.json").read_text())
    env_name = flags["env_name"]
    horizon = int(flags["horizon_length"])
    if flags.get("sparse") is not False:
        raise ValueError("v1.8c reward audit expects the original QC run with sparse=false")
    train_env, eval_env, train_data, _ = make_ogbench_env_and_datasets(
        env_name, dataset_path=str(dataset), compact_dataset=False
    )
    config = get_config()
    config.update(flags["agent"])
    config["horizon_length"] = horizon
    agent = agents[config["agent_name"]].create(
        int(flags["seed"]),
        jnp.asarray(train_data["observations"][0]),
        jnp.asarray(train_data["actions"][0]),
        config,
    )
    checkpoint = run_dir / "params_300000.pkl"
    agent = restore_agent_with_file(agent, checkpoint)
    rng = jax.random.PRNGKey(1801)
    action_dim = int(train_data["actions"].shape[-1])
    episode_rows = []
    for seed in range(n_episodes):
        observation, _ = eval_env.reset(seed=seed)
        action_queue: list[np.ndarray] = []
        step = 0
        success_step = None
        final_reward = None
        done = False
        while not done:
            if not action_queue:
                rng, sample_rng = jax.random.split(rng)
                flat_actions = np.asarray(agent.sample_actions(
                    observations=jnp.asarray(observation), rng=sample_rng
                ), dtype=np.float32).reshape(-1, action_dim)
                action_queue.extend(flat_actions)
            action = action_queue.pop(0)
            observation, reward, terminated, truncated, info = eval_env.step(np.clip(action, -1.0, 1.0))
            step += 1
            final_reward = float(reward)
            # CubeEnv task reward is successes.sum() - num_cubes. Thus zero
            # is the first step at which both cubes satisfy the task goal.
            if success_step is None and final_reward >= -1e-8:
                success_step = step
            done = bool(terminated or truncated)
        episode_rows.append({
            "seed": seed,
            "success": success_step is not None,
            "success_step": success_step,
            "episode_steps": step,
            "final_reward": final_reward,
        })
    eval_env.close()
    train_env.close()
    successful = np.asarray([row["success_step"] for row in episode_rows if row["success"]], dtype=np.float64)
    task_str = env_name.split("task")[-1].split("-")[0]
    result = {
        "diagnostic": "v1.8c_D2_qc_td_success_steps",
        "task": int(task_str),
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "episodes": n_episodes,
        "success_count": int(len(successful)),
        "success_rate": float(len(successful) / n_episodes),
        "success_step_p10_p50_p90": {
            "p10": float(np.quantile(successful, 0.10)) if len(successful) else None,
            "p50": float(np.quantile(successful, 0.50)) if len(successful) else None,
            "p90": float(np.quantile(successful, 0.90)) if len(successful) else None,
        },
        "reward": {
            "qc_sparse_flag": False,
            "dataset_reward_relabel": "cube successes.sum() - 2; sparse conversion skipped",
            "environment_reward": "CubeEnv.compute_reward: successes.sum() - len(successes), giving partial rewards -2/-1/0",
            "success_step_rule": "first environment step with reward >= 0 (both cubes in target tolerance)",
        },
        "episodes_detail": episode_rows,
    }
    _write_json(out, result)
    return result


def build_target_from_graph(dataset: Path, graph_dir: Path, out_dir: Path, gamma: float) -> dict:
    from graphcritic.bridges.cube_graph import _graph_hash, _lift_node_costs, _target_set, load_cube_context
    from graphcritic.io import load_targets, save_targets

    ctx = load_cube_context(dataset)
    graph_meta = json.loads((graph_dir / "graph.json").read_text())
    with np.load(graph_dir / "graph.npz", allow_pickle=False) as archive:
        graph_arrays = {key: np.array(archive[key], copy=True) for key in archive.files}
    graph_hash = graph_meta.get("graph_hash")
    computed_graph_hash = _graph_hash({k: v for k, v in graph_meta.items() if k != "graph_hash"}, graph_arrays)
    if graph_hash != computed_graph_hash:
        raise ValueError("existing graph hash does not match its stored arrays")
    if graph_meta.get("dataset_hash") != ctx["dataset_hash"]:
        raise ValueError("existing graph is from a different dataset archive")
    if not np.array_equal(graph_arrays["node_state_ids"], ctx["graph_node_state_ids"]):
        raise ValueError("existing graph node rows do not match the input dataset")
    state_cost = _lift_node_costs(ctx, 1, graph_arrays["cost_steps"].astype(np.float64))
    dataset_id = str(graph_meta["dataset_id"])
    existing = load_targets(
        graph_dir / "targets.npz", expected_dataset_id=dataset_id, require_loss_mask=True
    )
    if existing.graph_hash != graph_hash or existing.h != 5 or existing.kind != "discounted":
        raise ValueError("v18b reference target does not match the existing graph, h=5, and discounted kind")
    reconstructed_reference = _target_set(
        ctx, 1, state_cost, graph_hash, dataset_id, kind="discounted", h=5, gamma=0.99
    )
    reference_max_abs_difference = float(np.max(np.abs(existing.y - reconstructed_reference.y)))
    if not (np.allclose(existing.y, reconstructed_reference.y, atol=1e-5, rtol=0)
            and np.array_equal(existing.valid, reconstructed_reference.valid)
            and np.array_equal(existing.source, reconstructed_reference.source)
            and np.array_equal(existing.loss_mask, reconstructed_reference.loss_mask)):
        raise ValueError("reconstructed gamma=.99 target differs beyond stored graph float32 precision")
    target = _target_set(ctx, 1, state_cost, graph_hash, dataset_id, kind="discounted", h=5, gamma=gamma)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_hash = save_targets(
        target, out_dir / "targets.npz",
        target_provenance={"kind": "learned", "spec_version": "v1.8b", "graph_hash": graph_hash},
    )
    loaded = load_targets(out_dir / "targets.npz", expected_dataset_id=dataset_id, require_loss_mask=True)
    values = loaded.y[loaded.loss_mask]
    normalized = values * (1.0 - gamma)
    reference_values = existing.y[existing.loss_mask].astype(np.float64)
    reference_normalized = reference_values * (1.0 - float(existing.discount_gamma))
    result = {
        "target": str((out_dir / "targets.npz").resolve()),
        "target_hash": target_hash,
        "kind": "discounted",
        "h": 5,
        "gamma": float(gamma),
        "graph_hash": graph_hash,
        "graph_hash_recomputed_matches": True,
        "dataset_id": dataset_id,
        "reference_gamma_099_reconstructed_within_float32_precision": True,
        "reference_gamma_099_max_abs_y_difference": reference_max_abs_difference,
        "reference_gamma_099": {
            "gamma": float(existing.discount_gamma),
            "y_loss_mask_stats": {
                "mean": float(np.mean(reference_values)), "p50": float(np.quantile(reference_values, .5)),
                "p90": float(np.quantile(reference_values, .9)), "max": float(np.max(reference_values)),
            },
            "normalized_y_times_1_minus_gamma_loss_mask_quantiles": {
                "p10": float(np.quantile(reference_normalized, .1)),
                "p50": float(np.quantile(reference_normalized, .5)),
                "p90": float(np.quantile(reference_normalized, .9)),
            },
            "capped_loss_mask_fraction": float(np.mean(existing.source[existing.loss_mask] == 2)),
        },
        "valid_fraction": float(np.mean(loaded.valid)),
        "loss_mask_fraction": float(np.mean(loaded.loss_mask)),
        "capped_loss_mask_fraction": float(np.mean(loaded.source[loaded.loss_mask] == 2)),
        "y_loss_mask_stats": {
            "mean": float(np.mean(values)), "p50": float(np.quantile(values, .5)),
            "p90": float(np.quantile(values, .9)), "max": float(np.max(values)),
        },
        "normalized_y_times_1_minus_gamma_loss_mask_quantiles": {
            "p10": float(np.quantile(normalized, .1)), "p50": float(np.quantile(normalized, .5)),
            "p90": float(np.quantile(normalized, .9)),
        },
    }
    _write_json(out_dir / "result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("starts", "eval", "target"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--gamma", type=float, default=0.999)
    args = parser.parse_args()
    if args.mode == "starts":
        if args.graph_root is None or args.checkpoint is None:
            parser.error("starts mode requires --graph-root and --checkpoint")
        result = diagnose_starts(args.dataset, args.graph_root, args.checkpoint, args.out, args.episodes)
    elif args.mode == "eval":
        if args.run_dir is None:
            parser.error("eval mode requires --run-dir")
        result = evaluate_checkpoint(args.run_dir, args.dataset, args.out, args.episodes)
    else:
        if args.graph_root is None:
            parser.error("target mode requires --graph-root (the task1 graph directory)")
        result = build_target_from_graph(args.dataset, args.graph_root, args.out, args.gamma)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
