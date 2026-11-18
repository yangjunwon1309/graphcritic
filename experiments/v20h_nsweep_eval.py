#!/usr/bin/env python3
"""Evaluate a robomimic checkpoint with nested best-of-N action proposals."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party/qc"
for path in (ROOT, QC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import Dataset
from utils.flax_utils import restore_agent_with_file


N_VALUES = (1, 4, 8, 32)


def _q_scores(agent, observations, actions):
    """Mirror ACFQLAgent._actor_q(..., best_of_n=True) and expose both heads."""
    qs = agent.network.select("critic")(observations, actions=actions)
    mode = agent.config.get("critic_mode", "td")
    if mode == "graph":
        # QC's graph sampler maximizes negative worst-head softplus cost.
        qhat = -jnp.max(jax.nn.softplus(qs), axis=0)
    elif mode == "td":
        if agent.config["q_agg"] == "mean":
            qhat = jnp.mean(qs, axis=0)
        else:
            qhat = jnp.min(qs, axis=0)
    else:
        raise ValueError(f"unsupported critic mode for this sweep: {mode}")
    return qhat.reshape((-1,)), qs


def _candidate_batch(agent, observation, episode_idx: int, decision_idx: int, action_size: int, n: int,
                     proposal_count: int):
    """Create deterministic proposals; every N uses a prefix of this batch."""
    key = jax.random.PRNGKey(0)
    key = jax.random.fold_in(key, int(episode_idx))
    key = jax.random.fold_in(key, int(decision_idx))
    noises = jax.random.normal(key, (proposal_count, action_size))
    obs = jnp.asarray(observation, dtype=jnp.float32)
    # Keep the exact shared prefix, but avoid evaluating unused suffix
    # proposals when measuring smaller N values.
    noises = noises[:n]
    obs_batch = jnp.broadcast_to(obs, (n, *obs.shape))
    chunks = agent.compute_flow_actions(obs_batch, noises)
    chunks = jnp.clip(chunks, -1.0, 1.0)
    qhat, qs = _q_scores(agent, obs_batch, chunks)
    return np.asarray(jax.device_get(chunks)), np.asarray(jax.device_get(qhat)), np.asarray(jax.device_get(qs))


def _close_env(env) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()
        return
    close = getattr(getattr(env, "env", None), "close", None)
    if callable(close):
        close()


def _evaluate_n(agent, env, *, n: int, episodes: int, action_dim: int, horizon: int,
                proposal_count: int) -> dict:
    action_size = action_dim * horizon
    episode_rows = []
    all_ranges = []
    all_disagreements = []

    for episode_idx in range(episodes):
        observation, info = env.reset(options={"seed": episode_idx})
        done = False
        length = 0
        decision_idx = 0
        action_queue: list[np.ndarray] = []
        decision_ranges = []
        decision_disagreements = []

        while not done:
            if not action_queue:
                chunks, scores, qs = _candidate_batch(
                    agent, observation, episode_idx, decision_idx, action_size, n, proposal_count
                )
                candidate_scores = scores[:n]
                selected_local = int(np.argmax(candidate_scores))
                selected = chunks[selected_local]
                selected_heads = qs[:, selected_local]
                decision_ranges.append(float(np.max(candidate_scores) - np.min(candidate_scores)))
                if len(selected_heads) >= 2:
                    decision_disagreements.append(float(abs(selected_heads[0] - selected_heads[1])))
                else:
                    decision_disagreements.append(0.0)
                action_chunk = selected.reshape(horizon, action_dim)
                action_queue.extend(action_chunk)
                decision_idx += 1

            action = np.clip(action_queue.pop(0), -1.0, 1.0)
            observation, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            length += 1

        success = bool(info.get("success", 0))
        row = {
            "episode": episode_idx,
            "reset_seed": episode_idx,
            "success": success,
            "length": length,
            "decision_count": len(decision_ranges),
            "qhat_range_mean": float(np.mean(decision_ranges)) if decision_ranges else None,
            "qhat_range_p50": float(np.percentile(decision_ranges, 50)) if decision_ranges else None,
            "ensemble_disagreement_mean": float(np.mean(decision_disagreements)) if decision_disagreements else None,
            "ensemble_disagreement_p50": float(np.percentile(decision_disagreements, 50)) if decision_disagreements else None,
        }
        episode_rows.append(row)
        all_ranges.extend(decision_ranges)
        all_disagreements.extend(decision_disagreements)
        print(
            f"N={n} episode={episode_idx:02d} success={int(success)} length={length} "
            f"decisions={row['decision_count']}",
            flush=True,
        )

    successes = [row["success"] for row in episode_rows]
    success_lengths = [row["length"] for row in episode_rows if row["success"]]
    return {
        "n": n,
        "episodes": len(episode_rows),
        "successes": int(sum(successes)),
        "success_rate": float(np.mean(successes)),
        "success_episode_length_p50": float(np.percentile(success_lengths, 50)) if success_lengths else None,
        "success_episode_lengths": success_lengths,
        "all_episode_lengths": [row["length"] for row in episode_rows],
        "episode_results": episode_rows,
        "decision_diagnostics": {
            "decision_count": len(all_ranges),
            "qhat_range_mean": float(np.mean(all_ranges)) if all_ranges else None,
            "qhat_range_p50": float(np.percentile(all_ranges, 50)) if all_ranges else None,
            "ensemble_disagreement_mean": float(np.mean(all_disagreements)) if all_disagreements else None,
            "ensemble_disagreement_p50": float(np.percentile(all_disagreements, 50)) if all_disagreements else None,
            "episode_mean_qhat_range_mean": float(np.mean([r["qhat_range_mean"] for r in episode_rows])) if episode_rows else None,
            "episode_mean_qhat_range_p50": float(np.percentile([r["qhat_range_mean"] for r in episode_rows], 50)) if episode_rows else None,
            "episode_mean_disagreement_mean": float(np.mean([r["ensemble_disagreement_mean"] for r in episode_rows])) if episode_rows else None,
            "episode_mean_disagreement_p50": float(np.percentile([r["ensemble_disagreement_mean"] for r in episode_rows], 50)) if episode_rows else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--run-label", required=True, choices=("td", "graph"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--candidate-counts", nargs="+", type=int, default=list(N_VALUES))
    args = parser.parse_args()
    if not args.candidate_counts or any(n not in N_VALUES for n in args.candidate_counts):
        raise ValueError(f"candidate counts must be selected from {N_VALUES}")
    candidate_counts = tuple(dict.fromkeys(args.candidate_counts))

    run_dir = args.run_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    if config.get("actor_type") != "best-of-n" or not config.get("action_chunking"):
        raise ValueError("the sweep requires a chunked best-of-n checkpoint")
    proposal_count = int(config.get("actor_num_samples", 0))
    if proposal_count < max(candidate_counts):
        raise ValueError("checkpoint proposal count is smaller than the requested candidate count")
    if args.run_label == "graph" and config.get("critic_mode") != "graph":
        raise ValueError("graph label does not match checkpoint critic_mode")
    if args.run_label == "td" and config.get("critic_mode", "td") != "td":
        raise ValueError("TD label does not match checkpoint critic_mode")

    v20m = flags.get("robomimic_absolute_actions") is not None
    env, eval_env, train_dataset, _ = make_env_and_datasets(
        flags["env_name"], robomimic_input_type=("absolute" if v20m else None)
    )
    if v20m:
        import hashlib
        from envs.robomimic_utils import _check_dataset_exists
        from envs.v20m_utils import (
            AbsoluteActionHistoryWrapper,
            load_action_override,
            load_observation_override,
        )

        metadata_path = Path(flags["robomimic_action_metadata"])
        dataset_path = Path(_check_dataset_exists(flags["env_name"]))
        file_digest = hashlib.sha256()
        with dataset_path.open("rb") as dataset_file:
            for block in iter(lambda: dataset_file.read(1024 * 1024), b""):
                file_digest.update(block)
        dataset_id = f"robomimic:{flags['env_name']}:{file_digest.hexdigest()}"
        override, metadata = load_action_override(
            flags["robomimic_absolute_actions"], metadata_path,
            train_dataset["observations"], dataset_id,
        )
        fields = dict(train_dataset)
        fields["actions"] = override
        canonicalize_relative_pose = bool(flags.get("robomimic_canonicalize_relative_pose", False))
        observation_paths = (
            flags.get("robomimic_observations"),
            flags.get("robomimic_next_observations"),
            flags.get("robomimic_observation_metadata"),
        )
        if canonicalize_relative_pose != all(path is not None for path in observation_paths):
            raise ValueError("checkpoint pose-reconstruction flag and observation overrides disagree")
        if canonicalize_relative_pose:
            observations, next_observations, _ = load_observation_override(
                *observation_paths, train_dataset["observations"],
                train_dataset["next_observations"], dataset_id,
            )
            fields["observations"] = observations
            fields["next_observations"] = next_observations
        train_dataset = Dataset.create(**fields)
        history = bool(flags.get("robomimic_two_frame_history", False))
        train_dataset.two_frame_history = history
        env = AbsoluteActionHistoryWrapper(
            env, metadata, two_frame_history=history,
            canonicalize_relative_pose=canonicalize_relative_pose,
        )
        eval_env = AbsoluteActionHistoryWrapper(
            eval_env, metadata, two_frame_history=history,
            canonicalize_relative_pose=canonicalize_relative_pose,
        )
    example = train_dataset.sample(())
    agent = agents[config["agent_name"]].create(
        args.seed,
        example["observations"],
        example["actions"],
        config,
    )
    agent = restore_agent_with_file(agent, checkpoint)
    action_dim = int(example["actions"].shape[-1])
    results = {
        "schema_version": "robomimic_v20h_nested_nsweep_v1",
        "task": flags["env_name"],
        "run_label": args.run_label,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "checkpoint_step": args.checkpoint_step,
        "evaluation_seed": args.seed,
        "reset_seeds": list(range(args.episodes)),
        "candidate_counts": list(candidate_counts),
        "candidate_sampling": f"one deterministic {proposal_count}-noise batch per episode and decision; each N uses its prefix",
        "score_rule": (
            "argmax(-max(softplus(Q_ensemble), axis=0))" if args.run_label == "graph"
            else ("argmax(mean(Q_ensemble, axis=0))" if config["q_agg"] == "mean" else "argmax(min(Q_ensemble, axis=0))")
        ),
        "diagnostic_definition": {
            "qhat_range": "max minus min of the exact sampler selection score over the first N candidates",
            "ensemble_disagreement": "absolute difference between the first two raw critic head outputs for the selected candidate",
        },
        "by_n": {},
    }
    for n in candidate_counts:
        results["by_n"][str(n)] = _evaluate_n(
            agent,
            eval_env,
            n=n,
            episodes=args.episodes,
            action_dim=action_dim,
            horizon=int(flags["horizon_length"]),
            proposal_count=proposal_count,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    temp.replace(args.output)
    _close_env(env)
    _close_env(eval_env)
    del agent, env, eval_env, train_dataset, example
    gc.collect()
    jax.clear_caches()


if __name__ == "__main__":
    main()
