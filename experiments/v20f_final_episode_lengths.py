#!/usr/bin/env python3
"""Collect per-episode final-checkpoint success lengths for v2.0f Can."""

import argparse
import gc
import json
from pathlib import Path

import jax
import numpy as np
from ml_collections import ConfigDict

from agents import agents
from envs.env_utils import make_env_and_datasets
from evaluation import evaluate
from utils.flax_utils import restore_agent_with_file


def _evaluate_checkpoint(label, run_dir, *, seed=0, episodes=50):
    run_dir = Path(run_dir)
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    env, eval_env, train_dataset, _ = make_env_and_datasets(flags["env_name"])
    example = train_dataset.sample(())
    agent = agents[config["agent_name"]].create(
        seed,
        example["observations"],
        example["actions"],
        config,
    )
    agent = restore_agent_with_file(agent, run_dir / "params_300000.pkl")

    results = {}
    for mode, bc_only in (("policy", False), ("bc", True)):
        # The robomimic wrapper's reset uses NumPy's global RNG. Re-seeding
        # before each mode gives both actors the same reset sequence.
        np.random.seed(seed)
        _, trajectories, _ = evaluate(
            agent,
            eval_env,
            num_eval_episodes=episodes,
            action_dim=int(example["actions"].shape[-1]),
            bc_only=bc_only,
        )
        lengths = [len(traj["reward"]) for traj in trajectories]
        successes = [bool(traj["info"][-1].get("success", 0)) for traj in trajectories]
        success_lengths = [length for length, success in zip(lengths, successes) if success]
        results[mode] = {
            "episodes": episodes,
            "successes": int(sum(successes)),
            "success_rate": float(np.mean(successes)),
            "success_episode_length_p50": (
                float(np.percentile(success_lengths, 50)) if success_lengths else None
            ),
            "success_episode_lengths": success_lengths,
            "all_episode_lengths": lengths,
        }
        print(
            f"{label} {mode}: success={sum(successes)}/{episodes}, "
            f"success_length_p50={results[mode]['success_episode_length_p50']}",
            flush=True,
        )

    close = getattr(eval_env, "close", None)
    if callable(close):
        close()
    else:
        close = getattr(getattr(eval_env, "env", None), "close", None)
        if callable(close):
            close()
    del agent, env, eval_env, train_dataset, example
    gc.collect()
    jax.clear_caches()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--td-run", required=True)
    parser.add_argument("--graph-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "seed": args.seed,
        "evaluation_episodes": args.episodes,
        "checkpoint_step": 300000,
        "td": _evaluate_checkpoint("td", args.td_run, seed=args.seed, episodes=args.episodes),
        "graph": _evaluate_checkpoint("graph", args.graph_run, seed=args.seed, episodes=args.episodes),
    }
    output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
