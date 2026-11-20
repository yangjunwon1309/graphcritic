#!/usr/bin/env python3
"""Actor-only nested-prefix N=1 evaluation for v2.0p P3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DQC))

import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

from agents import agents
from utils.datasets import CSingleDataset, Dataset
from utils.flax_utils import restore_agent
from utils.robomimic import attach_bc_weights, attach_graph_targets, load_robomimic_fields, make_robomimic_env


def _actor_candidate(agent, observation: np.ndarray, episode: int, decision: int) -> np.ndarray:
    key = jax.random.PRNGKey(0)
    key = jax.random.fold_in(key, int(episode))
    key = jax.random.fold_in(key, int(decision))
    # Match the first proposal in the v2.0o nested 32-noise batch.
    noise = jax.random.normal(key, (32, agent.config["ac_action_dim"]))[:1]
    obs_batch = jnp.broadcast_to(
        jnp.asarray(observation, dtype=jnp.float32), (1, *observation.shape)
    )
    actions = jnp.clip(agent.compute_flow_actions(obs_batch, noise), -1.0, 1.0)
    return np.asarray(jax.device_get(actions[0]), dtype=np.float32)


def evaluate_n1(agent, env, action_dim: int, horizon: int, episodes: int = 50) -> dict:
    results = []
    for episode in range(episodes):
        observation, _ = env.reset(options={"seed": episode})
        queue: list[np.ndarray] = []
        decision = 0
        done = False
        length = 0
        info = {}
        while not done:
            if not queue:
                chunk = _actor_candidate(agent, observation, episode, decision)
                queue.extend(chunk.reshape(horizon, action_dim))
                decision += 1
            observation, _, terminated, truncated, info = env.step(
                np.clip(queue.pop(0), -1.0, 1.0)
            )
            done = bool(terminated or truncated)
            length += 1
        row = {
            "episode": episode,
            "reset_seed": episode,
            "success": bool(info.get("success", 0)),
            "length": int(length),
        }
        results.append(row)
        print(f"N=1 seed={episode:02d} success={int(row['success'])} length={length}", flush=True)
    successful_lengths = [row["length"] for row in results if row["success"]]
    return {
        "n": 1,
        "episodes": len(results),
        "successes": int(sum(row["success"] for row in results)),
        "success_rate": float(np.mean([row["success"] for row in results])),
        "success_episode_length_p50": float(np.percentile(successful_lengths, 50)) if successful_lengths else None,
        "episode_results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--task", choices=("square",), default="square")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    flags = json.loads((run_dir / "flags.json").read_text())
    if flags.get("task_mode") != "robomimic" or flags.get("env_name") != "square-mh-low_dim":
        raise ValueError("P3 run flags are not the Square robomimic DQC run")
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    fields, data = load_robomimic_fields("square", flags.get("robomimic_dataset_path"))
    if flags["critic_mode"] != "graph" or config["bc_weight_mode"] != "graph_adv":
        raise ValueError("P3 requires the existing v2.0o graph+AWR run")
    graph_target_path = Path(flags["graph_targets"])
    weight_path = Path(flags["bc_weights"])
    attach_graph_targets(fields, graph_target_path, data.dataset_id,
                         horizon=int(config["backup_horizon"]), gamma=float(config["discount"]))
    attach_bc_weights(fields, weight_path, data.dataset_id)
    dataset = Dataset.create(**fields)
    view = CSingleDataset(dataset, config)
    sample = view.sample(1, idxs=np.asarray([int(view.dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(0, sample, config)
    agent = restore_agent(agent, str(run_dir), args.checkpoint_step)
    env = make_robomimic_env("square", seed=0)
    result = evaluate_n1(
        agent, env, action_dim=int(data.actions.shape[-1]),
        horizon=int(config["policy_chunk_size"]), episodes=args.episodes,
    )
    result.update({
        "task": "square",
        "method": "DQC graph+AWR",
        "run_dir": str(run_dir),
        "checkpoint_step": int(args.checkpoint_step),
        "reset_seeds": list(range(args.episodes)),
        "selection": "single actor proposal; critic not evaluated; first proposal noise of nested 32 batch",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    close = getattr(env, "close", None)
    if callable(close):
        close()
    print(json.dumps({k: v for k, v in result.items() if k != "episode_results"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
