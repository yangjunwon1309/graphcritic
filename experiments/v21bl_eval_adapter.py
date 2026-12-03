#!/usr/bin/env python3
"""Task-independent rollout adapter for v2.1bl DQC-TD, QC, and FQL runs.

The module deliberately lives in the root repository. It loads Can/Square WO
subsets and full Transport MH data without changing any submodule source.
"""

from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import sys
from typing import Any

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

TASK_ENV = {
    "can": ("can", "mh", 400),
    "square": ("square", "mh", 400),
    "transport": ("transport", "mh", 800),
}


def _prefer_repo(name: str) -> None:
    """Put one fork first without importing its colliding top-level packages."""
    ordered = [ROOT / f"third_party/{name}", ROOT / "experiments", ROOT / "third_party/qc",
               ROOT / "third_party/dqc", ROOT / "third_party/fql"]
    seen = set()
    result = []
    for path in ordered:
        value = str(path)
        if value not in seen:
            result.append(value)
            seen.add(value)
    sys.path[:] = result + [path for path in sys.path if path not in seen]


def hdf5_path(task: str) -> Path:
    if task in ("can", "square"):
        return ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
    if task == "transport":
        return Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5"
    raise ValueError(task)


def flatten_hdf5(task: str, path: Path | None = None) -> dict[str, Any]:
    """Return ordered QC-style flat arrays and demo offsets from HDF5."""
    import h5py
    path = path or hdf5_path(task)
    # Keep this reader independent of the QC and DQC top-level packages. Both
    # forks expose packages named ``utils`` and ``envs``; importing either
    # fork's loader here would make a later switch to the other fork unsafe.
    keys = (
        ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
         "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos", "object")
        if task == "transport" else
        ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
    )
    observations, next_observations, actions, rewards, terminals, offsets = [], [], [], [], [], [0]
    with h5py.File(path, "r") as h5:
        names = sorted(h5["data"], key=lambda name: int(name.removeprefix("demo_")))
        for name in names:
            group = h5[f"data/{name}"]
            obs = np.concatenate([np.asarray(group[f"obs/{key}"]) for key in keys], axis=-1)
            next_obs = np.concatenate([np.asarray(group[f"next_obs/{key}"]) for key in keys], axis=-1)
            action = np.asarray(group["actions"])
            reward = np.asarray(group["rewards"], dtype=np.float32).reshape(-1)
            done = np.asarray(group["dones"], dtype=np.float32).reshape(-1)
            n = int(action.shape[0])
            if not (len(obs) == len(next_obs) == len(reward) == len(done) == n):
                raise ValueError(f"misaligned demo arrays: {name}")
            observations.append(obs.astype(np.float32, copy=False))
            next_observations.append(next_obs.astype(np.float32, copy=False))
            actions.append(action.astype(np.float32, copy=False))
            rewards.append(reward)
            terminals.append(done)
            offsets.append(offsets[-1] + n)
    obs = np.concatenate(observations, axis=0)
    next_obs = np.concatenate(next_observations, axis=0)
    action = np.concatenate(actions, axis=0)
    reward = np.concatenate(rewards, axis=0)
    terminal = np.concatenate(terminals, axis=0)
    return {
        "observations": obs,
        "next_observations": next_obs,
        "actions": action,
        "rewards": reward,
        "terminals": terminal,
        "masks": 1.0 - terminal,
        "demo_offsets": np.asarray(offsets, dtype=np.int64),
        "demo_names": names,
        "path": path,
    }


def run_directory(task: str, method: str) -> Path:
    root = ROOT / f"outputs/robomimic/{task}_mh/v21bl/{method}/runs/seed0"
    flag_files = sorted(root.rglob("flags.json"))
    if len(flag_files) != 1:
        raise FileNotFoundError(f"expected one run flags file under {root}, found {flag_files}")
    return flag_files[0].parent


class RolloutAdapter:
    """Normalize DQC and QC sampler APIs for the shared sequential evaluator."""

    def __init__(self, agent, method: str):
        self.agent = agent
        self.method = method
        self.decision_count = 0

    def sample_actions(self, observations, goals=None, seed=None, best_of_n_override=None):
        self.decision_count += 1
        if self.method == "dqc_td":
            count = 32 if best_of_n_override is None else int(best_of_n_override)
            actions, _, _, _ = self.agent.sample_actions_with_scores(
                observations=observations, goals=goals, seed=seed,
                best_of_n_override=count)
            return actions
        if self.method == "qc":
            return self.agent.sample_actions(observations=observations, rng=seed)
        if self.method == "fql":
            return self.agent.sample_actions(observations=observations, rng=seed)
        raise ValueError(self.method)


def restore_agent(task: str, method: str, step: int, *, run_dir_override: Path | None = None,
                  cache_dir_override: Path | None = None):
    """Restore one specified checkpoint, using its training run's config."""
    import flax
    from ml_collections import ConfigDict

    if method not in {"dqc_td", "qc", "fql"}:
        raise ValueError(method)
    run_dir = Path(run_dir_override) if run_dir_override is not None else run_directory(task, method)
    flags = json.loads((run_dir / "flags.json").read_text())
    data_path = hdf5_path(task)

    if method == "dqc_td":
        _prefer_repo("dqc")
        from agents import agents
        from utils.datasets import CSingleDataset, Dataset
        from utils.flax_utils import restore_agent as restore
        from utils.robomimic import load_robomimic_fields

        task_name, dataset_type, _ = TASK_ENV[task]
        fields, data = load_robomimic_fields(
            task_name, str(data_path), protocol="absorbing_goal", dataset_type=dataset_type,
            cache_dir=str(cache_dir_override or (ROOT / f"outputs/robomimic/{task}_mh/v21bl/data/cache")))
        config = ConfigDict(flags["agent"])
        config.critic_mode = flags["critic_mode"]
        config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
        dataset = Dataset.create(**fields)
        sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
        row = int(dataset.valid_idxs[0])
        batch = sampler.sample(1, idxs=np.asarray([row], dtype=np.int64))
        agent = agents[config["agent_name"]].create(0, batch, config)
        agent = restore(agent, str(run_dir), int(step))
        action_dim = int(data.actions.shape[-1])
        obs_dim = int(data.observations.shape[-1])
    else:
        _prefer_repo("qc")
        from agents.acfql import ACFQLAgent
        from utils.flax_utils import restore_agent as restore

        flat = flatten_hdf5(task, data_path)
        config = ConfigDict(flags["agent"])
        config["horizon_length"] = int(flags["horizon_length"])
        config["ob_dims"] = [int(flat["observations"].shape[-1])]
        config["action_dim"] = int(flat["actions"].shape[-1])
        config["encoder"] = None
        agent = ACFQLAgent.create(
            0, flat["observations"][0], flat["actions"][0], config)
        agent = restore(agent, str(run_dir), int(step))
        action_dim = int(flat["actions"].shape[-1])
        obs_dim = int(flat["observations"].shape[-1])

    adapter = RolloutAdapter(agent, method)
    return {
        "adapter": adapter,
        "agent": agent,
        "config": config,
        "flags": flags,
        "run_dir": run_dir,
        "data_path": data_path,
        "action_dim": action_dim,
        "observation_dim": obs_dim,
    }


def make_env(task: str):
    _prefer_repo("qc")
    from envs.robomimic_utils import make_env as make_qc_env

    name, dataset_type, horizon = TASK_ENV[task]
    env = make_qc_env(f"{name}-{dataset_type}-low_dim", seed=0)
    # The v2.1wb evaluation contract uses a 400-frame Can horizon; QC's
    # original helper caps Can at 300. Apply the requested horizon explicitly.
    env.max_episode_length = horizon
    observed_horizon = getattr(env, "max_episode_length", None)
    if observed_horizon != horizon:
        env.close()
        raise RuntimeError(f"{task}: env horizon={observed_horizon}, expected {horizon}")
    return env, horizon


def evaluate_checkpoint(task: str, method: str, step: int, *, seed_start: int,
                        episodes: int = 50) -> dict:
    evaluator_path = ROOT / "third_party/dqc/utils/evaluation.py"
    spec = importlib.util.spec_from_file_location("v21bl_dqc_evaluation", evaluator_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load sequential evaluator {evaluator_path}")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluate, flatten = evaluator.evaluate, evaluator.flatten

    # DQC owns a top-level ``utils`` package too. Restore it first so the
    # environment helper can then import QC's robomimic wrapper without
    # changing which restore/evaluation utilities are resolved.
    if method == "dqc_td":
        restored = restore_agent(task, method, step)
        env, horizon = make_env(task)
    else:
        env, horizon = make_env(task)
        restored = restore_agent(task, method, step)
    try:
        np.random.seed(0)
        metrics, trajectories, _ = evaluate(
            agent=restored["adapter"], agent_name="dqc" if method == "dqc_td" else "acfql",
            env=env, goal_conditioned=False, num_eval_episodes=int(episodes),
            num_video_episodes=0, action_dim=restored["action_dim"],
            action_chunk_eval_size=None, best_of_n_override=32 if method == "dqc_td" else None,
            reset_seed_start=int(seed_start), report_success_episode_length_p50=True)
    finally:
        env.close()
    success, lengths = [], []
    for trajectory in trajectories:
        info = trajectory["info"][-1] if trajectory.get("info") else {}
        success.append(float(flatten(info).get("success", 0.0)) > 0.0)
        lengths.append(len(trajectory["action"]))
    success = np.asarray(success, dtype=bool)
    lengths = np.asarray(lengths, dtype=np.int32)
    expected_seeds = list(range(seed_start, seed_start + episodes))
    if success.shape != (episodes,) or lengths.shape != (episodes,):
        raise RuntimeError("rollout did not return the requested number of episodes")
    return {
        "task": task, "method": method, "checkpoint_step": int(step),
        "episodes": int(episodes), "reset_seeds": [int(seed_start), int(seed_start + episodes - 1)],
        "episode_success": success.astype(int).tolist(), "episode_length": lengths.tolist(),
        "successes": int(success.sum()), "success_rate": float(success.mean()),
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
        "decision_count": int(restored["adapter"].decision_count),
        "action_dim": restored["action_dim"], "observation_dim": restored["observation_dim"],
        "horizon": horizon, "run_dir": str(restored["run_dir"]),
        "checkpoint": str(restored["run_dir"] / f"params_{step}.pkl"),
        "checkpoint_sha256": __import__("hashlib").sha256(
            (restored["run_dir"] / f"params_{step}.pkl").read_bytes()).hexdigest(),
    }
