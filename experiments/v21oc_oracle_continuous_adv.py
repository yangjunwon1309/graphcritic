#!/usr/bin/env python3
"""v2.1oc reset-oracle diagnosis and continuous graph-advantage evaluation.

The evaluation protocol, row-advantage formula, and support search are adapted
from ``git show v2.1er:experiments/v21er_critic_cross.py``. Cross-pair code is
not included. Environment workers construct the robosuite adapter without
loading robomimic's torch-backed file and observation utilities.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]
OUT = ROOT / "outputs/robomimic/square_mh/v21oc"
DATA = ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"
GRAPH = ROOT / "outputs/robomimic/square_mh/v21b/graph"
SEARCH_META = ROOT / "outputs/robomimic/v21e/selection_ood_diag/subset_memmap/square/metadata.json"
RUN = ROOT / "outputs/robomimic/square_mh/v21s2/wo50/runs/GRAPH/seed2/dqc/v21s2-wo50-graph-seed2/sd00220261203_112316"
HORIZON = 400
TAU = 6.2074664116
N = 32
M = 8
SEEDS = tuple(range(1000, 1050))
ACTOR_SHA = {
    100_000: "1d6e88ed6be82b20ebabad8f6c15ac8e33f1af082aea8770d99ff45d195be1d1",
    200_000: "5ee2dc91f0b932560b6fa2e9ee84679037caf84a2116b6a768411b539322929e",
    300_000: "a0f2373085d35c683bf4fe7064b9ff4fba2ddae6df2e2c229f4985e2b37ed6d7",
}
EXPECTED = {
    "dataset": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
    "cost_steps": "f5a9b9ebae77be817cd798911048eeeb83c250f052793bce93d6ae457d6ce9e5",
    "graph_targets": "0c91a4657e95cc21bb5fa160f64d7aaf49f2ef64735245c5146acf0e17179fde",
    "weights": "e5af0d641bf02432441b0ed24dd4e33b11945a76d91ea69bd3b3fc95a84dec99",
    "search_meta": "d83572d0a3572532f1a94aa7f72db061aec45cd6f7764eab0adc2b45f5bdb5c0",
}


def _json_write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _jsonl_append(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _jsonl_read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _tree_sha256(tree) -> str:
    import jax
    import numpy as np
    h = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        arr = np.ascontiguousarray(np.asarray(leaf))
        h.update(arr.dtype.str.encode() + b"\0")
        h.update(json.dumps(list(arr.shape), separators=(",", ":")).encode() + b"\0")
        h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def _local_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.exists():
        return p
    for old in ("/home/url/graphcritic", "/home/yjw/graphcritic"):
        try:
            candidate = ROOT / p.relative_to(old)
        except ValueError:
            continue
        if candidate.exists():
            return candidate
    raise FileNotFoundError(p)


def _single_run() -> Path:
    matches = sorted((ROOT / "outputs/robomimic/square_mh/v21s2/wo50/runs/GRAPH/seed2").rglob("flags.json"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one source GRAPH flags.json, got {len(matches)}")
    return matches[0].parent


def _load_fields():
    from utils.robomimic import attach_bc_weights, attach_graph_targets, load_robomimic_fields
    cache = OUT / "cache/robomimic"
    fields, data = load_robomimic_fields("square", str(DATA), protocol="absorbing_goal",
                                         dataset_type="mh", cache_dir=str(cache))
    attach_graph_targets(fields, GRAPH / "graph_targets.npz", data.dataset_id, horizon=5, gamma=0.995)
    attach_bc_weights(fields, GRAPH / "gsr_retrieval_weights.npy", data.dataset_id)
    return fields, data


def _load_flags():
    return json.loads((_single_run() / "flags.json").read_text())


def _make_template(flags: dict, fields: dict):
    import numpy as np
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = flags["agent"].get("bc_weight_mode", "none")
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(0, sample, config)
    return {"template": agent, "config": config, "dataset": dataset, "sampler": sampler}


def _restore(template, step: int):
    from utils.flax_utils import restore_agent
    return restore_agent(template, str(_single_run()), int(step))


def _restore_eval_agent(template, critic_template, step: int):
    import flax
    import jax
    actor = _restore(template, step)
    critic = _restore(critic_template, 300_000)
    actor_params = flax.core.unfreeze(actor.network.params)
    critic_params = flax.core.unfreeze(critic.network.params)
    raw = critic_params["modules_action_critic"]
    actor_params["modules_action_critic"] = raw
    actor_params["modules_target_action_critic"] = raw
    digest = _tree_sha256(raw)
    if isinstance(actor.network.params, flax.core.FrozenDict):
        actor_params = flax.core.freeze(actor_params)
    actor = actor.replace(network=actor.network.replace(params=jax.device_put(actor_params)),
                          ema_actor_params=jax.device_put(actor.ema_actor_params))
    jax.block_until_ready(actor.ema_actor_params)
    return actor, digest


def _advantages_by_row(offsets, costs):
    import numpy as np
    n = len(costs)
    ends = np.empty(n, dtype=np.int64)
    for start, stop in zip(offsets[:-1], offsets[1:]):
        ends[int(start):int(stop)] = int(stop) - 1
    row = np.arange(n, dtype=np.int64)
    end = np.minimum(row + 5, ends)
    c = np.asarray(costs, dtype=np.float64)
    return c - ((end - row).astype(np.float64) + c[end]), end


def _support_context(offsets):
    import numpy as np
    from scipy.spatial import cKDTree
    import v21_1f_graph_select as base
    metadata = json.loads(SEARCH_META.read_text())
    paths = {k: _local_path(v) for k, v in metadata["files"].items()}
    observations = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    chunks = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    mean = np.asarray(metadata["observation_mean"], dtype=np.float64)
    std = np.asarray(metadata["observation_std"], dtype=np.float64)
    z = (np.asarray(observations, dtype=np.float64) - mean) / std
    tree = cKDTree(z, compact_nodes=True, balanced_tree=True)
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    advantages, _ = _advantages_by_row(offsets, costs)
    return {"metadata": metadata, "paths": paths, "observations": observations,
            "chunks": chunks, "action_std": np.asarray(metadata["action_chunk_std_35d"], dtype=np.float64),
            "tree": tree, "z": z, "advantages": advantages, "tau": TAU, "base": base}


def _flatten_obs(value):
    import numpy as np
    if isinstance(value, dict):
        return np.concatenate([np.asarray(value[k], dtype=np.float32).reshape(-1)
                               for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")])
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _douchi(v):
    import numpy as np
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    u = np.sort(x)[::-1]
    cssv = np.cumsum(u) - 1.0
    idx = np.arange(1, len(x) + 1)
    valid = u - cssv / idx > 0
    rho = int(np.nonzero(valid)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(x - theta, 0.0)


def _douchi_rows(v):
    import numpy as np
    x = np.asarray(v, dtype=np.float64)
    u = np.sort(x, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    idx = np.arange(1, x.shape[1] + 1, dtype=np.float64)[None, :]
    valid = u - cssv / idx > 0.0
    rho = np.maximum(valid.sum(axis=1) - 1, 0)
    theta = cssv[np.arange(len(x)), rho] / (rho + 1.0)
    return np.maximum(x - theta[:, None], 0.0)


def _project_candidates(candidates, references, scales, advantages):
    """Project rows of 5-step proposals onto the 16-row simplex."""
    import numpy as np
    x = np.asarray(candidates, dtype=np.float64) / np.asarray(scales, dtype=np.float64)[None, :]
    c = np.asarray(references, dtype=np.float64) / np.asarray(scales, dtype=np.float64)[None, :]
    if x.ndim != 2 or c.ndim != 2 or x.shape[1] != c.shape[1]:
        raise ValueError(f"projection shapes candidates={x.shape} references={c.shape}")
    gram = c @ c.T
    eig = np.linalg.eigvalsh(gram)
    lipschitz = max(float(eig[-1]), 1e-30)
    cross = x @ c.T
    lambdas = np.full((len(x), len(c)), 1.0 / len(c), dtype=np.float64)
    objectives = np.empty(len(x), dtype=np.float64)
    relative = np.zeros(len(x), dtype=np.float64)
    for _ in range(500):
        grad = lambdas @ gram - cross
        nxt = _douchi_rows(lambdas - grad / lipschitz)
        residual = x - nxt @ c
        objective = 0.5 * np.einsum("ij,ij->i", residual, residual)
        relative = np.abs(objective - objectives) / np.maximum(np.abs(objectives), 1e-30) if _ else np.full(len(x), np.inf)
        objectives = objective
        lambdas = nxt
    residual = np.linalg.norm(x - lambdas @ c, axis=1)
    adv = np.asarray(advantages, dtype=np.float64)
    continuous = lambdas @ adv
    return lambdas, continuous, residual, relative, lipschitz


def _select(vprime, support, nearest_adv, continuous_adv, proposals, previous,
            *, continuous: bool):
    import numpy as np
    vp = np.asarray(vprime, dtype=np.float64)
    u = np.asarray(support, dtype=np.float64)
    adv = np.asarray(continuous_adv if continuous else nearest_adv, dtype=np.float64)
    top = np.argsort(-vp, kind="stable")[:M]
    eligible = [int(i) for i in top if u[i] <= TAU]
    if not eligible:
        return int(top[int(np.argmax(vp[top]))]), "a", 0
    best = max(float(adv[i]) for i in eligible)
    tied = [i for i in eligible if abs(float(adv[i]) - best) < 1e-6]
    if len(tied) == 1:
        return tied[0], "b", len(tied)
    if previous is None:
        return int(tied[int(np.argmax(vp[tied]))]), "d", len(tied)
    weights = np.power(0.5, np.arange(11, dtype=np.float64))
    prior = np.asarray(previous[35:112], dtype=np.float64).reshape(11, 7)
    losses = {}
    for i in tied:
        cand = np.asarray(proposals[i, :77], dtype=np.float64).reshape(11, 7)
        losses[i] = float(np.sum(weights[:, None] * (cand - prior) ** 2))
    return min(tied, key=lambda i: (losses[i], i)), "c", len(tied)


def _candidate_record(actor_info, observation, seed, decision, eval_id, support, previous, *,
                      continuous=False, project=True):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.special import expit
    actor = actor_info["agent"]
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
    started = time.perf_counter()
    _, prefixes, scores, _, proposals = actor.sample_actions_with_scores_and_proposals(
        jnp.asarray(observation, dtype=jnp.float32), goals=None, seed=key, best_of_n_override=N)
    prefixes = np.asarray(jax.device_get(prefixes), dtype=np.float32).reshape(N, 35)
    scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(N)
    proposals = np.asarray(jax.device_get(proposals), dtype=np.float32).reshape(N, 112)
    query = np.asarray(observation, dtype=np.float32).reshape(1, 23).astype(np.float64)
    zq = (query - np.asarray(support["metadata"]["observation_mean"], dtype=np.float64)) / np.asarray(
        support["metadata"]["observation_std"], dtype=np.float64)
    _, rows = support["tree"].query(zq, k=16, workers=1)
    rows = np.asarray(rows, dtype=np.int64).reshape(16)
    u, nearest = support["base"]._candidate_support(
        query.reshape(-1), proposals, metadata=support["metadata"], chunks_mm=support["chunks"],
        action_std=support["action_std"], tree=support["tree"])
    u = np.asarray(u, dtype=np.float64)
    nearest = np.asarray(nearest, dtype=np.int64)
    nearest_adv = support["advantages"][nearest].astype(np.float64)
    if project:
        refs = np.asarray(support["chunks"][rows], dtype=np.float64)
        lambdas, continuous_adv, residual, relative, lipschitz = _project_candidates(
            proposals[:, :35], refs, support["action_std"], support["advantages"][rows])
    else:
        lambdas = np.full((N, 16), np.nan, dtype=np.float32)
        continuous_adv = nearest_adv.copy()
        residual = np.full(N, np.nan, dtype=np.float32)
        relative = np.full(N, np.nan, dtype=np.float32)
        lipschitz = float("nan")
    vprime = expit(scores.astype(np.float64)) - np.maximum(0.0, u - TAU)
    chosen, stage, ties = _select(vprime, u, nearest_adv, continuous_adv, proposals, previous,
                                  continuous=continuous)
    argmax = int(np.argmax(vprime))
    detail = {
        "eval_id": str(eval_id), "seed": int(seed), "decision": int(decision),
        "selected_index": int(chosen), "stage": stage, "argmax_vprime_index": argmax,
        "selected_A_nearest": float(nearest_adv[chosen]), "selected_A_tilde": float(continuous_adv[chosen]),
        "b_tie_count": int(ties if stage != "a" else 0), "selected_projection_residual": float(residual[chosen]),
        "selected_u": float(u[chosen]), "negative_A_reference_rows": int(np.count_nonzero(
            support["advantages"][rows] < 0.0)), "selected_score": float(scores[chosen]),
        "selected_u_percentile": float(np.mean(u <= u[chosen]) * 100.0),
        "scores": scores.astype(np.float32), "vprime": vprime.astype(np.float64),
        "u": u.astype(np.float32), "nearest_rows": nearest.astype(np.int64),
        "nearest_A": nearest_adv.astype(np.float32), "continuous_A": continuous_adv.astype(np.float32),
        "lambdas": lambdas.astype(np.float32), "projection_residual": residual.astype(np.float32),
        "projection_relative_change": relative.astype(np.float32), "projection_lipschitz": float(lipschitz),
        "proposals": proposals.astype(np.float32), "prefixes": prefixes.astype(np.float32),
        "support_rows": rows,
    }
    return np.clip(prefixes[chosen], -1.0, 1.0), time.perf_counter() - started, detail


def _raw_env(env):
    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if callable(getattr(current, "get_state", None)) and callable(getattr(current, "reset_to", None)):
            return current
        current = getattr(current, "env", None)
    raise RuntimeError(f"could not locate robomimic get_state/reset_to below {type(env).__name__}")


def _sim_state(env):
    import numpy as np
    state = _raw_env(env).get_state()["states"]
    return np.asarray(state, dtype=np.float64).copy()


def _reset_saved_state(env, state, frame: int):
    raw = _raw_env(env)
    raw.reset_to({"states": state})
    # RobomimicLowdimWrapper maintains episode time separately from the wrapped env.
    env.t = int(frame)
    env.episode_length = int(frame)
    return env.get_observation()


def _compact_detail(detail: dict) -> dict:
    return {key: detail[key] for key in (
        "eval_id", "seed", "decision", "selected_index", "stage", "argmax_vprime_index",
        "selected_A_nearest", "selected_A_tilde", "b_tie_count", "selected_projection_residual",
        "selected_u", "negative_A_reference_rows", "selected_score", "selected_u_percentile")}


class _LightRobomimicWrapper:
    """Robomimic v1.5 low-dimensional adapter without importing torch-backed utilities."""
    obs_keys = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object-state")

    def __init__(self, raw_env):
        import numpy as np
        from gymnasium.spaces import Box
        self.env = raw_env
        self.max_episode_length = 400
        self.t = 0
        self.env_step = 0
        self.episode_return = 0.0
        self.episode_length = 0
        self.n_episodes = 0
        action_dim = int(raw_env.action_spec[0].shape[0])
        self.action_space = Box(low=np.full(action_dim, -1.0),
                                high=np.full(action_dim, 1.0), dtype=np.float64)

    def seed(self, seed=None):
        import numpy as np
        if seed is not None:
            np.random.seed(int(seed))
        else:
            np.random.seed()

    def get_observation(self):
        import numpy as np
        raw = self.env._get_observations(force_update=True)
        return np.concatenate([np.asarray(raw[key]) for key in self.obs_keys], axis=0)

    def reset(self, options=None, **kwargs):
        self.t = 0
        self.episode_return = 0.0
        self.episode_length = 0
        self.n_episodes += 1
        seed = (options or {}).get("seed")
        if seed is not None:
            self.seed(seed)
        self.env.reset()
        return self.get_observation(), {}

    def step(self, action):
        import numpy as np
        observation, reward, done, info = self.env.step(np.asarray(action, dtype=np.float64))
        flat = np.concatenate([np.asarray(observation[key]) for key in self.obs_keys], axis=0)
        self.t += 1
        self.env_step += 1
        self.episode_return += float(reward)
        self.episode_length += 1
        info = dict(info)
        if float(reward) > 0.0:
            done = True
            info["success"] = 1
        else:
            info["success"] = 0
        if done:
            return flat, reward, True, False, info
        if self.t >= self.max_episode_length:
            return flat, reward, False, True, info
        return flat, reward, False, False, info

    def get_state(self):
        import numpy as np
        return {"states": np.asarray(self.env.sim.get_state().flatten()).copy()}

    def reset_to(self, state):
        self.env.sim.set_state_from_flattened(state["states"])
        self.env.sim.forward()
        return self.get_observation()

    def close(self):
        return self.env.close()


def _make_light_env():
    import h5py
    import json
    import robosuite
    data_path = Path(os.environ.get("V21GF_CAN_DATA_PATH", str(DATA)))
    with h5py.File(data_path, "r") as source:
        metadata = json.loads(source["data"].attrs["env_args"])
    kwargs = dict(metadata["env_kwargs"])
    kwargs["has_renderer"] = False
    kwargs["has_offscreen_renderer"] = False
    kwargs["use_camera_obs"] = False
    raw = robosuite.make(metadata["env_name"], **kwargs)
    return _LightRobomimicWrapper(raw)


def _worker_main(worker_id, task_queue, messages, reply_queue):
    """Environment process: imports numpy/robomimic only; no torch/JAX imports."""
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    import numpy as np
    env = None
    try:
        env = _make_light_env()
        messages.put(("ready", worker_id, {"horizon": int(env.max_episode_length),
                                           "action_dim": int(env.action_space.shape[0]),
                                           "observation_dim": int(_flatten_obs(env.get_observation()).size),
                                           "torch_loaded": "torch" in sys.modules,
                                           "jax_loaded": "jax" in sys.modules}))
        counter = 0
        while True:
            task = task_queue.get()
            if task is None:
                break
            try:
                decisions = []
                frames = 0
                done = success = False
                info = {}
                if task["kind"] == "eval":
                    seed = int(task["seed"])
                    observation, _ = env.reset(options={"seed": seed})
                    last_executed_action = None
                    capture_trajectory = task.get("capture_trajectory", False)
                    if capture_trajectory:
                        observations, executed_actions = [np.asarray(observation).copy()], []
                    while not done and frames < HORIZON:
                        req = (worker_id, counter)
                        counter += 1
                        state = _sim_state(env) if task.get("capture_candidates") else None
                        if task.get("raw_observation"):
                            flat = np.asarray(observation, dtype=np.float64).copy()
                        else:
                            flat = _flatten_obs(observation)
                        previous = observations[-2] if capture_trajectory and frames else None
                        request_message = ("action_request", worker_id, req, task["eval_id"], seed,
                                           len(decisions), frames, flat,
                                           previous if capture_trajectory else state)
                        if task.get("include_last_action"):
                            request_message += (last_executed_action,)
                        messages.put(request_message)
                        reply = reply_queue.get(timeout=180.0)
                        if reply[0] != req or reply[1] != "ok":
                            raise RuntimeError(f"actor reply mismatch/error: {reply[1:]}")
                        actions = np.asarray(reply[2], dtype=np.float32).reshape(5, 7)
                        detail = reply[3]
                        if task.get("capture_candidates"):
                            detail["sim_state"] = state
                            detail["observation"] = flat.copy()
                            detail["env_t"] = int(frames)
                            decisions.append(detail)
                        else:
                            decisions.append(detail)
                        executed_gripper_commands = []
                        for action in np.clip(actions, -1.0, 1.0):
                            if done or frames >= HORIZON:
                                break
                            observation, reward, terminated, truncated, info = env.step(action)
                            executed_gripper_commands.append(float(action[6]))
                            last_executed_action = np.asarray(action, dtype=np.float32).copy()
                            if capture_trajectory:
                                observations.append(np.asarray(observation).copy())
                                executed_actions.append(action.copy())
                            frames += 1
                            success = bool(success or float(reward) > 0.0 or float(info.get("success", 0.0)) > 0.0)
                            done = bool(terminated or truncated)
                        signs = np.sign(np.asarray(executed_gripper_commands, dtype=np.float64))
                        decisions[-1]["chunk_gripper_sign_changed"] = bool(np.any(signs[1:] != signs[:-1]))
                    result = {**task, "success": bool(success), "length": int(frames),
                              "decision_count": len(decisions), "last_info_success": float(info.get("success", 0.0)),
                              "decisions": decisions, "worker_id": int(worker_id)}
                    if capture_trajectory:
                        result["observations"] = np.asarray(observations)
                        result["executed_actions"] = np.asarray(executed_actions)
                elif task["kind"] == "oracle":
                    observation = _reset_saved_state(env, np.asarray(task["sim_state"], dtype=np.float64), int(task["t"]))
                    forced = np.asarray(task["first_actions"], dtype=np.float32).reshape(5, 7)
                    for action in np.clip(forced, -1.0, 1.0):
                        if done or frames >= HORIZON:
                            break
                        observation, reward, terminated, truncated, info = env.step(action)
                        frames += 1
                        success = bool(success or float(reward) > 0.0 or float(info.get("success", 0.0)) > 0.0)
                        done = bool(terminated or truncated)
                    while not done and int(task["t"]) + frames < HORIZON:
                        req = (worker_id, counter)
                        counter += 1
                        decision = int(task["decision_index"]) + 1 + max(0, (frames - 5) // 5)
                        messages.put(("action_request", worker_id, req, task["eval_id"], int(task["continuation_seed"]),
                                      decision, int(task["t"]) + frames, _flatten_obs(observation), None))
                        reply = reply_queue.get(timeout=180.0)
                        if reply[0] != req or reply[1] != "ok":
                            raise RuntimeError(f"oracle actor reply mismatch/error: {reply[1:]}")
                        actions = np.asarray(reply[2], dtype=np.float32).reshape(5, 7)
                        for action in np.clip(actions, -1.0, 1.0):
                            if done or int(task["t"]) + frames >= HORIZON:
                                break
                            observation, reward, terminated, truncated, info = env.step(action)
                            frames += 1
                            success = bool(success or float(reward) > 0.0 or float(info.get("success", 0.0)) > 0.0)
                            done = bool(terminated or truncated)
                    result = {**{k: v for k, v in task.items() if k not in ("sim_state", "first_actions", "initial_previous")},
                              "success": bool(success), "additional_length": int(frames),
                              "success_step": int(task["t"]) + int(frames) if success else None,
                              "worker_id": int(worker_id)}
                elif task["kind"] == "linearity":
                    observation = _reset_saved_state(env, np.asarray(task["sim_state"], dtype=np.float64), int(task["t"]))
                    start = _flatten_obs(observation).astype(np.float64)
                    actions = np.asarray(task["actions"], dtype=np.float32).reshape(5, 7)
                    for action in np.clip(actions, -1.0, 1.0):
                        observation, _, terminated, truncated, info = env.step(action)
                        frames += 1
                    end = _flatten_obs(observation).astype(np.float64)
                    result = {**{k: v for k, v in task.items() if k not in ("sim_state", "actions")},
                              "start_observation": start.tolist(), "end_observation": end.tolist(),
                              "object_delta_m": float(np.linalg.norm(end[9:12] - start[9:12])),
                              "worker_id": int(worker_id)}
                elif task["kind"] == "reset":
                    observation = _reset_saved_state(env, np.asarray(task["sim_state"], dtype=np.float64), int(task["t"]))
                    result = {**{k: v for k, v in task.items() if k != "sim_state"},
                              "reset_observation": _flatten_obs(observation).astype(np.float64).tolist(),
                              "worker_id": int(worker_id)}
                else:
                    raise ValueError(f"unknown worker task kind {task['kind']}")
                messages.put(("task_done", worker_id, result))
            except BaseException as exc:
                messages.put(("task_error", worker_id, {"task": {k: v for k, v in task.items()
                                    if k not in ("sim_state", "first_actions", "actions")},
                                    "error_type": type(exc).__name__, "error": str(exc),
                                    "traceback": traceback.format_exc()}))
                break
    except BaseException as exc:
        messages.put(("worker_error", worker_id, {"error_type": type(exc).__name__, "error": str(exc),
                                                    "traceback": traceback.format_exc()}))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        messages.put(("stopped", worker_id, None))


class WorkerPool:
    def __init__(self, workers: int, *, target=_worker_main, schema=None):
        self.workers = int(workers)
        ctx = mp.get_context("spawn")
        self.tasks, self.messages = ctx.Queue(), ctx.Queue()
        self.replies = [ctx.Queue() for _ in range(self.workers)]
        self.procs = [ctx.Process(target=target,
            args=(i, self.tasks, self.messages, self.replies[i]), name=f"v21oc-env-{i}")
            for i in range(self.workers)]
        self.memory = [{"worker_id": i, "maximum_pss_bytes": 0, "maximum_rss_bytes": 0}
                       for i in range(self.workers)]
        for p in self.procs:
            p.start()
        self.stop_monitor = threading.Event()
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()
        self.ready = {}
        while len(self.ready) < self.workers:
            kind, wid, payload = self.messages.get(timeout=180.0)
            if kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps({"worker": wid, **payload}, ensure_ascii=False))
            if kind == "ready":
                self.ready[int(wid)] = payload
        if any(row["torch_loaded"] or row["jax_loaded"] for row in self.ready.values()):
            raise RuntimeError(f"env worker imported forbidden framework: {self.ready}")
        schema = (HORIZON, 7, 23) if schema is None else schema
        if any((row["horizon"], row["action_dim"], row["observation_dim"]) != schema
               for row in self.ready.values()):
            raise RuntimeError(f"environment worker schema mismatch: {self.ready}")

    def _monitor(self):
        import psutil
        procs = []
        for p in self.procs:
            try:
                procs.append(psutil.Process(p.pid))
            except psutil.Error:
                procs.append(None)
        while not self.stop_monitor.wait(1.0):
            for i, proc in enumerate(procs):
                if proc is None:
                    continue
                try:
                    info = proc.memory_full_info()
                    self.memory[i]["maximum_pss_bytes"] = max(self.memory[i]["maximum_pss_bytes"], int(info.pss))
                    self.memory[i]["maximum_rss_bytes"] = max(self.memory[i]["maximum_rss_bytes"], int(info.rss))
                except psutil.Error:
                    pass

    def run(self, tasks, actor_by_id, support, *, continuous, capture_candidates=False, callback=None):
        import numpy as np
        started = time.perf_counter()
        inference = 0.0
        policy_states = {}
        pending = len(tasks)
        results = []
        for task in tasks:
            if task["kind"] == "oracle":
                policy_states[(str(task["eval_id"]), int(task["continuation_seed"]))] = np.asarray(
                    task["initial_previous"], dtype=np.float32).copy()
            self.tasks.put(task)
        while pending:
            kind_msg = self.messages.get(timeout=180.0)
            kind, wid, payload = kind_msg[:3]
            if kind == "action_request":
                _, _, req, eval_id, seed, decision, frame, obs, state = kind_msg
                try:
                    info = actor_by_id[eval_id]
                    key = (eval_id, int(seed))
                    prev = policy_states.get(key)
                    action, elapsed, detail = _candidate_record(info, obs, seed, decision, eval_id,
                        support, prev, continuous=continuous, project=continuous)
                    inference += elapsed
                    # Baseline diagnostic stores full candidates and state per decision. Other stages persist metrics only.
                    if capture_candidates:
                        detail["previous"] = None if prev is None else np.asarray(prev, dtype=np.float32).copy()
                        response_detail = detail
                    else:
                        response_detail = _compact_detail(detail)
                    policy_states[key] = detail["proposals"][detail["selected_index"]].copy()
                    self.replies[wid].put((req, "ok", action, response_detail))
                except BaseException as exc:
                    self.replies[wid].put((req, "error", f"{type(exc).__name__}: {exc}"))
            elif kind == "task_done":
                result = payload
                if result["kind"] == "eval":
                    policy_states.pop((str(result["eval_id"]), int(result["seed"])), None)
                elif result["kind"] == "oracle":
                    policy_states.pop((str(result["eval_id"]), int(result["continuation_seed"])), None)
                if callback:
                    callback(result)
                results.append({k: v for k, v in result.items() if k != "decisions"})
                pending -= 1
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps({"worker": wid, **payload}, ensure_ascii=False))
        return results, inference, time.perf_counter() - started

    def close(self):
        for _ in self.procs:
            self.tasks.put(None)
        stopped = set()
        deadline = time.monotonic() + 180.0
        while len(stopped) < self.workers and time.monotonic() < deadline:
            try:
                kind, wid, _ = self.messages.get(timeout=1.0)
            except queue.Empty:
                continue
            if kind == "stopped":
                stopped.add(wid)
        for p in self.procs:
            p.join(timeout=20.0)
        for p in self.procs:
            if p.is_alive():
                p.terminate(); p.join(timeout=10.0)
        self.stop_monitor.set(); self.monitor.join(timeout=5.0)
        for q in (self.tasks, self.messages, *self.replies):
            q.close()
        return self.memory


def _persist_baseline_episode(result: dict, base_dir: Path):
    import numpy as np
    episode_dir = base_dir / "episodes"
    episode_dir.mkdir(parents=True, exist_ok=True)
    seed = int(result["seed"])
    target = episode_dir / f"seed_{seed}.npz"
    temp = target.with_suffix(".npz.tmp")
    rows = result["decisions"]
    def stack(key, shape, dtype=np.float32):
        if not rows:
            return np.empty((0, *shape), dtype=dtype)
        vals = []
        for r in rows:
            value = r.get(key)
            if value is None:
                value = np.full(shape, np.nan, dtype=dtype)
            vals.append(np.asarray(value, dtype=dtype))
        return np.stack(vals, axis=0)
    fields = {
        "sim_state": stack("sim_state", (len(rows[0]["sim_state"]) if rows else 0,), np.float64),
        "observation": stack("observation", (23,), np.float32),
        "env_t": np.asarray([r["env_t"] for r in rows], dtype=np.int32),
        "proposals": stack("proposals", (32, 112), np.float32),
        "execution_chunks": stack("prefixes", (32, 35), np.float32),
        "scores": stack("scores", (32,), np.float32),
        "vprime": stack("vprime", (32,), np.float64),
        "u": stack("u", (32,), np.float32),
        "nearest_rows": stack("nearest_rows", (32,), np.int64),
        "nearest_A": stack("nearest_A", (32,), np.float32),
        "support_rows": stack("support_rows", (16,), np.int64),
        "selected_index": np.asarray([r["selected_index"] for r in rows], dtype=np.int16),
        "stage": np.asarray([r["stage"] for r in rows], dtype="U1"),
        "previous_proposal": stack("previous", (112,), np.float32),
    }
    with temp.open("wb") as f:
        np.savez_compressed(f, **fields)
        f.flush(); os.fsync(f.fileno())
    temp.replace(target)
    compact = []
    for r in rows:
        one = {k: r[k] for k in ("decision", "env_t", "selected_index", "stage", "argmax_vprime_index",
                                  "selected_A_nearest", "selected_u", "scores", "u", "nearest_A")}
        for key in ("scores", "u", "nearest_A"):
            one[key] = np.asarray(one[key]).tolist()
        compact.append(one)
    dpath = base_dir / "decisions.jsonl"
    _jsonl_append(dpath, {"eval_id": result["eval_id"], "seed": seed, "decisions": compact,
                          "episode_npz": str(target)})
    episode = {k: v for k, v in result.items() if k not in ("decisions", "kind", "capture_candidates")}
    episode["episode_npz"] = str(target)
    _jsonl_append(base_dir / "episodes.jsonl", episode)


def _load_context():
    import numpy as np
    fields, data = _load_fields()
    flags = _load_flags()
    context = _make_template(flags, fields)
    support = _support_context(np.asarray(data.demo_offsets, dtype=np.int64))
    return fields, data, context, support


def _load_agent(context, step: int):
    run = _single_run()
    checkpoint = run / f"params_{int(step)}.pkl"
    digest = _sha256(checkpoint)
    if digest != ACTOR_SHA[int(step)]:
        raise RuntimeError(f"actor checkpoint SHA mismatch at {step}: {digest}")
    agent, critic_tree = _restore_eval_agent(context["template"], context["template"], int(step))
    return {"agent": agent, "step": int(step), "checkpoint_sha256": digest,
            "critic_tree_sha256": critic_tree, "n": N}


def _source_workers(cap: int) -> dict:
    import psutil
    prior_path = ROOT / "outputs/robomimic/square_mh/v21s2/wo50/gates/p0.json"
    prior = json.loads(prior_path.read_text())
    pmain, pworker = int(prior["P_main_bytes"]), int(prior["P_w_bytes"])
    physical = psutil.cpu_count(logical=False)
    fit = math.floor((0.7 * int(cap) - pmain) / pworker) if pworker else 0
    workers = min(int(physical) - 2, fit) if physical and physical > 2 else 0
    return {"source": str(prior_path), "P_main_bytes": pmain, "P_w_bytes": pworker,
            "physical_cores": physical, "W": workers, "memory_cap_bytes": int(cap),
            "formula": "min(physical_cores-2, floor((0.7*MemoryMax-P_main)/P_w))",
            "passed": bool(prior.get("passed") and workers >= 1)}


def _read_cap() -> int:
    value = os.environ.get("V21OC_MEMORY_CAP_BYTES")
    if not value:
        raise RuntimeError("V21OC_MEMORY_CAP_BYTES is required")
    return int(value)


def _require_passed(path: Path, name: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{name} gate/result missing: {path}")
    result = json.loads(path.read_text())
    if not result.get("passed"):
        raise RuntimeError(f"{name} gate did not pass: {result}")
    return result


def _stage_metrics(stage: str, started: float, completed: int, expected: int,
                   inference: float, wall: float, worker_memory: list[dict], workers: int):
    pss = [int(x.get("maximum_pss_bytes", 0)) for x in worker_memory]
    rss = [int(x.get("maximum_rss_bytes", 0)) for x in worker_memory]
    return {"stage": stage, "workers": int(workers), "expected": int(expected),
            "completed_this_run": int(completed), "wall_seconds": float(wall),
            "episodes_per_second": completed / wall if wall else None,
            "inference_seconds": float(inference), "inference_occupancy": inference / wall if wall else None,
            "worker_max_pss_bytes": max(pss, default=0), "worker_max_rss_bytes": max(rss, default=0),
            "worker_memory": worker_memory, "memory_cap_bytes": _read_cap(), "exit_code": 0}


def stage_p0_unit():
    import numpy as np
    refs = np.zeros((16, 35), dtype=np.float64)
    refs[np.arange(16), np.arange(16)] = 1.0
    adv = np.linspace(-2.0, 3.0, 16, dtype=np.float64)
    scales = np.ones(35, dtype=np.float64)
    lambdas, tilde, residual, relative, lipschitz = _project_candidates(refs.copy(), refs, scales, adv)
    expected = np.eye(16, dtype=np.float64)
    lambda_err = float(np.max(np.abs(lambdas - expected)))
    tilde_err = float(np.max(np.abs(tilde - adv)))
    residual_max = float(np.max(residual))
    simplex_min = float(np.min(lambdas))
    simplex_sum_error = float(np.max(np.abs(np.sum(lambdas, axis=1) - 1.0)))
    result = {"gate": "P0_synthetic", "cases": 16, "lambda_inf_max_error": lambda_err,
              "continuous_advantage_max_abs_error": tilde_err, "residual_max": residual_max,
              "simplex_min": simplex_min, "simplex_sum_max_abs_error": simplex_sum_error,
              "lipschitz": lipschitz, "iterations": 500,
              "passed": bool(lambda_err <= 1e-3 and tilde_err <= 1e-4 and residual_max <= 1e-6
                             and simplex_min >= -1e-9 and simplex_sum_error <= 1e-6)}
    _json_write(OUT / "gates/p0_synthetic.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        raise RuntimeError(f"P0 synthetic projection check failed: {result}")
    return result


def stage_baseline():
    import jax
    import numpy as np
    base = OUT / "diag/baseline_100k"
    base.mkdir(parents=True, exist_ok=True)
    _require_passed(OUT / "gates/g0.json", "G0")
    _require_passed(OUT / "gates/p0_synthetic.json", "P0 synthetic")
    fields, data, context, support = _load_context()
    actor = _load_agent(context, 100_000)
    formula = _source_workers(_read_cap())
    _json_write(OUT / "gates/p0_workers.json", formula)
    if not formula["passed"]:
        raise RuntimeError(f"P0 could not select worker count: {formula}")
    workers = int(formula["W"])
    existing = {(r["eval_id"], int(r["seed"])) for r in _jsonl_read(base / "episodes.jsonl")}
    tasks = [{"kind": "eval", "eval_id": "GC-N32-100000-baseline", "seed": int(seed),
              "max_frames": HORIZON, "capture_candidates": True}
             for seed in SEEDS if ("GC-N32-100000-baseline", int(seed)) not in existing]
    pool = WorkerPool(workers)
    started = time.perf_counter()
    try:
        results, inference, run_wall = pool.run(tasks, {"GC-N32-100000-baseline": actor}, support,
            continuous=False, capture_candidates=True,
            callback=lambda result: _persist_baseline_episode(result, base))
    finally:
        memory = pool.close()
    rows = _jsonl_read(base / "episodes.jsonl")
    got = {(r["eval_id"], int(r["seed"])) for r in rows}
    expected_keys = {("GC-N32-100000-baseline", int(s)) for s in SEEDS}
    if not expected_keys.issubset(got):
        raise RuntimeError(f"baseline incomplete: {len(got & expected_keys)}/{len(expected_keys)}")
    selected = [r for r in rows if r["eval_id"] == "GC-N32-100000-baseline"]
    lengths = [int(r["length"]) for r in selected if r["success"]]
    summary = {"episodes": len(selected), "success_count": len(lengths),
               "success_rate": len(lengths) / len(selected) if selected else None,
               "successful_length_p50": float(np.median(lengths)) if lengths else None,
               "old_v21s2_success_rate": 0.40, "old_v21s2_success_length_p50": 209.5,
               "actor_sha256": actor["checkpoint_sha256"], "critic_tree_sha256": actor["critic_tree_sha256"],
               "worker_formula": formula}
    _json_write(base / "summary.json", summary)
    metrics = _stage_metrics("baseline_100k", started, len(results), len(tasks), inference, run_wall, memory, workers)
    metrics.update({"episode_jsonl": str(base / "episodes.jsonl"), "decision_jsonl": str(base / "decisions.jsonl"),
                    "candidate_npz_directory": str(base / "episodes")})
    _json_write(base / "resources.json", metrics)
    print(json.dumps({"summary": summary, "resources": metrics}, indent=2), flush=True)
    del fields, data, context, support, actor
    gc.collect(); jax.clear_caches()
    return summary


def stage_p0_records():
    import numpy as np
    _require_passed(OUT / "gates/p0_synthetic.json", "P0 synthetic")
    if not (OUT / "diag/baseline_100k/summary.json").is_file():
        raise FileNotFoundError("baseline evaluation is required before P0 record check")
    base = OUT / "diag/baseline_100k"
    files = sorted((base / "episodes").glob("seed_*.npz"))
    all_rows = []
    available = 0
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            count = len(z["env_t"])
        all_rows.append((int(path.stem.split("_")[-1]), path, count))
        available += count
    all_rows.sort(key=lambda row: row[0])
    if available < 1000:
        result = {"gate": "P0_records", "available_decisions": available, "required_decisions": 1000,
                  "passed": False}
        _json_write(OUT / "gates/p0_records.json", result)
        raise RuntimeError(f"P0 requires 1,000 baseline decisions, got {len(all_rows)}")
    fields, data, context, support = _load_context()
    stage_a_count = changed_a = non_a_count = changed_non_a = 0
    max_simplex_err = 0.0
    seen = 0
    for seed, path, count in all_rows:
        with np.load(path, allow_pickle=False) as z:
            for idx in range(count):
                if seen >= 1000:
                    break
                proposals = np.asarray(z["proposals"][idx], dtype=np.float64)
                rows = np.asarray(z["support_rows"][idx], dtype=np.int64)
                ua = np.asarray(z["u"][idx], dtype=np.float64)
                vprime = np.asarray(z["vprime"][idx], dtype=np.float64)
                nearest_adv = np.asarray(z["nearest_A"][idx], dtype=np.float64)
                prev = np.asarray(z["previous_proposal"][idx], dtype=np.float64)
                old_sel = int(z["selected_index"][idx]); old_stage = str(z["stage"][idx])
                advs = np.asarray(support["advantages"][rows], dtype=np.float64)
                lambdas, tilde, residual, relative, _ = _project_candidates(
                    proposals[:, :35], np.asarray(support["chunks"][rows], dtype=np.float64),
                    support["action_std"], advs)
                max_simplex_err = max(max_simplex_err, float(np.max(np.abs(lambdas.sum(axis=1) - 1.0))))
                previous = None if np.all(np.isnan(prev)) else prev
                new_sel, new_stage, _ = _select(vprime, ua, nearest_adv, tilde, proposals, previous,
                                                 continuous=True)
                if old_stage == "a":
                    stage_a_count += 1
                    changed_a += int(new_sel != old_sel)
                else:
                    non_a_count += 1
                    changed_non_a += int(new_sel != old_sel)
                seen += 1
            if seen >= 1000:
                break
    result = {"gate": "P0_records", "baseline_decisions_examined": seen,
              "stage_a_decisions": stage_a_count, "stage_a_changed": changed_a,
              "stage_a_unchanged": changed_a == 0,
              "non_a_decisions": non_a_count,
              "non_a_changed_fraction": changed_non_a / non_a_count if non_a_count else None,
              "max_simplex_sum_abs_error": max_simplex_err, "passed": changed_a == 0}
    _json_write(OUT / "gates/p0_records.json", result)
    print(json.dumps(result, indent=2), flush=True)
    del fields, data, context, support
    gc.collect()
    if not result["passed"]:
        raise RuntimeError(f"P0 stage-a invariance failed: {result}")
    return result


def _failed_baseline_files():
    base = OUT / "diag/baseline_100k"
    rows = {int(r["seed"]): r for r in _jsonl_read(base / "episodes.jsonl")
            if r["eval_id"] == "GC-N32-100000-baseline"}
    return base, {seed: row for seed, row in rows.items() if not bool(row["success"])}


def stage_reset_check():
    import numpy as np
    _require_passed(OUT / "gates/p0_records.json", "P0 records")
    base, failed = _failed_baseline_files()
    tasks = []
    for seed, episode in sorted(failed.items()):
        path = base / "episodes" / f"seed_{seed}.npz"
        with np.load(path, allow_pickle=False) as z:
            for i, frame in enumerate(z["env_t"]):
                tasks.append({"kind": "reset", "eval_id": episode["eval_id"], "seed": seed,
                              "decision": i, "t": int(frame), "sim_state": np.asarray(z["sim_state"][i]).copy(),
                              "recorded_observation": np.asarray(z["observation"][i]).astype(np.float64).tolist()})
    if not tasks:
        _json_write(OUT / "diag/reset_summary.json", {"failed_episodes": 0, "decisions": 0, "components": {}})
        return {"completed": 0}
    formula = _source_workers(_read_cap())
    if not formula["passed"]:
        raise RuntimeError(f"P0 worker formula failed for reset stage: {formula}")
    workers = int(formula["W"])
    path = OUT / "diag/reset_errors.jsonl"
    existing = {(int(r["seed"]), int(r["decision"])) for r in _jsonl_read(path)}
    tasks = [t for t in tasks if (t["seed"], t["decision"]) not in existing]
    pool = WorkerPool(workers)
    started = time.perf_counter()
    def record(row):
        obs = np.asarray(row.pop("reset_observation"), dtype=np.float64)
        expected = np.asarray(row.pop("recorded_observation"), dtype=np.float64)
        # inserted after reset from task metadata, transmitted in result below
        comps = {"ee_position": [0, 3], "ee_quaternion": [3, 7], "gripper": [7, 9], "object_pose": [9, 23]}
        row["component_max_abs_error"] = {k: float(np.max(np.abs(obs[a:b] - expected[a:b])))
                                          for k, (a, b) in comps.items()}
        _jsonl_append(path, row)
    # The worker returns only task fields except sim_state; preserve the recorded observation explicitly.
    for task in tasks:
        task["recorded_observation"] = task.pop("recorded_observation")
    try:
        results, inference, run_wall = pool.run(tasks, {}, None, continuous=False,
            callback=record)
    finally:
        memory = pool.close()
    result_rows = _jsonl_read(path)
    comps = {k: [r["component_max_abs_error"][k] for r in result_rows] for k in
             ("ee_position", "ee_quaternion", "gripper", "object_pose")}
    summary = {"failed_episodes": len(failed), "decisions": len(result_rows),
               "components": {k: {"p50": float(np.quantile(v, .5)) if v else None,
                                   "maximum": float(max(v)) if v else None} for k, v in comps.items()}}
    _json_write(OUT / "diag/reset_summary.json", summary)
    metrics = _stage_metrics("reset_check", started, len(results), len(tasks), 0.0, run_wall, memory, workers)
    _json_write(OUT / "logs/reset_check.core_resources.json", metrics)
    print(json.dumps({"summary": summary, "resources": metrics}, indent=2), flush=True)
    return summary


def _continuation_seed(episode_seed: int, decision: int, candidate: int) -> int:
    raw = f"{int(episode_seed)}:{int(decision)}:{int(candidate)}".encode()
    return int.from_bytes(hashlib.blake2s(raw, digest_size=4).digest(), "little") & 0x7fffffff


def stage_oracle():
    import numpy as np
    import jax
    _require_passed(OUT / "gates/p0_records.json", "P0 records")
    base, failed = _failed_baseline_files()
    oracle_dir = OUT / "diag/oracle"
    episode_dir = oracle_dir / "episodes"
    episode_dir.mkdir(parents=True, exist_ok=True)
    actor_fields, data, context, support = _load_context()
    actor = _load_agent(context, 100_000)
    tasks = []
    for seed, episode in sorted(failed.items()):
        npz_path = base / "episodes" / f"seed_{seed}.npz"
        candidate_file = episode_dir / f"seed_{seed}.jsonl"
        existing_candidates = {(int(r["decision"]), int(r["candidate"]))
                               for r in _jsonl_read(candidate_file)}
        with np.load(npz_path, allow_pickle=False) as z:
            frames = np.asarray(z["env_t"], dtype=np.int32)
            test_indices = []
            for target_t in range(0, 351, 50):
                if not len(frames):
                    continue
                idx = int(np.argmin(np.abs(frames.astype(np.int64) - target_t)))
                test_indices.append(idx)
            # The selected decision at each requested time is unique for five-frame decisions.
            for idx in sorted(set(test_indices))[:8]:
                decision_id = f"{seed}:{idx}"
                state = np.asarray(z["sim_state"][idx], dtype=np.float64).copy()
                prefix = np.asarray(z["execution_chunks"][idx], dtype=np.float32)
                proposals = np.asarray(z["proposals"][idx], dtype=np.float32)
                for candidate in range(N):
                    if (idx, candidate) in existing_candidates:
                        continue
                    continuation_seed = _continuation_seed(seed, idx, candidate)
                    eval_id = f"oracle-{seed}-{idx}-{candidate}"
                    task = {"kind": "oracle", "eval_id": eval_id, "episode_seed": int(seed),
                            "seed": int(seed), "decision": int(idx), "decision_index": int(idx),
                            "t": int(frames[idx]), "candidate": int(candidate),
                            "continuation_seed": continuation_seed, "initial_previous": proposals[candidate].tolist(),
                            "first_actions": prefix[candidate].tolist(), "sim_state": state.copy(),
                            "chosen": candidate == int(z["selected_index"][idx])}
                    tasks.append(task)
    if not tasks:
        # Existing complete output remains valid; recreate only the summary from disk below.
        pass
    formula = _source_workers(_read_cap())
    if not formula["passed"]:
        raise RuntimeError(f"P0 worker formula failed for oracle stage: {formula}")
    workers = int(formula["W"])
    candidate_actor_map = {t["eval_id"]: actor for t in tasks}
    pool = WorkerPool(workers)
    started = time.perf_counter()
    def persist_candidate(row):
        result = {k: v for k, v in row.items() if k != "kind"}
        _jsonl_append(episode_dir / f"seed_{int(row['episode_seed'])}.jsonl", result)
    try:
        results, inference, run_wall = pool.run(tasks, candidate_actor_map, support,
            continuous=False, callback=persist_candidate)
    finally:
        memory = pool.close()
    # Rebuild decision rows from the episode files. Candidate outcomes were fsynced as they completed.
    decision_rows = []
    for seed, episode in sorted(failed.items()):
        path = episode_dir / f"seed_{seed}.jsonl"
        records = _jsonl_read(path)
        by_decision = {}
        for row in records:
            key = int(row["decision"])
            by_decision.setdefault(key, []).append(row)
        baseline_npz = base / "episodes" / f"seed_{seed}.npz"
        with np.load(baseline_npz, allow_pickle=False) as z:
            for idx, rows in sorted(by_decision.items()):
                if len(rows) != N:
                    continue
                rows.sort(key=lambda r: int(r["candidate"]))
                good = int(sum(bool(r["success"]) for r in rows))
                item = {"seed": seed, "decision": idx, "t": int(z["env_t"][idx]),
                        "selected_index": int(z["selected_index"][idx]), "stage": str(z["stage"][idx]),
                        "selected_u": float(z["u"][idx, int(z["selected_index"][idx])]),
                        "candidate_success": [bool(r["success"]) for r in rows],
                        "candidate_success_step": [r.get("success_step") for r in rows],
                        "n_good": good, "A_type": bool(good >= 1),
                        "B_type": bool(good == 0),
                        "chosen_ok": bool(rows[int(z["selected_index"][idx])]["success"])}
                decision_rows.append(item)
    decision_path = oracle_dir / "decisions.jsonl"
    temp = decision_path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in decision_rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())
    temp.replace(decision_path)
    totals = [r["n_good"] for r in decision_rows]
    summary = {"failed_episodes": len(failed), "test_decisions": len(decision_rows),
               "A_count": sum(v >= 1 for v in totals), "B_count": sum(v == 0 for v in totals),
               "A_fraction": sum(v >= 1 for v in totals) / len(totals) if totals else None,
               "B_fraction": sum(v == 0 for v in totals) / len(totals) if totals else None,
               "n_good_distribution": {"0": sum(v == 0 for v in totals),
                 "1_3": sum(1 <= v <= 3 for v in totals), "4_15": sum(4 <= v <= 15 for v in totals),
                 "16_32": sum(16 <= v <= 32 for v in totals)},
               "chosen_ok_fraction": sum(bool(r["chosen_ok"]) for r in decision_rows) / len(decision_rows)
                                     if decision_rows else None,
               "decisions_by_t": {str(t): {"count": sum(r["t"] == t for r in decision_rows),
                   "A_fraction": (sum(r["t"] == t and r["n_good"] >= 1 for r in decision_rows) /
                                  sum(r["t"] == t for r in decision_rows)) if any(r["t"] == t for r in decision_rows) else None,
                   "n_good_mean": float(np.mean([r["n_good"] for r in decision_rows if r["t"] == t]))
                                  if any(r["t"] == t for r in decision_rows) else None}
                   for t in range(0, 351, 50)}}
    _json_write(oracle_dir / "summary.json", summary)
    metrics = _stage_metrics("oracle", started, len(results), len(tasks), inference, run_wall, memory, workers)
    metrics.update({"rollouts_per_second": len(results) / run_wall if run_wall else None,
                    "candidate_results": str(episode_dir), "decision_results": str(decision_path)})
    _json_write(OUT / "logs/oracle.core_resources.json", metrics)
    print(json.dumps({"summary": summary, "resources": metrics}, indent=2), flush=True)
    del actor_fields, data, context, support, actor, candidate_actor_map
    gc.collect(); jax.clear_caches()
    return summary


def _quat_angle(q1, q2):
    import numpy as np
    a = np.asarray(q1, dtype=np.float64); b = np.asarray(q2, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-30); b = b / max(float(np.linalg.norm(b)), 1e-30)
    return math.degrees(2.0 * math.acos(float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))))


def _quat_slerp(q0, q1, lam):
    import numpy as np
    a = np.asarray(q0, dtype=np.float64); b = np.asarray(q1, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-30); b /= max(float(np.linalg.norm(b)), 1e-30)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b; dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        out = a + float(lam) * (b - a)
        return out / max(float(np.linalg.norm(out)), 1e-30)
    theta = math.acos(dot)
    return (math.sin((1.0 - lam) * theta) * a + math.sin(lam * theta) * b) / math.sin(theta)


def stage_linearity():
    import numpy as np
    import h5py
    _require_passed(OUT / "gates/p0_records.json", "P0 records")
    fields, data, context, support = _load_context()
    offsets = np.asarray(data.demo_offsets, dtype=np.int64)
    node_rows = np.asarray(np.load(GRAPH / "node_rows.npy", mmap_mode="r", allow_pickle=False), dtype=np.int64)
    metadata = support["metadata"]
    demo_order = list(metadata["demo_order"])
    obs = support["observations"]
    chunks = support["chunks"]
    gripper = np.asarray(obs[:, 7:9], dtype=np.float64)
    open_mask = gripper[:, 0] >= 0.02
    rng = np.random.default_rng(0)
    anchors = []
    for is_open in (True, False):
        pool_rows = node_rows[open_mask[node_rows] == is_open]
        take = min(250, len(pool_rows))
        if take:
            anchors.extend((int(r), is_open) for r in rng.choice(pool_rows, size=take, replace=False))
    task_rows = []
    skipped_no_neighbor = 0
    lambda_values = (0.0, 0.25, 0.5, 0.75, 1.0)
    with h5py.File(DATA, "r") as h5:
        for anchor_id, (row, is_open) in enumerate(anchors):
            demo_idx = int(np.searchsorted(offsets[1:], row, side="right"))
            frame = int(row - offsets[demo_idx])
            demo_name = demo_order[demo_idx]
            state = np.asarray(h5[f"data/{demo_name}/states"][frame], dtype=np.float64)
            _, neighbor_rows = support["tree"].query(
                ((np.asarray(obs[row], dtype=np.float64) - np.asarray(metadata["observation_mean"], dtype=np.float64)) /
                 np.asarray(metadata["observation_std"], dtype=np.float64))[None, :], k=16, workers=1)
            neighbor_rows = np.asarray(neighbor_rows, dtype=np.int64).reshape(-1)
            first_anchor_sign = float(np.sign(chunks[row, 6]))
            eligible = []
            for candidate_row in neighbor_rows:
                candidate_demo = int(np.searchsorted(offsets[1:], int(candidate_row), side="right"))
                if candidate_demo == demo_idx:
                    continue
                if float(np.sign(chunks[int(candidate_row), 6])) == first_anchor_sign:
                    eligible.append(int(candidate_row))
            if not eligible:
                skipped_no_neighbor += 1
                continue
            neighbor = int(rng.choice(eligible))
            for lam in lambda_values:
                actions = (1.0 - lam) * np.asarray(chunks[row], dtype=np.float64) + lam * np.asarray(chunks[neighbor], dtype=np.float64)
                task_rows.append({"kind": "linearity", "anchor_id": anchor_id, "row": row,
                    "neighbor_row": neighbor, "demo": demo_name, "frame": frame,
                    "gripper_state": "open" if is_open else "closed", "lambda": float(lam),
                    "sim_state": state.copy(), "t": frame, "actions": actions.tolist()})
    linear_dir = OUT / "linearity"
    records_path = linear_dir / "runs.jsonl"
    existing = {(int(r["anchor_id"]), float(r["lambda"])) for r in _jsonl_read(records_path)}
    tasks = [t for t in task_rows if (int(t["anchor_id"]), float(t["lambda"])) not in existing]
    formula = _source_workers(_read_cap())
    if not formula["passed"]:
        raise RuntimeError(f"P0 worker formula failed for linearity stage: {formula}")
    workers = int(formula["W"])
    pool = WorkerPool(workers)
    started = time.perf_counter()
    def persist(row):
        row.pop("kind", None)
        _jsonl_append(records_path, row)
    try:
        results, inference, run_wall = pool.run(tasks, {}, None, continuous=False, callback=persist)
    finally:
        memory = pool.close()
    rows = _jsonl_read(records_path)
    by_anchor = {}
    for row in rows:
        by_anchor.setdefault(int(row["anchor_id"]), {})[float(row["lambda"])] = row
    summary_rows = []
    for anchor_id, vals in sorted(by_anchor.items()):
        if not all(lam in vals for lam in lambda_values):
            continue
        zero = np.asarray(vals[0.0]["end_observation"], dtype=np.float64)
        one = np.asarray(vals[1.0]["end_observation"], dtype=np.float64)
        moved = float(vals[0.0]["object_delta_m"]) >= 0.001
        state_name = vals[0.0]["gripper_state"]
        for lam in lambda_values:
            val = vals[lam]
            end = np.asarray(val["end_observation"], dtype=np.float64)
            pos_error_mm = float(np.linalg.norm(end[0:3] - ((1.0 - lam) * zero[0:3] + lam * one[0:3])) * 1000.0)
            if lam in (0.0, 1.0):
                q_error_deg = 0.0
            else:
                target_q = _quat_slerp(zero[3:7], one[3:7], lam)
                q_error_deg = _quat_angle(end[3:7], target_q)
            summary_rows.append({"anchor_id": anchor_id, "gripper_state": state_name,
                "object_state": "moving" if moved else "stationary", "lambda": lam,
                "position_error_mm": pos_error_mm, "quaternion_error_deg": q_error_deg,
                "endpoint_position_mm": float(np.linalg.norm(one[0:3] - zero[0:3]) * 1000.0),
                "endpoint_quaternion_deg": _quat_angle(zero[3:7], one[3:7]),
                "object_delta_lambda0_mm": float(vals[0.0]["object_delta_m"]) * 1000.0})
    summary = {"anchors_selected": len(anchors), "anchors_with_neighbor": len({r["anchor_id"] for r in rows}),
               "anchors_skipped_no_neighbor": skipped_no_neighbor,
               "groups": {}}
    for grip in ("open", "closed"):
        for obj_state in ("moving", "stationary"):
            group = [r for r in summary_rows if r["gripper_state"] == grip and r["object_state"] == obj_state]
            anchor_ids = sorted({r["anchor_id"] for r in group})
            sub = {"anchor_count": len(anchor_ids), "endpoint_position_mm_p50": None,
                   "endpoint_quaternion_deg_p50": None, "lambda": {}}
            endpoints = [next(r for r in group if r["anchor_id"] == aid and r["lambda"] == 0.0) for aid in anchor_ids]
            if endpoints:
                sub["endpoint_position_mm_p50"] = float(np.quantile([r["endpoint_position_mm"] for r in endpoints], .5))
                sub["endpoint_quaternion_deg_p50"] = float(np.quantile([r["endpoint_quaternion_deg"] for r in endpoints], .5))
            for lam in (0.25, 0.5, 0.75):
                vals = [r for r in group if r["lambda"] == lam]
                sub["lambda"][str(lam)] = {
                    "position_error_mm_p50": float(np.quantile([r["position_error_mm"] for r in vals], .5)) if vals else None,
                    "position_error_mm_p90": float(np.quantile([r["position_error_mm"] for r in vals], .9)) if vals else None,
                    "quaternion_error_deg_p50": float(np.quantile([r["quaternion_error_deg"] for r in vals], .5)) if vals else None,
                    "quaternion_error_deg_p90": float(np.quantile([r["quaternion_error_deg"] for r in vals], .9)) if vals else None}
            summary["groups"][f"{grip}_{obj_state}"] = sub
    summary["anchor_stratification"] = {"open_threshold_qpos0": 0.02, "target_per_stratum": 250,
                                         "open_available": int(np.count_nonzero(open_mask[node_rows])),
                                         "closed_available": int(np.count_nonzero(~open_mask[node_rows]))}
    _json_write(linear_dir / "summary.json", summary)
    metrics = _stage_metrics("linearity", started, len(results), len(tasks), inference, run_wall, memory, workers)
    metrics.update({"run_jsonl": str(records_path), "anchors_skipped_no_neighbor": skipped_no_neighbor})
    _json_write(OUT / "logs/linearity.core_resources.json", metrics)
    print(json.dumps({"summary": summary, "resources": metrics}, indent=2), flush=True)
    del fields, data, context, support
    gc.collect()
    return summary


def stage_g4(step: int):
    import gc
    import jax
    _require_passed(OUT / "gates/g0.json", "G0")
    _require_passed(OUT / "gates/p0_records.json", "P0 records")
    fields, data = _load_fields()
    context = _make_template(_load_flags(), fields)
    run = _single_run()
    actor_path = run / f"params_{int(step)}.pkl"
    actor_file_sha = _sha256(actor_path)
    agent, critic_tree = _restore_eval_agent(context["template"], context["template"], int(step))
    expected_critic = json.loads((ROOT / "outputs/robomimic/square_mh/v21s2/wo50/gates/g4.json").read_text())[
        "critic_tree_sha256"]
    expected = {"actor": ACTOR_SHA[int(step)], "critic_tree": expected_critic}
    result = {"gate": f"G4_{int(step)}", "step": int(step), "actor_checkpoint": str(actor_path),
              "actor_checkpoint_sha256": actor_file_sha, "expected_actor_checkpoint_sha256": expected["actor"],
              "evaluation_critic_module": "modules_action_critic", "evaluation_critic_tree_sha256": critic_tree,
              "expected_existing_critic_tree_sha256": expected["critic_tree"],
              "passed": bool(actor_file_sha == expected["actor"] and critic_tree == expected["critic_tree"])}
    _json_write(OUT / f"gates/g4_{int(step)}.json", result)
    print(json.dumps(result, indent=2), flush=True)
    del agent, fields, data, context
    gc.collect(); jax.clear_caches()
    if not result["passed"]:
        raise RuntimeError(f"G4 failed at {step}: {result}")
    return result


def stage_final(step: int):
    import gc
    import jax
    import numpy as np
    step = int(step)
    gate = OUT / f"gates/g4_{step}.json"
    if not gate.is_file() or not json.loads(gate.read_text()).get("passed"):
        raise RuntimeError(f"G4_{step} must pass before final evaluation")
    stage_dir = OUT / f"eval/final/{step}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    fields, data, context, support = _load_context()
    actor = _load_agent(context, step)
    if actor["critic_tree_sha256"] != json.loads(gate.read_text())["evaluation_critic_tree_sha256"]:
        raise RuntimeError(f"G4 critic module hash differs from eval actor at {step}")
    eval_id = f"GC-N32-continuous-{step}"
    episodes_path = stage_dir / "episodes.jsonl"
    decisions_path = stage_dir / "decisions.jsonl"
    existing = {(r["eval_id"], int(r["seed"])) for r in _jsonl_read(episodes_path)}
    tasks = [{"kind": "eval", "eval_id": eval_id, "seed": int(seed), "max_frames": HORIZON,
              "capture_candidates": False}
             for seed in SEEDS if (eval_id, int(seed)) not in existing]
    formula = _source_workers(_read_cap())
    if not formula["passed"]:
        raise RuntimeError(f"P0 worker formula failed for final step {step}: {formula}")
    workers = int(formula["W"])
    _json_write(stage_dir / "worker_formula.json", formula)
    pool = WorkerPool(workers)
    started = time.perf_counter()
    def persist(row):
        decision_records = row.pop("decisions")
        for decision in decision_records:
            _jsonl_append(decisions_path, {"eval_id": eval_id, "seed": int(row["seed"]), **decision})
        compact = {k: v for k, v in row.items() if k not in ("kind", "capture_candidates")}
        _jsonl_append(episodes_path, compact)
    try:
        results, inference, run_wall = pool.run(tasks, {eval_id: actor}, support, continuous=True,
            capture_candidates=False, callback=persist)
    finally:
        memory = pool.close()
    rows = _jsonl_read(episodes_path)
    expected_keys = {(eval_id, int(seed)) for seed in SEEDS}
    got = {(r["eval_id"], int(r["seed"])) for r in rows}
    if not expected_keys.issubset(got):
        raise RuntimeError(f"final {step} incomplete: {len(got & expected_keys)}/50")
    selected = [r for r in rows if r["eval_id"] == eval_id]
    lengths = [int(r["length"]) for r in selected if r["success"]]
    summary = {"step": step, "eval_id": eval_id, "episodes": len(selected),
               "success_count": len(lengths), "success_rate": len(lengths) / len(selected),
               "successful_length_p50": float(np.quantile(lengths, .5)) if lengths else None,
               "actor_checkpoint_sha256": actor["checkpoint_sha256"],
               "critic_tree_sha256": actor["critic_tree_sha256"]}
    _json_write(stage_dir / "summary.json", summary)
    metrics = _stage_metrics(f"final_{step}", started, len(results), len(tasks), inference,
                             run_wall, memory, workers)
    metrics.update({"episode_jsonl": str(episodes_path), "decision_jsonl": str(decisions_path),
                    "worker_formula": formula})
    _json_write(stage_dir / "resources.json", metrics)
    print(json.dumps({"summary": summary, "resources": metrics}, indent=2), flush=True)
    del fields, data, context, support, actor
    gc.collect(); jax.clear_caches()
    return summary


def stage_compare():
    import numpy as np
    import jax
    oracle_dir = OUT / "diag/oracle"
    oracle_path = oracle_dir / "decisions.jsonl"
    if not oracle_path.is_file():
        raise FileNotFoundError("oracle decision results are required")
    oracle_rows = _jsonl_read(oracle_path)
    fields, data, context, support = _load_context()
    by_seed = {}
    comparisons = []
    for oracle in oracle_rows:
        seed, decision = int(oracle["seed"]), int(oracle["decision"])
        if seed not in by_seed:
            with np.load(OUT / f"diag/baseline_100k/episodes/seed_{seed}.npz", allow_pickle=False) as z:
                by_seed[seed] = {k: np.asarray(z[k]) for k in z.files}
        z = by_seed[seed]
        idx = decision
        proposals = np.asarray(z["proposals"][idx], dtype=np.float64)
        rows = np.asarray(z["support_rows"][idx], dtype=np.int64)
        lambdas, tilde, residual, relative, _ = _project_candidates(
            proposals[:, :35], np.asarray(support["chunks"][rows], dtype=np.float64),
            support["action_std"], np.asarray(support["advantages"][rows], dtype=np.float64))
        previous = np.asarray(z["previous_proposal"][idx], dtype=np.float64)
        if np.all(np.isnan(previous)):
            previous = None
        selected_new, new_stage, tie_count = _select(
            z["vprime"][idx], z["u"][idx], z["nearest_A"][idx], tilde,
            proposals, previous, continuous=True)
        choices = {"old": int(oracle["selected_index"]), "continuous": selected_new,
                   "argmax_vprime": int(np.argmax(z["vprime"][idx]))}
        success = np.asarray(oracle["candidate_success"], dtype=np.float64)
        comparisons.append({"seed": seed, "decision": decision, "t": int(oracle["t"]),
            "n_good": int(oracle["n_good"]), "A_type": bool(oracle["A_type"]),
            "old_success": bool(success[choices["old"]]),
            "continuous_success": bool(success[choices["continuous"]]),
            "argmax_vprime_success": bool(success[choices["argmax_vprime"]]),
            "random_expected_success": float(np.mean(success)),
            "old_choice": choices["old"], "continuous_choice": choices["continuous"],
            "argmax_vprime_choice": choices["argmax_vprime"],
            "continuous_stage": new_stage, "continuous_tie_count": int(tie_count),
            "chosen_ok": bool(oracle["chosen_ok"])})
    comparison_summary = {"population": "failed-episode oracle-tested decisions",
        "decision_count": len(comparisons),
        "rules": {key: {"chosen_candidate_success_fraction":
                (float(np.mean([float(r[field]) for r in comparisons])) if comparisons else None)}
            for key, field in (("existing_rule", "old_success"), ("continuous_advantage", "continuous_success"),
                               ("argmax_vprime", "argmax_vprime_success"),
                               ("random_candidate_expected", "random_expected_success"))},
        "any_good_candidate_fraction": float(np.mean([r["A_type"] for r in comparisons])) if comparisons else None}
    _json_write(oracle_dir / "rule_comparison.json", comparison_summary)
    temp = oracle_dir / "rule_comparison.jsonl.tmp"
    with temp.open("w", encoding="utf-8") as f:
        for row in comparisons:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())
    temp.replace(oracle_dir / "rule_comparison.jsonl")

    # Enrich the oracle table with the required slices and episode-level values.
    stages = {key: [r for r in oracle_rows if r["stage"] == key] for key in "abcd"}
    u_groups = {"<=tau": [r for r in oracle_rows if float(r["selected_u"]) <= TAU],
                ">tau": [r for r in oracle_rows if float(r["selected_u"]) > TAU]}
    by_episode = {}
    for row in oracle_rows:
        by_episode.setdefault(int(row["seed"]), []).append(row)
    first_a, last_a = [], []
    a_episode_count = 0
    for seed, rows in by_episode.items():
        times = [int(r["t"]) for r in rows if r["n_good"] >= 1]
        if times:
            a_episode_count += 1
            first_a.append(min(times)); last_a.append(max(times))
    enriched = json.loads((oracle_dir / "summary.json").read_text())
    enriched["stage_slices"] = {key: {"count": len(rows),
        "A_fraction": (sum(int(r["n_good"]) >= 1 for r in rows) / len(rows)) if rows else None}
        for key, rows in stages.items()}
    enriched["selected_u_slices"] = {key: {"count": len(rows),
        "A_fraction": (sum(int(r["n_good"]) >= 1 for r in rows) / len(rows)) if rows else None}
        for key, rows in u_groups.items()}
    enriched["episode_summary"] = {"failed_episode_count": len(failed_seed_set := set(by_episode)),
        "A_episode_fraction": a_episode_count / len(failed_seed_set) if failed_seed_set else None,
        "first_A_t_p50": float(np.quantile(first_a, .5)) if first_a else None,
        "last_A_t_p50": float(np.quantile(last_a, .5)) if last_a else None}
    _json_write(oracle_dir / "summary.json", enriched)

    final_summaries = []
    selection_metrics = {}
    for step in (100_000, 200_000, 300_000):
        stage_dir = OUT / f"eval/final/{step}"
        episodes = _jsonl_read(stage_dir / "episodes.jsonl")
        decisions = _jsonl_read(stage_dir / "decisions.jsonl")
        episode_by_seed = {int(r["seed"]): r for r in episodes}
        final_summaries.append({"step": step,
            "success_count": sum(bool(r["success"]) for r in episodes), "episodes": len(episodes),
            "success_rate": (sum(bool(r["success"]) for r in episodes) / len(episodes)) if episodes else None,
            "successful_length_p50": float(np.quantile([int(r["length"]) for r in episodes if r["success"]], .5))
                if any(r["success"] for r in episodes) else None})
        groups = {"overall": decisions,
                  "success": [r for r in decisions if episode_by_seed.get(int(r["seed"]), {}).get("success")],
                  "failure": [r for r in decisions if int(r["seed"]) in episode_by_seed and
                              not episode_by_seed[int(r["seed"])].get("success")]}
        selection_metrics[str(step)] = {}
        for group_name, group_rows in groups.items():
            nrows = len(group_rows)
            stages_count = {k: sum(r["stage"] == k for r in group_rows) for k in "abcd"}
            selection_metrics[str(step)][group_name] = {
                "decision_count": nrows, "stage_count": stages_count,
                "b_tie_fraction": (sum(int(r["b_tie_count"]) >= 2 for r in group_rows) / nrows) if nrows else None,
                "negative_reference_row_fraction": (sum(int(r["negative_A_reference_rows"]) > 0 for r in group_rows) / nrows) if nrows else None,
                "selected_A_tilde_mean": float(np.mean([r["selected_A_tilde"] for r in group_rows])) if nrows else None,
                "selected_A_nearest_mean": float(np.mean([r["selected_A_nearest"] for r in group_rows])) if nrows else None,
                "selected_A_tilde_zero_fraction": (sum(float(r["selected_A_tilde"]) == 0.0 for r in group_rows) / nrows) if nrows else None,
                "projection_residual_mean": float(np.mean([r["selected_projection_residual"] for r in group_rows])) if nrows else None,
                "different_from_argmax_vprime_fraction": (sum(int(r["selected_index"]) != int(r["argmax_vprime_index"])
                                                               for r in group_rows) / nrows) if nrows else None,
                "selected_u_mean": float(np.mean([r["selected_u"] for r in group_rows])) if nrows else None}
        # Existing v2.1s2 has scores/u/A but not candidate support row ids or projection fields.
        old_dir = ROOT / "outputs/robomimic/square_mh/v21s2/wo50/eval/final"
        old_dec = [r for r in _jsonl_read(old_dir / "decisions.jsonl") if r.get("eval_id") == f"GC-N32-{step}"]
        old_ep = {int(r["seed"]): r for r in _jsonl_read(old_dir / "episodes.jsonl")
                  if r.get("eval_id") == f"GC-N32-{step}"}
        old_groups = {"overall": old_dec,
            "success": [r for r in old_dec if old_ep.get(int(r["seed"]), {}).get("success")],
            "failure": [r for r in old_dec if int(r["seed"]) in old_ep and not old_ep[int(r["seed"])].get("success")]}
        selection_metrics[str(step)]["v21s2_existing"] = {}
        from scipy.special import expit
        for group_name, group_rows in old_groups.items():
            nrows = len(group_rows)
            tie_count = 0
            for r in group_rows:
                vp = expit(np.asarray(r["scores"], dtype=np.float64)) - np.maximum(
                    0.0, np.asarray(r["u"], dtype=np.float64) - TAU)
                top = np.argsort(-vp, kind="stable")[:M]
                eligible = [int(i) for i in top if float(r["u"][i]) <= TAU]
                if eligible:
                    best = max(float(r["A"][i]) for i in eligible)
                    tie_count += sum(abs(float(r["A"][i]) - best) < 1e-6 for i in eligible) >= 2
            selection_metrics[str(step)]["v21s2_existing"][group_name] = {
                "decision_count": nrows,
                "stage_count": {k: sum(r["stage"] == k for r in group_rows) for k in "abcd"},
                "b_tie_fraction": tie_count / nrows if nrows else None,
                "negative_reference_row_fraction": None, "selected_A_tilde_mean": None,
                "selected_A_nearest_mean": float(np.mean([r["selected_A"] for r in group_rows])) if nrows else None,
                "selected_A_tilde_zero_fraction": None, "projection_residual_mean": None,
                "different_from_argmax_vprime_fraction": (sum(int(r["selected_index"]) != int(r["argmax_vprime_index"])
                    for r in group_rows) / nrows) if nrows else None,
                "selected_u_mean": float(np.mean([r["selected_u"] for r in group_rows])) if nrows else None}
    final_summary = {"checkpoints": final_summaries,
        "three_checkpoint_mean_success_rate": float(np.mean([r["success_rate"] for r in final_summaries])),
        "three_checkpoint_success_length_p50_mean": float(np.mean([r["successful_length_p50"] for r in final_summaries
                                                        if r["successful_length_p50"] is not None]))}
    _json_write(OUT / "eval/final/summary.json", final_summary)
    _json_write(OUT / "eval/final/selection_metrics.json", selection_metrics)
    result = {"oracle": enriched, "rule_comparison": comparison_summary,
              "final": final_summary, "selection_metrics": selection_metrics}
    _json_write(OUT / "diagnostics_summary.json", result)
    print(json.dumps({"oracle": enriched, "rule_comparison": comparison_summary,
                      "final": final_summary}, indent=2), flush=True)
    del fields, data, context, support, by_seed
    gc.collect(); jax.clear_caches()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("p0-unit", "baseline", "p0-records", "reset", "oracle",
                                           "linearity", "g4", "final", "compare"))
    parser.add_argument("--step", type=int, choices=(100000, 200000, 300000))
    args = parser.parse_args()
    if args.stage == "p0-unit":
        stage_p0_unit()
    elif args.stage == "baseline":
        if not json.loads((OUT / "gates/p0_synthetic.json").read_text()).get("passed"):
            raise RuntimeError("P0 synthetic gate must pass before baseline")
        stage_baseline()
    elif args.stage == "p0-records":
        stage_p0_records()
    elif args.stage == "reset":
        stage_reset_check()
    elif args.stage == "oracle":
        if not (OUT / "diag/reset_summary.json").is_file():
            raise FileNotFoundError("2.2 reset record stage must complete before oracle")
        stage_oracle()
    elif args.stage == "linearity":
        stage_linearity()
    elif args.stage == "g4":
        if args.step is None: parser.error("g4 requires --step")
        stage_g4(args.step)
    elif args.stage == "final":
        if args.step is None: parser.error("final requires --step")
        stage_final(args.step)
    elif args.stage == "compare":
        stage_compare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


