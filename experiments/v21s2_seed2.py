#!/usr/bin/env python3
"""Graph Critic v2.1s2 seed-2 training and parallel evaluation stages."""
from __future__ import annotations

import argparse
import csv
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
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
SCREEN_SEEDS = tuple(range(50))
FINAL_SEEDS = tuple(range(1000, 1050))
RUN_SEED = 2
OUTPUT_VERSION = "v21s2"
OUTPUT_ROOT = ROOT / "outputs/robomimic"
EXPECTED_DATA = {
    "square_wo50": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
    "transport_mh300": "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347",
}
SETTINGS = {
    "square_wo50": {
        "label": "Square WO50", "task": "square", "variant": "wo50", "env": "square-mh-low_dim",
        "dataset": ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5", "horizon": 400,
        "graph": ROOT / "outputs/robomimic/square_mh/v21b/graph",
        "search_meta": ROOT / "outputs/robomimic/v21e/selection_ood_diag/subset_memmap/square/metadata.json",
        "tau": 6.2074664116,
        "flags_bc": ROOT / "outputs/robomimic/square_mh/v21e/runs/BC/seed0/dqc/v21e-square-bc-s0/sd00020261201_020107/flags.json",
        "flags_graph": ROOT / "outputs/robomimic/square_mh/v21e/runs/GRAPH/seed0/dqc/v21e-square-graph-s0/sd00020261201_024542/flags.json",
        "flags_gsr": ROOT / "outputs/robomimic/square_mh/v21b/runs/GSR/seed0/dqc/v21b-square-gsr-s0/sd00020261130_023645/flags.json",
        "seed0_graph_dir": ROOT / "outputs/robomimic/square_mh/v21e/runs/GRAPH/seed0/dqc/v21e-square-graph-s0/sd00020261201_024542",
    },
    "transport_mh300": {
        "label": "Transport MH 300", "task": "transport", "variant": "mh300", "env": "transport-mh-low_dim",
        "dataset": Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5", "horizon": 800,
        "graph": ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/graph",
        "search_meta": ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/eval/cache/support/metadata.json",
        "tau_file": ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/eval/calib.json",
        "flags_bc": ROOT / "outputs/robomimic/transport_mh/v21t/runs/BC_train_only/seed0/dqc/v21t-transport-mh-bc-train-only-s0/sd00020261201_165103/flags.json",
        "flags_graph": ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/runs/GRAPH/seed0/dqc/v21t-mh-gc-transport-graph-s0/sd00020261202_015648/flags.json",
        "seed0_graph_dir": ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/runs/GRAPH/seed0/dqc/v21t-mh-gc-transport-graph-s0/sd00020261202_015648",
    },
}


def setting_out(name: str) -> Path:
    s = SETTINGS[name]
    parent = "transport_mh" if s["task"] == "transport" else f"{s['task']}_mh"
    return OUTPUT_ROOT / f"{parent}/{OUTPUT_VERSION}/{s['variant']}"


def _write(path: Path, value, *, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_sha256(tree) -> str:
    import jax
    import numpy as np
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _local_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    if value.is_file():
        return value
    for old_root in (Path("/home/url/graphcritic"), Path("/home/yjw/graphcritic")):
        try:
            candidate = ROOT / value.relative_to(old_root)
        except ValueError:
            continue
        if candidate.exists():
            return candidate
    candidate = ROOT / value.name
    return candidate if candidate.exists() else value


def _tau(s: dict) -> float:
    if "tau" in s:
        return float(s["tau"])
    record = json.loads(s["tau_file"].read_text())
    return float(record["tau"])


def _seed0_flags_path(name: str, condition: str) -> Path:
    return SETTINGS[name]["flags_bc" if condition == "BC" else "flags_graph"]


def _seed_run_root(name: str, condition: str, seed: int = RUN_SEED) -> Path:
    if int(seed) == 1:
        s = SETTINGS[name]
        parent = "transport_mh" if s["task"] == "transport" else f"{s['task']}_mh"
        return ROOT / f"outputs/robomimic/{parent}/v21s1/{s['variant']}/runs/{condition}/seed1"
    return setting_out(name) / "runs" / condition / f"seed{int(seed)}"


def _seed_flags_path(name: str, condition: str, seed: int) -> Path:
    if int(seed) == 0:
        return _seed0_flags_path(name, condition)
    root = _seed_run_root(name, condition, seed)
    matches = sorted(root.rglob("flags.json")) if root.exists() else []
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {condition} seed{seed} flags.json under {root}, found {len(matches)}")
    return matches[0]


def _run_dir(name: str, condition: str, seed: int = RUN_SEED) -> Path:
    if seed == 0:
        return SETTINGS[name]["seed0_graph_dir"] if condition == "GRAPH" else _seed0_flags_path(name, "BC").parent
    root = _seed_run_root(name, condition, seed)
    matches = sorted(root.rglob("flags.json")) if root.exists() else []
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {condition} seed{seed} flags.json under {root}, found {len(matches)}")
    return matches[0].parent


def _load_flags(path: Path) -> dict:
    return json.loads(path.read_text())


def _resolve_training_paths(name: str, condition: str, baseline: dict) -> dict:
    s = SETTINGS[name]
    out = setting_out(name)
    graph = s["graph"]
    cache = out / "cache" / "robomimic"
    result = {
        "seed": RUN_SEED,
        "robomimic_dataset_path": str(s["dataset"]),
        "robomimic_cache_dir": str(cache),
        "save_dir": str(_seed_run_root(name, condition)),
        "run_group": f"v21s2-{s['variant']}-{condition.lower()}-seed{RUN_SEED}",
    }
    if condition == "GRAPH":
        result["graph_targets"] = str(graph / "graph_targets.npz")
        result["bc_weights"] = str(graph / "gsr_retrieval_weights.npy")
    return result


def _config_cli_value(value):
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return ",".join(str(x) for x in value)
    return str(value)


def _training_command(name: str, condition: str) -> tuple[list[str], dict]:
    s = SETTINGS[name]
    baseline_path = _seed_flags_path(name, condition, 1)
    baseline = _load_flags(baseline_path)
    overrides = _resolve_training_paths(name, condition, baseline)
    agent = dict(baseline["agent"])
    if condition == "GRAPH":
        if agent.get("bc_weight_mode") != "external":
            raise RuntimeError(f"seed1 GRAPH flags must use external weights: {baseline_path}")
    # Preserve seed-one training flags; change only the seed and output paths.
    top = {
        "run_group": overrides["run_group"], "seed": RUN_SEED,
        "env_name": baseline["env_name"], "task_mode": "robomimic",
        "critic_mode": baseline["critic_mode"],
        "robomimic_task": s["task"], "robomimic_dataset_type": baseline["robomimic_dataset_type"],
        "robomimic_dataset_path": overrides["robomimic_dataset_path"],
        "robomimic_cache_dir": overrides["robomimic_cache_dir"],
        "robomimic_protocol": baseline["robomimic_protocol"],
        "graph_targets": overrides.get("graph_targets"),
        "bc_weights": overrides.get("bc_weights"),
        "offline_steps": baseline["offline_steps"], "log_interval": baseline["log_interval"],
        "eval_interval": baseline["eval_interval"], "save_interval": baseline["save_interval"],
        "eval_episodes": baseline["eval_episodes"], "video_episodes": baseline["video_episodes"],
        "report_success_episode_length_p50": baseline.get("report_success_episode_length_p50", False),
        "action_chunk_eval_sizes": baseline.get("action_chunk_eval_sizes", "0"),
        "best_of_n_eval_values": baseline.get("best_of_n_eval_values", "0"),
        "save_dir": overrides["save_dir"],
    }
    command = [str(ROOT / ".pixi/envs/bench/bin/python"), str(ROOT / "third_party/dqc/main.py")]
    for key, value in top.items():
        if value is not None:
            command.append(f"--{key}={value}")
    command.append(f"--agent={ROOT / 'third_party/dqc/agents/dqc.py'}")
    for key, value in agent.items():
        rendered = _config_cli_value(value)
        if rendered is not None:
            command.append(f"--agent.{key}={rendered}")
    expected = dict(baseline)
    expected.update(top)
    expected["agent"] = agent
    changed = {}
    for key in sorted(set(baseline) | set(expected)):
        if baseline.get(key) != expected.get(key):
            changed[key] = {"seed1": baseline.get(key), "seed2": expected.get(key)}
    allowed = {"seed", "run_group", "robomimic_cache_dir", "save_dir"}
    unexpected = sorted(set(changed) - allowed)
    if unexpected:
        raise RuntimeError(f"seed2 flags changed outside seed/output paths: {unexpected}")
    evaluation_disabled = (baseline.get("eval_interval") == 0
                           and baseline.get("eval_episodes") == 0
                           and baseline.get("video_episodes") == 0)
    return command, {"seed1_flags": str(baseline_path), "seed2_overrides": overrides,
                     "all_changes": changed, "allowed_change_keys": sorted(allowed),
                     "training_evaluation_disabled": evaluation_disabled,
                     "seed1_eval_interval": baseline["eval_interval"],
                     "seed2_eval_interval": baseline["eval_interval"], "command": command}


def _load_fields(name: str, *, cache_dir: Path | None = None, attach_graph: bool = True,
                 attach_weights: bool = True):
    import numpy as np
    from utils.robomimic import attach_bc_weights, attach_graph_targets, load_robomimic_fields
    s = SETTINGS[name]
    cache = cache_dir or (setting_out(name) / "cache" / "robomimic")
    fields, data = load_robomimic_fields(
        s["task"], str(s["dataset"]), protocol="absorbing_goal",
        dataset_type="mh", cache_dir=str(cache))
    if attach_graph:
        attach_graph_targets(fields, s["graph"] / "graph_targets.npz", data.dataset_id,
                            horizon=5, gamma=0.995)
    if attach_weights:
        attach_bc_weights(fields, s["graph"] / "gsr_retrieval_weights.npy", data.dataset_id)
    return fields, data


def _config_from_flags(flags: dict):
    from ml_collections import ConfigDict
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = flags["agent"].get("bc_weight_mode", "none")
    return config


def _make_template(flags: dict, fields: dict):
    import numpy as np
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    config = _config_from_flags(flags)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    template = agents[config["agent_name"]].create(0, sample, config)
    return {"config": config, "dataset": dataset, "sampler": sampler,
            "template": template, "fields": fields}


def _restore(run_dir: Path, template, step: int):
    from utils.flax_utils import restore_agent
    return restore_agent(template, str(run_dir), int(step))


def _restore_actor_and_critic(run_dir: Path, template, step: int):
    import flax
    import jax
    actor = _restore(run_dir, template, step)
    critic = _restore(run_dir, template, 300_000)
    critic_params = flax.core.unfreeze(critic.network.params)
    actor_params = flax.core.unfreeze(actor.network.params)
    for key in ("modules_action_critic", "modules_target_action_critic"):
        if key in critic_params:
            actor_params[key] = critic_params[key]
    critic_hash = _tree_sha256(critic_params["modules_action_critic"])
    if isinstance(actor.network.params, flax.core.FrozenDict):
        actor_params = flax.core.freeze(actor_params)
    actor = actor.replace(network=actor.network.replace(params=jax.device_put(actor_params)),
                          ema_actor_params=jax.device_put(actor.ema_actor_params))
    jax.block_until_ready(actor.ema_actor_params)
    return actor, critic_hash


def _advantages_by_row(offsets, costs):
    import numpy as np
    row_count = int(len(costs))
    row = np.arange(row_count, dtype=np.int64)
    ends = np.empty(row_count, dtype=np.int64)
    for start, stop in zip(offsets[:-1], offsets[1:]):
        ends[int(start):int(stop)] = int(stop) - 1
    end_row = np.minimum(row + 5, ends)
    cost64 = np.asarray(costs, dtype=np.float64)
    return cost64 - ((end_row - row).astype(np.float64) + cost64[end_row]), end_row


def _choose_v211f(vprime, support, advantage, proposals, previous, *, m, tau, action_dim):
    import numpy as np
    vprime = np.asarray(vprime, dtype=np.float64)
    support = np.asarray(support, dtype=np.float64)
    advantage = np.asarray(advantage, dtype=np.float64)
    top = np.argsort(-vprime, kind="stable")[:int(m)]
    eligible = [int(i) for i in top if support[i] <= float(tau)]
    if not eligible:
        return int(top[int(np.argmax(vprime[top]))]), "a"
    best = max(float(advantage[i]) for i in eligible)
    tied = [i for i in eligible if abs(float(advantage[i]) - best) < 1e-6]
    if len(tied) == 1:
        return tied[0], "b"
    if previous is None:
        return int(tied[int(np.argmax(vprime[tied]))]), "d"
    overlap = 11 * int(action_dim)
    previous_start = 5 * int(action_dim)
    weights = np.power(0.5, np.arange(11, dtype=np.float64))
    losses = {}
    for index in tied:
        candidate = np.asarray(proposals[index, :overlap], dtype=np.float64).reshape(11, action_dim)
        prior = np.asarray(previous[previous_start:previous_start + overlap], dtype=np.float64).reshape(11, action_dim)
        losses[index] = float(np.sum(weights[:, None] * (candidate - prior) ** 2))
    return min(tied, key=lambda index: (losses[index], index)), "c"


def _support_context(name: str, offsets) -> dict:
    import numpy as np
    s = SETTINGS[name]
    metadata = json.loads(s["search_meta"].read_text())
    paths = {key: _local_path(path) for key, path in metadata["files"].items()}
    costs = np.load(s["graph"] / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    advantages, _ = _advantages_by_row(offsets, costs)
    if s["task"] == "transport":
        import v21s2_transport_eval_helpers as transport
        # Metadata already points to local /home/yjw files for this input.
        search = transport._GpuSearch(metadata)
        action_std = np.asarray(metadata["action_chunk_std"], dtype=np.float64)
        return {"kind": "transport", "metadata": metadata, "paths": paths,
                "search": search, "advantages": advantages, "action_std": action_std,
                "tau": _tau(s)}
    import v21_1f_graph_select as base
    from scipy.spatial import cKDTree
    observations = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    chunks = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    obs_mean = np.asarray(metadata["observation_mean"], dtype=np.float64)
    obs_std = np.asarray(metadata["observation_std"], dtype=np.float64)
    obs_z = (np.asarray(observations, dtype=np.float64) - obs_mean) / obs_std
    tree = cKDTree(obs_z, compact_nodes=True, balanced_tree=True)
    return {"kind": "robomimic", "metadata": metadata, "paths": paths,
            "observations": observations, "chunks": chunks,
            "action_std": np.asarray(metadata["action_chunk_std_35d"], dtype=np.float64),
            "obs_z": obs_z, "tree": tree, "advantages": advantages,
            "tau": _tau(s), "base": base}


def _flatten_obs(value):
    import numpy as np
    if isinstance(value, dict):
        keys = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
        return np.concatenate([np.asarray(value[key], dtype=np.float32).reshape(-1) for key in keys])
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _integration_state(env):
    import mujoco
    import numpy as np
    raw = getattr(env, "env", env)
    sim = getattr(raw, "sim", None)
    if sim is None:
        sim = getattr(getattr(raw, "env", None), "sim", None)
    if sim is None:
        raise RuntimeError(f"cannot find MuJoCo sim on {type(raw).__name__}")
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(int(mujoco.mj_stateSize(model, state_type)), dtype=np.float64)
    mujoco.mj_getState(model, data, state, state_type)
    return state


def _worker_main(worker_id, task_queue, messages, reply_queue, setting_name: str) -> None:
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    import numpy as np
    s = SETTINGS[setting_name]
    env = None
    try:
        from third_party.dqc.utils.robomimic import make_robomimic_env
        env = make_robomimic_env(s["task"], seed=0, dataset_type="mh", dataset_path=str(s["dataset"]))
        adapter_horizon = int(env.max_episode_length)
        # QC's pinned robomimic adapter defaults Can to 300, while the
        # v2.1 seed-zero evaluation protocol and this experiment specify 400.
        # The wrapper uses this field directly in step() to apply its horizon.
        if s["task"] == "can" and adapter_horizon == 300 and int(s["horizon"]) == 400:
            env.max_episode_length = int(s["horizon"])
        horizon = int(env.max_episode_length)
        if horizon != int(s["horizon"]):
            raise RuntimeError(f"{s['label']} env horizon={horizon}, expected {s['horizon']} (adapter={adapter_horizon})")
        action_dim = int(env.action_space.shape[0])
        messages.put(("ready", worker_id, {"adapter_horizon": adapter_horizon,
                                           "horizon": horizon, "action_dim": action_dim,
                                           "observation": _flatten_obs(env.reset(options={"seed": 0})[0]).shape}))
        request_counter = 0
        while True:
            task = task_queue.get()
            if task is None:
                break
            try:
                seed = int(task["seed"])
                observation, _ = env.reset(options={"seed": seed})
                done = success = False
                frames = decisions = 0
                info = {}
                action_trace, selection_trace = [], []
                while not done and frames < horizon:
                    request_id = (worker_id, request_counter)
                    request_counter += 1
                    flat_observation = _flatten_obs(observation)
                    messages.put(("action_request", worker_id, request_id, task["eval_id"], seed,
                                  decisions, frames, flat_observation))
                    try:
                        reply = reply_queue.get(timeout=180.0)
                    except queue.Empty as exc:
                        raise TimeoutError("no coordinator response for 180 seconds") from exc
                    if reply[0] != request_id or reply[1] != "ok":
                        raise RuntimeError(f"actor reply mismatch/error: {reply}")
                    actions = np.asarray(reply[2], dtype=np.float32).reshape(-1)
                    expected = 5 * action_dim
                    if actions.size != expected:
                        raise RuntimeError(f"actor returned {actions.size} values, expected {expected}")
                    selection = reply[3]
                    if selection is not None:
                        selection_trace.append({**selection, "frame_start": int(frames)})
                    decisions += 1
                    for action in np.clip(actions, -1.0, 1.0).reshape(5, action_dim):
                        if done or frames >= horizon:
                            break
                        if task.get("capture_action_trace"):
                            action_trace.append(action.copy())
                        observation, reward, terminated, truncated, info = env.step(action)
                        frames += 1
                        success = bool(success or float(reward) > 0.0 or float(info.get("success", 0.0)) > 0.0)
                        done = bool(terminated or truncated)
                state = _integration_state(env) if task.get("capture_integration_state") else None
                result = {**task, "success": bool(success), "length": int(frames),
                          "decision_count": int(decisions), "executed_action_frames": int(frames),
                          "final_integration_state": state.tolist() if state is not None else None,
                          "action_trace": (np.asarray(action_trace, dtype=np.float64).reshape(-1).tolist()
                                           if task.get("capture_action_trace") else None),
                          "selection_trace": selection_trace,
                          "last_info_success": float(info.get("success", 0.0)), "worker_id": worker_id}
                messages.put(("task_done", worker_id, result))
            except BaseException as exc:
                messages.put(("task_error", worker_id, {"task": task, "error_type": type(exc).__name__,
                    "error": str(exc), "traceback": traceback.format_exc()}))
                break
    except BaseException as exc:
        messages.put(("worker_error", worker_id, {"error_type": type(exc).__name__, "error": str(exc),
                                                  "traceback": traceback.format_exc()}))
    finally:
        if env is not None:
            try: env.close()
            except Exception: pass
        messages.put(("stopped", worker_id, None))


def _actor_action(actor_info: dict, observation, seed: int, decision: int, eval_id: str,
                  support: dict | None, policy_states: dict):
    import jax
    import jax.numpy as jnp
    import numpy as np
    actor = actor_info["agent"]
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
    started = time.perf_counter()
    n = int(actor_info["n"])
    if actor_info["condition"] != "GC":
        actions = actor.sample_actions(jnp.asarray(observation, dtype=jnp.float32), goals=None,
                                       seed=key, best_of_n_override=n)
        return np.asarray(jax.device_get(actions), dtype=np.float32).reshape(-1), time.perf_counter() - started, None
    if support is None:
        raise RuntimeError("graph selection requires support context")
    _, prefixes, scores, _, proposals = actor.sample_actions_with_scores_and_proposals(
        jnp.asarray(observation, dtype=jnp.float32), goals=None, seed=key, best_of_n_override=n)
    action_dim = int(actor.config["action_dim"])
    prefix_dim = 5 * action_dim
    full_dim = int(actor.config["actor_action_dim"])
    prefixes = np.asarray(jax.device_get(prefixes), dtype=np.float32).reshape(n, prefix_dim)
    scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(n)
    proposals = np.asarray(jax.device_get(proposals), dtype=np.float32).reshape(n, full_dim)
    flat_obs = np.asarray(observation, dtype=np.float32).reshape(-1)
    if support["kind"] == "transport":
        nearest, _ = support["search"].query_raw(flat_obs, excluded_demo=None)
        rows = nearest.reshape(-1)
        references = np.asarray(support["search"].chunks_mm[rows], dtype=np.float64)
        candidate_prefix = proposals[:, :prefix_dim].astype(np.float64)
        delta = (candidate_prefix[:, None, :] - references[None, :, :]) / support["action_std"]
        distances = np.sqrt(np.sum(delta * delta, axis=-1))
        nearest_local = np.argmin(distances, axis=1)
        u = distances[np.arange(n), nearest_local].astype(np.float32)
        nearest_rows = rows[nearest_local]
    else:
        u, nearest_rows = support["base"]._candidate_support(
            flat_obs, proposals, metadata=support["metadata"], chunks_mm=support["chunks"],
            action_std=support["action_std"], tree=support["tree"])
    a = support["advantages"][nearest_rows].astype(np.float32)
    from scipy.special import expit
    tau = float(support["tau"])
    vprime = (expit(scores.astype(np.float64)) - np.maximum(0.0, u.astype(np.float64) - tau)).astype(np.float64)
    m = max(2, n // 4)
    previous = policy_states.get((eval_id, int(seed)))
    selected, stage = _choose_v211f(vprime, u, a, proposals, previous,
                                    m=m, tau=tau, action_dim=action_dim)
    argmax = int(np.argmax(vprime))
    percentile = float(np.mean(u <= u[selected]) * 100.0)
    policy_states[(eval_id, int(seed))] = proposals[selected].copy()
    detail = {"decision": int(decision), "selected_index": int(selected), "stage": str(stage),
              "argmax_vprime_index": argmax, "selected_A": float(a[selected]),
              "selected_u": float(u[selected]), "selected_u_percentile": percentile,
              "scores": [float(x) for x in scores], "u": [float(x) for x in u],
              "A": [float(x) for x in a]}
    return np.clip(prefixes[selected], -1.0, 1.0), time.perf_counter() - started, detail


class _WorkerPool:
    def __init__(self, setting_name: str, workers: int):
        self.setting_name, self.workers = setting_name, int(workers)
        if self.workers < 1:
            raise ValueError(f"workers must be >=1, got {workers}")
        ctx = mp.get_context("spawn")
        self.task_queue, self.messages = ctx.Queue(), ctx.Queue()
        self.replies = [ctx.Queue() for _ in range(self.workers)]
        self.processes = [ctx.Process(target=_worker_main,
            args=(wid, self.task_queue, self.messages, self.replies[wid], setting_name),
            name=f"v21s2-{setting_name}-env-{wid}") for wid in range(self.workers)]
        self.worker_memory = [{"worker_id": wid, "maximum_pss_bytes": 0, "maximum_rss_bytes": 0}
                              for wid in range(self.workers)]
        for process in self.processes: process.start()
        self._memory_stop = threading.Event()
        self._memory_monitor = threading.Thread(target=self._monitor, daemon=True)
        self._memory_monitor.start()
        ready = set()
        self.worker_init = {}
        while len(ready) < self.workers:
            kind, wid, payload = self.messages.get(timeout=180.0)
            if kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps({"worker": wid, **payload}, ensure_ascii=False))
            if kind == "ready":
                ready.add(wid); self.worker_init[str(wid)] = payload

    def _monitor(self):
        import psutil
        processes = []
        for proc in self.processes:
            try: processes.append(psutil.Process(proc.pid))
            except psutil.Error: processes.append(None)
        while not self._memory_stop.wait(1.0):
            for index, proc in enumerate(processes):
                if proc is None: continue
                try:
                    info = proc.memory_full_info()
                    self.worker_memory[index]["maximum_pss_bytes"] = max(
                        self.worker_memory[index]["maximum_pss_bytes"], int(info.pss))
                    self.worker_memory[index]["maximum_rss_bytes"] = max(
                        self.worker_memory[index]["maximum_rss_bytes"], int(info.rss))
                except psutil.Error: pass

    def run(self, tasks: list[dict], agents_by_id: dict, support: dict | None = None,
            callback=None) -> tuple[list[dict], float]:
        if not tasks: return [], 0.0
        for task in tasks: self.task_queue.put(task)
        pending = len(tasks); results = []; inference = 0.0; policy_states = {}
        while pending:
            try: message = self.messages.get(timeout=180.0)
            except queue.Empty as exc: raise TimeoutError("worker stage made no progress for 180 seconds") from exc
            kind, wid, payload = message[:3]
            if kind == "action_request":
                _, _, request_id, eval_id, seed, decision, frame, observation = message
                if eval_id not in agents_by_id:
                    self.replies[wid].put((request_id, "error", f"unknown eval_id {eval_id}")); continue
                try:
                    action, elapsed, detail = _actor_action(agents_by_id[eval_id], observation, seed,
                                                             decision, eval_id, support, policy_states)
                    inference += elapsed
                    self.replies[wid].put((request_id, "ok", action, detail))
                except BaseException as exc:
                    self.replies[wid].put((request_id, "error", f"{type(exc).__name__}: {exc}"))
            elif kind == "task_done":
                policy_states.pop((str(payload["eval_id"]), int(payload["seed"])), None)
                if callback: callback(payload)
                results.append(payload); pending -= 1
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps({"worker": wid, **payload}, ensure_ascii=False))
        return results, inference

    def close(self):
        for _ in self.processes: self.task_queue.put(None)
        stopped = set()
        deadline = time.monotonic() + 180.0
        while len(stopped) < self.workers and time.monotonic() < deadline:
            try: kind, wid, _ = self.messages.get(timeout=1.0)
            except queue.Empty: continue
            if kind == "stopped": stopped.add(wid)
        for process in self.processes: process.join(timeout=20.0)
        for process in self.processes:
            if process.is_alive(): process.terminate(); process.join(timeout=10.0)
        self._memory_stop.set(); self._memory_monitor.join(timeout=5.0)
        for q in (self.task_queue, self.messages, *self.replies): q.close()
        return self.worker_memory


def _load_setting_context(name: str, *, seed: int, graph_template: bool = True):
    import numpy as np
    s = SETTINGS[name]
    fields, data = _load_fields(name, attach_graph=True, attach_weights=True)
    graph_flags = _load_flags(_seed_flags_path(name, "GRAPH", seed))
    bc_flags = _load_flags(_seed_flags_path(name, "BC", seed))
    graph_ctx = _make_template(graph_flags, fields) if graph_template else None
    bc_ctx = _make_template(bc_flags, fields)
    return {"fields": fields, "data": data, "graph": graph_ctx, "bc": bc_ctx}


def _load_actor_for_eval(name: str, condition: str, step: int, context: dict,
                         *, run_seed: int = RUN_SEED, need_critic: bool = False,
                         n: int | None = None):
    import jax
    s = SETTINGS[name]
    run_condition = "BC" if condition == "BC" else "GRAPH"
    run_dir = _run_dir(name, run_condition, run_seed)
    template = context["bc"]["template"] if run_condition == "BC" else context["graph"]["template"]
    if need_critic:
        agent, critic_hash = _restore_actor_and_critic(run_dir, template, step)
    else:
        agent = _restore(run_dir, template, step)
        critic_hash = None
    config = agent.config
    action_dim = int(config["action_dim"])
    prefix = 5 * action_dim
    full = int(config["actor_action_dim"])
    proposal_count = 1 if condition in ("BC", "GSR") else int(32 if n is None else n)
    return {"agent": agent, "condition": condition, "step": int(step),
            "checkpoint_sha256": _sha256(run_dir / f"params_{int(step)}.pkl"),
            "critic_sha256": critic_hash, "n": proposal_count,
            "action_dim": action_dim, "prefix_dim": prefix, "full_dim": full,
            "run_dir": str(run_dir)}


def _load_support(name: str, data):
    import numpy as np
    return _support_context(name, np.asarray(data.demo_offsets, dtype=np.int64))


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file(): return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append_jsonl(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush(); os.fsync(stream.fileno())


def _log_episode(path: Path, decision_path: Path, result: dict):
    detail = result.get("selection_trace", [])
    for row in detail:
        record = {"eval_id": result["eval_id"], "seed": int(result["seed"]), **row}
        _append_jsonl(decision_path, record)
    compact = {k: v for k, v in result.items() if k not in ("selection_trace", "action_trace", "final_integration_state")}
    _append_jsonl(path, compact)


def _stage_metrics(stage: str, started: float, expected: int, results: list[dict], inference: float,
                   workers: int, worker_memory: list[dict]) -> dict:
    import os
    wall = time.perf_counter() - started
    completed = len(results)
    pss = [int(x.get("maximum_pss_bytes", 0)) for x in worker_memory]
    rss = [int(x.get("maximum_rss_bytes", 0)) for x in worker_memory]
    return {"stage": stage, "workers": int(workers), "worker_type": "robomimic",
            "expected_episodes": int(expected), "completed_this_run": completed,
            "wall_seconds": wall, "episodes_per_second": completed / wall if wall else None,
            "inference_seconds": inference, "inference_occupancy": inference / wall if wall else None,
            "worker_max_pss_bytes": max(pss, default=0), "worker_max_rss_bytes": max(rss, default=0),
            "worker_memory": worker_memory, "memory_cap_bytes": int(os.environ.get("V21S2_MEMORY_CAP_BYTES", "0")),
            "exit_code": 0}


def _reconcile_decisions(decision_path: Path, completed: set[tuple[str, int]]):
    if not decision_path.is_file(): return
    rows = _read_jsonl(decision_path)
    kept = [r for r in rows if (r["eval_id"], int(r["seed"])) in completed]
    temp = decision_path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as out:
        for row in kept: out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(decision_path)


def _eval_spec(name: str, condition: str, step: int, n: int) -> dict:
    tag = "GC" if condition == "GC" else condition
    return {"eval_id": f"{tag}-N{n}-{step}", "condition": condition, "step": int(step), "n": int(n)}


def _evaluate_specs(name: str, stage: str, specs: list[dict], seeds: tuple[int, ...], workers: int):
    import jax
    import numpy as np
    started = time.perf_counter()
    s = SETTINGS[name]; out = setting_out(name); stage_dir = out / "eval" / stage
    episode_path, decision_path = stage_dir / "episodes.jsonl", stage_dir / "decisions.jsonl"
    existing_rows = _read_jsonl(episode_path)
    existing = {(row["eval_id"], int(row["seed"])) for row in existing_rows}
    expected_keys = {(spec["eval_id"], int(seed)) for spec in specs for seed in seeds}
    _reconcile_decisions(decision_path, existing)
    context = _load_setting_context(name, seed=RUN_SEED)
    support = _load_support(name, context["data"])
    pool = _WorkerPool(name, workers)
    all_results, inference = [], 0.0
    try:
        # Load one policy checkpoint at a time; the worker pool remains in this one stage.
        for spec in specs:
            eval_id = spec["eval_id"]
            tasks = []
            for seed in seeds:
                if (eval_id, int(seed)) in existing: continue
                tasks.append({"eval_id": eval_id, "condition": spec["condition"], "step": spec["step"],
                              "n": spec["n"], "m": max(2, spec["n"] // 4) if spec["condition"] == "GC" else None,
                              "seed": int(seed), "max_frames": s["horizon"], "W": workers,
                              "checkpoint_sha256": None, "critic_checkpoint_step": 300000 if spec["condition"] == "GC" else None})
            if not tasks: continue
            info = _load_actor_for_eval(name, spec["condition"], spec["step"], context,
                                        run_seed=RUN_SEED, need_critic=spec["condition"] == "GC",
                                        n=int(spec["n"]))
            if info["n"] != int(spec["n"]):
                raise RuntimeError(f"{eval_id} actor proposal count={info['n']}, expected {spec['n']}")
            tasks = [{**task, "checkpoint_sha256": info["checkpoint_sha256"],
                      "critic_sha256": info["critic_sha256"]} for task in tasks]
            results, elapsed = pool.run(tasks, {eval_id: info}, support if spec["condition"] == "GC" else None,
                callback=lambda row, ep=episode_path, dp=decision_path: _log_episode(ep, dp, row))
            inference += elapsed; all_results.extend(results)
            del info
            gc.collect(); jax.clear_caches()
        rows = _read_jsonl(episode_path)
        got = {(row["eval_id"], int(row["seed"])) for row in rows}
        if not expected_keys.issubset(got):
            raise RuntimeError(f"{stage} incomplete episodes: {len(got & expected_keys)}/{len(expected_keys)}")
    finally:
        worker_memory = pool.close()
    metrics = _stage_metrics(stage, started, len(expected_keys), all_results, inference, workers, worker_memory)
    metrics["episode_jsonl"] = str(episode_path); metrics["decision_jsonl"] = str(decision_path)
    _write(stage_dir / "resources.json", metrics)
    del context, support
    gc.collect(); jax.clear_caches()
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def _gate_path(name: str, gate: str) -> Path:
    return setting_out(name) / "gates" / f"{gate}.json"


def _require_gate(name: str, gate: str):
    path = _gate_path(name, gate)
    if not path.is_file(): raise FileNotFoundError(f"{gate} gate missing: {path}")
    row = json.loads(path.read_text())
    if not row.get("passed"): raise RuntimeError(f"{name} {gate} failed")
    return row


def _first_batch_weights(name: str, fields: dict, data, external_path: Path) -> dict:
    import numpy as np
    from utils.robomimic import default_graph_bc_weights_path
    weights = np.load(external_path, mmap_mode="r", allow_pickle=False)
    attached = np.asarray(fields["bc_weight"], dtype=np.float32)
    if weights.ndim != 1 or len(weights) != len(data.observations):
        raise RuntimeError(f"weight rows {weights.shape} do not align with {len(data.observations)} data rows")
    batch_rows = np.asarray(data.valid_idxs[:256] if hasattr(data, "valid_idxs") else np.arange(min(256, len(weights))), dtype=np.int64)
    file_batch = np.asarray(weights[batch_rows], dtype=np.float32)
    attached_batch = np.asarray(attached[batch_rows], dtype=np.float32)
    error = float(np.max(np.abs(file_batch.astype(np.float64) - attached_batch.astype(np.float64)))) if len(batch_rows) else 0.0
    result = {"weight_path": str(external_path), "weight_sha256": _sha256(external_path),
              "weight_rows": int(len(weights)), "dataset_rows": int(len(data.observations)),
              "batch_row_count": int(len(batch_rows)), "batch_indices_first_last": [int(batch_rows[0]), int(batch_rows[-1])],
              "first_batch_max_abs_error": error, "tolerance": 1e-6,
              "passed": bool(len(weights) == len(data.observations) and error <= 1e-6)}
    if "wo20" in SETTINGS[name]["variant"] or "wo50" in SETTINGS[name]["variant"]:
        default_path = default_graph_bc_weights_path(SETTINGS[name]["task"])
        default = np.load(default_path, mmap_mode="r", allow_pickle=False)
        default_batch = np.asarray(default[batch_rows], dtype=np.float32)
        gsr_error = float(np.max(np.abs(default_batch.astype(np.float64) - file_batch.astype(np.float64)))) if len(batch_rows) else 0.0
        result["gsr_mode_weight_path"] = str(default_path)
        result["gsr_external_batch_max_abs_error"] = gsr_error
        result["gsr_external_batch_equal"] = bool(np.array_equal(default_batch, file_batch))
        result["passed"] = result["passed"] and result["gsr_external_batch_equal"]
    return result


def stage_b0(name: str) -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from utils.datasets import CSingleDataset, Dataset
    from ml_collections import ConfigDict
    from agents import agents

    if not json.loads((setting_out(name) / "gates/g0.json").read_text()).get("passed"):
        raise RuntimeError("v2.1s2 G0 is missing or failed")
    s = SETTINGS[name]
    fields, data = _load_fields(name, attach_graph=True, attach_weights=True)
    external = s["graph"] / "gsr_retrieval_weights.npy"
    graph_flags = _load_flags(_seed_flags_path(name, "GRAPH", 1))
    bc_flags = _load_flags(_seed_flags_path(name, "BC", 1))
    training_argument_gates = {}
    for condition in ("BC", "GRAPH"):
        _, command_record = _training_command(name, condition)
        changed = command_record["all_changes"]
        training_argument_gates[condition] = {
            "seed1_flags": command_record["seed1_flags"],
            "seed1_flags_sha256": _sha256(Path(command_record["seed1_flags"])),
            "changed_keys": sorted(changed),
            "changes": changed,
            "allowed_change_keys": command_record["allowed_change_keys"],
            "training_evaluation_disabled": command_record["training_evaluation_disabled"],
            "passed": (not (set(changed) - set(command_record["allowed_change_keys"]))
                       and command_record["training_evaluation_disabled"]),
        }
    if not all(row["passed"] for row in training_argument_gates.values()):
        raise RuntimeError(f"seed2 training arguments differ outside seed/output paths: {training_argument_gates}")
    if graph_flags["agent"].get("bc_weight_mode") != "external" or graph_flags.get("bc_weights") != str(external):
        raise RuntimeError("seed-one GRAPH flags do not point to the expected external weights")
    weight_gate = _first_batch_weights(name, fields, data, external)
    if not weight_gate["passed"]:
        raise RuntimeError(f"{s['label']} external weight gate failed: {weight_gate}")

    actor_gates = {}
    actor_ctx = []
    for condition, flags in (("BC", bc_flags), ("GRAPH", graph_flags)):
        config = ConfigDict(flags["agent"])
        config.critic_mode = flags["critic_mode"]
        config["bc_weight_mode"] = flags["agent"].get("bc_weight_mode", "none")
        dataset = Dataset.create(**fields)
        sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
        probe_idxs = np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64)
        example = sampler.sample(1, idxs=probe_idxs)
        agent = agents[config["agent_name"]].create(RUN_SEED, example, config)
        obs = jnp.asarray(example["observations"][0], dtype=jnp.float32)
        action_dim = int(config["action_dim"])
        prefix_dim = int(config["policy_chunk_size"]) * action_dim
        full_dim = int(config["actor_action_dim"])
        decision_rows = []
        max_prefix_error = 0.0
        for decision in range(20):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), 0), decision)
            selected, prefixes, scores, indices, proposals = agent.sample_actions_with_scores_and_proposals(
                obs, goals=None, seed=key, best_of_n_override=32)
            selected = np.asarray(jax.device_get(selected), dtype=np.float32).reshape(prefix_dim)
            prefixes = np.asarray(jax.device_get(prefixes), dtype=np.float32).reshape(32, prefix_dim)
            scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(32)
            indices = np.asarray(jax.device_get(indices)).reshape(-1)
            proposals = np.asarray(jax.device_get(proposals), dtype=np.float32).reshape(32, full_dim)
            selected_idx = int(indices[0])
            error = float(np.max(np.abs(selected.astype(np.float64) - prefixes[selected_idx].astype(np.float64))))
            proposal_error = float(np.max(np.abs(prefixes.astype(np.float64) - proposals[:, :prefix_dim].astype(np.float64))))
            max_prefix_error = max(max_prefix_error, error, proposal_error)
            decision_rows.append({"decision": decision, "selected_index": selected_idx,
                                  "prefix_shape": list(prefixes.shape), "proposal_shape": list(proposals.shape),
                                  "head_shape": list(scores.shape), "prefix_max_abs_error": error,
                                  "proposal_prefix_max_abs_error": proposal_error})
        critic_shape = None
        if condition == "GRAPH":
            probe = agent.sample_actions_with_scores_and_proposals(
                obs, goals=None, seed=jax.random.PRNGKey(7), best_of_n_override=32)
            proposals = np.asarray(jax.device_get(probe[4]), dtype=np.float32).reshape(32, full_dim)
            critic_obs = jnp.broadcast_to(obs, (32, *obs.shape))
            heads = agent.network.select("action_critic")(
                critic_obs, goals=None, actions=jnp.asarray(proposals[:, :prefix_dim]))
            critic_shape = list(np.asarray(jax.device_get(heads)).shape)
        expected_output_shape = [32, full_dim]
        passed = (len(decision_rows) == 20 and max_prefix_error == 0.0
                  and all(row["proposal_shape"] == expected_output_shape for row in decision_rows)
                  and (condition != "GRAPH" or critic_shape == [2, 32]))
        actor_gates[condition] = {"decisions": len(decision_rows), "actor_pred_horizon": int(config["actor_pred_horizon"]),
            "action_dim": action_dim, "full_action_dim": full_dim, "executed_prefix_dim": prefix_dim,
            "decision_count": 20, "max_prefix_abs_error": max_prefix_error,
            "critic_input_prefix_shape": [32, prefix_dim] if condition == "GRAPH" else None,
            "critic_head_output_shape": critic_shape, "decision_checks": decision_rows,
            "passed": bool(passed)}
        actor_ctx.append((agent, dataset, sampler))
        del config, example, obs
        gc.collect(); jax.clear_caches()
    result = {"setting": name, "label": s["label"], "training_argument_gates": training_argument_gates,
              "weight_gate": weight_gate,
              "actor_gates": actor_gates,
              "passed": (all(row["passed"] for row in training_argument_gates.values())
                         and weight_gate["passed"] and all(x["passed"] for x in actor_gates.values()))}
    _write(_gate_path(name, "b0"), result)
    del actor_ctx, fields, data
    gc.collect(); jax.clear_caches()
    print(json.dumps(result, indent=2), flush=True)
    return result


def stage_train(name: str, condition: str) -> dict:
    _require_gate(name, "b0")
    import jax
    out = setting_out(name)
    root = _seed_run_root(name, condition)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"seed2 training output already exists; refusing overwrite: {root}")
    command, record = _training_command(name, condition)
    record.update({"setting": name, "condition": condition, "expected_output_root": str(root),
                   "source_flags_sha256": _sha256(_seed_flags_path(name, condition, 1)),
                   "training_wall_started_unix": time.time()})
    _write(out / "runs" / condition / f"seed{RUN_SEED}_command.json", record)
    print(json.dumps({"stage": "train", "setting": name, "condition": condition,
                      "run_group": record["seed2_overrides"]["run_group"],
                      "seed": RUN_SEED, "eval_interval": record["seed2_eval_interval"], "offline_steps": 300000,
                      "command": command}, indent=2), flush=True)
    started = time.perf_counter()
    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["JAX_PLATFORMS"] = "cuda"
    env["MUJOCO_GL"] = "egl"
    completed = subprocess.run(command, cwd=ROOT, env=env, check=False)
    wall = time.perf_counter() - started
    if completed.returncode:
        raise RuntimeError(f"DQC {condition} seed2 training exited {completed.returncode}")
    record["training_wall_seconds"] = wall
    record["training_exit_code"] = int(completed.returncode)
    record["training_wall_finished_unix"] = time.time()
    _write(out / "runs" / condition / f"seed{RUN_SEED}_command.json", record)
    jax.clear_caches()
    return {"setting": name, "condition": condition, "wall_seconds": wall,
            "exit_code": int(completed.returncode),
            "command_record": str(out / "runs" / condition / f"seed{RUN_SEED}_command.json")}


def stage_verify_train(name: str, condition: str) -> dict:
    s = SETTINGS[name]
    run_dir = _run_dir(name, condition, RUN_SEED)
    flags = _load_flags(run_dir / "flags.json")
    command_record = json.loads((setting_out(name) / "runs" / condition / f"seed{RUN_SEED}_command.json").read_text())
    baseline = _load_flags(_seed_flags_path(name, condition, 1))
    checkpoint_hashes = {}
    checkpoint_sizes = {}
    for step in STEPS:
        path = run_dir / f"params_{step}.pkl"
        if not path.is_file(): raise FileNotFoundError(f"checkpoint missing: {path}")
        checkpoint_hashes[str(step)] = _sha256(path)
        checkpoint_sizes[str(step)] = path.stat().st_size
    eval_csv = run_dir / "eval.csv"
    eval_lines = [line for line in eval_csv.read_text(errors="replace").splitlines() if line.strip()] if eval_csv.is_file() else []
    unexpected = {}
    allowed = {"seed", "run_group", "robomimic_cache_dir", "save_dir"}
    for key in sorted(set(baseline) | set(flags)):
        if baseline.get(key) != flags.get(key) and key not in allowed and key != "agent":
            unexpected[key] = {"seed1": baseline.get(key), "seed2": flags.get(key)}
    agent_unexpected = {}
    for key in sorted(set(baseline.get("agent", {})) | set(flags.get("agent", {}))):
        if baseline.get("agent", {}).get(key) != flags.get("agent", {}).get(key):
            agent_unexpected[key] = {"seed1": baseline.get("agent", {}).get(key),
                                     "seed2": flags.get("agent", {}).get(key)}
    diffs = {key: {"seed1": baseline.get(key), "seed2": flags.get(key)}
             for key in sorted(set(baseline) | set(flags)) if baseline.get(key) != flags.get(key)}
    pass_no_eval = (flags.get("eval_interval") == 0 and flags.get("eval_episodes") == 0
                    and flags.get("video_episodes") == 0 and len(eval_lines) <= 1)
    # DQC saves one header-only eval.csv before training, so allow zero or one nonempty line.
    train_csv = run_dir / "train.csv"
    train_rows = sum(1 for _ in train_csv.open(errors="replace")) - 1 if train_csv.is_file() else 0
    result = {"setting": name, "condition": condition, "run_dir": str(run_dir),
              "flags_path": str(run_dir / "flags.json"), "seed1_flags": str(_seed_flags_path(name, condition, 1)),
              "seed1_seed2_differences": diffs, "unexpected_top_level_differences": unexpected,
              "unexpected_agent_differences": agent_unexpected,
              "training_seed": flags.get("seed"), "offline_steps": flags.get("offline_steps"),
              "eval_interval": flags.get("eval_interval"), "eval_csv_nonempty_lines": len(eval_lines),
              "train_csv_rows": train_rows, "training_evaluation_disabled_passed": bool(pass_no_eval),
              "checkpoint_sha256": checkpoint_hashes, "checkpoint_bytes": checkpoint_sizes,
              "training_wall_seconds": command_record.get("training_wall_seconds"),
              "changed_arguments": command_record.get("all_changes"),
              "passed": bool(flags.get("seed") == RUN_SEED and flags.get("offline_steps") == 300000
                             and pass_no_eval and not unexpected and not agent_unexpected
                             and set(checkpoint_hashes) == {str(x) for x in STEPS})}
    _write(_gate_path(name, f"verify_train_{condition.lower()}"), result)
    # Stable record used by G4 and the report.
    _write(setting_out(name) / "runs" / condition / f"seed{RUN_SEED}" / "train_record.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]: raise RuntimeError(f"{name}/{condition}: training verification failed")
    return result


def stage_g4(name: str) -> dict:
    import numpy as np
    import jax
    s = SETTINGS[name]
    fields, data = _load_fields(name, attach_graph=True, attach_weights=True)
    meta = json.loads(s["search_meta"].read_text())
    paths = {key: _local_path(value) for key, value in meta["files"].items()}
    if s["task"] == "transport":
        raw_obs_path = s["search_meta"].parent.parent / "robomimic" / "observations.npy"
        search_obs = np.load(raw_obs_path, mmap_mode="r", allow_pickle=False)
    else:
        search_obs = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    loader_obs = np.asarray(fields["observations"], dtype=np.float32)
    costs = np.load(s["graph"] / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    graph_obs_path = s["graph"] / "geometry_observations.npy"
    graph_obs = np.load(graph_obs_path, mmap_mode="r", allow_pickle=False) if graph_obs_path.is_file() else None
    row_error = float(np.max(np.abs(np.asarray(search_obs, dtype=np.float64) - loader_obs.astype(np.float64))))
    graph_error = (float(np.max(np.abs(np.asarray(graph_obs, dtype=np.float64) - loader_obs.astype(np.float64))))
                   if graph_obs is not None and graph_obs.shape == loader_obs.shape else None)
    graph_run = _run_dir(name, "GRAPH", RUN_SEED)
    graph_flags = _load_flags(graph_run / "flags.json")
    graph_context = _make_template(graph_flags, fields)
    critic_agent = _restore(graph_run, graph_context["template"], 300_000)
    critic_hash = _tree_sha256(critic_agent.network.params["modules_action_critic"])
    critic_file = graph_run / "params_300000.pkl"
    train_record = json.loads((setting_out(name) / "runs/GRAPH" / f"seed{RUN_SEED}" / "train_record.json").read_text())
    expected_file_hash = train_record["checkpoint_sha256"]["300000"]
    expected_tree_hash = train_record.get("critic_tree_sha256")
    result = {"setting": name, "rows": int(len(loader_obs)), "search_rows": int(len(search_obs)),
              "cost_rows": int(len(costs)), "data_loader_shape": list(loader_obs.shape),
              "search_observation_shape": list(search_obs.shape),
              "search_vs_loader_max_abs_error": row_error, "graph_observation_shape": list(graph_obs.shape) if graph_obs is not None else None,
              "graph_vs_loader_max_abs_error": graph_error,
              "critic_checkpoint": str(critic_file), "critic_checkpoint_sha256": _sha256(critic_file),
              "expected_critic_checkpoint_sha256": expected_file_hash,
              "critic_tree_sha256": critic_hash, "training_critic_tree_sha256": expected_tree_hash,
              "passed": bool(len(loader_obs) == len(search_obs) == len(costs)
                             and row_error == 0.0 and _sha256(critic_file) == expected_file_hash
                             and (expected_tree_hash is None or critic_hash == expected_tree_hash))}
    _write(_gate_path(name, "g4"), result)
    del critic_agent, fields, data, graph_context
    gc.collect(); jax.clear_caches()
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]: raise RuntimeError(f"{name} G4 failed")
    return result


def _gpu_devices():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
                            capture_output=True, text=True, check=False)
    lines = [x.strip() for x in result.stdout.splitlines()[1:] if x.strip()]
    return {"returncode": result.returncode, "compute_processes": lines}


def stage_p0(name: str) -> dict:
    """Choose W using the measured P_main and P_w from the v2.1s1 P0 stage."""
    import psutil
    s = SETTINGS[name]
    source = ROOT / f"outputs/robomimic/{s['task']}_mh/v21s1/{s['variant']}/gates/p0.json"
    if s["task"] == "transport":
        source = ROOT / "outputs/robomimic/transport_mh/v21s1/mh300/gates/p0.json"
    prior = json.loads(source.read_text())
    cap = int(os.environ["V21S2_MEMORY_CAP_BYTES"])
    p_main = int(prior["P_main_bytes"])
    p_worker = int(prior["P_w_bytes"])
    physical = psutil.cpu_count(logical=False)
    w_raw = math.floor((0.7 * cap - p_main) / p_worker) if p_worker > 0 else 0
    workers = min(int(physical) - 2, w_raw) if physical and physical > 2 else 0
    result = {"setting": name, "label": s["label"], "source_measurement": str(source),
              "source_seed": 1, "P_main_bytes": p_main, "P_w_bytes": p_worker,
              "source_worker_rss_bytes_record_only": prior.get("worker_max_rss_bytes_record_only"),
              "physical_cores": physical, "W": workers, "memory_cap_bytes": cap,
              "formula": "min(physical_cores-2, floor((0.7*MemoryMax-P_main)/P_w))",
              "passed": bool(prior.get("passed") and physical and physical > 2 and workers >= 1)}
    _write(_gate_path(name, "p0"), result)
    if not result["passed"]:
        raise RuntimeError(f"{name} worker formula could not select W>=1: {result}")
    return result

def _selection_spec_equal(a: dict, b: dict) -> bool:
    left = [(int(x["decision"]), int(x["frame_start"]), int(x["selected_index"]), str(x["stage"]))
            for x in a.get("selection_trace", [])]
    right = [(int(x["decision"]), int(x["frame_start"]), int(x["selected_index"]), str(x["stage"]))
             for x in b.get("selection_trace", [])]
    return left == right


def stage_p1(name: str) -> dict:
    import jax
    import numpy as np
    if name not in ("can_wo20", "transport_mh300"):
        raise ValueError("P1 is prescribed only for Can WO20 and Transport MH 300")
    _require_gate(name, "g4")
    p0 = _require_gate(name, "p0")
    started = time.perf_counter()
    fields, data = _load_fields(name, attach_graph=True, attach_weights=True)
    context = _load_setting_context(name, seed=RUN_SEED)
    support = _load_support(name, data)
    info = _load_actor_for_eval(name, "GC", 50_000, context, need_critic=True)
    eval_id = "P1-GC-N32-50000"
    tasks = [{"eval_id": eval_id, "condition": "GC", "step": 50_000, "n": 32, "m": 8,
              "seed": seed, "max_frames": SETTINGS[name]["horizon"], "capture_action_trace": True,
              "capture_integration_state": True, "checkpoint_sha256": info["checkpoint_sha256"],
              "critic_checkpoint_step": 300_000, "critic_sha256": info["critic_sha256"]}
             for seed in range(4)]
    pool1 = _WorkerPool(name, 1)
    seq_started = time.perf_counter()
    sequential, seq_inf = pool1.run(tasks, {eval_id: info}, support)
    seq_wall = time.perf_counter() - seq_started
    seq_workers = pool1.close()
    w = int(p0["W"])
    poolw = _WorkerPool(name, w)
    par_started = time.perf_counter()
    parallel, par_inf = poolw.run(tasks, {eval_id: info}, support)
    par_wall = time.perf_counter() - par_started
    par_workers = poolw.close()
    left = {int(row["seed"]): row for row in sequential}
    right = {int(row["seed"]): row for row in parallel}
    comparisons = []
    for seed in range(4):
        a, b = left[seed], right[seed]
        at, bt = a.get("action_trace") or [], b.get("action_trace") or []
        state_a, state_b = a.get("final_integration_state"), b.get("final_integration_state")
        action_equal = len(at) == len(bt)
        action_diff = max((abs(float(x) - float(y)) for x, y in zip(at, bt)), default=0.0) if action_equal else None
        state_equal = state_a is not None and state_b is not None and len(state_a) == len(state_b)
        state_diff = max((abs(float(x) - float(y)) for x, y in zip(state_a, state_b)), default=0.0) if state_equal else None
        select_equal = _selection_spec_equal(a, b)
        passed = bool(a["success"] == b["success"] and a["length"] == b["length"]
                      and a["decision_count"] == b["decision_count"] and select_equal
                      and action_equal and action_diff == 0.0 and state_equal and state_diff <= 1e-9)
        comparisons.append({"seed": seed, "success_equal": a["success"] == b["success"],
                            "length_equal": a["length"] == b["length"],
                            "decision_count_equal": a["decision_count"] == b["decision_count"],
                            "selection_index_stage_frame_equal": select_equal,
                            "selection_decisions": len(a.get("selection_trace", [])),
                            "action_max_abs_diff": action_diff,
                            "integration_state_max_abs_diff": state_diff, "passed": passed})
    result = {"setting": name, "W": w, "n": 32, "m": 8,
              "sequential_episodes": len(sequential), "parallel_episodes": len(parallel),
              "W1_wall_seconds": seq_wall, "W_wall_seconds": par_wall,
              "W1_inference_seconds": seq_inf, "W_inference_seconds": par_inf,
              "W1_worker_memory": seq_workers, "W_worker_memory": par_workers,
              "comparisons": comparisons, "wall_seconds": time.perf_counter() - started,
              "passed": len(comparisons) == 4 and all(x["passed"] for x in comparisons)}
    _write(_gate_path(name, "p1"), result)
    del info, support, fields, data, context
    gc.collect(); jax.clear_caches()
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]: raise RuntimeError(f"{name} P1 failed")
    return result


def stage_screen(name: str, workers: int) -> dict:
    _require_gate(name, "p0")
    _require_gate(name, "g4")
    if name in ("can_wo20", "transport_mh300"):
        _require_gate(name, "p1")
    for condition in ("BC", "GRAPH"):
        _require_gate(name, f"verify_train_{condition.lower()}")
    specs = []
    for condition in ("BC", "GSR", "GC"):
        for step in STEPS:
            n = 32 if condition == "GC" else 1
            specs.append(_eval_spec(name, condition, step, n))
    return _evaluate_specs(name, "screen", specs, SCREEN_SEEDS, workers)


def _summarize(rows: list[dict]) -> dict:
    import numpy as np
    success = [int(x["length"]) for x in rows if x["success"]]
    return {"episodes": len(rows), "successes": len(success),
            "success_rate": len(success) / len(rows) if rows else None,
            "success_length_p50": float(np.median(success)) if success else None}


def stage_select(name: str) -> dict:
    path = setting_out(name) / "eval/screen/episodes.jsonl"
    rows = _read_jsonl(path)
    selection = {"setting": name, "conditions": {}}
    expected = set(SCREEN_SEEDS)
    for condition in ("BC", "GSR", "GC"):
        n = 32 if condition == "GC" else 1
        checkpoints = []
        for step in STEPS:
            eval_id = _eval_spec(name, condition, step, n)["eval_id"]
            subset = [x for x in rows if x["eval_id"] == eval_id]
            if len(subset) != 50 or {int(x["seed"]) for x in subset} != expected:
                raise RuntimeError(f"screening incomplete for {name}/{eval_id}: {len(subset)}")
            checkpoints.append({"step": step, "eval_id": eval_id, **_summarize(subset)})
        ranked = sorted(checkpoints, key=lambda x: (x["success_rate"], int(x["step"])), reverse=True)
        top3 = ranked[:3]
        selected_steps = {int(x["step"]) for x in top3}
        for row in checkpoints: row["selected"] = int(row["step"]) in selected_steps
        selection["conditions"][condition] = {"checkpoints": checkpoints, "top3": top3,
            "top3_mean_success_rate": sum(x["success_rate"] for x in top3) / 3.0}
    selection["passed"] = True
    _write(setting_out(name) / "eval/screen/selection.json", selection)
    if name == "square_wo50":
        # The specification asks for a remaining-time estimate after the
        # Square training and first screening stage, using v2.1s1 measurements.
        out = setting_out(name)
        screen_resources = json.loads((out / "eval/screen/resources.json").read_text())
        square_train = {}
        for condition in ("BC", "GRAPH"):
            command_path = out / "runs" / condition / f"seed{RUN_SEED}_command.json"
            square_train[condition] = json.loads(command_path.read_text())["training_wall_seconds"]
        square_screen_rate = float(screen_resources["episodes_per_second"])
        if square_screen_rate <= 0:
            raise RuntimeError("Square screening did not produce a positive episode rate")
        # Fixed references are the v2.1s1 report's measured stage walls.
        reference = {
            "square_select_seconds": 0.19,
            "square_summary_seconds": 0.11,
            "transport_bc_training_seconds": 578.23,
            "transport_bc_verify_seconds": 0.27,
            "transport_graph_training_seconds": 1366.66,
            "transport_graph_verify_seconds": 0.87,
            "transport_b0_seconds": 22.51,
            "transport_g4_seconds": 8.42,
            "transport_screen_seconds": 3058.99,
            "transport_select_seconds": 0.18,
            "transport_final_seconds": 1088.64,
            "transport_summary_seconds": 0.17,
        }
        remaining = {
            "square_final_750_episodes_seconds": 750.0 / square_screen_rate,
            **reference,
        }
        remaining["total_seconds"] = sum(remaining.values())
        intermediate = {
            "setting": name,
            "stage": "after_square_training_and_first_screening",
            "square_training_wall_seconds": square_train,
            "square_screening": {
                "episodes": screen_resources["expected_episodes"],
                "wall_seconds": screen_resources["wall_seconds"],
                "episodes_per_second": square_screen_rate,
            },
            "remaining_time_estimate": {
                "seconds": remaining,
                "source": "v2.1s1 measured stage walls from docs/reports/v2.1s1_seed1.md; Square final projected at the v2.1s2 Square screening rate",
                "total_seconds": remaining["total_seconds"],
            },
            "selection": selection,
        }
        _write(out / "intermediate_summary.json", intermediate)
    print(json.dumps(selection, indent=2), flush=True)
    return selection


def stage_final(name: str, workers: int) -> dict:
    _require_gate(name, "p0"); _require_gate(name, "g4")
    if name in ("can_wo20", "transport_mh300"): _require_gate(name, "p1")
    selection_path = setting_out(name) / "eval/screen/selection.json"
    selection = json.loads(selection_path.read_text())
    specs = []
    for condition in ("BC", "GSR"):
        for row in selection["conditions"][condition]["top3"]:
            specs.append(_eval_spec(name, condition, int(row["step"]), 1))
    graph_steps = [int(row["step"]) for row in selection["conditions"]["GC"]["top3"]]
    for n in (32, 4, 8):
        for step in graph_steps: specs.append(_eval_spec(name, "GC", step, n))
    return _evaluate_specs(name, "final", specs, FINAL_SEEDS, workers)


def stage_setting_summary(name: str) -> dict:
    out = setting_out(name)
    selection = json.loads((out / "eval/screen/selection.json").read_text())
    previous_summary_path = out / "intermediate_summary.json"
    previous_summary = json.loads(previous_summary_path.read_text()) if previous_summary_path.is_file() else {}
    final_rows = _read_jsonl(out / "eval/final/episodes.jsonl")
    result = {"setting": name, "label": SETTINGS[name]["label"], "selection": selection,
              "final_evaluations": {},
              "remaining_time_estimate_after_square_screen": previous_summary.get("remaining_time_estimate")}
    for condition in ("BC", "GSR"):
        for row in selection["conditions"][condition]["top3"]:
            eval_id = _eval_spec(name, condition, int(row["step"]), 1)["eval_id"]
            subset = [x for x in final_rows if x["eval_id"] == eval_id]
            result["final_evaluations"][eval_id] = _summarize(subset)
    for n in (32, 4, 8):
        for row in selection["conditions"]["GC"]["top3"]:
            eval_id = _eval_spec(name, "GC", int(row["step"]), n)["eval_id"]
            subset = [x for x in final_rows if x["eval_id"] == eval_id]
            result["final_evaluations"][eval_id] = _summarize(subset)
    result["passed"] = all(x["episodes"] == 50 for x in result["final_evaluations"].values())
    _write(out / "intermediate_summary.json", result)
    print(json.dumps({"setting": name, "passed": result["passed"],
                      "top3": {k: [x["step"] for x in v["top3"]] for k, v in selection["conditions"].items()},
                      "final_evaluations": result["final_evaluations"]}, indent=2), flush=True)
    return result


def main() -> int:
    global RUN_SEED, OUTPUT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("b0", "p0", "train", "verify-train", "g4", "p1",
                                           "screen", "select", "final", "summary"))
    parser.add_argument("--setting", choices=tuple(SETTINGS), required=True)
    parser.add_argument("--seed", type=int, default=RUN_SEED)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--condition", choices=("BC", "GRAPH"))
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.seed != 2:
        parser.error("this v2.1s2 run requires --seed 2")
    RUN_SEED = args.seed
    OUTPUT_ROOT = args.output_root.expanduser().resolve()
    expected_output_root = (ROOT / "outputs/robomimic").resolve()
    if OUTPUT_ROOT != expected_output_root:
        parser.error(f"--output-root must be {expected_output_root}")
    if args.stage in ("screen", "final"):
        worker_formula = stage_p0(args.setting)
        if args.workers is not None and int(args.workers) != int(worker_formula["W"]):
            parser.error(f"workers are fixed by the v2.1s1 P0 formula at W={worker_formula['W']}")
        args.workers = int(worker_formula["W"])
        _write(setting_out(args.setting) / "eval" / args.stage / "worker_formula.json", worker_formula)
    if args.stage == "b0": result = stage_b0(args.setting)
    elif args.stage == "p0": result = stage_p0(args.setting)
    elif args.stage == "train":
        if args.condition is None: parser.error("train requires --condition")
        result = stage_train(args.setting, args.condition)
    elif args.stage == "verify-train":
        if args.condition is None: parser.error("verify-train requires --condition")
        result = stage_verify_train(args.setting, args.condition)
    elif args.stage == "g4": result = stage_g4(args.setting)
    elif args.stage == "p1": result = stage_p1(args.setting)
    elif args.stage == "screen":
        if args.workers is None: parser.error("screen requires a worker formula")
        result = stage_screen(args.setting, args.workers)
    elif args.stage == "select": result = stage_select(args.setting)
    elif args.stage == "final":
        if args.workers is None: parser.error("final requires a worker formula")
        result = stage_final(args.setting, args.workers)
    elif args.stage == "summary": result = stage_setting_summary(args.setting)
    else: return 2
    return 0 if result.get("passed", True) else 4


if __name__ == "__main__":
    raise SystemExit(main())
