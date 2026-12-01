#!/usr/bin/env python3
"""v2.1.1b Square fine-manipulation candidate and verifier experiment."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(os.environ.get("GRAPHCRITIC_ROOT", Path(__file__).resolve().parents[1])).resolve()
for _path in (ROOT, ROOT / "third_party/qc", ROOT / "third_party/fql", ROOT / "third_party/dqc"):
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
for _path in (ROOT, ROOT / "third_party/qc", ROOT / "third_party/fql", ROOT / "third_party/dqc"):
    sys.path.insert(0, str(_path))

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import psutil

from v21b_local_rate_graph import _component_distances, _component_state
from graphcritic.envs.robomimic import make_dqc_absorbing_goal_arrays

OUT = ROOT / "outputs/robomimic/square_mh/v2.1.1b"
SOURCE = Path.home() / ".robomimic/square/mh/low_dim_v15.hdf5"
SUBSET = ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"
GRAPH = ROOT / "outputs/robomimic/square_mh/v21b/graph"
RUN_ROOT = ROOT / "outputs/robomimic/square_mh/v21e/runs/GRAPH/seed0"
EXPECTED_SOURCE = "da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d"
EXPECTED_SUBSET = "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515"
EXPECTED_GSR = "fb486e523cb15823bdd6a27b2939fe0c47bdb6893a6d70b92e85b274be2c446c"
EXPECTED_ACTOR_PARAMS = 3_966_064
EXPECTED_CRITIC_SHA = "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3"
ROLLOUT_SEEDS = tuple(range(3000, 3050))
OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
COMPONENTS = ("eef_position", "eef_rotation", "gripper", "object_position",
              "object_rotation", "eef_relative_object_position")
GROUP_ORDER = ("D-P", "D-C", "R-P", "R-C")
GROUP_COUNTS = {"D-P": 400, "D-C": 100, "R-P": 400, "R-C": 100}
MODEL_NAMES = ("V-MLP", "V-LR", "S-LR")


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _state_array_path(manifest: dict, name: str) -> Path:
    path = Path(manifest["state_arrays"][name])
    return path if path.is_absolute() else ROOT / path


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(array) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def _tree_sha256(tree) -> str:
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _run_dir() -> Path:
    candidates = sorted(
        path.parent for path in RUN_ROOT.rglob("flags.json")
        if all((path.parent / f"params_{step}.pkl").is_file() for step in (50_000, 300_000))
    )
    if len(candidates) != 1:
        raise RuntimeError(f"expected one Square GRAPH run with 50k and 300k checkpoints; found {candidates}")
    return candidates[0]


def _load_agent():
    import flax
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent
    from utils.robomimic import (
        attach_bc_weights, attach_graph_targets, default_graph_bc_weights_path,
        load_robomimic_fields,
    )

    run_dir = _run_dir()
    flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    fields, data = load_robomimic_fields("square", str(SUBSET),
                                         protocol=flags.get("robomimic_protocol", "absorbing_goal"),
                                         dataset_type="mh")
    if flags["critic_mode"] == "graph":
        attach_graph_targets(fields, GRAPH / "graph_targets.npz", data.dataset_id,
                             horizon=5, gamma=0.995)
        attach_bc_weights(fields, default_graph_bc_weights_path("square"), data.dataset_id)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(0, sample, config)
    actor_agent = restore_agent(agent, str(run_dir), 50_000)
    critic_agent = restore_agent(agent, str(run_dir), 300_000)

    actor_params = flax.core.unfreeze(actor_agent.network.params)
    critic_params = flax.core.unfreeze(critic_agent.network.params)
    for key in ("modules_action_critic", "modules_target_action_critic"):
        if key in critic_params:
            actor_params[key] = critic_params[key]
    if isinstance(actor_agent.network.params, flax.core.FrozenDict):
        actor_params = flax.core.freeze(actor_params)
    actor_agent = actor_agent.replace(network=actor_agent.network.replace(params=actor_params))
    critic_hash = _tree_sha256(critic_params["modules_action_critic"])
    installed_hash = _tree_sha256(actor_params["modules_action_critic"])
    if critic_hash != installed_hash:
        raise ValueError("replaced action critic does not match the 300k checkpoint")
    if critic_hash != EXPECTED_CRITIC_SHA:
        raise ValueError(f"300k action critic hash mismatch: {critic_hash}")
    return actor_agent, flags, run_dir, data, critic_hash


def _repo_state_gate() -> dict:
    import subprocess

    repositories = {
        "root": (ROOT, "v2.1.1b"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    rows = {}
    for name, (repo, branch) in repositories.items():
        current = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"], text=True).strip()
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
        branch_ok = current == branch
        rows[name] = {"path": str(repo), "branch": current, "head": head, "dirty": dirty,
                      "passed": bool(branch_ok and not dirty)}
    root_head = repositories["root"][0]
    for path in ("third_party/qc", "third_party/fql", "third_party/dqc"):
        pointer = subprocess.check_output(["git", "-C", str(root_head), "rev-parse", f"HEAD:{path}"],
                                           text=True).strip()
        actual = subprocess.check_output(["git", "-C", str(root_head / path), "rev-parse", "HEAD"],
                                          text=True).strip()
        rows[path] = {"root_pointer": pointer, "head": actual, "passed": pointer == actual}
    rows["root_has_040e636"] = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "040e636", "HEAD"],
        check=False,
    ).returncode == 0
    rows["dqc_has_be94481"] = subprocess.run(
        ["git", "-C", str(ROOT / "third_party/dqc"), "merge-base", "--is-ancestor", "be94481", "HEAD"],
        check=False,
    ).returncode == 0
    rows["fql_is_e8cd16e"] = subprocess.check_output(
        ["git", "-C", str(ROOT / "third_party/fql"), "rev-parse", "HEAD"], text=True
    ).strip().startswith("e8cd16e")
    rows["passed"] = bool(
        all(rows[name]["passed"] for name in ("root", "qc", "fql", "dqc",
                                              "third_party/qc", "third_party/fql", "third_party/dqc"))
        and rows["root_has_040e636"] and rows["dqc_has_be94481"] and rows["fql_is_e8cd16e"]
    )
    return rows


def stage_g0() -> int:
    result = {"schema_version": "robomimic_v211b_g0_v1", "repositories": _repo_state_gate(),
              "paths": {"source": str(SOURCE.resolve()), "subset": str(SUBSET.resolve()),
                        "graph": str(GRAPH.resolve()), "run_root": str(RUN_ROOT.resolve())}}
    if not result["repositories"]["passed"]:
        _write(OUT / "gates/g0.json", result)
        print(json.dumps(result, indent=2), flush=True)
        return 4
    required_graph = ("components.npy", "local_radii.npy", "node_rows.npy", "node_demos.npy",
                      "cost_steps.npy", "graph_targets.npz", "graph_targets.json",
                      "gsr_retrieval_weights.npy", "gsr_retrieval_weights.json")
    missing = [name for name in required_graph if not (GRAPH / name).is_file()]
    subset_hash = _sha_file(SUBSET) if SUBSET.is_file() else None
    source_hash = _sha_file(SOURCE) if SOURCE.is_file() else None
    weights_meta = json.loads((GRAPH / "gsr_retrieval_weights.json").read_text(encoding="utf-8")) \
        if (GRAPH / "gsr_retrieval_weights.json").is_file() else {}
    gsr = np.load(GRAPH / "gsr_retrieval_weights.npy", mmap_mode="r", allow_pickle=False) \
        if (GRAPH / "gsr_retrieval_weights.npy").is_file() else None
    gsr_hash = _array_sha(gsr) if gsr is not None else None
    result.update({
        "source_sha256": source_hash, "source_expected_sha256": EXPECTED_SOURCE,
        "subset_sha256": subset_hash, "subset_expected_sha256": EXPECTED_SUBSET,
        "graph_missing_files": missing, "gsr_weights_content_sha256": gsr_hash,
        "gsr_weights_expected_sha256": EXPECTED_GSR,
        "run_dir": None, "checkpoints": {},
    })
    if not missing and source_hash == EXPECTED_SOURCE and subset_hash == EXPECTED_SUBSET \
            and gsr_hash == EXPECTED_GSR and weights_meta.get("weights_content_sha256") == EXPECTED_GSR:
        actor, flags, run_dir, data, critic_hash = _load_agent()
        actor_params = actor.ema_actor_params
        actor_count = int(sum(np.prod(np.shape(leaf), dtype=np.int64)
                              for leaf in jax.tree_util.tree_leaves(actor_params)))
        result["run_dir"] = str(run_dir.resolve())
        result["flags_actor_type"] = flags.get("agent", {}).get("actor_type")
        result["actor_parameter_count"] = actor_count
        result["actor_parameter_count_expected"] = EXPECTED_ACTOR_PARAMS
        result["critic_300k_modules_action_critic_sha256"] = critic_hash
        for step in (50_000, 300_000):
            checkpoint = run_dir / f"params_{step}.pkl"
            result["checkpoints"][str(step)] = {
                "path": str(checkpoint.resolve()), "exists": checkpoint.is_file(),
                "sha256": _sha_file(checkpoint),
            }
        result["passed"] = bool(
            result["repositories"]["passed"] and source_hash == EXPECTED_SOURCE
            and subset_hash == EXPECTED_SUBSET and not missing and gsr_hash == EXPECTED_GSR
            and weights_meta.get("weights_content_sha256") == EXPECTED_GSR
            and flags.get("agent", {}).get("actor_type") == "adaln_zero"
            and actor_count == EXPECTED_ACTOR_PARAMS and critic_hash == EXPECTED_CRITIC_SHA
            and all(item["exists"] for item in result["checkpoints"].values())
        )
        del actor, data
    else:
        result["passed"] = False
    _write(OUT / "gates/g0.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def _load_graph_and_data():
    from utils.robomimic import load_robomimic_fields

    fields, data = load_robomimic_fields("square", str(SUBSET), protocol="absorbing_goal", dataset_type="mh")
    components = np.load(GRAPH / "components.npy", mmap_mode="r", allow_pickle=False)
    radii = np.load(GRAPH / "local_radii.npy", mmap_mode="r", allow_pickle=False)
    node_rows = np.load(GRAPH / "node_rows.npy", mmap_mode="r", allow_pickle=False)
    node_demos = np.load(GRAPH / "node_demos.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    if components.shape[1] != 18 or radii.shape != (len(components), 6):
        raise ValueError("unexpected v2.1b graph component/radius shape")
    medians = np.median(np.asarray(radii), axis=0)
    if np.any(~np.isfinite(medians)) or np.any(medians <= 0):
        raise ValueError("v2.1b radii medians must be finite and positive")
    node_loss = np.sum(np.log(np.asarray(radii, dtype=np.float64) / medians[None, :]), axis=1)
    loss_threshold = float(np.quantile(node_loss, 0.25))
    node_fine = node_loss <= loss_threshold
    errors = {}
    probe_n = min(512, len(node_rows))
    probe_rows = np.asarray(node_rows[:probe_n], dtype=np.int64)
    target = np.asarray(components[:probe_n], dtype=np.float64)
    for order in ("xyzw", "wxyz"):
        candidate = _component_state("square", np.asarray(data.observations[probe_rows]),
                                     "xyzw", order)
        errors[order] = float(np.mean(np.abs(candidate - target)))
    eef_order = min(errors, key=errors.get)
    if errors[eef_order] > 1e-5:
        raise ValueError(f"could not match graph quaternion convention: {errors}")
    return {
        "fields": fields, "data": data, "components": components, "radii": radii,
        "node_rows": node_rows, "node_demos": node_demos, "costs": costs,
        "medians": medians, "node_loss": node_loss, "loss_threshold": loss_threshold,
        "node_fine": node_fine, "eef_order": eef_order, "eef_order_errors": errors,
    }


def _map_components(query_components: np.ndarray, graph: dict, *, batch_size: int = 16) -> dict:
    queries = np.asarray(query_components, dtype=np.float64)
    nodes = graph["components"]
    radii = graph["radii"]
    costs = np.asarray(graph["costs"][graph["node_rows"]], dtype=np.float64)
    count, node_count = len(queries), len(nodes)
    nearest = np.empty(count, dtype=np.int64)
    min_rho = np.empty(count, dtype=np.float64)
    acceptable_cost = np.full(count, np.inf, dtype=np.float64)
    for lo in range(0, count, batch_size):
        hi = min(count, lo + batch_size)
        block = queries[lo:hi]
        x = np.concatenate((np.asarray(nodes), block), axis=0)
        ids = np.arange(len(block), dtype=np.int64) + node_count
        i = np.repeat(ids, node_count)
        j = np.tile(np.arange(node_count, dtype=np.int64), len(block))
        distances = _component_distances("square", x, i, j).reshape(len(block), node_count, 6)
        rho = np.max(distances / radii[None, :, :], axis=2)
        local_nearest = np.argmin(rho, axis=1)
        rows = np.arange(len(block), dtype=np.int64)
        nearest[lo:hi] = local_nearest
        min_rho[lo:hi] = rho[rows, local_nearest]
        accepted = rho <= 1.0
        masked = np.where(accepted, costs[None, :], np.inf)
        acceptable_cost[lo:hi] = np.min(masked, axis=1)
    return {
        "nearest_node": nearest, "min_rho": min_rho,
        "graph_on": min_rho <= 1.0,
        "acceptable_cost": acceptable_cost,
        "fine_candidate": graph["node_fine"][nearest],
        "mapped_node_loss": graph["node_loss"][nearest],
        "start_cost": costs[nearest],
    }


def _map_observations(observations: np.ndarray, graph: dict, *, batch_size: int = 16) -> dict:
    obs = np.asarray(observations, dtype=np.float64)
    components = _component_state("square", obs, "xyzw", graph["eef_order"])
    return _map_components(components, graph, batch_size=batch_size)


def _success_info(info) -> bool:
    if not isinstance(info, dict):
        return False
    if float(info.get("success", 0.0) or 0.0) > 0:
        return True
    return any(_success_info(value) for value in info.values() if isinstance(value, dict))


def _step_terminal_reason(env, success: bool, terminated: bool, truncated: bool):
    if success:
        return "success"
    if truncated or int(getattr(env, "t", -1)) >= 400:
        return "horizon"
    if terminated:
        return "terminated"
    return None


def _make_env():
    from utils.robomimic import make_robomimic_env

    env = make_robomimic_env("square", seed=0, dataset_type="mh", dataset_path=str(SUBSET))
    env.reset()
    return env


def _reconstruct_gripper_current_action(actions: np.ndarray) -> np.ndarray:
    current_action = np.zeros(1, dtype=np.float64)
    step = np.asarray([-1.0, 1.0], dtype=np.float64) * 0.2
    for action in actions:
        current_action = np.clip(
            current_action + step * np.sign(float(np.asarray(action)[6])), -1.0, 1.0
        )
    return current_action


def _mujoco_parts(env):
    import mujoco

    sim = env.env.env.sim
    model = sim.model._model
    data = sim.data._data
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    return mujoco, model, data, state_spec


def _get_mujoco_integration_state(env) -> np.ndarray:
    mujoco, model, data, state_spec = _mujoco_parts(env)
    state = np.empty(mujoco.mj_stateSize(model, state_spec), dtype=np.float64)
    mujoco.mj_getState(model, data, state, state_spec)
    return state


def _set_mujoco_integration_state(env, state: np.ndarray) -> None:
    mujoco, model, data, state_spec = _mujoco_parts(env)
    state_buffer = np.array(state, dtype=np.float64, copy=True, order="C")
    mujoco.mj_setState(model, data, state_buffer, state_spec)


def _pack_gripper_current_action(action: np.ndarray) -> tuple[np.ndarray, int]:
    value = np.asarray(action, dtype=np.float64).reshape(-1)
    if len(value) > 2:
        raise ValueError(f"unexpected PandaGripper current_action shape {value.shape}")
    packed = np.zeros(2, dtype=np.float64)
    packed[:len(value)] = value
    return packed, len(value)


def _unpack_gripper_current_action(packed: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(packed, dtype=np.float64)[:int(size)].copy()


def _panda_gripper(env):
    robot = env.env.env.robots[0]
    if len(robot.arms) != 1:
        raise RuntimeError(f"expected one Panda arm, found {robot.arms}")
    return robot.gripper[robot.arms[0]]


def _force_wrapper_observation(env) -> np.ndarray:
    observation = env.env.get_observation()
    return np.concatenate(
        [np.asarray(observation[key], dtype=np.float32) for key in OBS_KEYS], axis=-1
    )


def _force_until_stable(env, max_updates: int = 4) -> dict:
    observations = []
    stable = False
    for _ in range(max_updates):
        observations.append(_force_wrapper_observation(env))
        if len(observations) >= 2 and np.array_equal(observations[-2], observations[-1]):
            stable = True
            break
    first = observations[0]
    final = observations[-1]
    return {
        "observation": final,
        "stable": stable,
        "updates": len(observations),
        "first_vs_stable_block_errors": _g1_block_errors(first, final),
        "observations": observations,
    }


def _set_reset_observable_phase(env) -> float:
    native = env.env.env
    _, model, _, _ = _mujoco_parts(env)
    timestep = float(model.opt.timestep)
    for observable in native._observables.values():
        observable._time_since_last_sample = timestep
        observable._sampled = True
    return timestep


def _finish_snapshot_preparation(env) -> dict:
    forced = _force_until_stable(env, max_updates=4)
    phase_timestep = _set_reset_observable_phase(env)
    gripper_action = np.asarray(_panda_gripper(env).current_action).copy()
    wrapper_state = np.asarray(
        [int(env.t), float(env.episode_return), int(env.episode_length)], dtype=np.float64
    )
    return {
        "mujoco_state": _get_mujoco_integration_state(env),
        "gripper_current_action": gripper_action,
        "wrapper_state": wrapper_state,
        "forced_observation": forced["observation"],
        "observation_stable": forced["stable"],
        "observation_update_count": forced["updates"],
        "first_vs_stable_block_errors": forced["first_vs_stable_block_errors"],
        "observable_phase_timestep": phase_timestep,
    }


def _prepare_demo_snapshot(env, demo: str, frame: int) -> dict:
    with h5py.File(SOURCE, "r") as source:
        group = source[f"data/{demo}"]
        sim_state = np.asarray(group["states"][int(frame)])
        actions = np.asarray(group["actions"][:int(frame)])
    env.env.reset_to({"states": sim_state})
    mujoco, model, data, _ = _mujoco_parts(env)
    data.qacc_warmstart[:] = 0.0
    gripper_action = _reconstruct_gripper_current_action(actions)
    _panda_gripper(env).current_action = gripper_action.copy()
    env.t = int(frame)
    env.episode_return = 0
    env.episode_length = 0
    mujoco.mj_forward(model, data)
    return _finish_snapshot_preparation(env)


def _prepare_rollout_snapshot(env, row: dict) -> dict:
    _set_mujoco_integration_state(env, row["mujoco_state"])
    _panda_gripper(env).current_action = np.asarray(row["gripper_current_action"]).copy()
    wrapper = np.asarray(row["wrapper_state"], dtype=np.float64)
    env.t = int(wrapper[0])
    env.episode_return = float(wrapper[1])
    env.episode_length = int(wrapper[2])
    mujoco, model, data, _ = _mujoco_parts(env)
    mujoco.mj_forward(model, data)
    return _finish_snapshot_preparation(env)


def _deepcopy_env(env, *, state_id: str, clone_label: str,
                  error_path: Path | None = None):
    """Clone the complete wrapper state while sharing only the immutable MjModel."""
    sim = env.env.env.sim
    memo = {id(sim.model._model): sim.model._model, id(sim.model): sim.model}
    started = time.perf_counter()
    rss_before = int(psutil.Process().memory_info().rss)
    try:
        clone = copy.deepcopy(env, memo)
    except Exception as error:
        chain = []
        current = error
        while current is not None:
            chain.append({"type": type(current).__name__, "message": str(current)})
            current = current.__cause__ or current.__context__
        object_paths = {}
        objects = {
            "env": env,
            "env.env": getattr(env, "env", None),
            "env.env.env": getattr(getattr(env, "env", None), "env", None),
            "env.env.env.sim": getattr(getattr(getattr(env, "env", None), "env", None), "sim", None),
            "env.env.env.sim.model": getattr(sim, "model", None),
            "env.env.env.sim.model._model": getattr(sim.model, "_model", None),
            "env.env.env.sim.data": getattr(sim, "data", None),
            "env.env.env.sim.data._data": getattr(sim.data, "_data", None),
            "env.env.env.robots": getattr(env.env.env, "robots", None),
            "env.env.env.robots[0]": (env.env.env.robots[0] if getattr(env.env.env, "robots", None) else None),
        }
        for path, value in objects.items():
            object_paths[path] = None if value is None else {
                "type": f"{type(value).__module__}.{type(value).__qualname__}",
                "repr": repr(value)[:500],
            }
        error_text = " ".join(item["message"] for item in chain).lower()
        causal_object_paths = [
            path for path, value in object_paths.items()
            if value is not None and type(objects[path]).__name__.lower() in error_text
        ]
        record = {
            "schema_version": "robomimic_v211b_deepcopy_error_v1",
            "state_id": state_id,
            "clone_label": clone_label,
            "exception": {"type": type(error).__name__, "message": str(error)},
            "cause_chain": chain,
            "causal_object_paths": causal_object_paths,
            "causal_object_candidates": object_paths,
        }
        target = error_path or OUT / "gates/g1_deepcopy_error_rev5.json"
        _write(target, record)
        raise
    elapsed = time.perf_counter() - started
    rss_after = int(psutil.Process().memory_info().rss)
    return clone, {"seconds": elapsed, "rss_before_bytes": rss_before,
                   "rss_after_bytes": rss_after,
                   "rss_delta_bytes": rss_after - rss_before}


def _episode_npz(seed: int) -> Path:
    return OUT / "rollouts" / f"episode_{seed}.npz"


def stage_r1() -> int:
    if not json.loads((OUT / "gates/g0.json").read_text(encoding="utf-8"))["passed"]:
        raise RuntimeError("G0 must pass before R1")
    import jax
    import jax.numpy as jnp

    actor, flags, run_dir, _, _ = _load_agent()
    env = _make_env()
    OUT.joinpath("rollouts").mkdir(parents=True, exist_ok=True)
    summaries = []
    try:
        for seed in ROLLOUT_SEEDS:
            obs, _ = env.reset(options={"seed": int(seed)})
            key_stream = jax.random.PRNGKey(int(seed))
            observation_rows, next_observation_rows, action_rows, success_rows = [], [], [], []
            decision_obs, decision_states, decision_frames, decision_starts = [], [], [], []
            decision_mujoco_states, decision_gripper_actions = [], []
            decision_gripper_action_sizes, decision_wrapper_states = [], []
            done = False
            info = {}
            while not done and len(action_rows) < 400:
                decision_obs.append(np.asarray(obs, dtype=np.float32).copy())
                decision_states.append(np.asarray(env.env.get_state()["states"]).copy())
                decision_frames.append(int(env.t))
                decision_starts.append(len(action_rows))
                decision_mujoco_states.append(_get_mujoco_integration_state(env))
                packed_gripper, gripper_size = _pack_gripper_current_action(
                    _panda_gripper(env).current_action
                )
                decision_gripper_actions.append(packed_gripper)
                decision_gripper_action_sizes.append(gripper_size)
                decision_wrapper_states.append(np.asarray([int(env.t), 0.0, 0.0], dtype=np.float64))
                key_stream, sample_key = jax.random.split(key_stream)
                chunk = np.asarray(jax.device_get(actor.sample_actions(
                    observations=jnp.asarray(obs, dtype=jnp.float32), goals=None,
                    seed=sample_key, best_of_n_override=1,
                )), dtype=np.float32).reshape(5, 7)
                for action in chunk:
                    if done or len(action_rows) >= 400:
                        break
                    action = np.clip(action, -1.0, 1.0).astype(np.float32)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    success = bool(float(reward) > 0.0 or _success_info(info))
                    observation_rows.append(np.asarray(obs, dtype=np.float32))
                    next_observation_rows.append(np.asarray(next_obs, dtype=np.float32))
                    action_rows.append(action.copy())
                    success_rows.append(success)
                    obs = next_obs
                    done = bool(terminated or truncated)
            arrays = {
                "observations": np.asarray(observation_rows, dtype=np.float32),
                "next_observations": np.asarray(next_observation_rows, dtype=np.float32),
                "actions": np.asarray(action_rows, dtype=np.float32),
                "success": np.asarray(success_rows, dtype=np.bool_),
                "decision_observations": np.asarray(decision_obs, dtype=np.float32),
                "decision_states": np.asarray(decision_states),
                "decision_wrapper_frames": np.asarray(decision_frames, dtype=np.int32),
                "decision_action_starts": np.asarray(decision_starts, dtype=np.int32),
                "decision_mujoco_integration_states": np.asarray(decision_mujoco_states,
                                                                  dtype=np.float64),
                "decision_gripper_current_actions": np.asarray(decision_gripper_actions,
                                                                dtype=np.float64),
                "decision_gripper_current_action_sizes": np.asarray(decision_gripper_action_sizes,
                                                                    dtype=np.int8),
                "decision_wrapper_states": np.asarray(decision_wrapper_states, dtype=np.float64),
                "reset_seed": np.asarray(seed, dtype=np.int32),
                "checkpoint_step": np.asarray(50_000, dtype=np.int32),
                "horizon": np.asarray(400, dtype=np.int32),
            }
            np.savez_compressed(_episode_npz(seed), **arrays)
            summary = {
                "reset_seed": int(seed), "frames": len(action_rows),
                "success": bool(any(success_rows)), "success_frames": int(sum(success_rows)),
                "decision_states": len(decision_frames), "npz": str(_episode_npz(seed).relative_to(ROOT)),
            }
            summaries.append(summary)
            print(json.dumps(summary, sort_keys=True), flush=True)
    finally:
        env.close()
    record = {
        "schema_version": "robomimic_v211b_r1_v1", "checkpoint_step": 50_000,
        "critic_step": 300_000, "critic_sha256": _tree_sha256(actor.network.params["modules_action_critic"]),
        "actor_type": flags.get("agent", {}).get("actor_type"), "run_dir": str(run_dir.resolve()),
        "seeds": list(ROLLOUT_SEEDS), "episodes": summaries,
        "episode_count": len(summaries), "success_count": int(sum(row["success"] for row in summaries)),
        "success_rate": float(np.mean([row["success"] for row in summaries])) if summaries else None,
        "mujoco_version": __import__("mujoco").__version__,
        "mujoco_state_spec": "mjSTATE_INTEGRATION",
        "saved_decision_state_fields": [
            "mujoco_integration_state", "gripper_current_action", "wrapper_state",
        ],
    }
    _write(OUT / "rollouts/r1.json", record)
    return 0 if len(summaries) == 50 else 4


def _demo_nodes(graph: dict, *, outside_quality: set[str] | None = None,
                max_frame: int | None = 375, min_frame: int = 5) -> list[dict]:
    data = graph["data"]
    names = list(data.demo_names)
    offsets = np.asarray(data.demo_offsets, dtype=np.int64)
    with h5py.File(SOURCE, "r") as source:
        with h5py.File(SUBSET, "r") as subset:
            subset_names = {name for name in subset["data"].keys()}
        quality = {}
        masks = {q: [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                     for x in source[f"mask/{q}"][:]] for q in ("better", "okay", "worse")}
        for q, ids in masks.items():
            quality.update({name: q for name in ids})
        rows = []
        for node_idx, (row_raw, demo_raw) in enumerate(zip(graph["node_rows"], graph["node_demos"], strict=True)):
            row, demo = int(row_raw), int(demo_raw)
            name = names[demo]
            frame = row - int(offsets[demo])
            if frame < min_frame:
                continue
            if max_frame is not None and frame > max_frame:
                continue
            if outside_quality is not None and (name in subset_names or quality.get(name) not in outside_quality):
                continue
            rows.append({
                "node_index": node_idx, "row": row, "demo_index": demo, "demo": name,
                "frame": frame, "quality": quality.get(name),
            })
    return rows


def _rollout_decisions(*, max_frame: int | None = 375):
    rows = []
    for seed in ROLLOUT_SEEDS:
        path = _episode_npz(seed)
        with np.load(path, allow_pickle=False) as episode:
            observations = np.asarray(episode["decision_observations"], dtype=np.float32)
            states = np.asarray(episode["decision_states"])
            frames = np.asarray(episode["decision_wrapper_frames"], dtype=np.int32)
            starts = np.asarray(episode["decision_action_starts"], dtype=np.int32)
            mujoco_states = np.asarray(episode["decision_mujoco_integration_states"], dtype=np.float64)
            gripper_actions = np.asarray(episode["decision_gripper_current_actions"], dtype=np.float64)
            gripper_sizes = np.asarray(episode["decision_gripper_current_action_sizes"], dtype=np.int8)
            wrapper_states = np.asarray(episode["decision_wrapper_states"], dtype=np.float64)
            success = np.asarray(episode["success"], dtype=np.bool_)
            for idx in range(len(frames)):
                if max_frame is not None and int(frames[idx]) > max_frame:
                    continue
                rows.append({
                    "seed": int(seed), "unit": f"episode_{seed}", "decision_index": int(idx),
                    "frame": int(frames[idx]), "action_start": int(starts[idx]),
                    "observation": observations[idx].copy(), "sim_state": states[idx].copy(),
                    "mujoco_state": mujoco_states[idx].copy(),
                    "gripper_current_action": _unpack_gripper_current_action(
                        gripper_actions[idx], gripper_sizes[idx]
                    ),
                    "wrapper_state": wrapper_states[idx].copy(),
                    "episode_success": bool(np.any(success)),
                })
    return rows


def _require_gates(*names: str) -> None:
    for name in names:
        normalized = name.lower()
        if normalized == "g1":
            normalized = "g1_rev5"
        path = OUT / "gates" / f"{normalized}.json"
        if not path.is_file() or not json.loads(path.read_text(encoding="utf-8")).get("passed", False):
            raise RuntimeError(f"{name} must pass before this stage")


G1_BLOCKS = {
    "eef_position": ("raw", slice(0, 3)),
    "eef_quaternion": ("quat", slice(3, 7)),
    "gripper_qpos": ("raw", slice(7, 9)),
    "relative_position": ("raw", slice(9, 12)),
    "relative_quaternion": ("quat", slice(12, 16)),
    "object_position": ("raw", slice(16, 19)),
    "object_quaternion": ("quat", slice(19, 23)),
}


def _g1_block_errors(expected: np.ndarray, actual: np.ndarray) -> dict:
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    result = {}
    for name, (kind, selected) in G1_BLOCKS.items():
        if kind == "quat":
            result[name] = min(
                float(np.max(np.abs(expected[selected] - actual[selected]))),
                float(np.max(np.abs(expected[selected] + actual[selected]))),
            )
        else:
            result[name] = float(np.max(np.abs(expected[selected] - actual[selected])))
    return result


def _g1_selected_states_rev5() -> dict[str, list[dict]]:
    rollout_rows = _rollout_decisions(max_frame=375)
    graph = _load_graph_and_data()
    demo_rows = _demo_nodes(graph, max_frame=375, min_frame=5)
    if len(rollout_rows) < 30 or len(demo_rows) < 30:
        raise RuntimeError(
            f"G1 revision 5 needs 30 rollout and 30 demonstration states; "
            f"found {len(rollout_rows)} and {len(demo_rows)}"
        )
    roll_order = np.random.default_rng(0).permutation(len(rollout_rows))[:30]
    demo_order = np.random.default_rng(0).permutation(len(demo_rows))[:30]
    selected_roll = [rollout_rows[int(index)] for index in roll_order]
    selected_demo = [demo_rows[int(index)] for index in demo_order]
    return {
        "g1a_rollout": selected_roll[:10],
        "g1a_demo": selected_demo[:10],
        "g1b_rollout": selected_roll[10:30],
        "g1b_demo": selected_demo[10:30],
    }


def _g1_rev5_state_id(source: str, row: dict) -> str:
    if source == "rollout":
        return f"seed={row['seed']}:decision={row['decision_index']}"
    return f"{row['demo']}:frame={row['frame']}"


def _prepare_g1_rev5_state(env, source: str, row: dict, *, gate: str) -> dict:
    state_id = _g1_rev5_state_id(source, row)
    if source == "rollout":
        prepared = _prepare_rollout_snapshot(env, row)
        reference = np.asarray(row["observation"], dtype=np.float32)
    else:
        prepared = _prepare_demo_snapshot(env, row["demo"], int(row["frame"]))
        with h5py.File(SOURCE, "r") as source_file:
            group = source_file[f"data/{row['demo']}"]
            reference = np.concatenate(
                [np.asarray(group[f"obs/{key}"][int(row["frame"])], dtype=np.float32)
                 for key in OBS_KEYS], axis=-1
            )
    return {
        "source": source, "state_id": state_id, "frame": int(row["frame"]),
        "reference_observation": reference,
        "forced_observation": np.asarray(prepared["forced_observation"], dtype=np.float32),
        "observation_stable": bool(prepared["observation_stable"]),
        "observation_update_count": int(prepared["observation_update_count"]),
        "first_vs_stable_block_errors": prepared["first_vs_stable_block_errors"],
        "row": row,
    }


def _run_g1_rev5_candidate(snapshot_env, actor, graph: dict, state_id: str,
                           action35: np.ndarray, continuation_keys: list, label: str):
    import gc

    branch, clone_metrics = _deepcopy_env(
        snapshot_env, state_id=state_id, clone_label=label
    )
    observations, integration_states = [], []
    success = False
    terminal_reason = None
    obs = None
    candidate = np.asarray(action35, dtype=np.float32).reshape(5, 7)
    continuation_chunk = None
    for frame in range(25):
        if frame < 5:
            action = candidate[frame]
        else:
            continuation_frame = frame - 5
            chunk_index = continuation_frame // 5
            if continuation_frame % 5 == 0:
                if chunk_index >= len(continuation_keys):
                    raise RuntimeError("continuation key sequence ended before frame 25")
                continuation_chunk = _sample_one_chunk(
                    actor, obs, continuation_keys[chunk_index]
                )
            action = continuation_chunk[continuation_frame % 5]
        obs, reward, terminated, truncated, info = branch.step(action)
        success = success or bool(float(reward) > 0.0 or _success_info(info))
        observations.append(np.asarray(obs, dtype=np.float32).copy())
        integration_states.append(_get_mujoco_integration_state(branch))
        terminal_reason = _step_terminal_reason(
            branch, success, bool(terminated), bool(truncated)
        )
        if terminal_reason is not None:
            break
    stable = _force_until_stable(branch, max_updates=4)
    stable_observation = np.asarray(stable["observation"], dtype=np.float32)
    mapped = _map_observations(stable_observation[None, :], graph, batch_size=1)
    min_rho = float(mapped["min_rho"][0])
    label_value = bool(success or min_rho <= 1.0)
    result = {
        "observations": observations,
        "integration_states": integration_states,
        "frames": len(observations),
        "horizon_complete": len(observations) == 25,
        "terminal_reason": terminal_reason or "25_frames",
        "success": bool(success), "label": label_value,
        "min_rho": min_rho, "forced_observation": stable_observation,
        "observation_stable": bool(stable["stable"]),
        "observation_update_count": int(stable["updates"]),
        "first_vs_stable_block_errors": stable["first_vs_stable_block_errors"],
        "clone": clone_metrics,
    }
    del branch
    gc.collect()
    return result


def _g1a_rev5_result() -> dict:
    return json.loads((OUT / "gates/g1a_rev5.json").read_text(encoding="utf-8"))


def _g1b_rev5_result() -> dict:
    return json.loads((OUT / "gates/g1b_rev5.json").read_text(encoding="utf-8"))


def stage_g1a_rev5() -> int:
    _require_gates("G0")
    import gc

    selected = _g1_selected_states_rev5()
    actor, _, _, _, _ = _load_agent()
    graph = _load_graph_and_data()
    env = _make_env()
    state_rows = []
    try:
        indexed = [("rollout", row) for row in selected["g1a_rollout"]]
        indexed += [("demo", row) for row in selected["g1a_demo"]]
        for index, (source, row) in enumerate(indexed):
            prepared = _prepare_g1_rev5_state(env, source, row, gate="G1a")
            snapshot, snapshot_clone = _deepcopy_env(
                env, state_id=prepared["state_id"], clone_label="G1a:snapshot-S"
            )
            key_root = jax.random.fold_in(jax.random.PRNGKey(0), index)
            candidates = _actor_candidates(
                actor, prepared["reference_observation"], key_root, count=8
            )
            candidate_a_index = 0
            candidate_b_index = next(
                (candidate_index for candidate_index in range(1, len(candidates))
                 if not np.array_equal(candidates[candidate_index], candidates[0])),
                None,
            )
            if candidate_b_index is None:
                branch_labels = []
                candidate_results = []
            else:
                continuation_root = jax.random.fold_in(jax.random.PRNGKey(1), index)
                keys = list(jax.random.split(continuation_root, 4))
                candidate_results = [
                    _run_g1_rev5_candidate(snapshot, actor, graph, prepared["state_id"],
                                           candidates[candidate_a_index], keys, "G1a:A1"),
                    _run_g1_rev5_candidate(snapshot, actor, graph, prepared["state_id"],
                                           candidates[candidate_b_index], keys, "G1a:B"),
                    _run_g1_rev5_candidate(snapshot, actor, graph, prepared["state_id"],
                                           candidates[candidate_a_index], keys, "G1a:A2"),
                ]
                branch_labels = [bool(item["label"]) for item in candidate_results]
            first_a = candidate_results[0] if candidate_results else None
            a_again = candidate_results[2] if candidate_results else None
            observation_error = None
            integration_error = None
            observation_error_frame = None
            state_error_frame = None
            same_length = False
            same_terminal_reason = False
            if first_a is not None and a_again is not None:
                same_length = first_a["frames"] == a_again["frames"]
                same_terminal_reason = first_a["terminal_reason"] == a_again["terminal_reason"]
                if same_length:
                    observation_error = 0.0
                    integration_error = 0.0
                    for frame_index, (obs_a, obs_b, state_a, state_b) in enumerate(zip(
                        first_a["observations"], a_again["observations"],
                        first_a["integration_states"], a_again["integration_states"],
                        strict=True,
                    )):
                        err = float(np.max(np.abs(obs_a.astype(np.float64) - obs_b.astype(np.float64))))
                        if err > observation_error:
                            observation_error = err
                            observation_error_frame = frame_index + 1
                        state_err = float(np.max(np.abs(state_a - state_b)))
                        if state_err > integration_error:
                            integration_error = state_err
                            state_error_frame = frame_index + 1
            state_passed = bool(
                candidate_b_index is not None and same_length
                and same_terminal_reason
                and (first_a["frames"] == 25
                     or first_a["terminal_reason"] in {"success", "horizon"})
                and observation_error is not None and observation_error <= 1e-9
                and integration_error is not None and integration_error <= 1e-9
                and candidate_results[0]["label"] == candidate_results[2]["label"]
            )
            state_rows.append({
                "state_id": prepared["state_id"], "source": source,
                "candidate_A_index": candidate_a_index,
                "candidate_B_index": candidate_b_index,
                "candidate_B_differs_from_A": candidate_b_index is not None,
                "branch_labels_A_B_A": branch_labels,
                "branch_frames_A_B_A": [item["frames"] for item in candidate_results],
                "branch_terminal_reasons_A_B_A": [item["terminal_reason"] for item in candidate_results],
                "A_terminal_reason_equal": same_terminal_reason,
                "same_A_label": bool(first_a and a_again and first_a["label"] == a_again["label"]),
                "A_observation_max_abs_error": observation_error,
                "A_observation_max_error_frame": observation_error_frame,
                "A_integration_state_max_abs_error": integration_error,
                "A_integration_state_max_error_frame": state_error_frame,
                "snapshot_clone": snapshot_clone,
                "branch_clones": [item["clone"] for item in candidate_results],
                "stable_observation": prepared["forced_observation"].tolist(),
                "observation_stable": prepared["observation_stable"],
                "observation_update_count": prepared["observation_update_count"],
                "first_vs_stable_block_errors": prepared["first_vs_stable_block_errors"],
                "passed": state_passed,
            })
            del snapshot
            gc.collect()
            print(json.dumps({"gate": "G1a", "state": index + 1,
                              "state_id": prepared["state_id"], "passed": state_passed},
                             sort_keys=True), flush=True)
    finally:
        env.close()
    failures = [row for row in state_rows if not row["passed"]]
    early_end_states = [
        {
            "state_id": row["state_id"],
            "reason": row["branch_terminal_reasons_A_B_A"][0],
            "frames": row["branch_frames_A_B_A"][0],
        }
        for row in state_rows
        if row["branch_frames_A_B_A"] and row["branch_frames_A_B_A"][0] < 25
    ]
    early_end_reason_counts = {
        reason: sum(row["reason"] == reason for row in early_end_states)
        for reason in sorted({row["reason"] for row in early_end_states})
    }
    result = {
        "schema_version": "robomimic_v211b_g1a_rev51_v1",
        "rollout_states_tested": sum(row["source"] == "rollout" for row in state_rows),
        "demo_states_tested": sum(row["source"] == "demo" for row in state_rows),
        "integration_state_limit": 1e-9, "observation_limit": 1e-9,
        "early_end_state_count": len(early_end_states),
        "early_end_reason_counts": early_end_reason_counts,
        "early_end_states": early_end_states,
        "states": state_rows, "failure_state_ids": [row["state_id"] for row in failures],
        "passed": bool(len(state_rows) == 20 and not failures),
    }
    _write(OUT / "gates/g1a_rev5.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def _g1b_error_summary(state_rows: list[dict]) -> dict:
    summaries = {}
    for name in G1_BLOCKS:
        values = [float(row["block_errors"][name]) for row in state_rows]
        summaries[name] = {
            "metric": "d_q" if G1_BLOCKS[name][0] == "quat" else "raw_max_abs",
            "p50": float(np.percentile(values, 50)) if values else None,
            "p90": float(np.percentile(values, 90)) if values else None,
            "max": float(np.max(values)) if values else None,
            "max_state_id": state_rows[int(np.argmax(values))]["state_id"] if values else None,
        }
    return summaries


def stage_g1b_rev5() -> int:
    _require_gates("G0", "g1a_rev5")
    selected = _g1_selected_states_rev5()
    env = _make_env()
    state_rows = []
    try:
        indexed = [("rollout", row) for row in selected["g1b_rollout"]]
        indexed += [("demo", row) for row in selected["g1b_demo"]]
        for index, (source, row) in enumerate(indexed):
            prepared = _prepare_g1_rev5_state(env, source, row, gate="G1b")
            snapshot, clone_metrics = _deepcopy_env(
                env, state_id=prepared["state_id"], clone_label="G1b:snapshot-S"
            )
            del snapshot
            errors = _g1_block_errors(
                prepared["reference_observation"], prepared["forced_observation"]
            )
            state_rows.append({
                "state_id": prepared["state_id"], "source": source,
                "block_errors": errors,
                "stable_observation": prepared["forced_observation"].tolist(),
                "observation_stable": prepared["observation_stable"],
                "observation_update_count": prepared["observation_update_count"],
                "first_vs_stable_block_errors": prepared["first_vs_stable_block_errors"],
                "snapshot_clone": clone_metrics,
            })
            print(json.dumps({"gate": "G1b", "state": index + 1,
                              "state_id": prepared["state_id"]}, sort_keys=True), flush=True)
    finally:
        env.close()
    summary = _g1b_error_summary(state_rows)
    limits = {
        "eef_position": 3e-3, "object_position": 3e-3,
        "gripper_qpos": 3e-3, "eef_quaternion": 0.026,
        "object_quaternion": 0.026,
    }
    gate_blocks = {}
    for name, limit in limits.items():
        kind = G1_BLOCKS[name][0]
        observed = summary[name]["max"]
        gate_blocks[name] = {"limit": limit, "maximum": observed,
                             "passed": bool(observed is not None and observed <= limit)}
    result = {
        "schema_version": "robomimic_v211b_g1b_rev5_v1",
        "rollout_states_tested": sum(row["source"] == "rollout" for row in state_rows),
        "demo_states_tested": sum(row["source"] == "demo" for row in state_rows),
        "block_error_summary_p50_p90_max": summary,
        "gate_blocks": gate_blocks,
        "relative_position_and_quaternion_report_only": {
            name: summary[name] for name in ("relative_position", "relative_quaternion")
        },
        "stabilization_report_only": _g1d_stability_summary(
            [{"state_id": row["state_id"],
              "observation_update_count": row["observation_update_count"],
              "first_vs_stable_block_errors": row["first_vs_stable_block_errors"]}
             for row in _g1a_rev5_result()["states"] + state_rows]
        ),
        "states": state_rows,
        "passed": bool(len(state_rows) == 40 and all(item["passed"] for item in gate_blocks.values())),
    }
    _write(OUT / "gates/g1b_rev5.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def stage_g1c_rev5() -> int:
    _require_gates("G0", "g1a_rev5", "g1b_rev5")
    episode_rows = []
    mismatch_count = 0
    max_abs_error = 0.0
    max_error_state = None
    for seed in ROLLOUT_SEEDS:
        with np.load(_episode_npz(seed), allow_pickle=False) as episode:
            actions = np.asarray(episode["actions"], dtype=np.float32)
            packed = np.asarray(episode["decision_gripper_current_actions"], dtype=np.float64)
            sizes = np.asarray(episode["decision_gripper_current_action_sizes"], dtype=np.int8)
            starts = np.asarray(episode["decision_action_starts"], dtype=np.int32)
            episode_mismatches = 0
            first_mismatches = []
            for decision_index, start in enumerate(starts):
                expected = _reconstruct_gripper_current_action(actions[:int(start)])
                actual = _unpack_gripper_current_action(packed[decision_index], sizes[decision_index])
                equal = expected.shape == actual.shape and np.array_equal(expected, actual)
                error = (float(np.max(np.abs(expected - actual)))
                         if expected.shape == actual.shape else None)
                if error is not None and error > max_abs_error:
                    max_abs_error = error
                    max_error_state = f"seed={seed}:decision={decision_index}"
                if not equal:
                    mismatch_count += 1
                    episode_mismatches += 1
                    if len(first_mismatches) < 20:
                        first_mismatches.append({
                            "decision_index": decision_index, "action_start": int(start),
                            "expected": expected.tolist(), "actual": actual.tolist(),
                            "max_abs_error": error,
                        })
            episode_rows.append({"seed": seed, "decision_count": len(starts),
                                 "mismatch_count": episode_mismatches,
                                 "first_mismatches": first_mismatches})
    result = {
        "schema_version": "robomimic_v211b_g1c_rev5_v1", "seeds": list(ROLLOUT_SEEDS),
        "reconstruction_speed": 0.2,
        "max_abs_error": max_abs_error, "max_error_state_id": max_error_state,
        "decision_count": int(sum(row["decision_count"] for row in episode_rows)),
        "mismatch_count": mismatch_count, "episode_results": episode_rows,
        "passed": bool(len(episode_rows) == 50 and mismatch_count == 0 and max_abs_error == 0.0),
    }
    _write(OUT / "gates/g1c_rev5.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def _g1d_relative_errors(observation: np.ndarray) -> tuple[float, float]:
    from scipy.spatial.transform import Rotation

    value = np.asarray(observation, dtype=np.float64)
    eef_pos, eef_quat = value[0:3], value[3:7]
    expected_position = Rotation.from_quat(eef_quat).inv().apply(value[16:19] - eef_pos)
    expected_quaternion = (Rotation.from_quat(eef_quat).inv()
                           * Rotation.from_quat(value[19:23])).as_quat()
    position_error = float(np.max(np.abs(value[9:12] - expected_position)))
    quaternion_error = min(float(np.max(np.abs(value[12:16] - expected_quaternion))),
                           float(np.max(np.abs(value[12:16] + expected_quaternion))))
    return position_error, quaternion_error


def _g1d_stability_summary(state_rows: list[dict]) -> dict:
    summaries = {}
    for name in G1_BLOCKS:
        values = [float(row["first_vs_stable_block_errors"][name]) for row in state_rows]
        summaries[name] = {
            "metric": "d_q" if G1_BLOCKS[name][0] == "quat" else "raw_max_abs",
            "p50": float(np.percentile(values, 50)) if values else None,
            "p90": float(np.percentile(values, 90)) if values else None,
            "max": float(np.max(values)) if values else None,
        }
    counts = [int(row["observation_update_count"]) for row in state_rows]
    return {
        "block_difference_first_vs_stable": summaries,
        "update_count": {str(count): counts.count(count) for count in sorted(set(counts))},
        "update_count_p50": float(np.percentile(counts, 50)) if counts else None,
        "update_count_p90": float(np.percentile(counts, 90)) if counts else None,
        "update_count_max": max(counts) if counts else None,
    }


def stage_g1d_rev5() -> int:
    _require_gates("G0", "g1a_rev5", "g1b_rev5", "g1c_rev5")
    a = _g1a_rev5_result()
    b = _g1b_rev5_result()
    source_rows = [(row["source"], row) for row in a["states"]]
    source_rows += [(row["source"], row) for row in b["states"]]
    state_rows = []
    for source, row in source_rows:
        observation = np.asarray(row["stable_observation"], dtype=np.float64)
        position_error, quaternion_error = _g1d_relative_errors(observation)
        state_rows.append({
            "state_id": row["state_id"], "source": source,
            "observation_stable": bool(row["observation_stable"]),
            "observation_update_count": int(row["observation_update_count"]),
            "first_vs_stable_block_errors": row["first_vs_stable_block_errors"],
            "relative_position_max_abs_error": position_error,
            "relative_quaternion_d_q": quaternion_error,
        })
    stability = _g1d_stability_summary(state_rows)
    relative_position = max((row["relative_position_max_abs_error"] for row in state_rows), default=float("inf"))
    relative_quaternion = max((row["relative_quaternion_d_q"] for row in state_rows), default=float("inf"))
    position_state = max(state_rows, key=lambda row: row["relative_position_max_abs_error"], default={})
    quaternion_state = max(state_rows, key=lambda row: row["relative_quaternion_d_q"], default={})
    result = {
        "schema_version": "robomimic_v211b_g1d_rev5_v1", "states_tested": len(state_rows),
        "stable_update_max": 4,
        "relative_position_limit": 1e-5, "relative_quaternion_d_q_limit": 1e-4,
        "unstable_state_ids": [row["state_id"] for row in state_rows
                               if not row["observation_stable"]],
        "relative_position_max": {"max_abs_error": relative_position,
                                  "state_id": position_state.get("state_id")},
        "relative_quaternion_max": {"d_q": relative_quaternion,
                                    "state_id": quaternion_state.get("state_id")},
        "stabilization_statistics": stability,
        "states": state_rows,
        "passed": bool(len(state_rows) == 60
                       and all(row["observation_stable"] for row in state_rows)
                       and relative_position <= 1e-5 and relative_quaternion <= 1e-4),
    }
    _write(OUT / "gates/g1d_rev5.json", result)
    if result["passed"]:
        _write(OUT / "gates/g1_rev5.json", {
            "schema_version": "robomimic_v211b_g1_rev5_v1",
            "g1a_passed": bool(a["passed"]), "g1b_passed": bool(b["passed"]),
            "g1c_passed": bool(json.loads((OUT / "gates/g1c_rev5.json").read_text())["passed"]),
            "g1d_passed": True, "stabilization_statistics": stability, "passed": True,
        })
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def _actor_candidates(agent, observation: np.ndarray, sample_key, count: int = 8) -> np.ndarray:
    obs = jnp.asarray(observation, dtype=jnp.float32)
    keys = jax.random.split(sample_key, count)
    action_dim = int(agent.config.get("actor_action_dim", agent.config["ac_action_dim"]))
    noises = jax.vmap(lambda key: jax.random.normal(key, (action_dim,)))(keys)
    obs_batch = jnp.broadcast_to(obs, (count, *obs.shape))
    actor_params = agent.network.params
    if agent.config.get("actor_type", "flow") == "adaln_zero":
        actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
    actions = agent.compute_flow_actions(obs_batch, noises, actor_params=actor_params)
    actions = np.asarray(jax.device_get(actions), dtype=np.float32)
    return actions[:, :35]


def _critic_scores(agent, observation: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    observation_j = jnp.asarray(observation, dtype=jnp.float32)
    actions_j = jnp.asarray(candidates, dtype=jnp.float32)

    def score(action):
        heads = agent.network.select("action_critic")(
            observation_j, goals=None, actions=action[..., :int(agent.config["ac_action_dim"])]
        )
        return jnp.mean(heads, axis=0)

    scores = jax.vmap(score)(actions_j)
    return np.asarray(jax.device_get(scores), dtype=np.float64).reshape(len(candidates), -1).mean(axis=1)


def _dqc_sample_actions_with_scores(agent, observation: np.ndarray, sample_key):
    """Return DQC's selected action, candidates, scores, and index without recomputation."""
    output = agent.sample_actions_with_scores(
        observations=jnp.asarray(observation, dtype=jnp.float32),
        seed=sample_key, best_of_n_override=8,
    )
    return tuple(np.asarray(jax.device_get(value)) for value in output)


def _max_abs_difference(first, second) -> float:
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape:
        return float("inf")
    if not a.size:
        return 0.0
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def _g2_recorded_observation(source: str, row: dict, data) -> np.ndarray:
    if source == "demo":
        with h5py.File(SOURCE, "r") as source_file:
            group = source_file[f"data/{row['demo']}"]
            return np.concatenate([
                np.asarray(group[f"obs/{key}"][int(row["frame"])], dtype=np.float32)
                for key in OBS_KEYS
            ], axis=-1)
    with np.load(_episode_npz(int(row["seed"])), allow_pickle=False) as episode:
        return np.asarray(episode["observations"][int(row["action_start"])], dtype=np.float32)


def _dqc_function_body_diff(before_revision: str, after_revision: str) -> dict:
    import ast
    import subprocess

    repo = ROOT / "third_party/dqc"
    names = ("sample_actions", "apply_bfn")

    def definitions(revision):
        source = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{revision}:agents/dqc.py"], text=True
        )
        tree = ast.parse(source)
        found = {name: [] for name in names}
        stack = []

        class Visitor(ast.NodeVisitor):
            def visit_ClassDef(self, node):
                stack.append(node.name)
                self.generic_visit(node)
                stack.pop()

            def visit_FunctionDef(self, node):
                if node.name in found:
                    found[node.name].append({
                        "scope": ".".join(stack),
                        "body": ast.dump(node, include_attributes=False),
                    })
                self.generic_visit(node)

        Visitor().visit(tree)
        return found

    before = definitions(before_revision)
    after = definitions(after_revision)
    unchanged = {
        name: bool(before[name] and before[name] == after[name]) for name in names
    }
    changed_files = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--name-only", before_revision, after_revision],
        text=True,
    ).splitlines()
    return {
        "from": before_revision, "to": after_revision,
        "sample_actions_body_unchanged": unchanged["sample_actions"],
        "apply_bfn_body_unchanged": unchanged["apply_bfn"],
        "changed_files": changed_files,
    }


def _sample_one_chunk(agent, observation: np.ndarray, key) -> np.ndarray:
    chunk = np.asarray(jax.device_get(agent.sample_actions(
        observations=jnp.asarray(observation, dtype=jnp.float32),
        goals=None, seed=key, best_of_n_override=1,
    )), dtype=np.float32)
    return chunk.reshape(5, 7)


def _split_units(demo_names: list[str], rollout_seeds: list[int]) -> dict:
    demo_rng = np.random.default_rng(0)
    demo_perm = demo_rng.permutation(len(demo_names))
    demo_train = {demo_names[int(i)] for i in demo_perm[:90]}
    demo_val = {demo_names[int(i)] for i in demo_perm[90:120]}
    demo_test = {demo_names[int(i)] for i in demo_perm[120:150]}
    roll_rng = np.random.default_rng(0)
    roll_perm = roll_rng.permutation(len(rollout_seeds))
    roll_train = {rollout_seeds[int(i)] for i in roll_perm[:30]}
    roll_val = {rollout_seeds[int(i)] for i in roll_perm[30:40]}
    roll_test = {rollout_seeds[int(i)] for i in roll_perm[40:50]}
    splits = {"demo_train": sorted(demo_train), "demo_val": sorted(demo_val),
              "demo_test": sorted(demo_test), "rollout_train": sorted(roll_train),
              "rollout_val": sorted(roll_val), "rollout_test": sorted(roll_test)}
    return splits


def stage_g2() -> int:
    import subprocess

    _require_gates("G0", "G1")
    actor, _, _, data, _ = _load_agent()
    graph = _load_graph_and_data()
    demo_rows = _demo_nodes(graph)
    roll_rows = _rollout_decisions()
    if len(demo_rows) < 4 or len(roll_rows) < 4:
        raise RuntimeError("G2 requires at least four demonstration and four rollout states")
    chosen = []
    for rows, source, n in ((demo_rows, "demo", 4), (roll_rows, "rollout", 4)):
        ids = np.random.default_rng(0).permutation(len(rows))[:n]
        for idx in ids:
            row = rows[int(idx)]
            if source == "demo":
                obs = np.asarray(data.observations[row["row"]], dtype=np.float32)
                identity = f"{row['demo']}:{row['frame']}"
            else:
                obs = row["observation"]
                identity = f"episode_{row['seed']}:{row['decision_index']}"
            recorded_obs = _g2_recorded_observation(source, row, data)
            chosen.append({"source": source, "identity": identity,
                           "observation": np.asarray(obs, dtype=np.float32),
                           "recorded_observation": recorded_obs})
    selected_action_max_error = 0.0
    repeat_candidate_max_error = 0.0
    repeat_score_max_error = 0.0
    repeat_selected_max_error = 0.0
    legacy_candidate_max_error = 0.0
    legacy_score_max_error = 0.0
    legacy_selected_max_error = 0.0
    observation_record_max_error = 0.0
    state_rows = []
    for state_index, row in enumerate(chosen):
        base_key = jax.random.fold_in(jax.random.PRNGKey(0), state_index)
        observation = np.asarray(row["observation"], dtype=np.float32)
        selected_action, candidates, scores, selected_index = _dqc_sample_actions_with_scores(
            actor, observation, base_key
        )
        selected_again, candidates_again, scores_again, selected_index_again = \
            _dqc_sample_actions_with_scores(actor, observation, base_key)
        sample_actions_selected = np.asarray(jax.device_get(actor.sample_actions(
            observations=jnp.asarray(observation, dtype=jnp.float32), seed=base_key,
            best_of_n_override=8,
        )), dtype=np.float32)
        selected_action = np.asarray(selected_action, dtype=np.float32).reshape(-1)[:35]
        candidates = np.asarray(candidates, dtype=np.float32).reshape(8, -1)[:, :35]
        scores = np.asarray(scores, dtype=np.float64).reshape(8)
        selected_again = np.asarray(selected_again, dtype=np.float32).reshape(-1)[:35]
        candidates_again = np.asarray(candidates_again, dtype=np.float32).reshape(8, -1)[:, :35]
        scores_again = np.asarray(scores_again, dtype=np.float64).reshape(8)
        sample_actions_selected = sample_actions_selected.reshape(-1)[:35]
        selected = int(np.asarray(selected_index).reshape(-1)[0])
        selected_again_index = int(np.asarray(selected_index_again).reshape(-1)[0])
        selected_action_error = _max_abs_difference(selected_action, sample_actions_selected)
        repeat_candidate_error = _max_abs_difference(candidates, candidates_again)
        repeat_score_error = _max_abs_difference(scores, scores_again)
        repeat_selected_error = _max_abs_difference(selected_action, selected_again)

        # Revision 5 path is retained here only for the requested G2 diagnostic.
        legacy_candidates = _actor_candidates(actor, observation, base_key, count=8)
        legacy_scores = _critic_scores(actor, observation, legacy_candidates)
        legacy_selected_index = int(np.argmax(legacy_scores))
        legacy_candidate_error = _max_abs_difference(legacy_candidates, candidates)
        legacy_score_error = _max_abs_difference(legacy_scores, scores)
        legacy_selected_error = _max_abs_difference(
            legacy_candidates[legacy_selected_index], selected_action
        )
        observation_record_error = _max_abs_difference(
            observation, row["recorded_observation"]
        )

        selected_action_max_error = max(selected_action_max_error, selected_action_error)
        repeat_candidate_max_error = max(repeat_candidate_max_error, repeat_candidate_error)
        repeat_score_max_error = max(repeat_score_max_error, repeat_score_error)
        repeat_selected_max_error = max(repeat_selected_max_error, repeat_selected_error)
        legacy_candidate_max_error = max(legacy_candidate_max_error, legacy_candidate_error)
        legacy_score_max_error = max(legacy_score_max_error, legacy_score_error)
        legacy_selected_max_error = max(legacy_selected_max_error, legacy_selected_error)
        observation_record_max_error = max(observation_record_max_error, observation_record_error)
        state_rows.append({
            "identity": row["identity"], "source": row["source"],
            "selected_index": selected,
            "selected_index_repeat": selected_again_index,
            "sample_actions_selected_max_abs_error": selected_action_error,
            "repeat_candidate_max_abs_error": repeat_candidate_error,
            "repeat_score_max_abs_error": repeat_score_error,
            "repeat_selected_action_max_abs_error": repeat_selected_error,
            "legacy_candidate_max_abs_difference": legacy_candidate_error,
            "legacy_score_max_abs_difference": legacy_score_error,
            "legacy_selected_action_max_abs_difference": legacy_selected_error,
            "original_vs_recorded_observation_max_abs_difference": observation_record_error,
        })
    dqc_revision = subprocess.check_output(
        ["git", "-C", str(ROOT / "third_party/dqc"), "rev-parse", "HEAD"], text=True
    ).strip()
    dqc_diff = _dqc_function_body_diff("be94481", "6eb751e")
    actor_type = str(actor.config.get("actor_type", "flow"))
    ema_actor_used = actor_type == "adaln_zero"
    result = {
        "schema_version": "robomimic_v211b_g2_rev6_v1", "states_tested": len(chosen),
        "state_sources": [row["source"] for row in chosen],
        "candidate_selected_action_max_abs_error": selected_action_max_error,
        "candidate_action_limit": 1e-6,
        "repeat_candidate_max_abs_error": repeat_candidate_max_error,
        "repeat_score_max_abs_error": repeat_score_max_error,
        "repeat_selected_action_max_abs_error": repeat_selected_max_error,
        "repeat_limit": 1e-6,
        "legacy_revision5_diagnostic": {
            "same_observation_candidate_max_abs_difference": legacy_candidate_max_error,
            "same_observation_score_max_abs_difference": legacy_score_max_error,
            "same_observation_selected_action_max_abs_difference": legacy_selected_max_error,
            "original_vs_recorded_observation_max_abs_difference": observation_record_max_error,
            "actor_type": actor_type,
            "ema_actor_used": ema_actor_used,
            "ema_actor_parameter_path": "ema_actor_params/modules_actor_bc" if ema_actor_used else "network.params",
            "revision5_batching": "jax.vmap(sample_fn), jax.vmap(score_fn)",
            "sample_actions_with_scores_batching": "jax.vmap(sample_fn), jax.vmap(score_fn)",
        },
        "dqc_revision": dqc_revision,
        "dqc_diff_from_be94481_to_6eb751e": dqc_diff,
        "states": state_rows,
    }
    result["passed"] = bool(
        len(chosen) == 8
        and selected_action_max_error <= 1e-6
        and repeat_candidate_max_error <= 1e-6
        and repeat_score_max_error <= 1e-6
    )
    _write(OUT / "gates/g2.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def stage_g3() -> int:
    _require_gates("G0", "G1", "G2")
    demo_names = sorted(_load_graph_and_data()["data"].demo_names,
                        key=lambda name: int(name.removeprefix("demo_")))
    splits = _split_units(demo_names, list(ROLLOUT_SEEDS))
    demo_sets = [set(splits[f"demo_{name}"]) for name in ("train", "val", "test")]
    rollout_sets = [set(splits[f"rollout_{name}"]) for name in ("train", "val", "test")]
    demo_disjoint = all(not (demo_sets[i] & demo_sets[j]) for i in range(3) for j in range(i + 1, 3))
    rollout_disjoint = all(not (rollout_sets[i] & rollout_sets[j]) for i in range(3)
                           for j in range(i + 1, 3))
    prior_seeds = set(range(0, 50)) | set(range(1000, 1050)) | set(range(2000, 2050))
    overlap = sorted(set(ROLLOUT_SEEDS) & prior_seeds)
    result = {
        "schema_version": "robomimic_v211b_g3_v1", "demo_split_counts": [len(x) for x in demo_sets],
        "rollout_split_counts": [len(x) for x in rollout_sets],
        "demo_splits_disjoint": demo_disjoint, "rollout_splits_disjoint": rollout_disjoint,
        "rollout_seeds": list(ROLLOUT_SEEDS), "prior_seed_overlap": overlap,
        "splits": splits,
        "passed": bool(demo_disjoint and rollout_disjoint and not overlap
                       and [len(x) for x in demo_sets] == [90, 30, 30]
                       and [len(x) for x in rollout_sets] == [30, 10, 10]),
    }
    _write(OUT / "gates/g3.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "splits"}, indent=2), flush=True)
    return 0 if result["passed"] else 4


def _source_quality_and_subset() -> tuple[dict, set[str]]:
    with h5py.File(SOURCE, "r") as source, h5py.File(SUBSET, "r") as subset:
        subset_names = {name for name in subset["data"].keys()}
        quality = {}
        for q in ("better", "okay", "worse"):
            values = [x.decode("utf-8") if isinstance(x, bytes) else str(x)
                      for x in source[f"mask/{q}"][:]]
            quality.update({name: q for name in values})
    return quality, subset_names


def _outside_demo_decisions() -> tuple[list[np.ndarray], list[dict]]:
    quality, subset_names = _source_quality_and_subset()
    observations, rows = [], []
    with h5py.File(SOURCE, "r") as source:
        demos = sorted(source["data"].keys(), key=lambda name: int(name.removeprefix("demo_")))
        for name in demos:
            if name in subset_names or quality.get(name) not in {"okay", "better"}:
                continue
            group = source[f"data/{name}"]
            frames = np.arange(0, len(group["actions"]), 5, dtype=np.int64)
            if not len(frames):
                continue
            obs = np.concatenate(
                [np.asarray(group[f"obs/{key}"][frames], dtype=np.float32) for key in OBS_KEYS],
                axis=-1,
            )
            for frame, observation in zip(frames, obs, strict=True):
                rows.append({"demo": name, "frame": int(frame), "quality": quality[name]})
                observations.append(observation)
    return observations, rows


def _fraction_record(mask: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=bool)
    return {
        "state_count": int(len(mask)), "graph_on_count": int(np.count_nonzero(mask)),
        "graph_on_fraction": float(np.mean(mask)) if len(mask) else None,
    }


def stage_e1() -> int:
    _require_gates("G0", "G1", "G2", "G3")
    graph = _load_graph_and_data()
    outside_obs, outside_rows = _outside_demo_decisions()
    outside_map = _map_observations(np.asarray(outside_obs, dtype=np.float32), graph)
    rollout_rows = _rollout_decisions(max_frame=None)
    rollout_obs = np.asarray([row["observation"] for row in rollout_rows], dtype=np.float32)
    rollout_map = _map_observations(rollout_obs, graph)
    success_mask = np.asarray([row["episode_success"] for row in rollout_rows], dtype=bool)
    r1 = json.loads((OUT / "rollouts/r1.json").read_text(encoding="utf-8"))
    all_min_rho = np.asarray(rollout_map["min_rho"], dtype=np.float64)
    result = {
        "schema_version": "robomimic_v211b_e1_v1",
        "groups": {
            "subset_outside_okay_better_demos": _fraction_record(outside_map["graph_on"]),
            "r1_success_episodes": _fraction_record(rollout_map["graph_on"][success_mask]),
            "r1_failed_episodes": _fraction_record(rollout_map["graph_on"][~success_mask]),
        },
        "outside_okay_better_demo_count": len({row["demo"] for row in outside_rows}),
        "r1_decision_states": len(rollout_rows),
        "r1_min_rho_p10_p50_p90": [float(x) for x in np.quantile(all_min_rho, [0.1, 0.5, 0.9])],
        "r1_fine_candidate_count": int(np.count_nonzero(rollout_map["fine_candidate"])),
        "r1_fine_candidate_fraction": float(np.mean(rollout_map["fine_candidate"]))
        if len(rollout_rows) else None,
        "r1_n1_successes": int(r1["success_count"]),
        "r1_n1_episodes": int(r1["episode_count"]),
        "r1_n1_success_rate": r1["success_rate"],
    }
    _write(OUT / "e1.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


def stage_select() -> int:
    _require_gates("G0", "G1", "G2", "G3")
    if not (OUT / "e1.json").is_file():
        raise RuntimeError("E1 must complete before state selection")
    manifest_path = OUT / "states/manifest_rev5.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing revision 5 state manifest: {manifest_path}")
    graph = _load_graph_and_data()
    splits = _split_units(sorted(graph["data"].demo_names,
                                 key=lambda name: int(name.removeprefix("demo_"))),
                          list(ROLLOUT_SEEDS))
    demo_split = {name: label for label in ("train", "val", "test")
                  for name in splits[f"demo_{label}"]}
    roll_split = {int(seed): label for label in ("train", "val", "test")
                  for seed in splits[f"rollout_{label}"]}
    demo_pool = _demo_nodes(graph)
    demo_obs = np.asarray([graph["data"].observations[row["row"]]
                           for row in demo_pool], dtype=np.float32)
    demo_map = _map_observations(demo_obs, graph)
    roll_pool = _rollout_decisions()
    roll_obs = np.asarray([row["observation"] for row in roll_pool], dtype=np.float32)
    roll_map = _map_observations(roll_obs, graph)
    pools = {
        "D-P": [("demo", i) for i, row in enumerate(demo_pool)
                if graph["node_fine"][row["node_index"]]],
        "D-C": [("demo", i) for i, row in enumerate(demo_pool)
                if not graph["node_fine"][row["node_index"]]],
        "R-P": [("rollout", i) for i in range(len(roll_pool)) if roll_map["fine_candidate"][i]],
        "R-C": [("rollout", i) for i in range(len(roll_pool)) if not roll_map["fine_candidate"][i]],
    }
    rng = np.random.default_rng(0)
    selected, pool_sizes = [], {}
    for group_name in GROUP_ORDER:
        pool = pools[group_name]
        order = rng.permutation(len(pool))
        count = min(GROUP_COUNTS[group_name], len(pool))
        pool_sizes[group_name] = {"available": len(pool), "requested": GROUP_COUNTS[group_name],
                                  "selected": count}
        for pos in order[:count]:
            source, idx = pool[int(pos)]
            if source == "demo":
                row = demo_pool[idx]
                mapped = {key: value[idx] for key, value in demo_map.items()}
                selected.append({
                    "group": group_name, "source": "demo", "unit": row["demo"],
                    "frame": int(row["frame"]), "source_id": f"{row['demo']}:{row['frame']}",
                    "observation": demo_obs[idx].copy(), "sim_state": None,
                    "mujoco_state": None,
                    "gripper_current_action": None,
                    "wrapper_state": np.asarray([row["frame"], 0.0, 0.0], dtype=np.float64),
                    "mapped_node": int(mapped["nearest_node"]),
                    "min_rho": float(mapped["min_rho"]),
                    "fine_candidate": bool(mapped["fine_candidate"]),
                    "start_cost": float(mapped["start_cost"])
                    if np.isfinite(mapped["start_cost"]) else None,
                    "split": demo_split[row["demo"]], "demo": row["demo"],
                    "seed": None, "decision_index": None,
                })
            else:
                row = roll_pool[idx]
                selected.append({
                    "group": group_name, "source": "rollout", "unit": row["unit"],
                    "frame": row["frame"], "source_id": f"episode_{row['seed']}:{row['decision_index']}",
                    "observation": row["observation"].copy(), "sim_state": row["sim_state"].copy(),
                    "mujoco_state": row["mujoco_state"].copy(),
                    "gripper_current_action": row["gripper_current_action"].copy(),
                    "wrapper_state": row["wrapper_state"].copy(),
                    "mapped_node": int(roll_map["nearest_node"][idx]),
                    "min_rho": float(roll_map["min_rho"][idx]),
                    "fine_candidate": bool(roll_map["fine_candidate"][idx]),
                    "start_cost": float(roll_map["start_cost"][idx])
                    if np.isfinite(roll_map["start_cost"][idx]) else None,
                    "split": roll_split[int(row["seed"])], "demo": None,
                    "seed": int(row["seed"]), "decision_index": int(row["decision_index"]),
                })
    if not selected:
        raise RuntimeError("state selection produced no states")
    with h5py.File(SOURCE, "r") as source_file:
        for row in selected:
            if row["source"] == "demo":
                group = source_file[f"data/{row['demo']}"]
                frame = int(row["frame"])
                if frame < 5 or frame > 375 or frame >= len(group["states"]):
                    raise IndexError(f"{row['demo']} simulator state frame {frame} outside allowed range")
                row["sim_state"] = np.asarray(group["states"][frame])
                row["gripper_current_action"] = _reconstruct_gripper_current_action(
                    np.asarray(group["actions"][:frame])
                )
                row["mujoco_state"] = np.zeros_like(roll_pool[0]["mujoco_state"], dtype=np.float64)
    first = selected[0]
    state_shape = np.asarray(first["sim_state"]).shape
    integration_shape = np.asarray(roll_pool[0]["mujoco_state"]).shape
    if any(np.asarray(row["sim_state"]).shape != state_shape for row in selected):
        raise ValueError("selected simulator states have inconsistent shapes")
    directory = OUT / "states"
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "simulator_states_rev5.npy"
    integration_path = directory / "mujoco_integration_states_rev5.npy"
    obs_path = directory / "observations_rev5.npy"
    gripper_path = directory / "gripper_current_actions_rev5.npy"
    wrapper_path = directory / "wrapper_states_rev5.npy"
    state_mm = np.lib.format.open_memmap(
        state_path, mode="w+", dtype=np.asarray(first["sim_state"]).dtype,
        shape=(len(selected), *state_shape)
    )
    integration_mm = np.lib.format.open_memmap(
        integration_path, mode="w+", dtype=np.float64, shape=(len(selected), *integration_shape)
    )
    obs_mm = np.lib.format.open_memmap(obs_path, mode="w+", dtype=np.float32,
                                       shape=(len(selected), 23))
    gripper_mm = np.lib.format.open_memmap(gripper_path, mode="w+", dtype=np.float64,
                                           shape=(len(selected), 2))
    wrapper_mm = np.lib.format.open_memmap(wrapper_path, mode="w+", dtype=np.float64,
                                           shape=(len(selected), 3))
    manifest_rows = []
    for index, row in enumerate(selected):
        state_mm[index] = row["sim_state"]
        integration_mm[index] = row["mujoco_state"]
        obs_mm[index] = row["observation"]
        gripper_mm[index], gripper_size = _pack_gripper_current_action(row["gripper_current_action"])
        wrapper_mm[index] = row["wrapper_state"]
        row["gripper_current_action_size"] = gripper_size
        manifest_rows.append({key: value for key, value in row.items()
                              if key not in {"sim_state", "observation", "mujoco_state",
                                             "gripper_current_action", "wrapper_state"}})
    for array in (state_mm, integration_mm, obs_mm, gripper_mm, wrapper_mm):
        array.flush()
    manifest = {
        "schema_version": "robomimic_v211b_selected_states_rev5_v1",
        "state_count": len(selected), "groups": pool_sizes,
        "group_counts_selected": {name: sum(row["group"] == name for row in selected)
                                  for name in GROUP_ORDER},
        "demo_split_counts": [90, 30, 30], "rollout_split_counts": [30, 10, 10],
        "split_seed": 0, "loss_threshold": graph["loss_threshold"],
        "state_arrays": {
            "simulator_states": str(state_path.relative_to(ROOT)),
            "mujoco_integration_states": str(integration_path.relative_to(ROOT)),
            "gripper_current_actions": str(gripper_path.relative_to(ROOT)),
            "wrapper_states": str(wrapper_path.relative_to(ROOT)),
            "observations": str(obs_path.relative_to(ROOT)),
        },
        "states": manifest_rows,
    }
    _write(manifest_path, manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "states"},
                     indent=2), flush=True)
    return 0


def _counterfactual_summary(manifest: dict, labels: np.ndarray, scores: np.ndarray,
                            selected: np.ndarray, min_rho: np.ndarray, start_cost: np.ndarray,
                            final_cost: np.ndarray, noise_indices: np.ndarray,
                            noise_original: np.ndarray, noise_alt: np.ndarray) -> dict:
    noise_by_index = {int(index): bool(original != alternate)
                      for index, original, alternate in zip(noise_indices, noise_original, noise_alt, strict=True)}
    rows = []
    for group_name in GROUP_ORDER:
        ids = np.asarray([i for i, row in enumerate(manifest["states"]) if row["group"] == group_name],
                         dtype=np.int64)
        state_labels = labels[ids]
        confirmed = np.any(state_labels, axis=1) & np.any(~state_labels, axis=1)
        confirmed_ids = ids[confirmed]
        critic_fail = [not bool(labels[index, selected[index]]) for index in confirmed_ids]
        random_fail = [1.0 - float(np.mean(labels[index])) for index in confirmed_ids]
        row_noise = [noise_by_index[index] for index in ids if index in noise_by_index]
        positive_cost_increases = int(np.count_nonzero(
            (labels[ids] == 1) & np.isfinite(final_cost[ids])
            & (final_cost[ids] > start_cost[ids, None])
        ))
        rows.append({
            "group": group_name, "state_count": int(len(ids)),
            "candidate_mean_y": float(np.mean(labels[ids])) if len(ids) else None,
            "confirmed_count": int(np.count_nonzero(confirmed)),
            "confirmed_fraction": float(np.mean(confirmed)) if len(ids) else None,
            "all_success_count": int(np.count_nonzero(np.all(state_labels, axis=1))),
            "all_success_fraction": float(np.mean(np.all(state_labels, axis=1))) if len(ids) else None,
            "all_failure_count": int(np.count_nonzero(np.all(~state_labels, axis=1))),
            "all_failure_fraction": float(np.mean(np.all(~state_labels, axis=1))) if len(ids) else None,
            "critic_selected_failure_count": int(np.count_nonzero(critic_fail)),
            "critic_selected_failure_rate_confirmed": float(np.mean(critic_fail)) if critic_fail else None,
            "random_failure_rate_confirmed": float(np.mean(random_fail)) if random_fail else None,
            "y1_cost_increase_candidate_count": positive_cost_increases,
            "noise_rerun_count": len(row_noise),
            "noise_label_changed_count": int(sum(row_noise)),
            "noise_label_changed_fraction": float(np.mean(row_noise)) if row_noise else None,
        })
    return {"groups": rows}


def _simulate_candidate(env, agent, action35: np.ndarray,
                        continuation_keys: list, graph: dict) -> dict:
    success = False
    executed = 0
    terminal_reason = None
    observation = None
    for action in np.asarray(action35, dtype=np.float32).reshape(5, 7):
        observation, reward, terminated, truncated, info = env.step(action)
        executed += 1
        success = success or bool(float(reward) > 0.0 or _success_info(info))
        terminal_reason = _step_terminal_reason(
            env, success, bool(terminated), bool(truncated)
        )
        if terminal_reason is not None:
            break
    if executed < 25 and terminal_reason is None:
        for key in continuation_keys:
            chunk = _sample_one_chunk(agent, observation, key)
            for action in chunk:
                if executed >= 25 or terminal_reason is not None:
                    break
                observation, reward, terminated, truncated, info = env.step(action)
                executed += 1
                success = success or bool(float(reward) > 0.0 or _success_info(info))
                terminal_reason = _step_terminal_reason(
                    env, success, bool(terminated), bool(truncated)
                )
                if terminal_reason is not None:
                    break
            if executed >= 25 or terminal_reason is not None:
                break
    if executed < 25 and terminal_reason is None:
        raise RuntimeError(f"counterfactual branch stopped before frame 25: {executed}")
    if terminal_reason is None:
        terminal_reason = "25_frames"
    final_sim_state = np.asarray(env.env.get_state()["states"]).copy()
    stabilized = _force_until_stable(env, max_updates=4)
    final_observation = np.asarray(stabilized["observation"], dtype=np.float32)
    mapped = _map_observations(final_observation[None, :], graph, batch_size=1)
    final_rho = float(mapped["min_rho"][0])
    label_value = bool(success or final_rho <= 1.0)
    return {
        "label": label_value, "success": bool(success), "executed_frames": executed,
        "terminal_reason": terminal_reason,
        "observation": final_observation, "sim_state": final_sim_state,
        "min_rho": final_rho, "nearest_node": int(mapped["nearest_node"][0]),
        "final_cost": float(mapped["acceptable_cost"][0]),
        "truncated": bool(terminal_reason == "horizon" and executed < 25),
        "observation_stable": bool(stabilized["stable"]),
        "observation_update_count": int(stabilized["updates"]),
        "first_vs_stable_block_errors": stabilized["first_vs_stable_block_errors"],
    }


def stage_counterfactual() -> int:
    _require_gates("G0", "G1", "G2", "G3")
    import gc

    manifest_path = OUT / "states/manifest_rev5.json"
    if not manifest_path.is_file():
        raise RuntimeError("revision 5 state selection must complete before counterfactual")
    if (OUT / "counterfactual_rev5.npz").exists() or (OUT / "counterfactual_rev5.json").exists():
        raise FileExistsError("refusing to overwrite existing revision 5 counterfactual output")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    integration_states = np.load(
        _state_array_path(manifest, "mujoco_integration_states"), mmap_mode="r", allow_pickle=False
    )
    gripper_actions = np.load(
        _state_array_path(manifest, "gripper_current_actions"), mmap_mode="r", allow_pickle=False
    )
    wrapper_states = np.load(
        _state_array_path(manifest, "wrapper_states"), mmap_mode="r", allow_pickle=False
    )
    observations = np.load(
        _state_array_path(manifest, "observations"), mmap_mode="r", allow_pickle=False
    )
    actor, _, _, _, _ = _load_agent()
    graph = _load_graph_and_data()
    env = _make_env()
    count = len(manifest["states"])
    candidates_out = np.empty((count, 8, 35), dtype=np.float32)
    scores_out = np.empty((count, 8), dtype=np.float64)
    labels_out = np.zeros((count, 8), dtype=np.bool_)
    success_out = np.zeros((count, 8), dtype=np.bool_)
    rho_out = np.full((count, 8), np.inf, dtype=np.float64)
    final_cost_out = np.full((count, 8), np.inf, dtype=np.float64)
    frames_out = np.zeros((count, 8), dtype=np.int16)
    label_stable_out = np.zeros((count, 8), dtype=np.bool_)
    label_update_count_out = np.zeros((count, 8), dtype=np.int8)
    selected_out = np.zeros(count, dtype=np.int8)
    state_clone_seconds = np.zeros(count, dtype=np.float64)
    state_clone_rss_delta_bytes = np.zeros(count, dtype=np.int64)
    branch_clone_seconds = np.zeros((count, 8), dtype=np.float64)
    branch_clone_rss_delta_bytes = np.zeros((count, 8), dtype=np.int64)
    noise_indices, noise_original, noise_alt = [], [], []
    noise_clone_seconds, noise_clone_rss_delta_bytes = [], []
    copy_records = []
    try:
        for index, row in enumerate(manifest["states"]):
            if row["source"] == "demo":
                prepared = _prepare_demo_snapshot(env, row["demo"], int(row["frame"]))
            else:
                rollout_row = {
                    "mujoco_state": np.asarray(integration_states[index], dtype=np.float64),
                    "gripper_current_action": _unpack_gripper_current_action(
                        gripper_actions[index], row["gripper_current_action_size"]
                    ),
                    "wrapper_state": np.asarray(wrapper_states[index], dtype=np.float64),
                }
                prepared = _prepare_rollout_snapshot(env, rollout_row)
            snapshot, state_clone = _deepcopy_env(
                env, state_id=row["source_id"], clone_label="counterfactual:snapshot-S"
            )
            state_clone_seconds[index] = state_clone["seconds"]
            state_clone_rss_delta_bytes[index] = state_clone["rss_delta_bytes"]
            copy_records.append({"state_index": index, "source_id": row["source_id"],
                                 "clone_label": "snapshot-S", **state_clone})
            candidate_key = jax.random.fold_in(jax.random.PRNGKey(0), index)
            _, candidates, scores, chosen_index = _dqc_sample_actions_with_scores(
                actor, observations[index], candidate_key
            )
            candidates = np.asarray(candidates, dtype=np.float32).reshape(8, -1)[:, :35]
            scores = np.asarray(scores, dtype=np.float64).reshape(8)
            chosen = int(np.asarray(chosen_index).reshape(-1)[0])
            candidates_out[index] = candidates
            scores_out[index] = scores
            selected_out[index] = chosen
            continuation_root = jax.random.fold_in(jax.random.PRNGKey(91), index)
            continuation_keys = list(jax.random.split(continuation_root, 4))
            for candidate_index in range(8):
                branch, clone_metrics = _deepcopy_env(
                    snapshot, state_id=row["source_id"],
                    clone_label=f"counterfactual:candidate-{candidate_index}"
                )
                branch_clone_seconds[index, candidate_index] = clone_metrics["seconds"]
                branch_clone_rss_delta_bytes[index, candidate_index] = clone_metrics["rss_delta_bytes"]
                copy_records.append({"state_index": index, "source_id": row["source_id"],
                                     "candidate_index": candidate_index,
                                     "clone_label": "candidate", **clone_metrics})
                result = _simulate_candidate(
                    branch, actor, candidates[candidate_index], continuation_keys, graph,
                )
                labels_out[index, candidate_index] = result["label"]
                success_out[index, candidate_index] = result["success"]
                rho_out[index, candidate_index] = result["min_rho"]
                final_cost_out[index, candidate_index] = result["final_cost"]
                frames_out[index, candidate_index] = result["executed_frames"]
                label_stable_out[index, candidate_index] = result["observation_stable"]
                label_update_count_out[index, candidate_index] = result["observation_update_count"]
                del branch
                gc.collect()
            del snapshot
            gc.collect()
            if index % 10 == 0 or index + 1 == count:
                print(json.dumps({"state": index + 1, "total_states": count,
                                  "group": row["group"], "critic_candidate": chosen,
                                  "positive_labels": int(np.count_nonzero(labels_out[index]))},
                                 sort_keys=True), flush=True)
        confirmed = np.any(labels_out, axis=1) & np.any(~labels_out, axis=1)
        confirmed_ids = np.flatnonzero(confirmed)[:50]
        for index in confirmed_ids:
            row = manifest["states"][int(index)]
            if row["source"] == "demo":
                _prepare_demo_snapshot(env, row["demo"], int(row["frame"]))
            else:
                rollout_row = {
                    "mujoco_state": np.asarray(integration_states[index], dtype=np.float64),
                    "gripper_current_action": _unpack_gripper_current_action(
                        gripper_actions[index], row["gripper_current_action_size"]
                    ),
                    "wrapper_state": np.asarray(wrapper_states[index], dtype=np.float64),
                }
                _prepare_rollout_snapshot(env, rollout_row)
            snapshot, state_clone = _deepcopy_env(
                env, state_id=row["source_id"], clone_label="noise:snapshot-S"
            )
            alt_root = jax.random.fold_in(jax.random.PRNGKey(177), int(index))
            alt_keys = list(jax.random.split(alt_root, 4))
            branch, clone_metrics = _deepcopy_env(
                snapshot, state_id=row["source_id"], clone_label="noise:candidate-0"
            )
            repeated = _simulate_candidate(
                branch, actor, candidates_out[index, 0], alt_keys, graph,
            )
            noise_indices.append(int(index))
            noise_original.append(bool(labels_out[index, 0]))
            noise_alt.append(bool(repeated["label"]))
            noise_clone_seconds.append(clone_metrics["seconds"])
            noise_clone_rss_delta_bytes.append(clone_metrics["rss_delta_bytes"])
            copy_records.extend([
                {"state_index": int(index), "source_id": row["source_id"],
                 "clone_label": "noise-snapshot-S", **state_clone},
                {"state_index": int(index), "source_id": row["source_id"],
                 "candidate_index": 0, "clone_label": "noise-candidate", **clone_metrics},
            ])
            del branch, snapshot
            gc.collect()
    finally:
        env.close()
    start_cost = np.asarray([
        float(row["start_cost"]) if row["start_cost"] is not None else np.inf
        for row in manifest["states"]
    ], dtype=np.float64)
    summary = _counterfactual_summary(
        manifest, labels_out, scores_out, selected_out, rho_out, start_cost, final_cost_out,
        np.asarray(noise_indices, dtype=np.int32), np.asarray(noise_original, dtype=np.bool_),
        np.asarray(noise_alt, dtype=np.bool_),
    )
    np.savez_compressed(
        OUT / "counterfactual_rev5.npz",
        candidate_actions=candidates_out, critic_scores=scores_out, labels=labels_out,
        success=success_out, min_rho=rho_out, final_cost=final_cost_out,
        executed_frames=frames_out, critic_selected=selected_out,
        noise_state_indices=np.asarray(noise_indices, dtype=np.int32),
        noise_original_labels=np.asarray(noise_original, dtype=np.bool_),
        noise_alternate_labels=np.asarray(noise_alt, dtype=np.bool_),
        label_observation_stable=label_stable_out,
        label_observation_update_count=label_update_count_out,
        snapshot_clone_seconds=state_clone_seconds,
        snapshot_clone_rss_delta_bytes=state_clone_rss_delta_bytes,
        branch_clone_seconds=branch_clone_seconds,
        branch_clone_rss_delta_bytes=branch_clone_rss_delta_bytes,
        noise_clone_seconds=np.asarray(noise_clone_seconds, dtype=np.float64),
        noise_clone_rss_delta_bytes=np.asarray(noise_clone_rss_delta_bytes, dtype=np.int64),
    )
    result = {
        "schema_version": "robomimic_v211b_counterfactual_rev5_v1",
        "state_count": count, "candidate_rows": int(count * 8),
        "confirmed_state_count": int(np.count_nonzero(
            np.any(labels_out, axis=1) & np.any(~labels_out, axis=1)
        )),
        "noise_check_state_count": len(noise_indices),
        "noise_label_changed_count": int(sum(
            bool(left != right) for left, right in zip(noise_original, noise_alt, strict=True)
        )),
        "groups": summary["groups"],
        "copy_measurements": {
            "record_count": len(copy_records),
            "records": copy_records,
            "arrays": {
                "snapshot_clone_seconds": "counterfactual_rev5.npz:snapshot_clone_seconds",
                "snapshot_clone_rss_delta_bytes": "counterfactual_rev5.npz:snapshot_clone_rss_delta_bytes",
                "branch_clone_seconds": "counterfactual_rev5.npz:branch_clone_seconds",
                "branch_clone_rss_delta_bytes": "counterfactual_rev5.npz:branch_clone_rss_delta_bytes",
            },
        },
        "state_manifest": str(manifest_path.relative_to(ROOT)),
        "candidate_data": str((OUT / "counterfactual_rev5.npz").relative_to(ROOT)),
    }
    _write(OUT / "counterfactual_rev5.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "copy_measurements"},
                     indent=2), flush=True)
    return 0


def _auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(scores, dtype=np.float64)
    positive = y == 1
    negative = y == 0
    n_pos, n_neg = int(np.count_nonzero(positive)), int(np.count_nonzero(negative))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    sorted_scores = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    start = 0
    while start < len(p):
        stop = start + 1
        while stop < len(p) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return float((np.sum(ranks[positive]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _balanced_row_weights(labels: np.ndarray) -> np.ndarray:
    y = np.asarray(labels, dtype=np.int8)
    n = len(y)
    positive = int(np.count_nonzero(y == 1))
    negative = n - positive
    weights = np.ones(n, dtype=np.float32)
    if positive and negative:
        weights[y == 1] = n / (2.0 * positive)
        weights[y == 0] = n / (2.0 * negative)
    return weights


def _verifier_model(model_name: str, input_dim: int):
    import torch.nn as nn

    if model_name == "V-MLP":
        return nn.Sequential(
            nn.Linear(input_dim, 128), nn.GELU(), nn.LayerNorm(128),
            nn.Linear(128, 128), nn.GELU(), nn.LayerNorm(128),
            nn.Linear(128, 1),
        )
    if model_name in {"V-LR", "S-LR"}:
        return nn.Linear(input_dim, 1)
    raise ValueError(f"unknown verifier model {model_name}")


def _make_feature_rows(manifest: dict, observations: np.ndarray, candidate_actions: np.ndarray):
    state_count = len(manifest["states"])
    state_index = np.repeat(np.arange(state_count, dtype=np.int64), 8)
    labels_by_state = np.load(OUT / "counterfactual_rev5.npz", allow_pickle=False)["labels"].astype(np.int8)
    labels = labels_by_state.reshape(-1)
    splits = np.asarray([row["split"] for row in manifest["states"]], dtype=object)
    sources = np.asarray([row["source"] for row in manifest["states"]], dtype=object)
    group_names = np.asarray([row["group"] for row in manifest["states"]], dtype=object)
    obs_rows = np.asarray(observations[state_index], dtype=np.float32)
    action_rows = np.asarray(candidate_actions.reshape(-1, 35), dtype=np.float32)
    row_splits = splits[state_index]
    train_state_ids = np.flatnonzero(splits == "train")
    train_obs = np.asarray(observations[train_state_ids], dtype=np.float64)
    state_mean = np.mean(train_obs, axis=0)
    state_std = np.std(train_obs, axis=0)
    state_std[state_std < 1e-8] = 1.0
    state_rows = ((obs_rows.astype(np.float64) - state_mean) / state_std).astype(np.float32)
    joint = np.concatenate((state_rows, action_rows), axis=1)
    return {
        "state_index": state_index, "labels": labels, "row_splits": row_splits,
        "state_splits": splits, "sources": sources[state_index], "groups": group_names[state_index],
        "labels_by_state": labels_by_state,
        "state_features": state_rows, "joint_features": joint,
        "state_mean": state_mean.astype(np.float32), "state_std": state_std.astype(np.float32),
    }


def stage_verifier(model_name: str) -> int:
    import copy
    import torch
    import torch.nn.functional as functional

    if model_name not in MODEL_NAMES:
        raise ValueError(f"model must be one of {MODEL_NAMES}")
    _require_gates("G0", "G1", "G2", "G3")
    manifest = json.loads((OUT / "states/manifest_rev5.json").read_text(encoding="utf-8"))
    observations = np.load(_state_array_path(manifest, "observations"),
                           mmap_mode="r", allow_pickle=False)
    with np.load(OUT / "counterfactual_rev5.npz", allow_pickle=False) as counterfactual:
        labels = np.asarray(counterfactual["labels"], dtype=np.int8)
        actions = np.asarray(counterfactual["candidate_actions"], dtype=np.float32)
        critic_scores = np.asarray(counterfactual["critic_scores"], dtype=np.float64)
    features = _make_feature_rows(manifest, observations, actions)
    x_np = features["state_features"] if model_name == "S-LR" else features["joint_features"]
    y_np = features["labels"]
    train_rows = np.flatnonzero(features["row_splits"] == "train")
    val_rows = np.flatnonzero(features["row_splits"] == "val")
    test_rows = np.flatnonzero(features["row_splits"] == "test")
    if not len(train_rows) or not len(val_rows):
        raise RuntimeError(f"{model_name}: empty train or validation split")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = _verifier_model(model_name, int(x_np.shape[1]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
    y = torch.from_numpy(np.ascontiguousarray(y_np.astype(np.float32)))
    train_weights_np = _balanced_row_weights(y_np[train_rows])
    train_weights = torch.from_numpy(train_weights_np)
    val_weights = torch.from_numpy(_balanced_row_weights(y_np[val_rows]))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    best_loss = float("inf")
    best_step = 0
    best_parameters = None
    patience = 0
    max_steps = 5000
    batch_size = 256
    for step in range(1, max_steps + 1):
        batch_positions = torch.randint(len(train_rows), (batch_size,), generator=generator)
        batch_ids = torch.from_numpy(train_rows)[batch_positions]
        logits = model(x[batch_ids]).reshape(-1)
        batch_labels = y[batch_ids]
        batch_class_weights = train_weights[batch_positions]
        losses = functional.binary_cross_entropy_with_logits(logits, batch_labels, reduction="none")
        loss = torch.mean(losses * batch_class_weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 250:
            continue
        model.eval()
        with torch.no_grad():
            val_logits = model(x[val_rows]).reshape(-1)
            val_loss = torch.mean(functional.binary_cross_entropy_with_logits(
                val_logits, y[val_rows], reduction="none"
            ) * val_weights).item()
        model.train()
        if val_loss < best_loss:
            best_loss = float(val_loss)
            best_step = step
            best_parameters = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= 4:
                break
    if best_parameters is None:
        raise RuntimeError(f"{model_name}: no validation checkpoint was selected")
    model.load_state_dict(best_parameters)
    model.eval()
    with torch.no_grad():
        train_logits = model(x[train_rows]).reshape(-1)
        train_loss = float(torch.mean(functional.binary_cross_entropy_with_logits(
            train_logits, y[train_rows], reduction="none"
        ) * train_weights).item())
        val_logits = model(x[val_rows]).reshape(-1)
        val_loss = float(torch.mean(functional.binary_cross_entropy_with_logits(
            val_logits, y[val_rows], reduction="none"
        ) * val_weights).item())
        test_logits = model(x[test_rows]).reshape(-1)
        test_probabilities = torch.sigmoid(test_logits).cpu().numpy().astype(np.float64)
    test_labels = y_np[test_rows]
    state_auc_values = []
    if model_name != "S-LR":
        test_prob_by_row = np.full(len(y_np), np.nan, dtype=np.float64)
        test_prob_by_row[test_rows] = test_probabilities
        for state_index in range(len(manifest["states"])):
            if manifest["states"][state_index]["split"] != "test":
                continue
            ys = features["labels_by_state"][state_index]
            if np.any(ys == 1) and np.any(ys == 0):
                ids = np.arange(state_index * 8, state_index * 8 + 8, dtype=np.int64)
                value = _auc(ys, test_prob_by_row[ids])
                if value is not None:
                    state_auc_values.append(value)
    selection_metrics = None
    if model_name in {"V-MLP", "V-LR"}:
        probabilities_all = np.full(len(y_np), np.nan, dtype=np.float64)
        probabilities_all[test_rows] = test_probabilities
        selection_metrics = {}
        for source in ("demo", "rollout"):
            state_ids = [
                idx for idx, row in enumerate(manifest["states"])
                if row["split"] == "test" and row["source"] == source
                and np.any(features["labels_by_state"][idx] == 1)
                and np.any(features["labels_by_state"][idx] == 0)
            ]
            source_metrics = {
                "confirmed_test_state_count": int(len(state_ids)),
                "random_success_rate": None, "critic_success_rate": None,
                "verifier_argmax_success_rate": None, "verifier_pass_critic_success_rate": None,
            }
            if state_ids:
                random_values, critic_values, argmax_values, pass_values = [], [], [], []
                for state_index in state_ids:
                    row_ids = np.arange(state_index * 8, state_index * 8 + 8, dtype=np.int64)
                    y_state = features["labels_by_state"][state_index]
                    p_state = probabilities_all[row_ids]
                    critic_choice = int(np.argmax(critic_scores[state_index]))
                    verifier_choice = int(np.argmax(p_state))
                    passed = np.flatnonzero(p_state >= 0.5)
                    policy_choice = int(passed[np.argmax(critic_scores[state_index, passed])]) \
                        if len(passed) else verifier_choice
                    random_values.append(float(np.mean(y_state)))
                    critic_values.append(float(y_state[critic_choice]))
                    argmax_values.append(float(y_state[verifier_choice]))
                    pass_values.append(float(y_state[policy_choice]))
                source_metrics.update({
                    "random_success_rate": float(np.mean(random_values)),
                    "critic_success_rate": float(np.mean(critic_values)),
                    "verifier_argmax_success_rate": float(np.mean(argmax_values)),
                    "verifier_pass_critic_success_rate": float(np.mean(pass_values)),
                })
            selection_metrics[source] = source_metrics
    overconfident = int(np.count_nonzero((test_probabilities > 0.99) | (test_probabilities < 0.01)))
    metrics = {
        "schema_version": "robomimic_v211b_verifier_metrics_v1",
        "model": model_name, "best_step": int(best_step), "train_loss": train_loss,
        "validation_loss": val_loss, "test_candidate_rows": int(len(test_rows)),
        "test_positive_rows": int(np.count_nonzero(test_labels)),
        "test_auc": _auc(test_labels, test_probabilities),
        "test_confirmed_state_auc_mean": float(np.mean(state_auc_values)) if state_auc_values else None,
        "test_confirmed_state_auc_count": int(len(state_auc_values)) if model_name != "S-LR" else None,
        "test_overconfident_rows": overconfident,
        "test_overconfidence_fraction": float(overconfident / len(test_rows)) if len(test_rows) else None,
        "selection_success": selection_metrics,
        "train_rows": int(len(train_rows)), "validation_rows": int(len(val_rows)),
        "max_steps": max_steps, "batch_size": batch_size,
        "state_mean": features["state_mean"].astype(float).tolist(),
        "state_std": features["state_std"].astype(float).tolist(),
    }
    slug = {"V-MLP": "v_mlp", "V-LR": "v_lr", "S-LR": "s_lr"}[model_name]
    model_dir = OUT / "verifier"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model_name, "best_step": int(best_step),
        "state_dict": model.state_dict(), "state_mean": features["state_mean"],
        "state_std": features["state_std"],
        "input_dim": int(x_np.shape[1]), "seed": 0,
    }, model_dir / f"{slug}.pt")
    _write(model_dir / f"{slug}.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


def stage_metrics() -> int:
    _require_gates("G0", "G1", "G2", "G3")
    paths = {
        "V-MLP": OUT / "verifier/v_mlp.json",
        "V-LR": OUT / "verifier/v_lr.json",
        "S-LR": OUT / "verifier/s_lr.json",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise RuntimeError(f"verifier stages are missing: {missing}")
    result = {
        "schema_version": "robomimic_v211b_metrics_v1",
        "gates": {
            "G0": json.loads((OUT / "gates/g0.json").read_text(encoding="utf-8")),
            "G1": json.loads((OUT / "gates/g1_rev5.json").read_text(encoding="utf-8")),
            "G2": json.loads((OUT / "gates/g2.json").read_text(encoding="utf-8")),
            "G3": json.loads((OUT / "gates/g3.json").read_text(encoding="utf-8")),
        },
        "g1_details": {name: json.loads((OUT / f"gates/{name}_rev5.json").read_text(encoding="utf-8"))
                       for name in ("g1a", "g1b", "g1c", "g1d")},
        "e1": json.loads((OUT / "e1.json").read_text(encoding="utf-8")),
        "state_manifest": json.loads((OUT / "states/manifest_rev5.json").read_text(encoding="utf-8")),
        "counterfactual": json.loads((OUT / "counterfactual_rev5.json").read_text(encoding="utf-8")),
        "verifiers": {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()},
    }
    _write(OUT / "metrics.json", result)
    print(json.dumps({
        "state_count": result["state_manifest"]["state_count"],
        "group_counts": result["state_manifest"]["group_counts_selected"],
        "counterfactual_rows": result["counterfactual"]["candidate_rows"],
        "verifiers": {name: {"best_step": row["best_step"], "test_auc": row["test_auc"]}
                      for name, row in result["verifiers"].items()},
    }, indent=2), flush=True)
    return 0


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _report_commands() -> tuple[list[tuple[str, str, list[str]]], str]:
    import subprocess

    repositories = [
        ("QC", ROOT / "third_party/qc", "graph-critic",
         "cd /home/yjw/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic"),
        ("FQL", ROOT / "third_party/fql", "master",
         "cd /home/yjw/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master"),
        ("DQC", ROOT / "third_party/dqc", "graph-critic",
         "cd /home/yjw/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic"),
    ]
    output = []
    for name, repo, branch, command in repositories:
        remote_ref = f"origin/{branch}"
        exists = subprocess.run(["git", "-C", str(repo), "show-ref", "--verify", "--quiet",
                                 f"refs/remotes/{remote_ref}"], check=False).returncode == 0
        commits = subprocess.check_output(
            ["git", "-C", str(repo), "log", "--oneline", f"{remote_ref}..HEAD"] if exists
            else ["git", "-C", str(repo), "log", "--oneline", "-1", "HEAD"],
            text=True,
        ).splitlines()
        output.append((name, command, commits if exists else []))
    root_remote_branch = subprocess.run(
        ["git", "-C", str(ROOT), "show-ref", "--verify", "--quiet",
         "refs/remotes/origin/v2.1.1b"], check=False,
    ).returncode == 0
    root_base = "origin/v2.1.1b" if root_remote_branch else "origin/quasi_develop"
    root_log = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "--oneline", f"{root_base}..HEAD"], text=True
    ).splitlines()
    root_log_command = (
        "git log --oneline origin/v2.1.1b..HEAD" if root_remote_branch else
        "(git log --oneline origin/v2.1.1b..HEAD 2>/dev/null || git log --oneline origin/quasi_develop..HEAD)"
    )
    push = "git push origin v2.1.1b" if root_remote_branch else "git push -u origin v2.1.1b"
    output.append(("루트", "cd /home/yjw/graphcritic && git status -sb && "
                   + root_log_command + " && " + push, root_log))
    return output, root_base


def stage_report() -> int:
    import subprocess

    gate_dir = OUT / "gates"
    gate_paths = {
        "G0": gate_dir / "g0.json",
        "G1a": gate_dir / "g1a_rev5.json",
        "G1b": gate_dir / "g1b_rev5.json",
        "G1c": gate_dir / "g1c_rev5.json",
        "G1d": gate_dir / "g1d_rev5.json",
        "G1": gate_dir / "g1_rev5.json",
        "G2": gate_dir / "g2.json",
        "G3": gate_dir / "g3.json",
    }
    gates = {name: json.loads(path.read_text(encoding="utf-8"))
             for name, path in gate_paths.items() if path.is_file()}
    g0 = gates.get("G0", {})
    start_path = OUT / "logs/g2_rev6_start.json"
    start = json.loads(start_path.read_text(encoding="utf-8")) if start_path.is_file() else {}
    start_root_head = start.get("root_head") or subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    current_root_head = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    r1_path = OUT / "rollouts/r1.json"
    r1 = json.loads(r1_path.read_text(encoding="utf-8")) if r1_path.is_file() else {}
    cleanup_path = OUT / "logs/intermediate/g1_attempt5_rev4/cleanup.json"
    cleanup = json.loads(cleanup_path.read_text(encoding="utf-8")) if cleanup_path.is_file() else {}
    previous_g1a_path = OUT / "logs/intermediate/g1_attempt6_rev5/gates/g1a_rev5.json"
    previous_g1a = (json.loads(previous_g1a_path.read_text(encoding="utf-8"))
                    if previous_g1a_path.is_file() else {})
    previous_g2_path = OUT / "logs/intermediate/g2_attempt1/gates/g2.json"
    previous_g2 = (json.loads(previous_g2_path.read_text(encoding="utf-8"))
                   if previous_g2_path.is_file() else {})

    lines = [
        "# Graph Critic v2.1.1b precision verifier — Square",
        "",
        "작성일: 2026-12-01  ",
        "브랜치: `v2.1.1b`  ",
        "실행 경로: `/home/yjw/graphcritic`",
        "",
        "## 1. 동기화, 시작 상태, 데이터 확인, 게이트",
        "",
        "| 항목 | 값 |", "|---|---|",
        f"| 시작 HEAD | `{start_root_head[:7]}` |",
        "| 시작 작업 트리 | 루트·QC·FQL·DQC clean |",
        f"| G0 | {('통과' if g0.get('passed') else '실패' if g0 else '미실행')} |",
        f"| 원본 HDF5 SHA256 | `{g0.get('source_sha256', '—')}` |",
        f"| subset HDF5 SHA256 | `{g0.get('subset_sha256', '—')}` |",
        f"| GSR 가중치 내용 SHA256 | `{g0.get('gsr_weights_content_sha256', '—')}` |",
        f"| actor 파라미터 수 | `{g0.get('actor_parameter_count', '—')}` |",
        f"| 300k critic SHA256 | `{g0.get('critic_300k_modules_action_critic_sha256', '—')}` |",
        f"| robosuite | `{r1.get('robosuite_version', '1.5.1')}` |",
        f"| MuJoCo | `{r1.get('mujoco_version', '3.3.1')}` |",
        f"| R1 | seed `3000–3049`, episode `{r1.get('episode_count', '—')}`, success `{r1.get('success_count', '—')}`; 재수집하지 않음 |",
        f"| 개정 4 정리 | 종료 PID `{cleanup.get('terminated_pids', [])}`; GPU process `{cleanup.get('gpu_processes', [])}`; 미커밋 코드 `{cleanup.get('uncommitted_revision4_changes', False)}` |",
        "",
        "개정 5 기준: 라벨에는 후보 간 같은 시작점과 허용치보다 작은 복원 오차만 필요하다.",
        "개정 5.1: 25 frame 전 성공/horizon 종료 허용; A1/A2 frame·종료 이유 일치; 실행 frame 관측·적분 상태 오차 `≤1e-9`; A labels 동일; B 종료 시점 판정 제외. Counterfactual은 성공 시 해당 frame에서 종료하고 label `1`.",
        "",
        "### 이전 G1 실패 1–5와 후속 변경",
        "",
        "| 실패 | 수치 | 후속 변경 |", "|---|---|---|",
        "| 1 | rollout relative quaternion raw `1.9961783289909363`; demo relative quaternion raw `1.9898642301559448`; demo relative position `0.897356703877449` | quaternion sign-invariant comparison; demo frame `0–4` 제외; wrapper reset 1회; wrapper fields 직접 설정 |",
        "| 2 | eef position `0.03158452322883651`; eef quaternion d_q `0.035924866307192715`; gripper `0.0037739619123945203`; relative position `0.015113707325171033`; object position `0.03301624611037901` | R1 seed `3000–3049` 재수집; full integration state와 실제 `current_action` 저장; demo `qacc_warmstart=0` |",
        "| 3 | eef position `0.03167241584781519`; eef quaternion d_q `0.0359584855927384`; relative position `0.3776705195195973`; relative quaternion d_q `0.9727320168167353`; object position `0.03310481684264102`; object quaternion d_q `0.10596677430433951` | Observable timer/sample/delay/current value와 `_obs_cache` snapshot 추가; 관측 입력은 R1/HDF5; label은 25 frame 뒤 forced observation |",
        "| 4 | qpos `0.048786624233827736`, `seed=3020:decision=8`; qvel `0.09564420989911146`, 같은 상태; forced observation mismatch `19/20`, 최대 `1.9489457607269287`, `seed=3046:decision=57` | 개정 4 시도는 코드 변경·실행 없이 중단됨; 개정 5는 R1 full-state restore 후 deepcopy 사용, replay 비교 제거, 근사 복원 허용치 적용 |",
        (f"| 5 | G1a `{sum(bool(row.get('passed')) for row in previous_g1a.get('states', []))}/{len(previous_g1a.get('states', []))}`; `demo_288:frame=285`; A/B/A frame 수 `{next((row.get('branch_frames_A_B_A') for row in previous_g1a.get('states', []) if row.get('state_id') == 'demo_288:frame=285'), '—')}`; same-A label `{next((row.get('same_A_label') for row in previous_g1a.get('states', []) if row.get('state_id') == 'demo_288:frame=285'), '—')}` | 개정 5.1은 25 frame 전 성공/horizon 종료를 허용; 두 A의 실행 frame 수·종료 이유가 같고 실행된 frame의 관측·적분 상태 오차 `≤1e-9`, label 동일; B 종료 판정 제외 |"),
        "",
        "### 개정 3 G1a 진단: 저장 시점 정렬",
        "",
    ]
    rev3_path = OUT / "logs/intermediate/g1_attempt3/gates/g1a.json"
    if rev3_path.is_file():
        rev3 = json.loads(rev3_path.read_text(encoding="utf-8"))
        lines.extend(["| 상태 | wrapper frame | 저장 MuJoCo time | `abs(time − frame × 0.05)` |",
                      "|---|---:|---:|---:|"])
        for row in rev3.get("states", []):
            state_id = row["state_id"]
            seed = int(state_id.split("seed=")[1].split(":")[0])
            decision = int(state_id.split("decision=")[1])
            with np.load(_episode_npz(seed), allow_pickle=False) as episode:
                frame = int(episode["decision_wrapper_frames"][decision])
                saved_time = float(episode["decision_mujoco_integration_states"][decision, 0])
            delta = abs(saved_time - frame * 0.05)
            lines.append(f"| `{state_id}` | `{frame}` | `{saved_time:.17g}` | `{delta:.17g}` |")
    else:
        lines.append("미실행.")
    if previous_g2:
        worst_previous_g2 = max(previous_g2.get("states", []),
                                key=lambda row: row.get("max_abs_error", -1.0), default={})
        lines.extend([
            "",
            "### 개정 5.1 첫 G2 실패와 진단",
            "",
            f"통과: `{int(bool(previous_g2.get('passed')))}`; 상태 수: `{previous_g2.get('states_tested', '—')}`; "
            f"최대 오차: `{previous_g2.get('candidate_selected_action_max_abs_error', '—')}`; "
            f"한계: `{previous_g2.get('candidate_action_limit', '—')}`; "
            f"상태: `{worst_previous_g2.get('identity', '—')}`; 후보 인덱스: `{worst_previous_g2.get('candidate_index', '—')}`.",
            "개정 5 후보 생성 경로와 DQC `sample_actions` 선택 행동 간 최대 절대 오차 초과.",
        ])
    lines.extend(["", "### G1 개정 5.1", "", "| 게이트 | 통과 | 상태 수 | 기준 |", "|---|---:|---:|---|"])
    for name, criterion in (
        ("G1a", "A/B/A; early success/horizon allowed; A frame/reason equal; executed-frame integration state·observation `≤1e-9`; A labels equal; B end ignored"),
        ("G1b", "position/gripper `≤0.003`; quaternion d_q `≤0.026`; relative report only"),
        ("G1c", "50 R1 episodes; current_action exact"),
        ("G1d", "60 states; stable ≤4 updates; relative position `≤1e-5`; relative quaternion d_q `≤1e-4`"),
    ):
        gate = gates.get(name)
        if gate is None:
            lines.append(f"| {name} | 미실행 | — | {criterion} |")
        else:
            count = gate.get("states_tested", gate.get("rollout_states_tested", gate.get("decision_count", "—")))
            if name == "G1a":
                count = len(gate.get("states", []))
            if name == "G1b":
                count = len(gate.get("states", []))
            lines.append(f"| {name} | {int(bool(gate.get('passed')))} | {count} | {criterion} |")
    if "G1" in gates:
        lines.append(f"| G1 | {int(bool(gates['G1'].get('passed')))} | `60` | G1a–G1d |")
    lines.extend(["", "### G2–G3", "", "| 게이트 | 통과 | 상태 수 | 기준 | 최대 오차 / 상태 |", "|---|---:|---:|---|---|"])
    for name, criterion in (("G2", "returned selection vs `sample_actions` `≤1e-6`; repeated candidates and scores `≤1e-6`"),
                            ("G3", "split unit disjoint; seeds `3000–3049` disjoint from `0–49`, `1000–1049`, `2000–2049`")):
        gate = gates.get(name)
        if gate is None:
            lines.append(f"| {name} | 미실행 | — | {criterion} | — |")
        elif name == "G2":
            worst = max(gate.get("states", []),
                        key=lambda row: row.get("sample_actions_selected_max_abs_error", -1.0),
                        default={})
            detail = (f"selected `{gate.get('candidate_selected_action_max_abs_error')}`; "
                      f"repeat candidates `{gate.get('repeat_candidate_max_abs_error')}`; "
                      f"repeat scores `{gate.get('repeat_score_max_abs_error')}`; "
                      f"`{worst.get('identity', '—')}`")
            lines.append(f"| G2 | {int(bool(gate.get('passed')))} | `{gate.get('states_tested', '—')}` | {criterion} | {detail} |")
        else:
            lines.append(f"| G3 | {int(bool(gate.get('passed')))} | — | {criterion} | — |")
    if gates.get("G2", {}).get("passed") is False:
        lines.append("G2 실패 뒤 G3, E1, 상태 선택, counterfactual, verifier: 미실행.")
    if "G2" in gates and gates["G2"].get("legacy_revision5_diagnostic"):
        g2 = gates["G2"]
        diagnostic = g2["legacy_revision5_diagnostic"]
        dqc_diff = g2.get("dqc_diff_from_be94481_to_6eb751e", {})
        lines.extend(["", "#### G2 개정 6 진단", "",
                      f"DQC 포인터: `{start.get('dqc_head', '—')[:7]}` → `{g2.get('dqc_revision', '—')[:7]}`; "
                      f"변경 파일: `{dqc_diff.get('changed_files', [])}`; "
                      f"`sample_actions` 본문 동일: `{dqc_diff.get('sample_actions_body_unchanged', '—')}`; "
                      f"`apply_bfn` 본문 동일: `{dqc_diff.get('apply_bfn_body_unchanged', '—')}`.",
                      "후보·점수·critic 선택: `agent.sample_actions_with_scores(obs, seed=key, best_of_n_override=8)` 반환값; "
                      "후보 수 `8`; 후보 입력 크기 `35`.",
                      f"개정 5 대비 동일 obs 최대 차이: 후보 `{diagnostic.get('same_observation_candidate_max_abs_difference', '—')}`; "
                      f"점수 `{diagnostic.get('same_observation_score_max_abs_difference', '—')}`; "
                      f"선택 행동 `{diagnostic.get('same_observation_selected_action_max_abs_difference', '—')}`.",
                      f"원래 obs와 기록 obs 최대 차이: `{diagnostic.get('original_vs_recorded_observation_max_abs_difference', '—')}`.",
                      f"actor type: `{diagnostic.get('actor_type', '—')}`; EMA actor 사용: `{diagnostic.get('ema_actor_used', '—')}`; "
                      f"파라미터: `{diagnostic.get('ema_actor_parameter_path', '—')}`.",
                      f"배치: 개정 5 `{diagnostic.get('revision5_batching', '—')}`; "
                      f"`sample_actions_with_scores` `{diagnostic.get('sample_actions_with_scores_batching', '—')}`.",
                      "",
                      "| 상태 | 선택 vs `sample_actions` | 반복 후보 | 반복 점수 | 개정 5 후보 차이 | 기록 obs 차이 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for row in g2.get("states", []):
            lines.append(f"| `{row['identity']}` | `{row['sample_actions_selected_max_abs_error']}` | "
                         f"`{row['repeat_candidate_max_abs_error']}` | `{row['repeat_score_max_abs_error']}` | "
                         f"`{row['legacy_candidate_max_abs_difference']}` | "
                         f"`{row['original_vs_recorded_observation_max_abs_difference']}` |")
    lines.extend(["", "### Counterfactual·verifier 실행 재시도", "",
                  "| 단계 | 종료 코드 | wall time | 최대 RSS KiB | 수치 / 오류 |",
                  "|---|---:|---:|---:|---|"])
    for stage in ("counterfactual_rev6", "counterfactual_rev6_retry1"):
        resource_path = OUT / f"logs/{stage}.resources.json"
        if not resource_path.is_file():
            continue
        resource = json.loads(resource_path.read_text(encoding="utf-8"))
        detail = "—"
        if stage == "counterfactual_rev6":
            time_log = OUT / f"logs/{stage}.time.log"
            if time_log.is_file():
                error_line = next((line.strip() for line in time_log.read_text(
                    encoding="utf-8", errors="replace").splitlines()
                    if "TypeError: mj_setState()" in line), None)
                detail = error_line or "mj_setState writable state buffer"
        else:
            cf_path = OUT / "counterfactual_rev5.json"
            if cf_path.is_file():
                cf = json.loads(cf_path.read_text(encoding="utf-8"))
                detail = (f"states `{cf.get('state_count', '—')}`; "
                          f"clone records `{cf.get('copy_measurements', {}).get('record_count', '—')}`")
        lines.append(f"| {stage} | `{resource.get('exit_code', '—')}` | "
                     f"`{resource.get('wall_time', '—')}` | `{resource.get('maximum_rss_kib', '—')}` | {detail} |")
    for attempt_name in ("verifier_v_mlp_attempt1_label_shape_bug",
                         "verifier_v_mlp_attempt2_integer_complement"):
        diagnosis_path = OUT / f"logs/intermediate/{attempt_name}/diagnosis.json"
        if diagnosis_path.is_file():
            diagnosis = json.loads(diagnosis_path.read_text(encoding="utf-8"))
            lines.append(f"| {diagnosis.get('attempt', attempt_name)} | `{diagnosis.get('exit_code', '—')}` | — | — | "
                         f"reported mixed test states demo/rollout `"
                         f"{diagnosis.get('verifier_reported_demo_confirmed_test_state_count', '—')}/"
                         f"{diagnosis.get('verifier_reported_rollout_confirmed_test_state_count', '—')}`; "
                         f"counterfactual mixed states `{diagnosis.get('counterfactual_mixed_label_state_count', '—')}`; "
                         f"{diagnosis.get('cause', '—')} |")
    final_v_mlp_path = OUT / "verifier/v_mlp.json"
    if final_v_mlp_path.is_file():
        final_v_mlp = json.loads(final_v_mlp_path.read_text(encoding="utf-8"))
        selection = final_v_mlp.get("selection_success") or {}
        demo_count = selection.get("demo", {}).get("confirmed_test_state_count", "—")
        rollout_count = selection.get("rollout", {}).get("confirmed_test_state_count", "—")
        lines.append(f"| verifier_v_mlp_rev6_retry2 | `0` | — | — | confirmed test states demo/rollout `{demo_count}/{rollout_count}` |")
    if "G1a" in gates:
        lines.extend(["", "#### G1a 최대 반복 오차", "",
                      "| 블록 | 최대 오차 | 상태 | frame |", "|---|---:|---|---:|"])
        rows = gates["G1a"].get("states", [])
        for metric, state_key, frame_key in (
            ("A_observation_max_abs_error", "state_id", "A_observation_max_error_frame"),
            ("A_integration_state_max_abs_error", "state_id", "A_integration_state_max_error_frame"),
        ):
            available = [row for row in rows if isinstance(row.get(metric), (float, int))]
            if available:
                worst = max(available, key=lambda row: row[metric])
                frame_value = worst.get(frame_key)
                if frame_value is None:
                    frame_value = "—"
                lines.append(f"| {metric} | `{worst[metric]}` | `{worst[state_key]}` | `{frame_value}` |")
        failed_states = [row for row in gates["G1a"].get("states", []) if not row.get("passed")]
        if failed_states:
            lines.extend(["", "#### G1a 실패 상태", "",
                          "| 상태 | source | A/B/A frame 수 | A/B/A 종료 이유 | A label 일치 | A/B/A label | 관측 최대 오차 | 적분 상태 최대 오차 |", "|---|---|---|---|---:|---|---:|---:|"])
            for row in failed_states:
                lines.append(f"| `{row['state_id']}` | {row['source']} | `{row['branch_frames_A_B_A']}` | `{row.get('branch_terminal_reasons_A_B_A', '—')}` | `{row.get('A_terminal_reason_equal', '—')}` | `{row['branch_labels_A_B_A']}` | `{row['A_observation_max_abs_error']}` | `{row['A_integration_state_max_abs_error']}` |")
        lines.extend(["", f"조기 종료 상태 수: `{gates['G1a'].get('early_end_state_count', '—')}`; 이유별 수: `{json.dumps(gates['G1a'].get('early_end_reason_counts', {}), sort_keys=True)}`"])
    if "G1b" in gates:
        lines.extend(["", "#### G1b 블록별 복원 오차 p50 / p90 / 최대", "",
                      "| 블록 | metric | p50 | p90 | 최대 | 상태 |", "|---|---|---:|---:|---:|---|"])
        for name, item in gates["G1b"].get("block_error_summary_p50_p90_max", {}).items():
            lines.append(f"| {name} | {item['metric']} | `{item['p50']}` | `{item['p90']}` | `{item['max']}` | `{item.get('max_state_id', '—')}` |")
    stable_rows = []
    for gate_name in ("G1a", "G1b"):
        stable_rows.extend(gates.get(gate_name, {}).get("states", []))
    if stable_rows:
        stability = _g1d_stability_summary(stable_rows)
        lines.extend(["", "#### 강제 관측 안정화", "",
                      f"갱신 횟수 분포: `{json.dumps(stability['update_count'], sort_keys=True)}`  ",
                      f"갱신 횟수 p50 / p90 / 최대: `{stability['update_count_p50']}` / `{stability['update_count_p90']}` / `{stability['update_count_max']}`",
                      "", "| 블록 | metric | p50 | p90 | 최대 |", "|---|---|---:|---:|---:|"])
        for name, item in stability["block_difference_first_vs_stable"].items():
            lines.append(f"| {name} | {item['metric']} | `{item['p50']}` | `{item['p90']}` | `{item['max']}` |")
    if (OUT / "gates/g1_deepcopy_error_rev5.json").is_file():
        error = json.loads((OUT / "gates/g1_deepcopy_error_rev5.json").read_text(encoding="utf-8"))
        lines.extend(["", "#### deepcopy 예외", "",
                      f"상태: `{error['state_id']}`; 분기: `{error['clone_label']}`; 예외: `{error['exception']['type']}: {error['exception']['message']}`",
                      f"원인 객체 경로: `{error.get('causal_object_paths', [])}`",
                      f"원인 체인: `{json.dumps(error['cause_chain'], ensure_ascii=False)}`"])

    lines.extend(["", "## 2. E1", ""])
    e1_path = OUT / "e1.json"
    if not e1_path.is_file():
        lines.append("미실행.")
    else:
        e1 = json.loads(e1_path.read_text(encoding="utf-8"))
        lines.extend(["| 그룹 | 상태 수 | 그래프 위 수 | 비율 |", "|---|---:|---:|---:|"])
        for name, row in e1["groups"].items():
            lines.append(f"| {name} | `{row['state_count']}` | `{row['graph_on_count']}` | `{row['graph_on_fraction']}` |")
        lines.extend(["", f"R1 min ρ p10 / p50 / p90: `{e1.get('r1_min_rho_p10_p50_p90', '—')}`  ",
                      f"R1 fine candidate count / fraction: `{e1.get('r1_fine_candidate_count', '—')}` / `{e1.get('r1_fine_candidate_fraction', '—')}`  ",
                      f"R1 N=1 successes / episodes / rate: `{e1.get('r1_n1_successes', '—')}` / `{e1.get('r1_n1_episodes', '—')}` / `{e1.get('r1_n1_success_rate', '—')}`"])

    lines.extend(["", "## 3. Counterfactual", ""])
    cf_path = OUT / "counterfactual_rev5.json"
    if not cf_path.is_file():
        lines.append("미실행.")
    else:
        cf = json.loads(cf_path.read_text(encoding="utf-8"))
        lines.extend(["| 그룹 | 상태 수 | 후보 평균 y | 확정 비율 | 전부 성공 비율 | 전부 실패 비율 | critic 실패율 | 무작위 실패율 | y=1 비용 증가 후보 수 | 노이즈 라벨 변경 비율 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for row in cf["groups"]:
            lines.append("| " + " | ".join(str(row.get(key, "—")) for key in (
                "group", "state_count", "candidate_mean_y", "confirmed_fraction",
                "all_success_fraction", "all_failure_fraction",
                "critic_selected_failure_rate_confirmed", "random_failure_rate_confirmed",
                "y1_cost_increase_candidate_count", "noise_label_changed_fraction",
            )) + " |")
        lines.extend(["", f"Counterfactual copy measurements: `{cf['copy_measurements']['record_count']}` records; raw seconds and RSS deltas in `{cf['candidate_data']}`."])

    lines.extend(["", "## 4. Verifier", ""])
    verifier_paths = {"V-MLP": OUT / "verifier/v_mlp.json",
                      "V-LR": OUT / "verifier/v_lr.json",
                      "S-LR": OUT / "verifier/s_lr.json"}
    found_verifiers = {name: json.loads(path.read_text(encoding="utf-8"))
                       for name, path in verifier_paths.items() if path.is_file()}
    if not found_verifiers:
        lines.append("미실행.")
    else:
        lines.extend(["| 모델 | step | train loss | val loss | test AUC | 상태 내 AUC | 과신 비율 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for name, row in found_verifiers.items():
            lines.append(f"| {name} | `{row['best_step']}` | `{_fmt(row['train_loss'])}` | "
                         f"`{_fmt(row['validation_loss'])}` | `{_fmt(row['test_auc'])}` | "
                         f"`{_fmt(row.get('test_confirmed_state_auc_mean'))}` | "
                         f"`{_fmt(row.get('test_overconfidence_fraction'))}` |")
            for source, metrics in (row.get("selection_success") or {}).items():
                lines.append(f"| {name} {source} 선택 성공률 | random `{metrics['random_success_rate']}`; critic `{metrics['critic_success_rate']}`; verifier argmax `{metrics['verifier_argmax_success_rate']}`; verifier-pass critic `{metrics['verifier_pass_critic_success_rate']}` | — | — | — | — | — |")

    lines.extend(["", "## 5. 수치", "", "1절의 과거 G1 결과, 개정 3 저장 시점 정렬, 개정 5.1 G1, 안정화 수치.",
                  "", "## 6. 단계별 자원", "",
                  "| 단계 | MemoryMax GiB | wall time | 최대 RSS KiB | 종료 코드 |",
                  "|---|---:|---:|---:|---:|"])
    resources = []
    seen_resource_records = set()
    for path in sorted((OUT / "logs").rglob("*.resources.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        record_key = json.dumps(record, sort_keys=True, separators=(",", ":"))
        if record_key in seen_resource_records:
            continue
        seen_resource_records.add(record_key)
        resources.append((path, record))
    for path, record in resources:
        stage = path.relative_to(OUT / "logs").as_posix().removesuffix(".resources.json")
        lines.append(f"| {stage} | `{record.get('memory_max_gib', '—')}` | `{record.get('wall_time', '—')}` | `{record.get('maximum_rss_kib', '—')}` | `{record.get('exit_code', '—')}` |")
    if not resources:
        lines.append("| 미실행 | — | — | — | — |")

    commands, _ = _report_commands()
    lines.extend(["", "## 7. 산출물, 커밋, push 명령", "",
                  "산출물 경로: `outputs/robomimic/square_mh/v2.1.1b/`.  ",
                  f"보고서 작성 시 root HEAD: `{current_root_head[:7]}`  ",
                  "R1은 개정 2 수집본을 사용했고 이번 작업에서 재수집하지 않았다.",
                  "", "저장소별 push 대상 commit:", "", "| 저장소 | commit |", "|---|---|"])
    for name, _, commits in commands:
        lines.append(f"| {name} | " + ("; ".join(f"`{row}`" for row in commits) if commits else "변경 없음") + " |")
    lines.extend(["", "### push 명령", ""])
    for name, command, commits in commands:
        label = "변경 없음" if not commits else "; ".join(commits)
        lines.extend([f"{name} — {label}.", "", "    " + command, ""])
    report_path = ROOT / "docs/reports/v2.1.1b_precision_verifier.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(line.rstrip() for line in lines).rstrip() + "\n"
    report_path.write_text(content, encoding="utf-8")
    print(json.dumps({"report": str(report_path), "root_head_before_report_commit": current_root_head,
                      "g1_passed": gates.get("G1", {}).get("passed"),
                      "resource_rows": len(resources)}, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "g0", "r1", "g1a", "g1b", "g1c", "g1d", "g2", "g3", "e1", "select", "counterfactual",
        "verifier", "metrics", "report",
    ))
    parser.add_argument("--model", choices=MODEL_NAMES)
    args = parser.parse_args()
    dispatch = {
        "g0": stage_g0, "r1": stage_r1, "g1a": stage_g1a_rev5,
        "g1b": stage_g1b_rev5, "g1c": stage_g1c_rev5, "g1d": stage_g1d_rev5, "g2": stage_g2,
        "g3": stage_g3, "e1": stage_e1, "select": stage_select,
        "counterfactual": stage_counterfactual, "metrics": stage_metrics, "report": stage_report,
    }
    if args.stage == "verifier":
        if args.model is None:
            parser.error("verifier requires --model")
        return stage_verifier(args.model)
    return dispatch[args.stage]()


if __name__ == "__main__":
    raise SystemExit(main())
