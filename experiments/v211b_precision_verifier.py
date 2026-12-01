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
    mujoco.mj_setState(model, data, np.asarray(state, dtype=np.float64), state_spec)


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


def _observation_pipeline(env) -> dict:
    native = env.env.env
    observables = {}
    for name, observable in native._observables.items():
        value = observable._current_observed_value
        observables[name] = {
            "time_since_last_sample": float(observable._time_since_last_sample),
            "sampled": bool(observable._sampled),
            "current_delay": float(observable._current_delay),
            "current_observed_value": copy.deepcopy(value),
        }
    return {
        "observable_names": list(native._observables.keys()),
        "observables": observables,
        "obs_cache": copy.deepcopy(native._obs_cache),
    }


def _restore_observation_pipeline(env, snapshot: dict) -> None:
    native = env.env.env
    expected_names = snapshot["observable_names"]
    if list(native._observables.keys()) != expected_names:
        raise ValueError("snapshot Observable names do not match the active robosuite environment")
    for name, state in snapshot["observables"].items():
        observable = native._observables[name]
        observable._time_since_last_sample = float(state["time_since_last_sample"])
        observable._sampled = bool(state["sampled"])
        observable._current_delay = float(state["current_delay"])
        observable._current_observed_value = copy.deepcopy(state["current_observed_value"])
    native._obs_cache = copy.deepcopy(snapshot["obs_cache"])


def _force_wrapper_observation(env) -> np.ndarray:
    observation = env.env.get_observation()
    return np.concatenate(
        [np.asarray(observation[key], dtype=np.float32) for key in OBS_KEYS], axis=-1
    )


def _finish_snapshot_preparation(env) -> dict:
    first_forced_observation = _force_wrapper_observation(env)
    forced_observation = _force_wrapper_observation(env)
    repeat_error = float(np.max(np.abs(first_forced_observation - forced_observation)))
    native = env.env.env
    for observable in native._observables.values():
        observable._time_since_last_sample = 0.0
        observable._sampled = False
    gripper_action = np.asarray(_panda_gripper(env).current_action).copy()
    wrapper_state = np.asarray(
        [int(env.t), float(env.episode_return), int(env.episode_length)], dtype=np.float64
    )
    return {
        "mujoco_state": _get_mujoco_integration_state(env),
        "gripper_current_action": gripper_action,
        "wrapper_state": wrapper_state,
        "observation_pipeline": _observation_pipeline(env),
        "forced_observation": forced_observation,
        "forced_observation_repeat_max_abs_error": repeat_error,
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


def _restore_snapshot(env, snapshot: dict) -> None:
    mujoco, model, data, state_spec = _mujoco_parts(env)
    mujoco.mj_setState(model, data, np.asarray(snapshot["mujoco_state"], dtype=np.float64), state_spec)
    _panda_gripper(env).current_action = np.asarray(snapshot["gripper_current_action"]).copy()
    wrapper = np.asarray(snapshot["wrapper_state"], dtype=np.float64)
    env.t = int(wrapper[0])
    env.episode_return = float(wrapper[1])
    env.episode_length = int(wrapper[2])
    mujoco.mj_forward(model, data)
    _restore_observation_pipeline(env, snapshot["observation_pipeline"])


def _restore_sim_state_only(env, sim_state: np.ndarray, frame: int,
                            gripper_current_action: np.ndarray) -> np.ndarray:
    env.env.reset_to({"states": np.asarray(sim_state)})
    env.t = int(frame)
    env.episode_return = 0
    env.episode_length = 0
    _panda_gripper(env).current_action = np.asarray(gripper_current_action).copy()
    mujoco, model, data, _ = _mujoco_parts(env)
    mujoco.mj_forward(model, data)
    return _force_wrapper_observation(env)


def _write_pipeline_snapshots(snapshots: list[dict], directory: Path) -> dict:
    if not snapshots:
        raise ValueError("cannot write an empty observation-pipeline snapshot set")
    directory.mkdir(parents=True, exist_ok=True)
    first = snapshots[0]["observation_pipeline"]
    observable_names = list(first["observable_names"])
    if any(row["observation_pipeline"]["observable_names"] != observable_names for row in snapshots):
        raise ValueError("Observable names differ across selected snapshots")
    cache_names = sorted(set().union(*(row["observation_pipeline"]["obs_cache"].keys()
                                       for row in snapshots)))
    observable_times = np.empty((len(snapshots), len(observable_names)), dtype=np.float64)
    observable_sampled = np.empty((len(snapshots), len(observable_names)), dtype=np.bool_)
    observable_delays = np.empty((len(snapshots), len(observable_names)), dtype=np.float64)
    observable_values = []
    for obs_index, name in enumerate(observable_names):
        values = [np.asarray(row["observation_pipeline"]["observables"][name]
                             ["current_observed_value"]) for row in snapshots]
        shape, dtype = values[0].shape, values[0].dtype
        if any(value.shape != shape or value.dtype != dtype for value in values):
            raise ValueError(f"Observable value shape or dtype changed for {name}")
        value_path = directory / f"observable_value_{obs_index:03d}.npy"
        value_mm = np.lib.format.open_memmap(
            value_path, mode="w+", dtype=dtype, shape=(len(snapshots), *shape)
        )
        for state_index, row in enumerate(snapshots):
            observable = row["observation_pipeline"]["observables"][name]
            observable_times[state_index, obs_index] = observable["time_since_last_sample"]
            observable_sampled[state_index, obs_index] = observable["sampled"]
            observable_delays[state_index, obs_index] = observable["current_delay"]
            value_mm[state_index] = values[state_index]
        value_mm.flush()
        observable_values.append({"path": value_path.name, "shape": list(shape), "dtype": dtype.str})
    times_path = directory / "observable_times.npy"
    sampled_path = directory / "observable_sampled.npy"
    delays_path = directory / "observable_delays.npy"
    np.save(times_path, observable_times, allow_pickle=False)
    np.save(sampled_path, observable_sampled, allow_pickle=False)
    np.save(delays_path, observable_delays, allow_pickle=False)
    cache_presence = np.zeros((len(snapshots), len(cache_names)), dtype=np.bool_)
    cache_values = []
    for cache_index, name in enumerate(cache_names):
        present = [name in row["observation_pipeline"]["obs_cache"] for row in snapshots]
        exemplar = next(np.asarray(row["observation_pipeline"]["obs_cache"][name])
                        for row, exists in zip(snapshots, present, strict=True) if exists)
        shape, dtype = exemplar.shape, exemplar.dtype
        values = []
        for row, exists in zip(snapshots, present, strict=True):
            if exists:
                value = np.asarray(row["observation_pipeline"]["obs_cache"][name])
                if value.shape != shape or value.dtype != dtype:
                    raise ValueError(f"observation cache shape or dtype changed for {name}")
                values.append(value)
            else:
                values.append(np.zeros(shape, dtype=dtype))
        value_path = directory / f"cache_value_{cache_index:03d}.npy"
        value_mm = np.lib.format.open_memmap(
            value_path, mode="w+", dtype=dtype, shape=(len(snapshots), *shape)
        )
        for state_index, value in enumerate(values):
            cache_presence[state_index, cache_index] = present[state_index]
            value_mm[state_index] = value
        value_mm.flush()
        cache_values.append({"path": value_path.name, "shape": list(shape), "dtype": dtype.str})
    presence_path = directory / "cache_presence.npy"
    np.save(presence_path, cache_presence, allow_pickle=False)
    schema = {
        "observable_names": observable_names,
        "observable_times_path": times_path.name,
        "observable_sampled_path": sampled_path.name,
        "observable_delays_path": delays_path.name,
        "observable_values": observable_values,
        "cache_names": cache_names,
        "cache_presence_path": presence_path.name,
        "cache_values": cache_values,
    }
    schema_path = directory / "schema.json"
    _write(schema_path, schema)
    return {"directory": str(directory.relative_to(ROOT)), "schema": str(schema_path.relative_to(ROOT))}


def _open_pipeline_arrays(schema_path: Path) -> tuple[dict, dict]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    directory = schema_path.parent
    arrays = {
        "observable_times": np.load(directory / schema["observable_times_path"], mmap_mode="r",
                                     allow_pickle=False),
        "observable_sampled": np.load(directory / schema["observable_sampled_path"], mmap_mode="r",
                                       allow_pickle=False),
        "observable_delays": np.load(directory / schema["observable_delays_path"], mmap_mode="r",
                                      allow_pickle=False),
        "observable_values": [np.load(directory / row["path"], mmap_mode="r", allow_pickle=False)
                               for row in schema["observable_values"]],
        "cache_presence": np.load(directory / schema["cache_presence_path"], mmap_mode="r",
                                   allow_pickle=False),
        "cache_values": [np.load(directory / row["path"], mmap_mode="r", allow_pickle=False)
                         for row in schema["cache_values"]],
    }
    return schema, arrays


def _pipeline_snapshot_at(index: int, schema: dict, arrays: dict) -> dict:
    observables = {}
    for obs_index, name in enumerate(schema["observable_names"]):
        observables[name] = {
            "time_since_last_sample": float(arrays["observable_times"][index, obs_index]),
            "sampled": bool(arrays["observable_sampled"][index, obs_index]),
            "current_delay": float(arrays["observable_delays"][index, obs_index]),
            "current_observed_value": np.array(arrays["observable_values"][obs_index][index], copy=True),
        }
    obs_cache = {}
    for cache_index, name in enumerate(schema["cache_names"]):
        if arrays["cache_presence"][index, cache_index]:
            obs_cache[name] = np.array(arrays["cache_values"][cache_index][index], copy=True)
    return {"observable_names": schema["observable_names"],
            "observables": observables, "obs_cache": obs_cache}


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
        path = OUT / "gates" / f"{name.lower()}.json"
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
G1_REPLAY_LIMIT = 1e-9
G1_DEMO_LIMIT = 1e-4


def _g1_selected_states() -> tuple[list[dict], list[dict]]:
    rollout_rows = _rollout_decisions()
    decision_counts = {}
    action_counts = {}
    for seed in ROLLOUT_SEEDS:
        with np.load(_episode_npz(seed), allow_pickle=False) as episode:
            decision_counts[seed] = len(episode["decision_action_starts"])
            action_counts[seed] = len(episode["actions"])
    eligible = [
        row for row in rollout_rows
        if (int(row["decision_index"]) + 1 < decision_counts[row["seed"]]
            and row["action_start"] + 5 <= action_counts[row["seed"]])
    ]
    if len(eligible) < 20:
        raise RuntimeError(f"G1a requires 20 rollout decisions with five recorded actions; found {len(eligible)}")
    selected_roll = [eligible[i] for i in np.random.default_rng(0).permutation(len(eligible))[:20]]

    graph = _load_graph_and_data()
    all_demo = _demo_nodes(graph, max_frame=375, min_frame=5)
    with h5py.File(SOURCE, "r") as source:
        all_demo = [
            row for row in all_demo
            if int(row["frame"]) + 5 < len(source[f"data/{row['demo']}/actions"])
        ]
    if len(all_demo) < 20:
        raise RuntimeError(f"G1b requires 20 demonstration nodes; found {len(all_demo)}")
    selected_demo = [all_demo[i] for i in np.random.default_rng(0).permutation(len(all_demo))[:20]]
    return selected_roll, selected_demo


def _new_g1_component_maxima() -> dict:
    return {
        name: {
            "raw_max_abs": 0.0, "raw_state_id": None, "raw_frame": None,
            "raw_compare": None,
            "d_q_max": 0.0 if kind == "quat" else None,
            "d_q_state_id": None, "d_q_frame": None, "d_q_compare": None,
        }
        for name, (kind, _) in G1_BLOCKS.items()
    }


def _g1_observe(maxima: dict, expected: np.ndarray, actual: np.ndarray,
                state_id: str, frame: int, compare: str) -> None:
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    for name, (kind, selected) in G1_BLOCKS.items():
        delta = np.abs(expected[selected] - actual[selected])
        raw = float(np.max(delta)) if np.all(np.isfinite(delta)) else float("inf")
        entry = maxima[name]
        if raw > entry["raw_max_abs"]:
            entry.update(raw_max_abs=raw, raw_state_id=state_id,
                         raw_frame=int(frame), raw_compare=compare)
        if kind == "quat":
            left, right = expected[selected], actual[selected]
            delta_minus = float(np.max(np.abs(left - right)))
            delta_plus = float(np.max(np.abs(left + right)))
            d_q = min(delta_minus, delta_plus)
            if d_q > entry["d_q_max"]:
                entry.update(d_q_max=d_q, d_q_state_id=state_id,
                             d_q_frame=int(frame), d_q_compare=compare)


def _g1_block_errors(expected: np.ndarray, actual: np.ndarray) -> dict:
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    result = {}
    for name, (kind, selected) in G1_BLOCKS.items():
        delta = np.abs(expected[selected] - actual[selected])
        result[name] = (min(float(np.max(np.abs(expected[selected] - actual[selected]))),
                            float(np.max(np.abs(expected[selected] + actual[selected]))))
                        if kind == "quat" else float(np.max(delta)))
    return result


def _g1_components_pass(maxima: dict, limit: float) -> bool:
    for name, (kind, _) in G1_BLOCKS.items():
        entry = maxima[name]
        value = entry["d_q_max"] if kind == "quat" else entry["raw_max_abs"]
        if value > limit:
            return False
    return True


def _mujoco_qpos_qvel(env, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    mujoco, model, data, state_spec = _mujoco_parts(env)
    if state is None:
        return data.qpos.copy(), data.qvel.copy()
    scratch = mujoco.MjData(model)
    mujoco.mj_setState(model, scratch, np.asarray(state, dtype=np.float64), state_spec)
    return scratch.qpos.copy(), scratch.qvel.copy()


def _qpos_qvel_errors(actual: tuple[np.ndarray, np.ndarray],
                      expected: tuple[np.ndarray, np.ndarray]) -> dict:
    return {
        "qpos": float(np.max(np.abs(actual[0] - expected[0]))),
        "qvel": float(np.max(np.abs(actual[1] - expected[1]))),
    }


def stage_g1a() -> int:
    _require_gates("G0")
    selected_roll, _ = _g1_selected_states()
    physical_maxima = {name: {"max_abs_error": 0.0, "state_id": None}
                       for name in ("qpos", "qvel")}
    latency_errors = {name: [] for name in G1_BLOCKS}
    state_rows = []
    legacy_rows = []
    env = _make_env()
    try:
        for row in selected_roll:
            with np.load(_episode_npz(row["seed"]), allow_pickle=False) as episode:
                actions = np.asarray(episode["actions"], dtype=np.float32)
                decision_index = int(row["decision_index"])
                next_index = decision_index + 1
                frame, start = int(row["frame"]), int(row["action_start"])
                next_start = int(episode["decision_action_starts"][next_index])
                state_id = f"seed={row['seed']}:decision={row['decision_index']}"
                if next_start - start != 5 or start + 5 > len(actions):
                    raise RuntimeError(f"R1 decision pair is not five frames apart: {state_id}")
                snapshot = _prepare_rollout_snapshot(env, row)
                latency = _g1_block_errors(row["observation"], snapshot["forced_observation"])
                for name, value in latency.items():
                    latency_errors[name].append(value)
                replay_complete = True
                for offset in range(5):
                    _, _, terminated, truncated, _ = env.step(actions[start + offset])
                    if (terminated or truncated) and offset < 4:
                        replay_complete = False
                        break
                expected_state = np.asarray(
                    episode["decision_mujoco_integration_states"][next_index], dtype=np.float64
                )
                actual_state = _mujoco_qpos_qvel(env)
                expected_qpos_qvel = _mujoco_qpos_qvel(env, expected_state)
                state_errors = _qpos_qvel_errors(actual_state, expected_qpos_qvel)
                for name, value in state_errors.items():
                    if value > physical_maxima[name]["max_abs_error"]:
                        physical_maxima[name] = {"max_abs_error": value, "state_id": state_id}
                expected_gripper = _unpack_gripper_current_action(
                    episode["decision_gripper_current_actions"][next_index],
                    episode["decision_gripper_current_action_sizes"][next_index],
                )
                actual_gripper = np.asarray(_panda_gripper(env).current_action)
                state_rows.append({
                    "state_id": state_id, "frame": frame,
                    "next_decision_index": next_index,
                    "next_frame": int(episode["decision_wrapper_frames"][next_index]),
                    "replay_complete": replay_complete,
                    "qpos_max_abs_error": state_errors["qpos"],
                    "qvel_max_abs_error": state_errors["qvel"],
                    "current_action_exact": bool(np.array_equal(actual_gripper, expected_gripper)),
                    "current_action_expected": expected_gripper.tolist(),
                    "current_action_actual": actual_gripper.tolist(),
                    "forced_observation_repeat_max_abs_error": snapshot[
                        "forced_observation_repeat_max_abs_error"
                    ],
                    "forced_observation": snapshot["forced_observation"].tolist(),
                })
        for target_seed, target_decision in ((3009, 24), (3035, 54)):
            with np.load(_episode_npz(target_seed), allow_pickle=False) as episode:
                sim_state = np.asarray(episode["decision_states"][target_decision])
                frame = int(episode["decision_wrapper_frames"][target_decision])
                packed = episode["decision_gripper_current_actions"][target_decision]
                size = int(episode["decision_gripper_current_action_sizes"][target_decision])
                gripper = _unpack_gripper_current_action(packed, size)
            restored = _restore_sim_state_only(env, sim_state, frame, gripper)
            relative = np.asarray(restored[9:16], dtype=np.float64)
            legacy_rows.append({
                "state_id": f"seed={target_seed}:decision={target_decision}",
                "relative_observation_block": relative.tolist(),
                "all_zero": bool(np.all(relative == 0.0)),
            })
    finally:
        env.close()
    latency_summary = {
        name: {
            "metric": "d_q" if G1_BLOCKS[name][0] == "quat" else "raw_max_abs",
            "p50": float(np.percentile(values, 50)) if values else None,
            "p90": float(np.percentile(values, 90)) if values else None,
            "max": float(np.max(values)) if values else None,
        }
        for name, values in latency_errors.items()
    }
    result = {
        "schema_version": "robomimic_v211b_g1a_v4",
        "rollout_decisions_tested": len(state_rows),
        "qpos_qvel_limit": G1_REPLAY_LIMIT,
        "physical_maxima": physical_maxima,
        "observation_latency_report_only": latency_summary,
        "revision2_worst_state_report_only": legacy_rows,
        "states": state_rows,
        "passed": bool(len(state_rows) == 20
                       and all(row["replay_complete"] and row["current_action_exact"]
                               and row["forced_observation_repeat_max_abs_error"] == 0.0
                               and row["qpos_max_abs_error"] <= G1_REPLAY_LIMIT
                               and row["qvel_max_abs_error"] <= G1_REPLAY_LIMIT
                               for row in state_rows)
                       and len(legacy_rows) == 2),
    }
    _write(OUT / "gates/g1a.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def stage_g1b() -> int:
    _require_gates("G0", "G1a")
    _, selected_demo = _g1_selected_states()
    restore_maxima = _new_g1_component_maxima()
    state_rows = []
    env = _make_env()
    try:
        with h5py.File(SOURCE, "r") as source:
            for row in selected_demo:
                group = source[f"data/{row['demo']}"]
                frame = int(row["frame"])
                state_id = f"{row['demo']}:frame={frame}"
                snapshot = _prepare_demo_snapshot(env, row["demo"], frame)
                expected = np.concatenate(
                    [np.asarray(group[f"obs/{key}"][frame], dtype=np.float32) for key in OBS_KEYS],
                    axis=-1,
                )
                restore_state_maxima = _new_g1_component_maxima()
                forced = np.asarray(snapshot["forced_observation"], dtype=np.float32)
                _g1_observe(restore_maxima, expected, forced, state_id, frame, "prepared_snapshot")
                _g1_observe(restore_state_maxima, expected, forced, state_id, frame, "prepared_snapshot")
                state_rows.append({
                    "state_id": state_id, "frame": frame,
                    "restore_components": restore_state_maxima,
                    "forced_observation_repeat_max_abs_error": snapshot[
                        "forced_observation_repeat_max_abs_error"
                    ],
                    "forced_observation": forced.tolist(),
                })
    finally:
        env.close()
    result = {
        "schema_version": "robomimic_v211b_g1b_v4",
        "demo_nodes_tested": len(state_rows),
        "snapshot_position_gripper_limit": G1_DEMO_LIMIT,
        "snapshot_quaternion_dq_limit": G1_DEMO_LIMIT,
        "restore_component_maxima": restore_maxima,
        "states": state_rows,
        "passed": bool(len(state_rows) == 20
                       and _g1_components_pass(restore_maxima, G1_DEMO_LIMIT)
                       and all(row["forced_observation_repeat_max_abs_error"] == 0.0
                               for row in state_rows)),
    }
    _write(OUT / "gates/g1b.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def stage_g1c() -> int:
    _require_gates("G0", "G1a", "G1b")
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
                if expected.shape == actual.shape:
                    error = float(np.max(np.abs(expected - actual)))
                    if error > max_abs_error:
                        max_abs_error = error
                        max_error_state = f"seed={seed}:decision={decision_index}"
                else:
                    error = None
                if not equal:
                    mismatch_count += 1
                    episode_mismatches += 1
                    if len(first_mismatches) < 20:
                        first_mismatches.append({
                            "decision_index": decision_index, "action_start": int(start),
                            "expected_shape": list(expected.shape), "actual_shape": list(actual.shape),
                            "expected": expected.tolist(), "actual": actual.tolist(),
                            "max_abs_error": error,
                        })
            episode_rows.append({
                "seed": seed, "decision_count": len(starts),
                "mismatch_count": episode_mismatches, "first_mismatches": first_mismatches,
            })
    result = {
        "schema_version": "robomimic_v211b_g1c_v3", "seeds": list(ROLLOUT_SEEDS),
        "reconstruction_speed": 0.2, "max_abs_error": max_abs_error,
        "max_error_state_id": max_error_state,
        "decision_count": int(sum(row["decision_count"] for row in episode_rows)),
        "mismatch_count": mismatch_count, "episode_results": episode_rows,
        "passed": bool(len(episode_rows) == 50 and mismatch_count == 0 and max_abs_error == 0.0),
    }
    _write(OUT / "gates/g1c.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def _run_g1d_candidate(env, actor, graph: dict, snapshot: dict,
                       candidate: np.ndarray, continuation_keys: list) -> dict:
    _restore_snapshot(env, snapshot)
    observations, qpos_rows, qvel_rows = [], [], []
    success = False
    done = False
    final_obs = None
    all_actions = list(np.asarray(candidate, dtype=np.float32).reshape(5, 7))
    continuation_index = 0
    while len(observations) < 25 and not done:
        if len(observations) < 5:
            action = all_actions[len(observations)]
        else:
            if len(observations) % 5 == 0:
                if continuation_index >= len(continuation_keys):
                    raise RuntimeError("G1d continuation key sequence ended before frame 25")
                continuation_actions = _sample_one_chunk(actor, final_obs, continuation_keys[continuation_index])
                continuation_index += 1
            action = continuation_actions[(len(observations) - 5) % 5]
        final_obs, reward, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
        success = success or bool(float(reward) > 0.0 or _success_info(info))
        observations.append(np.asarray(final_obs, dtype=np.float32).copy())
        qpos, qvel = _mujoco_qpos_qvel(env)
        qpos_rows.append(qpos)
        qvel_rows.append(qvel)
        done = bool(terminated or truncated)
    final_obs = _force_wrapper_observation(env)
    mapped = _map_observations(final_obs[None, :], graph, batch_size=1)
    min_rho = float(mapped["min_rho"][0])
    label = bool(success or min_rho <= 1.0)
    return {
        "observations": observations,
        "qpos_rows": qpos_rows,
        "qvel_rows": qvel_rows,
        "label": label,
        "success": bool(success),
        "min_rho": min_rho,
        "executed_frames": len(observations),
        "horizon_complete": bool(success or len(observations) == 25),
    }


def stage_g1d() -> int:
    _require_gates("G0", "G1a", "G1b", "G1c")
    selected_roll, selected_demo = _g1_selected_states()
    actor, _, _, _, _ = _load_agent()
    graph = _load_graph_and_data()
    env = _make_env()
    rows = []
    try:
        for row in selected_roll[:10]:
            snapshot = _prepare_rollout_snapshot(env, row)
            rows.append({
                "source": "rollout", "state_id": f"seed={row['seed']}:decision={row['decision_index']}",
                "observation": row["observation"], "snapshot": snapshot,
            })
        for row in selected_demo[:10]:
            rows.append({
                "source": "demo", "state_id": f"{row['demo']}:frame={row['frame']}",
                "observation": np.asarray(graph["data"].observations[row["row"]], dtype=np.float32),
                "snapshot": _prepare_demo_snapshot(env, row["demo"], row["frame"]),
            })
        state_results = []
        maxima = {
            name: {"max_abs_error": 0.0, "state_id": None, "frame": None}
            for name in ("env_step_observation", "qpos", "qvel")
        }
        for index, row in enumerate(rows):
            root_key = jax.random.fold_in(jax.random.PRNGKey(0), index)
            candidates = _actor_candidates(actor, row["observation"], root_key, count=8)
            continuation_key = jax.random.fold_in(jax.random.PRNGKey(1), index)
            continuation_keys = list(jax.random.split(continuation_key, 4))
            candidate_a = _run_g1d_candidate(
                env, actor, graph, row["snapshot"], candidates[0], continuation_keys
            )
            candidate_b = _run_g1d_candidate(
                env, actor, graph, row["snapshot"], candidates[1], continuation_keys
            )
            candidate_a_again = _run_g1d_candidate(
                env, actor, graph, row["snapshot"], candidates[0], continuation_keys
            )
            same_length = len(candidate_a["observations"]) == len(candidate_a_again["observations"])
            compared = min(len(candidate_a["observations"]), len(candidate_a_again["observations"]))
            qpos_error, qvel_error = 0.0, 0.0
            obs_error, max_error_frame = 0.0, None
            for frame_index in range(compared):
                obs_delta = float(np.max(np.abs(
                    candidate_a["observations"][frame_index]
                    - candidate_a_again["observations"][frame_index]
                )))
                if obs_delta > obs_error:
                    obs_error, max_error_frame = obs_delta, frame_index + 1
                qpos_error = max(qpos_error, float(np.max(np.abs(
                    candidate_a["qpos_rows"][frame_index] - candidate_a_again["qpos_rows"][frame_index]
                ))))
                qvel_error = max(qvel_error, float(np.max(np.abs(
                    candidate_a["qvel_rows"][frame_index] - candidate_a_again["qvel_rows"][frame_index]
                ))))
            for name, value in (("env_step_observation", obs_error),
                                ("qpos", qpos_error), ("qvel", qvel_error)):
                if value > maxima[name]["max_abs_error"]:
                    maxima[name] = {
                        "max_abs_error": value, "state_id": row["state_id"],
                        "frame": max_error_frame if name == "env_step_observation" else None,
                    }
            state_passed = bool(
                same_length and candidate_a["horizon_complete"] and candidate_b["horizon_complete"]
                and candidate_a_again["horizon_complete"]
                and candidate_a["label"] == candidate_a_again["label"]
                and obs_error <= G1_REPLAY_LIMIT
                and qpos_error <= G1_REPLAY_LIMIT and qvel_error <= G1_REPLAY_LIMIT
            )
            state_results.append({
                "state_id": row["state_id"], "source": row["source"],
                "A_frames": candidate_a["executed_frames"], "B_frames": candidate_b["executed_frames"],
                "A_again_frames": candidate_a_again["executed_frames"],
                "A_label": candidate_a["label"], "B_label": candidate_b["label"],
                "A_again_label": candidate_a_again["label"],
                "same_A_label": candidate_a["label"] == candidate_a_again["label"],
                "observation_max_abs_error": obs_error,
                "observation_max_error_frame": max_error_frame,
                "qpos_max_abs_error": qpos_error, "qvel_max_abs_error": qvel_error,
                "passed": state_passed,
            })
    finally:
        env.close()
    result = {
        "schema_version": "robomimic_v211b_g1d_v4",
        "rollout_states_tested": sum(row["source"] == "rollout" for row in state_results),
        "demo_states_tested": sum(row["source"] == "demo" for row in state_results),
        "qpos_qvel_observation_limit": G1_REPLAY_LIMIT,
        "maxima": maxima, "states": state_results,
        "passed": bool(len(state_results) == 20 and all(row["passed"] for row in state_results)),
    }
    _write(OUT / "gates/g1d.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def stage_g1e() -> int:
    _require_gates("G0", "G1a", "G1b", "G1c", "G1d")
    g1a = json.loads((OUT / "gates/g1a.json").read_text(encoding="utf-8"))
    g1b = json.loads((OUT / "gates/g1b.json").read_text(encoding="utf-8"))
    from scipy.spatial.transform import Rotation

    position_max = {"max_abs_error": 0.0, "state_id": None}
    quaternion_max = {"d_q_max": 0.0, "state_id": None}
    zero_states = []
    state_rows = []
    rows = [("rollout", row) for row in g1a["states"]]
    rows += [("demo", row) for row in g1b["states"]]
    for source, row in rows:
        state_id = row["state_id"]
        obs = np.asarray(row["forced_observation"], dtype=np.float64)
        eef_pos, eef_quat = obs[0:3], obs[3:7]
        relative_pos = Rotation.from_quat(eef_quat).inv().apply(obs[16:19] - eef_pos)
        relative_quat = (Rotation.from_quat(eef_quat).inv()
                         * Rotation.from_quat(obs[19:23])).as_quat()
        pos_error = float(np.max(np.abs(obs[9:12] - relative_pos)))
        quat_error = min(float(np.max(np.abs(obs[12:16] - relative_quat))),
                         float(np.max(np.abs(obs[12:16] + relative_quat))))
        all_zero = bool(np.all(obs[9:16] == 0.0))
        if all_zero:
            zero_states.append(state_id)
        if pos_error > position_max["max_abs_error"]:
            position_max = {"max_abs_error": pos_error, "state_id": state_id}
        if quat_error > quaternion_max["d_q_max"]:
            quaternion_max = {"d_q_max": quat_error, "state_id": state_id}
        state_rows.append({"state_id": state_id, "source": source,
                           "relative_position_max_abs_error": pos_error,
                           "relative_quaternion_d_q": quat_error,
                           "relative_block_all_zero": all_zero})
    result = {
        "schema_version": "robomimic_v211b_g1e_v1", "states_tested": len(state_rows),
        "relative_position_limit": 1e-5, "relative_quaternion_d_q_limit": 1e-4,
        "relative_position_max": position_max, "relative_quaternion_max": quaternion_max,
        "all_zero_relative_block_states": zero_states, "states": state_rows,
        "passed": bool(len(state_rows) == 40 and not zero_states
                       and position_max["max_abs_error"] <= 1e-5
                       and quaternion_max["d_q_max"] <= 1e-4),
    }
    _write(OUT / "gates/g1e.json", result)
    if result["passed"]:
        _write(OUT / "gates/g1.json", {
            "schema_version": "robomimic_v211b_g1_v4",
            "g1a_passed": True, "g1b_passed": True, "g1c_passed": True,
            "g1d_passed": True, "g1e_passed": True, "passed": True,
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


def _sample_one_chunk(agent, observation: np.ndarray, key) -> np.ndarray:
    chunk = np.asarray(jax.device_get(agent.sample_actions(
        observations=jnp.asarray(observation, dtype=jnp.float32),
        goals=None, seed=key, best_of_n_override=1,
    )), dtype=np.float32)
    return chunk.reshape(5, 7)


def _simulate_candidate(env, agent, snapshot: dict, action35: np.ndarray,
                        continuation_keys: list, graph: dict) -> dict:
    _restore_snapshot(env, snapshot)
    success = False
    executed = 0
    done = False
    for action in np.asarray(action35, dtype=np.float32).reshape(5, 7):
        obs, reward, terminated, truncated, info = env.step(action)
        executed += 1
        success = success or bool(float(reward) > 0.0 or _success_info(info))
        done = bool(terminated or truncated)
        if truncated and executed < 25:
            raise RuntimeError("counterfactual branch truncated inside its 25-frame horizon")
        if done:
            break
    if executed < 25 and not done:
        for key in continuation_keys:
            chunk = _sample_one_chunk(agent, obs, key)
            for action in chunk:
                if executed >= 25 or done:
                    break
                obs, reward, terminated, truncated, info = env.step(action)
                executed += 1
                success = success or bool(float(reward) > 0.0 or _success_info(info))
                done = bool(terminated or truncated)
                if truncated and executed < 25:
                    raise RuntimeError("counterfactual branch truncated inside its 25-frame horizon")
                if done:
                    break
            if executed >= 25 or done:
                break
    if executed < 25 and not done:
        raise RuntimeError(f"counterfactual branch stopped before frame 25: {executed}")
    final_sim_state = np.asarray(env.env.get_state()["states"]).copy()
    final_observation = _force_wrapper_observation(env)
    mapped = _map_observations(final_observation[None, :], graph, batch_size=1)
    final_rho = float(mapped["min_rho"][0])
    label = bool(success or final_rho <= 1.0)
    return {
        "label": label, "success": success, "executed_frames": executed,
        "observation": final_observation,
        "sim_state": final_sim_state, "min_rho": final_rho,
        "nearest_node": int(mapped["nearest_node"][0]),
        "final_cost": float(mapped["acceptable_cost"][0]),
        "truncated": bool(done and not success and executed < 25),
    }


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
            chosen.append({"source": source, "identity": identity, "observation": obs})
    max_action_error = 0.0
    chosen_actions = []
    for state_index, row in enumerate(chosen):
        base_key = jax.random.fold_in(jax.random.PRNGKey(0), state_index)
        candidates = _actor_candidates(actor, row["observation"], base_key, count=8)
        scores = _critic_scores(actor, row["observation"], candidates)
        selected = int(np.argmax(scores))
        dqc_selected = np.asarray(jax.device_get(actor.sample_actions(
            observations=jnp.asarray(row["observation"], dtype=jnp.float32), goals=None,
            seed=base_key, best_of_n_override=8,
        )), dtype=np.float32).reshape(-1)[:35]
        error = float(np.max(np.abs(candidates[selected] - dqc_selected)))
        max_action_error = max(max_action_error, error)
        chosen_actions.append({"identity": row["identity"], "candidate_index": selected,
                               "max_abs_error": error})
    result = {
        "schema_version": "robomimic_v211b_g2_v2", "states_tested": len(chosen),
        "state_sources": [row["source"] for row in chosen],
        "candidate_selected_action_max_abs_error": max_action_error,
        "candidate_action_limit": 1e-6,
        "states": chosen_actions,
    }
    result["passed"] = bool(len(chosen) == 8 and max_action_error <= 1e-6)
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
    graph = _load_graph_and_data()
    splits = _split_units(sorted(graph["data"].demo_names,
                                 key=lambda name: int(name.removeprefix("demo_"))),
                          list(ROLLOUT_SEEDS))
    demo_split = {name: label for label in ("train", "val", "test")
                  for name in splits[f"demo_{label}"]}
    roll_split = {int(seed): label for label in ("train", "val", "test")
                  for seed in splits[f"rollout_{label}"]}
    demo_pool = _demo_nodes(graph)
    demo_obs = np.asarray([graph["data"].observations[row["row"]] for row in demo_pool], dtype=np.float32)
    demo_map = _map_observations(demo_obs, graph)
    roll_pool = _rollout_decisions()
    roll_obs = np.asarray([row["observation"] for row in roll_pool], dtype=np.float32)
    roll_map = _map_observations(roll_obs, graph)
    pools = {
        "D-P": [("demo", i) for i, row in enumerate(demo_pool) if graph["node_fine"][row["node_index"]]],
        "D-C": [("demo", i) for i, row in enumerate(demo_pool) if not graph["node_fine"][row["node_index"]]],
        "R-P": [("rollout", i) for i in range(len(roll_pool)) if roll_map["fine_candidate"][i]],
        "R-C": [("rollout", i) for i in range(len(roll_pool)) if not roll_map["fine_candidate"][i]],
    }
    rng = np.random.default_rng(0)
    selected = []
    pool_sizes = {}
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
                mapped = {
                    key: value[idx] for key, value in demo_map.items()
                }
                selected.append({
                    "group": group_name, "source": "demo", "unit": row["demo"],
                    "frame": row["frame"], "source_id": f"{row['demo']}:{row['frame']}",
                    "observation": demo_obs[idx].copy(), "node_index": row["node_index"],
                    "mapped_node": int(mapped["nearest_node"]), "min_rho": float(mapped["min_rho"]),
                    "fine_candidate": bool(mapped["fine_candidate"]),
                    "start_cost": float(mapped["start_cost"])
                    if np.isfinite(mapped["start_cost"]) else None,
                    "split": demo_split[row["demo"]],
                    "demo": row["demo"],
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
                    "node_index": -1, "mapped_node": int(roll_map["nearest_node"][idx]),
                    "min_rho": float(roll_map["min_rho"][idx]),
                    "fine_candidate": bool(roll_map["fine_candidate"][idx]),
                    "start_cost": float(roll_map["start_cost"][idx])
                    if np.isfinite(roll_map["start_cost"][idx]) else None,
                    "split": roll_split[int(row["seed"])], "seed": int(row["seed"]),
                    "decision_index": int(row["decision_index"]),
                })
    if not selected:
        raise RuntimeError("state selection produced no states")
    with h5py.File(SOURCE, "r") as source:
        for row in selected:
            if row["source"] == "demo":
                states = source[f"data/{row['demo']}/states"]
                frame = int(row["frame"])
                if frame < 5 or frame >= len(states):
                    raise IndexError(f"{row['demo']} simulator state frame {frame} outside saved range")
                row["sim_state"] = np.asarray(states[frame])
    env = _make_env()
    pipeline_snapshots = []
    try:
        for row in selected:
            if row["source"] == "demo":
                snapshot = _prepare_demo_snapshot(env, row["demo"], int(row["frame"]))
            else:
                snapshot = _prepare_rollout_snapshot(env, row)
            row["mujoco_state"] = snapshot["mujoco_state"]
            row["gripper_current_action"] = snapshot["gripper_current_action"]
            row["wrapper_state"] = snapshot["wrapper_state"]
            pipeline_snapshots.append(snapshot)
    finally:
        env.close()
    state_shape = np.asarray(selected[0]["sim_state"]).shape
    if any(np.asarray(row["sim_state"]).shape != state_shape for row in selected):
        raise ValueError("selected simulator states have inconsistent shapes")
    OUT.joinpath("states").mkdir(parents=True, exist_ok=True)
    state_path = OUT / "states/simulator_states.npy"
    integration_path = OUT / "states/mujoco_integration_states.npy"
    obs_path = OUT / "states/observations.npy"
    gripper_path = OUT / "states/gripper_current_actions.npy"
    wrapper_path = OUT / "states/wrapper_states.npy"
    state_mm = np.lib.format.open_memmap(state_path, mode="w+", dtype=np.asarray(selected[0]["sim_state"]).dtype,
                                         shape=(len(selected), *state_shape))
    integration_shape = np.asarray(selected[0]["mujoco_state"]).shape
    if any(np.asarray(row["mujoco_state"]).shape != integration_shape for row in selected):
        raise ValueError("selected MuJoCo integration snapshots have inconsistent shapes")
    integration_mm = np.lib.format.open_memmap(
        integration_path, mode="w+", dtype=np.float64, shape=(len(selected), *integration_shape)
    )
    obs_mm = np.lib.format.open_memmap(obs_path, mode="w+", dtype=np.float32, shape=(len(selected), 23))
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
        row["gripper_current_action_size"] = gripper_size
        wrapper_mm[index] = row["wrapper_state"]
        manifest_rows.append({key: value for key, value in row.items()
                              if key not in {"sim_state", "observation", "mujoco_state",
                                             "gripper_current_action", "wrapper_state"}})
    state_mm.flush()
    integration_mm.flush()
    obs_mm.flush()
    gripper_mm.flush()
    wrapper_mm.flush()
    pipeline_manifest = _write_pipeline_snapshots(
        pipeline_snapshots, OUT / "states/observation_pipeline"
    )
    manifest = {
        "schema_version": "robomimic_v211b_selected_states_v3",
        "state_count": len(selected), "groups": pool_sizes,
        "group_counts_selected": {name: sum(row["group"] == name for row in selected)
                                  for name in GROUP_ORDER},
        "demo_split_counts": [90, 30, 30], "rollout_split_counts": [30, 10, 10],
        "split_seed": 0, "loss_threshold": graph["loss_threshold"],
        "state_arrays": {"simulator_states": str(state_path.relative_to(ROOT)),
                         "mujoco_integration_states": str(integration_path.relative_to(ROOT)),
                         "gripper_current_actions": str(gripper_path.relative_to(ROOT)),
                         "wrapper_states": str(wrapper_path.relative_to(ROOT)),
                         "observations": str(obs_path.relative_to(ROOT)),
                         "observation_pipeline": pipeline_manifest["schema"]},
        "states": manifest_rows,
    }
    _write(OUT / "states/manifest.json", manifest)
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


def stage_counterfactual() -> int:
    _require_gates("G0", "G1", "G2", "G3")
    manifest_path = OUT / "states/manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("state selection must complete before counterfactual")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    integration_states = np.load(
        OUT / manifest["state_arrays"]["mujoco_integration_states"], mmap_mode="r", allow_pickle=False
    )
    gripper_actions = np.load(
        OUT / manifest["state_arrays"]["gripper_current_actions"], mmap_mode="r", allow_pickle=False
    )
    wrapper_states = np.load(
        OUT / manifest["state_arrays"]["wrapper_states"], mmap_mode="r", allow_pickle=False
    )
    observations = np.load(OUT / manifest["state_arrays"]["observations"], mmap_mode="r", allow_pickle=False)
    pipeline_schema, pipeline_arrays = _open_pipeline_arrays(
        OUT / manifest["state_arrays"]["observation_pipeline"]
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
    selected_out = np.zeros(count, dtype=np.int8)
    noise_indices, noise_original, noise_alt = [], [], []
    try:
        for index, row in enumerate(manifest["states"]):
            candidate_key = jax.random.fold_in(jax.random.PRNGKey(0), index)
            candidates = _actor_candidates(actor, observations[index], candidate_key, count=8)
            scores = _critic_scores(actor, observations[index], candidates)
            chosen = int(np.argmax(scores))
            candidates_out[index] = candidates
            scores_out[index] = scores
            selected_out[index] = chosen
            continuation_root = jax.random.fold_in(jax.random.PRNGKey(91), index)
            continuation_keys = list(jax.random.split(continuation_root, 4))
            gripper_action = _unpack_gripper_current_action(
                gripper_actions[index], row["gripper_current_action_size"]
            )
            snapshot = {
                "mujoco_state": np.asarray(integration_states[index], dtype=np.float64),
                "gripper_current_action": gripper_action,
                "wrapper_state": np.asarray(wrapper_states[index], dtype=np.float64),
                "observation_pipeline": _pipeline_snapshot_at(index, pipeline_schema, pipeline_arrays),
            }
            for candidate_index in range(8):
                result = _simulate_candidate(
                    env, actor, snapshot, candidates[candidate_index], continuation_keys, graph,
                )
                labels_out[index, candidate_index] = result["label"]
                success_out[index, candidate_index] = result["success"]
                rho_out[index, candidate_index] = result["min_rho"]
                final_cost_out[index, candidate_index] = result["final_cost"]
                frames_out[index, candidate_index] = result["executed_frames"]
            if index % 10 == 0 or index + 1 == count:
                print(json.dumps({"state": index + 1, "total_states": count,
                                  "group": row["group"], "critic_candidate": chosen,
                                  "positive_labels": int(np.count_nonzero(labels_out[index]))},
                                 sort_keys=True), flush=True)
        confirmed = np.any(labels_out, axis=1) & np.any(~labels_out, axis=1)
        confirmed_ids = np.flatnonzero(confirmed)[:50]
        for index in confirmed_ids:
            row = manifest["states"][int(index)]
            snapshot = {
                "mujoco_state": np.asarray(integration_states[index], dtype=np.float64),
                "gripper_current_action": _unpack_gripper_current_action(
                    gripper_actions[index], row["gripper_current_action_size"]
                ),
                "wrapper_state": np.asarray(wrapper_states[index], dtype=np.float64),
                "observation_pipeline": _pipeline_snapshot_at(index, pipeline_schema, pipeline_arrays),
            }
            alt_root = jax.random.fold_in(jax.random.PRNGKey(177), int(index))
            alt_keys = list(jax.random.split(alt_root, 4))
            repeated = _simulate_candidate(
                env, actor, snapshot, candidates_out[index, 0], alt_keys, graph,
            )
            noise_indices.append(int(index))
            noise_original.append(bool(labels_out[index, 0]))
            noise_alt.append(bool(repeated["label"]))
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
        OUT / "counterfactual.npz",
        candidate_actions=candidates_out, critic_scores=scores_out, labels=labels_out,
        success=success_out, min_rho=rho_out, start_cost=start_cost,
        final_cost=final_cost_out, executed_frames=frames_out,
        critic_selected_index=selected_out, noise_state_indices=np.asarray(noise_indices, dtype=np.int32),
        noise_original_label=np.asarray(noise_original, dtype=np.bool_),
        noise_alternate_label=np.asarray(noise_alt, dtype=np.bool_),
    )
    result = {
        "schema_version": "robomimic_v211b_counterfactual_v1",
        "state_count": count, "candidate_count_per_state": 8,
        "candidate_rows": int(count * 8), "noise_states_checked": len(noise_indices),
        **summary,
    }
    _write(OUT / "counterfactual.json", result)
    print(json.dumps(result, indent=2), flush=True)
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
    labels = np.load(OUT / "counterfactual.npz", allow_pickle=False)["labels"].reshape(-1).astype(np.int8)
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
    manifest = json.loads((OUT / "states/manifest.json").read_text(encoding="utf-8"))
    observations = np.load(OUT / manifest["state_arrays"]["observations"],
                           mmap_mode="r", allow_pickle=False)
    with np.load(OUT / "counterfactual.npz", allow_pickle=False) as counterfactual:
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
            ys = labels[state_index]
            if np.any(ys) and np.any(~ys):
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
                and np.any(labels[idx]) and np.any(~labels[idx])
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
                    y_state = labels[state_index]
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
        "gates": {name: json.loads((OUT / f"gates/{name.lower()}.json").read_text(encoding="utf-8"))
                  for name in ("G0", "G1", "G2", "G3")},
        "g1_details": {name: json.loads((OUT / f"gates/{name}.json").read_text(encoding="utf-8"))
                       for name in ("g1a", "g1b", "g1c", "g1d", "g1e")},
        "e1": json.loads((OUT / "e1.json").read_text(encoding="utf-8")),
        "state_manifest": json.loads((OUT / "states/manifest.json").read_text(encoding="utf-8")),
        "counterfactual": json.loads((OUT / "counterfactual.json").read_text(encoding="utf-8")),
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

    metrics_path = OUT / "metrics.json"
    if not metrics_path.is_file():
        raise RuntimeError("metrics stage must complete before the report")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    e1 = metrics["e1"]
    cf = metrics["counterfactual"]
    verifiers = metrics["verifiers"]
    lines = [
        "# Graph Critic v2.1.1b precision verifier",
        "",
        "## 1. 동기화, 시작 상태, 데이터 확인, 게이트",
        "",
        "| 항목 | 값 |",
        "|---|---:|",
    ]
    g0 = metrics["gates"]["g0"]
    lines.extend([
        f"| 루트 브랜치 | {g0['repositories']['root']['branch']} |",
        f"| 루트 HEAD | {g0['repositories']['root']['head']} |",
        f"| 040e636 조상 | {int(g0['repositories']['root_has_040e636'])} |",
        f"| QC HEAD / 포인터 일치 | {g0['repositories']['qc']['head']} / {int(g0['repositories']['third_party/qc']['passed'])} |",
        f"| FQL HEAD | {g0['repositories']['fql']['head']} |",
        f"| DQC HEAD / 포인터 일치 | {g0['repositories']['dqc']['head']} / {int(g0['repositories']['third_party/dqc']['passed'])} |",
        f"| DQC be94481 조상 | {int(g0['repositories']['dqc_has_be94481'])} |",
        f"| 원본 SHA256 일치 | {int(g0['source_sha256'] == g0['source_expected_sha256'])} |",
        f"| subset SHA256 일치 | {int(g0['subset_sha256'] == g0['subset_expected_sha256'])} |",
        f"| GSR weights content SHA256 일치 | {int(g0['gsr_weights_content_sha256'] == g0['gsr_weights_expected_sha256'])} |",
        f"| actor 파라미터 수 | {g0.get('actor_parameter_count', '—')} |",
        f"| 300k action critic SHA256 | {g0.get('critic_300k_modules_action_critic_sha256', '—')} |",
        f"| G0 통과 | {int(bool(g0.get('passed')))} |",
        "",
        "| 게이트 | 통과 | 최대 오차 / 겹침 수 |",
        "|---|---:|---:|",
        f"| G1a qpos | {int(bool(metrics['g1_details']['g1a']['passed']))} | {_fmt(metrics['g1_details']['g1a']['physical_maxima']['qpos']['max_abs_error'])} |",
        f"| G1a qvel | {int(bool(metrics['g1_details']['g1a']['passed']))} | {_fmt(metrics['g1_details']['g1a']['physical_maxima']['qvel']['max_abs_error'])} |",
        f"| G1b observation | {int(bool(metrics['g1_details']['g1b']['passed']))} | {_fmt(max((metrics['g1_details']['g1b']['restore_component_maxima'][name]['d_q_max'] if G1_BLOCKS[name][0] == 'quat' else metrics['g1_details']['g1b']['restore_component_maxima'][name]['raw_max_abs']) for name in G1_BLOCKS))} |",
        f"| G1c current_action mismatch | {int(bool(metrics['g1_details']['g1c']['passed']))} | {metrics['g1_details']['g1c']['mismatch_count']} |",
        f"| G1d snapshot replay | {int(bool(metrics['g1_details']['g1d']['passed']))} | {_fmt(max(row['max_abs_error'] for row in metrics['g1_details']['g1d']['maxima'].values()))} |",
        f"| G1e observation consistency | {int(bool(metrics['g1_details']['g1e']['passed']))} | {_fmt(max(metrics['g1_details']['g1e']['relative_position_max']['max_abs_error'], metrics['g1_details']['g1e']['relative_quaternion_max']['d_q_max']))} |",
        f"| G2 candidate match | {int(bool(metrics['gates']['g2']['passed']))} | {_fmt(metrics['gates']['g2']['candidate_selected_action_max_abs_error'])} |",
        f"| G3 split | {int(bool(metrics['gates']['g3']['passed']))} | {len(metrics['gates']['g3']['prior_seed_overlap'])} |",
    ])
    lines.extend([
        "", "### 이전 G1 실패와 수정", "",
        "| 시도 | 실패 수치 | 다음 구현 변경 |",
        "|---|---|---|",
        "| 1 | rollout 상대 quat 원시 오차 `1.9961783289909363`, demo 상대 quat 원시 오차 `1.9898642301559448`, demo 상대 위치 `0.897356703877449` | 부호 무관 회전각 비교, demo frame `0–4` 제외, wrapper reset 1회 및 wrapper 필드 직접 복원 |",
        "| 2 | eef 위치 `0.03158452322883651`, eef quat 원시 `0.035924866307192715` / 각도 `0.09071024385679058 rad`, gripper `0.0037739619123945203`, 상대 위치 `0.015113707325171033`, 상대 quat 원시 `0.0725753903388977` / 각도 `0.14634116331857258 rad`, object 위치 `0.03301624611037901`, object quat 원시 `0.07782600201438555` / 각도 `0.15963116253142018 rad` | R1 seed `3000–3049` 재수집, `mjSTATE_INTEGRATION`과 실제 current_action 저장, demo `qacc_warmstart=0` |",
        "| 3 | eef 위치 `0.03167241584781519`, eef quat d_q `0.0359584855927384`, gripper `0.0019512866724759395`, 상대 위치 `0.3776705195195973`, 상대 quat d_q `0.9727320168167353`, object 위치 `0.03310481684264102`, object quat d_q `0.10596677430433951` | Observable timer·delay·current value와 `_obs_cache` snapshot, 자연 위상 복원, 후보 restore 시 force update 없음, R1/HDF5 actor 관측 입력, 25 frame 뒤 forced label 관측 |",
        "", "### robosuite 관측 경로", "",
        "| 파일 | 줄 | 항목 |", "|---|---:|---|",
        "| `.pixi/envs/bench/lib/python3.11/site-packages/robosuite/utils/observables.py` | 214–260 | Observable.update timer, sample condition, current value, cache 갱신 |",
        "| `.pixi/envs/bench/lib/python3.11/site-packages/robosuite/utils/observables.py` | 261–268 | Observable.reset 내부 값 |",
        "| `.pixi/envs/bench/lib/python3.11/site-packages/robosuite/environments/base.py` | 371–380 | `_update_observables` timestep 호출 |",
        "| `.pixi/envs/bench/lib/python3.11/site-packages/robosuite/environments/base.py` | 382–418 | `_get_observations`; forced update 및 cache 반환 |",
        "| `.pixi/envs/bench/lib/python3.11/site-packages/robosuite/environments/base.py` | 420–474, 457 | step substep의 `_update_observables()` |",
        "| `.pixi/envs/bench/lib/python3.11/site-packages/robomimic/envs/env_robosuite.py` | 230–276, 238–239 | wrapper get_observation forced update |",
        "",
        "Observable sample 조건: `not _sampled and _sampling_timestep - _current_delay >= _time_since_last_sample` 또는 `force=True` (observables.py 230–232). env.step은 각 제어 substep에서 update하고, 타이머 자연 위상에서는 처음 조건을 만족한 substep에서 값을 갱신한다 (base.py 445–458, 457). 반환 관측은 모든 substep 뒤 `_get_observations()`에서 current value/cache를 읽는다 (base.py 473–474, 399–418). wrapper get_observation은 `_get_observations(force_update=True)`를 부른다 (env_robosuite.py 238–239).",
        "", "### 관측 지연 (G1a, 보고만)", "",
        "| 블록 | 비교 | p50 | p90 | 최대 |", "|---|---|---:|---:|---:|",
    ])
    for name, values in metrics["g1_details"]["g1a"]["observation_latency_report_only"].items():
        lines.append(f"| {name} | {values['metric']} | {_fmt(values['p50'])} | {_fmt(values['p90'])} | {_fmt(values['max'])} |")
    lines.extend(["", "### 이전 G1 성분 최대값과 상태", "",
                  "| 시도 | 블록 | 최대 오차 | 상태 | frame / 비교 |", "|---|---|---:|---|---|"])
    old_g1_rows = [
        ("1", "relative_quaternion raw", "1.9961783289909363", "seed=3035:decision=54", "270 / replay 5"),
        ("1", "relative_quaternion angle_rad", "0.5189833375142318", "seed=3018:decision=56", "replay 5"),
        ("1", "demo relative_quaternion raw", "1.9898642301559448", "demo_203:frame=255", "255 / restore"),
        ("1", "demo relative_quaternion angle_rad", "1.1760025431245185", "demo_142:frame=0", "restore"),
        ("1", "demo relative_position", "0.897356703877449", "demo_142:frame=0", "0 / restore"),
        ("2", "eef_position", "0.03158452322883651", "seed=3035:decision=58", "295 / replay 5"),
        ("2", "eef_quaternion angle_rad", "0.09071024385679058", "seed=3035:decision=58", "295 / replay 5"),
        ("2", "gripper_qpos", "0.0037739619123945203", "seed=3035:decision=54", "275 / replay 5"),
        ("2", "relative_position", "0.015113707325171033", "seed=3035:decision=58", "292 / replay 2"),
        ("2", "relative_quaternion angle_rad", "0.14634116331857258", "seed=3018:decision=56", "285 / replay 5"),
        ("2", "object_position", "0.03301624611037901", "seed=3035:decision=58", "295 / replay 5"),
        ("2", "object_quaternion angle_rad", "0.15963116253142018", "seed=3018:decision=56", "285 / replay 5"),
        ("3", "eef_position", "0.03167241584781519", "seed=3035:decision=58", "295 / replay 5"),
        ("3", "eef_quaternion d_q", "0.0359584855927384", "seed=3035:decision=58", "293 / replay 3"),
        ("3", "gripper_qpos", "0.0019512866724759395", "seed=3035:decision=54", "275 / replay 5"),
        ("3", "relative_position", "0.3776705195195973", "seed=3009:decision=24", "120 / restore"),
        ("3", "relative_quaternion d_q", "0.9727320168167353", "seed=3035:decision=54", "270 / restore"),
        ("3", "object_position", "0.03310481684264102", "seed=3035:decision=58", "295 / replay 5"),
        ("3", "object_quaternion d_q", "0.10596677430433951", "seed=3018:decision=56", "285 / replay 5"),
    ]
    for row in old_g1_rows:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} |")
    lines.extend(["", "### 개정 2 방식 상대 블록 (보고만)", "",
                  "| 상태 | 상대 블록 | 전부 0 |", "|---|---|---:|"])
    for row in metrics["g1_details"]["g1a"]["revision2_worst_state_report_only"]:
        lines.append(f"| {row['state_id']} | `{row['relative_observation_block']}` | {int(row['all_zero'])} |")
    lines.extend(["", "### G1 성분별 최대 오차", "",
                  "| 게이트 | 블록 | 최대 오차 | 상태 |", "|---|---|---:|---|"])
    for name, row in metrics["g1_details"]["g1b"]["restore_component_maxima"].items():
        is_quat = G1_BLOCKS[name][0] == "quat"
        value = row["d_q_max"] if is_quat else row["raw_max_abs"]
        state = row["d_q_state_id"] if is_quat else row["raw_state_id"]
        lines.append(f"| G1b | {name} | {_fmt(value)} | {state or '—'} |")
    for name, row in metrics["g1_details"]["g1a"]["physical_maxima"].items():
        lines.append(f"| G1a | {name} | {_fmt(row['max_abs_error'])} | {row['state_id'] or '—'} |")
    lines.append(f"| G1c | current_action exact mismatch | {metrics['g1_details']['g1c']['mismatch_count']} | {metrics['g1_details']['g1c']['max_error_state_id'] or '—'} |")
    for name, row in metrics["g1_details"]["g1d"]["maxima"].items():
        lines.append(f"| G1d | {name} | {_fmt(row['max_abs_error'])} | {row['state_id'] or '—'} |")
    lines.append(f"| G1e | relative_position | {_fmt(metrics['g1_details']['g1e']['relative_position_max']['max_abs_error'])} | {metrics['g1_details']['g1e']['relative_position_max']['state_id'] or '—'} |")
    lines.append(f"| G1e | relative_quaternion | {_fmt(metrics['g1_details']['g1e']['relative_quaternion_max']['d_q_max'])} | {metrics['g1_details']['g1e']['relative_quaternion_max']['state_id'] or '—'} |")
    lines.extend(["", "## 2. E1", "",
                  "| 그룹 | 상태 수 | graph-on 수 | graph-on 비율 |", "|---|---:|---:|---:|"])
    for group, values in e1["groups"].items():
        lines.append(f"| {group} | {values['state_count']} | {values['graph_on_count']} | {_fmt(values['graph_on_fraction'])} |")
    lines.extend([
        "",
        "| R1 항목 | 값 |",
        "|---|---:|",
        f"| 결정 상태 수 | {e1['r1_decision_states']} |",
        f"| min rho p10 | {_fmt(e1['r1_min_rho_p10_p50_p90'][0])} |",
        f"| min rho p50 | {_fmt(e1['r1_min_rho_p10_p50_p90'][1])} |",
        f"| min rho p90 | {_fmt(e1['r1_min_rho_p10_p50_p90'][2])} |",
        f"| 미세 조작 후보 수 | {e1['r1_fine_candidate_count']} |",
        f"| 미세 조작 후보 비율 | {_fmt(e1['r1_fine_candidate_fraction'])} |",
        f"| N=1 성공 수 / 에피소드 수 | {e1['r1_n1_successes']} / {e1['r1_n1_episodes']} |",
        f"| N=1 성공률 | {_fmt(e1['r1_n1_success_rate'])} |",
        "",
        "## 3. Counterfactual",
        "",
        "| 그룹 | 상태 수 | 후보 평균 y | 확정 수 / 비율 | 전부 성공 수 / 비율 | 전부 실패 수 / 비율 | critic 선택 실패율 | 무작위 실패율 | y=1, C(sT)>C(v*) 수 | 노이즈 확인 수 | 라벨 변경 수 / 비율 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in cf["groups"]:
        lines.append(
            f"| {row['group']} | {row['state_count']} | {_fmt(row['candidate_mean_y'])} "
            f"| {row['confirmed_count']} / {_fmt(row['confirmed_fraction'])} "
            f"| {row['all_success_count']} / {_fmt(row['all_success_fraction'])} "
            f"| {row['all_failure_count']} / {_fmt(row['all_failure_fraction'])} "
            f"| {_fmt(row['critic_selected_failure_rate_confirmed'])} "
            f"| {_fmt(row['random_failure_rate_confirmed'])} "
            f"| {row['y1_cost_increase_candidate_count']} "
            f"| {row['noise_rerun_count']} "
            f"| {row['noise_label_changed_count']} / {_fmt(row['noise_label_changed_fraction'])} |"
        )
    lines.extend([
        "",
        "## 4. Verifier",
        "",
        "| 모델 | 최적 step | train loss | val loss | test 후보 수 | test 양성 수 | test AUC | 상태 내 AUC 평균 | 상태 내 AUC 수 | 과신 행 수 / 비율 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name in MODEL_NAMES:
        row = verifiers[name]
        lines.append(
            f"| {name} | {row['best_step']} | {_fmt(row['train_loss'])} | {_fmt(row['validation_loss'])} "
            f"| {row['test_candidate_rows']} | {row['test_positive_rows']} | {_fmt(row['test_auc'])} "
            f"| {_fmt(row['test_confirmed_state_auc_mean'])} "
            f"| {_fmt(row['test_confirmed_state_auc_count'])} "
            f"| {row['test_overconfident_rows']} / {_fmt(row['test_overconfidence_fraction'])} |"
        )
    lines.extend([
        "",
        "| 모델 | 출처 | 확정 test 상태 수 | 무작위 성공률 | critic 성공률 | verifier argmax 성공률 | verifier 통과 후 critic 성공률 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for name in ("V-MLP", "V-LR"):
        for source in ("demo", "rollout"):
            row = verifiers[name]["selection_success"][source]
            lines.append(
                f"| {name} | {source} | {row['confirmed_test_state_count']} "
                f"| {_fmt(row['random_success_rate'])} | {_fmt(row['critic_success_rate'])} "
                f"| {_fmt(row['verifier_argmax_success_rate'])} "
                f"| {_fmt(row['verifier_pass_critic_success_rate'])} |"
            )
    lines.extend([
        "",
        "## 5. 실행 자원",
        "",
        "| 단계 | MemoryMax (GiB) | wall time | 최대 RSS (MiB) | 종료 코드 |",
        "|---|---:|---:|---:|---:|",
    ])
    resource_stages = [
        ("G0", "g0"), ("R1 rollout", "r1"),
        ("G1a", "g1a"), ("G1b", "g1b"), ("G1c", "g1c"),
        ("G1d", "g1d"), ("G1e", "g1e"), ("G2", "g2"),
        ("G3", "g3"), ("E1", "e1"), ("상태 선택", "select"),
        ("Counterfactual", "counterfactual"), ("V-MLP", "verifier_v_mlp"),
        ("V-LR", "verifier_v_lr"), ("S-LR", "verifier_s_lr"), ("지표 집계", "metrics"),
    ]
    for label, key in resource_stages:
        resource_path = OUT / f"logs/{key}.resources.json"
        if not resource_path.is_file():
            lines.append(f"| {label} | — | — | — | — |")
            continue
        row = json.loads(resource_path.read_text(encoding="utf-8"))
        rss_mib = row["maximum_rss_bytes"] / (1024 ** 2) if row.get("maximum_rss_bytes") is not None else None
        lines.append(
            f"| {label} | {_fmt(row['memory_max_gib'], 3)} | {row.get('wall_time') or '—'} "
            f"| {_fmt(rss_mib, 1)} | {row.get('exit_code', '—')} |"
        )
    lines.extend([
        "",
        "## 6. 산출물과 커밋",
        "",
        f"| 산출물 경로 | {OUT.relative_to(ROOT)} |",
        "",
    ])
    commands, root_base = _report_commands()
    lines.append(f"루트 push 기준: {root_base}")
    for name, command, commits in commands:
        lines.extend(["", f"### {name}", ""])
        if commits:
            lines.extend(["| 해시 | 제목 |", "|---|---|"])
            for commit in commits:
                fields = commit.split(" ", 1)
                lines.append(f"| {fields[0]} | {fields[1] if len(fields) > 1 else ''} |")
        else:
            lines.append("변경 없음.")
    lines.extend(["", "## 7. push 명령", ""])
    for name, command, _ in commands:
        lines.extend([f"### {name}", "", "    " + command, ""])
    report_path = ROOT / "docs/reports/v2.1.1b_precision_verifier.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    current_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    print(json.dumps({"report": str(report_path), "root_head_before_report_commit": current_head,
                      "push_repository_count": len(commands)}, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "g0", "r1", "g1a", "g1b", "g1c", "g1d", "g1e", "g2", "g3", "e1", "select", "counterfactual",
        "verifier", "metrics", "report",
    ))
    parser.add_argument("--model", choices=MODEL_NAMES)
    args = parser.parse_args()
    dispatch = {
        "g0": stage_g0, "r1": stage_r1, "g1a": stage_g1a,
        "g1b": stage_g1b, "g1c": stage_g1c, "g1d": stage_g1d, "g1e": stage_g1e, "g2": stage_g2,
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
