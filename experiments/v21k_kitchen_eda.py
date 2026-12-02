#!/usr/bin/env python3
"""Minari Franka Kitchen data audit and v2.1b physical local-rate graph."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

import gymnasium as gym
import gymnasium_robotics
import minari
import mujoco
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from gymnasium_robotics.envs.franka_kitchen.kitchen_env import (
    BONUS_THRESH,
    OBS_ELEMENT_GOALS,
    OBS_ELEMENT_INDICES,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs" / "kitchen" / "v21k"
DATA_ROOT = Path(os.environ.get("MINARI_DATASETS_PATH", Path.home() / ".minari" / "datasets"))
WINDOW = 5
BLOCK_ROWS = 512
M = 16
DEG3 = math.radians(3.0)
OBJECTS = (
    "bottom burner", "top burner", "light switch", "slide cabinet",
    "hinge cabinet", "microwave", "kettle",
)
OBJECT_SLUG = {name: name.replace(" ", "_") for name in OBJECTS}
DATASET_ID = {
    "partial": "D4RL/kitchen/partial-v2",
    "mixed": "D4RL/kitchen/mixed-v2",
}
EXPECTED = {"episodes": 621, "steps": 156560}


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else ("inf" if x > 0 else "-inf" if x < 0 else None)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(_json_value(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantiles(values) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if not a.size:
        return {"count": 0, "min": None, "p10": None, "p50": None, "p90": None, "max": None}
    return {
        "count": int(a.size),
        "min": float(np.min(a)),
        "p10": float(np.quantile(a, 0.10)),
        "p50": float(np.quantile(a, 0.50)),
        "p90": float(np.quantile(a, 0.90)),
        "max": float(np.max(a)),
    }


def _data_dir(dataset: str) -> Path:
    return DATA_ROOT / DATASET_ID[dataset]


def _out_dir(dataset: str) -> Path:
    return OUT_ROOT / dataset


def _load(dataset: str):
    ds = minari.load_dataset(DATASET_ID[dataset])
    if ds.total_episodes != EXPECTED["episodes"] or ds.total_steps != EXPECTED["steps"]:
        raise RuntimeError(
            f"dataset size mismatch: episodes={ds.total_episodes}, steps={ds.total_steps}"
        )
    return ds


def _object_obs_indices(name: str) -> np.ndarray:
    # KitchenEnv.OBS_ELEMENT_INDICES index MuJoCo qpos; observation[18:] is qpos[9:].
    return 9 + np.asarray(OBS_ELEMENT_INDICES[name], dtype=np.int64)


def _source_joint_layout(model) -> list[dict]:
    joint_types = {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }
    result = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        result.append({
            "name": name,
            "type": joint_types[int(model.jnt_type[joint_id])],
            "qpos_address": int(model.jnt_qposadr[joint_id]),
            "qvel_address": int(model.jnt_dofadr[joint_id]),
        })
    return result


def _compat_robotics_enum_checks() -> dict:
    """Make Gymnasium Robotics 1.4.2's NumPy scalar enum membership work on NumPy 2."""
    import gymnasium_robotics.utils.mujoco_utils as robotics_mujoco_utils

    def _joint_span(model, data, name: str, velocity: bool):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id == -1:
            raise AssertionError(f"Joint with name {name!r} is not part of the model")
        joint_type = int(model.jnt_type[joint_id])
        if velocity:
            if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
                ndim = 6
            elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
                ndim = 3
            elif joint_type in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                ndim = 1
            else:
                raise AssertionError(f"Unsupported MuJoCo joint type {joint_type} for {name}")
            start = int(model.jnt_dofadr[joint_id])
            return data.qvel[start : start + ndim].copy()
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            ndim = 7
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            ndim = 4
        elif joint_type in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            ndim = 1
        else:
            raise AssertionError(f"Unsupported MuJoCo joint type {joint_type} for {name}")
        start = int(model.jnt_qposadr[joint_id])
        return data.qpos[start : start + ndim].copy()

    robotics_mujoco_utils.get_joint_qpos = lambda model, data, name: _joint_span(model, data, name, False)
    robotics_mujoco_utils.get_joint_qvel = lambda model, data, name: _joint_span(model, data, name, True)
    return {
        "applied": True,
        "source": "gymnasium_robotics.utils.mujoco_utils.get_joint_qpos/get_joint_qvel",
        "reason": "NumPy scalar == MuJoCo enum is true, but MuJoCo enum == NumPy scalar is false; int(jnt_type) preserves joint-type branches",
    }


def _stage_eda(dataset: str) -> dict:
    started = time.perf_counter()
    ds = _load(dataset)
    out = _out_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    n_steps = int(ds.total_steps)
    n_episodes = int(ds.total_episodes)
    n_states = n_steps + n_episodes
    target_tasks = list(ds.env_spec.kwargs["tasks_to_complete"])
    observation_path = out / "observations.npy"
    action_path = out / "actions.npy"
    reward_path = out / "rewards.npy"
    termination_path = out / "terminations.npy"
    truncation_path = out / "truncations.npy"
    observations = np.lib.format.open_memmap(observation_path, mode="w+", dtype=np.float64, shape=(n_states, 59))
    actions = np.lib.format.open_memmap(action_path, mode="w+", dtype=np.float64, shape=(n_steps, 9))
    rewards = np.lib.format.open_memmap(reward_path, mode="w+", dtype=np.float64, shape=(n_steps,))
    terminations = np.lib.format.open_memmap(termination_path, mode="w+", dtype=np.bool_, shape=(n_steps,))
    truncations = np.lib.format.open_memmap(truncation_path, mode="w+", dtype=np.bool_, shape=(n_steps,))
    target_ag = {}
    target_dims = {task: len(OBS_ELEMENT_INDICES[task]) for task in target_tasks}
    for task in target_tasks:
        target_ag[task] = np.lib.format.open_memmap(
            out / f"achieved_{OBJECT_SLUG[task]}.npy", mode="w+", dtype=np.float64,
            shape=(n_states, target_dims[task]),
        )
    state_offsets = [0]
    step_offsets = [0]
    desired = {task: [] for task in target_tasks}
    reward_counts: dict[float, int] = {}
    term_episode = []
    trunc_episode = []
    episode_ids = []
    state_cursor = step_cursor = 0

    for ep_idx, episode in enumerate(ds.iterate_episodes()):
        steps = len(episode.rewards)
        obs = np.asarray(episode.observations["observation"], dtype=np.float64)
        if obs.shape != (steps + 1, 59):
            raise RuntimeError(f"episode {ep_idx}: observation shape {obs.shape}, expected {(steps + 1, 59)}")
        observations[state_cursor : state_cursor + steps + 1] = obs
        actions[step_cursor : step_cursor + steps] = np.asarray(episode.actions, dtype=np.float64)
        rewards[step_cursor : step_cursor + steps] = episode.rewards
        terminations[step_cursor : step_cursor + steps] = episode.terminations
        truncations[step_cursor : step_cursor + steps] = episode.truncations
        episode_ids.append(int(episode.id))
        for value, count in zip(*np.unique(episode.rewards, return_counts=True)):
            reward_counts[float(value)] = reward_counts.get(float(value), 0) + int(count)
        term_episode.append(bool(np.any(episode.terminations)))
        trunc_episode.append(bool(np.any(episode.truncations)))
        for task in target_tasks:
            ag = np.asarray(episode.observations["achieved_goal"][task], dtype=np.float64)
            dg = np.asarray(episode.observations["desired_goal"][task], dtype=np.float64)
            if ag.shape != (steps + 1, target_dims[task]) or dg.shape != ag.shape:
                raise RuntimeError(f"episode {ep_idx}: achieved/desired goal shape mismatch for {task}")
            target_ag[task][state_cursor : state_cursor + steps + 1] = ag
            desired[task].append(dg[0].tolist())
        state_cursor += steps + 1
        step_cursor += steps
        state_offsets.append(state_cursor)
        step_offsets.append(step_cursor)
    if state_cursor != n_states or step_cursor != n_steps:
        raise RuntimeError(f"stream totals differ: states {state_cursor}/{n_states}, steps {step_cursor}/{n_steps}")
    for array in (observations, actions, rewards, terminations, truncations, *target_ag.values()):
        array.flush()
    state_offsets_a = np.asarray(state_offsets, dtype=np.int64)
    step_offsets_a = np.asarray(step_offsets, dtype=np.int64)
    np.save(out / "state_offsets.npy", state_offsets_a, allow_pickle=False)
    np.save(out / "step_offsets.npy", step_offsets_a, allow_pickle=False)

    lengths = np.diff(step_offsets_a)
    at_bound = np.logical_or(actions == 1.0, actions == -1.0)
    final_term = np.asarray([terminations[b - 1] if b > a else False for a, b in zip(step_offsets_a[:-1], step_offsets_a[1:])])
    final_trunc = np.asarray([truncations[b - 1] if b > a else False for a, b in zip(step_offsets_a[:-1], step_offsets_a[1:])])
    episodes_with_term = int(np.count_nonzero(term_episode))
    episodes_with_trunc = int(np.count_nonzero(trunc_episode))
    action_min = np.min(actions, axis=0)
    action_max = np.max(actions, axis=0)

    # Goal completion is computed with the installed KitchenEnv reward threshold and its qpos goal vectors.
    all_done = np.lib.format.open_memmap(out / "all_object_done.npy", mode="w+", dtype=np.bool_, shape=(n_states, len(OBJECTS)))
    for object_idx, task in enumerate(OBJECTS):
        if task in target_ag:
            values = target_ag[task]
        else:
            values = observations[:, _object_obs_indices(task)]
        goal = np.asarray(OBS_ELEMENT_GOALS[task], dtype=np.float64)
        all_done[:, object_idx] = np.linalg.norm(np.asarray(values) - goal[None, :], axis=1) < BONUS_THRESH
    all_done.flush()
    target_done = np.asarray(all_done[:, [OBJECTS.index(task) for task in target_tasks]], dtype=np.bool_)
    np.save(out / "target_done.npy", target_done, allow_pickle=False)

    episode_records = []
    max_target_counts = np.zeros(len(target_tasks) + 1, dtype=np.int64)
    goal_episode_count = goal_frame_count = continues_after_goal = 0
    remaining_lengths = []
    non_target_reach_counts = {task: 0 for task in OBJECTS if task not in target_tasks}
    for ep_idx, (slo, shi, tlo, thi) in enumerate(zip(
        state_offsets_a[:-1], state_offsets_a[1:], step_offsets_a[:-1], step_offsets_a[1:]
    )):
        target_ep = target_done[slo:shi]
        max_simultaneous = int(np.max(np.sum(target_ep, axis=1)))
        max_target_counts[max_simultaneous] += 1
        simultaneous = np.all(target_ep, axis=1)
        simultaneous_frames = int(np.count_nonzero(simultaneous))
        first_all = np.flatnonzero(simultaneous)
        first_all_frame = int(first_all[0]) if len(first_all) else None
        if first_all_frame is not None:
            goal_episode_count += 1
            goal_frame_count += simultaneous_frames
            remaining = int((shi - slo - 1) - first_all_frame)
            remaining_lengths.append(remaining)
            if remaining > 0:
                continues_after_goal += 1
        first_object = {}
        for object_idx, task in enumerate(OBJECTS):
            found = np.flatnonzero(all_done[slo:shi, object_idx])
            first_object[task] = int(found[0]) if len(found) else None
            if task in non_target_reach_counts and len(found):
                non_target_reach_counts[task] += 1
        order = [task for task in target_tasks if first_object[task] is not None]
        order.sort(key=lambda task: (first_object[task], target_tasks.index(task)))
        episode_records.append({
            "episode_index": ep_idx,
            "episode_id": episode_ids[ep_idx],
            "steps": int(thi - tlo),
            "state_count": int(shi - slo),
            "first_completion_frame_by_object": first_object,
            "goal_completion_order": order,
            "max_simultaneous_target_count": max_simultaneous,
            "simultaneous_target_frames": simultaneous_frames,
            "first_all_target_complete_frame": first_all_frame,
            "remaining_steps_after_first_all_target_complete": (
                int((shi - slo - 1) - first_all_frame) if first_all_frame is not None else None
            ),
            "non_target_objects_with_distance_below_threshold": [
                task for task, count in non_target_reach_counts.items()
                if np.any(all_done[slo:shi, OBJECTS.index(task)])
            ],
        })

    # Static AG dimensions identify no-motion object coordinates; matched observation differences measure its noise.
    target_feature_count = sum(target_dims.values())
    noise_capacity = max(1, n_steps * target_feature_count)
    obs_noise_mm = np.lib.format.open_memmap(out / "stationary_observation_deltas.npy", mode="w+", dtype=np.float64, shape=(noise_capacity,))
    ag_noise_mm = np.lib.format.open_memmap(out / "stationary_achieved_goal_deltas.npy", mode="w+", dtype=np.float64, shape=(noise_capacity,))
    noise_count = static_dimension_count = static_episode_dimension_count = 0
    mapping = {}
    max_ag_obs_difference = {}
    for task in target_tasks:
        indices = _object_obs_indices(task)
        mapping[task] = {
            "achieved_goal_dimensions": int(target_dims[task]),
            "observation_indices": indices.tolist(),
            "qpos_indices": np.asarray(OBS_ELEMENT_INDICES[task], dtype=np.int64).tolist(),
        }
        maximum = 0.0
        for slo, shi in zip(state_offsets_a[:-1], state_offsets_a[1:]):
            ag = target_ag[task][slo:shi]
            ob = observations[slo:shi, indices]
            maximum = max(maximum, float(np.max(np.abs(ag - ob))))
            if len(ag) > 1:
                static = np.ptp(ag, axis=0) == 0.0
                static_dimension_count += int(np.count_nonzero(static))
                static_episode_dimension_count += int(np.count_nonzero(static))
                if np.any(static):
                    od = np.abs(np.diff(ob[:, static], axis=0)).ravel()
                    ad = np.abs(np.diff(ag[:, static], axis=0)).ravel()
                    end = noise_count + len(od)
                    if end > noise_capacity:
                        raise RuntimeError("stationary noise memmap capacity exceeded")
                    obs_noise_mm[noise_count:end] = od
                    ag_noise_mm[noise_count:end] = ad
                    noise_count = end
        max_ag_obs_difference[task] = maximum
    obs_noise_mm.flush(); ag_noise_mm.flush()
    noise_summary = {
        "stationary_episode_dimension_count": static_episode_dimension_count,
        "stationary_dimensions_counted_across_episodes": static_dimension_count,
        "observation_abs_frame_difference": _quantiles(obs_noise_mm[:noise_count]),
        "achieved_goal_abs_frame_difference": _quantiles(ag_noise_mm[:noise_count]),
        "sample_count_per_stream": int(noise_count),
    }
    np.save(out / "stationary_observation_deltas.npy", np.asarray(obs_noise_mm[:noise_count]), allow_pickle=False)
    np.save(out / "stationary_achieved_goal_deltas.npy", np.asarray(ag_noise_mm[:noise_count]), allow_pickle=False)
    del obs_noise_mm, ag_noise_mm

    data_path = _data_dir(dataset)
    hdf5_path = data_path / "data" / "main_data.hdf5"
    metadata_path = data_path / "data" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    result = {
        "dataset": DATASET_ID[dataset],
        "data_path": str(data_path),
        "hdf5_path": str(hdf5_path),
        "hdf5_sha256": _sha256(hdf5_path),
        "metadata_total_episodes": int(metadata["total_episodes"]),
        "metadata_total_steps": int(metadata["total_steps"]),
        "episodes": n_episodes,
        "steps": n_steps,
        "state_rows": n_states,
        "episode_length_steps": _quantiles(lengths),
        "terminations": {
            "true_step_count": int(np.count_nonzero(terminations)),
            "episodes_with_any_true": episodes_with_term,
            "last_step_true_episodes": int(np.count_nonzero(final_term)),
            "per_episode_any": [bool(v) for v in term_episode],
            "per_episode_last_step": [bool(v) for v in final_term],
        },
        "truncations": {
            "true_step_count": int(np.count_nonzero(truncations)),
            "episodes_with_any_true": episodes_with_trunc,
            "last_step_true_episodes": int(np.count_nonzero(final_trunc)),
            "per_episode_any": [bool(v) for v in trunc_episode],
            "per_episode_last_step": [bool(v) for v in final_trunc],
        },
        "reward_value_counts": {str(k): int(v) for k, v in sorted(reward_counts.items())},
        "action": {
            "dimension": int(actions.shape[1]),
            "min_by_dimension": action_min.tolist(),
            "max_by_dimension": action_max.tolist(),
            "at_minus_one_count": int(np.count_nonzero(actions == -1.0)),
            "at_plus_one_count": int(np.count_nonzero(actions == 1.0)),
            "at_either_bound_count": int(np.count_nonzero(at_bound)),
            "all_action_values": int(actions.size),
            "at_either_bound_fraction": float(np.mean(at_bound)),
        },
        "observation_layout": {
            "robot_joint_position": [0, 9],
            "robot_joint_velocity": [9, 18],
            "object_joint_position": [18, 39],
            "object_joint_velocity": [39, 59],
            "object_goal_to_observation_mapping": mapping,
            "achieved_goal_max_abs_difference_from_observation": max_ag_obs_difference,
            "achieved_goal_object_keys": target_tasks,
            "observation_dimension": 59,
        },
        "observation_noise": noise_summary,
        "subtask_completion": {
            "threshold": float(BONUS_THRESH),
            "criterion": "Euclidean norm of object qpos vector minus KitchenEnv desired_goal < BONUS_THRESH",
            "all_seven_first_completion_episode_records": episode_records,
            "target_tasks": target_tasks,
            "target_all_four_simultaneous_episode_count": goal_episode_count,
            "target_all_four_simultaneous_frame_count": goal_frame_count,
            "target_max_simultaneous_count_episode_distribution": {
                str(i): int(count) for i, count in enumerate(max_target_counts)
            },
            "episodes_continuing_after_first_all_target_frame": continues_after_goal,
            "remaining_steps_after_first_all_target_frame": _quantiles(remaining_lengths),
            "non_target_objects_reaching_same_threshold_episode_counts": non_target_reach_counts,
        },
        "package_versions": {
            "minari": importlib.metadata.version("minari"),
            "gymnasium_robotics": importlib.metadata.version("gymnasium-robotics"),
            "gymnasium": importlib.metadata.version("gymnasium"),
            "mujoco": importlib.metadata.version("mujoco"),
            "numpy": np.__version__,
            "h5py": importlib.metadata.version("h5py"),
            "scipy": importlib.metadata.version("scipy"),
        },
        "elapsed_seconds": float(time.perf_counter() - started),
        "arrays": {
            "observations": str(observation_path), "actions": str(action_path),
            "state_offsets": str(out / "state_offsets.npy"), "step_offsets": str(out / "step_offsets.npy"),
            "all_object_done": str(out / "all_object_done.npy"),
            "target_done": str(out / "target_done.npy"),
        },
    }
    _write_json(out / "eda.json", result)
    return result


def _stage_env(dataset: str) -> dict:
    ds = _load(dataset)
    _compat = _compat_robotics_enum_checks()
    gym.register_envs(gymnasium_robotics)
    env = ds.recover_environment()
    try:
        reset_obs, reset_info = env.reset()
        sample = next(iter(ds.iterate_episodes())).observations
        observation_matches = (
            isinstance(reset_obs, dict)
            and reset_obs["observation"].shape == sample["observation"].shape[1:]
            and set(reset_obs["achieved_goal"]) == set(sample["achieved_goal"])
            and set(reset_obs["desired_goal"]) == set(sample["desired_goal"])
        )
        if not observation_matches:
            raise RuntimeError("recovered environment observation structure differs from Minari data")
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        max_steps = int(env.spec.max_episode_steps)
        start = time.perf_counter()
        steps = 0
        terminated = truncated = False
        while steps < max_steps and not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(action)
            steps += 1
        elapsed = time.perf_counter() - start
        model = env.unwrapped.model
        result = {
            "dataset": DATASET_ID[dataset],
            "recover_environment": "success",
            "enum_compatibility": _compat,
            "reset_info_keys": sorted(reset_info),
            "observation_structure_matches_dataset": bool(observation_matches),
            "max_episode_steps": max_steps,
            "zero_action_steps": steps,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "elapsed_seconds": float(elapsed),
            "steps_per_second": float(steps / elapsed) if elapsed else None,
            "model_nq": int(model.nq), "model_nv": int(model.nv),
            "joint_layout": _source_joint_layout(model),
        }
    finally:
        env.close()
    _write_json(_out_dir(dataset) / "env_check.json", result)
    return result


def _component_spec():
    # component vector: arm7, fingers2, six object-joint groups, kettle xyz, kettle wxyz.
    group_obs = [_object_obs_indices(name) for name in OBJECTS[:-1]]
    slices = [(0, 7), (7, 9)]
    start = 9
    for indices in group_obs:
        slices.append((start, start + len(indices)))
        start += len(indices)
    slices.extend(((start, start + 3), (start + 3, start + 7)))
    if start + 7 != 26:
        raise RuntimeError(f"Kitchen component state dimension mismatch: {start + 7}")
    # Per-qpos scale uses the installed MuJoCo model's joint type, in threshold units for joint groups.
    asset = Path(gymnasium_robotics.__file__).resolve().parent / "envs" / "assets" / "kitchen_franka" / "kitchen_assets" / "kitchen_env_model.xml"
    model = mujoco.MjModel.from_xml_path(str(asset))
    qpos_eps = {}
    for joint_id in range(model.njnt):
        jt = int(model.jnt_type[joint_id])
        adr = int(model.jnt_qposadr[joint_id])
        if jt in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            qpos_eps[adr] = DEG3 if jt == int(mujoco.mjtJoint.mjJNT_HINGE) else 0.003
        elif jt == int(mujoco.mjtJoint.mjJNT_FREE):
            for idx in range(adr, adr + 3):
                qpos_eps[idx] = 0.003
            for idx in range(adr + 3, adr + 7):
                qpos_eps[idx] = DEG3
    object_scales = []
    for name in OBJECTS[:-1]:
        qpos_indices = np.asarray(OBS_ELEMENT_INDICES[name], dtype=np.int64)
        object_scales.append(np.asarray([qpos_eps[int(idx)] for idx in qpos_indices], dtype=np.float64))
    names = ["robot_arm_joints", "gripper", *OBJECTS[:-1], "kettle_position", "kettle_rotation"]
    # The six joint groups above use per-joint threshold-normalized distances,
    # so their radius floor is one normalized unit. Kettle position remains in
    # meters and kettle rotation remains in radians.
    eps = np.asarray([DEG3, 0.002, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.003, DEG3], dtype=np.float64)
    return {
        "slices": slices,
        "names": names,
        "eps": eps,
        "object_scales": object_scales,
        "state_dim": 26,
        "joint_layout": _source_joint_layout(model),
        "quaternion_order": "MuJoCo free-joint qpos order wxyz",
    }


def _dist_one(states, i, j, component: int, spec) -> np.ndarray:
    # Index only the component columns. Indexing the full 26-D rows first makes
    # two large advanced-index copies for every predicate in the all-pairs scan.
    if component == 0:
        a = states[i, 0:7]
        b = states[j, 0:7]
        return np.max(np.abs(a[:, 0:7] - b[:, 0:7]), axis=1)
    if component == 1:
        a = states[i, 7:9]
        b = states[j, 7:9]
        return np.max(np.abs(a - b), axis=1)
    if 2 <= component <= 7:
        lo, hi = spec["slices"][component]
        scale = spec["object_scales"][component - 2]
        a = states[i, lo:hi]
        b = states[j, lo:hi]
        return np.max(np.abs(a - b) / scale[None, :], axis=1)
    if component == 8:
        a = states[i, 19:22]
        b = states[j, 19:22]
        return np.linalg.norm(a - b, axis=1)
    qa = states[i, 22:26]
    qb = states[j, 22:26]
    na = np.maximum(np.linalg.norm(qa, axis=1), 1e-12)
    nb = np.maximum(np.linalg.norm(qb, axis=1), 1e-12)
    dot = np.abs(np.sum(qa * qb, axis=1) / (na * nb))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def _node_states(obs, rows, spec, out: Path):
    nn = len(rows)
    comp = np.lib.format.open_memmap(out / "components.npy", mode="w+", dtype=np.float64, shape=(nn, spec["state_dim"]))
    for lo in range(0, nn, 4096):
        hi = min(nn, lo + 4096)
        data = obs[rows[lo:hi]]
        pieces = [data[:, 0:7], data[:, 7:9]]
        pieces.extend(data[:, _object_obs_indices(name)] for name in OBJECTS[:-1])
        pieces.extend((data[:, 32:35], data[:, 35:39]))
        comp[lo:hi] = np.concatenate(pieces, axis=1)
    comp.flush()
    mean = np.mean(comp, axis=0)
    std = np.std(comp, axis=0)
    std[std < 1e-6] = 1.0
    feats = np.lib.format.open_memmap(out / "features_standardized.npy", mode="w+", dtype=np.float64, shape=comp.shape)
    for lo in range(0, nn, 4096):
        hi = min(nn, lo + 4096)
        feats[lo:hi] = (comp[lo:hi] - mean[None, :]) / std[None, :]
    feats.flush()
    return comp, feats, mean, std


def _graph_build(dataset: str) -> dict:
    started = time.perf_counter()
    out = _out_dir(dataset)
    eda = json.loads((out / "eda.json").read_text(encoding="utf-8"))
    obs = np.load(out / "observations.npy", mmap_mode="r")
    state_offsets = np.load(out / "state_offsets.npy", mmap_mode="r")
    all_done = np.load(out / "all_object_done.npy", mmap_mode="r")
    target_done = np.load(out / "target_done.npy", mmap_mode="r")
    target_tasks = eda["subtask_completion"]["target_tasks"]

    node_rows_l, node_demo_l, node_frames_l, demo_nodes = [], [], [], []
    for demo, (lo_raw, hi_raw) in enumerate(zip(state_offsets[:-1], state_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        local_frames = np.arange(0, hi - lo, WINDOW, dtype=np.int64)
        begin = len(node_rows_l)
        node_rows_l.extend((lo + local_frames).tolist())
        node_demo_l.extend([demo] * len(local_frames))
        node_frames_l.extend(local_frames.tolist())
        demo_nodes.append(np.arange(begin, begin + len(local_frames), dtype=np.int64))
    node_rows = np.asarray(node_rows_l, dtype=np.int64)
    node_demo = np.asarray(node_demo_l, dtype=np.int32)
    node_frames = np.asarray(node_frames_l, dtype=np.int32)
    np.save(out / "node_rows.npy", node_rows, allow_pickle=False)
    np.save(out / "node_demos.npy", node_demo, allow_pickle=False)
    np.save(out / "node_frames.npy", node_frames, allow_pickle=False)

    spec = _component_spec()
    comp, features, feature_mean, feature_std = _node_states(obs, node_rows, spec, out)
    nn = len(node_rows)
    tree = cKDTree(features)
    k_query = min(nn, M + 1)
    _, nearest_raw = tree.query(features, k=k_query, workers=1)
    nearest_raw = np.asarray(nearest_raw).reshape(nn, -1)
    nearest = np.empty((nn, M), dtype=np.int32)
    for i in range(nn):
        candidates = nearest_raw[i][nearest_raw[i] != i]
        if len(candidates) < M:
            k_query = min(nn, max(M + 1, k_query * 2))
            _, extra = tree.query(features[i], k=k_query, workers=1)
            candidates = np.asarray(extra, dtype=np.int64).reshape(-1)
            candidates = candidates[candidates != i]
        if len(candidates) < M:
            raise RuntimeError(f"node {i} has only {len(candidates)} non-self neighbors")
        nearest[i] = candidates[:M]

    delta = np.zeros((nn, len(spec["names"])), dtype=np.float64)
    for ids in demo_nodes:
        for pos, node in enumerate(ids):
            neighbors = []
            if pos > 0:
                neighbors.append(int(ids[pos - 1]))
            if pos + 1 < len(ids):
                neighbors.append(int(ids[pos + 1]))
            if neighbors:
                for component in range(len(spec["names"])):
                    d = _dist_one(comp, np.full(len(neighbors), node), np.asarray(neighbors), component, spec)
                    delta[node, component] = float(np.max(d))
    radii = np.maximum(delta[nearest].mean(axis=1), spec["eps"][None, :])
    np.save(out / "local_radii.npy", radii.astype(np.float64), allow_pickle=False)
    deltas_path = out / "delta_components.npy"
    np.save(deltas_path, delta, allow_pickle=False)
    radius_summary = {}
    for k, name in enumerate(spec["names"]):
        radius_summary[name] = {
            "p10_p50_p90": [float(np.quantile(radii[:, k], q)) for q in (0.1, 0.5, 0.9)],
            "epsilon_floor": float(spec["eps"][k]),
            "epsilon_floor_fraction": float(np.mean(radii[:, k] <= spec["eps"][k] + 1e-12)),
        }

    # Completion state per graph node uses all seven task vectors; target goals use clean achieved_goal data.
    node_done = np.asarray(all_done[node_rows], dtype=np.bool_)
    node_target_done = np.asarray(target_done[node_rows], dtype=np.bool_)
    target_object_indices = [OBJECTS.index(task) for task in target_tasks]
    node_goal = np.all(node_target_done, axis=1)
    np.save(out / "node_completion_sets.npy", node_done, allow_pickle=False)
    np.save(out / "node_goal_mask.npy", node_goal, allow_pickle=False)

    tested_same = tested_cross = accepted_same = accepted_cross = rejected = 0
    first_reject = np.zeros(len(spec["names"]), dtype=np.int64)
    limiter = np.zeros(len(spec["names"]), dtype=np.int64)
    rho_parts = []
    edge_different_sets = 0
    spool = out / "edges_augmented.tmp.bin"
    spool.unlink(missing_ok=True)
    with spool.open("wb") as edge_stream:
        all_cols = np.arange(nn, dtype=np.int32)
        # Keep the required 512-row outer block while tiling the column side.
        # This bounds temporary pair indices and component work arrays without
        # changing the set or ordering of tested pairs.
        column_tile = 4096
        for block_start in range(0, nn, BLOCK_ROWS):
            block = np.arange(block_start, min(nn, block_start + BLOCK_ROWS), dtype=np.int32)
            for col_start in range(0, nn, column_tile):
                cols = all_cols[col_start : min(nn, col_start + column_tile)]
                bi, bj = np.nonzero(cols[None, :] > block[:, None])
                if not len(bi):
                    continue
                ii = block[bi]
                jj = cols[bj]
                keep = ~((node_demo[ii] == node_demo[jj]) & (np.abs(node_frames[ii] - node_frames[jj]) == WINDOW))
                ii, jj = ii[keep], jj[keep]
                same = node_demo[ii] == node_demo[jj]
                tested_same += int(np.count_nonzero(same))
                tested_cross += int(np.count_nonzero(~same))
                active = np.ones(len(ii), dtype=np.bool_)
                for component in range(len(spec["names"])):
                    active_ids = np.flatnonzero(active)
                    if not len(active_ids):
                        break
                    d = _dist_one(comp, ii[active_ids], jj[active_ids], component, spec)
                    limit = np.minimum(radii[ii[active_ids], component], radii[jj[active_ids], component])
                    fail = d > limit
                    first_reject[component] += int(np.count_nonzero(fail))
                    active[active_ids[fail]] = False
                keep_ids = np.flatnonzero(active)
                if len(keep_ids):
                    ei, ej = ii[keep_ids], jj[keep_ids]
                    ratio = np.empty((len(ei), len(spec["names"])), dtype=np.float64)
                    for component in range(len(spec["names"])):
                        d = _dist_one(comp, ei, ej, component, spec)
                        ratio[:, component] = d / np.minimum(radii[ei, component], radii[ej, component])
                    rho = np.max(ratio, axis=1)
                    np.add.at(limiter, np.argmax(ratio, axis=1), 1)
                    rho_parts.append(rho)
                    accepted_same += int(np.count_nonzero(node_demo[ei] == node_demo[ej]))
                    accepted_cross += int(np.count_nonzero(node_demo[ei] != node_demo[ej]))
                    edge_different_sets += int(np.count_nonzero(np.any(node_done[ei] != node_done[ej], axis=1)))
                    np.column_stack((ei, ej)).astype(np.int32, copy=False).tofile(edge_stream)
                rejected += int(len(ii) - len(keep_ids))

    edge_count = spool.stat().st_size // (2 * np.dtype(np.int32).itemsize)
    edge_path = out / "edges_augmented.npy"
    edges = np.lib.format.open_memmap(edge_path, mode="w+", dtype=np.int32, shape=(edge_count, 2))
    spool_mm = np.memmap(spool, mode="r", dtype=np.int32, shape=(edge_count, 2))
    for lo in range(0, edge_count, 1_000_000):
        hi = min(edge_count, lo + 1_000_000)
        edges[lo:hi] = spool_mm[lo:hi]
    edges.flush()
    del edges, spool_mm
    spool.unlink(missing_ok=True)

    goal_nodes = np.flatnonzero(node_goal)
    c_summary = {"goal_node_count": int(len(goal_nodes)), "computed": False}
    first_goal_frame = np.full(len(state_offsets) - 1, -1, dtype=np.int32)
    for di, (lo, hi) in enumerate(zip(state_offsets[:-1], state_offsets[1:])):
        local = np.flatnonzero(np.all(target_done[lo:hi], axis=1))
        if len(local):
            first_goal_frame[di] = int(local[0])
    np.save(out / "first_all_target_frames.npy", first_goal_frame, allow_pickle=False)
    if len(goal_nodes):
        temporal_src = []
        temporal_dst = []
        temporal_w = []
        for ids in demo_nodes:
            if len(ids) > 1:
                temporal_src.extend(ids[:-1].tolist())
                temporal_dst.extend(ids[1:].tolist())
                temporal_w.extend((node_frames[ids[1:]] - node_frames[ids[:-1]]).astype(np.float64).tolist())
        ts = np.asarray(temporal_src, dtype=np.int32)
        td = np.asarray(temporal_dst, dtype=np.int32)
        tw = np.asarray(temporal_w, dtype=np.float64)
        edge_src = np.asarray(np.load(edge_path, mmap_mode="r")[:, 0], dtype=np.int32)
        edge_dst = np.asarray(np.load(edge_path, mmap_mode="r")[:, 1], dtype=np.int32)
        row = np.concatenate((td, edge_src, edge_dst, np.full(len(goal_nodes), nn, dtype=np.int32)))
        col = np.concatenate((ts, edge_dst, edge_src, goal_nodes.astype(np.int32)))
        data = np.concatenate((tw, np.full(2 * edge_count, WINDOW, dtype=np.float64), np.zeros(len(goal_nodes), dtype=np.float64)))
        matrix = coo_matrix((data, (row, col)), shape=(nn + 1, nn + 1)).tocsr()
        node_cost = dijkstra(matrix, directed=True, indices=nn)[:nn]
        np.save(out / "C_nodes.npy", node_cost.astype(np.float64), allow_pickle=False)
        c0 = np.full(nn, np.inf, dtype=np.float64)
        for di, ids in enumerate(demo_nodes):
            goal_frame = int(first_goal_frame[di])
            if goal_frame >= 0:
                c0[ids] = np.maximum(0, goal_frame - node_frames[ids]).astype(np.float64)
        finite = np.isfinite(node_cost)
        incomplete_nodes = np.asarray([first_goal_frame[d] < 0 for d in node_demo], dtype=np.bool_)
        successful_nodes = ~incomplete_nodes
        shorten_mask = successful_nodes & (node_cost < c0)
        shorten = c0[successful_nodes] - node_cost[successful_nodes]
        start_cost = np.asarray([node_cost[ids[0]] for ids in demo_nodes], dtype=np.float64)
        start_c0 = np.asarray([
            float(first_goal_frame[d]) if first_goal_frame[d] >= 0 else np.inf
            for d in range(len(demo_nodes))
        ], dtype=np.float64)
        completed_demos = first_goal_frame >= 0
        completed_starts = start_cost[completed_demos]
        completed_c0 = start_c0[completed_demos]
        ratios = completed_starts / completed_c0
        ratios = ratios[np.isfinite(ratios)]
        c_summary = {
            "goal_node_count": int(len(goal_nodes)),
            "computed": True,
            "finite_node_fraction_all": float(np.mean(finite)),
            "finite_node_fraction_target_incomplete_episodes": float(np.mean(finite[incomplete_nodes])) if np.any(incomplete_nodes) else None,
            "start_nodes_finite_completed_episode_count": int(np.count_nonzero(np.isfinite(start_cost[completed_demos]))),
            "start_nodes_finite_incomplete_episode_count": int(np.count_nonzero(np.isfinite(start_cost[~completed_demos]))),
            "C_less_than_C0_node_fraction_target_completed_episodes": float(np.mean(shorten_mask[successful_nodes])) if np.any(successful_nodes) else None,
            "C0_minus_C_p50_p90_target_completed_nodes": {
                "p50": float(np.quantile(shorten, 0.5)) if len(shorten) else None,
                "p90": float(np.quantile(shorten, 0.9)) if len(shorten) else None,
            },
            "C_start_over_C0_start_p50_target_completed_episodes": float(np.quantile(ratios, 0.5)) if len(ratios) else None,
            "C_nodes_path": str(out / "C_nodes.npy"),
        }
    else:
        c_summary["status"] = "no_goal_nodes; C not computed"

    total_possible = nn * (nn - 1) // 2
    temporal_skipped = sum(max(0, len(ids) - 1) for ids in demo_nodes)
    pair_total = total_possible - temporal_skipped
    result = {
        "dataset": DATASET_ID[dataset],
        "window_frames": WINDOW,
        "M": M,
        "block_rows": BLOCK_ROWS,
        "all_pairs_exact": True,
        "component_names": spec["names"],
        "component_epsilon_floors": {name: float(value) for name, value in zip(spec["names"], spec["eps"])},
        "object_joint_distance_rule": "L-infinity of per-joint absolute differences divided by that joint's 3-degree or 3-mm epsilon; component epsilon floor 1 threshold unit",
        "kettle_quaternion_order": spec["quaternion_order"],
        "nodes": int(nn),
        "tested_pairs_excluding_adjacent_temporal_edges": int(pair_total),
        "tested_pairs_same_episode": int(tested_same),
        "tested_pairs_cross_episode": int(tested_cross),
        "rejected_pairs": int(rejected),
        "first_rejected_component_counts": {name: int(count) for name, count in zip(spec["names"], first_reject)},
        "augmented_edges": {
            "total": int(edge_count),
            "within_episode": int(accepted_same),
            "cross_episode": int(accepted_cross),
            "endpoint_completion_set_different": int(edge_different_sets),
            "rho_p10_p50_p90": [float(np.quantile(np.concatenate(rho_parts), q)) for q in (0.1, 0.5, 0.9)] if rho_parts else None,
            "rho_limiting_component_counts": {name: int(count) for name, count in zip(spec["names"], limiter)},
        },
        "local_radii": radius_summary,
        "C": c_summary,
        "elapsed_seconds": float(time.perf_counter() - started),
        "arrays": {
            "node_rows": str(out / "node_rows.npy"),
            "node_demos": str(out / "node_demos.npy"),
            "local_radii": str(out / "local_radii.npy"),
            "components": str(out / "components.npy"),
            "features_standardized": str(out / "features_standardized.npy"),
            "augmented_edges": str(edge_path),
            "node_completion_sets": str(out / "node_completion_sets.npy"),
        },
    }
    _write_json(out / "graph.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("eda", "graph", "env"))
    parser.add_argument("dataset", choices=("partial", "mixed"))
    args = parser.parse_args()
    if args.stage == "eda":
        result = _stage_eda(args.dataset)
    elif args.stage == "graph":
        result = _graph_build(args.dataset)
    else:
        result = _stage_env(args.dataset)
    print(json.dumps(_json_value(result), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
