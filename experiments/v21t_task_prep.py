#!/usr/bin/env python3
"""v2.1t Transport and Tool Hang dataset gates, EDA, BC final eval, and summary."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/dqc"))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "outputs/robomimic/v21t"
DATASETS = {
    "transport_mh": {
        "task": "transport", "dataset_type": "mh", "path": Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5",
        "observation_dim": 59, "action_dim": 14, "horizon": 800,
    },
    "transport_ph": {
        "task": "transport", "dataset_type": "ph", "path": Path.home() / ".robomimic/transport/ph/low_dim_v15.hdf5",
        "observation_dim": 59, "action_dim": 14, "horizon": 800,
    },
    "tool_hang_ph": {
        "task": "tool_hang", "dataset_type": "ph", "path": Path.home() / ".robomimic/tool_hang/ph/low_dim_v15.hdf5",
        "observation_dim": 53, "action_dim": 7, "horizon": 1000,
    },
}
SUBSETS = {
    "can": (ROOT / "outputs/robomimic/can_mh/v21/data/gsr_subset.hdf5",
            "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8"),
    "square": (ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5",
               "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515"),
}
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentiles(values) -> dict:
    import numpy as np
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"min": None, "p10": None, "p50": None, "p90": None, "max": None}
    return {"min": float(np.min(array)), "p10": float(np.percentile(array, 10)),
            "p50": float(np.percentile(array, 50)), "p90": float(np.percentile(array, 90)),
            "max": float(np.max(array))}


def dataset_manifest() -> dict:
    datasets = {}
    for name, spec in DATASETS.items():
        path = spec["path"]
        datasets[name] = {
            "path": str(path), "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": _sha256(path) if path.is_file() else None,
        }
    result = {"datasets": datasets}
    _write(OUT / "d1_datasets.json", result)
    return result


def _g0() -> dict:
    manifest_path = OUT / "d1_datasets.json"
    if not manifest_path.is_file():
        raise RuntimeError("D1 dataset manifest is missing")
    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))["datasets"]
    datasets = {}
    for name, spec in DATASETS.items():
        path = spec["path"]
        current = {"path": str(path), "exists": path.is_file(),
                   "size_bytes": path.stat().st_size if path.is_file() else None,
                   "sha256": _sha256(path) if path.is_file() else None}
        prior = recorded.get(name, {})
        current["matches_d1"] = (current["exists"] and current["path"] == prior.get("path")
                                 and current["size_bytes"] == prior.get("size_bytes")
                                 and current["sha256"] == prior.get("sha256"))
        datasets[name] = current
    subset_results = {}
    for task, (path, expected) in SUBSETS.items():
        subset_results[task] = {
            "path": str(path), "exists": path.is_file(),
            "expected_sha256": expected,
            "actual_sha256": _sha256(path) if path.is_file() else None,
            "passed": path.is_file() and _sha256(path) == expected,
        }
    result = {
        "dataset_files": datasets,
        "subsets": subset_results,
        "passed": all(item["matches_d1"] for item in datasets.values())
                  and all(item["passed"] for item in subset_results.values()),
    }
    _write(OUT / "g0.json", result)
    return result


def _load_data(name: str):
    from graphcritic.envs.robomimic import load_robomimic_task
    spec = DATASETS[name]
    return load_robomimic_task(spec["task"], spec["dataset_type"], spec["path"], cache_dir=_cache_dir(name))


def _cache_dir(name: str) -> Path:
    task_dir = "transport_mh" if name == "transport_mh" else "transport_ph" if name == "transport_ph" else "tool_hang_ph"
    return ROOT / "outputs/robomimic" / task_dir / "v21t/cache"


def _max_block_error(actual, expected, *, quaternion: bool = False) -> float:
    import numpy as np
    actual = np.asarray(actual).reshape(-1)
    expected = np.asarray(expected).reshape(-1)
    if actual.shape != expected.shape or actual.size == 0:
        return 1e30
    direct = float(np.max(np.abs(actual - expected)))
    if not quaternion:
        return direct
    return min(direct, float(np.max(np.abs(actual + expected))))


def _refresh_until_stable(env, max_refresh: int = 4):
    import numpy as np
    previous = None
    current = None
    stable = False
    refreshes = 0
    for refreshes in range(1, max_refresh + 1):
        # EnvRobosuite.get_observation() calls robosuite's
        # _get_observations(force_update=True) on each invocation.
        current = env.env.get_observation()
        if previous is not None and set(previous) == set(current) and all(
            np.array_equal(np.asarray(previous[key]), np.asarray(current[key])) for key in current
        ):
            stable = True
            break
        previous = {key: np.asarray(value).copy() for key, value in current.items()}
    return current, stable, refreshes


def _g1_sensor_errors(robosuite_env, observed, expected_object) -> tuple[dict, bool]:
    import numpy as np
    actual_object = np.asarray(observed["object"]).reshape(-1)
    expected_object = np.asarray(expected_object).reshape(-1)
    offset = 0
    layout_valid = True
    sensor_errors = {}
    for sensor_name, observable in robosuite_env._observables.items():
        if observable.modality != "object" or not observable.is_enabled() or not observable.is_active():
            continue
        sensor_dim = int(np.asarray(observable.obs).size)
        end = offset + sensor_dim
        if end > expected_object.size or end > actual_object.size:
            layout_valid = False
            break
        sensor_errors[sensor_name] = _max_block_error(
            actual_object[offset:end], expected_object[offset:end], quaternion="quat" in sensor_name
        )
        offset = end
    layout_valid = layout_valid and offset == expected_object.size == actual_object.size
    return sensor_errors, layout_valid


def _g1_one(name: str) -> dict:
    import h5py
    import numpy as np
    from utils.robomimic import make_robomimic_env
    spec = DATASETS[name]
    rng = np.random.default_rng(0)
    candidates = []
    with h5py.File(spec["path"], "r") as source:
        demos = sorted(source["data"].keys(), key=lambda key: int(key.removeprefix("demo_")))
        for demo_id, demo in enumerate(demos):
            n = int(source[f"data/{demo}/actions"].shape[0])
            candidates.extend((demo_id, frame) for frame in range(5, n))
        if len(candidates) < 20:
            raise ValueError(f"{name} has fewer than 20 eligible states")
        chosen = rng.choice(len(candidates), size=20, replace=False)
        env = make_robomimic_env(spec["task"], seed=0, dataset_type=spec["dataset_type"],
                                  dataset_path=str(spec["path"]))
        rows = []
        try:
            for item in chosen:
                demo_id, frame = candidates[int(item)]
                demo = demos[demo_id]
                group = source[f"data/{demo}"]
                env.reset(options={"seed": 0})
                env.env.reset_to({"states": np.asarray(group["states"][frame])})
                actual, stable, refreshes = _refresh_until_stable(env)
                key_errors = {}
                robot_keys = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
                if spec["task"] == "transport":
                    robot_keys.extend(("robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos"))
                for key in robot_keys:
                    expected = np.asarray(group[f"obs/{key}"][frame])
                    key_errors[key] = _max_block_error(actual[key], expected, quaternion="quat" in key)
                robosuite_env = env.env.env
                expected_object = np.asarray(group["obs/object"][frame]).reshape(-1)
                object_sensor_errors, layout_valid = _g1_sensor_errors(robosuite_env, actual, expected_object)
                delayed_sensor_errors = {}
                if frame > 0:
                    env.env.reset_to({"states": np.asarray(group["states"][frame - 1])})
                    delayed_observation, delayed_stable, delayed_refreshes = _refresh_until_stable(env)
                    delayed_sensor_errors, delayed_layout_valid = _g1_sensor_errors(
                        robosuite_env, delayed_observation, expected_object
                    )
                else:
                    delayed_stable, delayed_refreshes, delayed_layout_valid = False, 0, False
                hard_object_errors = {sensor: error for sensor, error in object_sensor_errors.items()
                                      if "_to_" not in sensor}
                hard_passed = (stable and layout_valid
                               and all(error <= 1e-4 for error in key_errors.values())
                               and bool(hard_object_errors)
                               and all(error <= 1e-4 for error in hard_object_errors.values()))
                rows.append({"demo": demo, "frame": int(frame), "robot_block_errors": key_errors,
                             "object_sensor_errors_frame_t": object_sensor_errors,
                             "object_sensor_errors_hdf5_t_vs_env_t_minus_1": delayed_sensor_errors,
                             "stable_frame_t": stable, "refreshes_frame_t": refreshes,
                             "stable_frame_t_minus_1": delayed_stable,
                             "refreshes_frame_t_minus_1": delayed_refreshes,
                             "object_sensor_layout_valid_frame_t": layout_valid,
                             "object_sensor_layout_valid_frame_t_minus_1": delayed_layout_valid,
                             "hard_passed": hard_passed})
        finally:
            env.close()
    robot_maxima = {}
    for row in rows:
        for key, value in row["robot_block_errors"].items():
            robot_maxima[key] = max(robot_maxima.get(key, 0.0), value)
    sensor_names = sorted({sensor for row in rows for sensor in row["object_sensor_errors_frame_t"]})
    absolute_names = [sensor for sensor in sensor_names if "_to_" not in sensor]
    relative_names = [sensor for sensor in sensor_names if "_to_" in sensor]
    current_sensor_max = {
        sensor: max(row["object_sensor_errors_frame_t"].get(sensor, 0.0) for row in rows)
        for sensor in sensor_names
    }
    delayed_sensor_max = {
        sensor: max(row["object_sensor_errors_hdf5_t_vs_env_t_minus_1"].get(sensor, 0.0) for row in rows)
        for sensor in relative_names
    }
    result = {"dataset": name, "sample_count": len(rows), "seed": 0, "samples": rows,
              "max_error_by_robot_block": robot_maxima,
              "max_error_by_object_sensor_frame_t": current_sensor_max,
              "max_error_by_relative_sensor_hdf5_t_vs_env_t_minus_1": delayed_sensor_max,
              "relative_sensor_frame_t_minus_1_match_counts": {
                  sensor: sum(row["object_sensor_errors_hdf5_t_vs_env_t_minus_1"].get(sensor, 1e30) <= 1e-4
                              for row in rows) for sensor in relative_names
              },
              "relative_sensor_frame_t_minus_1_matches_all": {
                  sensor: all(row["object_sensor_errors_hdf5_t_vs_env_t_minus_1"].get(sensor, 1e30) <= 1e-4
                              for row in rows) for sensor in relative_names
              },
              "hard_object_sensor_names": absolute_names,
              "relative_object_sensor_names_report_only": relative_names,
              "object_sensor_layout_valid_frame_t_for_all_samples": all(
                  row["object_sensor_layout_valid_frame_t"] for row in rows
              ),
              "object_sensor_layout_valid_frame_t_minus_1_for_all_samples": all(
                  row["object_sensor_layout_valid_frame_t_minus_1"] for row in rows
              ),
              "stable_refresh_frame_t_for_all_samples": all(row["stable_frame_t"] for row in rows),
              "stable_refresh_frame_t_minus_1_for_all_samples": all(
                  row["stable_frame_t_minus_1"] for row in rows
              ),
              "limit": 1e-4,
              "passed": all(row["hard_passed"] for row in rows)}
    return result


def _g1() -> dict:
    if not json.loads((OUT / "g0.json").read_text()).get("passed"):
        raise RuntimeError("G0 failed; G1 must not run")
    datasets = {name: _g1_one(name) for name in DATASETS}
    passed_datasets = [name for name, row in datasets.items() if row["passed"]]
    result = {"datasets": datasets, "passed_datasets": passed_datasets,
              "passed_any_dataset": bool(passed_datasets),
              "passed": all(row["passed"] for row in datasets.values())}
    _write(OUT / "g1.json", result)
    return result


def _actor_probe(name: str) -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from agents import agents
    from agents.dqc import get_config, actor_warmup_cosine_lr
    from utils.datasets import CSingleDataset, Dataset
    from utils.robomimic import load_robomimic_fields
    spec = DATASETS[name]
    data = _load_data(name)
    fields, _ = load_robomimic_fields(spec["task"], str(spec["path"]), protocol="absorbing_goal",
                                      dataset_type=spec["dataset_type"],
                                      cache_dir=str(_cache_dir(name)))
    cfg = get_config()
    cfg.update({"critic_mode": "bc", "bc_weight_mode": "none",
                "actor_type": "adaln_zero", "actor_pred_horizon": 16,
                "actor_hidden_dims": (512, 512, 512, 512), "actor_layer_norm": True,
                "actor_lr_schedule": "warmup_cosine_500_300000", "policy_chunk_size": 5,
                "backup_horizon": 16, "use_chunk_critic": True, "batch_size": 256,
                "flow_steps": 10, "discount": 0.995, "lr": 3e-4})
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, cfg, robomimic_absorbing_goals=True)
    batch = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[cfg["agent_name"]].create(0, batch, cfg)
    rows = np.random.default_rng(0).choice(len(data.observations), size=20, replace=False)
    obs = jnp.asarray(data.observations[rows], dtype=jnp.float32)
    action_dim = int(data.actions.shape[-1])
    proposal_key = jax.random.split(jax.random.PRNGKey(0), 1)[0]
    noises = jax.random.normal(proposal_key, (20, 16 * action_dim))
    actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
    full = np.asarray(jax.device_get(agent.compute_flow_actions(obs, noises, actor_params=actor_params)))
    expected_execution = full.reshape(20, 16, action_dim)[:, :5].reshape(20, 5 * action_dim)
    executed = np.asarray(jax.device_get(agent.sample_actions(
        obs, seed=jax.random.PRNGKey(0), best_of_n_override=1
    )))
    max_error = float(np.max(np.abs(expected_execution - executed)))
    return {"dataset": name, "observation_dim": int(data.observations.shape[1]),
            "action_dim": action_dim, "actor_output_shape": list(full.shape),
            "execution_shape": list(executed.shape), "decisions": 20,
            "max_prefix_execution_error": max_error, "actor_parameter_count": int(sum(x.size for x in jax.tree_util.tree_leaves(agent.ema_actor_params))),
            "passed": list(full.shape) == [20, 16 * action_dim] and max_error == 0.0}


def _b0() -> dict:
    import numpy as np
    from agents.dqc import actor_warmup_cosine_lr
    from graphcritic.envs.robomimic import load_robomimic_mh, load_robomimic_task
    g1 = json.loads((OUT / "g1.json").read_text())
    eligible = list(g1.get("passed_datasets", []))
    if not eligible:
        raise RuntimeError("G1 has no passing dataset; B0 must not run")
    transport_probe = next((name for name in ("transport_mh", "transport_ph") if name in eligible), None)
    probe_names = ([transport_probe] if transport_probe else [])
    if "tool_hang_ph" in eligible:
        probe_names.append("tool_hang_ph")
    probes = {name: _actor_probe(name) for name in probe_names}
    expected = {name: (59, 14) if DATASETS[name]["task"] == "transport" else (53, 7)
                for name in probe_names}
    dimension_results = {
        name: {"expected": list(expected[name]),
               "observed": [probes[name]["observation_dim"], probes[name]["action_dim"]],
               "passed": (probes[name]["observation_dim"], probes[name]["action_dim"]) == expected[name]}
        for name in probe_names
    }
    dims_pass = all(row["passed"] for row in dimension_results.values())
    lr_points = {str(step): float(actor_warmup_cosine_lr(step, peak_lr=3e-4))
                 for step in (0, 250, 500, 150_250, 300_000)}
    lr_expected = {"0": 0.0, "250": 0.00015, "500": 0.0003, "150250": 0.00015, "300000": 0.0}
    lr_pass = all(abs(lr_points[key] - value) < 1e-9 for key, value in lr_expected.items())
    square_path, _ = SUBSETS["square"]
    new_square = load_robomimic_task("square", "mh", square_path,
                                     cache_dir=ROOT / "outputs/robomimic/square_mh/v21t/cache_b0")
    old_square = load_robomimic_mh("square", square_path)
    obs_error = float(np.max(np.abs(new_square.observations - old_square.observations)))
    action_error = float(np.max(np.abs(new_square.actions - old_square.actions)))
    square = {"observations_shape": list(new_square.observations.shape), "actions_shape": list(new_square.actions.shape),
              "max_observation_abs_error": obs_error, "max_action_abs_error": action_error,
              "passed": obs_error == 0.0 and action_error == 0.0}
    result = {"g1_passed_datasets": eligible, "g1_failed_datasets": [
                  name for name in DATASETS if name not in eligible
              ], "actor_probe_datasets": probe_names, "actor_probes": probes,
              "dimension_results": dimension_results,
              "expected_dims": expected, "dimension_gate_passed": dims_pass,
              "actor_lr_schedule": {"points": lr_points, "critic_lr": 3e-4, "passed": lr_pass},
              "square_existing_path_comparison": square,
              "passed": bool(eligible) and dims_pass and lr_pass
                        and all(row["passed"] for row in probes.values()) and square["passed"]}
    _write(OUT / "b0.json", result)
    return result


def _meta_summary(path: Path) -> dict:
    from robomimic.utils import file_utils as FileUtils
    meta = FileUtils.get_env_metadata_from_dataset(str(path))
    kwargs = meta.get("env_kwargs", {})
    robots = kwargs.get("robots", kwargs.get("robot", None))
    controller = kwargs.get("controller_configs", None)
    if isinstance(controller, dict):
        controller_name = controller.get("type", controller.get("body_parts", controller))
    else:
        controller_name = controller
    return {"env_name": meta.get("env_name"), "robots": robots,
            "controller": controller_name, "control_freq": kwargs.get("control_freq")}


def _object_sensor_layout(name: str, obs_dim: int, object_dim: int) -> dict:
    import numpy as np
    from utils.robomimic import make_robomimic_env
    spec = DATASETS[name]
    env = make_robomimic_env(spec["task"], seed=0, dataset_type=spec["dataset_type"],
                              dataset_path=str(spec["path"]))
    try:
        env.reset(options={"seed": 0})
        # EnvRobosuite's public low-dimensional wrapper exposes the whole
        # object-state vector under one key. Inspect the underlying robosuite
        # Observable objects to recover the ordered sensors that make up that
        # vector, including each sensor's range.
        robosuite_env = env.env.env
        raw = robosuite_env._get_observations(force_update=True)
        object_state = np.asarray(raw["object-state"]).reshape(-1)
        wrapper_obs = env.env.get_observation()
        sensors = []
        start = 0
        values = []
        for key, observable in robosuite_env._observables.items():
            if observable.modality != "object" or not observable.is_enabled() or not observable.is_active():
                continue
            array = np.asarray(observable.obs).reshape(-1)
            sensors.append({"name": key, "dimension": int(array.size),
                            "sensor_range": [start, start + int(array.size)]})
            values.append(array)
            start += int(array.size)
        concatenated = np.concatenate(values) if values else np.empty(0)
        aggregate_error = float(np.max(np.abs(concatenated - object_state))) if concatenated.shape == object_state.shape else None
        wrapper_object = np.asarray(wrapper_obs["object"]).reshape(-1)
        wrapper_error = (float(np.max(np.abs(wrapper_object - object_state)))
                         if wrapper_object.shape == object_state.shape else None)
    finally:
        env.close()
    layout_matches = (start == object_dim and object_state.size == object_dim
                      and aggregate_error is not None and aggregate_error == 0.0
                      and wrapper_error is not None and wrapper_error == 0.0)
    if layout_matches:
        mapped = sensors
    else:
        mapped = [{"name": "object", "dimension": object_dim, "sensor_range": [0, object_dim]}]
    relative_sensors = [sensor for sensor in sensors
                        if "_to_" in sensor["name"] and sensor["name"].endswith("_pos")
                        and sensor["dimension"] == 3]
    return {"object_observation_range": [obs_dim - object_dim, obs_dim],
            "object_dimension": object_dim, "environment_nonrobot_sensors": sensors,
            "object_sensor_layout": mapped,
            "object_sensor_dimensions_sum_matches": start == object_dim,
            "object_sensor_layout_matches_object_state": layout_matches,
            "sensor_concat_max_abs_error": aggregate_error,
            "wrapper_object_state_max_abs_error": wrapper_error,
            "relative_position_sensors": relative_sensors}


def _feature_arrays(name: str, data, object_layout: dict):
    import numpy as np
    spec = DATASETS[name]
    obs = data.observations
    row_offsets = data.demo_offsets
    # Build node rows at each five-frame demo-local boundary.
    node_rows, node_demo, node_frame = [], [], []
    for demo_id, (lo, hi) in enumerate(zip(row_offsets[:-1], row_offsets[1:])):
        for frame in range(0, int(hi - lo), 5):
            node_rows.append(int(lo + frame)); node_demo.append(demo_id); node_frame.append(frame)
    rows = np.asarray(node_rows, dtype=np.int64)
    node_demo = np.asarray(node_demo, dtype=np.int32)
    node_frame = np.asarray(node_frame, dtype=np.int32)
    blocks = {"robot0_eef_pos": (0, 3), "robot0_eef_quat": (3, 7), "robot0_gripper_qpos": (7, 9)}
    arms = ["robot0"]
    if spec["task"] == "transport":
        blocks.update({"robot1_eef_pos": (9, 12), "robot1_eef_quat": (12, 16), "robot1_gripper_qpos": (16, 18)})
        arms.append("robot1")
    obs_block = obs[rows]
    comps = {}
    for arm in arms:
        p0, q0, g0 = blocks[f"{arm}_eef_pos"], blocks[f"{arm}_eef_quat"], blocks[f"{arm}_gripper_qpos"]
        comps[f"{arm}_eef_position"] = np.asarray(obs_block[:, slice(*p0)], dtype=np.float64)
        comps[f"{arm}_eef_quaternion"] = np.asarray(obs_block[:, slice(*q0)], dtype=np.float64)
        gripper = np.asarray(obs_block[:, slice(*g0)], dtype=np.float64)
        comps[f"{arm}_gripper_opening"] = (gripper[:, 0] - gripper[:, 1])[:, None]
    object_start = 18 if spec["task"] == "transport" else 9
    # The robomimic object field contains task-specific state sensors. E2's
    # exact sensor map is retained; pose-like sensor ranges are used when they
    # tile the serialized object block.
    pose_pairs = {}
    for sensor in object_layout["object_sensor_layout"]:
        sensor_name = sensor["name"]
        lo, hi = sensor["sensor_range"]
        absolute = "_to_" not in sensor_name
        if absolute and sensor_name.endswith("_pos") and hi - lo == 3:
            pose_pairs.setdefault(sensor_name[:-4], {})["pos"] = (object_start + lo, object_start + hi)
        if absolute and sensor_name.endswith("_quat") and hi - lo == 4:
            pose_pairs.setdefault(sensor_name[:-5], {})["quat"] = (object_start + lo, object_start + hi)
    object_names = []
    if pose_pairs and all("pos" in pair and "quat" in pair for pair in pose_pairs.values()):
        for object_name, pair in sorted(pose_pairs.items()):
            ps, qs = pair["pos"], pair["quat"]
            comps[f"object:{object_name}:position"] = np.asarray(obs_block[:, slice(*ps)], dtype=np.float64)
            comps[f"object:{object_name}:quaternion"] = np.asarray(obs_block[:, slice(*qs)], dtype=np.float64)
            object_names.append(object_name)
    relative_sensor_values = {}
    for sensor in (object_layout.get("relative_position_sensors", [])
                   if object_layout.get("object_sensor_layout_matches_object_state") else []):
        lo, hi = sensor["sensor_range"]
        relative_sensor_values[sensor["name"]] = np.asarray(
            obs_block[:, object_start + lo:object_start + hi], dtype=np.float64
        )
    return rows, node_demo, node_frame, comps, arms, object_names, relative_sensor_values


def _quat_angle(a, b):
    import numpy as np
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    dot = np.abs(np.sum(a * b, axis=1)).clip(0.0, 1.0)
    return 2.0 * np.arccos(dot)


def _eda(name: str) -> dict:
    import h5py
    import numpy as np
    from graphcritic.envs.robomimic import observation_keys_for_task
    spec = DATASETS[name]
    data = _load_data(name)
    keys = observation_keys_for_task(spec["task"])
    obs_dims = {}
    action_min = np.full(spec["action_dim"], np.inf, dtype=np.float64)
    action_max = np.full(spec["action_dim"], -np.inf, dtype=np.float64)
    action_bound = np.zeros(spec["action_dim"], dtype=np.int64)
    action_n = 0
    gripper_indices = [6] if spec["action_dim"] == 7 else [6, 13]
    grip_signs = {str(idx): {"negative": 0, "zero": 0, "positive": 0} for idx in gripper_indices}
    lengths, success_frames, success_tails = [], [], []
    success_demos = 0
    terminal_final_only = 0
    reward_last_only = 0
    reward_rows = 0
    terminal_rows = 0
    mask_quality = {}
    with h5py.File(spec["path"], "r") as source:
        demos = list(data.demo_names)
        length_by_name = {name: int(length) for name, length in zip(demos, data.demo_lengths)}
        for key in keys:
            obs_dims[key] = int(source[f"data/{demos[0]}/obs/{key}"].shape[-1])
        if "mask" in source:
            for quality in sorted(source["mask"].keys()):
                ids = [raw.decode() if isinstance(raw, bytes) else str(raw) for raw in source[f"mask/{quality}"][:]]
                mask_quality[quality] = {"demo_count": len(ids),
                                         "length_p50": float(np.percentile([length_by_name[x] for x in ids], 50)) if ids else None}
        for demo in demos:
            group = source[f"data/{demo}"]
            n = int(group["actions"].shape[0]); lengths.append(n)
            rewards = np.asarray(group["rewards"], dtype=np.float32).reshape(-1)
            dones = np.asarray(group["dones"], dtype=np.float32).reshape(-1)
            reward_rows += int(np.count_nonzero(rewards > 0)); terminal_rows += int(np.count_nonzero(dones > 0))
            success_indices = np.flatnonzero(rewards > 0)
            if len(success_indices):
                success_demos += 1
                success_frames.append(int(success_indices[0]) + 1)
                success_tails.append(int(n - success_indices[0] - 1))
                if len(success_indices) == 1 and int(success_indices[0]) == n - 1:
                    reward_last_only += 1
            if np.count_nonzero(dones) == 1 and dones[-1] > 0:
                terminal_final_only += 1
            actions = np.asarray(group["actions"], dtype=np.float64)
            action_min = np.minimum(action_min, actions.min(axis=0))
            action_max = np.maximum(action_max, actions.max(axis=0))
            action_bound += np.count_nonzero(np.abs(np.abs(actions) - 1.0) <= 1e-6, axis=0)
            action_n += len(actions)
            for idx in gripper_indices:
                col = actions[:, idx]
                grip_signs[str(idx)]["negative"] += int(np.count_nonzero(col < -1e-8))
                grip_signs[str(idx)]["zero"] += int(np.count_nonzero(np.abs(col) <= 1e-8))
                grip_signs[str(idx)]["positive"] += int(np.count_nonzero(col > 1e-8))
        env_meta = _meta_summary(spec["path"])
    object_dim = obs_dims["object"]
    object_layout = _object_sensor_layout(name, int(data.observations.shape[1]), object_dim)
    rows, node_demo, node_frame, comps, arms, object_names, relative_sensor_values = _feature_arrays(name, data, object_layout)
    deltas = {}
    for comp_name, values in comps.items():
        delta = np.zeros(len(rows), dtype=np.float64)
        for demo_id in np.unique(node_demo):
            group_idxs = np.flatnonzero(node_demo == demo_id)
            for pos, idx in enumerate(group_idxs):
                dists = []
                if pos:
                    dists.append(float(np.linalg.norm(values[idx] - values[group_idxs[pos - 1]])))
                if pos + 1 < len(group_idxs):
                    dists.append(float(np.linalg.norm(values[idx] - values[group_idxs[pos + 1]])))
                delta[idx] = max(dists) if dists else 0.0
        eps = 0.003
        if "quaternion" in comp_name:
            delta = delta if "quaternion" not in comp_name else delta
            if "quaternion" in comp_name:
                # Recompute quaternion changes using the full-angle metric.
                for demo_id in np.unique(node_demo):
                    ids = np.flatnonzero(node_demo == demo_id)
                    for pos, idx in enumerate(ids):
                        dists = []
                        if pos:
                            dists.append(float(_quat_angle(values[idx:idx+1], values[ids[pos-1]:ids[pos-1]+1])[0]))
                        if pos + 1 < len(ids):
                            dists.append(float(_quat_angle(values[idx:idx+1], values[ids[pos+1]:ids[pos+1]+1])[0]))
                        delta[idx] = max(dists) if dists else 0.0
                eps = math.radians(3.0)
        elif "gripper" in comp_name:
            eps = 0.002
        deltas[comp_name] = {**_percentiles(delta), "epsilon": eps,
                             "nodes_at_or_below_epsilon_fraction": float(np.mean(delta <= eps)),
                             "delta_values": delta}
    # Relative EEF-to-object position components. Test both quaternion orders
    # against robosuite's recorded relative-position observable when present.
    relative_order_diagnostics = {}
    for arm in arms:
        eef_p = comps[f"{arm}_eef_position"]
        eef_q = comps[f"{arm}_eef_quaternion"]
        for object_name in object_names:
            obj_p = comps[f"object:{object_name}:position"]
            candidates = []
            for sensor_name, reference in relative_sensor_values.items():
                if object_name not in sensor_name or arm not in sensor_name:
                    continue
                xyzw = _rotate_inverse(eef_q, obj_p - eef_p)
                wxyz_as_xyzw = _rotate_inverse(eef_q[:, [1, 2, 3, 0]], obj_p - eef_p)
                err_xyzw = float(np.median(np.max(np.abs(xyzw - reference), axis=1)))
                err_wxyz = float(np.median(np.max(np.abs(wxyz_as_xyzw - reference), axis=1)))
                candidates.append((min(err_xyzw, err_wxyz), sensor_name, reference, err_xyzw, err_wxyz))
            if candidates:
                _, sensor_name, reference, err_xyzw, err_wxyz = min(candidates, key=lambda item: item[0])
                quaternion_order = "xyzw" if err_xyzw <= err_wxyz else "wxyz"
                rel = (_rotate_inverse(eef_q, obj_p - eef_p) if quaternion_order == "xyzw"
                       else _rotate_inverse(eef_q[:, [1, 2, 3, 0]], obj_p - eef_p))
                relative_order_diagnostics[f"{arm}-to-{object_name}"] = {
                    "reference_sensor": sensor_name, "selected_quaternion_order": quaternion_order,
                    "xyzw_median_max_abs_error": err_xyzw,
                    "wxyz_median_max_abs_error": err_wxyz,
                }
            else:
                quaternion_order = "xyzw"
                rel = _rotate_inverse(eef_q, obj_p - eef_p)
                relative_order_diagnostics[f"{arm}-to-{object_name}"] = {
                    "reference_sensor": None, "selected_quaternion_order": quaternion_order,
                    "xyzw_median_max_abs_error": None, "wxyz_median_max_abs_error": None,
                }
            key = f"{arm}-to-{object_name}:relative_position"
            delta = _neighbor_deltas(rel, node_demo)
            deltas[key] = {**_percentiles(delta), "epsilon": 0.003,
                           "nodes_at_or_below_epsilon_fraction": float(np.mean(delta <= 0.003)),
                           "delta_values": delta}
    n_nodes = len(rows)
    result = {
        "dataset": name, "path": str(spec["path"]), "sha256": _sha256(spec["path"]),
        "demo_count": len(demos), "total_frames": int(sum(lengths)), "lengths": _percentiles(lengths),
        "successful_demos": success_demos, "successful_demo_fraction": success_demos / len(demos),
        "success_first_frame": _percentiles(success_frames), "success_tail_frames": _percentiles(success_tails),
        "mask_quality": mask_quality or None, "observation_keys": [{"key": key, "dimension": obs_dims[key]} for key in keys],
        "observation_dimension": int(data.observations.shape[1]), "action_dimension": int(data.actions.shape[1]),
        "action_min_by_dimension": action_min.tolist(), "action_max_by_dimension": action_max.tolist(),
        "action_at_abs_1_fraction_by_dimension": (action_bound / max(action_n, 1)).tolist(),
        "gripper_action_sign_counts": grip_signs,
        "reward_rows": reward_rows, "terminal_rows": terminal_rows,
        "demos_with_terminal_only_on_final_row": terminal_final_only,
        "successful_demos_with_only_final_reward": reward_last_only,
        "env_meta": env_meta, "object_sensors": object_layout,
        "relative_position_quaternion_order": relative_order_diagnostics,
        "open_loop_replay": _replay_ten(name, data),
        "zero_action_speed": _zero_action_speed(name, data),
        "graph_components": {key: {k: v for k, v in value.items() if k != "delta_values"} for key, value in deltas.items()},
        "graph_node_count": n_nodes, "graph_node_pair_count": int(n_nodes * (n_nodes - 1) // 2),
        "graph_node_spacing_frames": 5,
    }
    _write(ROOT / "outputs/robomimic" / ("transport_mh" if name == "transport_mh" else "transport_ph" if name == "transport_ph" else "tool_hang_ph") / "v21t/eda.json", result)
    return result


def _rotate_inverse(q, v):
    import numpy as np
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    # xyzw quaternion; inverse rotation is conjugation.
    xyz, w = q[:, :3], q[:, 3:4]
    t = -2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def _neighbor_deltas(values, node_demo):
    import numpy as np
    delta = np.zeros(len(values), dtype=np.float64)
    for demo_id in np.unique(node_demo):
        ids = np.flatnonzero(node_demo == demo_id)
        for pos, idx in enumerate(ids):
            candidates = []
            if pos:
                candidates.append(np.linalg.norm(values[idx] - values[ids[pos - 1]]))
            if pos + 1 < len(ids):
                candidates.append(np.linalg.norm(values[idx] - values[ids[pos + 1]]))
            delta[idx] = max(candidates) if candidates else 0.0
    return delta


def _replay_ten(name: str, data) -> dict:
    import h5py
    import numpy as np
    from utils.robomimic import make_robomimic_env
    spec = DATASETS[name]
    selected = np.random.default_rng(0).choice(len(data.demo_names), size=min(10, len(data.demo_names)), replace=False)
    env = make_robomimic_env(spec["task"], seed=0, dataset_type=spec["dataset_type"], dataset_path=str(spec["path"]))
    rows = []
    try:
        with h5py.File(spec["path"], "r") as source:
            for demo_id in selected:
                demo = data.demo_names[int(demo_id)]
                group = source[f"data/{demo}"]
                env.reset(options={"seed": 0})
                env.env.reset_to({"states": np.asarray(group["states"][0])})
                rewards = np.asarray(group["rewards"]).reshape(-1)
                actions = np.asarray(group["actions"])
                first_success = None
                for frame, action in enumerate(actions, start=1):
                    step_result = env.step(action)
                    if len(step_result) == 5:
                        _, reward, terminated, truncated, _ = step_result
                    else:
                        _, reward, terminated, _ = step_result
                        truncated = False
                    if first_success is None and (float(reward) > 0.0 or (frame - 1 < len(rewards) and rewards[frame - 1] > 0)):
                        first_success = frame
                rows.append({"demo": demo, "success": first_success is not None,
                             "success_frame": first_success})
    finally:
        env.close()
    return {"seed": 0, "demos_replayed": len(rows), "successes": sum(row["success"] for row in rows), "demos": rows}


def _zero_action_speed(name: str, data) -> dict:
    import time
    import numpy as np
    from utils.robomimic import make_robomimic_env
    spec = DATASETS[name]
    env = make_robomimic_env(spec["task"], seed=0, dataset_type=spec["dataset_type"], dataset_path=str(spec["path"]))
    episodes = []
    try:
        for seed in range(2):
            env.reset(options={"seed": seed})
            start = time.perf_counter()
            frames = 0
            done = False
            while not done and frames < spec["horizon"]:
                step_result = env.step(np.zeros(spec["action_dim"], dtype=np.float32))
                if len(step_result) == 5:
                    _, _, terminated, truncated, _ = step_result
                    done = bool(terminated or truncated)
                else:
                    _, _, terminated, _ = step_result
                    done = bool(terminated)
                frames += 1
            elapsed = time.perf_counter() - start
            episodes.append({"seed": seed, "frames": frames, "wall_seconds": elapsed,
                             "frames_per_second": frames / elapsed if elapsed else None})
    finally:
        env.close()
    return {"episodes": episodes}


def _find_run_dir(name: str) -> Path:
    task_dir = "transport_mh" if name == "transport_mh" else "tool_hang_ph"
    base = ROOT / "outputs/robomimic" / task_dir / "v21t/runs/BC/seed0/dqc"
    candidates = [p.parent for p in base.rglob("flags.json") if (p.parent / "eval.csv").is_file()]
    if len(candidates) != 1:
        raise RuntimeError(f"expected one completed v2.1t run for {name}, found {candidates}")
    return candidates[0]


def _screening(run_dir: Path) -> list[dict]:
    rows = []
    with (run_dir / "eval.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                step = int(float(row["step"]))
                success = float(row["evaluation-bfn1/overall_success"])
            except (KeyError, ValueError):
                continue
            if step in STEPS:
                rows.append({"step": step, "success_rate": success})
    if {row["step"] for row in rows} != set(STEPS):
        raise RuntimeError(f"missing v2.1t screening evaluations in {run_dir}")
    return sorted(rows, key=lambda row: row["step"])


def _top3(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: (row["success_rate"], row["step"]), reverse=True)[:3]


def _final_eval(name: str) -> dict:
    import jax
    import numpy as np
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.evaluation import evaluate
    from utils.flax_utils import restore_agent
    from utils.robomimic import load_robomimic_fields, make_robomimic_env
    spec = DATASETS[name]
    run_dir = _find_run_dir(name)
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = "bc"
    config["bc_weight_mode"] = "none"
    data = _load_data(name)
    fields, _ = load_robomimic_fields(spec["task"], str(spec["path"]), protocol="absorbing_goal",
                                      dataset_type=spec["dataset_type"],
                                      cache_dir=str(_cache_dir(name)))
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    batch = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(0, batch, config)
    selected = _top3(_screening(run_dir))
    env = make_robomimic_env(spec["task"], seed=0, dataset_type=spec["dataset_type"], dataset_path=str(spec["path"]))
    results = []
    try:
        for row in selected:
            checkpoint = restore_agent(agent, str(run_dir), int(row["step"]))
            np.random.seed(0)
            metrics, _, _ = evaluate(
                agent=checkpoint, agent_name=config["agent_name"], env=env,
                goal_conditioned=False, num_eval_episodes=50, num_video_episodes=0,
                action_dim=int(data.actions.shape[-1]), action_chunk_eval_size=None,
                best_of_n_override=1, reset_seed_start=1000,
                report_success_episode_length_p50=True,
            )
            results.append({"step": int(row["step"]), "screening_success_rate": float(row["success_rate"]),
                            "success_rate": float(metrics.get("success", 0.0)),
                            "success_episode_length_p50": metrics.get("success_episode_length_p50"),
                            "success_episode_length_mean": metrics.get("success_episode_length_mean"),
                            "episodes": 50, "reset_seeds": [1000, 1049]})
    finally:
        env.close()
    result = {"dataset": name, "run_dir": str(run_dir), "selected_top3": selected, "evaluations": results}
    task_dir = "transport_mh" if name == "transport_mh" else "tool_hang_ph"
    _write(ROOT / "outputs/robomimic" / task_dir / "v21t/final.json", result)
    return result


def _summary() -> dict:
    result = {"datasets": {}}
    g1 = json.loads((OUT / "g1.json").read_text())
    result["g1_passed_datasets"] = list(g1.get("passed_datasets", []))
    result["g1_failed_datasets"] = [name for name in DATASETS if name not in result["g1_passed_datasets"]]
    for name in ("transport_mh", "tool_hang_ph"):
        task_dir = "transport_mh" if name == "transport_mh" else "tool_hang_ph"
        final_path = ROOT / "outputs/robomimic" / task_dir / "v21t/final.json"
        if not final_path.is_file():
            continue
        run_dir = _find_run_dir(name)
        screen = _screening(run_dir)
        final = json.loads(final_path.read_text())
        rates = [row["success_rate"] for row in screen]
        mean_last3 = sum(rates[-3:]) / 3
        x = [row["step"] / 300_000 for row in screen]
        auc = sum((x[i+1] - x[i]) * (rates[i] + rates[i+1]) / 2 for i in range(len(x)-1))
        wall = None
        time_file = OUT / "logs" / ("transport_mh-bc.time.log" if name == "transport_mh" else "tool_hang_ph-bc.time.log")
        if time_file.exists():
            for line in time_file.read_text(errors="replace").splitlines():
                if "Elapsed (wall clock) time (h:mm:ss or m:ss):" in line:
                    wall = line.split("): ", 1)[1].strip()
        eval_time_path = run_dir / "evaluation_wall_times.jsonl"
        eval_wall_times = [json.loads(line) for line in eval_time_path.read_text().splitlines()] if eval_time_path.is_file() else []
        result["datasets"][name] = {"screening": screen, "mean_last3_screening": mean_last3,
                                    "screening_auc": auc, "top3": final["selected_top3"],
                                    "final": final["evaluations"], "training_wall_time": wall,
                                    "screening_evaluation_wall_times": eval_wall_times}
    _write(OUT / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("d1", "g0", "g1", "b0", "eda-transport-mh", "eda-transport-ph",
                                           "eda-tool-hang-ph", "final-transport", "final-tool-hang", "summary"))
    args = parser.parse_args()
    if args.stage == "d1":
        result = dataset_manifest()
        passed = all(row["exists"] for row in result["datasets"].values())
        return 0 if passed else 4
    if args.stage == "g0":
        result = _g0()
    elif args.stage == "g1":
        result = _g1()
    elif args.stage == "b0":
        result = _b0()
    elif args.stage.startswith("eda-"):
        result = _eda(args.stage.removeprefix("eda-").replace("-", "_"))
    elif args.stage == "final-transport":
        result = _final_eval("transport_mh")
    elif args.stage == "final-tool-hang":
        result = _final_eval("tool_hang_ph")
    else:
        result = _summary()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    if args.stage == "g1":
        return 0 if result.get("passed_any_dataset") else 4
    if args.stage in ("g0", "b0"):
        return 0 if result["passed"] else 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
