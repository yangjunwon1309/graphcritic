#!/usr/bin/env python3
"""Diagnose the v2.0m training/evaluation action and history path."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party/qc"
for path in (QC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

import v20m_convert_actions as converter
from v20m_revised_gate import _decode_absolute
from envs.env_utils import make_env_and_datasets
from envs.robomimic_utils import _check_dataset_exists
from envs.v20m_utils import (
    AbsoluteActionHistoryWrapper,
    array_content_sha256,
    canonicalize_relative_pose,
    canonicalize_relative_pose_fields,
    load_action_override,
    load_observation_override,
)
from utils.datasets import Dataset


ENV_NAME = "square-mh-low_dim"
OUT = ROOT / "outputs/robomimic/square_mh/v20m"
RUN_DIR = OUT / "runs/R1/seed0/qc/v20m-square-r1-td-s0/square-mh-low_dim/sd00020261118_185656"
CHECKPOINT = RUN_DIR / "params_175000.pkl"


def _dataset_id(dataset_path: Path) -> str:
    digest = hashlib.sha256()
    with dataset_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return f"robomimic:{ENV_NAME}:{digest.hexdigest()}"


def _setup(*, add_history=True, canonicalize_relative_pose_input=True):
    metadata_path = OUT / "actions/action_metadata.json"
    action_path = OUT / "actions/absolute_actions_normalized.npy"
    env, eval_env, train_dataset, _ = make_env_and_datasets(ENV_NAME, robomimic_input_type="absolute")
    dataset_path = Path(_check_dataset_exists(ENV_NAME))
    actions, metadata = load_action_override(
        action_path, metadata_path, train_dataset["observations"], _dataset_id(dataset_path)
    )
    fields = dict(train_dataset)
    fields["actions"] = actions
    obs_path = OUT / "observations/observations_relative_pose.npy"
    next_obs_path = OUT / "observations/next_observations_relative_pose.npy"
    obs_meta_path = OUT / "observations/observation_metadata.json"
    if canonicalize_relative_pose_input:
        if obs_path.exists() and next_obs_path.exists() and obs_meta_path.exists():
            obs_override, next_override, _ = load_observation_override(
                obs_path, next_obs_path, obs_meta_path,
                train_dataset["observations"], train_dataset["next_observations"], _dataset_id(dataset_path),
            )
            fields["observations"] = obs_override
            fields["next_observations"] = next_override
        else:
            fields = canonicalize_relative_pose_fields(fields)
    train_dataset = Dataset.create(**fields)
    train_dataset.two_frame_history = bool(add_history)
    eval_wrapped = AbsoluteActionHistoryWrapper(
        eval_env, metadata, two_frame_history=bool(add_history),
        canonicalize_relative_pose=canonicalize_relative_pose_input,
    )
    return env, eval_env, eval_wrapped, train_dataset, metadata, dataset_path


def _close(env):
    if env is None:
        return
    close = getattr(env, "close", None)
    if callable(close):
        close()
        return
    nested = getattr(env, "env", None)
    close = getattr(nested, "close", None)
    if callable(close):
        close()


def _controller_summary(env, dataset_path: Path):
    base = env
    while hasattr(base, "env"):
        base = base.env
    controller = base.robots[0].composite_controller.get_controller("right")
    from robomimic.utils import file_utils as FileUtils

    env_meta = FileUtils.get_env_metadata_from_dataset(str(dataset_path))
    right_config = env_meta["env_kwargs"]["controller_configs"]["body_parts"]["right"]
    # Both paths explicitly set these keys before robosuite creates OSC_POSE.
    right_config["input_type"] = "absolute"
    right_config["control_delta"] = False
    result = {}
    for key in ("input_type", "input_ref_frame", "control_delta"):
        value = getattr(controller, key, None)
        if isinstance(value, np.generic):
            value = value.item()
        result[key] = value
    result["effective_controller_config"] = {
        key: right_config.get(key) for key in ("input_type", "input_ref_frame", "control_delta")
    }
    result["control_delta_runtime_attribute"] = "not exposed by robosuite controller" if result["control_delta"] is None else "exposed"
    return result


def controller_mode(args):
    env, eval_env, _, dataset, _, _ = _setup(add_history=False)
    try:
        qc_settings = _controller_summary(eval_env, Path(_check_dataset_exists(ENV_NAME)))
    finally:
        _close(env)
        _close(eval_env)
    gate_env = converter._envs(Path(_check_dataset_exists(ENV_NAME)), absolute=True)
    try:
        gate_settings = _controller_summary(gate_env, Path(_check_dataset_exists(ENV_NAME)))
    finally:
        converter._close_env(gate_env)
    result = {
        "qc_eval_wrapper_controller": qc_settings,
        "conversion_gate_controller": gate_settings,
        "equal": qc_settings == gate_settings,
        "training_observation_shape": list(dataset["observations"].shape),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def replay_mode(args):
    env, eval_env, wrapped, train_dataset, metadata, dataset_path = _setup(add_history=True)
    rng = np.random.default_rng(0)
    with h5py.File(dataset_path, "r") as source:
        names = sorted(source["data"].keys(), key=lambda name: int(name.removeprefix("demo_")))
        chosen = sorted(rng.choice(len(names), size=args.demos, replace=False).tolist())
        rows = []
        cursor = 0
        row_offsets = {}
        for name in names:
            count = len(source[f"data/{name}/actions"])
            row_offsets[name] = cursor
            cursor += count
        try:
            for picked_index, demo_index in enumerate(chosen):
                demo_name = names[demo_index]
                group = source[f"data/{demo_name}"]
                states = group["states"]
                count = len(group["actions"])
                offset = row_offsets[demo_name]
                base_env = eval_env.env.env
                base_env.reset_to(converter._state_payload(group, np.asarray(states[0])))
                lowdim = eval_env.env
                lowdim.t = 0
                lowdim.episode_return = 0
                lowdim.episode_length = 0
                eval_env._reset_stats()
                wrapped._previous_observation = None
                initial = lowdim.get_observation()
                wrapped._observation(initial)
                success = False
                executed = 0
                action_rows = train_dataset["actions"]
                for chunk_start in range(0, count, 5):
                    chunk_stop = min(chunk_start + 5, count)
                    # Match QC evaluation: enqueue the whole five-action proposal and
                    # execute every action in that chunk unless the environment ends.
                    for row in range(chunk_start, chunk_stop):
                        normalized = np.asarray(action_rows[offset + row], dtype=np.float32)
                        _, reward, terminated, truncated, info = wrapped.step(normalized)
                        executed += 1
                        success = success or bool(info.get("success", False)) or float(reward) > 0
                        if terminated or truncated:
                            break
                    if terminated or truncated:
                        break
                rows.append({
                    "demo": demo_name,
                    "demo_index": int(demo_index),
                    "success": bool(success),
                    "steps_executed": int(executed),
                    "steps_in_dataset": int(count),
                })
                print(f"replay {demo_name} ({picked_index + 1}/{len(chosen)}): success={int(success)} steps={executed}", flush=True)
        finally:
            _close(env)
            _close(eval_env)
    result = {
        "schema_version": "v20m_qc_eval_wrapper_data_replay_v1",
        "dataset_id": metadata["dataset_id"],
        "selection": "50 demo indices sampled without replacement by numpy default_rng(seed=0), then sorted",
        "chunk_length": 5,
        "history": "wrapper [obs_(t-1), obs_t], reset duplicates first observation",
        "relative_pose_input": "reconstructed from EEF and object world pose; relative quaternion w >= 0",
        "demo_count": len(rows),
        "success_count": sum(row["success"] for row in rows),
        "success_rate": float(np.mean([row["success"] for row in rows])) if rows else None,
        "episodes": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "episodes"}, indent=2), flush=True)


def decode_mode(args):
    metadata = json.loads((OUT / "actions/action_metadata.json").read_text())
    normalized = np.load(OUT / "actions/absolute_actions_normalized.npy", mmap_mode="r", allow_pickle=False)
    rng = np.random.default_rng(20261118)
    indices = rng.choice(len(normalized), size=args.count, replace=False)
    wrapper_context = SimpleNamespace(
        action_min=np.asarray(metadata["action_min"], dtype=np.float32),
        action_max=np.asarray(metadata["action_max"], dtype=np.float32),
    )
    maxima = np.zeros(7, dtype=np.float64)
    norm_max = 0.0
    examples = []
    for index in indices:
        action = np.asarray(normalized[index], dtype=np.float32)
        qc = AbsoluteActionHistoryWrapper._decode_action(wrapper_context, action)
        gate = _decode_absolute(action, metadata)
        difference = np.abs(qc.astype(np.float64) - gate.astype(np.float64))
        maxima = np.maximum(maxima, difference)
        norm_max = max(norm_max, float(np.linalg.norm(difference[:6])))
        if len(examples) < 5:
            examples.append({"row": int(index), "qc": qc.tolist(), "gate": gate.tolist(), "absdiff": difference.tolist()})
    result = {
        "sample_count": int(args.count),
        "sample_seed": 20261118,
        "max_abs_difference_by_restored_dimension_xyz_rotvec_grip": maxima.tolist(),
        "max_pose_difference_l2": norm_max,
        "examples": examples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def prepare_observations_mode(args):
    env, eval_env, dataset, _ = make_env_and_datasets(ENV_NAME, robomimic_input_type="absolute")
    dataset_path = Path(_check_dataset_exists(ENV_NAME))
    output_dir = args.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    try:
        for source_key, output_name in (
            ("observations", "observations_relative_pose.npy"),
            ("next_observations", "next_observations_relative_pose.npy"),
        ):
            source = np.asarray(dataset[source_key])
            output_path = output_dir / output_name
            target = np.lib.format.open_memmap(
                output_path, mode="w+", dtype=np.float32, shape=source.shape
            )
            for start in range(0, len(source), 4096):
                stop = min(start + 4096, len(source))
                target[start:stop] = canonicalize_relative_pose(source[start:stop])
            target.flush()
            arrays[source_key] = (target, output_path)
        result = {
            "schema_version": "robomimic_v20m_relative_pose_v1",
            "dataset_id": _dataset_id(dataset_path),
            "row_count": int(len(dataset["observations"])),
            "observation_dim": int(dataset["observations"].shape[-1]),
            "row_order": "unchanged QC concatenated demo numeric order",
            "transformation": "eef-local relative xyz and xyzw quaternion reconstructed from eef/world object pose; relative quaternion w >= 0",
            "input_observations_sha256": array_content_sha256(dataset["observations"]),
            "input_next_observations_sha256": array_content_sha256(dataset["next_observations"]),
            "observations_file": arrays["observations"][1].name,
            "observations_sha256": array_content_sha256(arrays["observations"][0]),
            "next_observations_file": arrays["next_observations"][1].name,
            "next_observations_sha256": array_content_sha256(arrays["next_observations"][0]),
        }
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    finally:
        _close(env)
        _close(eval_env)


def history_mode(args):
    env, eval_env, wrapped, train_dataset, metadata, dataset_path = _setup(add_history=True)
    stack_wrapper = AbsoluteActionHistoryWrapper(
        eval_env, metadata, two_frame_history=True, canonicalize_relative_pose=True
    )
    max_abs = 0.0
    stack_only_max_abs = 0.0
    frame0_errors = []
    post_reset_errors = []
    wrapper_return_errors = []
    shifted_eef = {offset: [] for offset in (-2, -1, 0, 1, 2)}
    shifted_object = {offset: [] for offset in (-2, -1, 0, 1, 2)}
    field_errors = {name: [] for name in ("eef_pos", "eef_quat", "gripper_qpos", "relative_pos", "relative_quat", "object_world_pos", "object_world_quat")}
    field_errors_noninitial = {name: [] for name in field_errors}
    quat_angles = {name: [] for name in ("eef_quat", "relative_quat", "object_world_quat")}
    quat_angles_noninitial = {name: [] for name in quat_angles}
    quat_sign_flips = {name: 0 for name in quat_angles}
    quat_sign_flips_noninitial = {name: 0 for name in quat_angles}
    per_demo = []
    offsets = 0
    mismatch_count = 0
    postterminal_mismatch_count = 0
    postterminal_max_abs = 0.0
    active_frame_count = 0
    with h5py.File(dataset_path, "r") as source:
        names = sorted(source["data"].keys(), key=lambda name: int(name.removeprefix("demo_")))
        chosen = [0, 100, 200]
        cursor_by_name = {}
        cursor = 0
        for name in names:
            cursor_by_name[name] = cursor
            cursor += len(source[f"data/{name}/actions"])
        try:
            for demo_index in chosen:
                name = names[demo_index]
                start = cursor_by_name[name]
                count = len(source[f"data/{name}/actions"])
                demo_terminal_rows = train_dataset.terminal_locs[
                    (train_dataset.terminal_locs >= start) & (train_dataset.terminal_locs < start + count)
                ]
                active_end_row = int(demo_terminal_rows[0]) if demo_terminal_rows.size else start + count - 1
                wrapped._previous_observation = None
                stack_wrapper._previous_observation = None
                demo_max = 0.0
                demo_postterminal_max = 0.0
                first_reset_err = None
                first_mismatch = None
                demo_mismatch_count = 0
                demo_postterminal_mismatch_count = 0
                for frame in range(count):
                    row = start + frame
                    stored_current = np.asarray(train_dataset["observations"][row], dtype=np.float32)
                    stack_only_history = stack_wrapper._observation(stored_current)
                    train_history = np.asarray(train_dataset.sample(1, idxs=np.asarray([row]))["observations"][0], dtype=np.float32)
                    stack_only_error = float(np.max(np.abs(stack_only_history - train_history)))
                    stack_only_max_abs = max(stack_only_max_abs, stack_only_error)

                    # Reproduce the observation path from the evaluation environment
                    # at this saved state, then let its history wrapper append it.
                    state = np.asarray(source[f"data/{name}/states"][frame])
                    payload = converter._state_payload(source[f"data/{name}"], state) if frame == 0 else {"states": state}
                    returned = eval_env.env.env.reset_to(payload)
                    returned_flat = np.concatenate([np.asarray(returned[key], dtype=np.float32) for key in converter.OBS_KEYS])
                    eval_current = np.asarray(eval_env.env.get_observation(), dtype=np.float32)
                    wrapper_return_errors.append(float(np.max(np.abs(eval_current - returned_flat))))
                    stored_rows = train_dataset["observations"]
                    slices = {
                        "eef_pos": (slice(0, 3), False), "eef_quat": (slice(3, 7), True),
                        "gripper_qpos": (slice(7, 9), False), "relative_pos": (slice(9, 12), False),
                        "relative_quat": (slice(12, 16), True), "object_world_pos": (slice(16, 19), False),
                        "object_world_quat": (slice(19, 23), True),
                    }
                    eval_input_current = canonicalize_relative_pose(eval_current)
                    for field_name, (field_slice, is_quat) in slices.items():
                        expected_value = stored_current[field_slice].astype(np.float64)
                        actual_value = eval_input_current[field_slice].astype(np.float64)
                        field_errors[field_name].append(float(np.max(np.abs(actual_value - expected_value))))
                        if frame > 0:
                            field_errors_noninitial[field_name].append(float(np.max(np.abs(actual_value - expected_value))))
                        if is_quat:
                            expected_q = expected_value / max(np.linalg.norm(expected_value), 1e-12)
                            actual_q = actual_value / max(np.linalg.norm(actual_value), 1e-12)
                            dot = float(np.clip(np.dot(expected_q, actual_q), -1.0, 1.0))
                            quat_angles[field_name].append(float(2 * np.arccos(np.clip(abs(dot), 0.0, 1.0))))
                            if dot < 0:
                                quat_sign_flips[field_name] += 1
                            if frame > 0:
                                quat_angles_noninitial[field_name].append(float(2 * np.arccos(np.clip(abs(dot), 0.0, 1.0))))
                                if dot < 0:
                                    quat_sign_flips_noninitial[field_name] += 1
                    for shift in (-2, -1, 0, 1, 2):
                        shifted_frame = frame + shift
                        if 0 <= shifted_frame < count:
                            shifted = np.asarray(stored_rows[start + shifted_frame], dtype=np.float32)
                            shifted_eef[shift].append(float(np.linalg.norm(eval_current[:3] - shifted[:3])))
                            shifted_object[shift].append(float(np.linalg.norm(eval_current[16:19] - shifted[16:19])))
                    eval_history = wrapped._observation(eval_current)
                    error = float(np.max(np.abs(eval_history - train_history)))
                    active_row = row <= active_end_row
                    if active_row:
                        max_abs = max(max_abs, error)
                        demo_max = max(demo_max, error)
                        active_frame_count += 1
                    else:
                        postterminal_max_abs = max(postterminal_max_abs, error)
                        demo_postterminal_max = max(demo_postterminal_max, error)
                    if frame == 0:
                        frame0_errors.append(error)
                    elif active_row:
                        post_reset_errors.append(error)
                    if error > 1e-6 and active_row:
                        mismatch_count += 1
                        demo_mismatch_count += 1
                        if first_mismatch is None:
                            previous_idx = int(max(row - 1, 0))
                            if train_dataset.terminal_locs.size:
                                starts = np.concatenate(([0], train_dataset.terminal_locs[:-1] + 1))
                                demo_start = int(starts[np.searchsorted(starts, row, side="right") - 1])
                                previous_idx = max(previous_idx, demo_start)
                            first_mismatch = {
                                "frame": int(frame), "flat_row": int(row),
                                "expected_previous_flat_row": previous_idx,
                                "previous_half_max_abs": float(np.max(np.abs(eval_history[:23] - train_history[:23]))),
                                "current_half_max_abs": float(np.max(np.abs(eval_history[23:] - train_history[23:]))),
                                "eval_current_vs_stored_current_max_abs": float(np.max(np.abs(eval_current - stored_current))),
                                "stack_only_vs_training_max_abs": stack_only_error,
                                "eval_current_first_9": eval_current[:9].tolist(),
                                "stored_current_first_9": stored_current[:9].tolist(),
                                "eval_current_23": eval_input_current.tolist(),
                                "stored_current_23": stored_current.tolist(),
                            }
                    elif error > 1e-6:
                        postterminal_mismatch_count += 1
                        demo_postterminal_mismatch_count += 1
                    if frame == 0:
                        first_reset_err = error
                    offsets += 1
                per_demo.append({"demo": name, "frames_compared": int(count), "max_abs_difference": demo_max,
                                 "active_frames_through_terminal": int(active_end_row - start + 1),
                                 "postterminal_frames": int(start + count - active_end_row - 1),
                                 "postterminal_max_abs_difference": demo_postterminal_max,
                                 "reset_frame_max_abs_difference": first_reset_err,
                                 "mismatch_frames": demo_mismatch_count,
                                 "postterminal_mismatch_frames": demo_postterminal_mismatch_count,
                                 "first_mismatch": first_mismatch})
                print(f"history {name}: frames={count} max_abs={demo_max:.9g}", flush=True)
        finally:
            _close(env)
            _close(eval_env)
    result = {
        "sampled_demos": [names[index] for index in chosen],
        "frame_comparisons": offsets,
        "active_frames_through_terminal": active_frame_count,
        "postterminal_mismatch_frames": postterminal_mismatch_count,
        "postterminal_max_abs_difference": postterminal_max_abs,
        "reset_frame_max_abs_difference": float(np.max(frame0_errors)) if frame0_errors else None,
        "post_reset_max_abs_difference": float(np.max(post_reset_errors)) if post_reset_errors else None,
        "eval_wrapper_vs_reset_to_return_max_abs_difference": float(np.max(wrapper_return_errors)) if wrapper_return_errors else None,
        "frames_with_any_mismatch": mismatch_count,
        "max_abs_difference": max_abs,
        "stack_only_max_abs_difference": stack_only_max_abs,
        "shifted_state_observation_errors": {
            str(offset): {
                "eef_position_norm_m_p50_p90": [float(np.quantile(shifted_eef[offset], q)) for q in (0.5, 0.9)],
                "object_world_position_norm_m_p50_p90": [float(np.quantile(shifted_object[offset], q)) for q in (0.5, 0.9)],
                "samples": len(shifted_eef[offset]),
            }
            for offset in (-2, -1, 0, 1, 2)
        },
        "field_observation_error_max_abs_component_p50_p90_max": {
            name: [float(np.quantile(values, q)) for q in (0.5, 0.9)] + [float(np.max(values))]
            for name, values in field_errors.items()
        },
        "field_observation_error_max_abs_component_p50_p90_max_excluding_frame0": {
            name: [float(np.quantile(values, q)) for q in (0.5, 0.9)] + [float(np.max(values))]
            for name, values in field_errors_noninitial.items()
        },
        "quaternion_geodesic_error_radians_p50_p90_max": {
            name: [float(np.quantile(values, q)) for q in (0.5, 0.9)] + [float(np.max(values))]
            for name, values in quat_angles.items()
        },
        "quaternion_geodesic_error_radians_p50_p90_max_excluding_frame0": {
            name: [float(np.quantile(values, q)) for q in (0.5, 0.9)] + [float(np.max(values))]
            for name, values in quat_angles_noninitial.items()
        },
        "quaternion_negative_dot_frames": quat_sign_flips,
        "quaternion_negative_dot_frames_excluding_frame0": quat_sign_flips_noninitial,
        "history_comparison_tolerance": 1e-6,
        "evaluation_wrapper_and_training_batch_equal": bool(max_abs <= 1e-6),
        "relative_pose_reconstructed_from_world_fields": True,
        "per_demo": per_demo,
        "rule": "For each demo compare reset and all states through its first terminal row; separately count trailing HDF5 rows after termination, which evaluation never observes",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def policy_mode(args):
    from agents import agents
    from utils.flax_utils import restore_agent_with_file

    flags = json.loads((RUN_DIR / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    env, eval_env, wrapped, train_dataset, metadata, _ = _setup(
        add_history=True,
        canonicalize_relative_pose_input=bool(flags.get("robomimic_canonicalize_relative_pose", False)),
    )
    try:
        example = train_dataset.sample(())
        agent = agents[config["agent_name"]].create(0, example["observations"], example["actions"], config)
        agent = restore_agent_with_file(agent, args.checkpoint)
        action_size = int(example["actions"].shape[-1] * config["horizon_length"])
        distances = []
        rows = []
        for seed in range(args.seeds):
            observation, _ = wrapped.reset(options={"seed": seed})
            key = jax.random.PRNGKey(seed)
            noise = jax.random.normal(key, (action_size,))
            action_chunk = np.asarray(jax.device_get(agent.compute_flow_actions(
                jnp.asarray(observation, dtype=jnp.float32), jnp.asarray(noise, dtype=jnp.float32)
            )), dtype=np.float32).reshape(config["horizon_length"], -1)
            action_chunk = np.clip(action_chunk, -1.0, 1.0)
            restored = wrapped._decode_action(action_chunk[0])
            current = np.asarray(observation[-23:], dtype=np.float64)
            distance = float(np.linalg.norm(restored[:3].astype(np.float64) - current[:3]))
            distances.append(distance)
            rows.append({"seed": seed, "current_eef_xyz": current[:3].tolist(),
                         "goal_eef_xyz": restored[:3].tolist(), "distance_m": distance,
                         "first_action_normalized": action_chunk[0].tolist()})
            print(f"seed={seed} goal_eef_distance_m={distance:.6f}", flush=True)
        result = {
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_step": 175000,
            "bc_sampling": "single unscored candidate; fixed PRNGKey(seed), as QC bc_only path",
            "distance_m_p50": float(np.quantile(distances, 0.5)),
            "distance_m_max": float(np.max(distances)),
            "episodes": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "episodes"}, indent=2), flush=True)
    finally:
        _close(env)
        _close(eval_env)
    del agent, env, eval_env, wrapped, train_dataset
    gc.collect()
    jax.clear_caches()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, function in (("replay", replay_mode), ("controller", controller_mode),
                           ("decode", decode_mode), ("history", history_mode), ("policy", policy_mode)):
        command = sub.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name == "replay":
            command.add_argument("--demos", type=int, default=50)
        elif name == "decode":
            command.add_argument("--count", type=int, default=1000)
        elif name == "policy":
            command.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
            command.add_argument("--seeds", type=int, default=10)
        command.set_defaults(function=function)
    prepare = sub.add_parser("prepare-observations")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.set_defaults(function=prepare_observations_mode)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.function(args)


if __name__ == "__main__":
    main()
