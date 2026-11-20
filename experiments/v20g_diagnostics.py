#!/usr/bin/env python3
"""Memory-capped v2.0g robomimic graph diagnostics with Square settling."""

from __future__ import annotations

import argparse
import dataclasses
import json
import hashlib
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from experiments.v19_memory import RSSWatch
from graphcritic.bridges.robomimic_events import (
    OBJECT_REL_POS, WINDOW, object_cell, object_world_pose,
    object_world_pose_from_block, quaternion_angle, rotate_vector_xyzw,
    settling_movement_nodes,
)
from graphcritic.bridges.single_object_graph import LAMBDA_T, TAU_MAX, physical_tau, select_discount
from graphcritic.io import load_targets, save_targets
from graphcritic.types import TargetSet
from graphcritic.envs.robomimic import RobomimicMH, load_robomimic_mh
from experiments.v08_runtime import (
    DEFAULT_COMPONENT_DIM, DEFAULT_COMPONENTS, DEFAULT_ENCODER_WIDTHS,
    DEFAULT_PROJECTOR_WIDTHS, initialize_train_state, make_distance_predictor,
    load_quasimetric_checkpoint, make_quasimetric_model, make_train_step,
    save_quasimetric_checkpoint,
    _jax_modules,
)


QC_OBS_ORDER = (
    ("robot0_eef_pos", "obs[0:3]", 3),
    ("robot0_eef_quat", "obs[3:7]", 4),
    ("robot0_gripper_qpos", "obs[7:9]", 2),
    ("object", "obs[9:23]", 14),
)
SKILLS = ("better", "okay", "worse")
SKILL_IDS = {name: index for index, name in enumerate(SKILLS)}


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_decode(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _decode(value.item())
    return value


def _env_args(value):
    decoded = _decode(value)
    return json.loads(decoded) if isinstance(decoded, str) else decoded


def _dataset_path(task: str) -> Path:
    return Path.home() / ".robomimic" / task / "mh" / "low_dim_v15.hdf5"


def _output(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20g"


def _v20f_input(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20f"


def _quaternion_order(task: str) -> str:
    path = _v20f_input(task) / "pose_validation.json"
    if not path.is_file():
        raise RuntimeError(f"pose validation is required before using {task} world poses")
    validation = json.loads(path.read_text(encoding="utf-8"))
    if not validation.get("gate", {}).get("passed", False):
        raise RuntimeError(f"{task} object-pose validation did not pass")
    order = validation.get("selected_quaternion_order")
    if order not in {"xyzw", "wxyz"}:
        raise ValueError(f"unsupported stored world quaternion order: {order}")
    return str(order)


def _canonicalize_world_quaternion(data: RobomimicMH, order: str) -> RobomimicMH:
    """Put validated stored object world quaternions in the graph's xyzw form."""
    if order == "wxyz":
        for values in (data.observations, data.next_observations):
            raw = values[:, 19:23].copy()
            values[:, 19:23] = raw[:, [1, 2, 3, 0]]
    elif order != "xyzw":
        raise ValueError(f"unsupported quaternion order: {order}")
    return data


def _load_validated_data(task: str) -> RobomimicMH:
    data = load_robomimic_mh(task)
    return _canonicalize_world_quaternion(data, _quaternion_order(task))


def _demo_skill(source: h5py.File, demos: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for skill in SKILLS:
        for raw in source[f"mask/{skill}"][:]:
            name = _decode(raw)
            if name in mapping:
                raise ValueError(f"demo {name} appears in multiple skill masks")
            mapping[str(name)] = skill
    if set(mapping) != set(demos):
        raise ValueError("worker skill masks do not partition demos")
    return mapping


def stage_contract(task: str, watch: RSSWatch) -> dict:
    path = _dataset_path(task)
    output = _output(task)
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "r") as source:
        data = source["data"]
        demos = sorted(data.keys(), key=lambda name: int(name.removeprefix("demo_")))
        skill_by_demo = _demo_skill(source, demos)
        selected = []
        for skill in SKILLS:
            ids = [name for name in demos if skill_by_demo[name] == skill]
            selected.append(ids[0])

        env_args = _env_args(data.attrs.get("env_args", "{}"))
        sample_data = []
        early_jump_demo_count = 0
        early_jump_count = 0
        total_demos = 0
        for demo_name in demos:
            obs_group = data[f"{demo_name}/obs"]
            obj = object_world_pose_from_block(np.asarray(obs_group["object"], dtype=np.float64))
            n = len(obj)
            early = min(n, 10)
            # Exclude frame 0's known pre-initialization value from the early
            # physical-jump statistic.
            jumps = np.linalg.norm(np.diff(obj[1:early, :3], axis=0), axis=1) > 0.05
            demo_has_jump = bool(np.any(jumps))
            early_jump_demo_count += int(demo_has_jump)
            early_jump_count += int(np.count_nonzero(jumps))
            total_demos += 1

        for demo_name in selected:
            obs_group = data[f"{demo_name}/obs"]
            keys = sorted(obs_group.keys())
            shapes = {key: list(obs_group[key].shape) for key in keys}
            n = len(obs_group["robot0_eef_pos"])
            mid = sorted({int(round((n - 1) * k / 6.0)) for k in range(1, 6)})
            frames = list(range(min(10, n))) + [frame for frame in mid if frame >= 10]
            rows = []
            eef = np.asarray(obs_group["robot0_eef_pos"])
            object_pose = object_world_pose_from_block(np.asarray(obs_group["object"]))
            for frame in frames:
                rows.append({
                    "frame": int(frame),
                    "robot0_eef_pos": np.asarray(eef[frame], dtype=np.float64).tolist(),
                    "object_world_pose": np.asarray(object_pose[frame], dtype=np.float64).tolist(),
                })
            sample_data.append({
                "demo": demo_name,
                "skill": skill_by_demo[demo_name],
                "length": int(n),
                "obs_keys": keys,
                "obs_shapes": shapes,
                "sampled_frames": rows,
            })

        result = {
            "task": task,
            "dataset_path": str(path.resolve()),
            "dataset_sha256": _sha256(path),
            "demo_count": total_demos,
            "data_attrs": {str(k): _decode(v) for k, v in data.attrs.items()},
            "env_args": env_args,
            "qc_observation_concatenation": [
                {"hdf5_key": key, "qc_slice": slice_name, "dimension": dim}
                for key, slice_name, dim in QC_OBS_ORDER
            ],
            "samples": sample_data,
            "first_10_frame_jumps_over_5cm": {
                "demos_with_at_least_one_jump": early_jump_demo_count,
                "demo_fraction": early_jump_demo_count / total_demos,
                "jump_transitions": early_jump_count,
                "transitions_checked": total_demos * 8,
            },
        }
    watch.set_counts(state_count=total_demos, queue_size=0)
    target = output / "data_contract.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _qc_alignment(data: RobomimicMH) -> dict:
    from envs.robomimic_utils import get_dataset, make_env

    env = make_env(data.env_name, seed=0)
    try:
        qc = get_dataset(env, data.env_name)
    finally:
        env.close()
    checks = {
        "observations": np.array_equal(np.asarray(qc["observations"], dtype=np.float32), data.observations),
        "next_observations": np.array_equal(np.asarray(qc["next_observations"], dtype=np.float32), data.next_observations),
        "actions": np.array_equal(np.asarray(qc["actions"], dtype=np.float32), data.actions),
        "rewards": np.array_equal(np.asarray(qc["rewards"], dtype=np.float32).reshape(-1), data.rewards),
        "terminals": np.array_equal(np.asarray(qc["terminals"], dtype=bool).reshape(-1), data.terminals),
        "masks": np.array_equal(
            np.asarray(qc["masks"], dtype=np.float32).reshape(-1),
            1.0 - data.terminals.astype(np.float32),
        ),
    }
    return {
        "row_count": int(len(data.observations)),
        "qc_row_count": int(len(qc["observations"])),
        "checks": checks,
        "passed": bool(all(checks.values())),
    }


def stage_pose_validation(task: str, watch: RSSWatch) -> dict:
    """Validate corrected world-pose slices against MuJoCo body poses."""
    from robomimic.utils import env_utils as EnvUtils
    from robomimic.utils import file_utils as FileUtils
    from robomimic.utils import obs_utils as ObsUtils

    path = _dataset_path(task)
    body_stem = "Can" if task == "can" else "SquareNut"
    ObsUtils.initialize_obs_modality_mapping_from_dict({
        "low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"],
    })
    rng = np.random.default_rng(0)
    with h5py.File(path, "r") as source:
        data_group = source["data"]
        demos = sorted(data_group.keys(), key=lambda name: int(name.removeprefix("demo_")))
        selected_ids = np.sort(rng.choice(len(demos), size=20, replace=False))
        metadata = FileUtils.get_env_metadata_from_dataset(str(path))
        env = EnvUtils.create_env_from_metadata(
            env_meta=metadata, render=False, render_offscreen=False,
        )
        samples = []
        position_errors = []
        quat_errors_by_order = {"xyzw": [], "wxyz": []}
        relative_errors = {
            "raw_world_object_minus_eef": [],
            "eef_frame_eef_to_object": [],
            "eef_frame_object_to_eef": [],
        }
        resolved_body_name = None
        try:
            for sample_id, demo_index in enumerate(selected_ids):
                demo_name = demos[int(demo_index)]
                group = data_group[demo_name]
                obs_group = group["obs"]
                states = group["states"]
                available = min(10, len(states) - 1, len(obs_group["object"]) - 1)
                frames = list(range(1, available + 1))
                if not frames:
                    continue
                model_file = _decode(group.attrs["model_file"])
                episode_meta = group.attrs.get("ep_meta")
                for frame_offset, frame in enumerate(frames):
                    payload = {"states": np.asarray(states[frame])}
                    if frame_offset == 0:
                        payload["model"] = model_file
                        if episode_meta is not None:
                            payload["ep_meta"] = episode_meta
                    # reset_to handles model replacement for the first frame of
                    # each demonstration and state restore + forward thereafter.
                    sim_obs = env.reset_to(payload)
                    sim = env.env.sim
                    resolved_body_name, body_id = _object_body_id(sim.model, body_stem)
                    sim_pos = np.asarray(sim.data.body_xpos[body_id], dtype=np.float64).copy()
                    sim_quat_wxyz = np.asarray(sim.data.body_xquat[body_id], dtype=np.float64).copy()
                    raw_obj = np.asarray(obs_group["object"][frame], dtype=np.float64)
                    saved_pose = object_world_pose_from_block(raw_obj)
                    position_error = float(np.linalg.norm(saved_pose[:3] - sim_pos))
                    position_errors.append(position_error)
                    q_xyzw = sim_quat_wxyz[[1, 2, 3, 0]]
                    q_wxyz = sim_quat_wxyz
                    quat_errors_by_order["xyzw"].append(float(quaternion_angle(saved_pose[3:7], q_xyzw)))
                    quat_errors_by_order["wxyz"].append(float(quaternion_angle(saved_pose[3:7], q_wxyz)))

                    # Report-only check of object[0:3] as a gripper-frame
                    # relative translation. Use the simulator's EEF readout and
                    # rotation, and compare both signs / the world vector.
                    eef_pos = np.asarray(sim_obs["robot0_eef_pos"], dtype=np.float64)
                    eef_quat = np.asarray(sim_obs["robot0_eef_quat"], dtype=np.float64)
                    world_eef_to_obj = sim_pos - eef_pos
                    eef_quat /= max(float(np.linalg.norm(eef_quat)), 1e-12)
                    inverse_eef = eef_quat.copy()
                    inverse_eef[:3] *= -1.0
                    local_eef_to_obj = rotate_vector_xyzw(inverse_eef, world_eef_to_obj)
                    relative = raw_obj[:3]
                    relative_errors["raw_world_object_minus_eef"].append(
                        float(np.linalg.norm(relative - world_eef_to_obj))
                    )
                    relative_errors["eef_frame_eef_to_object"].append(
                        float(np.linalg.norm(relative - local_eef_to_obj))
                    )
                    relative_errors["eef_frame_object_to_eef"].append(
                        float(np.linalg.norm(relative + local_eef_to_obj))
                    )
                    samples.append({
                        "demo": demo_name, "demo_id": int(demo_index), "frame": int(frame),
                        "saved_world_position": saved_pose[:3].tolist(),
                        "sim_body_world_position": sim_pos.tolist(),
                        "position_error_m": position_error,
                        "saved_world_quaternion": saved_pose[3:7].tolist(),
                        "sim_body_quaternion_wxyz": sim_quat_wxyz.tolist(),
                        "quaternion_error_xyzw_rad": quat_errors_by_order["xyzw"][-1],
                        "quaternion_error_wxyz_rad": quat_errors_by_order["wxyz"][-1],
                    })
                watch.set_counts(state_count=len(samples), queue_size=0)
                watch.check()
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()
        chosen_order = min(
            quat_errors_by_order,
            key=lambda order: float(np.max(quat_errors_by_order[order])) if quat_errors_by_order[order] else float("inf"),
        )
        q_stats = {
            order: {
                "p50_deg": float(np.rad2deg(np.quantile(values, 0.50))),
                "p90_deg": float(np.rad2deg(np.quantile(values, 0.90))),
                "max_deg": float(np.rad2deg(np.max(values))),
            }
            for order, values in quat_errors_by_order.items()
        }
        relative_stats = {
            label: {
                "p50_mm": float(np.quantile(values, 0.50) * 1000.0),
                "p90_mm": float(np.quantile(values, 0.90) * 1000.0),
                "p99_mm": float(np.quantile(values, 0.99) * 1000.0),
            }
            for label, values in relative_errors.items()
        }
        max_position = float(np.max(position_errors)) if position_errors else float("inf")
        max_quat_deg = q_stats[chosen_order]["max_deg"] if samples else float("inf")
        result = {
            "task": task,
            "dataset_path": str(path.resolve()),
            "selected_demo_ids_seed0": selected_ids.tolist(),
            "selected_demo_count": int(len(selected_ids)),
            "frames_per_demo": "1 through 10 (up to available state/obs length)",
            "sample_count": int(len(samples)),
            "simulator_body_name": resolved_body_name,
            "saved_world_position_slice": "QC obs[16:19] = object[7:10]",
            "saved_world_quaternion_slice": "QC obs[19:23] = object[10:14]",
            "position_error_mm_p50_p90_max": [
                float(np.quantile(position_errors, 0.50) * 1000.0),
                float(np.quantile(position_errors, 0.90) * 1000.0),
                max_position * 1000.0,
            ] if position_errors else [None, None, None],
            "quaternion_order_stats": q_stats,
            "selected_quaternion_order": chosen_order,
            "relative_translation_hypothesis_errors": relative_stats,
            "samples": samples,
            "gate": {"max_position_error_m_lt": 0.001, "max_quaternion_error_deg_lt": 1.0,
                     "position_passed": bool(max_position < 0.001),
                     "quaternion_passed": bool(max_quat_deg < 1.0),
                     "passed": bool(max_position < 0.001 and max_quat_deg < 1.0)},
        }
    output = _output(task)
    output.mkdir(parents=True, exist_ok=True)
    (output / "pose_validation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    watch.set_counts(state_count=len(samples), queue_size=0)
    return result


def _object_body_id(model, body_stem: str) -> tuple[str, int]:
    """Find the object root body after a demo-specific model has been loaded."""
    try:
        names = [_decode(value) for value in model.body_names]
    except (AttributeError, TypeError):
        names = []
    names = [str(name) for name in names]
    exact = [body_stem, f"{body_stem}_main"]
    candidates = exact + [
        name for name in names
        if body_stem.lower() in name.lower() and "main" in name.lower()
    ] + [name for name in names if body_stem.lower() in name.lower()]
    for candidate in dict.fromkeys(candidates):
        try:
            body_id = int(model.body_name2id(candidate))
        except (KeyError, ValueError, TypeError):
            continue
        if body_id > 0:
            return candidate, body_id
    raise RuntimeError(f"could not resolve {body_stem} body; model contains {names}")


def _demo_move_nodes(obs: np.ndarray) -> tuple[int | None, list[int]]:
    """Movement frame and stationary pre-movement chunk-boundary nodes."""
    values = np.asarray(obs, dtype=np.float64)
    object_pose = object_world_pose(values)
    position = object_pose[:, :3]
    quat = object_pose[:, 3:7]
    first_move = None
    # Frame 0 is the known pre-initialization pose. Scan each five-transition
    # window with its first frame at index 1 or later.
    for end in range(1 + WINDOW, len(values)):
        start = end - WINDOW
        if np.linalg.norm(position[end] - position[start]) >= 0.005:
            first_move = end
            break

    pre_nodes: list[int] = []
    # Potential candidates are chunk-boundary nodes. Their full five-transition
    # window must begin after frame 0 and end strictly before first movement.
    for end in range(WINDOW, len(values), WINDOW):
        start = end - WINDOW
        if start < 1 or first_move is None or end >= first_move:
            continue
        pos_span = float(np.max(np.linalg.norm(position[start:end + 1] - position[start], axis=1)))
        rot_span = float(np.max(quaternion_angle(
            np.broadcast_to(quat[start], quat[start:end + 1].shape), quat[start:end + 1]
        )))
        if pos_span < 0.003 and rot_span < np.deg2rad(3.0):
            pre_nodes.append(end)
    return first_move, pre_nodes


def stage_s1(task: str, watch: RSSWatch) -> dict:
    data = load_robomimic_mh(task)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    alignment = _qc_alignment(data)
    validation_path = _v20f_input(task) / "pose_validation.json"
    if not validation_path.is_file():
        raise RuntimeError("v2.0f pose validation must run before S1")
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if not validation.get("gate", {}).get("passed", False):
        raise RuntimeError("v2.0f simulator pose validation failed; S1 is stopped")
    _canonicalize_world_quaternion(data, validation["selected_quaternion_order"])
    demo_rows = []
    for demo_id, demo_name in enumerate(data.demo_names):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = data.observations[lo:hi]
        settling_frame, first_move, pre_nodes = settling_movement_nodes(
            obs, enabled=(task == "square"),
        )
        success = np.flatnonzero(data.rewards[lo:hi] > 0.0)
        demo_rows.append({
            "demo_id": demo_id,
            "demo_name": demo_name,
            "skill": SKILLS[int(data.demo_skill[demo_id])],
            "length": int(hi - lo),
            "settling_frame": settling_frame,
            "first_move_frame": first_move,
            "pre_move_node_count": int(len(pre_nodes)),
            "pre_move_node_frames": pre_nodes,
            "first_success_frame": int(success[0]) if len(success) else int(hi - lo),
            "success_detected": bool(len(success)),
        })
    detected = [row for row in demo_rows if row["first_move_frame"] is not None]
    by_skill = {}
    for skill in SKILLS:
        rows = [row for row in demo_rows if row["skill"] == skill]
        moves = [row["first_move_frame"] for row in rows if row["first_move_frame"] is not None]
        settles = [row["settling_frame"] for row in rows if row["settling_frame"] is not None]
        by_skill[skill] = {
            "demo_count": len(rows),
            "first_move_detected": len(moves),
            "first_move_frame_p10_p50_p90": [float(x) for x in np.quantile(moves, [0.1, 0.5, 0.9])] if moves else None,
            "settling_frame_p10_p50_p90": [float(x) for x in np.quantile(settles, [0.1, 0.5, 0.9])] if settles else None,
            "pre_move_node_count_per_demo_p10_p50_p90": [
                float(x) for x in np.quantile([row["pre_move_node_count"] for row in rows], [0.1, 0.5, 0.9])
            ],
        }
    count = len(demo_rows)
    coverage = len(detected) / count if count else 0.0
    result = {
        "task": task,
        "dataset_id": data.dataset_id,
        "dataset_sha256": _sha256(data.path),
        "demo_count": count,
        "transition_alignment": alignment,
        "pose_validation_gate_passed": bool(validation["gate"]["passed"]),
        "movement_rule": {
            "ignored_initial_frames": [0],
            "square_settling_enabled": task == "square",
            "settling_definition": "first frame >=1 whose following five-transition window has position span <3 mm and pose span <3 degrees" if task == "square" else None,
            "chunk_window_transitions": WINDOW,
            "position_stationary_threshold_m": 0.003,
            "orientation_stationary_threshold_deg": 3.0,
            "first_move_threshold_m": 0.005,
            "first_move_scan": "first five-transition window starting at or after settling_frame" if task == "square" else "sliding five-transition windows whose first frame is at least 1",
            "pre_move_candidate_windows": "stationary trailing windows on five-frame chunk boundaries, wholly within [settling_frame, first_move)" if task == "square" else "five-transition trailing windows at chunk boundaries, first frame at least 1",
        },
        "first_move_detected": len(detected),
        "first_move_detection_rate": coverage,
        "pre_move_source_candidate_excluded_demos": [row["demo_id"] for row in demo_rows if row["first_move_frame"] is None],
        "pre_move_node_count_per_demo_p10_p50_p90": [
            float(x) for x in np.quantile([row["pre_move_node_count"] for row in demo_rows], [0.1, 0.5, 0.9])
        ],
        "settling_frame_p10_p50_p90": (
            [float(x) for x in np.quantile([row["settling_frame"] for row in demo_rows if row["settling_frame"] is not None], [0.1, 0.5, 0.9])]
            if task == "square" and any(row["settling_frame"] is not None for row in demo_rows) else None
        ),
        "by_skill": by_skill,
        "demos": demo_rows,
        "gate_passed": bool(alignment["passed"] and coverage >= 0.80),
    }
    output = _output(task)
    output.mkdir(parents=True, exist_ok=True)
    (output / "s1_movement.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _v20f_output(task: str) -> Path:
    return _output(task)


def _canonical_window(obs: np.ndarray, row: int) -> np.ndarray:
    values = np.asarray(obs, dtype=np.float64)
    start = max(0, int(row) - WINDOW + 1)
    frames = values[start:int(row) + 1, :9].copy()
    if len(frames) < WINDOW:
        frames = np.concatenate((np.repeat(frames[:1], WINDOW - len(frames), axis=0), frames), axis=0)
    quat = frames[:, 3:7]
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
    quat *= np.where(quat[:, 3:4] < 0.0, -1.0, 1.0)
    frames[:, 3:7] = quat
    return frames.reshape(-1)


def _robot_frame_features(obs: np.ndarray) -> np.ndarray:
    """10D EEF xyz, first two rotation-matrix columns, and gripper opening."""
    values = np.asarray(obs, dtype=np.float64)
    if values.shape[-1] != 23:
        raise ValueError("robomimic observations must have width 23")
    q = values[..., 3:7]
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = np.moveaxis(q, -1, 0)
    # Rotation matrix columns 0 and 1, flattened column-wise.
    rot6 = np.stack((
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w),
        2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w),
    ), axis=-1)
    opening = values[..., 7] - values[..., 8]
    return np.concatenate((values[..., :3], rot6, opening[..., None]), axis=-1).astype(np.float32)


def _normalized_robot_window(frames: np.ndarray, metadata: dict) -> np.ndarray:
    values = np.asarray(frames, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 23 or len(values) == 0:
        raise ValueError("robot window frames must have shape (T,23)")
    values = values[-WINDOW:]
    if len(values) < WINDOW:
        values = np.concatenate((np.repeat(values[:1], WINDOW - len(values), axis=0), values), axis=0)
    features = _robot_frame_features(values)
    mean = np.asarray(metadata["state_mean"], dtype=np.float32)
    std = np.asarray(metadata["state_std"], dtype=np.float32)
    return ((features - mean) / std).reshape(1, WINDOW * features.shape[-1]).astype(np.float32)


def _dtheta_window_for_demo(data: RobomimicMH, node: dict, metadata: dict) -> np.ndarray:
    frames = data.observations[int(node["lo"]):int(node["hi"])]
    end = int(node["frame"])
    start = max(0, end - WINDOW + 1)
    return _normalized_robot_window(frames[start:end + 1], metadata)


def _train_dtheta(task: str, watch: RSSWatch) -> dict:
    """Train the v0.8 QRL+IQE robot-window model for 20k updates."""
    data = _load_validated_data(task)
    heldout_better = np.flatnonzero(data.demo_skill == SKILL_IDS["better"])
    rng = np.random.default_rng(0)
    heldout_better = np.sort(rng.choice(
        heldout_better, size=max(1, int(round(0.10 * len(heldout_better)))), replace=False,
    ))
    total_heldout = max(1, int(round(0.10 * len(data.demo_names))))
    remaining = np.setdiff1d(np.arange(len(data.demo_names)), heldout_better)
    extra = np.sort(rng.choice(remaining, size=max(0, total_heldout - len(heldout_better)), replace=False))
    heldout_demos = np.sort(np.concatenate((heldout_better, extra))).astype(np.int64)
    train_demos = np.setdiff1d(np.arange(len(data.demo_names)), heldout_demos, assume_unique=True)
    train_mask = np.isin(data.source_demo, train_demos)
    heldout_mask = np.isin(data.source_demo, heldout_demos)
    frame = _robot_frame_features(data.observations)
    terminal_rows = np.asarray([int(hi) - 1 for hi in data.demo_offsets[1:]], dtype=np.int64)
    terminal_features = _robot_frame_features(data.next_observations[terminal_rows])
    train_terminal_mask = np.isin(data.source_demo[terminal_rows], train_demos)
    norm_pool = np.concatenate((frame[train_mask], terminal_features[train_terminal_mask]), axis=0)
    state_mean = np.mean(norm_pool, axis=0, dtype=np.float64).astype(np.float32)
    state_std = np.maximum(np.std(norm_pool, axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    normalized = ((frame - state_mean) / state_std).astype(np.float32)
    normalized_terminal = ((terminal_features - state_mean) / state_std).astype(np.float32)

    n = len(data.observations)
    terminal_index = {int(row): n + i for i, row in enumerate(terminal_rows)}
    state_windows = np.empty((n + len(terminal_rows), WINDOW * 10), dtype=np.float32)
    next_indices = np.empty(n, dtype=np.int32)
    constraint_next = np.full(n, -1, dtype=np.int32)
    constraint_rows: list[int] = []
    heldout_constraint_rows: list[int] = []
    heldout_constraint_targets: list[int] = []
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:], strict=True)):
        lo, hi = int(lo_raw), int(hi_raw)
        local = normalized[lo:hi]
        length = hi - lo
        final_next = normalized_terminal[demo_id]
        sequence = np.concatenate((local, final_next[None, :]), axis=0)
        for t in range(length + 1):
            start = max(0, t - WINDOW + 1)
            segment = sequence[start:t + 1]
            if len(segment) < WINDOW:
                segment = np.concatenate((np.repeat(segment[:1], WINDOW - len(segment), axis=0), segment), axis=0)
            global_index = lo + t if t < length else terminal_index[hi - 1]
            state_windows[global_index] = segment.reshape(-1)
        for t in range(length):
            row = lo + t
            next_indices[row] = lo + t + 1 if t + 1 < length else terminal_index[hi - 1]
            endpoint = t + WINDOW
            if endpoint <= length:
                target = lo + endpoint if endpoint < length else terminal_index[hi - 1]
                constraint_next[row] = target
                if train_mask[row]:
                    constraint_rows.append(row)
                elif heldout_mask[row]:
                    heldout_constraint_rows.append(row)
                    heldout_constraint_targets.append(target)

    train_rows = np.flatnonzero(train_mask).astype(np.int32)
    constraint_rows_arr = np.asarray(constraint_rows, dtype=np.int32)
    if not len(train_rows) or not len(constraint_rows_arr) or not heldout_constraint_rows:
        raise RuntimeError("v2.0f d_theta split has empty training or held-out chunk rows")
    model = make_quasimetric_model(
        encoder_widths=DEFAULT_ENCODER_WIDTHS,
        projector_widths=DEFAULT_PROJECTOR_WIDTHS,
        n_components=DEFAULT_COMPONENTS,
        component_dim=DEFAULT_COMPONENT_DIM,
        activation="gelu", layernorm=True,
    )
    update, primal_optimizer, dual_optimizer = make_train_step(
        model, batch_size=4096, epsilon=1.25, learning_rate=5e-4,
        lambda_learning_rate=1e-2, grad_clip=1.0, dual="adam",
        constraint_horizon=WINDOW,
    )
    jax, jnp, _, _, _ = _jax_modules()
    params, primal_state, raw_lambda, dual_state, key = initialize_train_state(
        model, seed=0, input_dim=WINDOW * 10,
        primal_optimizer=primal_optimizer, dual_optimizer=dual_optimizer,
    )
    states_jax = jnp.asarray(state_windows)
    next_jax = jnp.asarray(next_indices)
    train_jax = jnp.asarray(train_rows)
    chunks_jax = jnp.asarray(constraint_rows_arr)
    constraint_map_jax = jnp.asarray(constraint_next)
    out = _output(task) / "dtheta"
    out.mkdir(parents=True, exist_ok=True)
    history_path = out / "training.jsonl"
    started = time.perf_counter()
    with history_path.open("w", encoding="utf-8") as history:
        for step in range(1, 20_001):
            params, primal_state, raw_lambda, dual_state, key, metrics = update(
                params, primal_state, raw_lambda, dual_state, key,
                states_jax, next_jax, train_jax, chunks_jax, constraint_map_jax,
            )
            if step % 1000 == 0 or step == 20_000:
                record = {"step": step, "elapsed_seconds": time.perf_counter() - started,
                          "lambda": float(jax.device_get(jax.nn.softplus(raw_lambda))),
                          **{name: float(jax.device_get(value)) for name, value in metrics.items()}}
                history.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                history.flush()
            if step % 100 == 0:
                watch.set_counts(state_count=step, queue_size=0)
                watch.check()
    checkpoint = out / "step_020000"
    metadata = {
        "schema_version": "robomimic_v20f_robot_window_dtheta_v08",
        "dataset_id": data.dataset_id,
        "task": task,
        "input_dim": WINDOW * 10,
        "frame_dim": 10,
        "window": WINDOW,
        "constraint_horizon": WINDOW,
        "state_mean": state_mean.tolist(),
        "state_std": state_std.tolist(),
        "encoder_widths": list(DEFAULT_ENCODER_WIDTHS),
        "projector_widths": list(DEFAULT_PROJECTOR_WIDTHS),
        "n_components": DEFAULT_COMPONENTS,
        "component_dim": DEFAULT_COMPONENT_DIM,
        "activation": "gelu",
        "layernorm": True,
        "iqe_head": "maxmean",
        "learning_rate": 5e-4,
        "dual": "adam",
        "dual_learning_rate": 1e-2,
        "epsilon": 1.25,
        "batch_size": 4096,
        "steps": 20_000,
        "seed": 0,
        "heldout_demo_ids": heldout_demos.tolist(),
        "heldout_better_demo_ids": heldout_better.tolist(),
        "feature_definition": "eef xyz, first two rotation matrix columns from xyzw quaternion, gripper q0-q1; normalized per frame; flattened trailing window of five",
    }
    save_quasimetric_checkpoint(checkpoint, params, metadata)
    predict = make_distance_predictor(model, params, batch_size=4096)
    heldout_rows = np.asarray(heldout_constraint_rows, dtype=np.int64)
    heldout_targets = np.asarray(heldout_constraint_targets, dtype=np.int64)
    distances = predict(state_windows[heldout_rows], state_windows[heldout_targets])
    f3 = {
        "n_heldout_chunks": int(len(distances)),
        "constraint_horizon": WINDOW,
        "epsilon": 1.25,
        "violation_threshold": WINDOW + 1.25,
        "violation_fraction": float(np.mean(distances > WINDOW + 1.25)),
        "distance_p50_p90": [float(np.quantile(distances, 0.5)), float(np.quantile(distances, 0.9))],
    }
    result = {
        "task": task, "dataset_id": data.dataset_id,
        "train_demo_count": int(len(train_demos)), "heldout_demo_count": int(len(heldout_demos)),
        "train_transition_count": int(len(train_rows)), "train_chunk_count": int(len(constraint_rows_arr)),
        "steps": 20_000, "elapsed_seconds": time.perf_counter() - started,
        "checkpoint": str(checkpoint), "f3_heldout_chunk_violation": f3,
        "config": metadata,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _v2_rates(data: RobomimicMH, s1: dict) -> dict[str, float | int]:
    position_rates: list[np.ndarray] = []
    rotation_rates: list[np.ndarray] = []
    grip_rates: list[np.ndarray] = []
    for record in s1["demos"]:
        first = record["first_move_frame"]
        if first is None:
            continue
        demo_id = int(record["demo_id"])
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
        end = min(int(first), len(obs) - 1)
        first_frame = int(record.get("settling_frame") or 1)
        if end <= first_frame:
            continue
        # Frame 0 is pre-initialization; Square additionally starts its
        # reference-rate estimate at the stable pose.
        left = obs[first_frame:max(first_frame, end - 1), :]
        right = obs[first_frame + 1:end, :]
        if not len(left):
            continue
        position_rates.append(np.linalg.norm(right[:, :3] - left[:, :3], axis=1))
        rotation_rates.append(quaternion_angle(right[:, 3:7], left[:, 3:7]))
        left_opening = left[:, 7] - left[:, 8]
        right_opening = right[:, 7] - right[:, 8]
        grip_rates.append(np.abs(right_opening - left_opening))
    floor = 1e-8
    if not position_rates:
        return {
            "v_ref_m_per_frame_p75": floor,
            "omega_ref_rad_per_frame_p75": floor,
            "g_ref_opening_per_frame_p75": floor,
            "pre_move_transition_count": 0,
        }
    pos = np.concatenate(position_rates)
    rot = np.concatenate(rotation_rates)
    grip = np.concatenate(grip_rates)
    return {
        "v_ref_m_per_frame_p75": max(float(np.quantile(pos, 0.75)), floor),
        "omega_ref_rad_per_frame_p75": max(float(np.quantile(rot, 0.75)), floor),
        "g_ref_opening_per_frame_p75": max(float(np.quantile(grip, 0.75)), floor),
        "pre_move_transition_count": int(len(pos)),
    }


def _reset_observations(env_name: str, count: int = 50,
                        quaternion_order: str = "xyzw") -> np.ndarray:
    from envs.robomimic_utils import make_env

    env = make_env(env_name, seed=0)
    rows = []
    try:
        for seed in range(count):
            env.seed(seed)
            obs, _ = env.reset()
            rows.append(np.asarray(obs, dtype=np.float32))
    finally:
        env.close()
    result = np.stack(rows)
    if quaternion_order == "wxyz":
        raw = result[:, 19:23].copy()
        result[:, 19:23] = raw[:, [1, 2, 3, 0]]
    elif quaternion_order != "xyzw":
        raise ValueError(f"unsupported quaternion order: {quaternion_order}")
    return result


def _cost_hash(cost: np.ndarray, self_cost: np.ndarray, phi: np.ndarray,
               included: np.ndarray, config: dict) -> str:
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode())
    for name, arr in (("cost", cost), ("self", self_cost), ("phi", phi), ("included", included)):
        value = np.ascontiguousarray(arr)
        digest.update(name.encode() + b"\0" + value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(value.tobytes())
    return digest.hexdigest()


def _own_demo_cost(data: RobomimicMH, s1: dict,
                   goal_state_rows: np.ndarray | None = None) -> np.ndarray:
    if goal_state_rows is not None:
        goals = np.asarray(goal_state_rows, dtype=np.int64)
        if goals.shape != (len(data.demo_names),):
            raise ValueError("absorbing goal rows must contain one global row per demo")
        result = np.full(len(data.observations), np.inf, dtype=np.float64)
        for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
            lo, hi = int(lo_raw), int(hi_raw)
            if not lo <= int(goals[demo_id]) <= hi:
                raise ValueError("absorbing goal row lies outside its demonstration")
            rows = np.arange(lo, hi, dtype=np.int64)
            result[lo:hi] = np.maximum(0, int(goals[demo_id]) - rows)
        return result
    result = np.full(len(data.observations), np.inf, dtype=np.float64)
    for record in s1["demos"]:
        demo_id = int(record["demo_id"])
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        success = int(record["first_success_frame"])
        if success < hi - lo:
            result[lo:lo + success + 1] = np.arange(success, -1, -1, dtype=np.float64)
            result[lo + success:hi] = 0.0
    return result


def _graph_costs(data: RobomimicMH, s1: dict, own_cost: np.ndarray,
                 included_demos: np.ndarray, source_nodes: list[dict], variant: str,
                 rates: dict[str, float | int], watch: RSSWatch,
                 dtheta_predict=None, dtheta_metadata: dict | None = None,
                 goal_state_rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    n = len(data.observations)
    included_demo_mask = np.zeros(len(data.demo_names), dtype=np.bool_)
    included_demo_mask[np.asarray(included_demos, dtype=np.int64)] = True
    included = included_demo_mask[data.source_demo]
    phi = np.full(n, np.inf, dtype=np.float64)
    selected_demo = np.full(n, -1, dtype=np.int32)
    selected_tau = np.full(n, np.nan, dtype=np.float32)
    candidate_nodes = [node for node in source_nodes if included_demo_mask[int(node["demo_id"])]
                       and np.isfinite(own_cost[int(node["row"])])]
    if candidate_nodes:
        if variant == "V1" and (dtheta_predict is None or dtheta_metadata is None):
            raise RuntimeError("V1 graph construction requires the trained v2.0f d_theta checkpoint")
        windows = np.stack([_canonical_window(data.observations[int(node["lo"]):int(node["hi"])], int(node["frame"]))
                            for node in candidate_nodes])
        mean = windows.mean(axis=0)
        std = windows.std(axis=0)
        std[std < 1e-6] = 1.0
        cells: dict[tuple[int, ...], list[int]] = {}
        for local, node in enumerate(candidate_nodes):
            cells.setdefault(tuple(node["cell"]), []).append(local)
        for local_x, x in enumerate(candidate_nodes):
            x_id = int(x["demo_id"])
            same = cells.get(tuple(x["cell"]), [])
            alternatives = np.asarray([j for j in same if int(candidate_nodes[j]["demo_id"]) != x_id], dtype=np.int64)
            if not len(alternatives):
                continue
            x_feature = (windows[local_x] - mean) / std
            delta = (windows[alternatives] - mean) / std - x_feature[None, :]
            distance = np.einsum("ij,ij->i", delta, delta)
            nearest = alternatives[np.argsort(distance, kind="stable")[:64]]
            if variant == "V1":
                source_window = _dtheta_window_for_demo(data, x, dtheta_metadata)
                destination_windows = np.concatenate([
                    _dtheta_window_for_demo(data, candidate_nodes[int(j)], dtheta_metadata)
                    for j in nearest
                ], axis=0)
                taus = np.asarray(dtheta_predict(
                    np.repeat(source_window, len(nearest), axis=0), destination_windows,
                ), dtype=np.float64).reshape(-1)
            else:
                source_obs = data.observations[int(x["row"]), :9]
                dest_obs = np.stack([data.observations[int(candidate_nodes[j]["row"]), :9] for j in nearest])
                taus = np.asarray([physical_tau(source_obs, dest, rates) for dest in dest_obs], dtype=np.float64)
            own = np.asarray([own_cost[int(candidate_nodes[j]["row"])] for j in nearest], dtype=np.float64)
            eligible = (taus <= TAU_MAX) & np.isfinite(own)
            if not np.any(eligible):
                continue
            scores = taus[eligible] + own[eligible] + LAMBDA_T
            selected_local = int(nearest[np.flatnonzero(eligible)[int(np.argmin(scores))]])
            row = int(x["row"])
            phi[row] = float(np.min(scores))
            selected_demo[row] = int(candidate_nodes[selected_local]["demo_id"])
            selected_tau[row] = float(taus[np.flatnonzero(eligible)[int(np.argmin(scores))]])
            if local_x % 128 == 0:
                watch.set_counts(state_count=local_x, queue_size=0)
                watch.check()
    cost = np.full(n, np.inf, dtype=np.float64)
    for demo_id in included_demos:
        lo, hi = map(int, data.demo_offsets[int(demo_id):int(demo_id) + 2])
        for row in range(hi - 1, lo - 1, -1):
            if (int(goal_state_rows[int(demo_id)]) <= row
                    if goal_state_rows is not None else data.rewards[row] > 0.0):
                cost[row] = 0.0
            else:
                tail = cost[row + 1] + 1.0 if row + 1 < hi and np.isfinite(cost[row + 1]) else np.inf
                cost[row] = min(tail, phi[row])
    config = {
        "method": "robomimic_v20g_pre_move_cross_demo_switch",
        "task": data.task,
        "variant": variant,
        "dataset_id": data.dataset_id,
        "window": WINDOW,
        "grid_m": 0.02,
        "yaw_bin_deg": None if data.task == "can" else 15,
        "candidate_limit": 64,
        "tau_cap_frames": TAU_MAX,
        "lambda_frames": LAMBDA_T,
        "excluded_demos": np.flatnonzero(~included_demo_mask).tolist(),
        "rates": rates,
        "absorbing_goal_protocol": goal_state_rows is not None,
    }
    graph_hash = _cost_hash(cost, own_cost, phi, included, config)
    return cost, phi, selected_demo, selected_tau, {"config": config, "graph_hash": graph_hash, "included": included}


def _direct_switch_phi(
    data: RobomimicMH,
    source_obs: np.ndarray,
    source_window: np.ndarray,
    source_demo_id: int,
    source_nodes: list[dict],
    candidate_windows: np.ndarray,
    window_mean: np.ndarray,
    window_std: np.ndarray,
    own_cost: np.ndarray,
    variant: str,
    rates: dict[str, float | int],
    *,
    dtheta_predict=None,
    dtheta_metadata: dict | None = None,
    source_dtheta_window: np.ndarray | None = None,
    source_cell: tuple[int, ...] | None = None,
) -> tuple[float, bool, int | None]:
    """Compute direct reset/held-out φ from at most 64 same-cell other-demo nodes."""
    cell = tuple(source_cell) if source_cell is not None else object_cell(object_world_pose(source_obs), data.task)
    candidates = [i for i, node in enumerate(source_nodes)
                  if tuple(node["cell"]) == tuple(cell)
                  and int(node["demo_id"]) != int(source_demo_id)
                  and np.isfinite(own_cost[int(node["row"])])]
    if not candidates:
        return float("inf"), False, None
    query = (source_window.reshape(-1) - window_mean) / window_std
    delta = (candidate_windows[np.asarray(candidates, dtype=np.int64)] - window_mean) / window_std - query[None, :]
    distances = np.einsum("ij,ij->i", delta, delta)
    nearest_local = np.argsort(distances, kind="stable")[:64]
    nearest = np.asarray(candidates, dtype=np.int64)[nearest_local]
    if variant == "V1":
        if dtheta_predict is None or dtheta_metadata is None:
            raise RuntimeError("V1 direct φ requires the trained d_theta model")
        if source_dtheta_window is None:
            source_dtheta_window = _normalized_robot_window(source_obs[None, :], dtheta_metadata)
        destination = np.concatenate([
            _dtheta_window_for_demo(data, source_nodes[int(i)], dtheta_metadata) for i in nearest
        ], axis=0)
        taus = np.asarray(dtheta_predict(
            np.repeat(source_dtheta_window, len(nearest), axis=0), destination,
        ), dtype=np.float64).reshape(-1)
    else:
        source_robot = np.asarray(source_obs[:9], dtype=np.float64)
        destination_robot = np.stack([
            data.observations[int(source_nodes[int(i)]["row"]), :9] for i in nearest
        ])
        taus = np.asarray([physical_tau(source_robot, target, rates) for target in destination_robot])
    own = np.asarray([own_cost[int(source_nodes[int(i)]["row"])] for i in nearest], dtype=np.float64)
    valid = np.isfinite(taus) & (taus <= TAU_MAX) & np.isfinite(own)
    if not np.any(valid):
        return float("inf"), True, None
    scores = taus[valid] + own[valid] + LAMBDA_T
    selected = int(nearest[np.flatnonzero(valid)[int(np.argmin(scores))]])
    return float(np.min(scores)), True, int(source_nodes[selected]["demo_id"])


def _discounted_targets(data: RobomimicMH, cost: np.ndarray, included: np.ndarray,
                       graph_hash: str, gamma: float,
                       goal_state_rows: np.ndarray | None = None) -> TargetSet:
    h = WINDOW
    n = len(data.observations)
    valid = np.zeros(n, dtype=np.bool_)
    y = np.zeros(n, dtype=np.float32)
    source = np.full(n, 3, dtype=np.uint8)
    for demo_id in range(len(data.demo_names)):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        for row in range(lo, max(lo, hi - h)):
            end = row + h
            # QC's sample_sequence validity excludes terminals before the
            # final row of the h-step chunk, but allows a terminal on that
            # final row. Match that contract so target.valid aligns exactly.
            # Under the compact v2.0s protocol, repeated success-tail dones
            # are replaced by one terminal at the final row. The per-demo
            # range already enforces the complete h-step window, so only the
            # legacy protocol needs to inspect raw HDF5 terminal markers.
            if end >= hi or (goal_state_rows is None and np.any(data.terminals[row:end - 1])):
                continue
            valid[row] = True
            if goal_state_rows is not None:
                goal = int(goal_state_rows[demo_id])
                elapsed = max(0, goal - row)
                if elapsed <= h:
                    y[row] = (1.0 - gamma ** elapsed) / (1.0 - gamma)
                    source[row] = 0
                elif np.isfinite(cost[end]):
                    y[row] = (1.0 - gamma ** (h + cost[end])) / (1.0 - gamma)
                    source[row] = 1
                else:
                    y[row] = 1.0 / (1.0 - gamma)
                    source[row] = 2
            else:
                hits = np.flatnonzero(data.rewards[row:end] > 0.0)
                if len(hits):
                    elapsed = int(hits[0]) + 1
                    y[row] = (1.0 - gamma ** elapsed) / (1.0 - gamma)
                    source[row] = 0
                elif np.isfinite(cost[end]):
                    y[row] = (1.0 - gamma ** (h + cost[end])) / (1.0 - gamma)
                    source[row] = 1
                else:
                    y[row] = 1.0 / (1.0 - gamma)
                    source[row] = 2
    loss_mask = valid & np.asarray(included, dtype=np.bool_)
    excluded_valid = valid & ~loss_mask
    y[excluded_valid] = 0.0
    source[excluded_valid] = 4
    return TargetSet(y=y, valid=valid, h=h, unit="steps", graph_hash=graph_hash,
                     dataset_id=data.dataset_id, source=source, kind="discounted",
                     loss_mask=loss_mask, discount_gamma=float(gamma))


def _save_target_values(values: np.ndarray, path: Path, *, dataset_id: str,
                        graph_hash: str, target_content_hash: str) -> dict:
    array = np.asarray(values, dtype=np.float32)
    np.save(path, array, allow_pickle=False)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    metadata = {
        "schema_version": "robomimic_v20g_target_values_v1",
        "dataset_id": dataset_id,
        "row_count": int(len(array)),
        "dtype": array.dtype.str,
        "graph_hash": graph_hash,
        "target_content_hash": target_content_hash,
        "values_content_sha256": digest.hexdigest(),
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def stage_graph(task: str, variant: str, watch: RSSWatch, *,
                out_dir: Path | None = None,
                goal_state_rows: np.ndarray | None = None,
                movement_path: Path | None = None) -> dict:
    data = _load_validated_data(task)
    s1_path = (Path(movement_path) if movement_path is not None
               else _output(task) / "s1_movement.json")
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    dtheta_predict = None
    dtheta_metadata = None
    dtheta_summary = None
    if variant == "V1":
        dtheta_dir = _v20f_input(task) / "dtheta" / "step_020000"
        if not dtheta_dir.is_dir():
            raise RuntimeError("V1 graph construction requires the completed 20k d_theta stage")
        model, params, dtheta_metadata = load_quasimetric_checkpoint(
            dtheta_dir, input_dim=WINDOW * 10, expected_dataset_id=data.dataset_id,
        )
        dtheta_predict = make_distance_predictor(model, params, batch_size=4096)
        dtheta_summary = json.loads((_v20f_input(task) / "dtheta" / "summary.json").read_text(encoding="utf-8"))
    heldout = np.flatnonzero(data.demo_skill == SKILL_IDS["better"])
    rng = np.random.default_rng(0)
    heldout = np.sort(rng.choice(heldout, size=max(1, int(round(len(heldout) * 0.10))), replace=False))
    all_demos = np.arange(len(data.demo_names), dtype=np.int64)
    source_nodes = []
    for record in s1["demos"]:
        demo_id = int(record["demo_id"])
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        settled_frame = record.get("settling_frame")
        cell_pose = (object_world_pose(data.observations[lo + int(settled_frame)])
                     if task == "square" and settled_frame is not None else None)
        for frame in record["pre_move_node_frames"]:
            row = lo + int(frame)
            pose = cell_pose if cell_pose is not None else object_world_pose(data.observations[row])
            source_nodes.append({"demo_id": demo_id, "lo": lo, "hi": hi, "frame": int(frame),
                                 "row": row, "cell": object_cell(pose, task)})
    own_cost = _own_demo_cost(data, s1, goal_state_rows)
    rates = _v2_rates(data, s1)
    if source_nodes:
        candidate_windows = np.stack([
            _canonical_window(data.observations[int(node["lo"]):int(node["hi"])], int(node["frame"]))
            for node in source_nodes
        ])
        candidate_mean = candidate_windows.mean(axis=0)
        candidate_std = candidate_windows.std(axis=0)
        candidate_std[candidate_std < 1e-6] = 1.0
    else:
        candidate_windows = np.empty((0, WINDOW * 9), dtype=np.float64)
        candidate_mean = np.zeros(WINDOW * 9, dtype=np.float64)
        candidate_std = np.ones(WINDOW * 9, dtype=np.float64)
    cost_all, phi_all, selected_all, tau_all, meta_all = _graph_costs(
        data, s1, own_cost, all_demos, source_nodes, variant, rates, watch,
        dtheta_predict=dtheta_predict, dtheta_metadata=dtheta_metadata,
        goal_state_rows=goal_state_rows)
    training_demos = np.setdiff1d(all_demos, heldout, assume_unique=True)
    cost_train, phi_train, selected_train, tau_train, meta_train = _graph_costs(
        data, s1, own_cost, training_demos, source_nodes, variant, rates, watch,
        dtheta_predict=dtheta_predict, dtheta_metadata=dtheta_metadata,
        goal_state_rows=goal_state_rows)

    out = (Path(out_dir) if out_dir is not None else _v20f_output(task) / "graphs" / variant.lower())
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "graph_arrays.npz", cost_steps=cost_train.astype(np.float32),
                        self_cost_steps=own_cost.astype(np.float32), phi_steps=phi_train.astype(np.float32),
                        selected_demo=selected_train, selected_tau=tau_train.astype(np.float32),
                        included_rows=meta_train["included"])
    np.savez_compressed(out / "g0_arrays.npz", cost_steps=own_cost.astype(np.float32),
                        included_rows=np.ones(len(own_cost), dtype=np.bool_))

    # D1 uses the full demonstration graph; G1's held-out graph is stored above.
    assigned = np.isfinite(phi_all)
    decreases = np.isfinite(own_cost) & np.isfinite(cost_all) & (cost_all < own_cost - 1e-8)
    recipients = [int(x) for x in selected_all[assigned] if x >= 0]
    recipient_skills = {name: sum(int(data.demo_skill[x]) == skill_id for x in recipients)
                        for skill_id, name in enumerate(SKILLS)}
    starts = _reset_observations(data.env_name, 50, _quaternion_order(task))
    start_matches = []
    c_start = []
    selected_start_demos = []
    for start in starts:
        value, match, selected_demo = _direct_switch_phi(
            data, start, _canonical_window(start[None, :], 0), -1,
            source_nodes, candidate_windows, candidate_mean, candidate_std,
            own_cost, variant, rates, dtheta_predict=dtheta_predict,
            dtheta_metadata=dtheta_metadata,
            source_dtheta_window=(
                _normalized_robot_window(start[None, :], dtheta_metadata)
                if variant == "V1" else None
            ),
        )
        start_matches.append(match)
        c_start.append(value)
        selected_start_demos.append(selected_demo)
    c_start_arr = np.asarray(c_start, dtype=np.float64)
    finite_start = c_start_arr[np.isfinite(c_start_arr)]
    if task == "square":
        first_pre_costs = []
        for record in s1["demos"]:
            if not record["pre_move_node_frames"]:
                continue
            demo_id = int(record["demo_id"])
            row = int(data.demo_offsets[demo_id]) + int(record["pre_move_node_frames"][0])
            if np.isfinite(cost_all[row]):
                first_pre_costs.append(float(cost_all[row]))
        gamma_info = select_discount(np.asarray(first_pre_costs, dtype=np.float64)) if first_pre_costs else None
        if gamma_info is not None:
            gamma_info["selection_source"] = "p50 of each demo's first pre-move-node graph C"
            gamma_info["first_pre_move_node_count"] = int(len(first_pre_costs))
    else:
        gamma_info = select_discount(finite_start) if len(finite_start) else None
    skill_length_medians = {name: float(np.median(data.demo_lengths[data.demo_skill == skill_id]))
                            for skill_id, name in enumerate(SKILLS)}
    decrease_values = own_cost[decreases] - cost_all[decreases]
    d1 = {
        "source_nodes": len(source_nodes),
        "source_nodes_assigned": int(np.count_nonzero(assigned)),
        "source_assignment_fraction": float(np.mean(assigned[source_nodes_row]) if len(source_nodes_row := np.asarray([n["row"] for n in source_nodes], dtype=np.int64)) else 0.0),
        "g0_finite_nodes": int(np.count_nonzero(np.isfinite(own_cost))),
        "graph_finite_nodes": int(np.count_nonzero(np.isfinite(cost_all))),
        "nodes_with_lower_C_than_G0": int(np.count_nonzero(decreases)),
        "fraction_finite_nodes_with_lower_C_than_G0": float(np.count_nonzero(decreases) / max(1, np.count_nonzero(np.isfinite(own_cost) & np.isfinite(cost_all)))),
        "decrease_frames_p50_p90": [float(x) for x in np.quantile(decrease_values, [0.5, 0.9])] if len(decrease_values) else [None, None],
        "recipient_demo_skill_counts": recipient_skills,
        "evaluation_starts": {
            "count": len(starts), "object_cell_matches": int(sum(start_matches)),
            "object_cell_match_fraction": float(np.mean(start_matches)),
            "finite_C_start_count": int(len(finite_start)),
            "C_start_p10_p50_p90": [float(x) for x in np.quantile(finite_start, [0.1, 0.5, 0.9])] if len(finite_start) else [None, None, None],
            "C_start_over_skill_demo_length_p50": {
                name: (float(np.median(finite_start) / median) if len(finite_start) else None)
                for name, median in skill_length_medians.items()},
            "skill_demo_length_p50": skill_length_medians,
            "gamma_selection": gamma_info,
        },
        "v2_reference_rates": rates,
        "dtheta_training": (
            {"status": "trained", "steps": 20_000,
             "F3_heldout_chunk_violation_fraction": dtheta_summary["f3_heldout_chunk_violation"]["violation_fraction"],
             "F3": dtheta_summary["f3_heldout_chunk_violation"]}
            if variant == "V1" and dtheta_summary is not None
            else {"status": "not_used_for_V2", "F3_heldout_chunk_violation_fraction": None}
        ),
    }
    # Keep both own-only G0 and the variant graph/targets in each isolated artifact directory.
    np.savez_compressed(out / "d1_full_graph_arrays.npz", cost_steps=cost_all.astype(np.float32),
                        self_cost_steps=own_cost.astype(np.float32), phi_steps=phi_all.astype(np.float32),
                        selected_demo=selected_all, selected_tau=tau_all.astype(np.float32))
    target_summaries = {"variant_target": None, "g0_target": None}
    if gamma_info is not None:
        gamma = float(gamma_info["gamma_selected"])
        target_graph = _discounted_targets(
            data, cost_train, meta_train["included"], meta_train["graph_hash"], gamma,
            goal_state_rows=goal_state_rows,
        )
        path = out / "targets.npz"
        target_hash = save_targets(target_graph, path, target_provenance={"kind": "learned", "source": "v2.0g corrected object-pose movement graph", "graph_hash": meta_train["graph_hash"]})
        _save_target_values(target_graph.y, out / "target_values.npy", dataset_id=data.dataset_id,
                            graph_hash=meta_train["graph_hash"], target_content_hash=target_hash)
        loaded = load_targets(path, expected_dataset_id=data.dataset_id, require_loss_mask=True)
        if loaded.graph_hash != meta_train["graph_hash"] or loaded.h != WINDOW or loaded.kind != "discounted":
            raise ValueError("v2.0g graph targets did not reload with matching provenance")
        g0_hash = hashlib.sha256((meta_all["graph_hash"] + ":G0").encode()).hexdigest()
        g0_target = _discounted_targets(
            data, own_cost, np.ones(len(own_cost), dtype=np.bool_), g0_hash, gamma,
            goal_state_rows=goal_state_rows,
        )
        g0_content = save_targets(g0_target, out / "g0_targets.npz", target_provenance={"kind": "learned", "source": "v2.0g G0 self-demo baseline", "graph_hash": g0_hash})
        _save_target_values(g0_target.y, out / "g0_target_values.npy", dataset_id=data.dataset_id,
                            graph_hash=g0_hash, target_content_hash=g0_content)
        target_summaries = {"variant_target": {"content_hash": target_hash, "gamma": gamma},
                            "g0_target": {"content_hash": g0_content, "gamma": gamma}}
    result = {
        "task": task, "variant": variant, "graph_hash_full": meta_all["graph_hash"],
        "graph_hash_heldout": meta_train["graph_hash"], "graph_config": meta_train["config"],
        "d1": d1, "target_summaries": target_summaries,
        "heldout_better_demo_ids": heldout.tolist(), "elapsed_seconds": None,
        "start_selected_demo_ids": selected_start_demos,
        "dtheta_training": d1["dtheta_training"],
    }
    (out / "d1.json").write_text(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    watch.check()
    return result


def _g1_for_graph(task: str, variant: str, watch: RSSWatch) -> dict:
    data = _load_validated_data(task)
    s1 = json.loads((_output(task) / "s1_movement.json").read_text(encoding="utf-8"))
    heldout = np.flatnonzero(data.demo_skill == SKILL_IDS["better"])
    rng = np.random.default_rng(0)
    heldout = np.sort(rng.choice(heldout, size=max(1, int(round(len(heldout) * 0.10))), replace=False))
    graph_path = _output(task) / "graphs" / variant.lower() / "graph_arrays.npz"
    with np.load(graph_path) as saved:
        graph_cost = saved["cost_steps"].astype(np.float64)
        own_cost = saved["self_cost_steps"].astype(np.float64)
        included = saved["included_rows"].astype(np.bool_)
    training_rows = np.flatnonzero(included & np.isfinite(graph_cost)).astype(np.int64)
    local_frames = training_rows - data.demo_offsets[data.source_demo[training_rows]]
    # Frame 0 remains in temporal costs but its saved object pose predates demo
    # initialization, so do not use it for pose-based data-node matching.
    training_rows = training_rows[local_frames > 0]
    dtheta_predict = None
    dtheta_metadata = None
    if variant == "V1":
        dtheta_dir = _v20f_input(task) / "dtheta" / "step_020000"
        model, params, dtheta_metadata = load_quasimetric_checkpoint(
            dtheta_dir, input_dim=WINDOW * 10, expected_dataset_id=data.dataset_id,
        )
        dtheta_predict = make_distance_predictor(model, params, batch_size=4096)
    if len(training_rows):
        windows = np.stack([_canonical_window(data.observations, int(row)) for row in training_rows])
        mean = windows.mean(axis=0)
        std = windows.std(axis=0)
        std[std < 1e-6] = 1.0
        windows_norm = (windows - mean) / std
        train_poses = object_world_pose(data.observations[training_rows])
        object_tree = cKDTree(train_poses[:, :3].astype(np.float64))
    else:
        windows_norm = np.empty((0, WINDOW * 9), dtype=np.float64)
        mean, std, object_tree = np.zeros(WINDOW * 9), np.ones(WINDOW * 9), None
    eps = []
    all_points = 0
    unmatched = 0
    phase_deltas: dict[str, list[float]] = {"pre_move": [], "moving": [], "after_success": []}
    first_move_delta: list[float] = []
    episode_rhos: list[float] = []
    rates = _v2_rates(data, s1)
    candidate_nodes = []
    for record in s1["demos"]:
        demo_id = int(record["demo_id"])
        if not len(record["pre_move_node_frames"]):
            continue
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        for frame in record["pre_move_node_frames"]:
            row = lo + int(frame)
            settled_frame = record.get("settling_frame")
            cell_pose = (object_world_pose(data.observations[lo + int(settled_frame)])
                         if task == "square" and settled_frame is not None else object_world_pose(data.observations[row]))
            if not included[row] or not np.isfinite(own_cost[row]):
                continue
            candidate_nodes.append({"demo_id": demo_id, "lo": lo, "hi": hi, "frame": int(frame),
                                    "row": row, "cell": object_cell(cell_pose, task)})
    if candidate_nodes:
        candidate_windows = np.stack([
            _canonical_window(data.observations[int(node["lo"]):int(node["hi"])], int(node["frame"]))
            for node in candidate_nodes
        ])
        candidate_mean = candidate_windows.mean(axis=0)
        candidate_std = candidate_windows.std(axis=0)
        candidate_std[candidate_std < 1e-6] = 1.0
    else:
        candidate_windows = np.empty((0, WINDOW * 9), dtype=np.float64)
        candidate_mean, candidate_std = np.zeros(WINDOW * 9), np.ones(WINDOW * 9)
    if candidate_nodes and variant == "V1":
        dtheta_dir = _v20f_input(task) / "dtheta" / "step_020000"
        model, params, dtheta_metadata = load_quasimetric_checkpoint(
            dtheta_dir, input_dim=WINDOW * 10, expected_dataset_id=data.dataset_id,
        )
        dtheta_predict = make_distance_predictor(model, params, batch_size=4096)
    else:
        dtheta_metadata = None
        dtheta_predict = None
    for demo_id in heldout:
        record = s1["demos"][int(demo_id)]
        lo, hi = map(int, data.demo_offsets[int(demo_id):int(demo_id) + 2])
        obs = data.observations[lo:hi]
        # Frame 0 predates initialization. Square starts its held-out trace at
        # the stable pose; Can starts at frame 1, both at five-frame cadence.
        settled_frame = record.get("settling_frame")
        sample_start = int(settled_frame) if task == "square" and settled_frame is not None else 1
        sampled = np.arange(sample_start, len(obs), WINDOW, dtype=np.int64)
        first_move = record["first_move_frame"]
        first_success = int(record["first_success_frame"])
        values: list[float | None] = []
        phases: list[str] = []
        for row in sampled:
            global_row = lo + int(row)
            if first_move is not None and int(row) < int(first_move):
                source_dtheta = None
                if variant == "V1" and dtheta_metadata is not None:
                    source_dtheta = _normalized_robot_window(
                        obs[max(0, int(row) - WINDOW + 1):int(row) + 1], dtheta_metadata,
                    )
                value, _, _ = _direct_switch_phi(
                    data, obs[int(row)], _canonical_window(obs, int(row)), int(demo_id),
                    candidate_nodes, candidate_windows, candidate_mean, candidate_std,
                    own_cost, variant, rates, dtheta_predict=dtheta_predict,
                    dtheta_metadata=dtheta_metadata, source_dtheta_window=source_dtheta,
                    source_cell=(
                        object_cell(object_world_pose(obs[int(settled_frame)]), task)
                        if task == "square" and settled_frame is not None else None
                    ),
                )
                c_value = value if math.isfinite(value) else None
            elif object_tree is None:
                c_value = None
            else:
                query_pose = object_world_pose(obs[int(row)])
                xyz = query_pose[:3].astype(np.float64)
                locals_ = object_tree.query_ball_point(xyz, 0.04)
                if not locals_:
                    c_value = None
                else:
                    rows = training_rows[np.asarray(locals_, dtype=np.int64)]
                    poses = object_world_pose(data.observations[rows]).astype(np.float64)
                    keep = np.linalg.norm(poses[:, :3] - query_pose[None, :3], axis=1) <= 0.04
                    if np.any(keep):
                        angles = quaternion_angle(poses[:, 3:7], np.broadcast_to(query_pose[3:7], poses[:, 3:7].shape))
                        keep &= angles <= np.deg2rad(15.0)
                    rows = rows[keep]
                    if not len(rows):
                        c_value = None
                    else:
                        local = np.searchsorted(training_rows, rows)
                        query = (_canonical_window(obs, int(row)) - mean) / std
                        delta = windows_norm[local] - query[None, :]
                        match = int(local[np.argmin(np.einsum("ij,ij->i", delta, delta))])
                        c_value = float(graph_cost[int(training_rows[match])])
            values.append(c_value)
            if first_move is None or int(row) < int(first_move):
                phases.append("pre_move")
            elif int(row) < first_success:
                phases.append("moving")
            else:
                phases.append("after_success")
        finite_mask = np.asarray([v is not None and math.isfinite(float(v)) for v in values])
        unmatched += int(np.count_nonzero(~finite_mask))
        all_points += len(values)
        finite_c = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
        finite_t = sampled[finite_mask].astype(np.float64)
        if len(finite_c) >= 3 and np.std(finite_c) > 0:
            rho = float(spearmanr(finite_c, finite_t).statistic)
            if math.isfinite(rho):
                episode_rhos.append(rho)
        for idx in range(1, len(values)):
            prev, curr = values[idx - 1], values[idx]
            if prev is None or curr is None:
                continue
            delta = float(curr - prev)
            phase_deltas[phases[idx - 1]].append(delta)
            if first_move is not None and sampled[idx - 1] < int(first_move) <= sampled[idx]:
                first_move_delta.append(delta)
        eps.append({"demo_id": int(demo_id), "sampled_frames": sampled.tolist(), "C": values,
                    "phase": phases})
        watch.set_counts(state_count=all_points, queue_size=0)
        watch.check()
    def qtile(values, q):
        return [float(x) for x in np.quantile(values, q)] if len(values) else [None] * len(q)
    phase_summary = {}
    for key, vals in phase_deltas.items():
        array = np.asarray(vals, dtype=np.float64)
        phase_summary[key] = {
            "n": len(array),
            "mean_delta_per_5frame_chunk": float(np.mean(array)) if len(array) else None,
            "median_delta_per_5frame_chunk": float(np.median(array)) if len(array) else None,
            "positive_fraction": float(np.mean(array > 0.0)) if len(array) else None,
        }
    rho_summary = qtile(episode_rhos, [0.1, 0.5, 0.9])
    pre_positive = phase_summary["pre_move"]["positive_fraction"]
    passed = rho_summary[1] is not None and rho_summary[1] <= -0.8 and pre_positive is not None and pre_positive <= 0.25
    result = {
        "task": task, "variant": variant, "heldout_demo_count": len(heldout),
        "sample_interval_frames": WINDOW, "sampled_state_count": all_points,
        "sampled_frames_start_at": 1,
        "unmatched_state_count": unmatched, "unmatched_fraction": unmatched / max(1, all_points),
        "episode_spearman_C_vs_time_p10_p50_p90": rho_summary,
        "phase_delta": phase_summary,
        "first_move_transition_delta_C_p10_p50_p90": qtile(first_move_delta, [0.1, 0.5, 0.9]),
        "gate": {"spearman_p50_max": -0.8, "pre_move_positive_delta_fraction_max": 0.25},
        "gate_passed": bool(passed), "episodes": eps,
    }
    out = _output(task) / "graphs" / variant.lower()
    (out / "g1.json").write_text(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("contract", "validate", "s1", "train-dtheta", "graph", "g1"))
    parser.add_argument("--task", choices=("can", "square"), required=True)
    parser.add_argument("--variant", choices=("V1", "V2"))
    parser.add_argument("--abort-json", type=Path, required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.stage in {"graph", "g1"} and args.variant is None:
        parser.error("--variant is required for graph and g1 stages")
    with RSSWatch(args.stage, args.memory_cap_bytes, args.abort_json,
                  interval_s=1.0) as watch:
        if args.stage == "contract":
            result = stage_contract(args.task, watch)
        elif args.stage == "validate":
            result = stage_pose_validation(args.task, watch)
        elif args.stage == "s1":
            result = stage_s1(args.task, watch)
        elif args.stage == "train-dtheta":
            result = _train_dtheta(args.task, watch)
        elif args.stage == "graph":
            result = stage_graph(args.task, args.variant, watch)
        else:
            result = _g1_for_graph(args.task, args.variant, watch)
    if args.stage == "graph":
        print(json.dumps({"task": args.task, "variant": args.variant,
                          "graph_hash_full": result["graph_hash_full"],
                          "d1": result["d1"], "target_summaries": result["target_summaries"],
                          "output": str(_v20f_output(args.task) / "graphs" / args.variant.lower() / "d1.json")},
                         indent=2, allow_nan=False))
        return 0
    if args.stage == "train-dtheta":
        print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=2, allow_nan=False))
        return 0
    if args.stage == "validate":
        print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2, allow_nan=False))
        return 0 if result["gate"]["passed"] else 2
    if args.stage == "g1":
        print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2, allow_nan=False))
        return 0 if result["gate_passed"] else 2
    if args.stage == "s1":
        print(json.dumps({
            "task": result["task"],
            "transition_alignment": result["transition_alignment"],
            "first_move_detected": result["first_move_detected"],
            "first_move_detection_rate": result["first_move_detection_rate"],
            "pre_move_node_count_per_demo_p10_p50_p90": result["pre_move_node_count_per_demo_p10_p50_p90"],
            "by_skill": result["by_skill"],
            "gate_passed": result["gate_passed"],
            "output": str(_output(args.task) / "s1_movement.json"),
        }, indent=2, allow_nan=False))
        return 0 if result["gate_passed"] else 2
    print(json.dumps({
        "task": result["task"],
        "dataset_sha256": result["dataset_sha256"],
        "demo_count": result["demo_count"],
        "env_args": result["env_args"],
        "samples": result["samples"],
        "early_jumps": result["first_10_frame_jumps_over_5cm"],
        "output": str(_output(args.task) / "data_contract.json"),
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
