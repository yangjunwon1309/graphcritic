#!/usr/bin/env python3
"""Convert Square MH OSC delta actions to absolute 10D EEF pose actions.

The conversion follows Diffusion Policy's robomimic converter: restore each
saved state, feed the original action to the OSC controller, and record its
goal position and orientation. The stored rotation uses the first two matrix
rows (the PyTorch3D / Diffusion Policy rotation-6D convention).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")


def matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """Flatten the first two rows of a 3x3 rotation matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"expected a 3x3 matrix, got {matrix.shape}")
    return matrix[:2].reshape(6).astype(np.float32)


def rot6d_to_matrix(value: np.ndarray) -> np.ndarray:
    """Orthonormalize a row-major two-row rotation representation."""
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (6,):
        raise ValueError(f"expected six rotation values, got {value.shape}")
    first, second = value[:3], value[3:]
    n_first = np.linalg.norm(first)
    if n_first < 1e-10:
        raise ValueError("degenerate first rotation-6D row")
    b1 = first / n_first
    second = second - np.dot(b1, second) * b1
    n_second = np.linalg.norm(second)
    if n_second < 1e-10:
        raise ValueError("degenerate second rotation-6D row")
    b2 = second / n_second
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=0)


def normalize_actions(raw: np.ndarray, action_min: np.ndarray, action_max: np.ndarray) -> np.ndarray:
    span = np.asarray(action_max, dtype=np.float32) - np.asarray(action_min, dtype=np.float32)
    safe_span = np.where(span > 1e-8, span, 1.0)
    return np.clip(2.0 * (np.asarray(raw) - action_min) / safe_span - 1.0, -1.0, 1.0).astype(np.float32)


def unnormalize_actions(normalized: np.ndarray, action_min: np.ndarray, action_max: np.ndarray) -> np.ndarray:
    normalized = np.clip(np.asarray(normalized, dtype=np.float32), -1.0, 1.0)
    return action_min + (normalized + 1.0) * 0.5 * (action_max - action_min)


def _array_hash(array: np.ndarray) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _obs_hash_hdf5(source: h5py.File) -> tuple[str, int]:
    """Hash QC's flattened observation rows without saving a duplicated copy."""
    digest = hashlib.sha256()
    rows = 0
    total_rows = sum(len(source[f"data/{name}/actions"]) for name in sorted(
        source["data"].keys(), key=lambda x: int(x.removeprefix("demo_"))
    ))
    digest.update(np.dtype(np.float32).str.encode() + b"\0")
    digest.update(json.dumps([total_rows, 23], separators=(",", ":")).encode() + b"\0")
    for name in sorted(source["data"].keys(), key=lambda x: int(x.removeprefix("demo_"))):
        group = source[f"data/{name}/obs"]
        obs = np.concatenate([np.asarray(group[key], dtype=np.float32) for key in OBS_KEYS], axis=-1)
        for row in obs:
            digest.update(memoryview(np.ascontiguousarray(row)).cast("B"))
        rows += len(obs)
    return digest.hexdigest(), rows


def _envs(dataset_path: Path, *, absolute: bool):
    from robomimic.utils import env_utils as EnvUtils
    from robomimic.utils import file_utils as FileUtils
    from robomimic.utils import obs_utils as ObsUtils
    from robomimic.config import config_factory

    ObsUtils.initialize_obs_utils_with_config(config_factory(algo_name="bc"))

    env_meta = FileUtils.get_env_metadata_from_dataset(str(dataset_path))
    if absolute:
        config = env_meta["env_kwargs"]["controller_configs"]["body_parts"]["right"]
        # robosuite 1.5.1 consumes input_type; control_delta is retained as the
        # compatibility key used by Diffusion Policy's robomimic converter.
        config["input_type"] = "absolute"
        config["control_delta"] = False
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=False, use_image_obs=False
    )
    controller = env.env.robots[0].composite_controller.get_controller("right")
    expected = "absolute" if absolute else "delta"
    if controller.input_type != expected:
        raise RuntimeError(f"controller input_type is {controller.input_type!r}, expected {expected!r}")
    return env


def _close_env(env) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()
        return
    nested = getattr(env, "env", None)
    close = getattr(nested, "close", None)
    if callable(close):
        close()


def _state_payload(group: h5py.Group, state: np.ndarray) -> dict:
    payload = {"states": np.asarray(state)}
    for key in ("model_file", "ep_meta"):
        value = group.attrs.get(key)
        if value is not None:
            payload[key] = value.decode("utf-8") if isinstance(value, bytes) else value
    return payload


def convert(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    action_path = args.output_dir / "absolute_actions_raw.npy"
    norm_path = args.output_dir / "absolute_actions_normalized.npy"
    with h5py.File(args.dataset, "r") as source:
        demo_names = sorted(source["data"].keys(), key=lambda x: int(x.removeprefix("demo_")))
        total_rows = sum(len(source[f"data/{name}/actions"]) for name in demo_names)
        obs_hash, obs_rows = _obs_hash_hdf5(source)
        if total_rows != obs_rows:
            raise ValueError(f"QC observation rows ({obs_rows}) differ from action rows ({total_rows})")
        raw_map = np.lib.format.open_memmap(
            action_path, mode="w+", dtype=np.float32, shape=(total_rows, 10)
        )
        env = _envs(args.dataset, absolute=False)
        cursor = 0
        try:
            for demo_index, demo_name in enumerate(demo_names):
                group = source[f"data/{demo_name}"]
                states = group["states"]
                actions = np.asarray(group["actions"], dtype=np.float32)
                if len(states) < len(actions) or actions.shape[1] != 7:
                    raise ValueError(f"unexpected state/action shape for {demo_name}: {states.shape}, {actions.shape}")
                env.reset_to(_state_payload(group, states[0]))
                robot = env.env.robots[0]
                controller = robot.composite_controller.get_controller("right")
                start = cursor
                for row in range(len(actions)):
                    env.reset_to({"states": np.asarray(states[row])})
                    robot.control(actions[row], policy_step=True)
                    goal_pos = np.asarray(controller.goal_pos, dtype=np.float32)
                    goal_ori = np.asarray(controller.goal_ori, dtype=np.float64)
                    rot6d = matrix_to_rot6d(goal_ori)
                    raw_map[cursor] = np.concatenate((goal_pos, rot6d, actions[row, 6:7]))
                    cursor += 1
                raw_map.flush()
                print(f"converted {demo_name} ({demo_index + 1}/{len(demo_names)}) rows={cursor - start}", flush=True)
        finally:
            _close_env(env)
        del raw_map
    raw = np.load(action_path, mmap_mode="r", allow_pickle=False)
    if raw.shape != (total_rows, 10) or not np.all(np.isfinite(raw)):
        raise ValueError("converted action array has invalid shape or non-finite values")
    action_min = np.min(raw, axis=0).astype(np.float32)
    action_max = np.max(raw, axis=0).astype(np.float32)
    span = action_max - action_min
    norm_map = np.lib.format.open_memmap(
        norm_path, mode="w+", dtype=np.float32, shape=(total_rows, 10)
    )
    block = 8192
    for start in range(0, total_rows, block):
        stop = min(total_rows, start + block)
        norm_map[start:stop] = normalize_actions(raw[start:stop], action_min, action_max)
    norm_map.flush()
    del norm_map
    normalized = np.load(norm_path, mmap_mode="r", allow_pickle=False)
    dataset_digest = _file_sha256(args.dataset)
    metadata = {
        "schema_version": "robomimic_v20m_absolute_action_v1",
        "dataset_id": f"robomimic:square-mh-low_dim:{dataset_digest}",
        "dataset_sha256": dataset_digest,
        "dataset_path": str(args.dataset.resolve()),
        "row_count": total_rows,
        "observation_dim": 23,
        "action_dim": 10,
        "qc_observation_content_sha256": obs_hash,
        "actions_raw_sha256": _array_hash(raw),
        "actions_normalized_sha256": _array_hash(normalized),
        "action_min": action_min.tolist(),
        "action_max": action_max.tolist(),
        "constant_dimensions": np.flatnonzero(span <= 1e-8).tolist(),
        "rotation_6d": "row-major first two rows of goal orientation matrix; Diffusion Policy / PyTorch3D convention",
        "normalization": "per-dimension min/max mapped to [-1,1], no constant dimensions in denominator",
        "observation_row_order": "QC concatenation [robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos, object], demo numeric order",
    }
    (args.output_dir / "action_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: metadata[k] for k in ("row_count", "qc_observation_content_sha256", "actions_raw_sha256", "actions_normalized_sha256", "action_min", "action_max")}, indent=2), flush=True)


def _success(env, reward, info) -> bool:
    if float(reward) > 0 or bool(info.get("success", False)):
        return True
    for candidate in (env, getattr(env, "env", None)):
        checker = getattr(candidate, "is_success", None)
        if callable(checker):
            result = checker()
            if isinstance(result, dict):
                result = result.get("task", False)
            if bool(result):
                return True
    return False


def replay(args: argparse.Namespace) -> None:
    metadata = json.loads(args.metadata.read_text())
    raw = np.load(args.actions, mmap_mode="r", allow_pickle=False)
    if _array_hash(raw) != metadata["actions_raw_sha256"]:
        raise ValueError("raw action array hash does not match conversion metadata")
    env = _envs(args.dataset, absolute=True)
    episode_rows = []
    all_errors = []
    success_count = 0
    try:
        with h5py.File(args.dataset, "r") as source:
            demo_names = sorted(source["data"].keys(), key=lambda x: int(x.removeprefix("demo_")))
            cursor = 0
            for demo_index, demo_name in enumerate(demo_names):
                group = source[f"data/{demo_name}"]
                actions = raw[cursor:cursor + len(group["actions"])]
                cursor += len(actions)
                states = group["states"]
                env.reset_to(_state_payload(group, states[0]))
                succeeded = False
                for row, action in enumerate(actions):
                    env_action = np.concatenate((
                        action[:3],
                        Rotation.from_matrix(rot6d_to_matrix(action[3:9])).as_rotvec().astype(np.float32),
                        action[9:10],
                    ))
                    _, reward, done, info = env.step(env_action)
                    succeeded = succeeded or _success(env, reward, info)
                    if done:
                        break
                actual = np.asarray(env.get_observation()["object"], dtype=np.float64)[7:10]
                expected = np.asarray(group["next_obs/object"][-1], dtype=np.float64)[7:10]
                error = float(np.linalg.norm(actual - expected))
                all_errors.append(error)
                success_count += int(succeeded)
                episode_rows.append({
                    "demo": demo_name,
                    "success": bool(succeeded),
                    "steps_executed": int(row + 1),
                    "steps_expected": int(len(actions)),
                    "final_object_position_error_m": error,
                })
                print(f"replayed {demo_name} ({demo_index + 1}/{len(demo_names)}) success={int(succeeded)} final_error_m={error:.6f}", flush=True)
    finally:
        _close_env(env)
    result = {
        "schema_version": "robomimic_v20m_action_replay_v1",
        "dataset_id": metadata["dataset_id"],
        "input_type": "absolute",
        "input_ref_frame": "world",
        "controller_config": {"input_type": "absolute", "input_ref_frame": "world", "control_delta": False},
        "demo_count": len(episode_rows),
        "success_count": success_count,
        "success_rate": success_count / len(episode_rows),
        "final_object_position_error_m_p50": float(np.quantile(all_errors, 0.50)),
        "final_object_position_error_m_p90": float(np.quantile(all_errors, 0.90)),
        "final_object_position_error_m_max": float(np.max(all_errors)),
        "gate": {"success_rate_at_least": 0.95, "position_error_p90_below_m": 0.01},
        "passed": success_count / len(episode_rows) >= 0.95 and np.quantile(all_errors, 0.90) < 0.01,
        "episodes": episode_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2), flush=True)


def replay_original_deltas_for_failed(args: argparse.Namespace) -> None:
    """Compare original delta playback on demos that failed absolute replay."""
    absolute_result = json.loads(args.selection_json.read_text())
    selected = {row["demo"]: row for row in absolute_result["episodes"] if not row["success"]}
    env = _envs(args.dataset, absolute=False)
    paired = []
    try:
        with h5py.File(args.dataset, "r") as source:
            for demo_name, abs_row in selected.items():
                group = source[f"data/{demo_name}"]
                states = group["states"]
                actions = group["actions"]
                env.reset_to(_state_payload(group, states[0]))
                succeeded = False
                for row, action in enumerate(actions):
                    _, reward, done, info = env.step(np.asarray(action, dtype=np.float32))
                    succeeded = succeeded or _success(env, reward, info)
                    if done:
                        break
                actual = np.asarray(env.get_observation()["object"], dtype=np.float64)[7:10]
                expected = np.asarray(group["next_obs/object"][-1], dtype=np.float64)[7:10]
                error = float(np.linalg.norm(actual - expected))
                paired.append({
                    "demo": demo_name,
                    "absolute_success": bool(abs_row["success"]),
                    "absolute_final_error_m": float(abs_row["final_object_position_error_m"]),
                    "delta_success": bool(succeeded),
                    "delta_final_error_m": error,
                    "delta_steps_executed": int(row + 1),
                    "steps_expected": int(len(actions)),
                })
                print(f"delta replay {demo_name}: success={int(succeeded)} final_error_m={error:.6f}", flush=True)
    finally:
        _close_env(env)
    result = {
        "schema_version": "robomimic_v20m_delta_failure_diagnostic_v1",
        "selected_from_absolute_failures": len(selected),
        "delta_success_count": sum(row["delta_success"] for row in paired),
        "delta_final_error_m_p50": float(np.quantile([row["delta_final_error_m"] for row in paired], 0.5)) if paired else None,
        "delta_final_error_m_p90": float(np.quantile([row["delta_final_error_m"] for row in paired], 0.9)) if paired else None,
        "paired": paired,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "paired"}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    convert_parser = subparsers.add_parser("convert")
    convert_parser.add_argument("--dataset", type=Path, required=True)
    convert_parser.add_argument("--output-dir", type=Path, required=True)
    replay_parser = subparsers.add_parser("replay")
    replay_parser.add_argument("--dataset", type=Path, required=True)
    replay_parser.add_argument("--actions", type=Path, required=True)
    replay_parser.add_argument("--metadata", type=Path, required=True)
    replay_parser.add_argument("--output", type=Path, required=True)
    delta_parser = subparsers.add_parser("delta-failure-check")
    delta_parser.add_argument("--dataset", type=Path, required=True)
    delta_parser.add_argument("--selection-json", type=Path, required=True)
    delta_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.dataset = args.dataset.expanduser().resolve()
    if args.mode == "convert":
        convert(args)
    elif args.mode == "replay":
        replay(args)
    else:
        replay_original_deltas_for_failed(args)


if __name__ == "__main__":
    main()
