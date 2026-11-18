#!/usr/bin/env python3
"""Run the v2.0m one-step action-equivalence and delta-baseline gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

import v20m_convert_actions as v20m


def _quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"count": 0, "p50": None, "p90": None, "p99": None, "max": None}
    return {
        "count": int(len(values)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def _phase(row: int, boundaries: dict) -> str:
    close = int(boundaries["close"])
    lift = int(boundaries["lift"])
    insertion = int(boundaries["insertion"])
    if row < close:
        return "approach"
    if row < lift:
        return "grasp"
    if row < insertion:
        return "transport"
    return "insertion"


def _eef_pose(env):
    obs = env.get_observation()
    position = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    quaternion = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return position, quaternion


def _decode_absolute(normalized, metadata):
    raw = v20m.unnormalize_actions(
        normalized,
        np.asarray(metadata["action_min"], dtype=np.float32),
        np.asarray(metadata["action_max"], dtype=np.float32),
    )
    axis_angle = Rotation.from_matrix(v20m.rot6d_to_matrix(raw[3:9])).as_rotvec()
    return np.concatenate((raw[:3], axis_angle.astype(np.float32), raw[9:10])).astype(np.float32)


def step_compare(args):
    metadata = json.loads(args.metadata.read_text())
    raw = np.load(args.raw_actions, mmap_mode="r", allow_pickle=False)
    normalized = np.load(args.normalized_actions, mmap_mode="r", allow_pickle=False)
    if raw.dtype != np.float32 or raw.shape != (metadata["row_count"], 10):
        raise ValueError("raw action array shape/dtype differs from metadata")
    if normalized.dtype != np.float32 or normalized.shape != raw.shape:
        raise ValueError("normalized action array shape/dtype differs from raw array")
    if v20m._array_hash(raw) != metadata["actions_raw_sha256"]:
        raise ValueError("raw action content hash mismatch")
    if v20m._array_hash(normalized) != metadata["actions_normalized_sha256"]:
        raise ValueError("normalized action content hash mismatch")
    if v20m._file_sha256(args.dataset) != metadata["dataset_sha256"]:
        raise ValueError("dataset SHA256 differs from conversion metadata")

    # Compute the float32 normalize/unnormalize round-trip maximum by dimension
    # without materializing a second full converted-action array.
    maxima = np.zeros(10, dtype=np.float64)
    action_min = np.asarray(metadata["action_min"], dtype=np.float32)
    action_max = np.asarray(metadata["action_max"], dtype=np.float32)
    for start in range(0, len(raw), 8192):
        stop = min(len(raw), start + 8192)
        round_trip = v20m.unnormalize_actions(normalized[start:stop], action_min, action_max)
        maxima = np.maximum(maxima, np.max(np.abs(round_trip - raw[start:stop]), axis=0))

    phase_data = json.loads(args.phase_json.read_text())
    phase_rows = {row["demo_name"]: row for row in phase_data["per_demo"]}
    delta_env = v20m._envs(args.dataset, absolute=False)
    absolute_env = v20m._envs(args.dataset, absolute=True)
    all_position_norm = []
    all_position_axes = []
    all_orientation_deg = []
    failures = []
    per_demo = []
    phase_summary = {}
    cursor = 0
    try:
        with h5py.File(args.dataset, "r") as source:
            names = sorted(source["data"].keys(), key=lambda n: int(n.removeprefix("demo_")))
            for demo_index, demo_name in enumerate(names):
                group = source[f"data/{demo_name}"]
                states = group["states"]
                source_actions = group["actions"]
                count = len(source_actions)
                demo_raw = raw[cursor:cursor + count]
                demo_normalized = normalized[cursor:cursor + count]
                if len(demo_raw) != count:
                    raise ValueError(f"action row mismatch at {demo_name}")
                boundaries = phase_rows[demo_name]["boundaries"]
                demo_failed = 0
                for row in range(count):
                    state = np.asarray(states[row])
                    payload = v20m._state_payload(group, state) if row == 0 else {"states": state}
                    delta_env.reset_to(payload)
                    absolute_env.reset_to(payload)
                    _, _, _, _ = delta_env.step(np.asarray(source_actions[row], dtype=np.float32))
                    _, _, _, _ = absolute_env.step(_decode_absolute(demo_normalized[row], metadata))
                    delta_pos, delta_quat = _eef_pose(delta_env)
                    absolute_pos, absolute_quat = _eef_pose(absolute_env)
                    axis_error = np.abs(absolute_pos - delta_pos)
                    position_error = float(np.linalg.norm(axis_error))
                    dot = float(np.clip(abs(np.dot(delta_quat, absolute_quat)), 0.0, 1.0))
                    orientation_error = float(2.0 * np.arccos(dot) * 180.0 / np.pi)
                    all_position_norm.append(position_error)
                    all_position_axes.append(axis_error)
                    all_orientation_deg.append(orientation_error)
                    if position_error >= args.position_limit_m or orientation_error >= args.orientation_limit_deg:
                        demo_failed += 1
                        label = _phase(row, boundaries)
                        failures.append({
                            "demo": demo_name,
                            "demo_id": int(demo_index),
                            "row": int(row),
                            "phase": label,
                            "eef_position_error_xyz_m": axis_error.tolist(),
                            "eef_position_error_norm_m": position_error,
                            "eef_orientation_error_deg": orientation_error,
                            "position_limit_exceeded": bool(position_error >= args.position_limit_m),
                            "orientation_limit_exceeded": bool(orientation_error >= args.orientation_limit_deg),
                        })
                        phase = phase_summary.setdefault(label, {"failed_steps": 0, "demos": set(), "position_xyz_m": [[], [], []], "position_norm_m": [], "orientation_deg": []})
                        phase["failed_steps"] += 1
                        phase["demos"].add(demo_name)
                        for axis in range(3):
                            phase["position_xyz_m"][axis].append(float(axis_error[axis]))
                        phase["position_norm_m"].append(position_error)
                        phase["orientation_deg"].append(orientation_error)
                per_demo.append({"demo": demo_name, "steps": int(count), "failed_steps": demo_failed})
                cursor += count
                print(f"compared {demo_name} ({demo_index + 1}/{len(names)}) failed_steps={demo_failed}", flush=True)
    finally:
        v20m._close_env(delta_env)
        v20m._close_env(absolute_env)

    pos_norm = np.asarray(all_position_norm, dtype=np.float64)
    pos_axes = np.asarray(all_position_axes, dtype=np.float64)
    orientation = np.asarray(all_orientation_deg, dtype=np.float64)
    failed_mask = (pos_norm >= args.position_limit_m) | (orientation >= args.orientation_limit_deg)
    failed_axes = pos_axes[failed_mask]
    all_axes_summary = {axis: _quantiles(pos_axes[:, i]) for i, axis in enumerate("xyz")}
    failed_axes_summary = {axis: _quantiles(failed_axes[:, i]) for i, axis in enumerate("xyz")}
    phase_output = {}
    for name, values in phase_summary.items():
        phase_output[name] = {
            "failed_steps": int(values["failed_steps"]),
            "demos_with_failures": len(values["demos"]),
            "position_xyz_m": {axis: _quantiles(values["position_xyz_m"][i]) for i, axis in enumerate("xyz")},
            "position_norm_m": _quantiles(values["position_norm_m"]),
            "orientation_deg": _quantiles(values["orientation_deg"]),
        }
    failure_per_demo = sorted(per_demo, key=lambda r: (-r["failed_steps"], r["demo"]))
    p99_pos = float(np.quantile(pos_norm, 0.99))
    p99_ori = float(np.quantile(orientation, 0.99))
    result = {
        "schema_version": "robomimic_v20m_revised_step_gate_v1",
        "dataset_id": metadata["dataset_id"],
        "demo_count": len(per_demo),
        "step_count": int(cursor),
        "normalization_round_trip_max_abs_by_dimension": maxima.tolist(),
        "position_error_norm_m": _quantiles(pos_norm),
        "position_error_xyz_m": all_axes_summary,
        "orientation_error_deg": _quantiles(orientation),
        "failed_step_count": int(np.sum(failed_mask)),
        "failed_step_fraction": float(np.mean(failed_mask)),
        "failed_step_limits": {"position_norm_m": args.position_limit_m, "orientation_deg": args.orientation_limit_deg},
        "failed_step_position_xyz_m": failed_axes_summary,
        "failed_step_phase_summary": phase_output,
        "failed_steps_by_demo": failure_per_demo,
        "failed_steps": failures,
        "p99_gate": {"position_below_1mm": p99_pos < args.position_limit_m, "orientation_below_1deg": p99_ori < args.orientation_limit_deg},
        "passed": p99_pos < args.position_limit_m and p99_ori < args.orientation_limit_deg,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    summary = {k: v for k, v in result.items() if k not in ("failed_steps", "failed_steps_by_demo")}
    summary["failed_demo_count"] = sum(row["failed_steps"] > 0 for row in per_demo)
    print(json.dumps(summary, indent=2), flush=True)


def delta_baseline(args):
    env = v20m._envs(args.dataset, absolute=False)
    per_demo = []
    errors = []
    success_count = 0
    try:
        with h5py.File(args.dataset, "r") as source:
            names = sorted(source["data"].keys(), key=lambda n: int(n.removeprefix("demo_")))
            for demo_index, demo_name in enumerate(names):
                group = source[f"data/{demo_name}"]
                states = group["states"]
                actions = group["actions"]
                env.reset_to(v20m._state_payload(group, np.asarray(states[0])))
                succeeded = False
                for row in range(len(actions)):
                    _, reward, done, info = env.step(np.asarray(actions[row], dtype=np.float32))
                    succeeded = succeeded or v20m._success(env, reward, info)
                    if done:
                        break
                actual = np.asarray(env.get_observation()["object"], dtype=np.float64)[7:10]
                expected = np.asarray(group["next_obs/object"][-1], dtype=np.float64)[7:10]
                error = float(np.linalg.norm(actual - expected))
                errors.append(error)
                success_count += int(succeeded)
                per_demo.append({"demo": demo_name, "success": bool(succeeded), "steps_executed": int(row + 1), "steps_expected": int(len(actions)), "final_object_position_error_m": error})
                print(f"delta baseline {demo_name} ({demo_index + 1}/{len(names)}) success={int(succeeded)} final_error_m={error:.6f}", flush=True)
    finally:
        v20m._close_env(env)
    result = {
        "schema_version": "robomimic_v20m_delta_baseline_v1",
        "demo_count": len(per_demo),
        "success_count": success_count,
        "success_rate": success_count / len(per_demo),
        "final_object_position_error_m": _quantiles(errors),
        "episodes": per_demo,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    compare = subs.add_parser("step-compare")
    compare.add_argument("--dataset", type=Path, required=True)
    compare.add_argument("--raw-actions", type=Path, required=True)
    compare.add_argument("--normalized-actions", type=Path, required=True)
    compare.add_argument("--metadata", type=Path, required=True)
    compare.add_argument("--phase-json", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--position-limit-m", type=float, default=0.001)
    compare.add_argument("--orientation-limit-deg", type=float, default=1.0)
    compare.set_defaults(func=step_compare)
    delta = subs.add_parser("delta-baseline")
    delta.add_argument("--dataset", type=Path, required=True)
    delta.add_argument("--output", type=Path, required=True)
    delta.set_defaults(func=delta_baseline)
    args = parser.parse_args()
    args.dataset = args.dataset.expanduser().resolve()
    args.func(args)


if __name__ == "__main__":
    main()
