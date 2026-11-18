#!/usr/bin/env python3
"""v2.0n Square BC action/history ablation diagnostics and streamed videos."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party/qc"
for path in (ROOT, QC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import h5py
import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from ml_collections import ConfigDict

import v20m_convert_actions as converter
from agents import agents
from envs.env_utils import make_env_and_datasets
from envs.robomimic_utils import _check_dataset_exists
from envs.v20m_utils import (
    AbsoluteActionHistoryWrapper,
    ObservationHistoryWrapper,
    load_action_override,
    load_observation_override,
)
from utils.datasets import Dataset
from utils.flax_utils import restore_agent_with_file


OUT = ROOT / "outputs/robomimic/square_mh/v20n"
OBS_PATH = ROOT / "outputs/robomimic/square_mh/v20m/observations/observations_relative_pose.npy"
NEXT_OBS_PATH = ROOT / "outputs/robomimic/square_mh/v20m/observations/next_observations_relative_pose.npy"
OBS_META_PATH = ROOT / "outputs/robomimic/square_mh/v20m/observations/observation_metadata.json"
ABS_ACTION_PATH = ROOT / "outputs/robomimic/square_mh/v20m/actions/absolute_actions_normalized.npy"
ABS_ACTION_RAW_PATH = ROOT / "outputs/robomimic/square_mh/v20m/actions/absolute_actions_raw.npy"
ABS_ACTION_META_PATH = ROOT / "outputs/robomimic/square_mh/v20m/actions/action_metadata.json"


def _close_env(env):
    if env is None:
        return
    close = getattr(env, "close", None)
    if callable(close):
        close()
        return
    close = getattr(getattr(env, "env", None), "close", None)
    if callable(close):
        close()


def _demo_names(source):
    return sorted(source["data"].keys(), key=lambda name: int(name.removeprefix("demo_")))


def _row_offsets(source, names):
    result = {}
    cursor = 0
    for name in names:
        count = len(source[f"data/{name}/actions"])
        result[name] = (cursor, cursor + count)
        cursor += count
    return result


def _dataset_id(dataset_path: Path, env_name="square-mh-low_dim"):
    import hashlib
    digest = hashlib.sha256()
    with dataset_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return f"robomimic:{env_name}:{digest.hexdigest()}"


def frame0_report(args):
    dataset_path = Path(_check_dataset_exists("square-mh-low_dim"))
    observations = np.load(OBS_PATH, mmap_mode="r", allow_pickle=False)
    rows = []
    with h5py.File(dataset_path, "r") as source:
        names = _demo_names(source)
        offsets = _row_offsets(source, names)
        for name in names:
            lo, hi = offsets[name]
            if hi - lo < 2:
                continue
            obs0 = np.asarray(observations[lo], dtype=np.float64)
            obs1 = np.asarray(observations[lo + 1], dtype=np.float64)
            obj0, obj1 = obs0[9:23], obs1[9:23]
            source_obj0 = np.asarray(source[f"data/{name}/obs/object"][0], dtype=np.float64)
            rel_q_norm = float(np.linalg.norm(obj0[3:7]))
            world_q_norm = float(np.linalg.norm(obj0[10:14]))
            world_jump = float(np.linalg.norm(obj0[7:10] - obj1[7:10]))
            obj_block_delta = float(np.linalg.norm(obj0 - obj1))
            bad = (
                not np.all(np.isfinite(obj0))
                or not 0.9 <= rel_q_norm <= 1.1
                or not 0.9 <= world_q_norm <= 1.1
                or np.linalg.norm(obj0[0:3]) > 0.5
                or world_jump > 0.05
            )
            history_pair = np.concatenate((obs0, obs0), axis=-1)
            rows.append({
                "demo": name,
                "frame0_object_block_reconstructed": obj0.tolist(),
                "frame0_object_block_hdf5": source_obj0.tolist(),
                "frame1_object_block_reconstructed": obj1.tolist(),
                "relative_position_norm_m": float(np.linalg.norm(obj0[0:3])),
                "relative_quaternion_norm": rel_q_norm,
                "world_position_xyz_m": obj0[7:10].tolist(),
                "world_quaternion_norm": world_q_norm,
                "world_position_jump_to_frame1_m": world_jump,
                "object_block_l2_difference_to_frame1": obj_block_delta,
                "flagged_non_normal": bool(bad),
                "history_pair_equal": bool(np.array_equal(history_pair[:23], obs0)
                                            and np.array_equal(history_pair[23:], obs0)),
            })
    values = np.asarray([row["world_position_jump_to_frame1_m"] for row in rows], dtype=np.float64)
    relative_norm = np.asarray([row["relative_position_norm_m"] for row in rows], dtype=np.float64)
    result = {
        "schema_version": "robomimic_v20n_frame0_history_audit_v1",
        "dataset_path": str(dataset_path.resolve()),
        "demo_count": len(rows),
        "history_input": "[obs0, obs0], assembled by repeating the current first observation",
        "flagged_non_normal_count": int(sum(row["flagged_non_normal"] for row in rows)),
        "world_position_jump_to_frame1_m_p50_p90_max": [
            float(np.quantile(values, q)) for q in (0.5, 0.9)
        ] + [float(np.max(values))],
        "relative_position_norm_m_p50_p90_max": [
            float(np.quantile(relative_norm, q)) for q in (0.5, 0.9)
        ] + [float(np.max(relative_norm))],
        "all_history_pairs_duplicate_exactly": all(row["history_pair_equal"] for row in rows),
        "flagging_rule": "non-finite block, relative/world quaternion norm outside [0.9,1.1], relative-position norm >0.5m, or world-position jump to frame 1 >5cm",
        "per_demo": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_demo"}, indent=2), flush=True)


def _setup_from_flags(run_dir: Path, seed: int):
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    absolute = flags.get("robomimic_absolute_actions") is not None
    env, eval_env, dataset, _ = make_env_and_datasets(
        flags["env_name"], robomimic_input_type="absolute" if absolute else None,
    )
    dataset_path = Path(_check_dataset_exists(flags["env_name"]))
    dataset_id = _dataset_id(dataset_path, flags["env_name"])
    fields = dict(dataset)
    metadata = None
    if absolute:
        metadata_path = Path(flags["robomimic_action_metadata"])
        action_override, metadata = load_action_override(
            flags["robomimic_absolute_actions"], metadata_path,
            dataset["observations"], dataset_id,
        )
        fields["actions"] = action_override
    canonical = bool(flags.get("robomimic_canonicalize_relative_pose", False))
    observation_paths = (
        flags.get("robomimic_observations"), flags.get("robomimic_next_observations"),
        flags.get("robomimic_observation_metadata"),
    )
    if canonical != all(path is not None for path in observation_paths):
        raise ValueError("saved observation pose-reconstruction flags do not match their memmaps")
    if canonical:
        obs, next_obs, _ = load_observation_override(
            *observation_paths, dataset["observations"], dataset["next_observations"], dataset_id,
        )
        fields["observations"] = obs
        fields["next_observations"] = next_obs
    dataset = Dataset.create(**fields)
    history = bool(flags.get("robomimic_two_frame_history", False))
    dataset.two_frame_history = history
    if absolute:
        env = AbsoluteActionHistoryWrapper(
            env, metadata, two_frame_history=history, canonicalize_relative_pose=canonical,
        )
        eval_env = AbsoluteActionHistoryWrapper(
            eval_env, metadata, two_frame_history=history, canonicalize_relative_pose=canonical,
        )
    elif history or canonical:
        env = ObservationHistoryWrapper(env, two_frame_history=history, canonicalize_relative_pose=canonical)
        eval_env = ObservationHistoryWrapper(eval_env, two_frame_history=history, canonicalize_relative_pose=canonical)
    example = dataset.sample(())
    agent = agents[config["agent_name"]].create(
        seed, example["observations"], example["actions"], config,
    )
    return flags, config, env, eval_env, dataset, metadata, agent, dataset_path


def _heldout_names(split_path: Path):
    metadata = json.loads(split_path.read_text())
    return metadata["heldout_better_demos"]


def _rotation_error_degrees(predicted_rot6d, target_rot6d):
    pred = Rotation.from_matrix(converter.rot6d_to_matrix(predicted_rot6d))
    target = Rotation.from_matrix(converter.rot6d_to_matrix(target_rot6d))
    return float(np.degrees((pred.inv() * target).magnitude()))


def heldout_mode(args):
    run_dir = args.run_dir.resolve()
    flags, config, env, eval_env, dataset, metadata, agent, dataset_path = _setup_from_flags(run_dir, 0)
    checkpoint = args.checkpoint.resolve()
    agent = restore_agent_with_file(agent, checkpoint)
    split_path = run_dir / "training_data_split.json"
    heldout = _heldout_names(split_path)
    history = bool(flags.get("robomimic_two_frame_history", False))
    names = []
    row_indices = []
    with h5py.File(dataset_path, "r") as source:
        sorted_names = _demo_names(source)
        offsets = _row_offsets(source, sorted_names)
        for name in heldout:
            if name not in offsets:
                raise ValueError(f"held-out demo {name} is not in the HDF5 dataset")
            lo, hi = offsets[name]
            names.append({"demo": name, "rows": hi - lo})
            row_indices.extend(range(lo, hi))
    row_indices = np.asarray(row_indices, dtype=np.int64)
    base_obs = dataset["observations"]
    actor_obs = dataset._history_at(row_indices) if history else np.asarray(base_obs[row_indices])
    action_dim = int(dataset["actions"].shape[-1])
    horizon = int(flags["horizon_length"])
    action_size = action_dim * horizon
    noise = np.asarray(jax.device_get(jax.random.normal(
        jax.random.PRNGKey(20261118), (len(row_indices), action_size), dtype=jnp.float32,
    )), dtype=np.float32)
    predictions = np.empty((len(row_indices), action_dim), dtype=np.float32)
    batch_size = 128
    for start in range(0, len(row_indices), batch_size):
        stop = min(len(row_indices), start + batch_size)
        output = agent.compute_flow_actions(
            jnp.asarray(actor_obs[start:stop], dtype=jnp.float32),
            jnp.asarray(noise[start:stop], dtype=jnp.float32),
        )
        output = np.asarray(jax.device_get(output), dtype=np.float32).reshape(stop - start, horizon, action_dim)
        predictions[start:stop] = output[:, 0]

    data_abs = np.load(ABS_ACTION_RAW_PATH, mmap_mode="r", allow_pickle=False)
    pred_abs = np.empty((len(row_indices), 10), dtype=np.float32)
    if flags.get("robomimic_absolute_actions") is not None:
        for index, prediction in enumerate(predictions):
            decoded = converter.unnormalize_actions(
                prediction,
                np.asarray(metadata["action_min"], dtype=np.float32),
                np.asarray(metadata["action_max"], dtype=np.float32),
            )
            pred_abs[index, :3] = decoded[:3]
            pred_abs[index, 3:9] = decoded[3:9]
            pred_abs[index, 9] = decoded[9]
    else:
        delta_env = converter._envs(dataset_path, absolute=False)
        try:
            with h5py.File(dataset_path, "r") as source:
                cursor = 0
                for record in names:
                    name = record["demo"]
                    group = source[f"data/{name}"]
                    states = group["states"]
                    count = len(group["actions"])
                    delta_env.reset_to(converter._state_payload(group, np.asarray(states[0])))
                    robot = delta_env.env.robots[0]
                    controller = robot.composite_controller.get_controller("right")
                    lo = offsets[name][0]
                    for frame in range(count):
                        delta_env.reset_to({"states": np.asarray(states[frame])})
                        robot.control(predictions[cursor], policy_step=True)
                        pred_abs[cursor, :3] = np.asarray(controller.goal_pos, dtype=np.float32)
                        pred_abs[cursor, 3:9] = converter.matrix_to_rot6d(np.asarray(controller.goal_ori))
                        pred_abs[cursor, 9] = predictions[cursor, 6]
                        cursor += 1
        finally:
            converter._close_env(delta_env)

    position_errors_mm = np.linalg.norm(pred_abs[:, :3] - data_abs[row_indices, :3], axis=1) * 1000.0
    rotation_errors_deg = np.asarray([
        _rotation_error_degrees(pred_abs[i, 3:9], data_abs[row, 3:9])
        for i, row in enumerate(row_indices)
    ], dtype=np.float64)
    predicted_close = pred_abs[:, 9] > 0.0
    data_close = np.asarray(data_abs[row_indices, 9]) > 0.0
    result = {
        "schema_version": "robomimic_v20n_heldout_action_error_v1",
        "condition": args.condition,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "heldout_demos": names,
        "heldout_row_count": int(len(row_indices)),
        "actor_noise_seed": 20261118,
        "first_action_only": True,
        "position_error_mm_p50_p90": [float(np.quantile(position_errors_mm, q)) for q in (0.5, 0.9)],
        "rotation_error_degrees_p50_p90": [float(np.quantile(rotation_errors_deg, q)) for q in (0.5, 0.9)],
        "gripper_open_close_sign_match_fraction": float(np.mean(predicted_close == data_close)),
        "position_error_mm_by_demo": {
            name["demo"]: {
                "p50": float(np.quantile(position_errors_mm[sum(x["rows"] for x in names[:idx]):sum(x["rows"] for x in names[:idx + 1])], 0.5)),
                "p90": float(np.quantile(position_errors_mm[sum(x["rows"] for x in names[:idx]):sum(x["rows"] for x in names[:idx + 1])], 0.9)),
            }
            for idx, name in enumerate(names)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    _close_env(env)
    _close_env(eval_env)
    del agent, dataset, env, eval_env
    gc.collect()
    jax.clear_caches()


def _font(size=14):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _annotate(frame, *, condition, step, closing, outcome):
    image = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    font = _font(13)
    lines = [condition, f"step {step:03d}  gripper: {'CLOSE' if closing else 'OPEN'}", f"result: {outcome}"]
    y = 5
    for line in lines:
        draw.rectangle((4, y, min(image.width - 4, 270), y + 17), fill=(0, 0, 0))
        draw.text((7, y + 1), line, fill=(255, 255, 255), font=font)
        y += 18
    output = np.ascontiguousarray(np.asarray(image), dtype=np.uint8)
    if output.ndim != 3 or output.shape[-1] != 3 or not output.flags["C_CONTIGUOUS"]:
        raise ValueError("rendered frame is not contiguous uint8 RGB")
    return output


def video_mode(args):
    run_dir = args.run_dir.resolve()
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    absolute = flags.get("robomimic_absolute_actions") is not None
    history = bool(flags.get("robomimic_two_frame_history", False))
    action_dim = 10 if absolute else 7
    observation_dim = 23 * (2 if history else 1)
    example_observation = np.zeros((observation_dim,), dtype=np.float32)
    example_action = np.zeros((action_dim,), dtype=np.float32)
    agent = agents[config["agent_name"]].create(
        args.seed, jnp.asarray(example_observation), jnp.asarray(example_action), config,
    )
    agent = restore_agent_with_file(agent, args.checkpoint.resolve())
    metadata = None
    if absolute:
        metadata = json.loads(Path(flags["robomimic_action_metadata"]).read_text())
    dataset_path = Path(_check_dataset_exists(flags["env_name"]))
    from envs.robomimic_utils import RobomimicLowdimWrapper
    from robomimic.utils import env_utils as EnvUtils
    from robomimic.utils import file_utils as FileUtils
    env_meta = FileUtils.get_env_metadata_from_dataset(str(dataset_path))
    right = env_meta["env_kwargs"]["controller_configs"]["body_parts"]["right"]
    right["input_type"] = "absolute" if absolute else "delta"
    right["control_delta"] = not absolute
    base = EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=True, use_image_obs=False,
    )
    eval_env = RobomimicLowdimWrapper(base, max_episode_length=400)
    canonical = bool(flags.get("robomimic_canonicalize_relative_pose", False))
    if absolute:
        eval_env = AbsoluteActionHistoryWrapper(
            eval_env, metadata, two_frame_history=history, canonicalize_relative_pose=canonical,
        )
    elif history or canonical:
        eval_env = ObservationHistoryWrapper(
            eval_env, two_frame_history=history, canonicalize_relative_pose=canonical,
        )
    horizon = int(flags["horizon_length"])
    action_size = action_dim * horizon
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    first_frame_png = args.first_frame_png.resolve() if args.first_frame_png else None
    writer = None
    success = False
    done = False
    length = 0
    decision = 0
    queue = []
    current = np.zeros(action_dim, dtype=np.float32)
    first_frame_stats = None
    try:
        observation, _ = eval_env.reset(options={"seed": args.seed})
        while length < 400:
            if not done and not queue:
                key = jax.random.fold_in(jax.random.PRNGKey(0), int(args.seed))
                key = jax.random.fold_in(key, decision)
                noise = jax.random.normal(key, (action_size,), dtype=jnp.float32)
                chunk = agent.compute_flow_actions(
                    jnp.asarray(observation, dtype=jnp.float32), noise,
                )
                queue.extend(np.asarray(jax.device_get(chunk), dtype=np.float32).reshape(horizon, action_dim))
                decision += 1
            if not done:
                current = np.clip(queue.pop(0), -1.0, 1.0)
                observation, reward, terminated, truncated, info = eval_env.step(current)
                length += 1
                success = success or bool(info.get("success", False)) or float(reward) > 0.0
                done = bool(terminated or truncated)
            frame = np.asarray(eval_env.render())
            if first_frame_stats is None:
                first_frame_stats = {
                    "dtype": str(frame.dtype), "shape": list(frame.shape),
                    "C_CONTIGUOUS": bool(frame.flags["C_CONTIGUOUS"]),
                    "min": int(frame.min()), "max": int(frame.max()),
                }
            frame = np.ascontiguousarray(frame, dtype=np.uint8)
            if frame.shape != (256, 256, 3):
                raise ValueError(f"expected 256x256 RGB render, got {frame.shape}")
            if first_frame_png is not None and length <= 1:
                first_frame_png.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame, mode="RGB").save(first_frame_png)
            outcome = "SUCCESS" if success else ("FAIL" if done else "RUNNING")
            frame = _annotate(
                frame, condition=args.condition, step=length,
                closing=bool(current[6] > 0.0), outcome=outcome,
            )
            if writer is None:
                writer = imageio.get_writer(
                    str(output), fps=20, codec="libx264", pixelformat="yuv420p",
                    ffmpeg_params=["-preset", "veryfast"], macro_block_size=16,
                )
            writer.append_data(frame)
            if done:
                break
    finally:
        if writer is not None:
            writer.close()
        _close_env(eval_env)
    result = {
        "schema_version": "robomimic_v20n_bc_video_v1",
        "condition": args.condition,
        "seed": int(args.seed),
        "checkpoint": str(args.checkpoint.resolve()),
        "success": bool(success),
        "episode_length": int(length),
        "video_path": str(output.relative_to(ROOT)),
        "frame_count": int(length),
        "fps": 20,
        "codec": "H.264/libx264",
        "pixelformat": "yuv420p",
        "resolution": "256x256 agentview",
        "first_render_frame": first_frame_stats,
    }
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    del agent
    gc.collect()
    jax.clear_caches()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    frame = sub.add_parser("frame0")
    frame.add_argument("--output", type=Path, required=True)
    frame.set_defaults(function=frame0_report)
    heldout = sub.add_parser("heldout")
    heldout.add_argument("--run-dir", type=Path, required=True)
    heldout.add_argument("--checkpoint", type=Path, required=True)
    heldout.add_argument("--condition", required=True)
    heldout.add_argument("--output", type=Path, required=True)
    heldout.set_defaults(function=heldout_mode)
    video = sub.add_parser("video")
    video.add_argument("--run-dir", type=Path, required=True)
    video.add_argument("--checkpoint", type=Path, required=True)
    video.add_argument("--condition", required=True)
    video.add_argument("--seed", type=int, required=True)
    video.add_argument("--output", type=Path, required=True)
    video.add_argument("--result-json", type=Path, required=True)
    video.add_argument("--first-frame-png", type=Path)
    video.set_defaults(function=video_mode)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
