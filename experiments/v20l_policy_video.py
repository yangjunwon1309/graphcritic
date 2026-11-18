#!/usr/bin/env python3
"""Stream one paired N=1/N=4 robomimic policy comparison to H.264."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party/qc"
for path in (ROOT, QC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict
from PIL import Image, ImageDraw, ImageFont

from agents import agents
from envs.robomimic_utils import RobomimicLowdimWrapper
from robomimic.utils import env_utils as EnvUtils
from robomimic.utils import file_utils as FileUtils
from utils.flax_utils import restore_agent_with_file

from experiments.v20h_nsweep_eval import _candidate_batch, _close_env
from graphcritic.envs.robomimic import load_robomimic_mh


def _make_render_env(dataset_path: Path):
    metadata = FileUtils.get_env_metadata_from_dataset(str(dataset_path))
    base = EnvUtils.create_env_from_metadata(
        env_meta=metadata,
        render=False,
        render_offscreen=True,
    )
    return RobomimicLowdimWrapper(base, max_episode_length=400)


def _font(size: int):
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        return ImageFont.truetype(font_path, size=size)
    except OSError:
        return ImageFont.load_default()


def _annotate(frame: np.ndarray, *, title: str, step: int, close: bool, outcome: str) -> np.ndarray:
    frame = _frame_u8(frame)
    image = Image.fromarray(frame, mode="RGB")
    draw = ImageDraw.Draw(image)
    font = _font(13)
    lines = [title, f"step {step:03d}  gripper: {'CLOSE' if close else 'OPEN'}", f"result: {outcome}"]
    y = 4
    for line in lines:
        draw.rectangle((4, y, min(image.width - 4, 240), y + 16), fill=(0, 0, 0))
        draw.text((7, y + 1), line, fill=(255, 255, 255), font=font)
        y += 17
    return _frame_u8(np.asarray(image))


def _frame_u8(frame: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(frame, dtype=np.uint8).copy(order="C")
    if result.ndim != 3 or result.shape[-1] != 3:
        raise ValueError(f"expected RGB frame with shape (H,W,3), got {result.shape}")
    if not result.flags["C_CONTIGUOUS"]:
        raise ValueError("RGB frame is not C contiguous after normalization")
    return result


def _frame_stats(frame: np.ndarray) -> dict:
    return {
        "dtype": str(frame.dtype),
        "shape": list(frame.shape),
        "C_CONTIGUOUS": bool(frame.flags["C_CONTIGUOUS"]),
        "min": int(frame.min()),
        "max": int(frame.max()),
    }


def _paired_chunks(agent, observation: np.ndarray, seed: int, decision: int, action_size: int):
    # Evaluate one proposal batch. N=1 is its first proposal; N=4 selects from
    # that same four-proposal prefix, matching the nested N-sweep convention.
    chunks, scores, _ = _candidate_batch(agent, observation, seed, decision, action_size, 4)
    selected4 = int(np.argmax(scores[:4]))
    return chunks[0].reshape(5, -1), chunks[selected4].reshape(5, -1)


def _run_panel(agent, dataset, *, run_dir: Path, condition: str, seed: int,
               candidate_count: int, frame_dir: Path) -> dict:
    flags = json.loads((run_dir / "flags.json").read_text())
    horizon = int(flags["horizon_length"])
    action_dim = int(dataset.actions.shape[-1])
    action_size = action_dim * horizon
    env = _make_render_env(dataset.path)
    observation, _ = env.reset(options={"seed": seed})
    queue: list[np.ndarray] = []
    decision = 0
    current = np.zeros(action_dim, dtype=np.float32)
    success = False
    done = False
    length = 0
    first_render_stats = None
    frame_dir.mkdir(parents=True, exist_ok=True)
    try:
        for t in range(400):
            if not done and not queue:
                chunk1, chunk4 = _paired_chunks(agent, observation, seed, decision, action_size)
                queue.extend(chunk1 if candidate_count == 1 else chunk4)
                decision += 1
            if not done:
                current = np.clip(queue.pop(0), -1.0, 1.0)
                observation, _, terminated, truncated, info = env.step(current)
                done = bool(terminated or truncated)
                length += 1
                success = bool(info.get("success", 0))
            rendered = np.asarray(env.render(mode="rgb_array"))
            raw_stats = _frame_stats(rendered)
            frame = _frame_u8(rendered)
            if frame.shape != (256, 256, 3):
                raise ValueError(f"expected 256x256 RGB render, got {frame.shape}")
            if first_render_stats is None:
                first_render_stats = raw_stats
            frame = _annotate(
                frame, title=f"{condition} N={candidate_count}", step=length,
                close=bool(current[6] > 0.0),
                outcome="SUCCESS" if success else ("FAIL" if done else "RUNNING"),
            )
            imageio.imwrite(frame_dir / f"{t:04d}.png", frame)
            if done:
                break
    finally:
        _close_env(env)
    return {
        "success": success,
        "length": length,
        "frame_count": length,
        "first_raw_render": first_render_stats,
    }


def _video(run_dir: Path, checkpoint: Path, *, condition: str, step: int,
           seed: int, output: Path, first_frame_output: Path) -> dict:
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    if config.get("critic_mode") != "graph" or config.get("actor_type") != "best-of-n":
        raise ValueError("paired video renderer requires a graph best-of-N checkpoint")
    data = load_robomimic_mh("square")
    example_obs = jnp.asarray(data.observations[:1], dtype=jnp.float32)
    example_actions = jnp.asarray(data.actions[:1], dtype=jnp.float32)
    agent = agents[config["agent_name"]].create(seed, example_obs, example_actions, config)
    agent = restore_agent_with_file(agent, checkpoint)
    writer = None
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_root = output.parent / f".{output.stem}.frames"
    shutil.rmtree(frame_root, ignore_errors=True)
    try:
        n1_result = _run_panel(
            agent, data, run_dir=run_dir, condition=condition, seed=seed,
            candidate_count=1, frame_dir=frame_root / "n1",
        )
        n4_result = _run_panel(
            agent, data, run_dir=run_dir, condition=condition, seed=seed,
            candidate_count=4, frame_dir=frame_root / "n4",
        )
        frame_count = max(n1_result["frame_count"], n4_result["frame_count"])
        first_frame_diagnostics = {
            "N1_render": n1_result["first_raw_render"],
            "N4_render": n4_result["first_raw_render"],
            "vertical_flip_applied": False,
            "panel_axis": 1,
        }
        for t in range(frame_count):
            left_index = min(t, n1_result["frame_count"] - 1)
            right_index = min(t, n4_result["frame_count"] - 1)
            frame1 = _frame_u8(imageio.imread(frame_root / "n1" / f"{left_index:04d}.png"))
            frame4 = _frame_u8(imageio.imread(frame_root / "n4" / f"{right_index:04d}.png"))
            composite = _frame_u8(np.concatenate((frame1, frame4), axis=1))
            if composite.shape != (256, 512, 3):
                raise ValueError(f"expected 512x256 side-by-side RGB frame, got {composite.shape}")
            if t == 0:
                first_frame_output.parent.mkdir(parents=True, exist_ok=True)
                imageio.imwrite(first_frame_output, composite)
                first_frame_diagnostics["composite"] = _frame_stats(composite)
                print(json.dumps({"first_frame_diagnostics": first_frame_diagnostics}), flush=True)
                writer = imageio.get_writer(
                    str(output), fps=20, codec="libx264", pixelformat="yuv420p",
                    ffmpeg_params=["-preset", "veryfast"], macro_block_size=16,
                )
            if writer is None:
                raise RuntimeError("video writer was not initialized")
            writer.append_data(composite)
        result = {
            "condition": condition,
            "checkpoint_step": int(step),
            "reset_seed": int(seed),
            "N1": {"success": n1_result["success"], "length": n1_result["length"]},
            "N4": {"success": n4_result["success"], "length": n4_result["length"]},
            "video_path": str(output.relative_to(ROOT)),
            "first_frame_png": str(first_frame_output.relative_to(ROOT)),
            "codec": "H.264 / libx264",
            "fps": 20,
            "pixel_format": "yuv420p",
            "resolution": "512x256 side-by-side (two 256x256 agentview panels)",
            "first_frame_diagnostics": first_frame_diagnostics,
        }
    finally:
        if writer is not None:
            writer.close()
        shutil.rmtree(frame_root, ignore_errors=True)
        del agent, data
        gc.collect()
        jax.clear_caches()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-frame-output", type=Path)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args()
    first_frame_output = args.first_frame_output or args.output.with_name(f"{args.output.stem}_first_frame.png")
    result = _video(
        args.run_dir.resolve(), args.checkpoint.resolve(), condition=args.condition,
        step=args.checkpoint_step, seed=args.seed, output=args.output.resolve(),
        first_frame_output=first_frame_output.resolve(),
    )
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
