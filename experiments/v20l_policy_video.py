#!/usr/bin/env python3
"""Stream one paired N=1/N=32 robomimic policy comparison to H.264."""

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

import imageio_ffmpeg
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
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    font = _font(13)
    lines = [title, f"step {step:03d}  gripper: {'CLOSE' if close else 'OPEN'}", f"result: {outcome}"]
    y = 4
    for line in lines:
        draw.rectangle((4, y, min(image.width - 4, 240), y + 16), fill=(0, 0, 0))
        draw.text((7, y + 1), line, fill=(255, 255, 255), font=font)
        y += 17
    return np.asarray(image)


def _paired_chunks(agent, observation: np.ndarray, seed: int, decision: int, action_size: int):
    c1, s1, _ = _candidate_batch(agent, observation, seed, decision, action_size, 1)
    c32, s32, _ = _candidate_batch(agent, observation, seed, decision, action_size, 32)
    return c1[0].reshape(5, -1), c32[int(np.argmax(s32))].reshape(5, -1)


def _video(run_dir: Path, checkpoint: Path, *, condition: str, step: int,
           seed: int, output: Path) -> dict:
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
    action_dim = int(data.actions.shape[-1])
    horizon = int(flags["horizon_length"])
    action_size = action_dim * horizon
    env1 = _make_render_env(data.path)
    env32 = _make_render_env(data.path)
    writer = None
    length1 = length32 = 0
    success1 = success32 = False
    done1 = done32 = False
    queue1: list[np.ndarray] = []
    queue32: list[np.ndarray] = []
    obs1, _ = env1.reset(options={"seed": seed})
    obs32, _ = env32.reset(options={"seed": seed})
    if not np.allclose(obs1, obs32, atol=1e-7, rtol=0.0):
        raise ValueError("paired video environments did not reset to the same observation")
    decision1 = decision32 = 0
    current1 = np.zeros(action_dim, dtype=np.float32)
    current32 = np.zeros(action_dim, dtype=np.float32)
    info1: dict = {}
    info32: dict = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = imageio_ffmpeg.write_frames(
            str(output), (512, 256), fps=20, codec="libx264", pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p", quality=8, output_params=["-preset", "veryfast"],
        )
        writer.send(None)
        for t in range(400):
            if not done1 and not queue1:
                chunk1, _ = _paired_chunks(agent, obs1, seed, decision1, action_size)
                queue1.extend(chunk1)
                decision1 += 1
            if not done32 and not queue32:
                _, chunk32 = _paired_chunks(agent, obs32, seed, decision32, action_size)
                queue32.extend(chunk32)
                decision32 += 1
            if not done1:
                current1 = np.clip(queue1.pop(0), -1.0, 1.0)
                obs1, reward1, term1, trunc1, info1 = env1.step(current1)
                done1 = bool(term1 or trunc1)
                length1 += 1
                success1 = bool(info1.get("success", 0))
            if not done32:
                current32 = np.clip(queue32.pop(0), -1.0, 1.0)
                obs32, reward32, term32, trunc32, info32 = env32.step(current32)
                done32 = bool(term32 or trunc32)
                length32 += 1
                success32 = bool(info32.get("success", 0))
            frame1 = env1.render(mode="rgb_array")
            frame32 = env32.render(mode="rgb_array")
            frame1 = _annotate(frame1, title=f"{condition} N=1", step=length1,
                               close=bool(current1[6] > 0.0),
                               outcome="SUCCESS" if success1 else ("FAIL" if done1 else "RUNNING"))
            frame32 = _annotate(frame32, title=f"{condition} N=32", step=length32,
                                close=bool(current32[6] > 0.0),
                                outcome="SUCCESS" if success32 else ("FAIL" if done32 else "RUNNING"))
            writer.send(np.concatenate((frame1, frame32), axis=1))
            if done1 and done32:
                break
        result = {
            "condition": condition,
            "checkpoint_step": int(step),
            "reset_seed": int(seed),
            "N1": {"success": success1, "length": length1},
            "N32": {"success": success32, "length": length32},
            "video_path": str(output.relative_to(ROOT)),
            "codec": "H.264 / libx264",
            "fps": 20,
            "resolution": "512x256 side-by-side (two 256x256 agentview panels)",
        }
    finally:
        if writer is not None:
            writer.close()
        _close_env(env1)
        _close_env(env32)
        del agent, env1, env32, data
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
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args()
    result = _video(
        args.run_dir.resolve(), args.checkpoint.resolve(), condition=args.condition,
        step=args.checkpoint_step, seed=args.seed, output=args.output.resolve(),
    )
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
