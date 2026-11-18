#!/usr/bin/env python3
"""Save and describe the first RGB render used by the v2.0l video path."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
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

from agents import agents
from experiments.v20h_nsweep_eval import _candidate_batch, _close_env
from experiments.v20l_policy_video import _frame_u8, _make_render_env
from graphcritic.envs.robomimic import load_robomimic_mh
from utils.flax_utils import restore_agent_with_file


def _frame_stats(frame: np.ndarray) -> dict:
    return {
        "dtype": str(frame.dtype),
        "shape": list(frame.shape),
        "C_CONTIGUOUS": bool(frame.flags["C_CONTIGUOUS"]),
        "min": int(frame.min()),
        "max": int(frame.max()),
    }


def diagnose(run_dir: Path, checkpoint: Path, seed: int, png_path: Path) -> dict:
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    data = load_robomimic_mh("square")
    agent = agents[config["agent_name"]].create(
        seed,
        jnp.asarray(data.observations[:1], dtype=jnp.float32),
        jnp.asarray(data.actions[:1], dtype=jnp.float32),
        config,
    )
    agent = restore_agent_with_file(agent, checkpoint)
    env = _make_render_env(data.path)
    try:
        observation, _ = env.reset(options={"seed": seed})
        action_size = int(data.actions.shape[-1]) * int(flags["horizon_length"])
        chunks, _, _ = _candidate_batch(agent, observation, seed, 0, action_size, 1)
        action = np.clip(chunks[0].reshape(5, -1)[0], -1.0, 1.0)
        env.step(action)
        rendered = np.asarray(env.render(mode="rgb_array"))
        raw_stats = _frame_stats(rendered)
        rgb = _frame_u8(rendered)
        normalized_stats = _frame_stats(rgb)
        if rgb.shape != (256, 256, 3):
            raise ValueError(f"expected agentview RGB shape (256,256,3), received {rgb.shape}")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(png_path, rgb)
        result = {
            "source": "v2.0g graph V1 checkpoint 250k, N=1, first environment step",
            "reset_seed": seed,
            "render_environment": {
                "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
                "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
            },
            "raw_frame": raw_stats,
            "normalized_frame": normalized_stats,
            "vertical_flip_applied": False,
            "png_path": str(png_path.relative_to(ROOT)),
        }
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return result
    finally:
        _close_env(env)
        del agent, env, data
        gc.collect()
        jax.clear_caches()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.run_dir.resolve(), args.checkpoint.resolve(), args.seed, args.png.resolve())
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
