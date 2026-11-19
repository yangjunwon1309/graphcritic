#!/usr/bin/env python3
"""Render one successful nested N=1/N=4 video for a v2.0o graph checkpoint."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party/qc"
DQC = ROOT / "third_party/dqc"


def _imports(method: str):
    # The forks both expose top-level ``agents`` and ``utils`` packages.
    import imageio.v2 as imageio
    import jax
    import jax.numpy as jnp
    import numpy as np
    from ml_collections import ConfigDict
    from PIL import Image, ImageDraw, ImageFont
    from robomimic.utils import env_utils as EnvUtils
    from robomimic.utils import file_utils as FileUtils
    from graphcritic.envs.robomimic import load_robomimic_mh

    if method == "qc":
        sys.path.insert(0, str(QC))
        sys.path.insert(1, str(ROOT))
        from agents import agents
        from envs.env_utils import make_env_and_datasets
        from utils.flax_utils import restore_agent_with_file
        from envs.robomimic_utils import RobomimicLowdimWrapper
        return {
            "imageio": imageio, "jax": jax, "jnp": jnp, "np": np,
            "ConfigDict": ConfigDict, "Image": Image, "ImageDraw": ImageDraw,
            "ImageFont": ImageFont, "EnvUtils": EnvUtils, "FileUtils": FileUtils,
            "load_robomimic_mh": load_robomimic_mh, "agents": agents,
            "make_env_and_datasets": make_env_and_datasets,
            "restore_agent_with_file": restore_agent_with_file,
            "RobomimicLowdimWrapper": RobomimicLowdimWrapper,
        }

    sys.path.insert(0, str(DQC))
    sys.path.insert(1, str(ROOT))
    from agents import agents
    from utils.flax_utils import restore_agent
    from utils.robomimic import load_robomimic_fields
    wrapper_path = QC / "envs/robomimic_utils.py"
    wrapper_spec = importlib.util.spec_from_file_location("_v20o_qc_robomimic_wrapper", wrapper_path)
    if wrapper_spec is None or wrapper_spec.loader is None:
        raise RuntimeError(f"could not load QC robomimic wrapper at {wrapper_path}")
    wrapper_module = importlib.util.module_from_spec(wrapper_spec)
    wrapper_spec.loader.exec_module(wrapper_module)
    return {
        "imageio": imageio, "jax": jax, "jnp": jnp, "np": np,
        "ConfigDict": ConfigDict, "Image": Image, "ImageDraw": ImageDraw,
        "ImageFont": ImageFont, "EnvUtils": EnvUtils, "FileUtils": FileUtils,
        "load_robomimic_mh": load_robomimic_mh, "agents": agents,
        "restore_agent": restore_agent, "load_robomimic_fields": load_robomimic_fields,
        "RobomimicLowdimWrapper": wrapper_module.RobomimicLowdimWrapper,
    }


def _font(ImageFont, size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _frame_u8(np, frame):
    result = np.ascontiguousarray(frame, dtype=np.uint8)
    if result.ndim != 3 or result.shape[-1] != 3:
        raise ValueError(f"expected RGB (H,W,3), got {result.shape}")
    if not result.flags["C_CONTIGUOUS"]:
        raise ValueError("frame conversion did not produce C-contiguous bytes")
    return result


def _annotate(ctx, frame, *, title: str, step: int, close: bool, outcome: str):
    np, Image, ImageDraw, ImageFont = (ctx[k] for k in ("np", "Image", "ImageDraw", "ImageFont"))
    image = Image.fromarray(_frame_u8(np, frame), mode="RGB")
    draw = ImageDraw.Draw(image)
    font = _font(ImageFont, 13)
    lines = [title, f"step {step:03d}  gripper: {'CLOSE' if close else 'OPEN'}", f"result: {outcome}"]
    y = 4
    for line in lines:
        draw.rectangle((4, y, min(image.width - 4, 240), y + 16), fill=(0, 0, 0))
        draw.text((7, y + 1), line, fill=(255, 255, 255), font=font)
        y += 17
    return _frame_u8(np, np.asarray(image))


def _make_env(ctx, task: str, dataset_path: Path):
    metadata = ctx["FileUtils"].get_env_metadata_from_dataset(str(dataset_path))
    base = ctx["EnvUtils"].create_env_from_metadata(
        env_meta=metadata, render=False, render_offscreen=True,
    )
    max_len = 300 if task == "can" else 400
    return ctx["RobomimicLowdimWrapper"](base, max_episode_length=max_len)


def _close_env(env):
    close = getattr(env, "close", None)
    if callable(close):
        close()
        return
    close = getattr(getattr(env, "env", None), "close", None)
    if callable(close):
        close()


def _qc_agent(ctx, task: str, run_dir: Path, checkpoint: Path, seed: int):
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ctx["ConfigDict"](flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    data = ctx["load_robomimic_mh"](task)
    example_obs = ctx["jnp"].asarray(data.observations[:1], dtype=ctx["jnp"].float32)
    example_actions = ctx["jnp"].asarray(data.actions[:1], dtype=ctx["jnp"].float32)
    agent = ctx["agents"][config["agent_name"]].create(seed, example_obs, example_actions, config)
    agent = ctx["restore_agent_with_file"](agent, checkpoint)
    return agent, data, flags


def _dqc_agent(ctx, task: str, run_dir: Path, checkpoint: Path, seed: int):
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ctx["ConfigDict"](flags["agent"])
    config["critic_mode"] = flags["critic_mode"]
    fields, data = ctx["load_robomimic_fields"](task)
    obs = ctx["np"].asarray(fields["observations"], dtype=ctx["np"].float32)
    actions = ctx["np"].asarray(fields["actions"], dtype=ctx["np"].float32)
    h = int(config["policy_chunk_size"])
    # DQC's network initializer consumes only these example fields; the
    # checkpoint supplies the trained parameters restored immediately below.
    example_batch = {
        "observations": ctx["jnp"].asarray(obs[:1]),
        "actions": ctx["jnp"].asarray(actions[:1]),
        "high_value_action_chunks": ctx["jnp"].asarray(actions[:h].reshape(1, -1)),
        "high_value_goals": None,
    }
    agent = ctx["agents"][config["agent_name"]].create(seed, example_batch, config)
    checkpoint_step = int(checkpoint.stem.removeprefix("params_"))
    agent = ctx["restore_agent"](agent, str(checkpoint.parent), checkpoint_step)
    return agent, data, flags


def _candidate_chunks(ctx, method: str, agent, observation, seed: int, decision: int, action_dim: int):
    jax, jnp, np = ctx["jax"], ctx["jnp"], ctx["np"]
    horizon = 5
    action_size = action_dim * horizon
    key = jax.random.PRNGKey(0)
    key = jax.random.fold_in(key, int(seed))
    key = jax.random.fold_in(key, int(decision))
    noises = jax.random.normal(key, (4, action_size))
    obs = jnp.asarray(observation, dtype=jnp.float32)
    obs_batch = jnp.broadcast_to(obs, (4, *obs.shape))
    chunks = jnp.clip(agent.compute_flow_actions(obs_batch, noises), -1.0, 1.0)
    if method == "qc":
        qs = agent.network.select("critic")(obs_batch, actions=chunks)
        scores = -jnp.max(jax.nn.softplus(qs), axis=0)
    else:
        qs = agent.network.select("action_critic")(obs_batch, goals=None, actions=chunks)
        scores = jnp.mean(qs, axis=0)
    return np.asarray(jax.device_get(chunks)), np.asarray(jax.device_get(scores)).reshape(-1)


def _episode(ctx, method: str, agent, task: str, dataset_path: Path, seed: int, n: int,
             *, frame_dir: Path | None, label: str):
    np = ctx["np"]
    env = _make_env(ctx, task, dataset_path)
    obs, _ = env.reset(options={"seed": int(seed)})
    action_dim = int(env.action_space.shape[0])
    queue = []
    current = np.zeros(action_dim, dtype=np.float32)
    success = False
    done = False
    length = 0
    decision = 0
    first_render = None
    if frame_dir is not None:
        frame_dir.mkdir(parents=True, exist_ok=True)
    try:
        max_len = 300 if task == "can" else 400
        for t in range(max_len):
            if not queue and not done:
                chunks, scores = _candidate_chunks(ctx, method, agent, obs, seed, decision, action_dim)
                selected = 0 if n == 1 else int(np.argmax(scores[:4]))
                queue.extend(chunks[selected].reshape(5, action_dim))
                decision += 1
            if not done:
                current = np.clip(queue.pop(0), -1.0, 1.0)
                obs, _, terminated, truncated, info = env.step(current)
                done = bool(terminated or truncated)
                length += 1
                success = bool(info.get("success", 0))
            if frame_dir is not None:
                rendered = np.asarray(env.render(mode="rgb_array"))
                if rendered.shape != (256, 256, 3):
                    raise ValueError(f"expected 256x256 agentview, got {rendered.shape}")
                if first_render is None:
                    first_render = {
                        "dtype": str(rendered.dtype), "shape": list(rendered.shape),
                        "C_CONTIGUOUS": bool(rendered.flags["C_CONTIGUOUS"]),
                        "min": int(rendered.min()), "max": int(rendered.max()),
                    }
                frame = _annotate(
                    ctx, rendered, title=f"{label} N={n}", step=length,
                    close=bool(current[6] > 0.0),
                    outcome="SUCCESS" if success else ("FAIL" if done else "RUNNING"),
                )
                ctx["imageio"].imwrite(frame_dir / f"{t:04d}.png", frame)
            if done:
                break
    finally:
        _close_env(env)
    return {"success": success, "length": length, "frame_count": length,
            "first_render": first_render}


def _render_pair(ctx, method: str, agent, task: str, dataset_path: Path, seed: int,
                 output_dir: Path, label: str):
    np, imageio = ctx["np"], ctx["imageio"]
    scratch = output_dir / f".{label}_seed{seed}.frames"
    shutil.rmtree(scratch, ignore_errors=True)
    try:
        # Panels are rendered sequentially to avoid keeping two GL contexts or
        # a video-sized frame list alive. Each rendered panel is streamed to disk.
        n1 = _episode(ctx, method, agent, task, dataset_path, seed, 1,
                      frame_dir=scratch / "n1", label=label)
        n4 = _episode(ctx, method, agent, task, dataset_path, seed, 4,
                      frame_dir=scratch / "n4", label=label)
        if not n4["success"]:
            raise RuntimeError(f"selected N=4 seed lost success on rerender: N1={n1}, N4={n4}")
        frame_count = max(n1["frame_count"], n4["frame_count"])
        video = output_dir / f"{label}_300000_seed{seed}.mp4"
        first_png = output_dir / f"{label}_300000_seed{seed}_first_frame.png"
        writer = None
        try:
            for t in range(frame_count):
                left = imageio.imread(scratch / "n1" / f"{min(t, n1['frame_count']-1):04d}.png")
                right = imageio.imread(scratch / "n4" / f"{min(t, n4['frame_count']-1):04d}.png")
                composite = np.ascontiguousarray(np.concatenate((left, right), axis=1), dtype=np.uint8)
                if composite.shape != (256, 512, 3):
                    raise ValueError(f"expected 512x256 side-by-side frame, got {composite.shape}")
                if t == 0:
                    imageio.imwrite(first_png, composite)
                    writer = imageio.get_writer(
                        str(video), fps=20, codec="libx264", pixelformat="yuv420p",
                        ffmpeg_params=["-preset", "veryfast"], macro_block_size=16,
                    )
                writer.append_data(composite)
        finally:
            if writer is not None:
                writer.close()
        return {
            "task": task, "method": method, "checkpoint_step": 300000,
            "reset_seed": seed, "N1": n1, "N4": n4,
            "video_path": str(video.relative_to(ROOT)),
            "first_frame_png": str(first_png.relative_to(ROOT)),
            "codec": "H.264/libx264", "pix_fmt": "yuv420p", "fps": 20,
            "resolution": "512x256; two 256x256 agentview panels; N=1 | N=4",
            "vertical_flip": False, "panel_axis": 1,
        }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("can", "square"))
    parser.add_argument("--method", required=True, choices=("qc", "dqc"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seed", type=int, default=49)
    args = parser.parse_args()
    ctx = _imports(args.method)
    if args.method == "qc":
        agent, data, flags = _qc_agent(ctx, args.task, args.run_dir.resolve(), args.checkpoint.resolve(), 0)
    else:
        agent, data, flags = _dqc_agent(ctx, args.task, args.run_dir.resolve(), args.checkpoint.resolve(), 0)
    if args.method == "qc" and flags["agent"].get("critic_mode") != "graph":
        raise ValueError("QC checkpoint must be a graph critic")
    if args.method == "dqc" and flags["critic_mode"] != "graph":
        raise ValueError("DQC checkpoint must be graph mode")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(data.path)

    selected_seed = None
    first_n4_success_seed = None
    trial_summary = []
    for seed in range(args.max_seed + 1):
        n1 = _episode(ctx, args.method, agent, args.task, dataset_path, seed, 1,
                      frame_dir=None, label=f"{args.method}_{args.task}")
        n4 = _episode(ctx, args.method, agent, args.task, dataset_path, seed, 4,
                      frame_dir=None, label=f"{args.method}_{args.task}")
        trial_summary.append({"seed": seed, "N1": n1, "N4": n4})
        print(f"seed={seed} N1={int(n1['success'])}/{n1['length']} N4={int(n4['success'])}/{n4['length']}", flush=True)
        if n4["success"] and first_n4_success_seed is None:
            first_n4_success_seed = seed
        if n1["success"] and n4["success"]:
            selected_seed = seed
            break
    if selected_seed is None:
        selected_seed = first_n4_success_seed
    if selected_seed is None:
        raise RuntimeError(f"no N=4 success found for seeds 0..{args.max_seed}")

    label = f"{args.method}_{args.task}_graph"
    result = _render_pair(ctx, args.method, agent, args.task, dataset_path,
                          selected_seed, args.output_dir.resolve(), label)
    result["seed_search"] = trial_summary
    result["seed_selection"] = (
        "first seed where both N=1 and N=4 succeed"
        if result["N1"]["success"] else "first N=4 success; N=1 shown as paired reference"
    )
    result_path = args.output_dir / f"{label}_300000_seed{selected_seed}.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    _close_env(None)
    del agent, data
    gc.collect()
    ctx["jax"].clear_caches()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
