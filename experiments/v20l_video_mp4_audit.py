#!/usr/bin/env python3
"""Probe an existing v2.0l movie, extract frames, and compare to render PNG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffprobe", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--render-png", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    probe_cmd = [
        str(args.ffprobe), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate",
        "-of", "json", str(args.video),
    ]
    probe = subprocess.run(probe_cmd, check=True, capture_output=True, text=True)
    probe_json = json.loads(probe.stdout)
    (args.output_dir / "original_ffprobe.json").write_text(json.dumps(probe_json, indent=2) + "\n")

    pattern = args.output_dir / "original_frame_%02d.png"
    extract_cmd = [
        str(args.ffmpeg), "-hide_banner", "-loglevel", "warning", "-y", "-i", str(args.video),
        "-vf", "select=eq(n\\,0)+eq(n\\,10)+eq(n\\,20)", "-vsync", "0", "-frames:v", "3", str(pattern),
    ]
    subprocess.run(extract_cmd, check=True, capture_output=True, text=True)

    render = np.asarray(imageio.imread(args.render_png), dtype=np.uint8)
    if render.shape != (256, 256, 3):
        raise ValueError(f"render PNG has unexpected shape: {render.shape}")
    extracted_paths = sorted(args.output_dir.glob("original_frame_*.png"))
    if len(extracted_paths) != 3:
        raise RuntimeError(f"expected three decoded frames, found {len(extracted_paths)}")
    frames = [np.asarray(imageio.imread(path), dtype=np.uint8) for path in extracted_paths]
    if any(frame.shape != (256, 512, 3) for frame in frames):
        raise ValueError(f"expected decoded MP4 frames (256,512,3), got {[x.shape for x in frames]}")

    first_left = frames[0][:, :256, :]
    compare = first_left[60:, :, :].astype(np.int16)
    reference = render[60:, :, :].astype(np.int16)
    flipped = render[::-1, :, :][60:, :, :].astype(np.int16)
    ma_normal = float(np.mean(np.abs(compare - reference)))
    ma_flip = float(np.mean(np.abs(compare - flipped)))
    comparison = np.concatenate((render, first_left, frames[0][:, 256:, :]), axis=1)
    imageio.imwrite(args.output_dir / "original_render_vs_mp4_first.png", np.ascontiguousarray(comparison))

    result = {
        "ffprobe": probe_json,
        "commands": {"ffprobe": probe_cmd, "ffmpeg_extract": extract_cmd},
        "render_png": str(args.render_png),
        "extracted_frames": [
            {"path": str(path), "shape": list(frame.shape), "dtype": str(frame.dtype),
             "min": int(frame.min()), "max": int(frame.max())}
            for path, frame in zip(extracted_paths, frames)
        ],
        "first_frame_left_panel_vs_render_lower_196px_mae": ma_normal,
        "vertically_flipped_render_mae": ma_flip,
        "comparison_png": str(args.output_dir / "original_render_vs_mp4_first.png"),
    }
    (args.output_dir / "original_mp4_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
