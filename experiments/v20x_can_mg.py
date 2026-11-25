#!/usr/bin/env python3
"""Prepare the official robomimic BC baseline and summarize its rollouts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs/robomimic/can_mg/v20x"
DATA = Path.home() / ".robomimic/can/mg/low_dim_sparse_v15.hdf5"
DATA_SHA256 = "1348033e86dea8bb117c7fe21f044b4239019d690adf07f7ed401253a88161d7"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_b1() -> dict:
    from robomimic.config import config_factory

    if not DATA.is_file() or sha256(DATA) != DATA_SHA256:
        raise RuntimeError(f"Can MG dataset missing or SHA256 mismatch: {DATA}")

    config = config_factory("bc")
    config.experiment.name = "v20x-can-mg-b1-seed0"
    config.experiment.validate = False
    config.experiment.epoch_every_n_steps = 100
    config.experiment.validation_epoch_every_n_steps = 100
    config.experiment.render_video = False
    config.experiment.rollout.enabled = True
    config.experiment.rollout.n = 50
    config.experiment.rollout.horizon = 400
    config.experiment.rollout.rate = 100
    config.experiment.rollout.warmstart = 0
    config.experiment.rollout.terminate_on_success = True
    config.experiment.save.enabled = True
    config.experiment.save.every_n_seconds = None
    config.experiment.save.every_n_epochs = 100
    config.experiment.save.epochs = []
    config.experiment.save.on_best_validation = False
    config.experiment.save.on_best_rollout_return = False
    config.experiment.save.on_best_rollout_success_rate = False
    config.experiment.logging.terminal_output_to_txt = True
    config.experiment.logging.log_tb = False
    config.experiment.logging.log_wandb = False

    config.train.data = str(DATA)
    config.train.output_dir = str(OUT / "runs")
    config.train.num_data_workers = 0
    config.train.hdf5_cache_mode = "all"
    config.train.hdf5_use_swmr = True
    config.train.hdf5_load_next_obs = False
    config.train.hdf5_normalize_obs = False
    config.train.hdf5_filter_key = None
    config.train.hdf5_validation_filter_key = None
    config.train.seq_length = 1
    config.train.frame_stack = 1
    config.train.cuda = True
    config.train.batch_size = 100
    config.train.num_epochs = 2000
    config.train.seed = 0

    config.algo.optim_params.policy.learning_rate.initial = 1e-3
    config.algo.optim_params.policy.learning_rate.decay_factor = 0.1
    config.algo.optim_params.policy.learning_rate.epoch_schedule = []
    config.algo.actor_layer_dims = [1024, 1024]
    config.algo.gaussian.enabled = False
    config.algo.gmm.enabled = False

    config.observation.modalities.obs.low_dim = [
        "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"
    ]
    config.observation.modalities.obs.rgb = []
    config.observation.modalities.obs.depth = []
    config.observation.modalities.obs.scan = []

    OUT.mkdir(parents=True, exist_ok=True)
    config_path = OUT / "b1_config.json"
    with config_path.open("w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    metadata = {
        "robomimic_version": importlib.metadata.version("robomimic"),
        "config_path": str(config_path),
        "dataset_path": str(DATA),
        "dataset_sha256": DATA_SHA256,
        "epoch_count": 2000,
        "gradient_steps_per_epoch": 100,
        "gradient_steps_total": 200000,
        "rollout_epochs": list(range(100, 2001, 100)),
        "rollouts_per_evaluation": 50,
        "paper_rollout_interval_epochs": 50,
        "used_rollout_interval_epochs": 100,
    }
    with (OUT / "b1_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return metadata


def summarize_b1() -> dict:
    run_root = OUT / "runs" / "v20x-can-mg-b1-seed0"
    logs = sorted(run_root.glob("*/logs/log.txt"))
    if len(logs) != 1:
        raise RuntimeError(f"expected one robomimic log, found {logs}")
    log_path = logs[0]
    content = log_path.read_text(errors="replace")
    pattern = re.compile(
        r"Epoch\s+(\d+) Rollouts took .*?with results:\s*\nEnv:.*?\n(\{.*?\})",
        re.DOTALL,
    )
    curve = []
    for match in pattern.finditer(content):
        epoch = int(match.group(1))
        values = json.loads(match.group(2))
        if "Success_Rate" in values:
            curve.append({"epoch": epoch, "success": float(values["Success_Rate"])})
    if not curve:
        raise RuntimeError(f"no rollout success records parsed from {log_path}")
    curve.sort(key=lambda row: row["epoch"])
    best = max(curve, key=lambda row: row["success"])
    last_three = curve[-3:]
    summary = {
        "robomimic_version": importlib.metadata.version("robomimic"),
        "log_path": str(log_path),
        "evaluations": curve,
        "best_success": best["success"],
        "best_epoch": best["epoch"],
        "last_three_mean": sum(row["success"] for row in last_three) / len(last_three),
        "last_three": last_three,
        "gate_threshold": 0.50,
        "gate_passed": best["success"] >= 0.50,
    }
    out_path = OUT / "b1_summary.json"
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare-b1", "summarize-b1"))
    args = parser.parse_args()
    if args.stage == "prepare-b1":
        prepare_b1()
    else:
        summarize_b1()


if __name__ == "__main__":
    main()
