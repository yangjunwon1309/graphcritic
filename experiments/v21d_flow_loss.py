#!/usr/bin/env python3
"""Compute v2.1c P1-style first-five flow loss for v2.1d checkpoints only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import v21c_diagnostics as diag


STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)


def _split_loss(agent, data, rows: np.ndarray, task: str) -> dict:
    rows = np.asarray(rows, dtype=np.int64)
    horizon = int(agent.config["actor_pred_horizon"])
    action_dim = int(agent.config.get("actor_action_dim", agent.config["ac_action_dim"]))
    targets, valid = diag._chunk_arrays(data, rows, horizon)
    if not np.all(valid[:, :5]):
        raise ValueError("v2.1d P1 rows include an invalid action in the first five steps")
    sums = np.zeros(len(diag.T_GRID), dtype=np.float64)
    seed = diag._noise_seed(task, "adaln_zero")
    for lo in range(0, len(rows), diag.ROW_BATCH):
        hi = min(lo + diag.ROW_BATCH, len(rows))
        batch_rows = rows[lo:hi]
        obs = np.asarray(data.observations[batch_rows], dtype=np.float32)
        target = targets[lo:hi]
        x1 = target.reshape(len(target), -1)
        x0 = diag._fixed_noise(batch_rows, 1, action_dim, seed + 1)[:, 0, :]
        velocity = x1 - x0
        for ti, time_value in enumerate(diag.T_GRID):
            x_t = (1.0 - float(time_value)) * x0 + float(time_value) * x1
            t_batch = np.full((len(batch_rows), 1), float(time_value), dtype=np.float32)
            pred = diag._actor_vf(agent, obs, x_t, t_batch).reshape(len(target), horizon, 7)
            step_loss = np.mean(np.square(pred - velocity.reshape(len(target), horizon, 7)), axis=-1)
            sums[ti] += float(np.sum(np.mean(step_loss[:, :5], axis=-1)))
    per_time = (sums / max(1, len(rows))).tolist()
    return {"rows": int(len(rows)), "flow_loss_by_t": per_time,
            "flow_loss_first5_mean": float(np.mean(per_time))}


def run_task(task: str, out: Path) -> dict:
    run_dir = ROOT / "outputs/robomimic" / f"{task}_mh/v21d/runs/BC_AdaLN_W512/seed0/dqc"
    runs = sorted({p.parent for p in run_dir.glob("v21d-*/**/flags.json")})
    runs = [p for p in runs if (p / "params_300000.pkl").is_file()]
    if len(runs) != 1:
        raise RuntimeError(f"expected one v2.1d run under {run_dir}, found {runs}")
    run = runs[0]
    missing = [step for step in STEPS if not (run / f"params_{step}.pkl").is_file()]
    if missing:
        raise FileNotFoundError(f"missing v2.1d {task} checkpoints: {missing}")
    view = diag._task_views(task)
    result = {"task": task, "actor": "v2.1d_adaln_zero_w512", "run_dir": str(run),
              "time_grid": diag.T_GRID.tolist(), "checkpoints": {}}
    for step in STEPS:
        agent, flags, _, _ = diag._config_agent(task, "adaln_zero", run, step)
        dims = tuple(int(x) for x in flags["agent"]["actor_hidden_dims"])
        if dims != (512, 512, 512, 512):
            raise ValueError(f"unexpected actor_hidden_dims in {run}: {dims}")
        result["checkpoints"][str(step)] = {
            "train": _split_loss(agent, view["source"], view["train_rows"], task),
            "heldout": _split_loss(agent, view["source"], view["held_rows"], task),
        }
        print(f"flow loss {task} {step} complete", flush=True)
        del agent
    target = out / "flow_loss" / f"{task}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("can", "square"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/robomimic/v21d")
    args = parser.parse_args()
    result = run_task(args.task, args.output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
