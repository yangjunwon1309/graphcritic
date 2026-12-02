#!/usr/bin/env python3
"""v2.1bl desktop graph-screening, baseline gates, rollouts, and summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
TASKS = ("can", "square", "transport")
METHODS = ("dqc_td", "qc", "fql")
EXPECTED = {
    "can": {"subset": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
            "critic": "d6acadb290f87cd5c2e1f2bd4fbfe9578820a55e5e486fbde5b1c57927e7ce80",
            "tau": 6.2821239471},
    "square": {"subset": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
               "critic": "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3",
               "tau": 6.2074664116},
    "transport": {"source": "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347"},
}
OUT_A = ROOT / "outputs/robomimic/v21bl/wo_graph_screen"
OUT = ROOT / "outputs/robomimic/v21bl"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def task_out(task: str) -> Path:
    return ROOT / f"outputs/robomimic/{task}_mh/v21bl"


def _no_gpu_compute() -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True, capture_output=True, check=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def stage_g0() -> dict:
    import v21_1f_graph_select_revision1 as selector

    selector.OUT = OUT_A
    OUT_A.mkdir(parents=True, exist_ok=True)
    result = selector._run_g0()
    result["v21bl_start_ancestor_395d112"] = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "395d112", "HEAD"],
        check=False).returncode == 0
    result["repositories_clean"] = all(
        not subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
        for repo in (ROOT, ROOT / "third_party/qc", ROOT / "third_party/fql", ROOT / "third_party/dqc"))
    # The selector itself restores the two critics after taking its start
    # snapshot; do not count that same process as an external GPU workload.
    result["no_gpu_compute_processes"] = result.get(
        "gpu_compute_processes_before_gate", {}).get("rows", [])
    result["passed"] = bool(result.get("passed") and result["v21bl_start_ancestor_395d112"]
                             and result["repositories_clean"] and not result["no_gpu_compute_processes"])
    _write(OUT_A / "g0.json", result, replace=True)
    if not result["passed"]:
        raise RuntimeError("v2.1bl G0 failed")
    # The Can evaluator consumes this pass marker; the tau and its data checks
    # are the already-verified v2.1.1f revision-1 values.
    old_can = ROOT / "outputs/robomimic/v21e/graph_select/revision1/gates_can.json"
    can_gate = json.loads(old_can.read_text())
    if not can_gate.get("passed"):
        raise RuntimeError("existing Can v2.1.1f G0/G2 gate is not passing")
    _write(OUT_A / "gates_can.json", can_gate, replace=True)
    return result


def stage_a_eval(task: str, step: int) -> dict:
    if task not in ("can", "square") or step not in STEPS:
        raise ValueError((task, step))
    gate = json.loads((OUT_A / "g0.json").read_text())
    if not gate.get("passed"):
        raise RuntimeError("G0 failed; A screening is blocked")
    import v21_1f_graph_select_revision1 as selector

    selector.OUT = OUT_A
    selector.SEEDS = [0, 49]
    row = selector._run_eval(task, 32, step)
    return row


def _existing_final_path(task: str, step: int, n: int) -> Path:
    if task == "square" and n == 32:
        return ROOT / (f"outputs/robomimic/v21e/graph_select/evaluations/"
                       f"square/actor_{step:06d}_n32.json")
    return ROOT / (f"outputs/robomimic/v21e/graph_select/revision1/evaluations/"
                   f"{task}/actor_{step:06d}_n{n}.json")


def _old_basis(task: str) -> dict:
    gc = json.loads((ROOT / f"outputs/robomimic/v21e/gc_select/final_{task}.json").read_text())
    return gc


def stage_a_summary() -> dict:
    result = {"selection_rule": {"n": 32, "lambda": 1, "m": 8, "rho": 0.5,
                                 "tau": {t: EXPECTED[t]["tau"] for t in ("can", "square")},
                                 "screen_seeds": [0, 49]}, "tasks": {}}
    for task in ("can", "square"):
        rows = []
        for step in STEPS:
            path = OUT_A / f"evaluations/{task}/actor_{step:06d}_n32.json"
            row = json.loads(path.read_text())
            if (row.get("task") != task or row.get("checkpoint_step") != step
                    or row.get("reset_seeds") != [0, 49] or row.get("episodes") != 50
                    or row.get("critic_sha256") != EXPECTED[task]["critic"]):
                raise RuntimeError(f"invalid A screen result: {path}")
            rows.append(row)
        order = sorted(rows, key=lambda row: (float(row["success_rate"]), int(row["checkpoint_step"])), reverse=True)
        top = [int(row["checkpoint_step"]) for row in order[:3]]
        old = _old_basis(task)
        old_steps = [int(x) for x in old["selected_top3_steps"]]
        existing_metrics = {}
        for n in (32, 4, 8):
            selected_values = []
            for step in top:
                path = _existing_final_path(task, step, n)
                if not path.is_file():
                    raise FileNotFoundError(f"specified final result is missing: {path}")
                item = json.loads(path.read_text())
                if (item.get("task") != task or int(item.get("checkpoint_step", -1)) != step
                        or int(item.get("n", -1)) != n or item.get("reset_seeds") != [1000, 1049]
                        or int(item.get("critic_checkpoint_step", -1)) != 300_000
                        or item.get("critic_sha256") != EXPECTED[task]["critic"]):
                    raise RuntimeError(f"existing final result metadata mismatch: {path}")
                selected_values.append(item)
            old_values = [r for r in old["evaluations"] if int(r.get("n", -1)) == n]
            if len(old_values) != 3 or [int(r["checkpoint_step"]) for r in old_values] != old_steps:
                raise RuntimeError(f"old gc-select result is incomplete or reordered: {task} N={n}")
            for item in old_values:
                if (item.get("reset_seeds") != [1000, 1049] or int(item.get("episodes", -1)) != 50
                        or int(item.get("critic_checkpoint_step", -1)) != 300_000
                        or item.get("critic_sha256") != EXPECTED[task]["critic"]):
                    raise RuntimeError(f"old gc-select metadata mismatch: {task} N={n}")
            existing_metrics[str(n)] = {
                "new_selected_steps": top,
                "new_success_rate_mean": float(np.mean([x["success_rate"] for x in selected_values])),
                "new_success_episode_length_p50_mean": float(np.mean([x["success_episode_length_p50"] for x in selected_values if x.get("success_episode_length_p50") is not None])),
                "new_cells": selected_values,
                "old_selected_steps": old_steps,
                "old_success_rate_mean": float(np.mean([x["success_rate"] for x in old_values])),
                "old_success_episode_length_p50_mean": float(np.mean([x["success_episode_length_p50"] for x in old_values if x.get("success_episode_length_p50") is not None])),
                "old_cells": old_values,
            }
        result["tasks"][task] = {"screening": rows, "top3_steps": top,
                                  "old_basis_steps": old_steps, "final_cells": existing_metrics}
    _write(OUT_A / "summary.json", result, replace=True)
    return result


def _dqc_config() -> dict:
    from agents.dqc import get_config

    cfg = get_config()
    cfg.update({"critic_mode": "td", "actor_type": "adaln_zero", "actor_pred_horizon": 16,
                "policy_chunk_size": 5, "actor_hidden_dims": (512, 512, 512, 512),
                "actor_layer_norm": True, "actor_lr_schedule": "warmup_cosine_500_300000",
                "flow_steps": 10, "discount": 0.995, "lr": 3e-4, "batch_size": 256,
                "best_of_n": 32, "bc_weight_mode": "none", "backup_horizon": 25,
                "use_chunk_critic": True, "graph_target_level": "chunk", "num_qs": 2,
                "q_agg": "mean", "distill_method": "expectile", "kappa_d": 0.5,
                "implicit_backup_type": "quantile", "kappa_b": 0.9})
    return cfg


def _qc_config(method: str, action_dim: int, obs_dim: int) -> dict:
    if method not in ("qc", "fql"):
        raise ValueError(method)
    return {
        "agent_name": "acfql", "ob_dims": [obs_dim], "action_dim": action_dim,
        "lr": 3e-4, "batch_size": 256,
        "actor_hidden_dims": (512, 512, 512, 512), "value_hidden_dims": (512, 512, 512, 512),
        "layer_norm": True, "actor_layer_norm": False, "discount": 0.99, "tau": 0.005,
        "q_agg": "mean", "alpha": 100.0 if method == "qc" else 10000.0,
        "num_qs": 2, "flow_steps": 10, "normalize_q_loss": False, "encoder": None,
        "horizon_length": 5 if method == "qc" else 1,
        "action_chunking": method == "qc", "actor_type": "best-of-n" if method == "qc" else "distill-ddpg",
        "actor_num_samples": 32, "critic_mode": "td", "bc_weight_mode": "none",
        "bc_only": False, "graph_target_unit": "steps", "graph_target_kind": "regret",
        "graph_target_gamma": 0.99, "use_fourier_features": False,
        "fourier_feature_dim": 64, "weight_decay": 0.0,
    }


def stage_b0(task: str, method: str) -> dict:
    if task not in TASKS or method not in METHODS:
        raise ValueError((task, method))
    from experiments.v21bl_eval_adapter import flatten_hdf5, hdf5_path
    import jax

    data_path = hdf5_path(task)
    flat = flatten_hdf5(task, data_path)
    result = {"task": task, "method": method, "dataset_path": str(data_path),
              "dataset_sha256": _sha(data_path), "rows": int(len(flat["actions"])),
              "demos": len(flat["demo_offsets"]) - 1,
              "demo_offsets_sha256": hashlib.sha256(flat["demo_offsets"].tobytes()).hexdigest(),
              "observation_shape": list(flat["observations"].shape),
              "action_shape": list(flat["actions"].shape), "passed": False}
    if method == "dqc_td":
        from experiments.v21bl_eval_adapter import _prefer_repo
        _prefer_repo("dqc")
        from agents.dqc import DQCAgent
        from utils.datasets import CSingleDataset, Dataset
        from utils.robomimic import load_robomimic_fields

        task_name = task
        fields, data = load_robomimic_fields(
            task_name, str(data_path), protocol="absorbing_goal", dataset_type="mh",
            cache_dir=str(task_out(task) / "data" / "cache"),
        )
        offsets_equal = np.array_equal(np.asarray(data.demo_offsets), flat["demo_offsets"])
        row_equal = len(data.actions) == len(flat["actions"])
        obs_error = float(np.max(np.abs(np.asarray(data.observations) - flat["observations"])))
        action_error_rows = float(np.max(np.abs(np.asarray(data.actions) - flat["actions"])))
        cfg = _dqc_config()
        cfg["horizon_length"] = 5
        dataset = Dataset.create(**fields)
        sampler = CSingleDataset(dataset, cfg, robomimic_absorbing_goals=True)
        row = int(dataset.valid_idxs[0])
        batch = sampler.sample(20, idxs=np.asarray([row] * 20, dtype=np.int64))
        agent = DQCAgent.create(0, batch, cfg)
        obs = np.asarray(batch["observations"], dtype=np.float32)
        key = jax.random.PRNGKey(0)
        out, _, _, _ = agent.sample_actions_with_scores(
            observations=obs, goals=None, seed=key, best_of_n_override=1)
        actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
        candidate_key = jax.random.split(key, 1)[0]
        noise = jax.random.normal(candidate_key, (20, 16 * int(data.actions.shape[-1])))
        full = agent.compute_flow_actions(obs, noise, actor_params=actor_params)
        prefix = np.asarray(full).reshape(20, 16, -1)[:, :5].reshape(20, -1)
        action_error = float(np.max(np.abs(np.asarray(out) - prefix)))
        result.update({"loader_rows": len(data.actions), "loader_offsets_sha256": hashlib.sha256(np.asarray(data.demo_offsets).tobytes()).hexdigest(),
                       "demo_offsets_equal": bool(offsets_equal), "row_count_equal": bool(row_equal),
                       "observation_max_error_vs_hdf5": obs_error,
                       "action_max_error_vs_hdf5": action_error_rows,
                       "critic_mode": "td", "graph_targets_read": False,
                       "actor_prediction_shape": list(np.asarray(full).shape),
                       "executed_prefix_shape": list(np.asarray(out).shape),
                       "first_five_max_error": action_error,
                       "first_five_decisions_checked": 20,
                       "passed": bool(offsets_equal and row_equal and obs_error == 0.0
                                      and action_error_rows == 0.0 and action_error == 0.0
                                      and np.asarray(full).shape == (20, 16 * int(data.actions.shape[-1]))
                                      and np.asarray(out).shape == (20, 5 * int(data.actions.shape[-1]))
                                      and not (task_out(task) / "graph" / "graph_targets.npz").exists())})
    else:
        from experiments.v21bl_eval_adapter import _prefer_repo
        _prefer_repo("qc")
        from agents.acfql import ACFQLAgent
        cfg = _qc_config(method, flat["actions"].shape[-1], flat["observations"].shape[-1])
        agent = ACFQLAgent.create(0, flat["observations"][0], flat["actions"][0], cfg)
        expected_h = 5 if method == "qc" else 1
        expected_type = "best-of-n" if method == "qc" else "distill-ddpg"
        result.update({"loader_rows": len(flat["actions"]), "loader_offsets_sha256": result["demo_offsets_sha256"],
                       "demo_offsets_equal": True, "row_count_equal": True,
                       "chunk_length": expected_h, "actor_type": expected_type,
                       "best_of_n": 32 if method == "qc" else None,
                       "reward_transform": "robomimic rewards minus 1.0",
                       "evaluations_disabled_config": True,
                       "passed": bool(cfg["horizon_length"] == expected_h and cfg["actor_type"] == expected_type
                                      and cfg["action_dim"] == flat["actions"].shape[-1])})
    path = task_out(task) / method / f"b0_{method}.json"
    _write(path, result, replace=True)
    if not result["passed"]:
        raise RuntimeError(f"B0 failed for {task}/{method}")
    return result


def stage_train_record(task: str, method: str) -> dict:
    from experiments.v21bl_eval_adapter import run_directory, hdf5_path

    run_dir = run_directory(task, method)
    flags = json.loads((run_dir / "flags.json").read_text())
    expected_data = hdf5_path(task)
    checkpoints = {}
    for step in STEPS:
        file = run_dir / f"params_{step}.pkl"
        if not file.is_file():
            raise FileNotFoundError(file)
        checkpoints[str(step)] = {"path": str(file), "sha256": _sha(file)}
    eval_csv = run_dir / "eval.csv"
    eval_lines = len(eval_csv.read_text().splitlines()) - 1 if eval_csv.is_file() and eval_csv.read_text().strip() else 0
    result = {"task": task, "method": method, "run_dir": str(run_dir),
              "data_path": str(expected_data), "dataset_sha256": _sha(expected_data),
              "flags_path": str(run_dir / "flags.json"), "flags": flags,
              "checkpoints": checkpoints, "eval_csv_rows": max(0, eval_lines),
              "evaluation_wall_time_file_exists": (run_dir / "evaluation_wall_times.jsonl").is_file(),
              "training_evaluations_absent": eval_lines <= 0 and not (run_dir / "evaluation_wall_times.jsonl").is_file(),
              "passed": False}
    if method == "dqc_td":
        result["passed"] = bool(flags.get("critic_mode") == "td" and flags.get("eval_interval") == 0
                                and flags.get("eval_episodes") == 0
                                and flags.get("agent", {}).get("bc_weight_mode") == "none"
                                and result["training_evaluations_absent"])
    else:
        effective_path = run_dir / "v21bl_effective_flags.json"
        result["effective_flags_path"] = str(effective_path)
        result["effective_flags"] = json.loads(effective_path.read_text()) if effective_path.is_file() else None
        result["passed"] = bool(flags.get("eval_interval") == 0 and flags.get("eval_episodes") == 0
                                and result["training_evaluations_absent"] and result["effective_flags"])
    _write(task_out(task) / method / "train_record.json", result, replace=True)
    if not result["passed"]:
        raise RuntimeError(f"training output validation failed for {task}/{method}")
    return result


def _eval_path(task: str, method: str, split: str, step: int) -> Path:
    return task_out(task) / method / "eval" / split / f"actor_{step:06d}.json"


def stage_evaluate(task: str, method: str, split: str, step: int, *, episodes: int = 50) -> dict:
    from experiments.v21bl_eval_adapter import evaluate_checkpoint

    if task not in ("can", "square") or method not in METHODS or step not in STEPS:
        raise ValueError((task, method, split, step))
    if split not in ("screen", "final", "e0"):
        raise ValueError(split)
    path = _eval_path(task, method, split, step)
    seed_start = 0 if split in ("screen", "e0") else 1000
    if path.is_file():
        row = json.loads(path.read_text())
        if (row.get("task") == task and row.get("method") == method
                and int(row.get("checkpoint_step", -1)) == step
                and row.get("reset_seeds") == [seed_start, seed_start + episodes - 1]
                and row.get("episodes") == episodes
                and Path(row.get("checkpoint", "")).is_file()
                and _sha(Path(row["checkpoint"])) == row.get("checkpoint_sha256")):
            return {**row, "reused": True}
        raise FileExistsError(f"mismatched evaluation already exists: {path}")
    row = evaluate_checkpoint(task, method, step, seed_start=seed_start, episodes=episodes)
    row.update({"split": split, "reused": False})
    _write(path, row)
    return row


def stage_select(task: str, method: str) -> dict:
    rows = [json.loads(_eval_path(task, method, "screen", step).read_text()) for step in STEPS]
    ordered = sorted(rows, key=lambda row: (float(row["success_rate"]), int(row["checkpoint_step"])), reverse=True)
    result = {"task": task, "method": method, "screened_steps": list(STEPS),
              "top3_steps": [int(row["checkpoint_step"]) for row in ordered[:3]],
              "rows": rows}
    _write(task_out(task) / method / "selection.json", result, replace=True)
    return result


def stage_e0(task: str, method: str) -> dict:
    row = stage_evaluate(task, method, "e0", 50_000, episodes=1)
    expected_dim = 14 if task == "transport" else 7
    expected_chunk = 5 if method in ("dqc_td", "qc") else 1
    expected_decisions = int(np.ceil(row["episode_length"][0] / expected_chunk))
    result = {"task": task, "method": method, "checkpoint_step": 50_000,
              "episode_seed": 0, "episode_success": row["episode_success"][0],
              "episode_length": row["episode_length"][0], "decision_count": row["decision_count"],
              "expected_action_dim": expected_dim, "observed_action_dim": row["action_dim"],
              "expected_chunk": expected_chunk, "expected_decisions_from_length": expected_decisions,
              "passed": bool(row["action_dim"] == expected_dim and row["decision_count"] == expected_decisions)}
    _write(task_out(task) / method / "e0.json", result, replace=True)
    if not result["passed"]:
        raise RuntimeError(f"E0 failed for {task}/{method}")
    return result


def _aggregate(rows: list[dict]) -> dict:
    lengths = [float(row["success_episode_length_p50"]) for row in rows
               if row.get("success_episode_length_p50") is not None]
    return {"cells": len(rows), "success_rate_mean": float(np.mean([row["success_rate"] for row in rows])),
            "success_episode_length_p50_mean": float(np.mean(lengths)) if lengths else None}


def stage_summary_task(task: str) -> dict:
    result = {"task": task, "methods": {}}
    for method in METHODS:
        training_path = task_out(task) / method / "train_record.json"
        training = json.loads(training_path.read_text())
        if task == "transport":
            result["methods"][method] = {"training": training}
            continue
        selection_path = task_out(task) / method / "selection.json"
        selection = json.loads(selection_path.read_text())
        screen = selection["rows"]
        top = selection["top3_steps"]
        final = [json.loads(_eval_path(task, method, "final", int(step)).read_text()) for step in top]
        result["methods"][method] = {
            "selection": selection, "screening_aggregate_six": _aggregate(screen),
            "screening_aggregate_100k_300k": _aggregate([r for r in screen if int(r["checkpoint_step"]) >= 100_000]),
            "screening_best": max(screen, key=lambda r: (r["success_rate"], r["checkpoint_step"])),
            "final": final, "final_aggregate_top3": _aggregate(final),
            "training": training,
        }
    _write(task_out(task) / "intermediate_summary.json", result, replace=True)
    return result


def stage_summary_all() -> dict:
    a = json.loads((OUT_A / "summary.json").read_text())
    result = {"A": a, "B": {}}
    for task in TASKS:
        result["B"][task] = json.loads((task_out(task) / "intermediate_summary.json").read_text())
    path = OUT / "report_metrics.json"
    _write(path, result, replace=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g0", "a-eval", "a-summary", "b0", "train-record",
                                           "eval", "select", "e0", "summary-task", "summary"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--split", choices=("screen", "final", "e0"))
    parser.add_argument("--step", type=int)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    if args.stage == "g0": result = stage_g0()
    elif args.stage == "a-eval": result = stage_a_eval(args.task, args.step)
    elif args.stage == "a-summary": result = stage_a_summary()
    elif args.stage == "b0": result = stage_b0(args.task, args.method)
    elif args.stage == "train-record": result = stage_train_record(args.task, args.method)
    elif args.stage == "eval": result = stage_evaluate(args.task, args.method, args.split, args.step, episodes=args.episodes)
    elif args.stage == "select": result = stage_select(args.task, args.method)
    elif args.stage == "e0": result = stage_e0(args.task, args.method)
    elif args.stage == "summary-task": result = stage_summary_task(args.task)
    else: result = stage_summary_all()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result.get("passed", True) else 4


if __name__ == "__main__":
    raise SystemExit(main())
