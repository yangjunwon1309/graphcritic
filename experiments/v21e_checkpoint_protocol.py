#!/usr/bin/env python3
"""v2.1e checkpoint gates, final evaluation, and numeric summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import v21d_gates as prior_gates  # Reuses the v2.1d A1–A6 checks at width 512.

OUT = ROOT / "outputs/robomimic/v21e"
TASKS = {
    "can": {
        "subset_sha256": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
        "rows": 34402,
        "gsr_sha256": "f8337975b81fe892df9c6d67d5c187925a216ba143cb1688fe2d57e49246a4ab",
    },
    "square": {
        "subset_sha256": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
        "rows": 48765,
        "gsr_sha256": "fb486e523cb15823bdd6a27b2939fe0c47bdb6893a6d70b92e85b274be2c446c",
    },
}
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
EXPECTED_ACTOR_LR = {
    0: 0.0,
    250: 1.5e-4,
    500: 3.0e-4,
    150_250: 1.5e-4,
    300_000: 0.0,
}
REPOS = {
    "root": (ROOT, "quasi_develop"),
    "qc": (ROOT / "third_party/qc", "graph-critic"),
    "fql": (ROOT / "third_party/fql", "master"),
    "dqc": (ROOT / "third_party/dqc", "graph-critic"),
}


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _tree_sha256(tree) -> str:
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _start_state_gate() -> dict:
    rows = {}
    for key, (repo, branch) in REPOS.items():
        current_branch = _git(repo, "branch", "--show-current")
        head = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
        branch_ok = (current_branch == "" if key == "fql" else current_branch == branch)
        if key == "root":
            branch_ok = current_branch == "quasi_develop" and subprocess.run(
                ["git", "-C", str(repo), "merge-base", "--is-ancestor", "01d94a9", "HEAD"],
                check=False,
            ).returncode == 0
        rows[key] = {
            "path": str(repo),
            "expected_branch": branch,
            "actual_branch": current_branch,
            "head": head,
            "dirty": dirty,
            "passed": not dirty and branch_ok,
        }
    expected_submodules = {"third_party/qc": "a687a0e", "third_party/fql": "e8cd16e"}
    for path, prefix in expected_submodules.items():
        actual = _git(ROOT, "rev-parse", f"HEAD:{path}")
        rows[path] = {"expected_prefix": prefix, "actual": actual,
                      "passed": actual.startswith(prefix)}
    dqc_repo = ROOT / "third_party/dqc"
    dqc_head = _git(dqc_repo, "rev-parse", "HEAD")
    dqc_ancestor = subprocess.run(
        ["git", "-C", str(dqc_repo), "merge-base", "--is-ancestor", "f992d84", "HEAD"],
        check=False,
    ).returncode == 0
    root_dqc = _git(ROOT, "rev-parse", "HEAD:third_party/dqc")
    rows["third_party/dqc"] = {"baseline_prefix": "f992d84", "actual": dqc_head,
                               "root_pointer": root_dqc,
                               "passed": dqc_ancestor and dqc_head == root_dqc}
    lock_now = (ROOT / "pixi.lock").read_bytes()
    lock_start = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", "01d94a9:pixi.lock"]
    )
    lock_hash_now, lock_hash_start = _hash_bytes(lock_now), _hash_bytes(lock_start)
    rows["pixi_lock"] = {"sha256_at_01d94a9": lock_hash_start,
                         "sha256_current": lock_hash_now,
                         "passed": lock_hash_now == lock_hash_start}
    rows["bench_python"] = {"path": str(ROOT / ".pixi/envs/bench/bin/python"),
                            "exists": (ROOT / ".pixi/envs/bench/bin/python").is_file(),
                            "passed": (ROOT / ".pixi/envs/bench/bin/python").is_file()}
    rows["passed"] = all(item.get("passed", False) for item in rows.values())
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _graph_candidate_gate(task: str) -> dict:
    from agents.dqc import DQCAgent, get_config
    from utils.datasets import CSingleDataset, Dataset
    from utils.robomimic import (
        array_content_sha256,
        attach_bc_weights,
        attach_graph_targets,
        default_graph_bc_weights_path,
        load_robomimic_fields,
    )

    subset = ROOT / "outputs/robomimic" / f"{task}_mh/v21/data/gsr_subset.hdf5"
    fields, data = load_robomimic_fields(task, str(subset), protocol="absorbing_goal", dataset_type="mh")
    target_path = ROOT / "outputs/robomimic" / f"{task}_mh/v21b/graph/graph_targets.npz"
    if not target_path.is_file():
        raise FileNotFoundError(target_path)
    attach_graph_targets(fields, target_path, data.dataset_id, horizon=5, gamma=0.995)
    weights_path = default_graph_bc_weights_path(task)
    attach_bc_weights(fields, weights_path, data.dataset_id)
    cfg = get_config()
    cfg.update({
        "critic_mode": "graph", "graph_target_level": "action", "use_chunk_critic": False,
        "backup_horizon": 5, "policy_chunk_size": 5, "actor_type": "adaln_zero",
        "actor_pred_horizon": 16, "actor_hidden_dims": (512, 512, 512, 512),
        "actor_layer_norm": True, "actor_lr_schedule": "warmup_cosine_500_300000",
        "bc_weight_mode": "gsr", "discount": 0.995, "lr": 3e-4,
        "batch_size": 256, "flow_steps": 10,
    })
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, cfg, robomimic_absorbing_goals=True)
    batch = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = DQCAgent.create(0, batch, cfg)
    observation = jnp.asarray(batch["observations"][0], dtype=jnp.float32)
    keys = jax.random.split(jax.random.PRNGKey(0), 32)
    noises = jax.vmap(lambda key: jax.random.normal(key, (112,)))(keys)
    obs_batch = jnp.broadcast_to(observation, (32, *observation.shape))
    actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
    full = agent.compute_flow_actions(obs_batch, noises, actor_params=actor_params)
    full = np.asarray(jax.device_get(full))
    prefix = full.reshape(32, 16, 7)[:, :5, :].reshape(32, 35)
    heads = agent.network.select("action_critic")(
        obs_batch, goals=None, actions=jnp.asarray(prefix, dtype=jnp.float32)
    )
    head_shape = list(np.asarray(jax.device_get(heads)).shape)
    scores = np.asarray(jax.device_get(jnp.mean(heads, axis=0))).reshape(-1)
    return {
        "task": task,
        "graph_target_path": str(target_path),
        "gsr_weights_path": str(weights_path),
        "gsr_weights_sha256": array_content_sha256(np.load(weights_path, mmap_mode="r", allow_pickle=False)),
        "candidate_count": 32,
        "actor_prediction_shape": list(full.shape),
        "critic_prefix_shape": list(prefix.shape),
        "critic_head_shape": head_shape,
        "raw_logit_mean_score_shape": list(scores.shape),
        "passed": bool(full.shape == (32, 112) and prefix.shape == (32, 35)
                        and len(head_shape) == 2 and head_shape[0] == 2
                        and head_shape[1] == 32 and scores.shape == (32,)),
    }


def run_gates(out: Path) -> dict:
    from agents.dqc import actor_warmup_cosine_lr
    from utils.robomimic import (
        array_content_sha256,
        attach_bc_weights,
        default_graph_bc_weights_path,
        load_robomimic_fields,
    )
    from agents.dqc import get_config

    start = _start_state_gate()
    if not start["passed"]:
        raise RuntimeError("starting-state gate failed; subsequent gates must not run")
    base = prior_gates.run_gates(out)
    b1 = {}
    for task in ("can", "square"):
        path = default_graph_bc_weights_path(task)
        if not path.is_file():
            raise FileNotFoundError(path)
        weights = np.load(path, mmap_mode="r", allow_pickle=False)
        actual = array_content_sha256(weights)
        subset = ROOT / "outputs/robomimic" / f"{task}_mh/v21/data/gsr_subset.hdf5"
        fields, data = load_robomimic_fields(task, str(subset), protocol="absorbing_goal", dataset_type="mh")
        metadata = attach_bc_weights(fields, path, data.dataset_id)
        expected = TASKS[task]["gsr_sha256"]
        b1[task] = {"expected_sha256": expected, "actual_sha256": actual,
                    "metadata_sha256": metadata.get("weights_content_sha256"),
                    "passed": actual == expected == metadata.get("weights_content_sha256")}

    schedule_points = {}
    schedule_error = {}
    for step, target in EXPECTED_ACTOR_LR.items():
        actual = float(actor_warmup_cosine_lr(step, peak_lr=3e-4))
        schedule_points[str(step)] = actual
        schedule_error[str(step)] = abs(actual - target)
    lr_config = get_config()
    lr_config.lr = 3e-4
    lr = {"actor_schedule": "warmup_cosine_500_300000", "points": schedule_points,
          "expected_points": {str(key): value for key, value in EXPECTED_ACTOR_LR.items()},
          "max_abs_error": max(schedule_error.values()),
          "critic_lr_at_all_points": {str(key): float(lr_config.lr) for key in EXPECTED_ACTOR_LR},
          "passed": max(schedule_error.values()) <= 1e-9 and float(lr_config.lr) == 3e-4}

    c1 = {task: _graph_candidate_gate(task) for task in ("can", "square")}
    selection_seeds = list(range(50))
    final_seeds = list(range(1000, 1050))
    e1 = {"selection_seed_range": [0, 49], "final_seed_range": [1000, 1049],
          "selection_seed_count": len(selection_seeds), "final_seed_count": len(final_seeds),
          "overlap_count": len(set(selection_seeds) & set(final_seeds)),
          "passed": len(selection_seeds) == 50 and len(final_seeds) == 50
                    and not set(selection_seeds) & set(final_seeds)}
    result = {
        "starting_state": start,
        "tasks": base["tasks"],
        "G0": {task: base["tasks"][task]["G0"] for task in ("can", "square")},
        "W1": {task: base["tasks"][task]["W1"] for task in ("can", "square")},
        "B1": b1,
        "A1_A6": {task: {key: base["tasks"][task][key] for key in ("A1", "A2", "A3", "A4", "A5", "A6")}
                   for task in ("can", "square")},
        "L1": lr,
        "C1": c1,
        "E1": e1,
    }
    task_pass = all(base["tasks"][task]["passed"] for task in ("can", "square"))
    result["passed"] = bool(
        start["passed"] and task_pass and all(item["passed"] for item in b1.values())
        and lr["passed"] and all(item["passed"] for item in c1.values()) and e1["passed"]
    )
    _write(out / "gates.json", result)
    return result


def _run_dir(task: str, run: str) -> Path:
    base = ROOT / "outputs/robomimic" / f"{task}_mh/v21e/runs/{run}/seed0/dqc"
    candidates = [path.parent for path in base.rglob("flags.json") if (path.parent / "eval.csv").is_file()]
    if len(candidates) != 1:
        raise RuntimeError(f"expected one completed {task} {run} run below {base}; found {candidates}")
    return candidates[0]


def _eval_rows(run_dir: Path) -> list[dict]:
    with (run_dir / "eval.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    parsed = []
    for row in rows:
        try:
            step = int(float(row["step"]))
            success = float(row["evaluation-bfn1/overall_success"])
        except (KeyError, ValueError):
            continue
        if step in STEPS:
            parsed.append({"step": step, "success_rate": success})
    found = {row["step"] for row in parsed}
    if found != set(STEPS):
        raise RuntimeError(f"missing v2.1e screening checkpoints in {run_dir}: {sorted(found)}")
    return sorted(parsed, key=lambda row: row["step"])


def select_top3(run_dir: Path) -> list[dict]:
    rows = _eval_rows(run_dir)
    return sorted(rows, key=lambda row: (row["success_rate"], row["step"]), reverse=True)[:3]


def _evaluate_one(task: str, run_dir: Path, step: int, n: int,
                  critic_step: int | None = None) -> dict:
    import flax
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.evaluation import evaluate
    from utils.flax_utils import restore_agent
    from utils.robomimic import (
        attach_bc_weights,
        attach_graph_targets,
        default_graph_bc_weights_path,
        load_robomimic_fields,
        make_robomimic_env,
    )

    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    subset = ROOT / "outputs/robomimic" / f"{task}_mh/v21/data/gsr_subset.hdf5"
    protocol = flags.get("robomimic_protocol", "absorbing_goal")
    fields, data = load_robomimic_fields(task, str(subset), protocol=protocol, dataset_type="mh")
    if flags["critic_mode"] == "graph":
        targets = ROOT / "outputs/robomimic" / f"{task}_mh/v21b/graph/graph_targets.npz"
        attach_graph_targets(fields, targets, data.dataset_id, horizon=5, gamma=0.995)
        attach_bc_weights(fields, default_graph_bc_weights_path(task), data.dataset_id)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(0, sample, config)
    actor_agent = restore_agent(agent, str(run_dir), int(step))
    critic_hash = None
    if critic_step is not None:
        critic_agent = restore_agent(agent, str(run_dir), int(critic_step))
        actor_params = flax.core.unfreeze(actor_agent.network.params)
        critic_params = flax.core.unfreeze(critic_agent.network.params)
        for key in ("modules_action_critic", "modules_target_action_critic"):
            if key in critic_params:
                actor_params[key] = critic_params[key]
        if isinstance(actor_agent.network.params, flax.core.FrozenDict):
            actor_params = flax.core.freeze(actor_params)
        actor_agent = actor_agent.replace(
            network=actor_agent.network.replace(params=actor_params)
        )
        critic_hash = _tree_sha256(actor_params["modules_action_critic"])
        expected_hash = _tree_sha256(critic_params["modules_action_critic"])
        if critic_hash != expected_hash:
            raise ValueError("N=32 evaluator critic parameters differ from the 300k checkpoint")

    env = make_robomimic_env(task, seed=0, dataset_type="mh", dataset_path=str(subset))
    try:
        np.random.seed(0)
        metrics, _, _ = evaluate(
            agent=actor_agent, agent_name=config["agent_name"], env=env,
            goal_conditioned=False, num_eval_episodes=50, num_video_episodes=0,
            action_dim=int(data.actions.shape[-1]), action_chunk_eval_size=None,
            best_of_n_override=int(n), reset_seed_start=1000,
            report_success_episode_length_p50=True,
        )
    finally:
        env.close()
    return {
        "task": task, "run_dir": str(run_dir), "checkpoint_step": int(step),
        "n": int(n), "critic_checkpoint_step": critic_step,
        "critic_sha256": critic_hash, "reset_seeds": [1000, 1049],
        "episodes": 50, "success_rate": float(metrics.get("success", 0.0)),
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
    }


def final_evaluations(task: str, out: Path) -> dict:
    results = {"task": task, "runs": {}}
    for run_kind in ("BC", "GRAPH"):
        run_dir = _run_dir(task, run_kind)
        selected = select_top3(run_dir)
        modes = (1,) if run_kind == "BC" else (1, 32)
        results["runs"][run_kind] = {"run_dir": str(run_dir), "top3": selected, "evaluations": {}}
        for n in modes:
            rows = []
            for checkpoint in selected:
                rows.append(_evaluate_one(
                    task, run_dir, checkpoint["step"], n,
                    critic_step=300_000 if run_kind == "GRAPH" and n == 32 else None,
                ))
            results["runs"][run_kind]["evaluations"][str(n)] = rows
    _write(out / "final" / f"{task}.json", results)
    return results


def summarize(out: Path) -> dict:
    result = {"tasks": {}, "learning_rate": {}}
    from agents.dqc import actor_warmup_cosine_lr
    for step in STEPS:
        result["learning_rate"][str(step)] = {
            "actor": float(actor_warmup_cosine_lr(step, peak_lr=3e-4)),
            "critic": 3e-4,
        }
    for task in ("can", "square"):
        task_result = {"runs": {}}
        for run_kind in ("BC", "GRAPH"):
            run_dir = _run_dir(task, run_kind)
            screening = _eval_rows(run_dir)
            selected = select_top3(run_dir)
            stage = f"{task}-{run_kind.lower()}"
            time_file = out / "logs" / f"{stage}.time.log"
            time_text = time_file.read_text(errors="replace")
            elapsed = None
            for line in time_text.splitlines():
                if "Elapsed (wall clock) time (h:mm:ss or m:ss):" in line:
                    elapsed = line.split("): ", 1)[1].strip()
            final_path = out / "final" / f"{task}.json"
            final = json.loads(final_path.read_text())["runs"][run_kind]
            task_result["runs"][run_kind] = {
                "run_dir": str(run_dir), "screening": screening, "top3": selected,
                "training_wall_time": elapsed,
                "final": final["evaluations"],
            }
        result["tasks"][task] = task_result
    _write(out / "report_metrics.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "final-can", "final-square", "summary"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "gate":
        result = run_gates(args.output)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if result["passed"] else 4
    if args.stage.startswith("final-"):
        task = args.stage.removeprefix("final-")
        result = final_evaluations(task, args.output)
    else:
        result = summarize(args.output)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
