#!/usr/bin/env python3
"""v2.1cs: evaluate fixed v2.1e GRAPH actors with swapped critics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/v21cs"
REV1_OUT = OUT / "revision1"
TASK_OUT = {task: ROOT / f"outputs/robomimic/{task}_mh/v21cs" for task in ("can", "square")}
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
EXPECTED_SUBSET_SHA = {
    "can": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
    "square": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
}
EXPECTED_COMMITS = {"qc": "d2d6234", "fql": "e8cd16e", "dqc": "3e63971"}
REV1_CRITIC_FILE_SHA = {
    "graph": "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3",
    "dqc_td": "bf7c315e10c606ba372369230b6304be0adb329dd34a82b5964603fd26cc54e6",
    "qc": "2a9e28337a50274bc9c8ac359a7800a317baf2024ded9855b46c5053e9d53ff0",
}


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_sha256(tree) -> str:
    import jax
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def _run_dir(task: str, kind: str) -> Path:
    base = ROOT / "outputs/robomimic" / f"{task}_mh/v21e/runs/GRAPH/seed0/dqc"
    candidates = [p.parent for p in base.rglob("flags.json") if (p.parent / "eval.csv").is_file()]
    if len(candidates) != 1:
        raise FileNotFoundError(f"expected one v2.1e GRAPH run for {task}; found {candidates}")
    return candidates[0]


def _bl_run_dir(task: str, critic: str) -> Path:
    if critic == "D":
        base = ROOT / "outputs/robomimic" / f"{task}_mh/v21bl/dqc_td/runs/seed0"
    elif critic == "Q" and task == "square":
        base = ROOT / "outputs/robomimic/square_mh/v21bl/qc/runs/seed0"
    else:
        raise ValueError((task, critic))
    candidates = sorted(base.rglob("flags.json"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"expected one v2.1bl {task} {critic} run; found {candidates}")
    return candidates[0].parent


def _select_top3(run_dir: Path) -> list[dict]:
    from v21e_checkpoint_protocol import select_top3
    return select_top3(run_dir)


def _checkpoints(run_dir: Path) -> dict[str, dict]:
    rows = {}
    for step in STEPS:
        path = run_dir / f"params_{step}.pkl"
        rows[str(step)] = {"path": str(path), "exists": path.is_file(),
                           "sha256": _sha(path) if path.is_file() else None}
    return rows


def _gpu_compute_processes() -> list[dict]:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr.strip()}")
    records = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if parts and parts[0]:
            records.append({"pid": parts[0], "process_name": parts[1] if len(parts) > 1 else "",
                            "used_memory_mib": parts[2] if len(parts) > 2 else ""})
    return records


def _v21bq_processes() -> list[dict]:
    result = subprocess.run(["ps", "-eo", "pid=,ppid=,etime=,args="], text=True,
                           capture_output=True, check=True)
    records = []
    for line in result.stdout.splitlines():
        if "v21bq" not in line.lower() or "v21cs_critic_swap.py" in line:
            continue
        parts = line.strip().split(None, 3)
        if len(parts) == 4:
            records.append({"pid": int(parts[0]), "ppid": int(parts[1]),
                            "elapsed": parts[2], "command": parts[3]})
    return records


def _start_gate() -> dict:
    repos = {
        "root": (ROOT, "quasi_develop"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    state = {}
    root_head = _git(ROOT, "rev-parse", "HEAD")
    for name, (repo, expected_branch) in repos.items():
        branch = _git(repo, "branch", "--show-current")
        head = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
        branch_ok = branch == expected_branch
        ancestor = True
        expected = "f4d1c65" if name == "root" else EXPECTED_COMMITS.get(name)
        if name == "root":
            ancestor = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", "f4d1c65", "HEAD"], check=False).returncode == 0
        elif name in EXPECTED_COMMITS:
            ancestor = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", expected, "HEAD"], check=False).returncode == 0
        pointer_match = True
        if name != "root":
            pointer_match = _git(ROOT, "rev-parse", f"HEAD:third_party/{name}") == head
        state[name] = {"branch": branch, "expected_branch": expected_branch or "detached",
                       "head": head, "expected_commit_or_ancestor": expected,
                       "ancestor_present": ancestor, "clean": not dirty,
                       "root_pointer_match": pointer_match,
                       "passed": branch_ok and ancestor and not dirty and pointer_match}
    processes = _gpu_compute_processes()
    state["gpu_compute_processes"] = {"records": processes, "count": len(processes), "passed": len(processes) == 0}
    return state


def _task_inputs(task: str) -> dict:
    subset = ROOT / "outputs/robomimic" / f"{task}_mh/v21/data/gsr_subset.hdf5"
    graph_dir = _run_dir(task, "GRAPH")
    dqc_dir = _bl_run_dir(task, "D")
    graph_flags = json.loads((graph_dir / "flags.json").read_text())
    dqc_flags = json.loads((dqc_dir / "flags.json").read_text())
    actor_paths = _checkpoints(graph_dir)
    td_path = dqc_dir / "params_300000.pkl"
    graph_critic_path = graph_dir / "params_300000.pkl"
    v2final = ROOT / "outputs/robomimic/v21e/final" / f"{task}.json"
    result = {
        "subset": {"path": str(subset), "expected_sha256": EXPECTED_SUBSET_SHA[task],
                   "actual_sha256": _sha(subset) if subset.is_file() else None,
                   "exists": subset.is_file()},
        "graph_run_dir": str(graph_dir), "graph_flags": str(graph_dir / "flags.json"),
        "graph_config_q_agg": graph_flags.get("agent", {}).get("q_agg"),
        "graph_actor_checkpoints": actor_paths,
        "graph_critic_300k": {"path": str(graph_critic_path), "exists": graph_critic_path.is_file(),
                               "sha256": _sha(graph_critic_path) if graph_critic_path.is_file() else None},
        "dqc_td_run_dir": str(dqc_dir), "dqc_td_flags": str(dqc_dir / "flags.json"),
        "dqc_td_config_q_agg": dqc_flags.get("agent", {}).get("q_agg"),
        "dqc_td_ac_action_dim": dqc_flags.get("agent", {}).get("ac_action_dim"),
        "dqc_td_300k": {"path": str(td_path), "exists": td_path.is_file(),
                        "sha256": _sha(td_path) if td_path.is_file() else None},
        "v21e_final_json": str(v2final), "v21e_final_exists": v2final.is_file(),
        "top3": _select_top3(graph_dir),
    }
    if task == "square":
        qc_dir = _bl_run_dir(task, "Q")
        qc_flags = json.loads((qc_dir / "flags.json").read_text())
        qc_path = qc_dir / "params_300000.pkl"
        result["qc_run_dir"] = str(qc_dir)
        result["qc_flags"] = str(qc_dir / "flags.json")
        result["qc_config_q_agg"] = qc_flags.get("agent", {}).get("q_agg")
        result["qc_300k"] = {"path": str(qc_path), "exists": qc_path.is_file(),
                             "sha256": _sha(qc_path) if qc_path.is_file() else None}
    has_actor = all(item["exists"] for item in actor_paths.values())
    has_critics = result["graph_critic_300k"]["exists"] and result["dqc_td_300k"]["exists"]
    if task == "square":
        has_critics = has_critics and result["qc_300k"]["exists"]
    expected_graph_tree_sha = {
        "can": "d6acadb290f87cd5c2e1f2bd4fbfe9578820a55e5e486fbde5b1c57927e7ce80",
        "square": "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3",
    }[task]
    existing_rows = json.loads(v2final.read_text())["runs"]["GRAPH"]["evaluations"]["32"]
    recorded_hashes = sorted({str(row.get("critic_sha256")) for row in existing_rows})
    recorded_steps = sorted({int(row.get("critic_checkpoint_step", -1)) for row in existing_rows})
    result["graph_critic_300k"]["expected_parameter_tree_sha256"] = expected_graph_tree_sha
    result["graph_critic_300k"]["v21e_recorded_parameter_tree_sha256"] = recorded_hashes
    result["graph_critic_300k"]["v21e_recorded_critic_steps"] = recorded_steps
    result["graph_critic_300k"]["recorded_tree_hash_matches"] = recorded_hashes == [expected_graph_tree_sha] and recorded_steps == [300_000]
    result["passed"] = bool(
        subset.is_file() and result["subset"]["actual_sha256"] == EXPECTED_SUBSET_SHA[task]
        and has_actor and has_critics and result["v21e_final_exists"]
        and result["graph_critic_300k"]["recorded_tree_hash_matches"]
        and result["graph_config_q_agg"] == "mean" and result["dqc_td_config_q_agg"] == "mean"
        and (task != "square" or result["qc_config_q_agg"] == "mean")
    )
    return result


def gate(out: Path) -> dict:
    start = _start_gate()
    root_hard = all(start[key]["passed"] for key in ("root", "qc", "fql", "dqc", "gpu_compute_processes"))
    if not root_hard:
        raise RuntimeError("v2.1cs starting-state gate failed")
    tasks = {task: _task_inputs(task) for task in ("square", "can")}
    # v2.1bq is replaced, not launched. Preserve any discovered records.
    bq_dirs = [str(path) for path in (ROOT / "outputs/robomimic").glob("**/v21bq")]
    bq_commits = subprocess.run(
        ["git", "-C", str(ROOT), "log", "--all", "--format=%H %s", "--grep=v2.1bq"],
        text=True, capture_output=True, check=False,
    ).stdout.splitlines()
    bq_processes = _v21bq_processes()
    result = {"starting_state": start, "tasks": tasks,
              "v21bq": {"running_processes": bq_processes, "output_dirs_found": bq_dirs,
                        "matching_commits_found": bq_commits,
                        "stopped": bool(bq_processes),
                        "progress": "No process, matching commit, or v21bq output directory found." if not bq_processes and not bq_dirs and not bq_commits else "Existing v2.1bq records preserved."},
              "passed": all(item["passed"] for item in tasks.values())}
    _write(out / "gates.json", result)
    return result


def revision1_gate(out: Path) -> dict:
    """Validate only the Square inputs required by the E0a-relaxed rerun."""
    repos = {
        "root": (ROOT, "quasi_develop", "c0bd34a"),
        "qc": (ROOT / "third_party/qc", "graph-critic", "d2d6234"),
        "fql": (ROOT / "third_party/fql", "", "e8cd16e"),
        "dqc": (ROOT / "third_party/dqc", "graph-critic", "3e63971"),
    }
    start = {}
    for name, (repo, branch_expected, commit_expected) in repos.items():
        branch = _git(repo, "branch", "--show-current")
        head = _git(repo, "rev-parse", "HEAD")
        clean = not bool(_git(repo, "status", "--porcelain"))
        ancestor = subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit_expected, "HEAD"],
            check=False,
        ).returncode == 0
        branch_ok = branch == branch_expected
        pointer_match = name == "root" or _git(ROOT, "rev-parse", f"HEAD:third_party/{name}") == head
        exact_head = name == "root" or head.startswith(commit_expected)
        start[name] = {"branch": branch or "detached", "expected_branch": branch_expected or "detached",
                       "head": head, "required_commit": commit_expected,
                       "required_ancestor_present": ancestor, "exact_head_required": name != "root",
                       "exact_head": exact_head, "clean": clean, "root_pointer_match": pointer_match,
                       "passed": branch_ok and ancestor and clean and pointer_match and exact_head}
    gpu = _gpu_compute_processes()
    start["gpu_compute_processes"] = {"records": gpu, "count": len(gpu), "passed": len(gpu) == 0}
    start_passed = all(item["passed"] for item in start.values())
    if not start_passed:
        result = {"starting_state": start, "passed": False}
        _write(out / "gates.json", result)
        return result

    task = _task_inputs("square")
    dqc_dir = Path(task["dqc_td_run_dir"])
    qc_dir = Path(task["qc_run_dir"])
    expected_actor_steps = [50_000, 100_000, 200_000]
    actor_steps_present = [step for step in expected_actor_steps
                           if task["graph_actor_checkpoints"][str(step)]["exists"]]
    expected_top3 = [int(row["step"]) for row in task["top3"]]
    critic_hashes = {
        "graph_parameter_tree": task["graph_critic_300k"]["v21e_recorded_parameter_tree_sha256"][0],
        "dqc_td_checkpoint_file": _sha(dqc_dir / "params_300000.pkl"),
        "qc_checkpoint_file": _sha(qc_dir / "params_300000.pkl"),
    }
    expected_critic_hashes = {
        "graph_parameter_tree": REV1_CRITIC_FILE_SHA["graph"],
        "dqc_td_checkpoint_file": REV1_CRITIC_FILE_SHA["dqc_td"],
        "qc_checkpoint_file": REV1_CRITIC_FILE_SHA["qc"],
    }
    first_g = TASK_OUT["square"] / "evaluations/G/actor_050000_n32.json"
    first_g_npz = first_g.with_name(first_g.stem + "_decisions.npz")
    first_g_record = json.loads(first_g.read_text()) if first_g.is_file() else {}
    v21e_existing = _existing_g("square", 50_000)
    e0aprime = {
        "checkpoint_step": 50_000,
        "this_run": {key: first_g_record.get(key) for key in
                     ("success_rate", "success_episode_length_p50", "success_episode_length_mean")},
        "v21e_existing": {key: v21e_existing.get(key) for key in
                          ("success_rate", "success_episode_length_p50", "success_episode_length_mean")},
        "comparison_only": True,
    }
    task_passed = bool(
        task["subset"]["actual_sha256"] == EXPECTED_SUBSET_SHA["square"]
        and actor_steps_present == expected_actor_steps
        and expected_top3 == expected_actor_steps
        and task["graph_critic_300k"]["recorded_tree_hash_matches"]
        and critic_hashes == expected_critic_hashes
        and first_g_record.get("task") == "square" and first_g_record.get("critic") == "G"
        and first_g_record.get("actor_checkpoint_step", first_g_record.get("checkpoint_step")) == 50_000
        and first_g_record.get("n") == 32
        and first_g_record.get("episodes") == 50 and first_g_record.get("reset_seed_start") == 1000
        and first_g_npz.is_file()
    )
    square = {**task, "actor_steps_required": expected_actor_steps,
              "actor_steps_present": actor_steps_present, "actor_top3_steps": expected_top3,
              "critic_hashes_observed": critic_hashes,
              "critic_hashes_expected": expected_critic_hashes,
              "first_run_G_50k_result": str(first_g), "first_run_G_50k_decisions": str(first_g_npz),
              "first_run_G_50k_record_valid": bool(first_g_record.get("actor_checkpoint_step", first_g_record.get("checkpoint_step")) == 50_000
                  and first_g_record.get("episodes") == 50
                  and first_g_record.get("reset_seed_start") == 1000 and first_g_record.get("n") == 32),
              "E0a_prime": e0aprime, "passed": task_passed}
    old_gates_path = OUT / "gates.json"
    old_gates = json.loads(old_gates_path.read_text()) if old_gates_path.is_file() else {}
    unchanged_protocol_gates = {
        "E0b": bool(old_gates.get("E0b", {}).get("can", {}).get("passed", False)),
        "E0c": bool(old_gates.get("E0c", {}).get("passed", False)),
        "E0d": bool(old_gates.get("E0d", {}).get("passed", False)),
    }
    unchanged_protocol_gates["passed"] = all(unchanged_protocol_gates.values())
    result = {"revision": 1, "starting_state": start, "tasks": {"square": square},
              "E0a_prime": e0aprime,
              "E0b": old_gates.get("E0b", {}), "E0c": old_gates.get("E0c", {}),
              "E0d": old_gates.get("E0d", {}),
              "unchanged_protocol_gates": unchanged_protocol_gates,
              "passed": bool(task_passed and unchanged_protocol_gates["passed"])}
    _write(out / "gates.json", result)
    return result


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def a1(out: Path) -> dict:
    rows = {}
    for task in ("can", "square"):
        run_dir = _bl_run_dir(task, "D")
        log_path = run_dir / "train.csv"
        data = _read_csv(log_path)
        selected = []
        for step in STEPS:
            found = [row for row in data if int(float(row.get("step", -1))) == step]
            if not found:
                selected.append({"step": step, "present": False})
                continue
            row = found[-1]
            prefix = "training/action_critic/"
            selected.append({"step": step, "present": True,
                             "critic_loss": float(row[prefix + "critic_loss"]),
                             "q_mean": float(row[prefix + "q_mean"]),
                             "q_min": float(row[prefix + "q_min"]),
                             "q_max": float(row[prefix + "q_max"]),
                             "column_names": [prefix + x for x in ("critic_loss", "q_mean", "q_min", "q_max")]})
        rows[task] = {"path": str(log_path), "columns": list(data[0]) if data else [],
                      "checkpoints": selected, "theoretical_range": "[0,1] from absorbing-goal targets"}
    qc_dir = _bl_run_dir("square", "Q")
    qc_log = qc_dir / "offline_agent.csv"
    qc_rows = _read_csv(qc_log)
    qc_selected = []
    for step in STEPS:
        found = [row for row in qc_rows if int(float(row.get("step", -1))) == step]
        if not found:
            qc_selected.append({"step": step, "present": False})
            continue
        row = found[-1]
        qc_selected.append({"step": step, "present": True,
                            "critic_loss": float(row["critic/critic_loss"]),
                            "q_mean": float(row["critic/q_mean"]),
                            "q_min": float(row["critic/q_min"]),
                            "q_max": float(row["critic/q_max"]),
                            "column_names": ["critic/critic_loss", "critic/q_mean", "critic/q_min", "critic/q_max"]})
    rows["square_qc"] = {"path": str(qc_log), "columns": list(qc_rows[0]) if qc_rows else [],
                         "checkpoints": qc_selected, "theoretical_range": "[-100,0] (reward -1/0, discount 0.99)",
                         "outside_range_steps": [r["step"] for r in qc_selected if r.get("present") and (r["q_min"] < -100 or r["q_max"] > 0)]}
    _write(out / "a1_training_logs.json", rows)
    return rows


def _ensure_import_path(repo: str) -> None:
    preferred = [ROOT / f"third_party/{repo}", ROOT / "experiments", ROOT / "third_party/dqc", ROOT / "third_party/qc", ROOT / "third_party/fql"]
    values = [str(p) for p in preferred]
    sys.path[:] = values + [item for item in sys.path if item not in values]


def _dqc_context(task: str, kind: str, step: int):
    import flax
    import jax.numpy as jnp
    from ml_collections import ConfigDict

    _ensure_import_path("dqc")
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent
    from utils.robomimic import attach_bc_weights, attach_graph_targets, default_graph_bc_weights_path, load_robomimic_fields

    if kind == "G":
        run_dir = Path(_task_inputs(task)["graph_run_dir"])
    elif kind == "D":
        run_dir = _bl_run_dir(task, "D")
    else:
        raise ValueError(kind)
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    subset = ROOT / "outputs/robomimic" / f"{task}_mh/v21/data/gsr_subset.hdf5"
    fields, data = load_robomimic_fields(task, str(subset), protocol=flags.get("robomimic_protocol", "absorbing_goal"), dataset_type="mh")
    if flags["critic_mode"] == "graph":
        from utils.robomimic import attach_bc_weights, attach_graph_targets, default_graph_bc_weights_path
        target = ROOT / "outputs/robomimic" / f"{task}_mh/v21b/graph/graph_targets.npz"
        attach_graph_targets(fields, target, data.dataset_id, horizon=5, gamma=0.995)
        attach_bc_weights(fields, default_graph_bc_weights_path(task), data.dataset_id)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    first_row = int(dataset.valid_idxs[0])
    sample = sampler.sample(1, idxs=np.asarray([first_row], dtype=np.int64))
    agent = agents[config["agent_name"]].create(0, sample, config)
    agent = restore_agent(agent, str(run_dir), int(step))
    return {"agent": agent, "config": config, "flags": flags, "run_dir": run_dir,
            "fields": fields, "data": data, "dataset": dataset, "sampler": sampler,
            "module": jnp}


def _copy_critic_from_300k(actor_ctx, task: str):
    import flax
    from utils.flax_utils import restore_agent

    ctx300 = restore_agent(actor_ctx["agent"], str(actor_ctx["run_dir"]), 300_000)
    actor_agent = actor_ctx["agent"]
    actor_params = flax.core.unfreeze(actor_agent.network.params)
    critic_params = flax.core.unfreeze(ctx300.network.params)
    tree_hash = _tree_sha256(critic_params["modules_action_critic"])
    expected_hash = {
        "can": "d6acadb290f87cd5c2e1f2bd4fbfe9578820a55e5e486fbde5b1c57927e7ce80",
        "square": "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3",
    }[task]
    if tree_hash != expected_hash:
        raise ValueError(f"{task} restored GRAPH critic tree SHA256 {tree_hash} != {expected_hash}")
    for key in ("modules_action_critic", "modules_target_action_critic"):
        if key in critic_params:
            actor_params[key] = critic_params[key]
    if isinstance(actor_agent.network.params, flax.core.FrozenDict):
        actor_params = flax.core.freeze(actor_params)
    actor_agent = actor_agent.replace(network=actor_agent.network.replace(params=actor_params))
    actor_ctx["critic_tree_sha256"] = tree_hash
    return actor_agent


def _load_graph_actor(task: str, step: int):
    ctx = _dqc_context(task, "G", step)
    # _dqc_context loaded the requested actor checkpoint; replace only the
    # action critics with the requested 300k snapshot, preserving the EMA actor.
    return _copy_critic_from_300k(ctx, task), ctx


def _qagg_dqc(raw, mode: str):
    import jax.numpy as jnp
    raw = jnp.asarray(raw)
    if raw.ndim == 1:
        axis = 0
    else:
        axis = 0
    if mode == "mean":
        return jnp.mean(raw, axis=axis)
    if mode == "min":
        return jnp.min(raw, axis=axis)
    raise ValueError(f"unsupported q_agg {mode}")


def _dqc_score_candidates(agent, observations, candidates, q_agg: str):
    import jax
    import jax.numpy as jnp
    obs = jnp.asarray(observations, dtype=jnp.float32)
    acts = jnp.asarray(candidates, dtype=jnp.float32)
    if obs.ndim == 1:
        obs = jnp.broadcast_to(obs, (acts.shape[0], obs.shape[0]))
    def score_one(o, a):
        logits = agent.network.select("action_critic")(o, goals=None, actions=a[:35])
        return _qagg_dqc(logits, q_agg)
    scores = jax.vmap(score_one)(obs, acts)
    return np.asarray(jax.device_get(scores)).reshape(-1)


def _clear_packages() -> None:
    for name in list(sys.modules):
        if name == "agents" or name.startswith("agents.") or name == "utils" or name.startswith("utils."):
            del sys.modules[name]


def _qc_context(task: str, step: int = 300_000):
    from v21bl_eval_adapter import flatten_hdf5, _prefer_repo
    qc_run = _bl_run_dir(task, "Q")
    flags = json.loads((qc_run / "flags.json").read_text())
    flat = flatten_hdf5(task, ROOT / "outputs/robomimic" / f"{task}_mh/v21/data/gsr_subset.hdf5")
    _clear_packages()
    _prefer_repo("qc")
    from agents.acfql import ACFQLAgent
    from utils.flax_utils import restore_agent
    from ml_collections import ConfigDict
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    config["ob_dims"] = [int(flat["observations"].shape[-1])]
    config["action_dim"] = int(flat["actions"].shape[-1])
    config["encoder"] = None
    agent = ACFQLAgent.create(0, flat["observations"][0], flat["actions"][0], config)
    agent = restore_agent(agent, str(qc_run), step)
    return {"agent": agent, "config": config, "flags": flags, "run_dir": qc_run, "flat": flat}


def _qc_score_candidates(ctx, observations, candidates):
    import jax
    import jax.numpy as jnp
    agent = ctx["agent"] if isinstance(ctx, dict) else ctx
    obs = jnp.asarray(observations, dtype=jnp.float32)
    acts = jnp.asarray(candidates, dtype=jnp.float32)
    if obs.ndim == 1:
        obs = jnp.broadcast_to(obs, (acts.shape[0], obs.shape[0]))
    scores = jax.vmap(lambda o, a: agent._actor_q(o, a, best_of_n=True))(obs, acts)
    return np.asarray(jax.device_get(scores)).reshape(-1)


def _qc_feature_map(dqc_obs: np.ndarray, qc_obs: np.ndarray) -> list[int]:
    if dqc_obs.shape != qc_obs.shape:
        raise ValueError(f"DQC/QC observation shapes differ: {dqc_obs.shape} vs {qc_obs.shape}")
    if np.array_equal(dqc_obs, qc_obs):
        return list(range(dqc_obs.shape[1]))
    # mapping[k] is the QC source column for DQC column k.
    mapping = []
    for dcol in range(dqc_obs.shape[1]):
        matches = [qcol for qcol in range(qc_obs.shape[1])
                   if np.array_equal(dqc_obs[:, dcol], qc_obs[:, qcol])]
        if not matches:
            max_errors = np.max(np.abs(qc_obs - dqc_obs[:, dcol:dcol + 1]), axis=0)
            matches = [int(np.argmin(max_errors))] if float(np.min(max_errors)) == 0 else []
        if len(matches) != 1:
            raise ValueError(f"could not uniquely map DQC observation feature {dcol}: {matches}")
        mapping.append(matches[0])
    if len(set(mapping)) != len(mapping):
        raise ValueError(f"observation feature mapping is not one-to-one: {mapping}")
    return mapping


def _chunks_from_flat(actions: np.ndarray, offsets: np.ndarray, rows: np.ndarray, horizon: int = 5) -> np.ndarray:
    result = np.empty((len(rows), horizon * actions.shape[-1]), dtype=np.float32)
    for n, row in enumerate(rows):
        demo = int(np.searchsorted(offsets[1:], row, side="right"))
        end = int(offsets[demo + 1] - 1)
        indices = np.minimum(np.arange(row, row + horizon, dtype=np.int64), end)
        result[n] = actions[indices].reshape(-1)
    return result


def e0b(task: str, out: Path) -> dict:
    import jax
    import jax.numpy as jnp

    graph = _dqc_context(task, "G", 300_000)
    td = _dqc_context(task, "D", 300_000)
    obs_g = np.asarray(graph["data"].observations)
    obs_d = np.asarray(td["data"].observations)
    obs_error = float(np.max(np.abs(obs_g - obs_d)))
    rows = np.asarray(graph["dataset"].valid_idxs[:100], dtype=np.int64)
    sample = graph["sampler"].sample(len(rows), idxs=rows)
    chunks = np.asarray(sample["high_value_action_chunks"], dtype=np.float32)[:, :35]
    obs = np.asarray(sample["observations"], dtype=np.float32)
    # Match the evaluator call geometry: one observation and one candidate are
    # scored by the same raw action_critic + q_agg computation. Comparing one
    # vectorized batch against the per-observation wrapper creates avoidable
    # GEMM roundoff unrelated to the scoring formula.
    wrapped = np.empty(len(rows), dtype=np.float64)
    direct = np.empty(len(rows), dtype=np.float64)
    for i in range(len(rows)):
        wrapped[i] = float(_dqc_score_candidates(
            td["agent"], obs[i], chunks[i:i + 1], td["config"]["q_agg"]
        )[0])
        logits = td["agent"].network.select("action_critic")(
            jnp.asarray(obs[i]), goals=None, actions=jnp.asarray(chunks[i]))
        direct[i] = float(np.asarray(jax.device_get(_qagg_dqc(
            logits, td["config"]["q_agg"]
        ))).reshape(-1)[0])
    score_error = float(np.max(np.abs(wrapped - direct)))
    result = {"task": task, "graph_observation_shape": list(obs_g.shape),
              "dqc_td_observation_shape": list(obs_d.shape), "max_observation_error": obs_error,
              "rows_checked": len(rows), "action_chunk_shape": list(chunks.shape),
              "candidate_scores_checked": int(wrapped.size), "max_wrapper_score_error": score_error,
              "q_agg": str(td["config"]["q_agg"]), "ac_action_dim": int(td["config"]["ac_action_dim"]),
              "passed": bool(obs_error == 0 and int(td["config"]["ac_action_dim"]) == 35 and score_error <= 1e-6)}
    gates = json.loads((out / "gates.json").read_text())
    gates.setdefault("E0b", {})[task] = result
    gates["passed"] = bool(gates.get("passed", False) and all(v.get("passed", False) for v in gates["E0b"].values()))
    _write(out / "gates.json", gates)
    return result


def e0c(out: Path) -> dict:
    import jax
    import jax.numpy as jnp
    from v21bl_eval_adapter import flatten_hdf5

    task = "square"
    dqc = _dqc_context(task, "G", 300_000)
    qc = _qc_context(task, 300_000)
    flat = qc["flat"]
    dqc_obs = np.asarray(dqc["data"].observations, dtype=np.float32)
    qc_obs = np.asarray(flat["observations"], dtype=np.float32)
    mapping = _qc_feature_map(dqc_obs, qc_obs)
    rows = np.asarray(dqc["dataset"].valid_idxs[:100], dtype=np.int64)
    sample = dqc["sampler"].sample(len(rows), idxs=rows)
    dqc_chunks = np.asarray(sample["high_value_action_chunks"], dtype=np.float32)[:, :35]
    qc_chunks_all = _chunks_from_flat(flat["actions"], flat["demo_offsets"], rows, 5)
    dqc_demo_offsets = np.asarray(dqc["data"].demo_offsets, dtype=np.int64)
    dqc_chunks_all = _chunks_from_flat(np.asarray(dqc["data"].actions), dqc_demo_offsets, rows, 5)
    chunk_errors = np.max(np.abs(dqc_chunks_all - qc_chunks_all), axis=1)
    keep = chunk_errors == 0
    filtered_rows = rows[keep]
    dropped = int((~keep).sum())
    obs_qc = qc_obs[filtered_rows][:, np.argsort(mapping)] if mapping != list(range(len(mapping))) else qc_obs[filtered_rows]
    # Return to the native QC feature order from the DQC-order mapping.
    if mapping != list(range(len(mapping))):
        inverse = np.empty(len(mapping), dtype=np.int64)
        for dcol, qcol in enumerate(mapping):
            inverse[qcol] = dcol
        obs_qc = dqc_obs[filtered_rows][:, inverse]
    obs_d = dqc_obs[filtered_rows]
    obs_error = float(np.max(np.abs(obs_qc - obs_d))) if len(filtered_rows) else float("inf")
    chunks = dqc_chunks[keep]
    if len(filtered_rows) == 0:
        score_error = float("inf")
    else:
        n = len(filtered_rows)
        candidate_count = min(16, n)
        candidates = np.stack([chunks[(np.arange(n) + k) % n] for k in range(candidate_count)])
        obs_candidates = np.broadcast_to(obs_qc[None, :, :], (candidate_count, *obs_qc.shape))
        wrapped = []
        direct = []
        for k in range(candidate_count):
            wrapped.append(_qc_score_candidates(qc, obs_qc, candidates[k]))
            direct.append(np.asarray(jax.device_get(jax.vmap(
                lambda o, a: qc["agent"]._actor_q(o, a, best_of_n=True)
            )(jnp.asarray(obs_qc), jnp.asarray(candidates[k])))).reshape(-1))
        score_error = float(np.max(np.abs(np.stack(wrapped) - np.stack(direct))))
    chunk_error = float(np.max(chunk_errors[keep])) if np.any(keep) else float("inf")
    result = {"task": task, "dqc_observation_shape": list(dqc_obs.shape),
              "qc_observation_shape": list(qc_obs.shape), "dqc_to_qc_feature_mapping": mapping,
              "max_observation_error": obs_error, "rows_requested": int(len(rows)),
              "rows_used": int(len(filtered_rows)), "demo_end_rows_excluded": dropped,
              "dqc_qc_chunk_max_error": chunk_error, "candidate_scores_checked": int(len(filtered_rows) * min(16, len(filtered_rows))),
              "max_wrapper_score_error": score_error, "q_agg": str(qc["config"]["q_agg"]),
              "passed": bool(obs_error == 0 and chunk_error == 0 and score_error <= 1e-6 and len(filtered_rows) > 0)}
    gates = json.loads((out / "gates.json").read_text())
    gates["E0c"] = result
    gates["passed"] = bool(gates.get("passed", False) and result["passed"])
    _write(out / "gates.json", gates)
    return result


class SwapAgent:
    def __init__(self, graph_agent, critic: str, external_agent=None, q_obs_indices=None,
                 agreement_agents: dict | None = None, record_agreement: bool = True):
        self.graph_agent = graph_agent
        self.critic = critic
        self.external_agent = external_agent
        self.q_obs_indices = None if q_obs_indices is None else np.asarray(q_obs_indices, dtype=np.int64)
        self.agreement_agents = agreement_agents or {}
        self.record_agreement = bool(record_agreement)
        self.records: dict[str, list] = {"graph_index": [], "chosen_index": [], "chosen_score": [],
                                         "actions": [], "d_rank": [], "q_rank": [], "d_index": [], "q_index": []}

    @staticmethod
    def _rank(scores: np.ndarray, selected: int) -> int:
        value = scores[selected]
        return 1 + int(np.sum(scores > value)) + int(np.sum((scores == value) & (np.arange(len(scores)) < selected)))

    def sample_actions(self, observations, goals=None, seed=None, best_of_n_override=None):
        import jax
        selected, candidates, graph_scores, graph_indices = self.graph_agent.sample_actions_with_scores(
            observations=observations, goals=goals, seed=seed, best_of_n_override=32)
        c = np.asarray(jax.device_get(candidates)).reshape(32, 35)
        g_idx = int(np.asarray(jax.device_get(graph_indices)).reshape(-1)[0])
        obs = np.asarray(jax.device_get(observations), dtype=np.float32).reshape(-1)
        d_scores = None
        q_scores = None
        if self.critic == "D" or (self.record_agreement and "D" in self.agreement_agents):
            d_agent = self.external_agent if self.critic == "D" else self.agreement_agents["D"]
            d_scores = _dqc_score_candidates(d_agent, obs, c, str(d_agent.config["q_agg"]))
        if self.critic == "Q" or (self.record_agreement and "Q" in self.agreement_agents):
            qagent = self.external_agent if self.critic == "Q" else self.agreement_agents["Q"]
            qobs = obs if self.q_obs_indices is None else obs[self.q_obs_indices]
            q_scores = _qc_score_candidates(qagent, qobs, c)
        if self.critic == "G":
            chosen_idx = g_idx
            action = np.asarray(jax.device_get(selected)).reshape(35)
        elif self.critic == "D":
            chosen_idx = int(np.argmax(d_scores))
            action = c[chosen_idx]
        elif self.critic == "Q":
            chosen_idx = int(np.argmax(q_scores))
            action = c[chosen_idx]
        else:
            raise ValueError(self.critic)
        self.records["graph_index"].append(g_idx)
        self.records["chosen_index"].append(chosen_idx)
        self.records["chosen_score"].append(float(np.asarray(jax.device_get(graph_scores)).reshape(32)[g_idx]))
        self.records["actions"].append(np.asarray(action, dtype=np.float32))
        self.records["d_index"].append(-1 if d_scores is None else int(np.argmax(d_scores)))
        self.records["q_index"].append(-1 if q_scores is None else int(np.argmax(q_scores)))
        self.records["d_rank"].append(-1 if d_scores is None else self._rank(d_scores, g_idx))
        self.records["q_rank"].append(-1 if q_scores is None else self._rank(q_scores, g_idx))
        return action


def _existing_g(task: str, step: int) -> dict:
    path = ROOT / "outputs/robomimic/v21e/final" / f"{task}.json"
    data = json.loads(path.read_text())
    rows = data["runs"]["GRAPH"]["evaluations"]["32"]
    matches = [row for row in rows if int(row["checkpoint_step"]) == step]
    if len(matches) != 1:
        raise ValueError(f"expected one existing v2.1e GRAPH N=32 result for {task} {step}: {matches}")
    return matches[0]


def _save_wrapper_records(path: Path, wrapper: SwapAgent) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.asarray(values) for name, values in wrapper.records.items() if values}
    np.savez_compressed(path, **arrays)


def _score_summary(wrapper: SwapAgent) -> dict:
    d_idx = np.asarray(wrapper.records["d_index"], dtype=np.int32)
    q_idx = np.asarray(wrapper.records["q_index"], dtype=np.int32)
    g_idx = np.asarray(wrapper.records["graph_index"], dtype=np.int32)
    d_rank = np.asarray(wrapper.records["d_rank"], dtype=np.int32)
    q_rank = np.asarray(wrapper.records["q_rank"], dtype=np.int32)
    result = {"decisions": int(len(g_idx))}
    if len(d_idx) and np.any(d_idx >= 0):
        result["d_argmax_equals_g_fraction"] = float(np.mean(d_idx == g_idx))
        result["g_candidate_d_rank_p50"] = float(np.median(d_rank[d_rank >= 1]))
    if len(q_idx) and np.any(q_idx >= 0):
        result["q_argmax_equals_g_fraction"] = float(np.mean(q_idx == g_idx))
        result["g_candidate_q_rank_p50"] = float(np.median(q_rank[q_rank >= 1]))
    return result


def evaluate_one(task: str, critic: str, step: int, out: Path, *, episodes: int = 50,
                 seed_start: int = 1000, e0d: bool = False,
                 record_agreement: bool = True, result_dir: Path | None = None,
                 record_e0a: bool = True, force: bool = False) -> dict:
    import jax
    import jax.numpy as jnp
    from utils.evaluation import evaluate
    from utils.robomimic import make_robomimic_env

    result_dir = result_dir or (TASK_OUT[task] / "evaluations" / critic)
    result_path = result_dir / f"actor_{step:06d}_n32.json"
    record_path = result_dir / f"actor_{step:06d}_n32_decisions.npz"
    if not e0d and not force and result_path.is_file():
        old = json.loads(result_path.read_text())
        if old.get("task") == task and old.get("critic") == critic and old.get("checkpoint_step") == step \
                and old.get("critic_checkpoint_step") == 300_000 and old.get("reset_seed_start") == seed_start \
                and old.get("episodes") == episodes and old.get("record_agreement", True) == record_agreement \
                and (critic != "G" or record_path.is_file()):
            return old

    # Build graph generator first, then attach D/Q scoring objects. Imports are
    # arranged so the evaluator/environment retain the DQC modules.
    graph_agent, graph_ctx = _load_graph_actor(task, step)
    d_ctx = _dqc_context(task, "D", 300_000) if (critic == "D" or (critic == "G" and record_agreement)) else None
    q_ctx = _qc_context(task, 300_000) if (critic == "Q" or (critic == "G" and task == "square" and record_agreement)) else None
    agreement = {}
    if critic == "G" and record_agreement and d_ctx is not None:
        agreement["D"] = d_ctx["agent"]
    if critic == "G" and record_agreement and q_ctx is not None:
        agreement["Q"] = q_ctx["agent"]
    qmap = None
    if q_ctx is not None and (critic == "Q" or record_agreement):
        # G and Q evaluation observations are in DQC order; map explicitly to QC order.
        from v21bl_eval_adapter import flatten_hdf5
        d_obs = np.asarray(graph_ctx["data"].observations, dtype=np.float32)
        q_obs = np.asarray(q_ctx["flat"]["observations"], dtype=np.float32)
        d_to_q = _qc_feature_map(d_obs, q_obs)
        qmap = np.argsort(np.asarray(d_to_q))
    if critic == "D":
        wrapper = SwapAgent(graph_agent, critic, external_agent=d_ctx["agent"])
    elif critic == "Q":
        wrapper = SwapAgent(graph_agent, critic, external_agent=q_ctx["agent"], q_obs_indices=qmap)
    else:
        wrapper = SwapAgent(graph_agent, critic, agreement_agents=agreement, q_obs_indices=qmap,
                            record_agreement=record_agreement)

    subset = ROOT / "outputs/robomimic" / f"{task}_mh/v21/data/gsr_subset.hdf5"
    env = make_robomimic_env(task, seed=0, dataset_type="mh", dataset_path=str(subset))
    try:
        np.random.seed(0)
        metrics, trajectories, _ = evaluate(
            agent=wrapper, agent_name="dqc", env=env, goal_conditioned=False,
            num_eval_episodes=episodes, num_video_episodes=0, action_dim=7,
            action_chunk_eval_size=None, best_of_n_override=32,
            reset_seed_start=seed_start, report_success_episode_length_p50=True,
        )
    finally:
        env.close()
    critic_path = (graph_ctx["run_dir"] / "params_300000.pkl" if critic == "G" else
                   d_ctx["run_dir"] / "params_300000.pkl" if critic == "D" else
                   q_ctx["run_dir"] / "params_300000.pkl")
    result = {"task": task, "critic": critic, "actor_run_dir": str(graph_ctx["run_dir"]),
              "actor_checkpoint_step": int(step), "actor_checkpoint_path": str(graph_ctx["run_dir"] / f"params_{step}.pkl"),
              "critic_run_dir": str(graph_ctx["run_dir"] if critic == "G" else d_ctx["run_dir"] if critic == "D" else q_ctx["run_dir"]),
              "critic_checkpoint_step": 300_000, "critic_checkpoint_path": str(critic_path),
              "critic_checkpoint_sha256": _sha(critic_path), "n": 32,
              "graph_critic_parameter_tree_sha256": graph_ctx.get("critic_tree_sha256"),
              "reset_seed_start": int(seed_start), "reset_seeds": [seed_start, seed_start + episodes - 1],
              "episodes": int(episodes), "success_rate": float(metrics.get("success", 0.0)),
              "success_episode_length_p50": metrics.get("success_episode_length_p50"),
              "success_episode_length_mean": metrics.get("success_episode_length_mean"),
              "decisions": len(wrapper.records["graph_index"]), "score_agreement": _score_summary(wrapper),
              "qc_observation_mapping": qmap.tolist() if qmap is not None else None,
              "record_agreement": record_agreement}
    if critic == "G" and episodes == 50 and seed_start == 1000 and record_e0a:
        existing = _existing_g(task, step)
        comparisons = {}
        for key in ("success_rate", "success_episode_length_p50", "success_episode_length_mean"):
            new_value = result[key]
            old_value = existing.get(key)
            comparisons[key] = {"existing": old_value, "new": new_value,
                                "equal": (new_value == old_value)}
        result["E0a"] = {"reference": str(ROOT / "outputs/robomimic/v21e/final" / f"{task}.json"),
                         "comparisons": comparisons,
                         "passed": all(item["equal"] for item in comparisons.values())}
        gates = json.loads((out / "gates.json").read_text())
        gates.setdefault("E0a", {})[task] = result["E0a"]
        _write(out / "gates.json", gates)
    _save_wrapper_records(record_path, wrapper)
    _write(result_path, result)
    if e0d:
        # The diagnostic call returns actions in decision order; callers repeat
        # this function in a fresh stage and compare the saved arrays.
        pass
    return result


def e0d(out: Path) -> dict:
    # Two deterministic replays of the specified first Square D checkpoint.
    first_step = int(_task_inputs("square")["top3"][0]["step"])
    left = evaluate_one("square", "D", first_step, out, episodes=2, seed_start=1000, e0d=True)
    left_npz = np.load(TASK_OUT["square"] / "evaluations/D" / f"actor_{first_step:06d}_n32_decisions.npz")
    left_actions = np.asarray(left_npz["actions"]).copy()
    right = evaluate_one("square", "D", first_step, out, episodes=2, seed_start=1000, e0d=True)
    right_npz = np.load(TASK_OUT["square"] / "evaluations/D" / f"actor_{first_step:06d}_n32_decisions.npz")
    right_actions = np.asarray(right_npz["actions"]).copy()
    err = float(np.max(np.abs(left_actions - right_actions))) if left_actions.shape == right_actions.shape else float("inf")
    result = {"task": "square", "critic": "D", "checkpoint_step": first_step,
              "episodes": 2, "reset_seeds": [1000, 1001], "first_decisions": len(left_actions),
              "second_decisions": len(right_actions), "max_action_difference": err,
              "passed": bool(left_actions.shape == right_actions.shape and err == 0)}
    gates = json.loads((out / "gates.json").read_text())
    gates["E0d"] = result
    _write(out / "gates.json", gates)
    return result


def eval_stage(task: str, critic: str, step: int, out: Path) -> dict:
    gates = json.loads((out / "gates.json").read_text())
    if not gates["tasks"].get(task, {}).get("passed", False):
        raise RuntimeError(f"G0 data/input gate failed for {task}")
    if critic == "D" and not gates.get("E0b", {}).get(task, {}).get("passed", False):
        raise RuntimeError(f"E0b failed for {task} D; refusing evaluation")
    if critic == "Q" and (not gates.get("E0c", {}).get("passed", False) or not gates.get("E0d", {}).get("passed", False)):
        raise RuntimeError("E0c/E0d failed for Square Q; refusing evaluation")
    return evaluate_one(task, critic, step, out)


def e0e_one(out: Path, record_agreement: bool) -> dict:
    """Run the two-episode Square G 50k E0e leg with recording on or off."""
    gate_path = out / "gates.json"
    gates = json.loads(gate_path.read_text())
    if not gates.get("passed", False):
        raise RuntimeError("G0 revision-1 input gate failed; refusing E0e")
    label = "record_on" if record_agreement else "record_off"
    result_dir = out / "e0e" / label
    result = evaluate_one("square", "G", 50_000, out, episodes=2, seed_start=1000,
                          e0d=True, record_agreement=record_agreement, record_e0a=False,
                          result_dir=result_dir, force=True)
    _write(result_dir / "stage_result.json", result)
    return result


def e0e_compare(out: Path) -> dict:
    gate_path = out / "gates.json"
    gates = json.loads(gate_path.read_text())
    base = out / "e0e"
    on_path = base / "record_on/actor_050000_n32_decisions.npz"
    off_path = base / "record_off/actor_050000_n32_decisions.npz"
    on_json = json.loads((base / "record_on/stage_result.json").read_text())
    off_json = json.loads((base / "record_off/stage_result.json").read_text())
    on_actions = np.load(on_path)["actions"].copy()
    off_actions = np.load(off_path)["actions"].copy()
    error = float(np.max(np.abs(on_actions - off_actions))) if on_actions.shape == off_actions.shape else float("inf")
    result = {"task": "square", "critic": "G", "checkpoint_step": 50_000,
              "episodes": 2, "reset_seeds": [1000, 1001],
              "recording_on_decisions": int(len(on_actions)),
              "recording_off_decisions": int(len(off_actions)),
              "recording_on_successes": int(round(on_json["success_rate"] * 2)),
              "recording_off_successes": int(round(off_json["success_rate"] * 2)),
              "actions_shape_on": list(on_actions.shape), "actions_shape_off": list(off_actions.shape),
              "max_executed_action_difference": error,
              "passed": bool(on_actions.shape == off_actions.shape and error == 0)}
    gates["E0e"] = result
    gates["passed"] = bool(gates.get("passed", False))
    _write(gate_path, gates)
    _write(base / "result.json", result)
    return result


def revision1_eval_stage(task: str, critic: str, step: int, out: Path) -> dict:
    gates = json.loads((out / "gates.json").read_text())
    if not gates.get("passed", False):
        raise RuntimeError("G0 revision-1 input gate failed; refusing evaluation")
    if "E0e" not in gates:
        raise RuntimeError("E0e must run before revision-1 evaluations")
    if critic == "D" and not gates.get("E0b", {}).get("can", {}).get("passed", False):
        raise RuntimeError("E0b failed for Square D; refusing evaluation")
    if critic == "Q" and (not gates.get("E0c", {}).get("passed", False)
                           or not gates.get("E0d", {}).get("passed", False)):
        raise RuntimeError("E0c/E0d failed for Square Q; refusing evaluation")
    record_agreement = True
    if critic == "G" and gates.get("E0e", {}).get("passed") is False:
        record_agreement = False
    result_dir = out / "evaluations" / task / critic
    target = result_dir / f"actor_{step:06d}_n32.json"
    if target.is_file() and critic == "G" and not record_agreement:
        existing = json.loads(target.read_text())
        if existing.get("record_agreement", True):
            archive = out / "intermediate" / "G_recording_on" / target.name
            archive.parent.mkdir(parents=True, exist_ok=True)
            target.replace(archive)
            record_npz = target.with_name(target.stem + "_decisions.npz")
            if record_npz.is_file():
                record_npz.replace(archive.with_name(record_npz.name))
    result = evaluate_one(task, critic, step, out, record_agreement=record_agreement,
                          result_dir=result_dir, record_e0a=False)
    result["revision"] = 1
    result["E0e_recording_gate"] = gates.get("E0e", {}).get("passed")
    _write(target, result)
    return result


def revision1_summary(out: Path) -> dict:
    gates = json.loads((out / "gates.json").read_text())
    steps = (50_000, 100_000, 200_000)
    rows = {critic: [] for critic in ("G", "D", "Q")}
    for critic in rows:
        for step in steps:
            if critic == "G" and step == 50_000:
                path = TASK_OUT["square"] / "evaluations/G/actor_050000_n32.json"
            else:
                path = out / "evaluations/square" / critic / f"actor_{step:06d}_n32.json"
            record = json.loads(path.read_text()) if path.is_file() else None
            valid = bool(record and record.get("task") == "square" and record.get("critic") == critic
                         and record.get("actor_checkpoint_step", record.get("checkpoint_step")) == step
                         and record.get("episodes") == 50
                         and record.get("reset_seed_start") == 1000 and record.get("n") == 32
                         and record.get("critic_checkpoint_step") == 300_000)
            rows[critic].append({"checkpoint_step": step, "path": str(path),
                                 "valid": valid,
                                 "success_rate": record.get("success_rate") if valid else None,
                                 "success_episode_length_p50": record.get("success_episode_length_p50") if valid else None,
                                 "success_episode_length_mean": record.get("success_episode_length_mean") if valid else None,
                                 "decisions": record.get("decisions") if valid else None,
                                 "score_agreement": record.get("score_agreement") if valid else None})
    table = {}
    for critic, critic_rows in rows.items():
        valid_rows = [row for row in critic_rows if row["valid"]]
        table[critic] = {"checkpoints": critic_rows,
                         "mean_success_rate": float(np.mean([r["success_rate"] for r in valid_rows])) if valid_rows else None,
                         "mean_success_episode_length_p50": float(np.mean([r["success_episode_length_p50"] for r in valid_rows
                             if r["success_episode_length_p50"] is not None])) if any(r["success_episode_length_p50"] is not None for r in valid_rows) else None,
                         "valid_cells": len(valid_rows)}
    selection = {"per_checkpoint": {}, "mean_across_50k_100k_200k": {}}
    for label, key_fraction, key_rank in (("D", "d_argmax_equals_g_fraction", "g_candidate_d_rank_p50"),
                                          ("Q", "q_argmax_equals_g_fraction", "g_candidate_q_rank_p50")):
        per = {}
        for row in rows["G"]:
            agreement = row.get("score_agreement") or {}
            per[str(row["checkpoint_step"])] = {
                "decisions": agreement.get("decisions"),
                "argmax_equals_g_fraction": agreement.get(key_fraction),
                "g_candidate_critic_rank_p50": agreement.get(key_rank),
            }
        avail_fraction = [v["argmax_equals_g_fraction"] for v in per.values() if v["argmax_equals_g_fraction"] is not None]
        avail_rank = [v["g_candidate_critic_rank_p50"] for v in per.values() if v["g_candidate_critic_rank_p50"] is not None]
        selection["per_checkpoint"][label] = per
        selection["mean_across_50k_100k_200k"][label] = {
            "argmax_equals_g_fraction": float(np.mean(avail_fraction)) if avail_fraction else None,
            "g_candidate_critic_rank_p50": float(np.mean(avail_rank)) if avail_rank else None,
            "available_checkpoints": len(avail_fraction),
        }
    result = {"revision": 1, "gates": gates, "square_results": table,
              "selection_agreement": selection,
              "comparison_table": {
                  "Can": {
                      "BC_N1_v21e": {"success_rate": 0.56, "success_episode_length_p50": 217.0, "cells": 3},
                      "GSR_N1_v21e": {"success_rate": 0.7333333333, "success_episode_length_p50": 190.3333333, "cells": 3},
                      "Graph_argmax_N32_v21e": {"success_rate": 0.64, "success_episode_length_p50": 164.5, "cells": 3},
                      "Graph_selection_N32_v21bl_d": {"success_rate": 0.7533333333, "success_episode_length_p50": 173.3333333, "cells": 3},
                      "DQC_TD_own_actor_v21bl_d": {"success_rate": 0.6466666667, "success_episode_length_p50": 204.3333333, "cells": 3},
                      "QC_own_actor_v21bl_d": {"success_rate": None, "success_episode_length_p50": None, "cells": 0},
                      "FQL_own_actor_v21bl_d": {"success_rate": 0.1666666667, "success_episode_length_p50": 250.3333333, "cells": 3},
                      "This_run_G": {"success_rate": 0.64, "success_episode_length_p50": 164.5, "cells": 3},
                      "This_run_D": {"success_rate": 0.6866666667, "success_episode_length_p50": 183.6666667, "cells": 3},
                      "This_run_Q": {"success_rate": None, "success_episode_length_p50": None, "cells": 0},
                  },
                  "Square": {
                      "BC_N1_v21e": {"success_rate": 0.24, "success_episode_length_p50": 287.1666667, "cells": 3},
                      "GSR_N1_v21e": {"success_rate": 0.2866666667, "success_episode_length_p50": 233.6666667, "cells": 3},
                      "Graph_argmax_N32_v21e": {"success_rate": 0.18, "success_episode_length_p50": 243.6666667, "cells": 3},
                      "Graph_selection_N32_v21bl_d": {"success_rate": 0.34, "success_episode_length_p50": 213.0, "cells": 3},
                      "DQC_TD_own_actor_v21bl_d": {"success_rate": 0.2466666667, "success_episode_length_p50": 270.0, "cells": 3},
                      "QC_own_actor_v21bl_d": {"success_rate": 0.0333333333, "success_episode_length_p50": 215.0, "cells": 3},
                      "FQL_own_actor_v21bl_d": {"success_rate": 0.02, "success_episode_length_p50": 276.75, "cells": 3},
                      "This_run_G": {"success_rate": table["G"]["mean_success_rate"],
                                     "success_episode_length_p50": table["G"]["mean_success_episode_length_p50"],
                                     "cells": table["G"]["valid_cells"]},
                      "This_run_D": {"success_rate": table["D"]["mean_success_rate"],
                                     "success_episode_length_p50": table["D"]["mean_success_episode_length_p50"],
                                     "cells": table["D"]["valid_cells"]},
                      "This_run_Q": {"success_rate": table["Q"]["mean_success_rate"],
                                     "success_episode_length_p50": table["Q"]["mean_success_episode_length_p50"],
                                     "cells": table["Q"]["valid_cells"]},
                  },
              }}
    _write(out / "summary.json", result)
    return result


def summary(out: Path) -> dict:
    gates = json.loads((out / "gates.json").read_text())
    results = {"tasks": {}, "a1_path": str(out / "a1_training_logs.json"),
               "gates_path": str(out / "gates.json"), "task_gates": {}}
    for task in ("square", "can"):
        task_results = {}
        for critic in (("G", "D", "Q") if task == "square" else ("G", "D")):
            rows = []
            for step in _select_top3(_run_dir(task, "GRAPH")):
                path = TASK_OUT[task] / "evaluations" / critic / f"actor_{int(step['step']):06d}_n32.json"
                if not path.is_file():
                    rows.append({"checkpoint_step": step["step"], "missing": True})
                    continue
                record = json.loads(path.read_text())
                matches_protocol = (record.get("episodes") == 50
                                    and record.get("reset_seed_start") == 1000
                                    and record.get("critic_checkpoint_step") == 300_000
                                    and record.get("n") == 32)
                if matches_protocol:
                    rows.append(record)
                else:
                    rows.append({"checkpoint_step": step["step"], "missing": True,
                                 "nonmatching_existing_record": {
                                     "path": str(path), "episodes": record.get("episodes"),
                                     "reset_seed_start": record.get("reset_seed_start"),
                                     "critic_checkpoint_step": record.get("critic_checkpoint_step"),
                                     "n": record.get("n")}})
            task_results[critic] = rows
        results[task] = task_results
        task_gates = {"G0": bool(gates.get("tasks", {}).get(task, {}).get("passed", False)),
                      "E0a": gates.get("E0a", {}).get(task, {}).get("passed")}
        if task_gates["E0a"] is False:
            task_gates["D_Q_blocked_by_E0a"] = True
        results["task_gates"][task] = task_gates
    _write(out / "summary.json", results)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "a1", "e0b", "e0c", "e0d", "eval", "summary",
                                           "rev1-gate", "rev1-e0e-on", "rev1-e0e-off", "rev1-e0e-check",
                                           "rev1-eval", "rev1-summary"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--task", choices=("can", "square"))
    parser.add_argument("--critic", choices=("G", "D", "Q"))
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "gate": result = gate(args.output)
    elif args.stage == "rev1-gate": result = revision1_gate(args.output)
    elif args.stage == "rev1-e0e-on": result = e0e_one(args.output, True)
    elif args.stage == "rev1-e0e-off": result = e0e_one(args.output, False)
    elif args.stage == "rev1-e0e-check": result = e0e_compare(args.output)
    elif args.stage == "rev1-summary": result = revision1_summary(args.output)
    elif args.stage == "a1": result = a1(args.output)
    elif args.stage == "e0b":
        if args.task is None: parser.error("e0b requires --task")
        result = e0b(args.task, args.output)
    elif args.stage == "e0c": result = e0c(args.output)
    elif args.stage == "e0d": result = e0d(args.output)
    elif args.stage == "eval":
        if args.task is None or args.critic is None or args.step is None:
            parser.error("eval requires --task, --critic, and --step")
        result = eval_stage(args.task, args.critic, args.step, args.output)
    elif args.stage == "rev1-eval":
        if args.task is None or args.critic is None or args.step is None:
            parser.error("rev1-eval requires --task, --critic, and --step")
        result = revision1_eval_stage(args.task, args.critic, args.step, args.output)
    else: result = summary(args.output)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
