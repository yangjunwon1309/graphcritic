#!/usr/bin/env python3
"""Evaluate v2.1e GRAPH checkpoints at N=4 and N=8, recording critic choices."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
sys.path.insert(0, str(DQC))
sys.path.insert(1, str(ROOT / "third_party/qc"))
sys.path.insert(2, str(ROOT / "third_party/fql"))
sys.path.insert(3, str(ROOT / "experiments"))

import v21e_checkpoint_protocol as protocol

OUT = ROOT / "outputs/robomimic/v21e/small_n"
GC_OUT = ROOT / "outputs/robomimic/v21e/gc_select"
GAMMA = 0.995
EVAL_SEEDS = [1000, 1049]
SCREEN_SEEDS = [0, 49]
SCREEN_STEPS = [50_000, 100_000, 150_000, 200_000, 250_000, 300_000]
EXPECTED = {
    "can": {
        "subset_sha256": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
        "critic_sha256": "d6acadb290f87cd5c2e1f2bd4fbfe9578820a55e5e486fbde5b1c57927e7ce80",
        "all_steps": [50_000, 100_000, 150_000, 300_000],
        "top3_steps": [50_000, 100_000, 150_000],
    },
    "square": {
        "subset_sha256": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
        "critic_sha256": "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3",
        "all_steps": [50_000, 100_000, 200_000, 300_000],
        "top3_steps": [50_000, 100_000, 200_000],
    },
}


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_dir(task: str) -> Path:
    return protocol._run_dir(task, "GRAPH")


def _top3(task: str, run_dir: Path) -> list[dict]:
    selected = protocol.select_top3(run_dir)
    expected = EXPECTED[task]["top3_steps"]
    actual = [int(item["step"]) for item in selected]
    if actual != expected:
        raise RuntimeError(f"{task}: selected top-3 steps {actual}, expected {expected}")
    return selected


def _preflight() -> dict:
    tasks = {}
    for task, expected in EXPECTED.items():
        subset = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
        graph = ROOT / f"outputs/robomimic/{task}_mh/v21b/graph/graph_targets.npz"
        run_dir = _run_dir(task)
        flags = run_dir / "flags.json"
        checkpoints = {
            str(step): (run_dir / f"params_{step}.pkl").is_file()
            for step in expected["all_steps"]
        }
        final_path = ROOT / f"outputs/robomimic/v21e/final/{task}.json"
        final = json.loads(final_path.read_text())
        graph_final = final["runs"]["GRAPH"]
        final_top3 = [int(item["step"]) for item in graph_final["top3"]]
        n32_hashes = {
            item.get("critic_sha256")
            for item in graph_final["evaluations"]["32"]
            if int(item["checkpoint_step"]) in expected["top3_steps"]
        }
        n1_n32_entries = {
            n: {int(item["checkpoint_step"]) for item in graph_final["evaluations"][str(n)]}
            for n in (1, 32)
        }
        from utils.robomimic import array_content_sha256, default_graph_bc_weights_path

        weights_path = default_graph_bc_weights_path(task)
        weights = np.load(weights_path, mmap_mode="r", allow_pickle=False)
        weights_hash = array_content_sha256(weights)
        task_result = {
            "subset_path": str(subset),
            "subset_sha256": _sha256(subset) if subset.is_file() else None,
            "subset_hash_passed": subset.is_file() and _sha256(subset) == expected["subset_sha256"],
            "graph_targets_path": str(graph),
            "graph_targets_exists": graph.is_file(),
            "gsr_weights_path": str(weights_path),
            "gsr_weights_exists": weights_path.is_file(),
            "gsr_weights_sha256": weights_hash,
            "run_dir": str(run_dir),
            "flags_exists": flags.is_file(),
            "checkpoint_exists": checkpoints,
            "checkpoint_inventory_passed": all(checkpoints.values()),
            "top3_steps": [int(item["step"]) for item in _top3(task, run_dir)],
            "expected_top3_steps": expected["top3_steps"],
            "top3_passed": final_top3 == expected["top3_steps"] == [int(x["step"]) for x in _top3(task, run_dir)],
            "final_path": str(final_path),
            "final_exists": final_path.is_file(),
            "existing_n1_n32_steps": {str(n): sorted(values) for n, values in n1_n32_entries.items()},
            "final_top3_steps": final_top3,
            "critic_sha256_expected": expected["critic_sha256"],
            "critic_hashes_in_final_n32": sorted(n32_hashes),
            "final_n1_n32_complete": all(set(expected["top3_steps"]).issubset(values) for values in n1_n32_entries.values()),
            "passed": False,
        }
        task_result["passed"] = bool(
            task_result["subset_hash_passed"] and task_result["graph_targets_exists"]
            and task_result["gsr_weights_exists"] and task_result["checkpoint_inventory_passed"]
            and task_result["top3_passed"] and task_result["final_exists"]
            and task_result["final_n1_n32_complete"]
            and n32_hashes == {expected["critic_sha256"]}
        )
        tasks[task] = task_result
    return {"tasks": tasks, "passed": all(item["passed"] for item in tasks.values())}


def _git(repo: Path, *args: str) -> str:
    import subprocess

    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _source_eval_valid(row: dict, *, task: str, n: int, step: int,
                       critic_required: bool) -> bool:
    expected_hash = EXPECTED[task]["critic_sha256"]
    valid = (
        row.get("task") == task
        and int(row.get("checkpoint_step", -1)) == int(step)
        and int(row.get("n", -1)) == int(n)
        and int(row.get("episodes", -1)) == 50
        and row.get("reset_seeds") == EVAL_SEEDS
        and isinstance(row.get("success_rate"), (int, float))
    )
    if critic_required:
        valid = valid and int(row.get("critic_checkpoint_step", -1)) == 300_000
        valid = valid and row.get("critic_sha256") == expected_hash
        if "critic_hash_passed" in row:
            valid = valid and bool(row["critic_hash_passed"])
    return bool(valid)


def _gc_preflight() -> dict:
    import subprocess

    repos = {
        "root": (ROOT, "quasi_develop"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", "master"),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    repo_state = {}
    for key, (repo, branch) in repos.items():
        actual_branch = _git(repo, "branch", "--show-current")
        head = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
        branch_ok = actual_branch == ("" if key == "fql" else branch)
        repo_state[key] = {
            "path": str(repo), "branch_expected": branch,
            "branch_actual": actual_branch, "head": head, "dirty": dirty,
            "clean_branch_passed": not dirty and branch_ok,
        }
    ancestors = {
        "root_contains_21c3fb3": subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "21c3fb3", "HEAD"],
            check=False,
        ).returncode == 0,
        "dqc_contains_6eb751e": subprocess.run(
            ["git", "-C", str(ROOT / "third_party/dqc"), "merge-base", "--is-ancestor", "6eb751e", "HEAD"],
            check=False,
        ).returncode == 0,
    }
    pointers = {}
    for path, key in (("third_party/qc", "qc"), ("third_party/fql", "fql"),
                      ("third_party/dqc", "dqc")):
        pointer = _git(ROOT, "rev-parse", f"HEAD:{path}")
        head = repo_state[key]["head"]
        pointers[path] = {"root_pointer": pointer, "worktree_head": head,
                          "passed": pointer == head}
    base_lock = subprocess.check_output(["git", "-C", str(ROOT), "show", "040e636:pixi.lock"])
    current_lock = (ROOT / "pixi.lock").read_bytes()
    lock_hash_base = hashlib.sha256(base_lock).hexdigest()
    lock_hash_current = hashlib.sha256(current_lock).hexdigest()
    lock = {"baseline_commit": "040e636", "baseline_sha256": lock_hash_base,
            "current_sha256": lock_hash_current, "passed": lock_hash_base == lock_hash_current}

    report_path = ROOT / "outputs/robomimic/v21e/report_metrics.json"
    final_paths = {task: ROOT / f"outputs/robomimic/v21e/final/{task}.json"
                   for task in ("can", "square")}
    small_paths = {task: ROOT / f"outputs/robomimic/v21e/small_n/eval_{task}.json"
                   for task in ("can", "square")}
    required_jsons = {str(path): path.is_file() for path in
                      [report_path, *final_paths.values(), *small_paths.values()]}
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    inventory = {}
    reuse_validation = {}
    restored_critics = {}
    for task, expected in EXPECTED.items():
        subset = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
        run_dir = _run_dir(task)
        subset_hash = _sha256(subset) if subset.is_file() else None
        checkpoint_files = {str(step): (run_dir / f"params_{step}.pkl").is_file()
                            for step in SCREEN_STEPS}
        task_report = report.get("tasks", {}).get(task, {}).get("runs", {})
        screening_rows = {
            mode: task_report.get(mode, {}).get("screening", [])
            for mode in ("BC", "GRAPH")
        }
        report_rows_ok = all(
            len(screening_rows[mode]) == len(SCREEN_STEPS)
            and [int(row.get("step", -1)) for row in screening_rows[mode]] == SCREEN_STEPS
            and all(isinstance(row.get("success_rate"), (int, float)) for row in screening_rows[mode])
            for mode in ("BC", "GRAPH")
        )
        inventory[task] = {
            "subset_path": str(subset), "subset_sha256_expected": expected["subset_sha256"],
            "subset_sha256_actual": subset_hash,
            "subset_passed": subset_hash == expected["subset_sha256"],
            "run_dir": str(run_dir), "checkpoints": checkpoint_files,
            "all_six_checkpoints_passed": all(checkpoint_files.values()),
            "report_metrics_screening_rows": {
                mode: [{"step": int(row["step"]), "success_rate": float(row["success_rate"])}
                       for row in screening_rows[mode]] for mode in ("BC", "GRAPH")
            },
            "report_metrics_six_rows_passed": report_rows_ok,
        }
        final = json.loads(final_paths[task].read_text()) if final_paths[task].is_file() else {}
        final_graph = final.get("runs", {}).get("GRAPH", {}).get("evaluations", {})
        final_bc = final.get("runs", {}).get("BC", {}).get("evaluations", {})
        valid_reuse = []
        invalid_rows = []
        for row in final_bc.get("1", []):
            ok = _source_eval_valid(row, task=task, n=1,
                                    step=int(row.get("checkpoint_step", -1)), critic_required=False)
            (valid_reuse if ok else invalid_rows).append({"source": "v21e final BC N=1", "row": row})
        for n in (1, 32):
            for row in final_graph.get(str(n), []):
                ok = _source_eval_valid(row, task=task, n=n,
                                        step=int(row.get("checkpoint_step", -1)),
                                        critic_required=(n == 32))
                (valid_reuse if ok else invalid_rows).append({"source": f"v21e final GRAPH N={n}", "row": row})
        small = json.loads(small_paths[task].read_text()) if small_paths[task].is_file() else {}
        for row in small.get("evaluations", []):
            n = int(row.get("n", -1))
            ok = n in (4, 8) and _source_eval_valid(
                row, task=task, n=n, step=int(row.get("checkpoint_step", -1)), critic_required=True
            )
            (valid_reuse if ok else invalid_rows).append({"source": "v21e small_n", "row": row})
        reuse_validation[task] = {
            "valid_existing_rows": len(valid_reuse),
            "invalid_existing_rows": len(invalid_rows),
            "invalid_rows": invalid_rows,
            "passed": not invalid_rows,
        }

    # Restore each task's actor and the shared 300k critic once, without running an evaluation.
    if all(row["subset_passed"] and row["all_six_checkpoints_passed"]
           for row in inventory.values()) and all(required_jsons.values()):
        for task in ("can", "square"):
            context = _task_context(task)
            _, actual_hash = _restore_actor_and_critic(task, context, SCREEN_STEPS[0])
            restored_critics[task] = {
                "expected_sha256": EXPECTED[task]["critic_sha256"],
                "actual_sha256": actual_hash,
                "passed": actual_hash == EXPECTED[task]["critic_sha256"],
            }

    checks = {
        "repositories_clean_and_branches": all(x["clean_branch_passed"] for x in repo_state.values()),
        "required_ancestors": all(ancestors.values()),
        "submodule_pointers_match": all(x["passed"] for x in pointers.values()),
        "pixi_lock_unchanged_from_040e636": lock["passed"],
        "required_jsons_exist": all(required_jsons.values()),
        "task_inventories": all(x["subset_passed"] and x["all_six_checkpoints_passed"]
                                 and x["report_metrics_six_rows_passed"] for x in inventory.values()),
        "existing_reuse_rows_valid": all(x["passed"] for x in reuse_validation.values()),
        "restored_critic_hashes": all(x.get("passed", False) for x in restored_critics.values())
                                  and len(restored_critics) == 2,
        "seed_sets_disjoint": set(range(SCREEN_SEEDS[0], SCREEN_SEEDS[1] + 1)).isdisjoint(
            set(range(EVAL_SEEDS[0], EVAL_SEEDS[1] + 1))
        ),
    }
    return {
        "repositories": repo_state, "ancestors": ancestors, "submodule_pointers": pointers,
        "pixi_lock": lock, "required_jsons": required_jsons, "inventory": inventory,
        "reuse_validation": reuse_validation, "restored_critics": restored_critics,
        "expected_screen_seeds": SCREEN_SEEDS, "expected_final_seeds": EVAL_SEEDS,
        "checks": checks, "passed": all(checks.values()),
    }


def _task_context(task: str) -> dict:
    import flax
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.robomimic import (
        attach_bc_weights,
        attach_graph_targets,
        default_graph_bc_weights_path,
        load_robomimic_fields,
    )

    run_dir = _run_dir(task)
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    subset = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
    fields, data = load_robomimic_fields(
        task, str(subset), protocol="absorbing_goal", dataset_type="mh"
    )
    target_path = ROOT / f"outputs/robomimic/{task}_mh/v21b/graph/graph_targets.npz"
    attach_graph_targets(fields, target_path, data.dataset_id, horizon=5, gamma=GAMMA)
    attach_bc_weights(fields, default_graph_bc_weights_path(task), data.dataset_id)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    init_sample = sampler.sample(
        1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64)
    )
    template = agents[config["agent_name"]].create(0, init_sample, config)
    return {
        "flax": flax,
        "config": config,
        "data": data,
        "dataset": dataset,
        "sampler": sampler,
        "template": template,
        "run_dir": run_dir,
    }


def _restore_actor_and_critic(task: str, context: dict, actor_step: int):
    from utils.flax_utils import restore_agent

    flax = context["flax"]
    run_dir = context["run_dir"]
    template = context["template"]
    actor_agent = restore_agent(template, str(run_dir), int(actor_step))
    critic_agent = restore_agent(template, str(run_dir), 300_000)
    actor_params = flax.core.unfreeze(actor_agent.network.params)
    critic_params = flax.core.unfreeze(critic_agent.network.params)
    for key in ("modules_action_critic", "modules_target_action_critic"):
        if key in critic_params:
            actor_params[key] = critic_params[key]
    if isinstance(actor_agent.network.params, flax.core.FrozenDict):
        actor_params = flax.core.freeze(actor_params)
    actor_agent = actor_agent.replace(network=actor_agent.network.replace(params=actor_params))
    actual_hash = protocol._tree_sha256(actor_params["modules_action_critic"])
    if actual_hash != EXPECTED[task]["critic_sha256"]:
        raise RuntimeError(
            f"{task} 300k critic hash {actual_hash} != {EXPECTED[task]['critic_sha256']}"
        )
    return actor_agent, actual_hash


def _d1_gate_task(task: str) -> dict:
    from agents.dqc import DQCAgent
    from utils.robomimic import make_robomimic_env

    context = _task_context(task)
    agent, critic_hash = _restore_actor_and_critic(task, context, 50_000)
    valid_idxs = np.asarray(context["dataset"].valid_idxs, dtype=np.int64)
    positions = np.linspace(0, len(valid_idxs) - 1, 16, dtype=np.int64)
    sample_idxs = valid_idxs[positions]
    sample = context["sampler"].sample(16, idxs=sample_idxs)
    observations = np.asarray(sample["observations"], dtype=np.float32)
    rows = []
    for observation_index, observation in enumerate(observations):
        obs = jnp.asarray(observation, dtype=jnp.float32)
        seed = jax.random.PRNGKey(21_000 + observation_index)
        for count in (4, 8, 32):
            old_action = np.asarray(jax.device_get(agent.sample_actions(
                obs, goals=None, seed=seed, best_of_n_override=count
            )), dtype=np.float32).reshape(-1)
            action, candidates, scores, selected = agent.sample_actions_with_scores(
                obs, goals=None, seed=seed, best_of_n_override=count
            )
            action = np.asarray(jax.device_get(action), dtype=np.float32).reshape(-1)
            candidates = np.asarray(jax.device_get(candidates), dtype=np.float32).reshape(count, -1)
            scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(count)
            selected = int(np.asarray(jax.device_get(selected)).reshape(()))
            broadcast_obs = jnp.broadcast_to(obs, (count, *obs.shape))
            recomputed_heads = agent.network.select("action_critic")(
                broadcast_obs, goals=None, actions=jnp.asarray(candidates, dtype=jnp.float32)
            )
            recomputed_scores = np.asarray(
                jax.device_get(jnp.mean(recomputed_heads, axis=0)), dtype=np.float32
            ).reshape(count)
            action_error = float(np.max(np.abs(old_action - action)))
            selected_error = float(np.max(np.abs(action - candidates[selected])))
            score_error = float(np.max(np.abs(scores - recomputed_scores)))
            argmax_ok = selected == int(np.argmax(scores))
            row = {
                "valid_idx": int(sample_idxs[observation_index]),
                "observation_index": observation_index,
                "n": count,
                "action_max_abs_error": action_error,
                "selected_candidate_max_abs_error": selected_error,
                "score_max_abs_error": score_error,
                "selected_index": selected,
                "argmax_index": int(np.argmax(scores)),
                "argmax_passed": argmax_ok,
                "passed": action_error <= 1e-6 and selected_error <= 1e-6
                          and score_error <= 1e-5 and argmax_ok,
            }
            rows.append(row)
    return {
        "task": task,
        "actor_checkpoint_step": 50_000,
        "critic_checkpoint_step": 300_000,
        "critic_sha256": critic_hash,
        "selected_valid_idxs": [int(x) for x in sample_idxs],
        "observations": 16,
        "counts": [4, 8, 32],
        "comparisons": rows,
        "max_action_error": max(row["action_max_abs_error"] for row in rows),
        "max_selected_candidate_error": max(row["selected_candidate_max_abs_error"] for row in rows),
        "max_score_error": max(row["score_max_abs_error"] for row in rows),
        "passed": all(row["passed"] for row in rows)
                  and critic_hash == EXPECTED[task]["critic_sha256"],
    }


def run_gate() -> dict:
    preflight = _preflight()
    if not preflight["passed"]:
        result = {"preflight": preflight, "D1": {}, "D2": {}, "passed": False}
        _write(OUT / "gates.json", result)
        return result
    d1 = {task: _d1_gate_task(task) for task in ("can", "square")}
    d2 = {
        task: {
            "expected_sha256": EXPECTED[task]["critic_sha256"],
            "observed_sha256": d1[task]["critic_sha256"],
            "passed": d1[task]["critic_sha256"] == EXPECTED[task]["critic_sha256"],
        }
        for task in ("can", "square")
    }
    result = {
        "preflight": preflight,
        "D1": d1,
        "D2": d2,
        "passed": all(row["passed"] for row in d1.values())
                  and all(row["passed"] for row in d2.values()),
    }
    _write(OUT / "gates.json", result)
    return result


class _EpisodeTracker:
    def __init__(self, env):
        self.env = env
        self.episode_index = -1
        self.step_index = 0

    def reset(self, *args, **kwargs):
        self.episode_index += 1
        self.step_index = 0
        return self.env.reset(*args, **kwargs)

    def step(self, action):
        result = self.env.step(action)
        self.step_index += 1
        return result

    def close(self):
        return self.env.close()


class _ScoredPolicy:
    def __init__(self, agent, tracker, count: int):
        self.agent = agent
        self.tracker = tracker
        self.count = count
        self.records = []

    def sample_actions(self, observations, goals=None, seed=None, best_of_n_override=None):
        count = self.count if best_of_n_override is None else int(best_of_n_override)
        action, candidates, scores, selected = self.agent.sample_actions_with_scores(
            observations, goals=goals, seed=seed, best_of_n_override=count
        )
        self.records.append({
            "episode_index": int(self.tracker.episode_index),
            "episode_step": int(self.tracker.step_index),
            "candidate_scores": np.asarray(jax.device_get(scores), dtype=np.float32).reshape(count),
            "candidate_actions": np.asarray(jax.device_get(candidates), dtype=np.float32).reshape(count, 35),
            "selected_index": int(np.asarray(jax.device_get(selected)).reshape(())),
        })
        return action


def _evaluate_one(
    task: str,
    context: dict,
    actor_step: int,
    count: int,
    *,
    reset_seed_start: int = 1000,
    output_root: Path | None = None,
    eval_phase: str | None = None,
) -> dict:
    from utils.evaluation import evaluate, flatten
    from utils.robomimic import make_robomimic_env

    agent, critic_hash = _restore_actor_and_critic(task, context, actor_step)
    subset = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
    raw_env = make_robomimic_env(task, seed=0, dataset_type="mh", dataset_path=str(subset))
    env = _EpisodeTracker(raw_env)
    policy = _ScoredPolicy(agent, env, count)
    try:
        np.random.seed(0)
        metrics, trajs, _ = evaluate(
            agent=policy,
            agent_name=context["config"]["agent_name"],
            env=env,
            goal_conditioned=False,
            num_eval_episodes=50,
            num_video_episodes=0,
            action_dim=int(context["data"].actions.shape[-1]),
            action_chunk_eval_size=None,
            best_of_n_override=count,
            reset_seed_start=int(reset_seed_start),
            report_success_episode_length_p50=True,
        )
    finally:
        env.close()

    episode_success = []
    episode_length = []
    for trajectory in trajs:
        final_info = trajectory["info"][-1] if trajectory.get("info") else {}
        episode_success.append(float(flatten(final_info).get("success", 0.0)) > 0.0)
        episode_length.append(len(trajectory["action"]))
    if len(episode_success) != 50 or len(policy.records) == 0:
        raise RuntimeError(f"{task} checkpoint {actor_step} N={count}: incomplete evaluation")
    if any(record["episode_index"] < 0 or record["episode_index"] >= 50 for record in policy.records):
        raise RuntimeError("decision log has an invalid episode index")

    episode_success_arr = np.asarray(episode_success, dtype=np.bool_)
    episode_length_arr = np.asarray(episode_length, dtype=np.int32)
    output_root = OUT if output_root is None else output_root
    eval_dir = output_root / "evaluations" / task
    if eval_phase:
        eval_dir = eval_dir / eval_phase
    eval_dir.mkdir(parents=True, exist_ok=True)
    stem = f"actor_{actor_step:06d}_n{count}"
    npz_path = eval_dir / f"{stem}.npz"
    tmp_path = eval_dir / f"{stem}.npz.tmp"
    episodes = np.asarray([record["episode_index"] for record in policy.records], dtype=np.int16)
    steps = np.asarray([record["episode_step"] for record in policy.records], dtype=np.int16)
    scores = np.stack([record["candidate_scores"] for record in policy.records]).astype(np.float32)
    candidates = np.stack([record["candidate_actions"] for record in policy.records]).astype(np.float32)
    selected = np.asarray([record["selected_index"] for record in policy.records], dtype=np.int16)
    with tmp_path.open("wb") as stream:
        np.savez(
            stream,
            episode_index=episodes,
            episode_step=steps,
            candidate_scores=scores,
            selected_index=selected,
            candidate_actions=candidates,
            episode_success=episode_success_arr,
            episode_length=episode_length_arr,
        )
    tmp_path.replace(npz_path)
    result = {
        "task": task,
        "checkpoint_step": int(actor_step),
        "critic_checkpoint_step": 300_000,
        "critic_sha256": critic_hash,
        "critic_hash_passed": critic_hash == EXPECTED[task]["critic_sha256"],
        "n": int(count),
        "episodes": 50,
        "reset_seeds": [int(reset_seed_start), int(reset_seed_start + 49)],
        "decisions": int(len(policy.records)),
        "success_rate": float(metrics.get("success", 0.0)),
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
        "successes_from_episodes": int(episode_success_arr.sum()),
        "episode_log_path": str(npz_path),
    }
    _write(eval_dir / f"{stem}.json", result)
    return result


def _require_gc_gate() -> dict:
    path = GC_OUT / "gates.json"
    if not path.is_file():
        raise FileNotFoundError(f"v2.1e GC-select G0 gate is missing: {path}")
    gates = json.loads(path.read_text())
    if not gates.get("passed"):
        raise RuntimeError("v2.1e GC-select G0/D2/E1/R1 gate did not pass")
    return gates


def run_gc_gate() -> dict:
    preflight = _gc_preflight()
    if not preflight["passed"]:
        _write(GC_OUT / "gates.json", preflight)
        return preflight
    result = {**preflight, "passed": True}
    _write(GC_OUT / "gates.json", result)
    return result


def run_gc_screen(task: str) -> dict:
    _require_gc_gate()
    context = _task_context(task)
    evaluations = [
        _evaluate_one(task, context, step, 32, reset_seed_start=SCREEN_SEEDS[0],
                      output_root=GC_OUT, eval_phase="screen")
        for step in SCREEN_STEPS
    ]
    ranked = sorted(evaluations, key=lambda row: (row["success_rate"], row["checkpoint_step"]),
                    reverse=True)
    result = {
        "task": task,
        "n": 32,
        "episodes": 50,
        "reset_seeds": SCREEN_SEEDS,
        "critic_checkpoint_step": 300_000,
        "critic_sha256": EXPECTED[task]["critic_sha256"],
        "evaluations": evaluations,
        "six_checkpoint_mean_success_rate": float(np.mean([row["success_rate"] for row in evaluations])),
        "selected_top3": [
            {"step": int(row["checkpoint_step"]), "success_rate": float(row["success_rate"])}
            for row in ranked[:3]
        ],
    }
    _write(GC_OUT / f"screen_{task}.json", result)
    return result


def _source_rows(task: str, n: int) -> list[dict]:
    if n in (1, 32):
        path = ROOT / f"outputs/robomimic/v21e/final/{task}.json"
        run = "BC" if n == 1 else "GRAPH"
        return json.loads(path.read_text())["runs"][run]["evaluations"][str(n)]
    path = ROOT / f"outputs/robomimic/v21e/small_n/eval_{task}.json"
    return [row for row in json.loads(path.read_text())["evaluations"] if int(row["n"]) == n]


def _valid_reuse_row(row: dict, task: str, step: int, count: int) -> bool:
    return _source_eval_valid(
        row, task=task, n=count, step=step, critic_required=(count in (4, 8, 32))
    )


def run_gc_final(task: str) -> dict:
    _require_gc_gate()
    screen_path = GC_OUT / f"screen_{task}.json"
    if not screen_path.is_file():
        raise FileNotFoundError(f"N=32 screening result is missing: {screen_path}")
    screen = json.loads(screen_path.read_text())
    selected = [int(row["step"]) for row in screen["selected_top3"]]
    if len(selected) != 3 or any(step not in SCREEN_STEPS for step in selected):
        raise RuntimeError(f"invalid selected top-3 steps for {task}: {selected}")
    context = _task_context(task)
    evaluations = []
    for step in selected:
        for count in (4, 8, 32):
            matches = [row for row in _source_rows(task, count)
                       if int(row.get("checkpoint_step", -1)) == step]
            if len(matches) > 1:
                raise RuntimeError(f"duplicate prior rows for {task} step={step} N={count}")
            if matches:
                source_row = matches[0]
                if not _valid_reuse_row(source_row, task, step, count):
                    raise RuntimeError(
                        f"R1 rejected prior value for {task} step={step} N={count}; reuse blocked"
                    )
                row = {
                    **source_row,
                    "source": "existing v2.1e final" if count == 32 else "existing v2.1e small_n",
                    "reused": True,
                }
            else:
                row = _evaluate_one(task, context, step, count, reset_seed_start=EVAL_SEEDS[0],
                                    output_root=GC_OUT, eval_phase="final")
                if not _valid_reuse_row(row, task, step, count):
                    raise RuntimeError(f"D2/seed/count validation failed after {task} N={count}")
                row = {**row, "source": "new gc_select evaluation", "reused": False}
            evaluations.append(row)
    result = {
        "task": task,
        "episodes": 50,
        "reset_seeds": EVAL_SEEDS,
        "critic_checkpoint_step": 300_000,
        "critic_sha256": EXPECTED[task]["critic_sha256"],
        "selected_top3_steps": selected,
        "evaluations": evaluations,
    }
    _write(GC_OUT / f"final_{task}.json", result)
    return result


def _metric_pair(row: dict, source: str) -> dict:
    return {
        "checkpoint_step": int(row["checkpoint_step"]),
        "success_rate": float(row["success_rate"]),
        "success_episode_length_p50": row.get("success_episode_length_p50"),
        "source": source,
        "reused": source.startswith("existing"),
    }


def _top3_metrics(rows: list[dict]) -> dict:
    ranked = sorted(rows, key=lambda row: (row["success_rate"], row["checkpoint_step"]),
                    reverse=True)
    best = ranked[0]
    return {
        "top3_mean_success_rate": float(np.mean([row["success_rate"] for row in rows])),
        "top3_mean_success_episode_length_p50": float(np.mean([
            row["success_episode_length_p50"] for row in rows
            if row.get("success_episode_length_p50") is not None
        ])) if any(row.get("success_episode_length_p50") is not None for row in rows) else None,
        "best_success_rate": float(best["success_rate"]),
        "best_checkpoint_step": int(best["checkpoint_step"]),
        "best_success_episode_length_p50": best.get("success_episode_length_p50"),
    }


def run_gc_summary() -> dict:
    _require_gc_gate()
    prior_metrics = json.loads((ROOT / "outputs/robomimic/v21e/report_metrics.json").read_text())
    tasks = {}
    for task in ("can", "square"):
        screen = json.loads((GC_OUT / f"screen_{task}.json").read_text())
        final_gc = json.loads((GC_OUT / f"final_{task}.json").read_text())
        prior_final = json.loads((ROOT / f"outputs/robomimic/v21e/final/{task}.json").read_text())
        prior_task = prior_metrics["tasks"][task]["runs"]
        screening = {}
        for mode, label in (("BC", "BC N=1"), ("GRAPH", "GSR GRAPH N=1")):
            rows = prior_task[mode]["screening"]
            screening[label] = {
                "evaluations": [{"step": int(row["step"]), "success_rate": float(row["success_rate"]),
                                 "source": "existing v2.1e report_metrics"} for row in rows],
                "six_checkpoint_mean_success_rate": float(np.mean([row["success_rate"] for row in rows])),
            }
        graph_screen_rows = [
            {"checkpoint_step": int(row["checkpoint_step"]), "success_rate": float(row["success_rate"]),
             "selected_top3": int(row["checkpoint_step"]) in
                               {int(item["step"]) for item in screen["selected_top3"]},
             "source": "new gc_select N=32 screening"}
            for row in screen["evaluations"]
        ]
        screening["Graph Critic N=32"] = {
            "evaluations": graph_screen_rows,
            "six_checkpoint_mean_success_rate": screen["six_checkpoint_mean_success_rate"],
            "selected_top3": screen["selected_top3"],
        }

        final_rows = {}
        for label, mode, n, steps, rows in (
            ("BC N=1", "BC", 1,
             [int(row["step"]) for row in prior_final["runs"]["BC"]["top3"]],
             prior_final["runs"]["BC"]["evaluations"]["1"]),
            ("GSR GRAPH N=1", "GRAPH", 1,
             [int(row["step"]) for row in prior_final["runs"]["GRAPH"]["top3"]],
             prior_final["runs"]["GRAPH"]["evaluations"]["1"]),
        ):
            selected_rows = [row for step in steps for row in rows
                             if int(row["checkpoint_step"]) == step]
            if len(selected_rows) != 3:
                raise RuntimeError(f"expected three existing final rows for {task} {label}")
            metrics = [_metric_pair(row, "existing v2.1e final") for row in selected_rows]
            final_rows[label] = {"evaluations": metrics, **_top3_metrics(metrics)}
        for n in (4, 8, 32):
            rows = [row for row in final_gc["evaluations"] if int(row["n"]) == n]
            if len(rows) != 3:
                raise RuntimeError(f"expected three final rows for {task} Graph Critic N={n}")
            metrics = [_metric_pair(row, row["source"]) for row in rows]
            final_rows[f"Graph Critic N={n}"] = {"evaluations": metrics, **_top3_metrics(metrics)}
        tasks[task] = {
            "screening_seeds": SCREEN_SEEDS,
            "screening": screening,
            "final_seeds": EVAL_SEEDS,
            "graph_critic_selected_top3": screen["selected_top3"],
            "final": final_rows,
        }
    result = {
        "tasks": tasks,
        "source_n1_screening": "outputs/robomimic/v21e/report_metrics.json",
        "source_final": "outputs/robomimic/v21e/final/{can,square}.json",
        "source_small_n": "outputs/robomimic/v21e/small_n/eval_{can,square}.json",
    }
    _write(GC_OUT / "summary.json", result)
    return result


def run_evaluations(task: str) -> dict:
    gates = json.loads((OUT / "gates.json").read_text())
    if not gates.get("passed"):
        raise RuntimeError("D1/D2 gate did not pass; evaluation is blocked")
    context = _task_context(task)
    results = []
    for item in _top3(task, context["run_dir"]):
        step = int(item["step"])
        for count in (4, 8):
            results.append(_evaluate_one(task, context, step, count))
    result = {"task": task, "evaluations": results}
    _write(OUT / f"eval_{task}.json", result)
    return result


def _selection_metrics(npz_path: Path) -> dict:
    with np.load(npz_path, allow_pickle=False) as data:
        scores = np.asarray(data["candidate_scores"], dtype=np.float64)
        actions = np.asarray(data["candidate_actions"], dtype=np.float64)
        selected = np.asarray(data["selected_index"], dtype=np.int64)
        episode_index = np.asarray(data["episode_index"], dtype=np.int64)
        success_by_episode = np.asarray(data["episode_success"], dtype=np.bool_)
    if scores.ndim != 2 or actions.shape != (scores.shape[0], scores.shape[1], 35):
        raise ValueError(f"invalid candidate arrays in {npz_path}")
    chosen_scores = scores[np.arange(scores.shape[0]), selected]
    delta_s = chosen_scores - scores.mean(axis=1)
    # log(sigmoid(s)) is evaluated in a stable form before conversion to frames.
    khat = -np.logaddexp(0.0, -scores) / np.log(GAMMA)
    chosen_khat = khat[np.arange(khat.shape[0]), selected]
    delta_khat = khat.mean(axis=1) - chosen_khat
    action_xyz = actions.reshape(scores.shape[0], scores.shape[1], 5, 7)[..., :3]
    move = np.linalg.norm(action_xyz, axis=(2, 3))
    chosen_move = move[np.arange(move.shape[0]), selected]
    mean_move = move.mean(axis=1)

    groups = {
        "all": np.ones(scores.shape[0], dtype=np.bool_),
        "success": success_by_episode[episode_index],
        "failure": ~success_by_episode[episode_index],
    }
    result = {}
    for name, mask in groups.items():
        def average(values):
            return float(values[mask].mean()) if np.any(mask) else None
        result[name] = {
            "decisions": int(mask.sum()),
            "delta_s": average(delta_s),
            "delta_khat": average(delta_khat),
            "m_selected": average(chosen_move),
            "m_candidate_mean": average(mean_move),
        }
    return result


def run_summary() -> dict:
    gates = json.loads((OUT / "gates.json").read_text())
    if not gates.get("passed"):
        raise RuntimeError("D1/D2 gate did not pass; summary is blocked")
    tasks = {}
    for task in ("can", "square"):
        final = json.loads((ROOT / f"outputs/robomimic/v21e/final/{task}.json").read_text())
        graph_final = final["runs"]["GRAPH"]
        eval_by_step_n = {
            n: {int(row["checkpoint_step"]): row for row in graph_final["evaluations"][str(n)]}
            for n in (1, 32)
        }
        eval_by_step_local = {}
        for count in (4, 8):
            path = OUT / f"eval_{task}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            for row in json.loads(path.read_text())["evaluations"]:
                if row["n"] == count:
                    eval_by_step_local[(row["checkpoint_step"], count)] = row
        checkpoints = []
        for step in EXPECTED[task]["top3_steps"]:
            success_by_n = {}
            selection = {}
            for count in (1, 4, 8, 32):
                if count in (1, 32):
                    row = eval_by_step_n[count][step]
                else:
                    row = eval_by_step_local[(step, count)]
                success_by_n[str(count)] = {
                    "success_rate": float(row["success_rate"]),
                    "success_episode_length_p50": row.get("success_episode_length_p50"),
                    "source": "v2.1e final JSON" if count in (1, 32) else "v2.1e small_n evaluation",
                }
                if count in (4, 8):
                    npz_path = Path(row["episode_log_path"])
                    selection[str(count)] = _selection_metrics(npz_path)
            checkpoints.append({"checkpoint_step": step, "success_by_n": success_by_n,
                                "selection_metrics": selection})
        tasks[task] = {"checkpoints": checkpoints}
    result = {"tasks": tasks, "source_n1_n32": "outputs/robomimic/v21e/final/{can,square}.json"}
    _write(OUT / "summary.json", result)
    return result


def main() -> int:
    global OUT, GC_OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "gate", "eval-can", "eval-square", "summary", "gc-gate",
        "screen-can", "screen-square", "final-can", "final-square", "gc-summary",
    ))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    is_gc_stage = args.stage in ("gc-gate", "screen-can", "screen-square",
                                 "final-can", "final-square", "gc-summary")
    if is_gc_stage:
        GC_OUT = (args.output or GC_OUT).resolve()
        GC_OUT.mkdir(parents=True, exist_ok=True)
    else:
        OUT = (args.output or OUT).resolve()
        OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "gate":
        result = run_gate()
    elif args.stage == "eval-can":
        result = run_evaluations("can")
    elif args.stage == "eval-square":
        result = run_evaluations("square")
    elif args.stage == "summary":
        result = run_summary()
    elif args.stage == "gc-gate":
        result = run_gc_gate()
    elif args.stage == "screen-can":
        result = run_gc_screen("can")
    elif args.stage == "screen-square":
        result = run_gc_screen("square")
    elif args.stage == "final-can":
        result = run_gc_final("can")
    elif args.stage == "final-square":
        result = run_gc_final("square")
    else:
        result = run_gc_summary()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("passed", True) else 4


if __name__ == "__main__":
    raise SystemExit(main())
