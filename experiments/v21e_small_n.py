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
GAMMA = 0.995
EVAL_SEEDS = [1000, 1049]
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


def _evaluate_one(task: str, context: dict, actor_step: int, count: int) -> dict:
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
            reset_seed_start=1000,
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
    eval_dir = OUT / "evaluations" / task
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
        "reset_seeds": EVAL_SEEDS,
        "decisions": int(len(policy.records)),
        "success_rate": float(metrics.get("success", 0.0)),
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
        "successes_from_episodes": int(episode_success_arr.sum()),
        "episode_log_path": str(npz_path),
    }
    _write(eval_dir / f"{stem}.json", result)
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
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "eval-can", "eval-square", "summary"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "gate":
        result = run_gate()
    elif args.stage == "eval-can":
        result = run_evaluations("can")
    elif args.stage == "eval-square":
        result = run_evaluations("square")
    else:
        result = run_summary()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("passed", True) else 4


if __name__ == "__main__":
    raise SystemExit(main())
