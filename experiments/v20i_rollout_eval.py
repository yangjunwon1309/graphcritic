#!/usr/bin/env python3
"""v2.0i checkpoint evaluation with optional per-episode trajectory archives."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party/qc"
for path in (ROOT, QC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.flax_utils import restore_agent_with_file

from experiments.v20h_nsweep_eval import _q_scores
from graphcritic.bridges.robomimic_events import CLOSE_DELTA, object_world_pose, quaternion_angle

MAX_CANDIDATES = 32
GRIPPER_CLOSED_OPENING_MAX = 0.06


def _candidate_batch(agent, observation, episode_idx: int, decision_idx: int,
                     action_size: int, n: int):
    key = jax.random.PRNGKey(0)
    key = jax.random.fold_in(key, int(episode_idx))
    key = jax.random.fold_in(key, int(decision_idx))
    noises = jax.random.normal(key, (MAX_CANDIDATES, action_size))[:n]
    obs = jnp.asarray(observation, dtype=jnp.float32)
    obs_batch = jnp.broadcast_to(obs, (n, *obs.shape))
    chunks = jnp.clip(agent.compute_flow_actions(obs_batch, noises), -1.0, 1.0)
    qhat, qs = _q_scores(agent, obs_batch, chunks)
    return (np.asarray(jax.device_get(chunks)), np.asarray(jax.device_get(qhat)),
            np.asarray(jax.device_get(qs)))


def _close_env(env) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()
    else:
        close = getattr(getattr(env, "env", None), "close", None)
        if callable(close):
            close()


def _phase_trace(observations: np.ndarray, target_xyz: np.ndarray) -> tuple[list[str], dict]:
    obs = np.asarray(observations, dtype=np.float64)
    pos = object_world_pose(obs)[:, :3]
    opening = obs[:, 7] - obs[:, 8]
    falling = np.diff(opening) < -CLOSE_DELTA
    close_hits = np.flatnonzero(falling)
    close = int(close_hits[0] + 1) if len(close_hits) else None
    rest_z = float(np.median(pos[:min(5, len(pos)), 2]))
    lift = None
    if close is not None:
        hits = np.flatnonzero((opening[close:] <= GRIPPER_CLOSED_OPENING_MAX) & (pos[close:, 2] >= rest_z + 0.01))
        if len(hits):
            lift = close + int(hits[0])
    distance = np.linalg.norm(pos[:, :2] - target_xyz[None, :2], axis=1)
    insertion = None
    if lift is not None:
        hits = np.flatnonzero(distance[lift:] < 0.05)
        if len(hits):
            insertion = lift + int(hits[0])
    phases = []
    for frame in range(len(obs)):
        if close is None or frame < close:
            phases.append("approach")
        elif lift is None or frame < lift:
            phases.append("grasp")
        elif insertion is None or frame < insertion:
            phases.append("transport")
        else:
            phases.append("insertion")
    return phases, {"close": close, "lift": lift, "insertion": insertion, "rest_z": rest_z,
                    "target_distance": distance.tolist()}


def _failure_type(observations: np.ndarray, success: bool, target_xyz: np.ndarray) -> tuple[str, dict]:
    phases, event = _phase_trace(observations, target_xyz)
    obs = np.asarray(observations, dtype=np.float64)
    xyz = object_world_pose(obs)[:, :3]
    lift = event["lift"]
    if success:
        return "success", {**event, "phase_trace": phases}
    if lift is None:
        label = "failed_to_grasp"
    elif np.any(xyz[lift:, 2] <= event["rest_z"] + 0.005):
        label = "dropped_after_lift"
    elif min(event["target_distance"][lift:] or [math.inf]) >= 0.05:
        label = "never_within_5cm"
    else:
        label = "insertion_timeout"
    return label, {**event, "phase_trace": phases}


def _run_episode_recording(agent, env, *, episode: int, n: int, action_dim: int, horizon: int,
                          rollout_path: Path, target_xyz: np.ndarray, failure_enabled: bool) -> dict:
    observation, info = env.reset(options={"seed": episode})
    initial_observation = np.asarray(observation, dtype=np.float32).copy()
    pre_obs = []
    next_obs = []
    actions = []
    step_decision_index = []
    decision_scores, decision_heads, selected_chunks, candidate_chunks, decision_starts = [], [], [], [], []
    decision_ranges, disagreements = [], []
    queue: list[np.ndarray] = []
    queue_decision = -1
    length = 0
    done = False
    success = False
    while not done:
        if not queue:
            chunks, scores, qs = _candidate_batch(
                agent, observation, episode, len(decision_ranges), action_dim * horizon, n,
            )
            chosen = int(np.argmax(scores))
            heads = qs[:, chosen]
            decision_ranges.append(float(np.max(scores) - np.min(scores)))
            disagreements.append(float(abs(heads[0] - heads[1])) if len(heads) >= 2 else 0.0)
            decision_starts.append(length)
            decision_scores.append(scores.astype(np.float32))
            decision_heads.append(qs.astype(np.float32))
            selected_chunks.append(chunks[chosen].reshape(horizon, action_dim).astype(np.float32))
            candidate_chunks.append(chunks.astype(np.float32))
            queue = [np.asarray(a, dtype=np.float32) for a in chunks[chosen].reshape(horizon, action_dim)]
            queue_decision = len(decision_ranges) - 1
        action = np.clip(queue.pop(0), -1.0, 1.0)
        pre_obs.append(np.asarray(observation, dtype=np.float32).copy())
        observation, reward, terminated, truncated, info = env.step(action)
        next_obs.append(np.asarray(observation, dtype=np.float32).copy())
        actions.append(action.copy())
        step_decision_index.append(queue_decision)
        done = bool(terminated or truncated)
        success = bool(info.get("success", 0))
        length += 1
    observation_trace = np.concatenate((initial_observation[None, :], np.asarray(next_obs, dtype=np.float32)), axis=0)
    rollout_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rollout_path,
        initial_observation=initial_observation,
        observations=np.asarray(pre_obs, dtype=np.float32),
        next_observations=np.asarray(next_obs, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        step_decision_index=np.asarray(step_decision_index, dtype=np.int32),
        decision_start_steps=np.asarray(decision_starts, dtype=np.int32),
        selected_chunks=np.asarray(selected_chunks, dtype=np.float32),
        candidate_chunks=np.asarray(candidate_chunks, dtype=np.float32),
        candidate_scores=np.asarray(decision_scores, dtype=np.float32),
        candidate_q_heads=np.asarray(decision_heads, dtype=np.float32),
        candidate_sampling=np.asarray("prefix of deterministic 32-noise batch"),
    )
    category, phase_info = _failure_type(observation_trace, success, target_xyz) if failure_enabled else (None, None)
    compact_phase = None
    if phase_info is not None:
        compact_phase = {k: phase_info.get(k) for k in ("close", "lift", "insertion", "rest_z")}
    return {
        "episode": episode, "reset_seed": episode, "success": success,
        "length": length, "decision_count": len(decision_ranges),
        "qhat_range_mean": float(np.mean(decision_ranges)) if decision_ranges else None,
        "qhat_range_p50": float(np.median(decision_ranges)) if decision_ranges else None,
        "ensemble_disagreement_mean": float(np.mean(disagreements)) if disagreements else None,
        "ensemble_disagreement_p50": float(np.median(disagreements)) if disagreements else None,
        "rollout_npz": str(rollout_path), "failure_type": category,
        "phase_boundaries": compact_phase,
    }


def _run_dir(task: str, method: str) -> Path:
    if task == "square" and method == "graph":
        return ROOT / "outputs/robomimic/square_mh/v20g/runs/QC_graph/seed0/qc/v20g-square-qc-graph-v1-s0/square-mh-low_dim/sd00020261117_002805"
    if task == "square" and method == "td":
        return ROOT / "outputs/robomimic/square_mh/v20g/runs/QC_td/seed0/qc/v20g-square-qc-td-s0/square-mh-low_dim/sd00020261116_213202"
    if task == "can" and method == "graph":
        return ROOT / "outputs/robomimic/can_mh/v20f/runs/QC_graph/seed0/qc/v20f-can-qc-graph-s0/can-mh-low_dim/sd00020261116_150830"
    if task == "can" and method == "td":
        return ROOT / "outputs/robomimic/can_mh/v20f/runs/QC_td/seed0/qc/v20f-can-qc-td-s0/can-mh-low_dim/sd00020261116_125641"
    raise ValueError("unknown task/method")


def run_eval(task: str, method: str, step: int, ns: list[int], aggregation: str,
             episodes: int, out: Path, record_rollouts: bool, watch) -> dict:
    run_dir = _run_dir(task, method)
    checkpoint = run_dir / f"params_{step}.pkl"
    flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    config["critic_mode"] = "graph" if method == "graph" else "td"
    if aggregation == "min" and method == "td":
        config["q_agg"] = "min"
    if config.get("actor_type") != "best-of-n" or not config.get("action_chunking"):
        raise ValueError("checkpoint is not an action-chunked best-of-N actor")
    if int(config.get("actor_num_samples", 0)) != MAX_CANDIDATES:
        raise ValueError("checkpoint actor was not configured for 32 candidate proposals")
    env, eval_env, train_dataset, _ = make_env_and_datasets(flags["env_name"])
    example = train_dataset.sample(())
    agent = agents[config["agent_name"]].create(
        0, example["observations"], example["actions"], config,
    )
    agent = restore_agent_with_file(agent, checkpoint)
    action_dim = int(example["actions"].shape[-1])
    target_path = ROOT / "outputs/robomimic" / f"{task}_mh/v20i/data_analysis.json"
    target_xyz = np.asarray(json.loads(target_path.read_text())["target_reference"]["center_xyz"], dtype=np.float64)
    by_n = {}
    for n in ns:
        rows = []
        diagnostics_ranges, diagnostics_disagreement = [], []
        for episode in range(episodes):
            rollout_path = (out.parent.parent / "rollouts" / f"{method}_{aggregation}_step_{step}" /
                            f"N{n:02d}" / f"seed_{episode:02d}.npz") if record_rollouts else None
            if rollout_path is None:
                row = _run_episode_simple(agent, eval_env, episode, n, action_dim,
                                          int(flags["horizon_length"]))
            else:
                row = _run_episode_recording(agent, eval_env, episode=episode, n=n,
                                             action_dim=action_dim,
                                             horizon=int(flags["horizon_length"]),
                                             rollout_path=rollout_path, target_xyz=target_xyz,
                                             failure_enabled=True)
            row["n"] = n
            rows.append(row)
            diagnostics_ranges.append(row["qhat_range_mean"])
            diagnostics_disagreement.append(row["ensemble_disagreement_mean"])
            print(f"{task} {method}/{aggregation} step={step} N={n} seed={episode:02d} "
                  f"success={int(row['success'])} length={row['length']}", flush=True)
            if episode % 5 == 0:
                watch.set_counts(state_count=episode + 1, queue_size=0)
                watch.check()
        success_lengths = [r["length"] for r in rows if r["success"]]
        by_n[str(n)] = {
            "episodes": len(rows), "successes": int(sum(r["success"] for r in rows)),
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "success_episode_length_p50": float(np.median(success_lengths)) if success_lengths else None,
            "episode_results": rows,
            "diagnostics_episode_mean_mean": float(np.mean(diagnostics_ranges)),
            "diagnostics_episode_mean_p50": float(np.median(diagnostics_ranges)),
            "disagreement_episode_mean_mean": float(np.mean(diagnostics_disagreement)),
            "disagreement_episode_mean_p50": float(np.median(diagnostics_disagreement)),
            "pooled_decision_count": int(sum(r["decision_count"] for r in rows)),
            "failure_type_counts": ({label: sum(r.get("failure_type") == label for r in rows if not r["success"])
                                     for label in ("failed_to_grasp", "dropped_after_lift", "never_within_5cm",
                                                   "insertion_timeout", "other")}
                                    if record_rollouts else None),
        }
    result = {
        "schema_version": "robomimic_v20i_nsweep_v1", "task": task, "method": method,
        "checkpoint_step": step, "checkpoint": str(checkpoint), "aggregation": aggregation,
        "reset_seeds": list(range(episodes)), "candidate_counts": ns,
        "candidate_sampling": "deterministic 32-noise proposal batch, prefix per N; key folds in reset seed and decision index",
        "score_rule": ("argmax(-max(softplus(Q heads)))" if method == "graph" else f"argmax({aggregation}(Q heads))"),
        "target_center_xyz": target_xyz.tolist(), "by_n": by_n,
    }
    if task == "square" and method == "graph" and aggregation in {"checkpoint", "mean"} and 1 in ns and 32 in ns and record_rollouts:
        graph_rows = [row for item in by_n.values() for row in item["episode_results"]]
        result["paired_N1_success_N32_failure_first_phase_divergence"] = _paired_divergence(graph_rows)
    if task == "square" and method == "graph" and aggregation in {"checkpoint", "mean"} and record_rollouts:
        result["failure_type_counts_by_n"] = {n: by_n[str(n)]["failure_type_counts"] for n in ns}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    _close_env(env)
    _close_env(eval_env)
    del agent, env, eval_env, train_dataset, example
    gc.collect()
    jax.clear_caches()
    return result


def _run_episode_simple(agent, env, episode: int, n: int, action_dim: int, horizon: int) -> dict:
    observation, info = env.reset(options={"seed": episode})
    queue: list[np.ndarray] = []
    ranges, disagreements = [], []
    length, decision_idx = 0, 0
    done = False
    while not done:
        if not queue:
            chunks, scores, qs = _candidate_batch(agent, observation, episode, decision_idx,
                                                   action_dim * horizon, n)
            selected = int(np.argmax(scores))
            heads = qs[:, selected]
            ranges.append(float(np.max(scores) - np.min(scores)))
            disagreements.append(float(abs(heads[0] - heads[1])) if len(heads) >= 2 else 0.0)
            queue = [np.asarray(a, dtype=np.float32) for a in chunks[selected].reshape(horizon, action_dim)]
            decision_idx += 1
        observation, reward, terminated, truncated, info = env.step(np.clip(queue.pop(0), -1.0, 1.0))
        done = bool(terminated or truncated)
        length += 1
    success = bool(info.get("success", 0))
    return {"episode": episode, "reset_seed": episode, "success": success, "length": length,
            "decision_count": len(ranges), "qhat_range_mean": float(np.mean(ranges)) if ranges else None,
            "qhat_range_p50": float(np.median(ranges)) if ranges else None,
            "ensemble_disagreement_mean": float(np.mean(disagreements)) if disagreements else None,
            "ensemble_disagreement_p50": float(np.median(disagreements)) if disagreements else None}


def _paired_divergence(graph_rows: list[dict]) -> list[dict]:
    by_n = {1: {r["reset_seed"]: r for r in graph_rows if r.get("n") == 1},
            32: {r["reset_seed"]: r for r in graph_rows if r.get("n") == 32}}
    results = []
    for seed, low in by_n[1].items():
        high = by_n[32].get(seed)
        if high is None or not low["success"] or high["success"]:
            continue
        with np.load(low["rollout_npz"]) as a, np.load(high["rollout_npz"]) as b:
            obs_a = np.concatenate((a["initial_observation"][None], a["next_observations"]), axis=0)
            obs_b = np.concatenate((b["initial_observation"][None], b["next_observations"]), axis=0)
        center = np.asarray(json.loads((ROOT / "outputs/robomimic/square_mh/v20i/data_analysis.json").read_text())["target_reference"]["center_xyz"])
        phase_a, info_a = _phase_trace(obs_a, center)
        phase_b, info_b = _phase_trace(obs_b, center)
        common = min(len(phase_a), len(phase_b))
        diff = next((i for i in range(common) if phase_a[i] != phase_b[i]), None)
        results.append({"reset_seed": seed, "first_divergence_step": diff,
                        "N1_phase": phase_a[diff] if diff is not None else None,
                        "N32_phase": phase_b[diff] if diff is not None else None,
                        "N1_boundaries": {k: info_a[k] for k in ("close", "lift", "insertion")},
                        "N32_boundaries": {k: info_b[k] for k in ("close", "lift", "insertion")}})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("square", "can"))
    parser.add_argument("--method", required=True, choices=("td", "graph"))
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--ns", required=True, type=int, nargs="+")
    parser.add_argument("--aggregation", choices=("checkpoint", "mean", "min"), default="checkpoint")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--record-rollouts", action="store_true")
    parser.add_argument("--memory-cap-bytes", type=int, default=int(os.environ.get("V20I_MEMORY_CAP_BYTES", "0")))
    parser.add_argument("--abort-json", type=Path,
                        default=Path(os.environ.get("V20I_ABORT_JSON", "outputs/robomimic/v20i_memory_abort.json")))
    args = parser.parse_args()
    if any(n not in {1, 4, 8, 32} for n in args.ns):
        raise ValueError("N must be from {1,4,8,32}")
    if args.aggregation == "min" and args.method != "td":
        raise ValueError("min aggregation override is only for TD")
    if args.aggregation == "checkpoint" and args.method == "td":
        aggregation = "mean"
    else:
        aggregation = args.aggregation
    from experiments.v19_memory import RSSWatch
    with RSSWatch(f"v20i-{args.task}-{args.method}-{aggregation}-{args.step}",
                  args.memory_cap_bytes, args.abort_json) as watch:
        result = run_eval(args.task, args.method, args.step, args.ns, aggregation,
                          args.episodes, args.output.resolve(), args.record_rollouts, watch)
    print(json.dumps({"task": args.task, "method": args.method, "step": args.step,
                      "aggregation": aggregation,
                      "by_n": {k: {"success_rate": v["success_rate"],
                                  "success_episode_length_p50": v["success_episode_length_p50"],
                                  "diagnostics_episode_mean_p50": v["diagnostics_episode_mean_p50"],
                                  "disagreement_episode_mean_p50": v["disagreement_episode_mean_p50"]}
                               for k, v in result["by_n"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
