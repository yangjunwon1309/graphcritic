#!/usr/bin/env python3
"""Checkpoint-only Square DQC critic diagnostics for v2.0q."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
for item in (str(DQC), str(ROOT)):
    if item not in sys.path:
        sys.path.insert(0, item)

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ml_collections import ConfigDict
from scipy.stats import kendalltau, rankdata, spearmanr

from agents import agents
from graphcritic.envs.robomimic import load_robomimic_mh
from utils.datasets import CSingleDataset, Dataset
from utils.flax_utils import restore_agent
from utils.robomimic import attach_bc_weights, attach_graph_targets, load_robomimic_fields, make_robomimic_env


OUT = ROOT / "outputs/robomimic/square_mh/v20q"
GAMMA = 0.995
HORIZON = 5
ACTION_DIM = 7
AC_ACTION_DIM = HORIZON * ACTION_DIM
BATCH_SIZE = 512
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
BUCKETS = ((0, 25), (25, 50), (50, 100), (100, 200), (200, None))

RUNS = {
    "td": ROOT / "outputs/robomimic/square_mh/v20o/runs/DQC_td/seed0/dqc/v20o-square-dqc-td-s0/sd00020261119_220931",
    "g0": ROOT / "outputs/robomimic/square_mh/v20p/runs/P1/dqc/v20p-square-p1-g0-bc-s0/sd00020261120_142145",
    "graph": ROOT / "outputs/robomimic/square_mh/v20p/runs/P2/dqc/v20p-square-p2-graph-no-awr-s0/sd00020261120_151928",
    "graph_awr": ROOT / "outputs/robomimic/square_mh/v20o/runs/DQC_graph/seed0/dqc/v20o-square-dqc-graph-s0/sd00020261119_225935",
}
TARGETS = {
    "g0": ROOT / "outputs/robomimic/square_mh/v20p/g0/graph_targets.npz",
    "graph": ROOT / "outputs/robomimic/square_mh/v20o/dqc/graph_targets.npz",
    "graph_awr": ROOT / "outputs/robomimic/square_mh/v20o/dqc/graph_targets.npz",
}
WEIGHTS = ROOT / "outputs/robomimic/square_mh/v20l/weights/graph_adv.npy"
# D1 compares predictions with the all-demo C_graph. The training target's
# exponent check separately uses the held-out-excluded graph that generated it.
GRAPH_COSTS = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1/d1_full_graph_arrays.npz"
GRAPH_TRAIN_COSTS = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1/graph_arrays.npz"
G0_COSTS = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1/g0_arrays.npz"
GRAPH_TARGET_SOURCE = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1/targets.npz"
G0_TARGET_SOURCE = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1/g0_targets.npz"
G1_REPORT = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1/g1.json"
R0_DIR = OUT / "r0"


def _sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _close_env(env) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()
        return
    close = getattr(getattr(env, "env", None), "close", None)
    if callable(close):
        close()


def _data_and_masks():
    data = load_robomimic_mh("square")
    with np.load(GRAPH_COSTS, allow_pickle=False) as archive:
        c_graph = np.asarray(archive["cost_steps"], dtype=np.float32)
    with np.load(G0_COSTS, allow_pickle=False) as archive:
        c0 = np.asarray(archive["cost_steps"], dtype=np.float32)
    with np.load(TARGETS["graph"], allow_pickle=False) as graph_target:
        valid = np.asarray(graph_target["valid"], dtype=bool)
        loss_mask = np.asarray(graph_target["loss_mask"], dtype=bool)
    with np.load(TARGETS["g0"], allow_pickle=False) as g0_target:
        if not np.array_equal(valid, g0_target["valid"]):
            raise ValueError("G0 and graph valid masks differ")
        if not np.array_equal(loss_mask, g0_target["loss_mask"]):
            raise ValueError("G0 and graph loss masks differ")
    n = len(data.observations)
    if any(a.shape != (n,) for a in (c_graph, c0, valid, loss_mask)):
        raise ValueError("C arrays and target masks must match QC transition rows")
    if np.any(loss_mask & ~valid):
        raise ValueError("loss mask must be a subset of valid target rows")
    heldout_demo_ids = sorted({int(ep["demo_id"]) for ep in json.loads(G1_REPORT.read_text())["episodes"]})
    heldout_rows = np.isin(data.source_demo, heldout_demo_ids)
    if np.any((valid & ~loss_mask) != (valid & heldout_rows)):
        raise ValueError("graph loss-mask exclusions do not match the held-out better demonstrations")
    return data, c0, c_graph, valid, loss_mask, heldout_demo_ids, heldout_rows


def _base_fields(data):
    return {
        "observations": np.asarray(data.observations, dtype=np.float32),
        "next_observations": np.asarray(data.next_observations, dtype=np.float32),
        "actions": np.asarray(data.actions, dtype=np.float32),
        "rewards": np.asarray(data.rewards, dtype=np.float32),
        "terminals": np.asarray(data.terminals, dtype=np.float32),
        "masks": (np.asarray(data.rewards) <= 0.0).astype(np.float32),
        "valids": np.ones(len(data.observations), dtype=np.float32),
    }


def _agent_for(method: str, step: int, base_fields: dict | None = None):
    run_dir = RUNS[method]
    flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
    if not (run_dir / f"params_{step}.pkl").is_file():
        raise FileNotFoundError(run_dir / f"params_{step}.pkl")
    fields, data = load_robomimic_fields("square") if base_fields is None else (dict(base_fields), None)
    dataset_id = "robomimic:square-mh-low_dim:da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d"
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    if config["critic_mode"] == "graph":
        attach_graph_targets(fields, TARGETS[method], dataset_id,
                             horizon=int(config["backup_horizon"]), gamma=float(config["discount"]))
    if method == "graph_awr":
        attach_bc_weights(fields, WEIGHTS, dataset_id)
    fields["actions"] = np.clip(fields["actions"], -1.0 + 1e-5, 1.0 - 1e-5).astype(np.float32, copy=False)
    dataset = Dataset.create(**fields)
    view = CSingleDataset(dataset, config)
    example = view.sample(1, idxs=np.asarray([int(view.dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(int(flags.get("seed", 0)), example, config)
    agent = restore_agent(agent, str(run_dir), int(step))
    return agent, view, data, flags


def _critic_functions(agent):
    critic = agent.network.select("action_critic")

    @jax.jit
    def forward(observations, actions):
        logits = critic(observations, goals=None, actions=actions)
        if logits.ndim == 3 and logits.shape[-1] == 1:
            logits = logits[..., 0]
        q = jnp.mean(jax.nn.sigmoid(logits), axis=0)
        # DQC's best-of-N evaluator selects with the mean raw logit when q_agg='mean'.
        selection_score = jnp.mean(logits, axis=0)
        return q, selection_score, logits

    return forward


def _predict(forward, observations: np.ndarray, actions: np.ndarray, batch_size: int = BATCH_SIZE):
    observations = np.asarray(observations, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if observations.ndim != 2 or actions.ndim != 2 or len(observations) != len(actions):
        raise ValueError("critic observations/actions must be aligned matrices")
    q_parts, selection_parts, disagreement_parts = [], [], []
    for start in range(0, len(observations), batch_size):
        end = min(start + batch_size, len(observations))
        q, selected, logits = forward(jnp.asarray(observations[start:end]), jnp.asarray(actions[start:end]))
        logits_np = np.asarray(jax.device_get(logits), dtype=np.float32)
        q_parts.append(np.asarray(jax.device_get(q), dtype=np.float32).reshape(-1))
        selection_parts.append(np.asarray(jax.device_get(selected), dtype=np.float32).reshape(-1))
        disagreement_parts.append(np.abs(logits_np[0] - logits_np[1]).reshape(-1))
    return np.concatenate(q_parts), np.concatenate(selection_parts), np.concatenate(disagreement_parts)


def _t_hat(q: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(q, dtype=np.float64), 1e-6, 1.0 - 1e-6)) / np.log(GAMMA)


def _action_chunks(actions: np.ndarray, rows: np.ndarray) -> np.ndarray:
    offsets = np.arange(HORIZON, dtype=np.int64)
    return np.asarray(actions[np.asarray(rows)[:, None] + offsets[None, :]], dtype=np.float32).reshape(len(rows), AC_ACTION_DIM)


def _bucket_mask(values: np.ndarray, low: int, high: int | None):
    if high is None:
        return values >= low
    return (values >= low) & (values < high)


def _spearman_or_none(x, y):
    if len(x) < 2 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    value = float(spearmanr(x, y).statistic)
    return value if np.isfinite(value) else None


def _rank_auc(scores: np.ndarray, labels: np.ndarray):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(scores, method="average")
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _actor_chunks(agent, observations: np.ndarray, *, noise_seed: int = 0, candidates: int = 4,
                  row_ids: np.ndarray | None = None):
    observations = np.asarray(observations, dtype=np.float32)
    if row_ids is None:
        noise = jax.random.normal(jax.random.PRNGKey(noise_seed), (len(observations), candidates, AC_ACTION_DIM))
    else:
        keys = jax.vmap(lambda row: jax.random.fold_in(jax.random.PRNGKey(noise_seed), row))(jnp.asarray(row_ids, dtype=jnp.uint32))
        noise = jax.vmap(lambda key: jax.random.normal(key, (candidates, AC_ACTION_DIM)))(keys)
    obs_batch = jnp.asarray(observations[:, None, :], dtype=jnp.float32)
    obs_batch = jnp.broadcast_to(obs_batch, (len(observations), candidates, observations.shape[-1]))
    flat_obs = obs_batch.reshape((-1, observations.shape[-1]))
    flat_noise = noise.reshape((-1, AC_ACTION_DIM))
    actions = jnp.clip(agent.compute_flow_actions(flat_obs, flat_noise), -1.0, 1.0)
    return np.asarray(jax.device_get(actions), dtype=np.float32).reshape(len(observations), candidates, AC_ACTION_DIM)


def _run_dir_n4_rate(method: str, step: int):
    run_dir = RUNS[method]
    with (run_dir / "eval.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    candidates = [r for r in rows if int(float(r["step"])) == int(step)]
    if not candidates:
        return None
    key = "evaluation-bfn4/square-mh-low_dim_success"
    if key not in candidates[0]:
        return None
    return float(candidates[0][key])


def stage_r0() -> dict:
    """Record one N=1 rollout of the P1 actor, saving each episode to disk."""
    data_fields, data = load_robomimic_fields("square")
    run_dir = RUNS["g0"]
    flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    attach_graph_targets(data_fields, TARGETS["g0"], data.dataset_id,
                         horizon=int(config["backup_horizon"]), gamma=float(config["discount"]))
    dataset = Dataset.create(**data_fields)
    view = CSingleDataset(dataset, config)
    example = view.sample(1, idxs=np.asarray([int(view.dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(0, example, config)
    agent = restore_agent(agent, str(run_dir), 300_000)
    env = make_robomimic_env("square", seed=0)
    R0_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    model_xml_path = R0_DIR / "sim_model.xml"
    try:
        for episode_idx in range(50):
            observation, _ = env.reset(options={"seed": episode_idx})
            frame = 0
            decision = 0
            done = False
            info = {}
            observations, chunks, frames, states, executed_counts = [], [], [], [], []
            episode_meta = ""
            while not done:
                observations.append(np.asarray(observation, dtype=np.float32).copy())
                frames.append(frame)
                state_info = env.env.get_state()
                states.append(np.asarray(state_info["states"], dtype=np.float64).copy())
                if not model_xml_path.exists():
                    model_xml_path.write_text(str(state_info.get("model", "")), encoding="utf-8")
                episode_meta = str(state_info.get("ep_meta", ""))
                key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), episode_idx), decision)
                noise = jax.random.normal(key, (32, AC_ACTION_DIM))[:1]
                obs_batch = jnp.asarray(observation[None], dtype=jnp.float32)
                action_chunk = np.asarray(jax.device_get(agent.compute_flow_actions(obs_batch, noise)[0]), dtype=np.float32)
                action_chunk = np.clip(action_chunk, -1.0, 1.0).reshape(HORIZON, ACTION_DIM)
                chunks.append(action_chunk.reshape(-1).copy())
                used = 0
                for action in action_chunk:
                    observation, _, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
                    frame += 1
                    used += 1
                    done = bool(terminated or truncated)
                    if done:
                        break
                executed_counts.append(used)
                decision += 1
            success = bool(info.get("success", 0))
            success_frame = frame if success else -1
            ep_path = R0_DIR / f"episode_{episode_idx:02d}.npz"
            np.savez_compressed(
                ep_path,
                observations=np.asarray(observations, dtype=np.float32),
                action_chunks=np.asarray(chunks, dtype=np.float32),
                frames=np.asarray(frames, dtype=np.int32),
                sim_states=np.stack(states).astype(np.float64),
                executed_action_counts=np.asarray(executed_counts, dtype=np.int8),
                success=np.asarray(success, dtype=np.bool_),
                success_frame=np.asarray(success_frame, dtype=np.int32),
                length=np.asarray(frame, dtype=np.int32),
                episode_meta=np.asarray(episode_meta),
                sim_model_xml=np.asarray(str(state_info.get("model", ""))),
            )
            row = {"episode": episode_idx, "reset_seed": episode_idx, "success": success,
                   "success_frame": success_frame, "length": frame, "decisions": decision,
                   "rollout_npz": str(ep_path.relative_to(ROOT))}
            rows.append(row)
            print(f"R0 seed={episode_idx:02d} success={int(success)} length={frame} decisions={decision}", flush=True)
        successful_lengths = [row["length"] for row in rows if row["success"]]
        result = {
            "schema_version": "robomimic_v20q_r0_v1", "actor_run": str(run_dir.relative_to(ROOT)),
            "checkpoint_step": 300000, "n": 1, "episodes": len(rows),
            "successes": int(sum(row["success"] for row in rows)),
            "success_rate": float(np.mean([row["success"] for row in rows])),
            "success_episode_length_p50": float(np.median(successful_lengths)) if successful_lengths else None,
            "reset_seeds": list(range(50)), "episode_results": rows,
            "sim_state_definition": "Robomimic EnvRobosuite.get_state()['states'] at every 5-step decision boundary; model XML stored once and ep_meta stored per episode",
            "sim_model_xml": str(model_xml_path.relative_to(ROOT)),
        }
        _write_json(R0_DIR / "summary.json", result)
        return result
    finally:
        _close_env(env)
        del agent, view, dataset
        gc.collect()


def _score_r0(forward, watch=None):
    summary_path = R0_DIR / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    q_rows, y_rows, success_labels = [], [], []
    successful_bucket_values = {f"{lo}_{hi if hi is not None else 'inf'}": {"cpi": [], "t_hat": [], "episode": []} for lo, hi in BUCKETS}
    episode_rhos = []
    for episode in summary["episode_results"]:
        with np.load(ROOT / episode["rollout_npz"], allow_pickle=False) as archive:
            obs = np.asarray(archive["observations"], dtype=np.float32)
            actions = np.asarray(archive["action_chunks"], dtype=np.float32)
            frames = np.asarray(archive["frames"], dtype=np.int32)
            success = bool(archive["success"])
            success_frame = int(archive["success_frame"])
        q, _, _ = _predict(forward, obs, actions)
        t_hat = _t_hat(q)
        q_rows.extend(q.tolist())
        success_labels.extend([success] * len(q))
        if success:
            cpi = (success_frame - frames).astype(np.float64)
            y_rows.extend(cpi.tolist())
            for lo, hi in BUCKETS:
                mask = _bucket_mask(cpi, lo, hi)
                key = f"{lo}_{hi if hi is not None else 'inf'}"
                successful_bucket_values[key]["cpi"].extend(cpi[mask].tolist())
                successful_bucket_values[key]["t_hat"].extend(t_hat[mask].tolist())
                successful_bucket_values[key]["episode"].extend([int(episode["episode"])] * int(mask.sum()))
            rho = _spearman_or_none(t_hat, cpi)
            if rho is not None:
                episode_rhos.append(rho)
        if watch is not None:
            watch.set_counts(state_count=int(episode["episode"]) + 1, queue_size=0)
            watch.check()
        del obs, actions, q, t_hat
        gc.collect()
    q_rows = np.asarray(q_rows, dtype=np.float64)
    success_labels = np.asarray(success_labels, dtype=bool)
    rows = []
    for lo, hi in BUCKETS:
        key = f"{lo}_{hi if hi is not None else 'inf'}"
        bucket = successful_bucket_values[key]
        cpi = np.asarray(bucket["cpi"], dtype=np.float64)
        t_hat = np.asarray(bucket["t_hat"], dtype=np.float64)
        rows.append({
            "cpi_bin": f"[{lo},{hi})" if hi is not None else f"[{lo},inf)",
            "n_decisions": int(len(cpi)),
            "mean_cpi": float(np.mean(cpi)) if len(cpi) else None,
            "mean_t_hat_minus_cpi": float(np.mean(t_hat - cpi)) if len(cpi) else None,
            "mae": float(np.mean(np.abs(t_hat - cpi))) if len(cpi) else None,
            "t_hat_p25_p50_p75": [float(x) for x in np.quantile(t_hat, [0.25, 0.5, 0.75])] if len(t_hat) else None,
        })
    pooled_spearman = _spearman_or_none(np.asarray(y_rows), _t_hat(np.asarray(q_rows)[success_labels]))
    return {
        "cpi_bins_success_decisions": rows,
        "pooled_success_decision_spearman_t_hat_vs_c_pi": pooled_spearman,
        "episode_spearman_p10_p50_p90": [float(x) for x in np.quantile(episode_rhos, [0.1, 0.5, 0.9])] if episode_rhos else None,
        "q_auroc_eventual_episode_success": _rank_auc(q_rows, success_labels),
        "decision_count": int(len(q_rows)), "successful_decision_count": int(np.count_nonzero(success_labels)),
    }


def _d1_data(agent, data, c0, c_graph, valid, loss_mask, heldout_rows):
    rows = np.flatnonzero(valid)
    actions = np.clip(data.actions, -1 + 1e-5, 1 - 1e-5).astype(np.float32)
    chunks = _action_chunks(actions, rows)
    q, _, _ = _predict(_critic_functions(agent), data.observations[rows], chunks)
    t_hat = _t_hat(q)
    c0_rows = np.asarray(c0[rows], dtype=np.float64)
    cg_rows = np.asarray(c_graph[rows], dtype=np.float64)
    if not np.all(np.isfinite(c0_rows)) or not np.all(np.isfinite(cg_rows)):
        raise ValueError("D1 valid data nodes require finite C0 and C_graph")
    train_mask = np.asarray(loss_mask[rows], dtype=bool)
    held_mask = np.asarray(heldout_rows[rows], dtype=bool)
    tables = []
    for split, split_mask in (("training_rows", train_mask), ("heldout_better_rows", held_mask)):
        for lo, hi in BUCKETS:
            mask = split_mask & _bucket_mask(c0_rows, lo, hi)
            n = int(mask.sum())
            tables.append({
                "split": split, "c0_bin": f"[{lo},{hi})" if hi is not None else f"[{lo},inf)", "n": n,
                "mean_t_hat_minus_c0": float(np.mean(t_hat[mask] - c0_rows[mask])) if n else None,
                "mean_t_hat_minus_c_graph": float(np.mean(t_hat[mask] - cg_rows[mask])) if n else None,
                "mae_t_hat_c0": float(np.mean(np.abs(t_hat[mask] - c0_rows[mask]))) if n else None,
                "mae_t_hat_c_graph": float(np.mean(np.abs(t_hat[mask] - cg_rows[mask]))) if n else None,
            })
    per_demo = {"training_rows": [], "heldout_better_rows": []}
    source_demo = data.source_demo[rows]
    frame = rows - data.demo_offsets[source_demo]
    for demo_id in range(len(data.demo_names)):
        for split, split_mask in (("training_rows", train_mask), ("heldout_better_rows", held_mask)):
            mask = (source_demo == demo_id) & split_mask
            rho = _spearman_or_none(frame[mask], t_hat[mask])
            if rho is not None:
                per_demo[split].append(rho)
    per_demo_summary = {
        split: {"n_demos": len(vals), "rho_p10_p50_p90": [float(x) for x in np.quantile(vals, [0.1, 0.5, 0.9])] if vals else None}
        for split, vals in per_demo.items()
    }
    del chunks, actions, q, t_hat
    return {"by_c0_bin": tables, "per_demo_spearman_t_hat_vs_frame": per_demo_summary,
            "valid_rows": int(len(rows)), "training_loss_mask_rows": int(train_mask.sum()),
            "heldout_valid_rows": int(held_mask.sum())}


def _training_protocol(data, valid, loss_mask, heldout_rows, c_graph):
    td_rows = []
    for lo_raw, length_raw in zip(data.demo_offsets[:-1], data.demo_lengths):
        lo, length = int(lo_raw), int(length_raw)
        # CSingleDataset's TD branch uses arange(current, terminal+1-horizon).
        td_rows.extend(range(lo, lo + length - HORIZON))
    td_rows = np.asarray(td_rows, dtype=np.int64)
    success_offsets, terminal_offsets = [], []
    for row in td_rows:
        reward_window = data.rewards[row:row + HORIZON]
        terminal_window = data.terminals[row:row + HORIZON]
        hit = np.flatnonzero(reward_window > 0.0)
        success_offsets.append(int(hit[0] + 1) if len(hit) else None)
        terminal_offsets.append(bool(np.any(terminal_window)))
    with np.load(TARGETS["graph"], allow_pickle=False) as archive:
        graph_y = np.asarray(archive["y"], dtype=np.float32)
        graph_loss_mask = np.asarray(archive["loss_mask"], dtype=bool)
    with np.load(GRAPH_TARGET_SOURCE, allow_pickle=False) as archive:
        graph_source = np.asarray(archive["source"], dtype=np.uint8)
    with np.load(GRAPH_TRAIN_COSTS, allow_pickle=False) as archive:
        c_graph_train = np.asarray(archive["cost_steps"], dtype=np.float32)
    # Excluded better-demo rows carry a neutral sidecar value and are not
    # graph-critic supervision rows; compare the direct label only where its
    # loss mask is active.
    target_rows = np.flatnonzero(valid & graph_loss_mask & (graph_source == 1))
    endpoint_rows = target_rows + HORIZON
    finite_end = endpoint_rows < len(c_graph)
    target_rows = target_rows[finite_end]
    endpoint_rows = endpoint_rows[finite_end]
    positive = graph_y[target_rows] > 0.0
    exponents = np.log(np.clip(graph_y[target_rows][positive], 1e-30, 1.0)) / np.log(GAMMA)
    expected = HORIZON + np.asarray(c_graph_train[endpoint_rows][positive], dtype=np.float64)
    delta = exponents - expected
    success_rows = np.flatnonzero(valid & graph_loss_mask & (graph_source == 0))
    success_offsets_by_row = {}
    for row in success_rows:
        hits = np.flatnonzero(data.rewards[row:row + HORIZON] > 0.0)
        if len(hits):
            success_offsets_by_row[int(row)] = int(hits[0] + 1)
    success_rows = np.asarray(sorted(success_offsets_by_row), dtype=np.int64)
    success_exponents = np.log(np.clip(graph_y[success_rows], 1e-30, 1.0)) / np.log(GAMMA)
    success_expected = np.asarray([success_offsets_by_row[int(row)] for row in success_rows], dtype=np.float64)
    success_delta = success_exponents - success_expected
    heldout_td = np.isin(td_rows, np.flatnonzero(heldout_rows))
    return {
        "td_action_critic_target_formula": "q_target = r_H + gamma^H * mask_H * V(s_next); q is trained by expectile BCE against this bootstrapped value. For a success in the next H actions, r_H=gamma^k with k=first success offset (1..H), and mask_H=0; a terminal without success has r_H=0, mask_H=0; otherwise r_H=0, mask_H=1, H=5.",
        "td_dqcdataset_valid_rows": int(len(td_rows)),
        "td_eligible_rows_with_success_in_next_5_actions": int(sum(x is not None for x in success_offsets)),
        "td_success_backup_offset_k_counts": {str(k): int(sum(x == k for x in success_offsets)) for k in range(1, HORIZON + 1)},
        "td_eligible_rows_with_terminal_in_next_5_actions": int(sum(terminal_offsets)),
        "td_rows_from_heldout_better_demos_including_actor_bc": int(np.count_nonzero(heldout_td)),
        "graph_g0_critic_loss_mask_rows_excluded_as_heldout": int(np.count_nonzero(valid & ~loss_mask & heldout_rows)),
        "graph_g0_actor_bc_rows_still_used": int(np.count_nonzero(valid & heldout_rows)),
        "graph_direct_label_exponent_definition": "non-success graph source rows: y=gamma^(h+C_graph(s')); immediate-success rows: y=gamma^k, k is first success offset 1..h",
        "graph_potential_source_loss_rows": int(len(target_rows)),
        "graph_exponent_vs_h_plus_C_endpoint_max_abs_frames": float(np.max(np.abs(delta))) if len(delta) else None,
        "graph_immediate_success_loss_rows": int(len(success_rows)),
        "graph_exponent_vs_success_offset_max_abs_frames": float(np.max(np.abs(success_delta))) if len(success_delta) else None,
        "td_vs_graph_horizon_relation": "On a nonterminal TD bootstrap, an exact V(s')=gamma^R gives exponent H+R; graph uses h+C_graph(s') with H=h=5, so the structural offset is 0 frames and remaining difference is V calibration error. A within-window terminal success uses k frames directly; k is recorded above.",
    }


def stage_d1(watch=None) -> dict:
    data, c0, c_graph, valid, loss_mask, heldout_ids, heldout_rows = _data_and_masks()
    base_fields = _base_fields(data)
    result = {"schema_version": "robomimic_v20q_d1_v1", "gamma": GAMMA, "h": HORIZON,
              "heldout_better_demo_ids": heldout_ids, "heldout_better_demo_names": [data.demo_names[i] for i in heldout_ids],
              "training_protocol": _training_protocol(data, valid, loss_mask, heldout_rows, c_graph), "critics": {}}
    plot_payload = {}
    r0 = json.loads((R0_DIR / "summary.json").read_text(encoding="utf-8"))
    for method in RUNS:
        agent, _, _, _ = _agent_for(method, 300_000, base_fields)
        forward = _critic_functions(agent)
        data_result = _d1_data(agent, data, c0, c_graph, valid, loss_mask, heldout_rows)
        rollout_result = _score_r0(forward, watch)
        result["critics"][method] = {"data": data_result, "r0": rollout_result}
        plot_payload[method] = rollout_result["cpi_bins_success_decisions"]
        print(f"D1 critic={method} data_rows={data_result['valid_rows']} R0_decisions={rollout_result['decision_count']}", flush=True)
        del agent, forward
        gc.collect()
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    any_x = []
    for method, rows in plot_payload.items():
        xs, med, low, high = [], [], [], []
        for row in rows:
            if row["n_decisions"] and row["mean_cpi"] is not None:
                # The per-bin center is the pooled median realized remaining time.
                key = row["cpi_bin"]
                lohi = key.strip("[]").replace("inf)", "inf").replace(")", "").split(",")
                lo = float(lohi[0]); hi = float("inf") if lohi[1] == "inf" else float(lohi[1])
                all_cpi = []
                for ep in r0["episode_results"]:
                    if not ep["success"]:
                        continue
                    with np.load(ROOT / ep["rollout_npz"], allow_pickle=False) as archive:
                        frames = np.asarray(archive["frames"], dtype=np.int32)
                        sf = int(archive["success_frame"])
                    vals = (sf - frames).astype(np.float64)
                    all_cpi.extend(vals[(vals >= lo) & (vals < hi)].tolist())
                if not all_cpi:
                    continue
                xs.append(float(np.median(all_cpi)))
                low.append(row["t_hat_p25_p50_p75"][0]); med.append(row["t_hat_p25_p50_p75"][1]); high.append(row["t_hat_p25_p50_p75"][2])
        if xs:
            order = np.argsort(xs)
            xs_arr = np.asarray(xs)[order]
            med_arr = np.asarray(med)[order]
            ax.errorbar(xs_arr, med_arr, yerr=[med_arr - np.asarray(low)[order], np.asarray(high)[order] - med_arr], marker="o", capsize=3, label=method)
            any_x.extend(xs_arr.tolist())
    if any_x:
        upper = max(250.0, max(any_x))
        ax.plot([0, upper], [0, upper], "k--", linewidth=1, label="y=x")
    ax.set_xlabel("Realized remaining frames cπ (bin median)")
    ax.set_ylabel("Predicted remaining frames T̂ (median; IQR)")
    ax.set_title("Square R0 critic horizon calibration by realized remaining time")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plot_path = OUT / "d1b_remaining_horizon.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    result["plot"] = str(plot_path.relative_to(ROOT))
    _write_json(OUT / "d1.json", result)
    return result


def _early_close_rows(data, valid, close_sign: int):
    # Matches v2.0j: close_sign * action[6] > 0, onset after a non-close command.
    output = {}
    for demo_id, (lo_raw, length_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_lengths)):
        lo, length = int(lo_raw), int(length_raw)
        local = np.asarray(data.actions[lo:lo + length, 6])
        closing = close_sign * local > 0
        starts = np.flatnonzero(closing & ~np.r_[False, closing[:-1]])
        if not len(starts):
            continue
        close = int(starts[0])
        for k in (1, 2, 3):
            local_row = close - k * HORIZON
            row = lo + local_row
            if local_row >= 0 and row < len(valid) and bool(valid[row]):
                output[row] = {"demo_id": demo_id, "chunks_before_close": k}
    return output


def stage_d2() -> dict:
    data, _, _, valid, loss_mask, heldout_ids, _ = _data_and_masks()
    rows_all = np.flatnonzero(valid & loss_mask)
    if len(rows_all) < 2000:
        raise ValueError(f"only {len(rows_all)} training rows available for D2")
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(rows_all, size=2000, replace=False).astype(np.int32))
    row_hash = _sha256_array(rows)
    observations = np.asarray(data.observations[rows], dtype=np.float32)
    actions = np.clip(data.actions, -1 + 1e-5, 1 - 1e-5).astype(np.float32)
    data_chunks = _action_chunks(actions, rows)
    v20j = json.loads((ROOT / "outputs/robomimic/square_mh/v20j/a2_out_of_distribution.json").read_text(encoding="utf-8"))
    close_sign = int(v20j["gripper_command_calibration"]["close_sign"])
    early = _early_close_rows(data, valid, close_sign)
    early_mask = np.asarray([int(row) in early for row in rows], dtype=bool)
    early_rows = rows[early_mask]
    early_chunks = data_chunks[early_mask].copy()
    if len(early_chunks):
        early_chunks.reshape(-1, HORIZON, ACTION_DIM)[:, :, 6] = float(close_sign)
    output = {"schema_version": "robomimic_v20q_d2_v1", "sample_seed": 0, "sample_rows": int(len(rows)),
              "sample_row_sha256": row_hash, "early_close_rows": int(len(early_rows)),
              "confirmed_close_sign_action6": close_sign,
              "early_close_definition": f"v2.0j onset row minus 1, 2, or 3 chunks; action[6]={close_sign} in all five transitions",
              "critics": {}}
    actor_agent, _, _, _ = _agent_for("g0", 300_000, _base_fields(data))
    shared_actor = _actor_chunks(actor_agent, observations, noise_seed=0, candidates=4, row_ids=rows)
    del actor_agent
    gc.collect()
    for method in RUNS:
        agent, _, _, _ = _agent_for(method, 300_000, _base_fields(data))
        forward = _critic_functions(agent)
        q_data, _, _ = _predict(forward, observations, data_chunks)
        t_data = _t_hat(q_data)
        candidate_set = {
            "BC_4_P1_actor": (np.repeat(observations, 4, axis=0), shared_actor.reshape(-1, AC_ACTION_DIM)),
        }
        for sigma in (0.05, 0.1, 0.2):
            noise = np.random.default_rng(int(round(sigma * 1000))).normal(0.0, sigma, size=data_chunks.shape).astype(np.float32)
            candidate_set[f"data_plus_noise_{sigma:.2f}"] = (observations, np.clip(data_chunks + noise, -1.0, 1.0))
        if len(early_rows):
            candidate_set["early_close"] = (observations[early_mask], early_chunks)
        rows_out = []
        for name, (obs_candidate, action_candidate) in candidate_set.items():
            q_candidate, _, _ = _predict(forward, obs_candidate, action_candidate)
            if name == "BC_4_P1_actor":
                q_candidate = q_candidate.reshape(len(rows), 4)
                t_candidate = _t_hat(q_candidate)
                base_q = q_data[:, None]
                base_t = t_data[:, None]
            elif name == "early_close":
                base_q = q_data[early_mask]
                base_t = t_data[early_mask]
                t_candidate = _t_hat(q_candidate)
            else:
                base_q = q_data
                base_t = t_data
                t_candidate = _t_hat(q_candidate)
            delta_t = t_candidate - base_t
            rows_out.append({
                "candidate": name, "comparisons": int(q_candidate.size),
                "rows": int(len(early_rows) if name == "early_close" else len(rows)),
                "q_greater_than_data_fraction": float(np.mean(q_candidate > base_q)),
                "mean_t_hat_candidate_minus_data": float(np.mean(delta_t)),
                "delta_t_p10_p50_p90": [float(x) for x in np.quantile(delta_t, [0.1, 0.5, 0.9])],
            })
        output["critics"][method] = rows_out
        print(f"D2 critic={method} rows={len(rows)} early_close={len(early_rows)}", flush=True)
        del agent, forward, candidate_set
        gc.collect()
    del shared_actor
    output["v20j_early_close_reference_q_greater_fraction"] = {
        "TD": [0.913, 0.940], "graph": [0.629, 0.649],
        "source": "v2.0j A3 at 250k: chunks 1–3 before data closing onset; ranges across offsets",
    }
    _write_json(OUT / "d2.json", output)
    return output


def stage_d3() -> dict:
    data, _, _, valid, loss_mask, _, _ = _data_and_masks()
    eligible = np.flatnonzero(valid & loss_mask)
    rows = np.sort(np.random.default_rng(0).choice(eligible, size=2000, replace=False).astype(np.int32))
    observations = np.asarray(data.observations[rows], dtype=np.float32)
    actions = np.clip(data.actions, -1 + 1e-5, 1 - 1e-5).astype(np.float32)
    data_chunks = _action_chunks(actions, rows)
    result = {"schema_version": "robomimic_v20q_d3_v1", "sample_seed": 0, "sample_rows": len(rows),
              "sample_row_sha256": _sha256_array(rows), "same_actor_noise_across_checkpoints": True,
              "critics": {}}
    for method in RUNS:
        per_checkpoint = {}
        for step in STEPS:
            run_dir = RUNS[method]
            if not (run_dir / f"params_{step}.pkl").is_file():
                per_checkpoint[str(step)] = {"status": "missing", "n4_success_rate": _run_dir_n4_rate(method, step)}
                continue
            agent, _, _, _ = _agent_for(method, step, _base_fields(data))
            forward = _critic_functions(agent)
            q_data, _, _ = _predict(forward, observations, data_chunks)
            candidates = _actor_chunks(agent, observations, noise_seed=0, candidates=4, row_ids=rows)
            candidate_obs = np.repeat(observations, 4, axis=0)
            candidate_actions = candidates.reshape(-1, AC_ACTION_DIM)
            q_bc, selection_bc, _ = _predict(forward, candidate_obs, candidate_actions)
            q_bc = q_bc.reshape(len(rows), 4)
            selection_bc = selection_bc.reshape(len(rows), 4)
            # The checkpoint evaluator (v2.0o) uses mean raw logits for q_agg=mean.
            chosen = np.argmax(selection_bc, axis=1).astype(np.int8)
            per_checkpoint[str(step)] = {
                "status": "available", "n4_success_rate": _run_dir_n4_rate(method, step),
                "q_data": q_data.tolist(), "t_hat_data": _t_hat(q_data).tolist(),
                "selected_actor_candidate": chosen.tolist(),
            }
            print(f"D3 critic={method} checkpoint={step} N4={per_checkpoint[str(step)]['n4_success_rate']}", flush=True)
            del agent, forward, q_data, q_bc, selection_bc, candidate_obs, candidate_actions, chosen, candidates
            gc.collect()
        pair_rows = []
        available = [step for step in STEPS if per_checkpoint.get(str(step), {}).get("status") == "available"]
        for left, right in zip(available[:-1], available[1:]):
            a = per_checkpoint[str(left)]; b = per_checkpoint[str(right)]
            tau = float(kendalltau(a["q_data"], b["q_data"]).statistic)
            agreement = float(np.mean(np.asarray(a["selected_actor_candidate"]) == np.asarray(b["selected_actor_candidate"])))
            pair_rows.append({
                "checkpoint_pair": f"{left}->{right}", "kendall_tau_q_data": tau,
                "mean_abs_delta_t_hat": float(np.mean(np.abs(np.asarray(a["t_hat_data"]) - np.asarray(b["t_hat_data"])))),
                "actor_argmax_agreement": agreement,
                "n4_success_rate_left": a["n4_success_rate"], "n4_success_rate_right": b["n4_success_rate"],
            })
        to_final = []
        if "300000" in per_checkpoint and per_checkpoint["300000"].get("status") == "available":
            final_choice = np.asarray(per_checkpoint["300000"]["selected_actor_candidate"])
            for step in available:
                entry = per_checkpoint[str(step)]
                to_final.append({
                    "checkpoint": step,
                    "agreement_with_300k": float(np.mean(np.asarray(entry["selected_actor_candidate"]) == final_choice)),
                    "n4_success_rate": entry["n4_success_rate"],
                })
        result["critics"][method] = {
            "checkpoints": {step: {k: v for k, v in value.items() if k not in ("q_data", "t_hat_data", "selected_actor_candidate")} for step, value in per_checkpoint.items()},
            "adjacent_checkpoint_pairs": pair_rows,
            "actor_choice_agreement_to_300k": to_final,
            "q_data_by_checkpoint": {step: value.get("q_data") for step, value in per_checkpoint.items() if value.get("status") == "available"},
            "t_hat_data_by_checkpoint": {step: value.get("t_hat_data") for step, value in per_checkpoint.items() if value.get("status") == "available"},
            "actor_choice_by_checkpoint": {step: value.get("selected_actor_candidate") for step, value in per_checkpoint.items() if value.get("status") == "available"},
        }
    _write_json(OUT / "d3.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("r0", "d1", "d2", "d3"))
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    args = parser.parse_args()
    from experiments.v20j_grasp_analysis import ProcessTreeRSSWatch
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessTreeRSSWatch(f"v20q-{args.stage}", args.memory_cap_bytes, args.abort_json) as watch:
        if args.stage == "r0":
            result = stage_r0()
        elif args.stage == "d1":
            result = stage_d1(watch)
        elif args.stage == "d2":
            result = stage_d2()
        else:
            result = stage_d3()
        watch.check()
    print(json.dumps({k: v for k, v in result.items() if k not in ("episode_results", "critics")}, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
