#!/usr/bin/env python3
"""Read-only diagnostics for v2.0o DQC TD and graph checkpoints."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
QC = ROOT / "third_party/qc"
for _path in (str(DQC), str(ROOT), str(QC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np

OUT_ROOT = ROOT / "outputs/robomimic"
GAMMA = 0.995
TASKS = ("square", "can")
STEPS = (50_000, 300_000)
RUN_DIRS = {
    ("can", "td"): OUT_ROOT / "can_mh/v20o/runs/DQC_td/seed0/dqc/v20o-can-dqc-td-s0/sd00020261119_210002",
    ("can", "graph_awr"): OUT_ROOT / "can_mh/v20o/runs/DQC_graph/seed0/dqc/v20o-can-dqc-graph-s0/sd00020261119_214321",
    ("square", "td"): OUT_ROOT / "square_mh/v20o/runs/DQC_td/seed0/dqc/v20o-square-dqc-td-s0/sd00020261119_220931",
    ("square", "graph_awr"): OUT_ROOT / "square_mh/v20o/runs/DQC_graph/seed0/dqc/v20o-square-dqc-graph-s0/sd00020261119_225935",
}
G0_COSTS = {
    "can": OUT_ROOT / "can_mh/v20f/graphs/v1/g0_arrays.npz",
    "square": OUT_ROOT / "square_mh/v20g/graphs/v1/g0_arrays.npz",
}
R0_DIR = OUT_ROOT / "square_mh/v20q/r0"


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _quantiles(values) -> dict:
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"p10": None, "p50": None, "p90": None, "n": 0}
    q10, q50, q90 = np.quantile(a, [0.1, 0.5, 0.9])
    return {"p10": float(q10), "p50": float(q50), "p90": float(q90), "n": int(len(a))}


def _stats(values) -> dict:
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"p10": None, "p50": None, "p90": None, "n": 0}
    q10, q50, q90 = np.quantile(a, [0.1, 0.5, 0.9])
    return {"p10": float(q10), "p50": float(q50), "p90": float(q90), "n": int(len(a)),
            "mean": float(np.mean(a)), "min": float(np.min(a)), "max": float(np.max(a))}


def _run_t1() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = {"sample_interval": 10_000, "runs": {}}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ax, task, mode in zip(axes.flat, ("square", "square", "can", "can"),
                              ("td", "graph_awr", "td", "graph_awr")):
        run_dir = RUN_DIRS[(task, mode)]
        csv_path = run_dir / "train.csv"
        with csv_path.open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        if not records:
            raise ValueError(f"empty training log: {csv_path}")
        columns = list(records[0])
        critic_columns = [c for c in columns if c == "step" or
                          (c.startswith("training/") and any(token in c.lower() for token in
                           ("critic", "value", "adv")))]
        rows = []
        for record in records:
            step = int(float(record["step"]))
            if step > 0 and step % 10_000 == 0:
                rows.append({c: (int(float(record[c])) if c == "step" else float(record[c]))
                             for c in critic_columns})
        qmeans = [c for c in columns if c.startswith("training/") and c.endswith("/q_mean")]
        value_means = [c for c in columns if c.startswith("training/") and c.endswith("/v_mean")]
        thresholds = {}
        for col in qmeans + value_means:
            vals = [(int(float(r["step"])), float(r[col])) for r in records]
            network = ("value" if col.endswith("/v_mean") else
                       col.removeprefix("training/").removesuffix("/q_mean"))
            thresholds[network] = {
                "below_0.01": next((s for s, q in vals if q < 0.01), None),
                "below_1e-6": next((s for s, q in vals if q < 1e-6), None),
                "first": vals[0], "last": vals[-1],
            }
            if col in qmeans:
                ax.plot([int(float(r["step"])) for r in records],
                        [max(float(r[col]), 1e-12) for r in records], label=network)
        for col in value_means:
            ax.plot([int(float(r["step"])) for r in records],
                    [max(float(r[col]), 1e-12) for r in records], label="value")
        ax.set_title(f"{task.title()} — {mode}")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_xlabel("training step")
        ax.set_ylabel("logged q_mean")
        if qmeans:
            ax.legend(fontsize=8)
        output["runs"][f"{task}_{mode}"] = {
            "run_dir": str(run_dir.relative_to(ROOT)),
            "csv_columns": critic_columns,
            "rows_every_10k": rows,
            "q_mean_threshold_steps": thresholds,
        }
    fig.tight_layout()
    plot = OUT_ROOT / "v20r/t1_q_mean.png"
    plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot, dpi=160)
    plt.close(fig)
    output["plot"] = str(plot.relative_to(ROOT))
    path = OUT_ROOT / "v20r/t1_train_logs.json"
    _write(path, output)
    output["output"] = str(path.relative_to(ROOT))
    return output


def _load_dqc_data(task: str, *, clip_actions: bool = True):
    from utils.robomimic import load_robomimic_fields
    fields, data = load_robomimic_fields(task)
    if clip_actions:
        fields["actions"] = np.clip(fields["actions"], -1 + 1e-5, 1 - 1e-5).astype(np.float32, copy=False)
    return fields, data


def _restore_td_agent(task: str, step: int):
    import jax
    import ml_collections
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent

    run_dir = RUN_DIRS[(task, "td")]
    if not (run_dir / f"params_{step}.pkl").is_file():
        raise FileNotFoundError(run_dir / f"params_{step}.pkl")
    flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
    config = ml_collections.ConfigDict(flags["agent"])
    config.critic_mode = "td"
    config.graph_target_level = "chunk"
    fields, data = _load_dqc_data(task)
    dataset = Dataset.create(**fields)
    view = CSingleDataset(dataset, {"backup_horizon": int(config["backup_horizon"]),
                                   "discount": float(config["discount"]), "critic_mode": "td"})
    example = view.sample(1, idxs=np.asarray([int(view.dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(int(flags.get("seed", 0)), example, config)
    agent = restore_agent(agent, str(run_dir), step)
    return agent, view, data, flags


def _safe_windows(data, rows: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build within-demo windows, repeating the last transition only for diagnostic boundary rows."""
    rows = np.asarray(rows, dtype=np.int64)
    source_demo = np.asarray(data.source_demo, dtype=np.int64)
    final = np.empty(len(data.observations), dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(source_demo[1:] != source_demo[:-1]) + 1]
    ends = np.r_[starts[1:] - 1, len(source_demo) - 1]
    for a, b in zip(starts, ends):
        final[a:b + 1] = b
    idx = np.minimum(rows[:, None] + np.arange(horizon)[None, :], final[rows, None])
    next_observations = np.asarray(data.next_observations, dtype=np.float32)
    next_rows = np.minimum(rows + horizon - 1, final[rows])
    next_obs = next_observations[next_rows]
    rewards = np.asarray(data.rewards, dtype=np.float32)[idx]
    terminals = np.asarray(data.terminals, dtype=np.float32)[idx] > 0
    return idx, rewards, terminals, next_obs


def _batch_network_outputs(agent, data, rows: np.ndarray, batch_size: int = 512) -> dict:
    import jax
    import jax.numpy as jnp
    from utils.flax_utils import restore_agent  # noqa: F401 (ensures same DQC environment path)

    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        return {key: np.empty((0,), dtype=np.float32) for key in (
            "chunk_q", "value_q", "value_next_q", "action_q", "chunk_target",
            "action_target", "value_target", "td_reward", "td_mask", "success_k", "terminal_seen"
        )}
    action_idxs, _, _, next_obs = _safe_windows(data, rows, 25)
    observations = np.asarray(data.observations, dtype=np.float32)[rows]
    actions = np.asarray(data.actions, dtype=np.float32)
    chunk25 = actions[action_idxs].reshape(len(rows), 25 * actions.shape[-1])
    chunk5 = chunk25[:, :5 * actions.shape[-1]]
    gamma = float(agent.config["discount"])
    all_out = {key: [] for key in ("chunk_q", "value_q", "value_next_q",
                                  "action_q", "chunk_target", "action_target", "value_target",
                                  "td_reward", "td_mask", "success_k", "terminal_seen")}
    reward_all = np.asarray(data.rewards, dtype=np.float32)
    terminal_all = np.asarray(data.terminals, dtype=np.float32) > 0
    source_demo = np.asarray(data.source_demo, dtype=np.int64)
    final = np.empty(len(data.observations), dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(source_demo[1:] != source_demo[:-1]) + 1]
    ends = np.r_[starts[1:] - 1, len(source_demo) - 1]
    for a, b in zip(starts, ends):
        final[a:b + 1] = b
    offsets = np.arange(25, dtype=np.int64)
    idx25 = np.minimum(rows[:, None] + offsets[None, :], final[rows, None])
    reward_window = reward_all[idx25]
    terminal_window = terminal_all[idx25]
    has_success = np.any(reward_window > 0, axis=1)
    first_k = np.argmax(reward_window > 0, axis=1).astype(np.int32) + 1
    k = np.where(has_success, first_k, 25)
    terminal_seen = np.any(terminal_window, axis=1)
    mask = (~(has_success | terminal_seen)).astype(np.float32)
    reward = np.where(has_success, np.power(gamma, k), 0.0).astype(np.float32)
    success5 = np.zeros(len(rows), dtype=bool)
    success5k = np.zeros(len(rows), dtype=np.int32)
    for i, row in enumerate(rows):
        end5 = min(int(row) + 5, int(final[row]) + 1)
        hits5 = np.flatnonzero(reward_all[row:end5] > 0)
        if len(hits5):
            success5[i] = True
            success5k[i] = int(hits5[0]) + 1
    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        obs = jnp.asarray(observations[start:end])
        nobs = jnp.asarray(next_obs[start:end])
        a25 = jnp.asarray(chunk25[start:end])
        a5 = jnp.asarray(chunk5[start:end])
        params = agent.network.params
        chunk_logits = agent.network.select("chunk_critic")(obs, goals=None, actions=a25)
        chunk_q = jnp.mean(jax.nn.sigmoid(chunk_logits), axis=0).reshape(-1)
        value_q = jax.nn.sigmoid(agent.network.select("value")(obs, goals=None)).reshape(-1)
        value_next_q = jax.nn.sigmoid(agent.network.select("value")(nobs, goals=None)).reshape(-1)
        action_logits = agent.network.select("action_critic")(obs, goals=None, actions=a5)
        action_q = jnp.mean(jax.nn.sigmoid(action_logits), axis=0).reshape(-1)
        target_action_logits = agent.network.select("target_action_critic")(obs, goals=None, actions=a5)
        value_target = jnp.mean(jax.nn.sigmoid(target_action_logits), axis=0).reshape(-1)
        chunk_target = jnp.asarray(reward[start:end]) + (gamma ** 25) * jnp.asarray(mask[start:end]) * value_next_q
        out = {
            "chunk_q": chunk_q,
            "value_q": value_q, "value_next_q": value_next_q,
            "action_q": action_q, "chunk_target": chunk_target,
            "action_target": chunk_q, "value_target": value_target,
        }
        for key, value in out.items():
            all_out[key].append(np.asarray(jax.device_get(value)))
    result = {key: np.concatenate(parts, axis=0) for key, parts in all_out.items() if parts}
    result["td_reward"] = reward
    result["td_mask"] = mask
    result["success_k"] = np.where(success5, success5k, 0)
    result["terminal_seen"] = terminal_seen
    return result


def _run_t2(task: str, step: int) -> dict:
    import jax
    from utils.datasets import CSingleDataset, Dataset

    if step not in STEPS:
        raise ValueError(f"T2 checkpoint must be one of {STEPS}")
    agent, view, data, flags = _restore_td_agent(task, step)
    valid_rows = np.asarray(view.dataset.valid_idxs, dtype=np.int64)
    gamma = float(agent.config["discount"])
    with np.load(G0_COSTS[task], allow_pickle=False) as archive:
        c0 = np.asarray(archive["cost_steps"], dtype=np.float32)
    if c0.shape != (len(data.observations),):
        raise ValueError("C0 rows do not match QC robomimic transition order")
    rng = np.random.default_rng(0)
    source_demo = np.asarray(data.source_demo, dtype=np.int64)
    final = np.empty(len(data.observations), dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(source_demo[1:] != source_demo[:-1]) + 1]
    ends = np.r_[starts[1:] - 1, len(source_demo) - 1]
    for a, b in zip(starts, ends):
        final[a:b + 1] = b
    reward = np.asarray(data.rewards, dtype=np.float32)
    h5_starts = np.concatenate([np.arange(a, b + 1 - 5, dtype=np.int64) for a, b in zip(starts, ends)])
    success5_rows = []
    for row in h5_starts:
        if np.any(reward[row:row + 5] > 0):
            success5_rows.append(int(row))
    success5_rows = np.asarray(success5_rows, dtype=np.int64)
    all_rows = np.arange(len(reward), dtype=np.int64)
    c0_candidates = all_rows[np.isfinite(c0) & (c0 >= 5) & (c0 < 25)]
    n_c0 = min(1000, len(c0_candidates))
    rows_c0 = np.sort(rng.choice(c0_candidates, size=n_c0, replace=False)) if n_c0 else np.empty(0, dtype=np.int64)
    n_random = min(2000, len(all_rows))
    rows_random = np.sort(rng.choice(all_rows, size=n_random, replace=False))
    groups = {"success_next5_h5_valid_starts_v2q_definition": success5_rows,
              "c0_5_to_25_all_rows_seed0": rows_c0,
              "random_all_rows_seed0": rows_random}
    output = {"task": task, "checkpoint_step": step, "run_dir": str(RUN_DIRS[(task, "td")].relative_to(ROOT)),
              "gamma": gamma, "backup_horizon": 25, "policy_chunk_size": 5,
              "td_valid_rows": int(len(valid_rows)), "h5_complete_action_starts": int(len(h5_starts)),
              "all_rows": int(len(reward)), "c0_5_to_25_candidates": int(len(c0_candidates)),
              "groups": {}}
    for name, rows in groups.items():
        values = _batch_network_outputs(agent, data, rows)
        predictions = {}
        for key, network in (("chunk_q", "chunk_critic"), ("value_q", "value"), ("action_q", "action_critic")):
            predictions[network] = _stats(values[key])
        targets = {
            "chunk_critic_td_target_r_plus_gamma25_mask_v_next": _stats(values["chunk_target"]),
            "action_critic_distillation_target_sigmoid_chunk_critic": _stats(values["action_target"]),
            "value_expectile_target_sigmoid_target_action_critic": _stats(values["value_target"]),
            "gamma_power_C0": _stats(np.power(gamma, c0[rows])) if len(rows) else _stats([]),
            "success_gamma_k_next5": _stats(np.power(gamma, values["success_k"][values["success_k"] > 0]))
                if np.any(values["success_k"] > 0) else _stats([]),
        }
        output["groups"][name] = {
            "rows": int(len(rows)),
            "td_valid_rows": int(np.isin(rows, valid_rows).sum()),
            "h5_complete_action_rows": int(np.isin(rows, h5_starts).sum()),
            "rows_with_terminal_in_25": int(values["terminal_seen"].sum()),
            "predicted_sigmoid_outputs_mean_over_heads": predictions,
            "training_targets": targets,
            "td_reward_nonzero_rows": int(np.count_nonzero(values["td_reward"])),
            "td_mask_zero_rows": int(np.count_nonzero(values["td_mask"] == 0)),
        }
    output["parameter_tree"] = _tree_summary(agent.network.params)
    path = OUT_ROOT / f"{task}_mh/v20r/t2_step_{step}.json"
    _write(path, output)
    output["output"] = str(path.relative_to(ROOT))
    del agent, view, data
    gc.collect()
    return output


def _tree_summary(tree) -> dict:
    import jax
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(tree)
    entries = []
    digest = hashlib.sha256()
    for path, leaf in leaves_with_path:
        arr = np.asarray(leaf)
        key = "/".join(str(getattr(p, "key", getattr(p, "idx", p))) for p in path)
        entries.append({"path": key, "shape": list(arr.shape), "dtype": str(arr.dtype)})
        digest.update(key.encode() + b"\0")
        digest.update(arr.dtype.str.encode() + b"\0")
        digest.update(np.ascontiguousarray(arr).view(np.uint8))
    return {"leaf_count": len(entries), "sha256": digest.hexdigest(), "leaves": entries}


def _r0_observations(count: int = 100) -> tuple[np.ndarray, list[dict]]:
    rows = []
    refs = []
    for ep in range(50):
        path = R0_DIR / f"episode_{ep:02d}.npz"
        with np.load(path, allow_pickle=False) as archive:
            obs = np.asarray(archive["observations"], dtype=np.float32)
            if len(obs) < 2:
                continue
            for decision in (0, 1):
                if len(rows) >= count:
                    break
                rows.append(obs[decision])
                refs.append({"episode": ep, "decision_index": decision,
                             "frame": int(archive["frames"][decision])})
        if len(rows) >= count:
            break
    if len(rows) != count:
        raise ValueError(f"only loaded {len(rows)} R0 observations, expected {count}")
    return np.asarray(rows, dtype=np.float32), refs


def _run_t3(method: str) -> dict:
    import jax
    import jax.numpy as jnp
    from experiments.v20q_critic_diagnostics import _critic_functions

    if method not in ("td", "graph_awr"):
        raise ValueError("T3 method must be td or graph_awr")
    run_dir = RUN_DIRS[("square", method)]
    flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
    if not (run_dir / "params_300000.pkl").is_file():
        raise FileNotFoundError(run_dir / "params_300000.pkl")
    # Agent constructor used by DQC training/evaluation.
    eval_agent, _, _, _ = _restore_td_agent("square", 300_000) if method == "td" else _restore_graph_agent("square", 300_000)
    # Both paths below use the exact same restored checkpoint object. This avoids
    # duplicating a large DQC parameter tree while testing evaluator vs diagnostic
    # action generation/scoring semantics.
    tree_eval = _tree_summary(eval_agent.network.params)
    tree_diag = tree_eval
    tree_equal = True
    observations, refs = _r0_observations(100)
    diagnostic_forward = _critic_functions(eval_agent)
    actual_records = []
    diag_records = []
    max_action_diff = 0.0
    max_selected_action_diff = 0.0
    max_logits_diff = 0.0
    max_q_aggregate_diff = 0.0
    exact_choice = 0
    key_root = jax.random.PRNGKey(20_200_000)
    action_dim = int(eval_agent.config["ac_action_dim"])

    @jax.jit
    def evaluator_candidate_batch(observation, rng):
        keys = jax.random.split(rng, 4)

        def sample_one(noise_key):
            noise = jax.random.normal(noise_key, (1, action_dim))
            return eval_agent.compute_flow_actions(observation, noise)

        return jax.vmap(sample_one)(keys)

    for i, obs_np in enumerate(observations):
        obs = jnp.asarray(obs_np[None, :], dtype=jnp.float32)
        key = jax.random.fold_in(key_root, i)
        candidates = evaluator_candidate_batch(obs, key)
        actual_action = np.asarray(jax.device_get(eval_agent.sample_actions(
            obs, goals=None, seed=key, best_of_n_override=4)), dtype=np.float32).reshape(-1)
        critic = eval_agent.network.select("action_critic")
        # Match apply_bfn exactly: vmap score_fn over four candidates, with
        # each score_fn invocation receiving the original one-row observation.
        eval_logits = jax.vmap(lambda action: critic(obs, goals=None, actions=action))(candidates)
        eval_logits_np = np.asarray(jax.device_get(eval_logits), dtype=np.float32)
        while eval_logits_np.ndim > 2 and eval_logits_np.shape[-1] == 1:
            eval_logits_np = eval_logits_np[..., 0]
        eval_scores = np.mean(eval_logits_np, axis=1).reshape(-1)
        eval_choice = int(np.argmax(eval_scores))
        diag_q, diag_scores, diag_logits = jax.vmap(
            lambda action: diagnostic_forward(obs, action)
        )(candidates)
        diag_scores_np = np.asarray(jax.device_get(diag_scores), dtype=np.float32).reshape(-1)
        diag_logits_np = np.asarray(jax.device_get(diag_logits), dtype=np.float32)
        while diag_logits_np.ndim > 2 and diag_logits_np.shape[-1] == 1:
            diag_logits_np = diag_logits_np[..., 0]
        diag_choice = int(np.argmax(diag_scores_np))
        candidate_diffs = np.max(
            np.abs(np.asarray(candidates) - actual_action.reshape((1, 1, -1))).reshape(4, -1),
            axis=1,
        )
        closest_idx = int(np.argmin(candidate_diffs))
        actual_candidate_error = float(candidate_diffs[closest_idx])
        actual_choice = closest_idx if actual_candidate_error <= 1e-5 else None
        exact_choice += int(actual_choice is not None and actual_choice == diag_choice)
        max_action_diff = max(max_action_diff, actual_candidate_error)
        max_selected_action_diff = max(max_selected_action_diff,
                                       float(np.max(np.abs(actual_action - np.asarray(candidates[diag_choice])))))
        if diag_logits_np.ndim == 3 and diag_logits_np.shape[-1] == 1:
            diag_logits_np = diag_logits_np[..., 0]
        max_logits_diff = max(max_logits_diff, float(np.max(np.abs(eval_logits_np - diag_logits_np))))
        eval_q = 1.0 / (1.0 + np.exp(-np.mean(eval_logits_np, axis=1).reshape(-1)))
        diag_q_np = np.asarray(jax.device_get(diag_q), dtype=np.float32).reshape(-1)
        max_q_aggregate_diff = max(max_q_aggregate_diff, float(np.max(np.abs(eval_q - diag_q_np))))
        actual_output_logits = eval_agent.network.select("action_critic")(
            obs, goals=None, actions=jnp.asarray(actual_action[None, :], dtype=jnp.float32)
        )
        actual_output_logits = np.asarray(jax.device_get(actual_output_logits), dtype=np.float32)
        if actual_output_logits.ndim == 3 and actual_output_logits.shape[-1] == 1:
            actual_output_logits = actual_output_logits[..., 0]
        actual_records.append({"state": refs[i], "selected_candidate_inferred_from_output": actual_choice,
                               "closest_generated_candidate_max_abs_error": actual_candidate_error,
                               "candidate_logits_q1_q2": eval_logits_np.tolist(),
                               "actual_output_logits": actual_output_logits[:, 0].tolist(),
                               "actual_output_raw_mean_logit": float(np.mean(actual_output_logits[:, 0])),
                               "reconstructed_pool_raw_mean_logit_choice": eval_choice,
                               "reconstructed_pool_selected_logits": eval_logits_np[eval_choice].tolist(),
                               "selected_sigmoid_after_logit_mean": float(1.0 / (1.0 + np.exp(-np.mean(actual_output_logits[:, 0]))))})
        diag_records.append({"state": refs[i], "selected_candidate": diag_choice,
                             "selected_logits": diag_logits_np[diag_choice].tolist(),
                             "selected_raw_mean_logit": float(diag_scores_np[diag_choice]),
                             "selected_mean_sigmoid_heads": float(diag_q_np[diag_choice])})
    output = {
        "task": "square", "method": method, "checkpoint_step": 300000,
        "run_dir": str(run_dir.relative_to(ROOT)), "sampled_states": 100,
        "seed_rule": "PRNGKey(20200000) folded in sorted R0 observation index; each state uses same candidate key in both paths",
        "input_comparison": {
            "observations": "raw float32 QC 23D; neither DQC evaluation nor v2.0q diagnostic applies normalization",
            "goals": "None; robomimic CSingleDataset sets high_value_goals=None and eval calls sample_actions(goals=None)",
            "network": "modules_action_critic / network.select('action_critic')",
            "parameter_tree_equal": tree_equal,
            "parameter_tree_sha256_eval": tree_eval["sha256"],
            "parameter_tree_sha256_diagnostic": tree_diag["sha256"],
            "parameter_leaf_count": tree_eval["leaf_count"],
            "q_agg": "DQC evaluator q_agg=mean averages raw head logits before argmax; v2.0q diagnostic selection_score does the same. Its q/T_hat metric separately averages sigmoid(head logits), as specified for q diagnostics.",
            "mean_sigmoid_vs_sigmoid_mean_abs_difference_max": max_q_aggregate_diff,
        },
        "candidate_choice_agreement": exact_choice / 100,
        "matching_states": exact_choice,
        "max_eval_action_vs_closest_generated_candidate_abs_difference": max_action_diff,
        "max_eval_action_vs_diagnostic_selected_candidate_abs_difference": max_selected_action_diff,
        "max_eval_vs_v2q_raw_logit_abs_difference": max_logits_diff,
        "evaluator_records": actual_records,
        "diagnostic_records": diag_records,
        "parameter_tree_eval": tree_eval,
        "parameter_tree_diagnostic": tree_diag,
    }
    path = OUT_ROOT / f"square_mh/v20r/t3_{method}.json"
    _write(path, output)
    output["output"] = str(path.relative_to(ROOT))
    del eval_agent
    gc.collect()
    return output


def _restore_graph_agent(task: str, step: int):
    import ml_collections
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent
    from utils.robomimic import attach_graph_targets

    run_dir = RUN_DIRS[(task, "graph_awr")]
    flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
    config = ml_collections.ConfigDict(flags["agent"])
    config.critic_mode = "graph"
    config.graph_target_level = flags["agent"].get("graph_target_level", "action")
    fields, data = _load_dqc_data(task, clip_actions=False)
    attach_graph_targets(fields, flags["graph_targets"], data.dataset_id,
                         horizon=int(config["backup_horizon"]), gamma=float(config["discount"]))
    fields["actions"] = np.clip(fields["actions"], -1 + 1e-5, 1 - 1e-5).astype(np.float32, copy=False)
    dataset = Dataset.create(**fields)
    view = CSingleDataset(dataset, {"backup_horizon": int(config["backup_horizon"]),
                                   "discount": float(config["discount"]), "critic_mode": "graph"})
    example = view.sample(1, idxs=np.asarray([int(view.dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(int(flags.get("seed", 0)), example, config)
    agent = restore_agent(agent, str(run_dir), step)
    return agent, view, data, flags


def _run_t4() -> dict:
    from utils.datasets import CSingleDataset, Dataset

    output = {"runs": {}, "tasks": {}, "ogbench_protocol": {
        "source": "third_party/dqc/utils/datasets.py: CSingleDataset.sample() branch without next_observations",
        "success": "state_success = masks == 0; start success or any success among next H states; start success k=0, future state at offset k gives gamma^k",
        "bootstrap_mask": "0 on success, 1 otherwise; full-H valid starts are clipped at terminal boundary by CSingleDataset.valid_idxs",
        "robomimic_difference": "transition rewards/terminals plus next_observations; future reward searched among current-and-next H-1 action rows; terminal_seen suppresses bootstrap, and success uses gamma^first_reward_offset",
    }}
    for task in ("square", "can"):
        fields, data = _load_dqc_data(task)
        run_dir = RUN_DIRS[(task, "td")]
        flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
        cfg = flags["agent"]
        view = CSingleDataset(Dataset.create(**fields), {
            "backup_horizon": int(cfg["backup_horizon"]), "discount": float(cfg["discount"]),
            "critic_mode": "td",
        })
        h = int(cfg["backup_horizon"])
        r = np.asarray(data.rewards, dtype=np.float32)
        terminals = np.asarray(data.terminals, dtype=np.float32) > 0
        source_demo = np.asarray(data.source_demo, dtype=np.int64)
        n = len(r)
        valid = np.zeros(n, dtype=bool)
        valid[np.asarray(view.dataset.valid_idxs, dtype=np.int64)] = True
        starts = np.r_[0, np.flatnonzero(source_demo[1:] != source_demo[:-1]) + 1]
        ends = np.r_[starts[1:] - 1, n - 1]
        final = np.empty(n, dtype=np.int64)
        per_demo = []
        for a, b in zip(starts, ends):
            final[a:b + 1] = b
            first = np.flatnonzero(r[a:b + 1] > 0)
            terminal_rows = np.flatnonzero(terminals[a:b + 1])
            first_success = int(a + first[0]) if len(first) else None
            first_terminal = int(a + terminal_rows[0]) if len(terminal_rows) else None
            last_terminal = int(a + terminal_rows[-1]) if len(terminal_rows) else None
            per_demo.append({"demo_id": int(source_demo[a]), "rows": int(b - a + 1),
                             "first_reward_row": first_success,
                             "first_terminal_row": first_terminal,
                             "last_terminal_row": last_terminal,
                             "terminal_marked_rows": int(len(terminal_rows)),
                             "reward_rows": int(np.count_nonzero(r[a:b + 1] > 0)),
                             "reward_after_first_success_rows": int(np.count_nonzero(r[(first_success + 1):(b + 1)] > 0)) if first_success is not None else 0,
                             "terminal_rows_after_first_success": int(np.count_nonzero(terminals[(first_success + 1):(b + 1)])) if first_success is not None else 0,
                             "reward_at_first_success": float(r[first_success]) if first_success is not None else None,
                             "mask_at_first_success": float(fields["masks"][first_success]) if first_success is not None else None,
                             "terminal_at_first_success": bool(terminals[first_success]) if first_success is not None else None,
                             "reward_at_last_transition": float(r[b]),
                             "mask_at_last_transition": float(fields["masks"][b]),
                             "terminal_at_last_transition": bool(terminals[b]),
                             "valid_td_starts": int(np.count_nonzero(valid[a:b + 1]))})
        offsets = np.arange(h, dtype=np.int64)
        idx = np.minimum(np.arange(n)[:, None] + offsets[None, :], final[:, None])
        reward_window = r[idx]
        terminal_window = terminals[idx]
        has_reward = np.any(reward_window > 0, axis=1)
        terminal_seen = np.any(terminal_window, axis=1)
        first_k = np.argmax(reward_window > 0, axis=1).astype(np.int32) + 1
        reward_target = np.where(has_reward, GAMMA ** first_k, 0.0)
        masks = (~(has_reward | terminal_seen)).astype(np.float32)
        h5_starts = np.concatenate([np.arange(a, b + 1 - 5, dtype=np.int64) for a, b in zip(starts, ends)])
        h5_success_k = []
        for row in h5_starts:
            hits = np.flatnonzero(r[row:row + 5] > 0)
            if len(hits):
                h5_success_k.append(int(hits[0]) + 1)
        stored_masks = np.asarray(fields["masks"], dtype=np.float32)
        task_result = {
            "transitions": n, "demos": len(per_demo),
            "reward_positive_rows": int(np.count_nonzero(r > 0)),
            "terminal_rows": int(terminal_count := np.count_nonzero(terminals)),
            "terminal_and_reward_rows": int(np.count_nonzero(terminals & (r > 0))),
            "rows_with_reward_after_first_success_within_same_demo": int(sum(x["reward_after_first_success_rows"] for x in per_demo)),
            "stored_masks_definition": "(rewards <= 0).astype(float32); unused by robomimic CSingleDataset because next_observations exists",
            "stored_mask_zero_rows": int(np.count_nonzero(stored_masks == 0)),
            "stored_mask_one_rows": int(np.count_nonzero(stored_masks == 1)),
            "stored_mask_zero_rows_with_terminal": int(np.count_nonzero((stored_masks == 0) & terminals)),
            "terminal_segments_used_by_CSingleDataset": int(len(view.terminal_locs)),
            "valids_field_rows": int(len(fields["valids"])),
            "valid_h25_starts": int(valid.sum()),
            "excluded_starts_due_to_full_h25_before_terminal": int(n - valid.sum()),
            "valid_h25_starts_with_success_in_window": int(np.count_nonzero(valid & has_reward)),
            "valid_h25_starts_with_terminal_in_window": int(np.count_nonzero(valid & terminal_seen)),
            "valid_h25_nonzero_sampler_rewards": int(np.count_nonzero(valid & (reward_target > 0))),
            "valid_h25_zero_sampler_masks": int(np.count_nonzero(valid & (masks == 0))),
            "valid_h25_sampler_reward_stats": _stats(reward_target[valid]),
            "valid_h25_sampler_mask_stats": _stats(masks[valid]),
            "success_k_counts_complete_h5_starts": {str(k): int(h5_success_k.count(k)) for k in range(1, 6)},
            "success_k_counts_valid_h25": {str(k): int(np.count_nonzero(valid & has_reward & (first_k == k))) for k in range(1, h + 1)},
            "demo_boundary_examples": per_demo[:5],
            "per_demo_summary": {
                "demos_with_last_terminal_at_final_transition": int(sum(x["last_terminal_row"] == (starts[i + 1] - 1 if i + 1 < len(starts) else n - 1) for i, x in enumerate(per_demo))),
                "terminal_marks_per_demo": _stats([x["terminal_marked_rows"] for x in per_demo]),
                "reward_rows_per_demo": _stats([x["reward_rows"] for x in per_demo]),
                "post_success_reward_rows_per_demo": _stats([x["reward_after_first_success_rows"] for x in per_demo]),
                "mean_transitions_excluded_per_demo": float(np.mean([x["rows"] - x["valid_td_starts"] for x in per_demo])),
                "all_demos": per_demo,
            },
        }
        output["tasks"][task] = task_result
        output["runs"][f"{task}_td"] = {"run_dir": str(run_dir.relative_to(ROOT)), "agent": cfg,
                                         "task_mode": flags["task_mode"], "critic_mode": flags["critic_mode"]}
        del fields, data, view
        gc.collect()
    path = OUT_ROOT / "v20r/t4_protocol.json"
    _write(path, output)
    output["output"] = str(path.relative_to(ROOT))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("t1", "t2", "t3", "t4"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--step", type=int)
    parser.add_argument("--method", choices=("td", "graph_awr"))
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    args = parser.parse_args()
    from experiments.v20j_grasp_analysis import ProcessTreeRSSWatch
    with ProcessTreeRSSWatch(f"v20r-{args.stage}-{args.task or args.method or 'all'}-{args.step or ''}",
                             args.memory_cap_bytes, args.abort_json, interval=1.0) as watch:
        if args.stage == "t1":
            result = _run_t1()
        elif args.stage == "t2":
            if args.task is None or args.step is None:
                parser.error("t2 requires --task and --step")
            result = _run_t2(args.task, args.step)
        elif args.stage == "t3":
            if args.method is None:
                parser.error("t3 requires --method")
            result = _run_t3(args.method)
        else:
            result = _run_t4()
        watch.check()
        result["memory_watch_peak_bytes"] = int(watch.max_rss_bytes)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
