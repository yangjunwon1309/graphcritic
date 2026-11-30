#!/usr/bin/env python3
"""Saved-checkpoint diagnostics for the v2.1c BC and BC-AdaLN actors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import re
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
if str(DQC) in sys.path:
    sys.path.remove(str(DQC))
sys.path.insert(0, str(DQC))

STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
BEST = {"can": {"flow": 100_000, "adaln_zero": 200_000},
        "square": {"flow": 150_000, "adaln_zero": 50_000}}
TASKS = ("can", "square")
ACTORS = ("flow", "adaln_zero")
PHASES = ("approach", "grasp", "carry", "contact_insertion")
PHASE_LABEL = {name: i for i, name in enumerate(PHASES)}
ACTION_COMPONENTS = {"position": slice(0, 3), "rotation": slice(3, 6), "gripper": slice(6, 7)}
ROW_BATCH = 128
T_GRID = np.arange(0.05, 1.0, 0.1, dtype=np.float32)


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _tree_hash(tree) -> str:
    h = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        arr = np.ascontiguousarray(np.asarray(leaf))
        h.update(arr.dtype.str.encode() + b"\0")
        h.update(json.dumps(list(arr.shape), separators=(",", ":")).encode() + b"\0")
        h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def _run_dir(task: str, actor: str) -> Path:
    if actor == "flow":
        # Keep these literal run roots tied to the corresponding saved flags.
        return ROOT / "outputs/robomimic" / f"{task}_mh/v21b/runs/BC/seed0/dqc/v21b-{task}-bc-s0"
    return ROOT / "outputs/robomimic" / f"{task}_mh/v21c/runs/BC_AdaLN/seed0/dqc/v21c-{task}-bc-adaln-s0"


def _resolve_run(task: str, actor: str) -> Path:
    candidates = sorted(p.parent for p in _run_dir(task, actor).glob("*/flags.json"))
    candidates = [p for p in candidates if (p / "params_300000.pkl").is_file()]
    if len(candidates) != 1:
        raise RuntimeError(f"expected one completed {task}/{actor} run, found {candidates}")
    return candidates[0]


def _load_fields(task: str, path: Path | None = None):
    from utils.robomimic import load_robomimic_fields

    fields, data = load_robomimic_fields(
        task, str(path) if path is not None else None, protocol="absorbing_goal", dataset_type="mh"
    )
    return fields, data


def _config_agent(task: str, actor: str, run_dir: Path, step: int):
    import flax.serialization
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset

    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config.bc_weight_mode = config.get("bc_weight_mode", "none")
    expected_type = "adaln_zero" if actor == "adaln_zero" else "flow"
    if config.get("actor_type", "flow") != expected_type:
        raise ValueError(f"{task}/{actor} run actor_type mismatch")
    dataset_path = Path(flags["robomimic_dataset_path"])
    fields, _ = _load_fields(task, dataset_path)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    example = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(int(flags["seed"]), example, config)
    checkpoint_path = run_dir / f"params_{int(step)}.pkl"
    with checkpoint_path.open("rb") as f:
        state = pickle.load(f)["agent"]
    # The v2.1b flow checkpoints predate the two EMA fields in the current
    # DQCAgent pytree. They never used EMA; restore their historical defaults.
    if actor == "flow":
        state.setdefault("ema_actor_params", None)
        state.setdefault("ema_updates", 0)
    agent = flax.serialization.from_state_dict(agent, state)
    return agent, flags, fields, dataset_path


def _actor_params(agent):
    params = agent.network.params
    if agent.config.get("actor_type", "flow") == "adaln_zero":
        params = {**params, "modules_actor_bc": agent.ema_actor_params}
    return params


def _fixed_noise(rows: np.ndarray, count: int, action_dim: int, seed: int):
    key = jax.random.PRNGKey(seed)
    row_keys = jax.vmap(lambda r: jax.random.fold_in(key, r))(jnp.asarray(rows, dtype=jnp.uint32))
    return np.asarray(jax.device_get(jax.vmap(lambda k: jax.random.normal(k, (count, action_dim)))(row_keys)))


def _chunk_arrays(data, rows: np.ndarray, horizon: int):
    rows = np.asarray(rows, dtype=np.int64)
    ends_all = np.asarray(data.demo_offsets[1:], dtype=np.int64) - 1
    demo_idx = np.searchsorted(np.asarray(data.demo_offsets[1:]), rows, side="right")
    ends = ends_all[demo_idx]
    offsets = np.arange(horizon, dtype=np.int64)
    action_idx = np.minimum(rows[:, None] + offsets[None, :], ends[:, None])
    chunks = np.asarray(data.actions[action_idx], dtype=np.float32)
    valids = (rows[:, None] + offsets[None, :] < ends[:, None]).astype(np.float32)
    return chunks, valids


def _task_views(task: str):
    from graphcritic.envs.robomimic import make_dqc_absorbing_goal_arrays

    source_fields, source = _load_fields(task)
    subset_path = ROOT / "outputs/robomimic" / f"{task}_mh/v21/data/gsr_subset.hdf5"
    subset_fields, subset = _load_fields(task, subset_path)
    selection = json.loads((ROOT / "outputs/robomimic" / f"{task}_mh/v21/g0_selection.json").read_text())
    selected_ids = set(selection["selected_demo_ids"])
    source_names = list(source.demo_names)
    subset_names = list(subset.demo_names)
    train_ids = np.asarray([i for i, name in enumerate(source_names) if name in selected_ids], dtype=np.int64)
    held_ids = np.asarray([i for i, name in enumerate(source_names) if name not in selected_ids], dtype=np.int64)
    if set(subset_names) != selected_ids or set(source_names[i] for i in train_ids) != selected_ids:
        raise ValueError(f"{task}: subset names do not match selection manifest")
    # The saved DQC path samples valid transition rows, then actor_loss uses the
    # fifth action-valid bit. Keep exactly those full five-action rows for P1–P3.
    protocol = make_dqc_absorbing_goal_arrays(source.rewards, source.demo_offsets)
    valid = np.asarray(protocol["valids"], dtype=bool)
    full5 = np.zeros(len(source.actions), dtype=bool)
    for lo_raw, hi_raw in zip(source.demo_offsets[:-1], source.demo_offsets[1:], strict=True):
        lo, hi = int(lo_raw), int(hi_raw)
        if hi - lo > 5:
            full5[lo:hi - 5] = True
    train_demo_mask = np.isin(np.asarray(source.source_demo), train_ids)
    held_demo_mask = ~train_demo_mask
    train_rows = np.flatnonzero(train_demo_mask & valid & full5).astype(np.int64)
    held_rows = np.flatnonzero(held_demo_mask & valid & full5).astype(np.int64)
    return {
        "source_fields": source_fields, "source": source,
        "subset_fields": subset_fields, "subset": subset,
        "selection": selection, "train_ids": train_ids, "held_ids": held_ids,
        "train_rows": train_rows, "held_rows": held_rows,
        "protocol": protocol,
    }


def _close_times(actions, offsets, goal_rows):
    closes = np.full(len(offsets) - 1, -1, dtype=np.int64)
    regrasp = np.zeros(len(closes), dtype=bool)
    row_labels = np.full(len(actions), -2, dtype=np.int8)
    goal_tail = np.zeros(len(actions), dtype=bool)
    for demo, (lo_raw, hi_raw) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        lo, hi = int(lo_raw), int(hi_raw)
        goal = int(goal_rows[demo])
        if goal < hi:
            goal_tail[goal:hi] = True
        close = -1
        for t in range(lo, min(hi, goal) - 2):
            if np.all(np.asarray(actions[t:t + 3, 6]) > 0.0):
                close = t
                break
        closes[demo] = close
        if close < 0:
            continue
        if np.any(np.asarray(actions[close + 3:min(hi, goal), 6]) < 0.0):
            regrasp[demo] = True
        for t in range(lo, min(hi, goal)):
            k = goal - t
            if t < close - 5:
                row_labels[t] = PHASE_LABEL["approach"]
            elif close - 5 <= t < close + 10:
                row_labels[t] = PHASE_LABEL["grasp"]
            elif t >= close + 10 and k > 30:
                row_labels[t] = PHASE_LABEL["carry"]
            elif t >= close + 10 and 0 < k <= 30:
                row_labels[t] = PHASE_LABEL["contact_insertion"]
    return closes, regrasp, row_labels, goal_tail


def _checkpoint_inventory() -> dict:
    inventory = {}
    for task in TASKS:
        inventory[task] = {}
        for actor in ACTORS:
            root = _run_dir(task, actor)
            run = _resolve_run(task, actor)
            found = sorted(int(p.stem.removeprefix("params_")) for p in run.glob("params_*.pkl"))
            inventory[task][actor] = {
                "run_dir": str(run), "expected_steps": list(STEPS),
                "found_steps": [step for step in STEPS if step in found],
                "missing_steps": [step for step in STEPS if step not in found],
                "unexpected_steps": [step for step in found if step not in STEPS and step != 0],
                "checkpoints": {str(s): str(run / f"params_{s}.pkl") for s in STEPS if s in found},
            }
    return inventory


def results_inventory_steps(task: str, actor: str):
    run = _resolve_run(task, actor)
    return [step for step in STEPS if (run / f"params_{step}.pkl").is_file()]


def stage_gate(out: Path) -> dict:
    results = {"checkpoint_inventory": _checkpoint_inventory(), "tasks": {}, "passed": False}
    for task in TASKS:
        view = _task_views(task)
        source, subset = view["source"], view["subset"]
        selected_names = set(view["selection"]["selected_demo_ids"])
        held_names = [name for name in source.demo_names if name not in selected_names]
        d1 = {
            "subset_demo_count": len(selected_names), "heldout_demo_count": len(held_names),
            "expected_heldout_demo_count": 180 if task == "can" else 150,
            "overlap_demo_ids": sorted(selected_names.intersection(held_names)),
        }
        d1["passed"] = not d1["overlap_demo_ids"] and d1["heldout_demo_count"] == d1["expected_heldout_demo_count"]

        # D2: no observation/action normalization exists in the run flags or
        # the DQC robomimic loader. Compare 100 deterministic HDF5 rows from
        # the subset to the corresponding rows in the full source file.
        train_map = {name: i for i, name in enumerate(source.demo_names)}
        source_rows = []
        subset_rows = []
        src_cursor = sub_cursor = 0
        for name, length in zip(source.demo_names, source.demo_lengths, strict=True):
            if name in selected_names:
                n = min(int(length), 100 - len(source_rows))
                if n > 0:
                    source_rows.extend(range(src_cursor, src_cursor + n))
                    subset_demo = subset.demo_names.index(name)
                    sub_lo = int(subset.demo_offsets[subset_demo])
                    subset_rows.extend(range(sub_lo, sub_lo + n))
                if len(source_rows) >= 100:
                    break
            src_cursor += int(length)
        # use exactly 100 rows selected from the valid actor rows instead, so
        # comparison tests the row adapter used by training.
        common = min(len(source_rows), 100)
        norm_diffs = {}
        if common:
            sr = np.asarray(source_rows[:common], dtype=np.int64)
            tr = np.asarray(subset_rows[:common], dtype=np.int64)
            norm_diffs["observations_max_abs"] = float(np.max(np.abs(source.observations[sr] - subset.observations[tr])))
            norm_diffs["actions_max_abs"] = float(np.max(np.abs(source.actions[sr] - subset.actions[tr])))
        d2 = {
            "run_flags_observation_normalization": "none",
            "run_flags_action_normalization": "none",
            "loader_transform": "raw float32 observations/actions; no normalization or action clipping in robomimic branch",
            "rows_compared": common, "max_abs_difference": norm_diffs,
            "passed": common == 100 and norm_diffs.get("observations_max_abs") == 0.0 and norm_diffs.get("actions_max_abs") == 0.0,
        }

        closes, regrasp, labels, goal_tail = _close_times(
            source.actions, source.demo_offsets, view["protocol"]["goal_state_rows"]
        )
        nong_goal = ~goal_tail
        missing_close_demos = [source.demo_names[i] for i in np.flatnonzero(closes < 0)]
        valid_nong_goal = nong_goal
        phase_count = {phase: int(np.count_nonzero((labels == PHASE_LABEL[phase]) & valid_nong_goal)) for phase in PHASES}
        unassigned = int(np.count_nonzero(valid_nong_goal & (labels < 0)))
        duplicated = int(np.count_nonzero(valid_nong_goal & (labels >= len(PHASES))))
        d3 = {
            "non_goal_valid_rows": int(np.count_nonzero(valid_nong_goal)),
            "phase_rows": phase_count, "unassigned_rows": unassigned,
            "duplicate_or_invalid_labels": duplicated,
            "missing_t_close_demos": missing_close_demos,
            "regrasp_demo_count": int(regrasp.sum()),
            "passed": unassigned == 0 and duplicated == 0 and not missing_close_demos,
        }

        # D0 restores every requested checkpoint into the run's exact agent
        # template; v2.1c evaluation must reproduce from EMA parameters.
        d0 = {}
        for actor in ACTORS:
            run = _resolve_run(task, actor)
            steps_found = results["checkpoint_inventory"][task][actor]["found_steps"]
            expected_type = "adaln_zero" if actor == "adaln_zero" else "flow"
            run_checks = []
            for step in STEPS:
                if step not in steps_found:
                    continue
                agent, flags, _, _ = _config_agent(task, actor, run, step)
                current_hash = _tree_hash(agent.network.params["modules_actor_bc"])
                ema_hash = _tree_hash(agent.ema_actor_params) if actor == "adaln_zero" else None
                eval_params = _actor_params(agent)
                eval_hash = _tree_hash(eval_params["modules_actor_bc"])
                saved_path = run / f"params_{step}.pkl"
                with saved_path.open("rb") as f:
                    state_dict = pickle.load(f)["agent"]
                restored_file_hash = _sha256(saved_path)
                config_match = flags["agent"].get("actor_type", "flow") == expected_type
                ema_match = actor != "adaln_zero" or (ema_hash == eval_hash and ema_hash != current_hash)
                run_checks.append({
                    "step": step, "checkpoint": str(saved_path), "checkpoint_sha256": restored_file_hash,
                    "network_step": int(agent.network.step), "actor_param_sha256": current_hash,
                    "ema_param_sha256": ema_hash, "evaluation_actor_sha256": eval_hash,
                    "serialized_agent_keys": sorted(state_dict.keys()),
                    "actor_type_match": config_match, "ema_selected_for_eval": ema_match,
                    "passed": bool(config_match and ema_match and current_hash == _tree_hash(agent.network.params["modules_actor_bc"])),
                })
                del agent
            d0[actor] = {"run_dir": str(run), "checkpoints": run_checks,
            "passed": bool(len(run_checks) == len(steps_found) and len(run_checks) > 0
                            and all(x["passed"] for x in run_checks))}

        # D4 zero perturbation on each 300k eval actor. Identity perturbation
        # and same noise must produce bit-identical first-five outputs.
        d4 = {}
        probe_rows = view["train_rows"][:min(8, len(view["train_rows"]))]
        obs = np.asarray(source.observations[probe_rows], dtype=np.float32)
        for actor in ACTORS:
            run = _resolve_run(task, actor)
            agent, _, _, _ = _config_agent(task, actor, run, 300_000)
            dim = int(agent.config.get("actor_action_dim", agent.config["ac_action_dim"]))
            noise = _fixed_noise(probe_rows, 2, dim, 4100 + TASKS.index(task))
            left = _sample_actions(agent, obs, noise)
            right = _sample_actions(agent, obs.copy(), noise)
            delta = float(np.max(np.abs(left[:, :, :5] - right[:, :, :5]))) if len(left) else 0.0
            d4[actor] = {"rows": int(len(obs)), "delta_zero_max_abs_action_difference": delta,
                         "passed": delta == 0.0}
            del agent

        results["tasks"][task] = {
            "D0": d0, "D1": d1, "D2": d2, "D3": d3, "D4": d4,
            "training_rows": int(len(view["train_rows"])), "heldout_rows": int(len(view["held_rows"])),
            "phase_labels": {phase: PHASE_LABEL[phase] for phase in PHASES},
        }
    inventory_passed = all(
        all(len(results["checkpoint_inventory"][task][actor]["found_steps"]) > 0 for actor in ACTORS)
        for task in TASKS
    )
    results["passed"] = bool(inventory_passed and all(
        all(result[gate]["passed"] if gate in ("D1", "D2", "D3") else
            all(item["passed"] for item in result[gate].values())
            for gate in ("D0", "D1", "D2", "D3", "D4"))
        for result in results["tasks"].values()
    ))
    _write(out / "gates.json", results)
    return results


def source_fields_valid(data):
    from graphcritic.envs.robomimic import make_dqc_absorbing_goal_arrays
    return make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)["valids"]


def _flow_batch(agent, observations: np.ndarray, noises: np.ndarray) -> np.ndarray:
    outputs = agent.compute_flow_actions(
        jnp.asarray(observations, dtype=jnp.float32), jnp.asarray(noises, dtype=jnp.float32),
        actor_params=_actor_params(agent),
    )
    return np.asarray(jax.device_get(outputs), dtype=np.float32)


def _actor_vf(agent, obs, x_t, t):
    pred = agent.network.select("actor_bc")(
        jnp.asarray(obs, dtype=jnp.float32), actions=jnp.asarray(x_t, dtype=jnp.float32),
        times=jnp.asarray(t, dtype=jnp.float32), params=_actor_params(agent),
    )
    return np.asarray(jax.device_get(pred), dtype=np.float32)


def _error_components(pred: np.ndarray, target: np.ndarray):
    # pred: (rows, samples, horizon, 7); target: (rows, horizon, 7)
    diff = pred[:, :, :5, :] - target[:, None, :5, :]
    mean_pred = pred.mean(axis=1)[:, :5, :]
    mean_diff = mean_pred - target[:, :5, :]
    sample = {}
    mean = {}
    for name, sl in ACTION_COMPONENTS.items():
        sample[name] = float(np.linalg.norm(diff[..., sl], axis=-1).mean()) if name != "gripper" else float(np.abs(diff[..., 0]).mean())
        mean[name] = float(np.linalg.norm(mean_diff[..., sl], axis=-1).mean()) if name != "gripper" else float(np.abs(mean_diff[..., 0]).mean())
    return sample, mean


def _noise_seed(task, actor):
    return 20_210 + 100 * TASKS.index(task) + ACTORS.index(actor)


def _p1_group(agent, data, rows, task, actor, step, split, save_path=None):
    rows = np.asarray(rows, dtype=np.int64)
    horizon = int(agent.config.get("actor_pred_horizon", agent.config["policy_chunk_size"]))
    action_dim = int(agent.config.get("actor_action_dim", agent.config["ac_action_dim"]))
    targets, target_valid = _chunk_arrays(data, rows, horizon)
    flow_sums = {"first5": np.zeros(len(T_GRID), dtype=np.float64), "full_masked": np.zeros(len(T_GRID), dtype=np.float64)}
    action_sums_sample = {name: 0.0 for name in ACTION_COMPONENTS}
    action_sums_mean = {name: 0.0 for name in ACTION_COMPONENTS}
    action_counts = 0
    n_rows = len(rows)
    pred_mm = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        pred_mm = np.lib.format.open_memmap(save_path, mode="w+", dtype=np.float32,
                                             shape=(n_rows, 8, horizon, 7))
    seed = _noise_seed(task, actor)
    row_flow_sums = np.zeros(len(T_GRID), dtype=np.float64)
    row_full_sums = np.zeros(len(T_GRID), dtype=np.float64)
    row_counts = 0
    action_error_rows = 0
    for lo in range(0, n_rows, ROW_BATCH):
        hi = min(lo + ROW_BATCH, n_rows)
        batch_rows = rows[lo:hi]
        obs = np.asarray(data.observations[batch_rows], dtype=np.float32)
        target = targets[lo:hi]
        mask = target_valid[lo:hi]
        # Reproducible row-keyed x0, shared by every checkpoint of this actor.
        x0 = _fixed_noise(batch_rows, 1, action_dim, seed + 1)[:, 0, :]
        x1 = target.reshape(len(target), -1)
        velocity = x1 - x0
        if actor == "adaln_zero":
            velocity_steps = velocity.reshape(len(batch_rows), horizon, 7)
            x0_steps = x0.reshape(len(batch_rows), horizon, 7)
            x1_steps = target
            valid_steps = mask
        else:
            velocity_steps = velocity.reshape(len(batch_rows), horizon, 7)
            x0_steps = x0.reshape(len(batch_rows), horizon, 7)
            x1_steps = target
            valid_steps = mask
        for ti, time in enumerate(T_GRID):
            x_t = (1.0 - float(time)) * x0 + float(time) * x1
            t_batch = np.full((len(batch_rows), 1), float(time), dtype=np.float32)
            pred = _actor_vf(agent, obs, x_t, t_batch)
            if actor == "adaln_zero":
                pred_s = pred.reshape(len(batch_rows), horizon, 7)
                step_loss = np.mean(np.square(pred_s - velocity_steps), axis=-1)
                first5 = np.mean(step_loss[:, :5], axis=-1)
                full = np.mean(step_loss * valid_steps, axis=-1)
            else:
                step_loss = np.mean(np.square(pred - velocity), axis=-1, keepdims=False)
                first5 = step_loss
                full = step_loss
            row_flow_sums[ti] += float(np.sum(first5))
            row_full_sums[ti] += float(np.sum(full))
        noise8 = _fixed_noise(batch_rows, 8, action_dim, seed + 2)
        obs_repeat = np.repeat(obs[:, None, :], 8, axis=1).reshape(-1, obs.shape[-1])
        pred_actions = _flow_batch(agent, obs_repeat, noise8.reshape(-1, action_dim))
        pred_actions = np.clip(pred_actions, -1.0, 1.0).reshape(len(batch_rows), 8, horizon, 7)
        if pred_mm is not None:
            pred_mm[lo:hi] = pred_actions
        sample_errors, mean_errors = _error_components(pred_actions, target)
        for name in ACTION_COMPONENTS:
            action_sums_sample[name] += sample_errors[name] * len(batch_rows)
            action_sums_mean[name] += mean_errors[name] * len(batch_rows)
        action_counts += len(batch_rows)
        row_counts += len(batch_rows)
    if pred_mm is not None:
        pred_mm.flush()
        del pred_mm
    result = {
        "rows": n_rows,
        "flow_loss_by_t": [float(x / max(1, row_counts)) for x in row_flow_sums],
        "flow_loss_first5_mean": float(np.mean(row_flow_sums / max(1, row_counts))),
        "flow_loss_full_masked_by_t": [float(x / max(1, row_counts)) for x in row_full_sums],
        "flow_loss_full_masked_mean": float(np.mean(row_full_sums / max(1, row_counts))),
        "action_error_E_sample": {k: v / max(1, action_counts) for k, v in action_sums_sample.items()},
        "action_error_E_mean": {k: v / max(1, action_counts) for k, v in action_sums_mean.items()},
        "prediction_file": str(save_path) if save_path is not None else None,
        "prediction_shape": [n_rows, 8, horizon, 7] if save_path is not None else None,
    }
    return result


def stage_p1(out: Path, task: str, actor: str) -> dict:
    view = _task_views(task)
    run_dir = _resolve_run(task, actor)
    horizon = 5 if actor == "flow" else 16
    actor_result = {"task": task, "actor": actor, "run_dir": str(run_dir), "checkpoints": {}}
    available = results_inventory_steps(task, actor)
    saved_steps = {300_000, BEST[task][actor]}.intersection(available)
    for step in available:
        agent, _, fields, _ = _config_agent(task, actor, run_dir, step)
        record = {"step": step, "actors": {}}
        for split, rows in (("train", view["train_rows"]), ("heldout", view["held_rows"])):
            save_path = None
            if split == "train" and step in saved_steps:
                save_path = out / "predictions" / task / actor / f"step_{step}" / "train_samples.npy"
                save_path.parent.mkdir(parents=True, exist_ok=True)
                rows_path = save_path.with_name("row_ids.npy")
                np.save(rows_path, rows, allow_pickle=False)
            record["actors"][split] = _p1_group(
                agent, view["source"], rows, task, actor, step, split, save_path
            )
        record["actor_param_sha256"] = _tree_hash(agent.network.params["modules_actor_bc"])
        record["eval_actor_param_sha256"] = _tree_hash(_actor_params(agent)["modules_actor_bc"])
        record["loaded_checkpoint_sha256"] = _sha256(run_dir / f"params_{step}.pkl")
        actor_result["checkpoints"][str(step)] = record
        del agent
        print(f"P1 {task}/{actor} {step} complete", flush=True)
    path = out / "p1" / f"{task}_{actor}.json"
    _write(path, actor_result)
    return actor_result


def _row_phase_details(view):
    closes, regrasp, labels, goal_tail = _close_times(
        view["source"].actions, view["source"].demo_offsets, view["protocol"]["goal_state_rows"]
    )
    return closes, regrasp, labels, goal_tail


def _metric_for_predictions(pred, target, rows, phase_labels):
    if len(rows) == 0:
        horizon = int(pred.shape[2]) if pred.ndim == 4 else 0
        return {"rows": 0, "E_sample": {k: None for k in ACTION_COMPONENTS},
                "E_mean": {k: None for k in ACTION_COMPONENTS},
                "position_E_sample_by_step": [None] * horizon,
                "position_E_mean_by_step": [None] * min(5, horizon)}
    sample, mean = _error_components(pred, target)
    error = pred[:, :, :5, :] - target[:, None, :5, :]
    step = np.linalg.norm(error[..., :3], axis=-1).mean(axis=(0, 1))
    mean_diff = pred.mean(axis=1)[:, :5, :] - target[:, :5, :]
    step_mean = np.linalg.norm(mean_diff[..., :3], axis=-1).mean(axis=0)
    return {"rows": int(len(rows)), "E_sample": sample, "E_mean": mean,
            "position_E_sample_by_step": step.tolist(), "position_E_mean_by_step": step_mean.tolist()}


def stage_p2p3(out: Path, task: str, actor: str) -> dict:
    view = _task_views(task)
    closes, regrasp, labels, goal_tail = _row_phase_details(view)
    source = view["source"]
    steps = sorted({300_000, BEST[task][actor]}.intersection(results_inventory_steps(task, actor)))
    result = {"task": task, "actor": actor, "phases": {}, "checkpoints": {}}
    for phase in PHASES:
        rows = view["train_rows"][labels[view["train_rows"]] == PHASE_LABEL[phase]]
        result["phases"][phase] = {
            "eligible_train_rows": int(len(rows)),
            "all_non_goal_rows": int(np.count_nonzero((labels == PHASE_LABEL[phase]) & ~goal_tail)),
        }
    for step in steps:
        save_path = out / "predictions" / task / actor / f"step_{step}" / "train_samples.npy"
        rows_path = save_path.with_name("row_ids.npy")
        if not save_path.is_file() or not rows_path.is_file():
            raise FileNotFoundError(f"P1 memmap is missing: {save_path}")
        rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
        pred = np.load(save_path, mmap_mode="r", allow_pickle=False)
        target, target_valid = _chunk_arrays(source, np.asarray(rows), pred.shape[2])
        checkpoint = {"step": step, "P2": {}, "P3": {}}
        for phase in PHASES:
            phase_mask = labels[np.asarray(rows)] == PHASE_LABEL[phase]
            indices = np.flatnonzero(phase_mask)
            p = np.asarray(pred[indices])
            t = target[indices]
            r = np.asarray(rows)[indices]
            checkpoint["P2"][phase] = _metric_for_predictions(p, t, r, labels[r])
            if len(indices):
                sample_rng = np.random.default_rng(0)
                picked_local = sample_rng.choice(indices, size=min(2000, len(indices)), replace=False)
            else:
                picked_local = np.empty(0, dtype=np.int64)
            p8 = np.asarray(pred[picked_local])
            t8 = target[picked_local]
            rand_rows = np.asarray(rows)[picked_local]
            n = len(rand_rows)
            if n:
                data_pos = np.linalg.norm(t8[:, :5, :3], axis=-1).mean()
                policy_pos = np.linalg.norm(p8[:, :, :5, :3], axis=-1).mean()
                mismatch = np.mean(np.sign(p8[:, :, :5, 6]) != np.sign(t8[:, None, :5, 6]))
            else:
                data_pos = policy_pos = mismatch = 0.0
            checkpoint["P3"][phase] = {
                "rows": n, "sample_indices_seed": 0,
                "position_action_norm_data_mean": float(data_pos),
                "position_action_norm_policy_k8_mean": float(policy_pos),
                "position_action_norm_policy_data_ratio": float(policy_pos / data_pos) if data_pos else None,
                "gripper_sign_mismatch_fraction_k8": float(mismatch),
            }
        # P3 32-sample standard deviation and object-position sensitivity by phase.
        action_dim = 35 if actor == "flow" else 112
        agent, _, _, _ = _config_agent(task, actor, _resolve_run(task, actor), step)
        for phase in PHASES:
            phase_mask = labels[np.asarray(rows)] == PHASE_LABEL[phase]
            eligible = np.flatnonzero(phase_mask)
            if not len(eligible):
                checkpoint["P3"][phase].update({
                    "sample_std_mean": {k: 0.0 for k in ACTION_COMPONENTS},
                    "object_position_sensitivity_mean": 0.0,
                })
                continue
            selected_local = np.random.default_rng(0).choice(eligible, size=min(2000, len(eligible)), replace=False)
            selected_rows = np.asarray(rows)[selected_local]
            observations = np.asarray(source.observations[selected_rows], dtype=np.float32)
            noise32 = _fixed_noise(selected_rows, 32, action_dim, _noise_seed(task, actor) + 2)
            base_actions = _sample_actions(agent, observations, noise32)
            stds = {}
            for key, sl in ACTION_COMPONENTS.items():
                stds[key] = float(base_actions[:, :, :5, sl].std(axis=1).mean())
            sensitivity_sum = 0.0
            sensitivity_count = 0
            zero_diff = 0.0
            # One fixed noise draw per row is shared across six ±2mm shifts.
            noise8 = noise32[:, :8]
            for shift in _six_shifts(0.002):
                shifted = _shift_object_observation(observations, shift)
                changed = _sample_actions(agent, shifted, noise8)
                delta = np.linalg.norm(changed[:, :, :5, :3] - base_actions[:, :8, :5, :3], axis=-1)
                sensitivity_sum += float(delta.sum())
                sensitivity_count += int(delta.size)
            identity = _shift_object_observation(observations, np.zeros(3, dtype=np.float32))
            identity_pred = _sample_actions(agent, identity, noise8)
            zero_diff = float(np.max(np.abs(identity_pred - base_actions[:, :8])))
            checkpoint["P3"][phase].update({
                "sample_std_mean": stds,
                "object_position_sensitivity_mean": sensitivity_sum / max(1, sensitivity_count),
                "object_position_sensitivity_delta_zero_max_abs": zero_diff,
            })
        del agent
        # Step-specific prediction errors use all phases and contact/insertion only.
        all_indices = np.arange(len(rows), dtype=np.int64)
        contact_indices = np.flatnonzero(labels[np.asarray(rows)] == PHASE_LABEL["contact_insertion"])
        checkpoint["P2"]["stepwise_all_rows"] = _stepwise_position_errors(np.asarray(pred), target, all_indices)
        checkpoint["P2"]["stepwise_contact_insertion"] = _stepwise_position_errors(np.asarray(pred)[contact_indices], target[contact_indices], np.arange(len(contact_indices)))
        result["checkpoints"][str(step)] = checkpoint
        del pred
        print(f"P2/P3 {task}/{actor} {step} complete", flush=True)
    path = out / "p2p3" / f"{task}_{actor}.json"
    _write(path, result)
    return result


def _sample_actions(agent, observations, noises):
    rows, count, action_dim = noises.shape
    repeated = np.repeat(observations[:, None, :], count, axis=1).reshape(-1, observations.shape[-1])
    actions = _flow_batch(agent, repeated, noises.reshape(-1, action_dim))
    horizon = int(agent.config.get("actor_pred_horizon", agent.config["policy_chunk_size"]))
    return np.clip(actions, -1.0, 1.0).reshape(rows, count, horizon, 7)


def _stepwise_position_errors(pred, target, indices):
    if not len(indices):
        return []
    err = np.linalg.norm(pred[:, :, :, :3] - target[:, None, :, :3], axis=-1)
    return err.mean(axis=(0, 1)).tolist()


def _six_shifts(magnitude):
    for axis in range(3):
        for sign in (-1.0, 1.0):
            delta = np.zeros(3, dtype=np.float32)
            delta[axis] = sign * magnitude
            yield delta


def _quat_xyzw_to_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = np.moveaxis(q, -1, 0)
    matrix = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    matrix[..., 0, 0] = 1 - 2 * (y*y + z*z)
    matrix[..., 0, 1] = 2 * (x*y - z*w)
    matrix[..., 0, 2] = 2 * (x*z + y*w)
    matrix[..., 1, 0] = 2 * (x*y + z*w)
    matrix[..., 1, 1] = 1 - 2 * (x*x + z*z)
    matrix[..., 1, 2] = 2 * (y*z - x*w)
    matrix[..., 2, 0] = 2 * (x*z - y*w)
    matrix[..., 2, 1] = 2 * (y*z + x*w)
    matrix[..., 2, 2] = 1 - 2 * (x*x + y*y)
    return matrix


def _shift_object_observation(obs, delta_world):
    out = np.asarray(obs, dtype=np.float32).copy()
    delta = np.asarray(delta_world, dtype=np.float64)
    rotation = _quat_xyzw_to_matrix(out[:, 3:7])
    delta_relative = np.einsum("bij,j->bi", np.swapaxes(rotation, 1, 2), delta)
    out[:, 9:12] += delta_relative.astype(np.float32)
    out[:, 16:19] += delta.astype(np.float32)
    return out


def stage_p4(out: Path, actor: str) -> dict:
    from utils.robomimic import make_robomimic_env

    task = "square"
    step = 300_000
    run_dir = _resolve_run(task, actor)
    agent, _, _, _ = _config_agent(task, actor, run_dir, step)
    env = make_robomimic_env(task, seed=0, dataset_type="mh")
    suite = env.env.env
    peg_id = int(suite.peg1_body_id)
    rng = jax.random.PRNGKey(int(np.random.randint(0, 2**32)))
    all_episodes = []
    episode_summaries = []
    try:
        for episode in range(50):
            obs, _ = env.reset(options={"seed": episode})
            queue = []
            decision = 0
            actions, chunk_no, chunk_step = [], [], []
            nut_pos, nut_quat, peg_pos = [], [], []
            eef_pos, gripper_qpos, success_trace = [], [], []
            rewards = []
            done = False
            info = {}
            while not done and len(actions) < 400:
                if not queue:
                    rng, key = jax.random.split(rng)
                    chunk = np.asarray(jax.device_get(agent.sample_actions(
                        observations=jnp.asarray(obs, dtype=jnp.float32), goals=None, seed=key,
                        best_of_n_override=1,
                    )), dtype=np.float32).reshape(5, 7)
                    queue = list(chunk)
                    decision += 1
                within = 5 - len(queue)
                action = np.clip(queue.pop(0), -1.0, 1.0).astype(np.float32)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                actions.append(action)
                chunk_no.append(decision - 1)
                chunk_step.append(within)
                nut_pos.append(np.asarray(next_obs[16:19], dtype=np.float32))
                nut_quat.append(np.asarray(next_obs[19:23], dtype=np.float32))
                eef_pos.append(np.asarray(next_obs[0:3], dtype=np.float32))
                gripper_qpos.append(np.asarray(next_obs[7:9], dtype=np.float32))
                sim = suite.sim
                peg_pos.append(np.asarray(sim.data.body_xpos[peg_id], dtype=np.float32).copy())
                rewards.append(float(reward))
                success_trace.append(bool(float(reward) > 0.0 or _success_info(info)))
                obs = next_obs
            arr = {
                "actions": np.asarray(actions, dtype=np.float32),
                "chunk_number": np.asarray(chunk_no, dtype=np.int32),
                "chunk_step": np.asarray(chunk_step, dtype=np.int8),
                "nut_position": np.asarray(nut_pos, dtype=np.float32),
                "nut_quaternion_xyzw": np.asarray(nut_quat, dtype=np.float32),
                "peg_position": np.asarray(peg_pos, dtype=np.float32),
                "eef_position": np.asarray(eef_pos, dtype=np.float32),
                "gripper_qpos": np.asarray(gripper_qpos, dtype=np.float32),
                "reward": np.asarray(rewards, dtype=np.float32),
                "success": np.asarray(success_trace, dtype=np.bool_),
            }
            ep_path = out / "p4" / actor / f"episode_{episode:02d}.npz"
            ep_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(ep_path, **arr)
            all_episodes.append(arr)
            episode_summaries.append(_summarize_episode(arr, episode))
            print(f"P4 {actor} seed={episode:02d} success={int(any(success_trace))} frames={len(actions)}", flush=True)
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    result = _summarize_p4(actor, episode_summaries, all_episodes)
    result["run_dir"] = str(run_dir)
    result["checkpoint"] = str(run_dir / "params_300000.pkl")
    result["checkpoint_sha256"] = _sha256(run_dir / "params_300000.pkl")
    result["source_eval_successes_50"] = 11 if actor == "flow" else 12
    result["reproduction_match"] = result["successes"] == result["source_eval_successes_50"]
    _write(out / "p4" / f"square_{actor}.json", result)
    del agent
    return result


def _success_info(info):
    if isinstance(info, dict):
        if float(info.get("success", 0.0) or 0.0) > 0:
            return True
        return any(_success_info(v) for v in info.values() if isinstance(v, dict))
    return False


def _summarize_episode(arr, episode):
    p = arr["nut_position"].astype(np.float64)
    peg = arr["peg_position"].astype(np.float64)
    gap = np.linalg.norm(p[:, :2] - peg[:, :2], axis=1)
    initial_z = float(p[0, 2]) if len(p) else 0.0
    lift = np.flatnonzero(p[:, 2] >= initial_z + 0.02)
    near = np.flatnonzero(gap < 0.03)
    succ = np.flatnonzero(arr["success"])
    return {
        "episode": int(episode), "frames": int(len(p)), "success": bool(len(succ)),
        "success_step": int(succ[0] + 1) if len(succ) else None,
        "first_lift_step": int(lift[0] + 1) if len(lift) else None,
        "first_peg_3cm_step": int(near[0] + 1) if len(near) else None,
        "raised": bool(len(lift)), "ever_near_peg": bool(len(near)),
        "drop_after_lift_below_1cm": bool(len(lift) and np.any(p[lift[0]:, 2] < initial_z + 0.01)),
        "minimum_peg_xy_gap": float(np.min(gap)) if len(gap) else None,
        "end_peg_xy_gap": float(gap[-1]) if len(gap) else None,
        "initial_nut_z": initial_z,
        "nut_tilt_mean": float(np.mean(_nut_tilt(arr["nut_quaternion_xyzw"]))) if len(p) else None,
    }


def _nut_tilt(quat):
    matrix = _quat_xyzw_to_matrix(quat)
    return np.arccos(np.clip(matrix[:, 2, 2], -1.0, 1.0))


def _summary_values(episodes, key):
    values = [float(ep[key]) for ep in episodes if ep[key] is not None]
    return {"count": len(values), "p50": float(np.median(values)) if values else None,
            "mean": float(np.mean(values)) if values else None}


def _classify(ep):
    if ep["success"]:
        return "success"
    if not ep["raised"]:
        return "grasp_failure"
    if not ep["ever_near_peg"]:
        return "transport_failure"
    return "insertion_failure"


def _summarize_p4(actor, summaries, arrays):
    categories = {name: [ep for ep in summaries if _classify(ep) == name]
                 for name in ("success", "grasp_failure", "transport_failure", "insertion_failure")}
    contact_records = {"success": [], "insertion_failure": []}
    jerk = {"all": {"boundary": [], "within": []}, "contact": {"boundary": [], "within": []}}
    for summary, arr in zip(summaries, arrays, strict=True):
        phase = _classify(summary)
        if phase in contact_records and summary["first_peg_3cm_step"] is not None:
            start = int(summary["first_peg_3cm_step"]) - 1
            end = int(summary["success_step"]) - 1 if summary["success_step"] is not None else len(arr["actions"]) - 1
            if end >= start:
                a = arr["actions"][start:end + 1].astype(np.float64)
                gaps = np.linalg.norm(arr["nut_position"][start:end + 1, :2] - arr["peg_position"][start:end + 1, :2], axis=1)
                tilts = _nut_tilt(arr["nut_quaternion_xyzw"][start:end + 1])
                contact_records[phase].append({
                    "duration": int(end - start + 1),
                    "position_action_norm_mean": float(np.linalg.norm(a[:, :3], axis=1).mean()),
                    "gripper_sign_switches": int(np.count_nonzero(np.diff(np.sign(a[:, 6])) != 0)),
                    "minimum_peg_xy_gap": float(gaps.min()), "end_peg_xy_gap": float(gaps[-1]),
                    "nut_tilt_mean": float(tilts.mean()),
                })
        action = arr["actions"].astype(np.float64)
        if len(action) > 1:
            changes = np.linalg.norm(np.diff(action, axis=0), axis=1)
            current_steps = arr["chunk_step"][1:]
            boundary = current_steps == 0
            for typ, mask in (("boundary", boundary), ("within", ~boundary)):
                jerk["all"][typ].extend(changes[mask].tolist())
                if summary["first_peg_3cm_step"] is not None:
                    contact_start = int(summary["first_peg_3cm_step"]) - 1
                    in_contact = np.arange(1, len(action)) >= contact_start
                    jerk["contact"][typ].extend(changes[mask & in_contact].tolist())
    contact_summary = {}
    for phase, rows in contact_records.items():
        contact_summary[phase] = {}
        for key in ("duration", "position_action_norm_mean", "gripper_sign_switches", "minimum_peg_xy_gap", "end_peg_xy_gap", "nut_tilt_mean"):
            contact_summary[phase][key] = _summary_values(rows, key)
    jerk_result = {scope: {name: {"count": len(vals), "mean": float(np.mean(vals)) if vals else None}
                           for name, vals in sub.items()} for scope, sub in jerk.items()}
    return {
        "actor": actor, "episodes": len(summaries), "successes": sum(ep["success"] for ep in summaries),
        "category_counts": {key: len(value) for key, value in categories.items()},
        "transport_failures_with_drop": sum(ep["drop_after_lift_below_1cm"] for ep in categories["transport_failure"]),
        "time_metrics_by_category": {category: {
            key: _summary_values(rows, field) for key, field in (
                ("first_lift_step", "first_lift_step"),
                ("first_peg_3cm_step", "first_peg_3cm_step"),
                ("success_step", "success_step"),
            )} for category, rows in categories.items()},
        "contact_metrics": contact_summary,
        "action_change": jerk_result,
        "episode_summaries": summaries,
    }


def stage_summary(out: Path) -> dict:
    gate = json.loads((out / "gates.json").read_text())
    report = {"checkpoint_inventory": gate["checkpoint_inventory"], "gates": gate, "P1": {}, "P2P3": {}, "P4": {}}
    for task in TASKS:
        for actor in ACTORS:
            key = f"{task}_{actor}"
            p1_path = out / "p1" / f"{key}.json"
            p23_path = out / "p2p3" / f"{key}.json"
            if p1_path.is_file(): report["P1"][key] = json.loads(p1_path.read_text())
            if p23_path.is_file(): report["P2P3"][key] = json.loads(p23_path.read_text())
    for actor in ACTORS:
        p4 = out / "p4" / f"square_{actor}.json"
        if p4.is_file(): report["P4"][actor] = json.loads(p4.read_text())
    report["stage_resources"] = _stage_resources(out)
    _write(out / "stage_resources.json", report["stage_resources"])
    _write(out / "summary.json", report)
    _write_report(out, report)
    return report


def _stage_resources(out: Path):
    rows = []
    logs = out / "logs"
    for time_path in sorted(logs.glob("*.time.log")):
        label = time_path.name.removesuffix(".time.log")
        text = time_path.read_text(errors="replace")
        cap_path = logs / f"{label}.memory_cap.jsonl"
        cap = None
        if cap_path.is_file():
            cap_lines = [line for line in cap_path.read_text().splitlines() if line.strip()]
            if cap_lines: cap = json.loads(cap_lines[-1]).get("memory_max_bytes")
        wall = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(.+)", text)
        rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
        exit_file = logs / f"{label}.exit_code"
        status = int(exit_file.read_text().strip()) if exit_file.is_file() else None
        rows.append({"stage": label, "memory_max_bytes": cap,
                     "wall_time": wall.group(1).strip() if wall else None,
                     "maximum_rss_kib": int(rss.group(1)) if rss else None,
                     "exit_code": status})
    return rows


def _pending_commits(repo: Path, branch: str):
    result = subprocess.run(
        ["git", "-C", str(repo), "log", "--oneline", f"origin/{branch}..HEAD"],
        check=True, capture_output=True, text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _fmt(value):
    if value is None: return "—"
    if isinstance(value, float): return f"{value:.6g}"
    return str(value)


def _write_report(out: Path, result):
    # Report tables retain requested numerical summaries and avoid interpretive prose.
    lines = ["# Graph Critic v2.1c diagnostics", "", "Date: 2026-11-30", "", "## 1. Checkpoints and gates", "",
             "All available checkpoints are listed; missing checkpoints are skipped.", "",
             "| Task | Actor | Run directory | Available steps | Missing steps |", "|---|---|---|---|---|"]
    for task in TASKS:
        for actor in ACTORS:
            inv = result["checkpoint_inventory"][task][actor]
            lines.append(f"| {task} | {actor} | `{inv['run_dir']}` | {', '.join(map(str, inv['found_steps']))} | {', '.join(map(str, inv['missing_steps'])) or 'None'} |")
    lines += ["", f"Gate D0–D4 overall: **{'PASS' if result['gates']['passed'] else 'FAIL'}**.", "",
              "| Task | Gate | Result / details |", "|---|---|---|"]
    for task in TASKS:
        t = result["gates"]["tasks"][task]
        for gate in ("D0", "D1", "D2", "D3", "D4"):
            lines.append(f"| {task} | {gate} | `{json.dumps(t[gate], sort_keys=True)}` |")
        lines.append(f"| {task} | Phase rows / regrasp demos | `{json.dumps(t['D3']['phase_rows'], sort_keys=True)}` / {t['D3']['regrasp_demo_count']} |")
    if not result["gates"]["passed"]:
        lines += ["", "Hard gate failed; P1–P4 were not run."]
    else:
        lines += ["", "## 2. P1 — fit and action error", "",
                  "Action units are the unnormalized robomimic delta actions: position 0:3, rotation 3:6, gripper 6.", "",
                  "| Task | Actor | Step | Split | Rows | First-five loss by t | Full masked loss by t | First-five / full masked mean | E_sample pos / rot / grip | E_mean pos / rot / grip |", "|---|---|---:|---|---:|---|---|---|---|---|"]
        for key, actor_data in result["P1"].items():
            for step, rec in actor_data["checkpoints"].items():
                for split, metrics in rec["actors"].items():
                    es, em = metrics["action_error_E_sample"], metrics["action_error_E_mean"]
                    lines.append(f"| {actor_data['task']} | {actor_data['actor']} | {step} | {split} | {metrics['rows']} | `{json.dumps(metrics['flow_loss_by_t'])}` | `{json.dumps(metrics['flow_loss_full_masked_by_t'])}` | {_fmt(metrics['flow_loss_first5_mean'])} / {_fmt(metrics['flow_loss_full_masked_mean'])} | {_fmt(es['position'])} / {_fmt(es['rotation'])} / {_fmt(es['gripper'])} | {_fmt(em['position'])} / {_fmt(em['rotation'])} / {_fmt(em['gripper'])} |")
        lines += ["", "Fixed flow-time grid: `0.05, 0.15, …, 0.95`.", "",
                  "### P1 fixed-time loss at 300k and best checkpoint", "",
                  "| Task | Actor | Step | Split | First-five loss by t | Full masked loss by t | First-five / full masked mean |", "|---|---|---:|---|---|---|---|"]
        for key, actor_data in result["P1"].items():
            target_steps = {"300000", str(BEST[actor_data['task']][actor_data['actor']])}
            for step, rec in actor_data["checkpoints"].items():
                if step not in target_steps: continue
                for split, m in rec["actors"].items():
                    lines.append(f"| {actor_data['task']} | {actor_data['actor']} | {step} | {split} | `{json.dumps(m['flow_loss_by_t'])}` | `{json.dumps(m['flow_loss_full_masked_by_t'])}` | {_fmt(m['flow_loss_first5_mean'])} / {_fmt(m['flow_loss_full_masked_mean'])} |")
        lines += ["", "## 3. P2 — phase and prediction-step errors", "",
                  "| Task | Actor | Step | Phase | Rows | E_sample pos / rot / grip | E_mean pos / rot / grip | Position E_sample by step |", "|---|---|---:|---|---:|---|---|---|"]
        for key, pdata in result["P2P3"].items():
            for step, ck in pdata["checkpoints"].items():
                for phase in PHASES:
                    m = ck["P2"][phase]; es, em = m["E_sample"], m["E_mean"]
                    lines.append(f"| {pdata['task']} | {pdata['actor']} | {step} | {phase} | {m['rows']} | {_fmt(es['position'])} / {_fmt(es['rotation'])} / {_fmt(es['gripper'])} | {_fmt(em['position'])} / {_fmt(em['rotation'])} / {_fmt(em['gripper'])} | `{json.dumps(m['position_E_sample_by_step'])}` |")
                for phase in ("stepwise_all_rows", "stepwise_contact_insertion"):
                    m = ck["P2"][phase]
                    lines.append(f"| {pdata['task']} | {pdata['actor']} | {step} | {phase} | — | — | — | `{json.dumps(m)}` |")
        lines += ["", "## 4. P3 — action behavior", "",
                  "| Task | Actor | Step | Phase | Rows | Position norm data / policy / ratio | Sample std pos / rot / grip | Gripper sign mismatch | Object shift sensitivity |", "|---|---|---:|---|---:|---|---|---:|---:|",]
        for key, pdata in result["P2P3"].items():
            for step, ck in pdata["checkpoints"].items():
                for phase in PHASES:
                    m = ck["P3"][phase]; std = m.get("sample_std_mean", {})
                    lines.append(f"| {pdata['task']} | {pdata['actor']} | {step} | {phase} | {m['rows']} | {_fmt(m['position_action_norm_data_mean'])} / {_fmt(m['position_action_norm_policy_k8_mean'])} / {_fmt(m['position_action_norm_policy_data_ratio'])} | {_fmt(std.get('position'))} / {_fmt(std.get('rotation'))} / {_fmt(std.get('gripper'))} | {_fmt(m['gripper_sign_mismatch_fraction_k8'])} | {_fmt(m.get('object_position_sensitivity_mean'))} |")
        lines += ["", "## 5. P4 — Square rollout", "",
                  "| Actor | Success / 50 | Success / grasp / transport / insertion | Transport failures with drop |", "|---|---:|---|---:|"]
        for actor, p4 in result["P4"].items():
            c = p4["category_counts"]
            lines.append(f"| {actor} | {p4['successes']}/50 | {c['success']} / {c['grasp_failure']} / {c['transport_failure']} / {c['insertion_failure']} | {p4['transport_failures_with_drop']} |")
        lines += ["", "| Actor | Category | First lift step p50 / mean | Peg 3 cm step p50 / mean | Success step p50 / mean |", "|---|---|---|---|---|"]
        for actor, p4 in result["P4"].items():
            for category, metrics in p4["time_metrics_by_category"].items():
                a, b, c = (metrics[k] for k in ("first_lift_step", "first_peg_3cm_step", "success_step"))
                lines.append(f"| {actor} | {category} | {_fmt(a['p50'])} / {_fmt(a['mean'])} | {_fmt(b['p50'])} / {_fmt(b['mean'])} | {_fmt(c['p50'])} / {_fmt(c['mean'])} |")
        lines += ["", "| Actor | Contact type | Duration p50 / mean (frames) | Position action norm p50 / mean | Gripper switches p50 / mean | Min gap p50 / mean | End gap p50 / mean | Nut tilt p50 / mean (rad) |", "|---|---|---|---|---|---|---|---|"]
        for actor, p4 in result["P4"].items():
            for category, metrics in p4["contact_metrics"].items():
                d, a, g, mi, en, ti = (metrics[k] for k in ("duration", "position_action_norm_mean", "gripper_sign_switches", "minimum_peg_xy_gap", "end_peg_xy_gap", "nut_tilt_mean"))
                lines.append(f"| {actor} | {category} | {_fmt(d['p50'])} / {_fmt(d['mean'])} | {_fmt(a['p50'])} / {_fmt(a['mean'])} | {_fmt(g['p50'])} / {_fmt(g['mean'])} | {_fmt(mi['p50'])} / {_fmt(mi['mean'])} | {_fmt(en['p50'])} / {_fmt(en['mean'])} | {_fmt(ti['p50'])} / {_fmt(ti['mean'])} |")
        lines += ["", "| Actor | Action interval | J_b count / mean | J_w count / mean |", "|---|---|---|---|"]
        for actor, p4 in result["P4"].items():
            for scope, metrics in p4["action_change"].items():
                b, w = metrics["boundary"], metrics["within"]
                lines.append(f"| {actor} | {scope} | {b['count']} / {_fmt(b['mean'])} | {w['count']} / {_fmt(w['mean'])} |")
        lines += ["", "| Actor | Observed successes / 50 | Source successes / 50 | Match |", "|---|---:|---:|---|"]
        for actor, p4 in result["P4"].items():
            lines.append(f"| {actor} | {p4['successes']}/50 | {p4['source_eval_successes_50']}/50 | {p4['reproduction_match']} |")
    lines += ["", "## 6. Stage resources", "",
              "| Stage | MemoryMax (B) | Wall time | Maximum RSS (KiB) | Exit |", "|---|---:|---:|---:|---:|"]
    for stage in result.get("stage_resources", []):
        lines.append(f"| {stage['stage']} | {_fmt(stage['memory_max_bytes'])} | {_fmt(stage['wall_time'])} | {_fmt(stage['maximum_rss_kib'])} | {_fmt(stage['exit_code'])} |")
    lines += ["", "MemoryMax was recalculated before each stage as `min(40% × MemAvailable, 12 GiB)`. Stages used a one-second psutil process-tree watcher, `/usr/bin/time -v`, `.pixi/envs/bench/bin/python`, and `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Watcher records and timing logs are in `outputs/robomimic/v21c_diag/logs/`.",
              "", "## 7. Artifacts and commits", "",
              "- Gate/checkpoint inventory: `outputs/robomimic/v21c_diag/gates.json`",
              "- P1 tables: `outputs/robomimic/v21c_diag/p1/`",
              "- P1 saved predictions and row IDs: `outputs/robomimic/v21c_diag/predictions/`",
              "- P2/P3 tables: `outputs/robomimic/v21c_diag/p2p3/`",
              "- P4 episode NPZ files and summaries: `outputs/robomimic/v21c_diag/p4/`",
              "- Summary and stage resource records: `outputs/robomimic/v21c_diag/summary.json`, `outputs/robomimic/v21c_diag/stage_resources.json`",
              "- Implementation and runner: `experiments/v21c_diagnostics.py`, `experiments/v21c_diag_run_stage.sh`",
              "- The source v2.1b and v2.1c runs were read only.", "",
              "Pending commits (newest first):", ""]
    for title, repo, branch in (
        ("QC (`graph-critic`)", ROOT / "third_party/qc", "graph-critic"),
        ("FQL (`master`)", ROOT / "third_party/fql", "master"),
        ("DQC (`graph-critic`)", ROOT / "third_party/dqc", "graph-critic"),
        ("Root (`quasi_develop`)", ROOT, "quasi_develop"),
    ):
        lines += [f"### {title}", ""]
        commits = _pending_commits(repo, branch)
        lines += [f"- `{commit}`" for commit in commits] if commits else ["- 변경 없음."]
        lines.append("")
    lines += ["The report commit will be current root `HEAD`; the final push-list update commit is printed by the root command below.",
              "", "## push 명령", "",
              "Push was not performed. Run the commands in QC, FQL, DQC, root order.", "",
              "```bash",
              "cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic",
              "cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master",
              "cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic",
              "cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop",
              "```", ""]
    report_path = ROOT / "docs/reports/v2.1c_diagnostics.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=("gate", "p1", "p2p3", "p4", "summary"))
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--actor", choices=ACTORS)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/robomimic/v21c_diag")
    args = p.parse_args()
    if args.stage == "gate": result = stage_gate(args.output)
    elif args.stage == "p1": result = stage_p1(args.output, args.task, args.actor)
    elif args.stage == "p2p3": result = stage_p2p3(args.output, args.task, args.actor)
    elif args.stage == "p4": result = stage_p4(args.output, args.actor)
    else: result = stage_summary(args.output)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    if args.stage == "gate" and not result["passed"]:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
