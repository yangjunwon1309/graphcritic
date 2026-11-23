#!/usr/bin/env python3
"""Can MG data gates, d_theta/graph targets, and v2.0v held-out analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from experiments.v19_memory import RSSWatch
from graphcritic.bridges.robomimic_events import (
    WINDOW, object_cell, object_world_pose, object_world_pose_from_block,
)
from graphcritic.envs.robomimic import load_robomimic_mg, make_dqc_absorbing_goal_arrays

GAMMA = 0.995
H_GRAPH = 5
H_TD = 25
DATASET = Path.home() / ".robomimic/can/mg/low_dim_sparse_v15.hdf5"
OUT = ROOT / "outputs/robomimic/can_mg/v20w"
CACHE = OUT / "data"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(array: np.ndarray) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def _write_memmap(path: Path, value: np.ndarray) -> np.memmap:
    array = np.asarray(value)
    result = np.lib.format.open_memmap(path, mode="w+", dtype=array.dtype, shape=array.shape)
    result[...] = array
    result.flush()
    return result


def _first_move(obs: np.ndarray) -> int | None:
    pose = object_world_pose(obs)
    for end in range(1 + WINDOW, len(pose)):
        if np.linalg.norm(pose[end, :3] - pose[end - WINDOW, :3]) >= 0.005:
            return end
    return None


def _success_by_demo(data) -> np.ndarray:
    return np.asarray([
        np.any(np.asarray(data.rewards[int(lo):int(hi)]) > 0.0)
        for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])
    ], dtype=np.bool_)


def _save_protocol_arrays(data, success: np.ndarray) -> dict[str, np.ndarray]:
    arrays = make_dqc_absorbing_goal_arrays(
        data.rewards, data.demo_offsets, success_by_demo=success
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    mapped = {}
    for key in ("masks", "terminals", "valids"):
        mapped[key] = _write_memmap(CACHE / f"{key}.npy", arrays[key])
    return {**arrays, **mapped}


def _g0_reset_gate(data, success: np.ndarray, limit: int = 20) -> dict:
    from robomimic.utils import env_utils as EnvUtils
    from robomimic.utils import file_utils as FileUtils
    from robomimic.utils import obs_utils as ObsUtils

    ObsUtils.initialize_obs_modality_mapping_from_dict({
        "low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]
    })
    env_meta = FileUtils.get_env_metadata_from_dataset(str(data.path))
    env = EnvUtils.create_env_from_metadata(env_meta=env_meta, render=False, render_offscreen=False)
    result = []
    try:
        with h5py.File(data.path, "r") as source:
            selected = np.flatnonzero(success)[:limit]
            for demo_id in selected:
                lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
                hit = int(np.flatnonzero(data.rewards[lo:hi] > 0.0)[0])
                group = source[f"data/{data.demo_names[demo_id]}"]
                states = group["states"]
                model = group.attrs.get("model_file")
                ep_meta = group.attrs.get("ep_meta")
                if isinstance(model, bytes):
                    model = model.decode("utf-8")
                if isinstance(ep_meta, bytes):
                    ep_meta = ep_meta.decode("utf-8")
                payload_base = {}
                if model is not None:
                    payload_base["model"] = model
                if ep_meta is not None:
                    payload_base["ep_meta"] = ep_meta

                def check(index: int) -> bool:
                    payload = {"states": np.asarray(states[index]), **payload_base}
                    env.reset_to(payload)
                    wrapped = getattr(env, "env", env)
                    checker = getattr(wrapped, "_check_success", None)
                    if callable(checker):
                        return bool(checker())
                    reward_fn = getattr(wrapped, "reward", None)
                    if callable(reward_fn):
                        return bool(float(reward_fn()) > 0.0)
                    raise RuntimeError("Can MG env exposes no success predicate")

                at_j, at_goal = check(hit), check(hit + 1)
                result.append({
                    "demo": data.demo_names[int(demo_id)], "j_star": hit,
                    "success_at_j": at_j, "success_at_j_plus_1": at_goal,
                    "passed": (not at_j) and at_goal,
                })
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    return {"sampled_success_demos": len(result), "rows": result,
            "passed": len(result) == limit and all(row["passed"] for row in result)}


def _actual_sampler_g2(data, success: np.ndarray, cache_dir: Path) -> dict:
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.datasets import CSingleDataset, Dataset
    from utils.robomimic import load_robomimic_fields

    fields, loaded = load_robomimic_fields(
        "can", str(data.path), protocol="absorbing_goal", dataset_type="mg", cache_dir=str(cache_dir)
    )
    output = {}
    goal_rows = np.asarray([
        (int(np.flatnonzero(data.rewards[int(lo):int(hi)] > 0.0)[0]) + int(lo) + 1)
        if success[i] else -1
        for i, (lo, hi) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:]))
    ], dtype=np.int64)
    for horizon in (H_TD, H_GRAPH):
        config = {"backup_horizon": horizon, "discount": GAMMA,
                  "critic_mode": "td", "policy_chunk_size": 5}
        view = CSingleDataset(Dataset.create(**fields), config, robomimic_absorbing_goals=True)
        n = len(data.observations)
        ks, targets, masks, critic_valid = [], [], [], []
        for lo in range(0, n, 4096):
            hi = min(n, lo + 4096)
            rows = np.arange(lo, hi, dtype=np.int64)
            batch = view.sample(len(rows), idxs=rows)
            demo = np.asarray(data.source_demo[rows], dtype=np.int64)
            k = np.full(len(rows), horizon + 1, dtype=np.int32)
            positive = success[demo]
            k[positive] = np.maximum(0, goal_rows[demo[positive]] - rows[positive]).astype(np.int32)
            ks.append(k)
            targets.append(np.asarray(batch["high_value_rewards"], dtype=np.float32))
            masks.append(np.asarray(batch["high_value_masks"], dtype=np.float32))
            critic_valid.append(np.asarray(batch["high_value_critic_valids"], dtype=np.float32))
        k = np.concatenate(ks)
        target = np.concatenate(targets)
        mask = np.concatenate(masks)
        cv = np.concatenate(critic_valid)
        direct = k <= horizon
        expected = np.power(GAMMA, k[direct]).astype(np.float32)
        direct_valid = direct & (cv > 0.0)
        error = np.abs(target[direct] - expected)
        valid_error = np.abs(
            target[direct_valid] - np.power(GAMMA, k[direct_valid]).astype(np.float32)
        )
        mismatch_rows = np.flatnonzero(direct & (np.abs(target - np.where(direct, np.power(GAMMA, np.minimum(k, horizon)), target)) > 1e-5))
        output[str(horizon)] = {
            "k_le_horizon_starts": int(np.count_nonzero(direct)),
            "k_le_horizon_critic_valid_starts": int(np.count_nonzero(direct_valid)),
            "k_bins": {
                "0": int(np.count_nonzero(k == 0)),
                "1_to_5": int(np.count_nonzero((k >= 1) & (k <= 5))),
                "6_to_25": int(np.count_nonzero((k >= 6) & (k <= 25))),
                "greater_than_horizon_or_failed": int(np.count_nonzero(k > horizon)),
            },
            "direct_target_max_abs_error": float(np.max(valid_error)) if len(valid_error) else None,
            "all_start_direct_target_max_abs_error": float(np.max(error)) if len(error) else None,
            "direct_target_mismatch_critic_invalid_count": int(np.count_nonzero((np.abs(target - np.where(direct, np.power(GAMMA, np.minimum(k, horizon)), target)) > 1e-5) & direct & (cv == 0.0))),
            "direct_target_mismatch_examples": [
                {"row": int(row), "demo": data.demo_names[int(data.source_demo[row])],
                 "local_row": int(row - data.demo_offsets[int(data.source_demo[row])]),
                 "k": int(k[row]), "actual": float(target[row]),
                 "expected": float(GAMMA ** int(k[row])), "critic_valid": bool(cv[row] > 0.0)}
                for row in mismatch_rows[:10]
            ],
            "goal_start_rows": int(np.count_nonzero(np.asarray(fields["masks"]) == 0.0)),
            "goal_start_target_one": bool(np.all(target[np.asarray(fields["masks"]) == 0.0] == 1.0)),
            "sampler_zero_bootstrap_masks": int(np.count_nonzero(mask == 0.0)),
            "critic_valid_rows": int(np.count_nonzero(cv)),
        }
    return {"horizons": output,
            "passed": all(output[str(h)]["k_le_horizon_critic_valid_starts"] > 0
                          and output[str(h)]["direct_target_max_abs_error"] < 1e-6
                          and output[str(h)]["goal_start_target_one"] for h in (H_TD, H_GRAPH))}


def stage_a0(memory_cap_bytes: int, abort_json: Path) -> dict:
    data = load_robomimic_mg("can", DATASET, cache_dir=CACHE)
    success = _success_by_demo(data)
    first_success, tails, failures_move = [], [], []
    movement = []
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        first_move = _first_move(data.observations[lo:hi])
        movement.append(first_move)
        hits = np.flatnonzero(data.rewards[lo:hi] > 0.0)
        if len(hits):
            first_success.append(int(hits[0]))
            tails.append(int(hi - lo - int(hits[0]) - 1))
        else:
            failures_move.append(first_move is not None)
    with h5py.File(data.path, "r") as source:
        mg_obs_keys = sorted(source[f"data/{data.demo_names[0]}/obs"].keys())
    mh_path = Path.home() / ".robomimic/can/mh/low_dim_v15.hdf5"
    from robomimic.utils import file_utils as FileUtils
    mg_meta = FileUtils.get_env_metadata_from_dataset(str(data.path))
    mh_meta = FileUtils.get_env_metadata_from_dataset(str(mh_path))
    mg_controller = mg_meta["env_kwargs"]["controller_configs"]
    mh_controller = mh_meta["env_kwargs"]["controller_configs"]
    with h5py.File(mh_path, "r") as source:
        mh_obs_keys = sorted(source[f"data/{sorted(source['data'].keys())[0]}/obs"].keys())
        mh_action_dim = int(source[f"data/{sorted(source['data'].keys())[0]}/actions"].shape[1])
    mg_right = mg_controller["body_parts"]["right"]
    mh_right = mh_controller["body_parts"]["right"]
    meta_compare = {
        "env_name_mg_mh": [mg_meta.get("env_name"), mh_meta.get("env_name")],
        "env_version_mg_mh": [mg_meta.get("env_version"), mh_meta.get("env_version")],
        "control_freq_mg_mh": [mg_meta["env_kwargs"].get("control_freq"), mh_meta["env_kwargs"].get("control_freq")],
        "controller_type_mg_mh": [mg_controller.get("type"), mh_controller.get("type")],
        "right_controller_mg_mh": [mg_controller["body_parts"]["right"], mh_controller["body_parts"]["right"]],
        "input_type_mg_mh": [mg_right.get("input_type"), mh_right.get("input_type")],
        "input_ref_frame_mg_mh": [mg_right.get("input_ref_frame"), mh_right.get("input_ref_frame")],
        "control_delta_mg_mh": [mg_right.get("control_delta"), mh_right.get("control_delta")],
        "low_dim_observation_keys": list(("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")),
        "mg_observation_keys": mg_obs_keys,
        "mh_observation_keys": mh_obs_keys,
        "action_dim_mg": int(data.actions.shape[1]),
        "action_dim_mh": mh_action_dim,
        "same_osc_pose_delta_contract": mg_controller["body_parts"]["right"] == mh_controller["body_parts"]["right"],
    }
    with RSSWatch("v20w-a0", memory_cap_bytes, abort_json, interval_s=1.0) as watch:
        protocol = _save_protocol_arrays(data, success)
        g0 = _g0_reset_gate(data, success)
        g1 = {
            "rows": len(data.observations),
            "successful_demos": int(success.sum()), "failed_demos": int((~success).sum()),
            "goal_rows": int(np.count_nonzero(success[data.source_demo] & (protocol["masks"] == 0))),
            "mask_zero_rows": int(np.count_nonzero(protocol["masks"] == 0)),
            "zero_mask_rows_in_failed_demos": int(np.count_nonzero((~success[data.source_demo]) & (protocol["masks"] == 0))),
            "terminal_rows": int(np.count_nonzero(protocol["terminals"])),
            "expected_terminal_rows": len(data.demo_names),
            "valid_zero_rows": int(np.count_nonzero(protocol["valids"] == 0)),
            "terminal_only_failed_demos": [
                data.demo_names[i] for i, (lo, hi) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:]))
                if not success[i] and float(data.rewards[int(hi) - 1]) <= 0.0
            ],
        }
        g1["passed"] = (
            g1["goal_rows"] == g1["mask_zero_rows"]
            and g1["zero_mask_rows_in_failed_demos"] == 0
            and g1["terminal_rows"] == g1["expected_terminal_rows"]
            and g1["valid_zero_rows"] == g1["expected_terminal_rows"]
        )
        g2 = _actual_sampler_g2(data, success, CACHE)
        lengths = np.asarray(data.demo_lengths, dtype=np.int64)
        result = {
            "dataset": {
                "name": "robomimic v0.1 Can MG low_dim_sparse (current v1.5 HDF5 packaging)",
                "path": str(data.path), "sha256": _sha256(data.path),
                "dataset_id": data.dataset_id, "trajectory_count": len(data.demo_names),
                "transition_count": int(lengths.sum()), "success_trajectories": int(success.sum()),
                "success_rate": float(np.mean(success)),
                "length_p0_p10_p50_p90_p100": [float(x) for x in np.quantile(lengths, [0, .1, .5, .9, 1])],
                "successful_first_reward_frame_p10_p50_p90": [float(x) for x in np.quantile(first_success, [.1, .5, .9])],
                "successful_post_reward_tail_length_p10_p50_p90": [float(x) for x in np.quantile(tails, [.1, .5, .9])],
                "failed_trajectories_with_first_object_movement": int(sum(failures_move)),
                "failed_trajectory_count": len(failures_move),
                "failed_first_movement_fraction": float(np.mean(failures_move)),
                "first_move_frame_p10_p50_p90": [float(x) for x in np.quantile([x for x in movement if x is not None], [.1, .5, .9])],
            },
            "env_meta_comparison": meta_compare,
            "g0_reset_offset": g0, "g1_arrays": g1, "g2_sampler": g2,
        }
        result["gates_passed"] = bool(g0["passed"] and g1["passed"] and g2["passed"])
        watch.set_counts(state_count=len(data.observations), queue_size=0)
        watch.check()
    (OUT / "a0.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def stage_dtheta(memory_cap_bytes: int, abort_json: Path) -> dict:
    from experiments.v08_runtime import (
        DEFAULT_COMPONENT_DIM, DEFAULT_COMPONENTS, DEFAULT_ENCODER_WIDTHS,
        DEFAULT_PROJECTOR_WIDTHS, initialize_train_state, make_distance_predictor,
        make_quasimetric_model, make_train_step, save_quasimetric_checkpoint, _jax_modules,
    )
    from experiments.v20f_diagnostics import _robot_frame_features

    data = load_robomimic_mg("can", DATASET, cache_dir=CACHE)
    n = len(data.observations)
    demos = len(data.demo_names)
    row_terminal = np.asarray(data.demo_offsets[1:] - 1, dtype=np.int64)
    terminal_features = _robot_frame_features(data.next_observations[row_terminal])
    frame_features = _robot_frame_features(data.observations)
    mean = np.mean(np.concatenate((frame_features, terminal_features), axis=0), axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(np.std(np.concatenate((frame_features, terminal_features), axis=0), axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    normalized = ((frame_features - mean) / std).astype(np.float32)
    normalized_terminal = ((terminal_features - mean) / std).astype(np.float32)
    dtheta_dir = OUT / "dtheta"
    dtheta_dir.mkdir(parents=True, exist_ok=True)
    windows_path = dtheta_dir / "state_windows.npy"
    state_windows = np.lib.format.open_memmap(
        windows_path, mode="w+", dtype=np.float32, shape=(n + demos, WINDOW * 10)
    )
    terminal_index = {int(row): n + i for i, row in enumerate(row_terminal)}
    next_indices = np.empty(n, dtype=np.int32)
    constraint_next = np.full(n, -1, dtype=np.int32)
    constraint_rows = []
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        length = hi - lo
        sequence = np.concatenate((normalized[lo:hi], normalized_terminal[demo_id:demo_id + 1]), axis=0)
        for t in range(length + 1):
            start = max(0, t - WINDOW + 1)
            segment = sequence[start:t + 1]
            if len(segment) < WINDOW:
                segment = np.concatenate((np.repeat(segment[:1], WINDOW - len(segment), axis=0), segment), axis=0)
            idx = lo + t if t < length else terminal_index[hi - 1]
            state_windows[idx] = segment.reshape(-1)
        for t in range(length):
            row = lo + t
            next_indices[row] = lo + t + 1 if t + 1 < length else terminal_index[hi - 1]
            endpoint = t + WINDOW
            if endpoint <= length:
                target = lo + endpoint if endpoint < length else terminal_index[hi - 1]
                constraint_next[row] = target
                constraint_rows.append(row)
    state_windows.flush()
    train_rows = np.arange(n, dtype=np.int32)
    constraints = np.asarray(constraint_rows, dtype=np.int32)
    model = make_quasimetric_model(
        encoder_widths=DEFAULT_ENCODER_WIDTHS, projector_widths=DEFAULT_PROJECTOR_WIDTHS,
        n_components=DEFAULT_COMPONENTS, component_dim=DEFAULT_COMPONENT_DIM,
        activation="gelu", layernorm=True,
    )
    update, primal_optimizer, dual_optimizer = make_train_step(
        model, batch_size=4096, epsilon=1.25, learning_rate=5e-4,
        lambda_learning_rate=1e-2, grad_clip=1.0, dual="adam", constraint_horizon=WINDOW,
    )
    jax, jnp, _, _, _ = _jax_modules()
    params, primal_state, raw_lambda, dual_state, key = initialize_train_state(
        model, seed=0, input_dim=WINDOW * 10,
        primal_optimizer=primal_optimizer, dual_optimizer=dual_optimizer,
    )
    windows_jax = jnp.asarray(state_windows)
    next_jax = jnp.asarray(next_indices)
    train_jax = jnp.asarray(train_rows)
    chunks_jax = jnp.asarray(constraints)
    constraint_map_jax = jnp.asarray(constraint_next)
    history = dtheta_dir / "training.jsonl"
    started = time.perf_counter()
    with RSSWatch("v20w-dtheta", memory_cap_bytes, abort_json, interval_s=1.0) as watch:
        with history.open("w", encoding="utf-8") as stream:
            for step in range(1, 20_001):
                params, primal_state, raw_lambda, dual_state, key, metrics = update(
                    params, primal_state, raw_lambda, dual_state, key,
                    windows_jax, next_jax, train_jax, chunks_jax, constraint_map_jax,
                )
                if step % 1000 == 0:
                    record = {"step": step, "elapsed_seconds": time.perf_counter() - started,
                              "lambda": float(jax.device_get(jax.nn.softplus(raw_lambda))),
                              **{key: float(jax.device_get(value)) for key, value in metrics.items()}}
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
                    stream.flush()
                if step % 100 == 0:
                    watch.set_counts(state_count=step, queue_size=0)
                    watch.check()
        meta = {
            "schema_version": "robomimic_v20w_can_mg_robot_window_dtheta_v1",
            "dataset_id": data.dataset_id, "task": "can", "dataset_type": "mg",
            "input_dim": WINDOW * 10, "frame_dim": 10, "window": WINDOW,
            "constraint_horizon": WINDOW, "state_mean": mean.tolist(), "state_std": std.tolist(),
            "encoder_widths": list(DEFAULT_ENCODER_WIDTHS), "projector_widths": list(DEFAULT_PROJECTOR_WIDTHS),
            "n_components": DEFAULT_COMPONENTS, "component_dim": DEFAULT_COMPONENT_DIM,
            "activation": "gelu", "layernorm": True, "iqe_head": "maxmean",
            "learning_rate": 5e-4, "dual_learning_rate": 1e-2, "epsilon": 1.25,
            "batch_size": 4096, "steps": 20_000, "seed": 0,
            "heldout_graph_demos": [],
            "feature_definition": "eef xyz, first two xyzw rotation matrix columns, gripper opening; trailing five-frame window",
        }
        checkpoint = dtheta_dir / "step_020000"
        save_quasimetric_checkpoint(checkpoint, params, meta)
        predictor = make_distance_predictor(model, params, batch_size=4096)
        sample = np.asarray(constraints[:min(2048, len(constraints))], dtype=np.int64)
        measured = predictor(np.asarray(state_windows[sample]), np.asarray(state_windows[constraint_next[sample]]))
        result = {
            "dataset_id": data.dataset_id, "steps": 20_000,
            "training_elapsed_seconds": float(time.perf_counter() - started),
            "constraint_rows": int(len(constraints)), "dtheta_probe_count": int(len(measured)),
            "dtheta_probe_p50_p90": [float(np.quantile(measured, .5)), float(np.quantile(measured, .9))],
            "checkpoint": str(checkpoint.relative_to(ROOT)),
        }
        watch.set_counts(state_count=n, queue_size=0)
        watch.check()
    (dtheta_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _node_observation(data, lo: int, hi: int, row: int) -> np.ndarray:
    if row < hi:
        return np.asarray(data.observations[row], dtype=np.float32)
    return np.asarray(data.next_observations[hi - 1], dtype=np.float32)


def _node_window(data, lo: int, hi: int, row: int, metadata: dict) -> np.ndarray:
    from experiments.v20f_diagnostics import _normalized_robot_window
    stop = min(row, hi - 1)
    frames = data.observations[lo:stop + 1]
    if row == hi:
        frames = np.concatenate((frames, data.next_observations[hi - 1:hi]), axis=0)
    return _normalized_robot_window(frames, metadata).reshape(-1)


def _build_graph(data, success: np.ndarray, goal_rows: np.ndarray, memory_cap_bytes: int, abort_json: Path) -> dict:
    from experiments.v20f_diagnostics import make_distance_predictor, _canonical_window
    from experiments.v08_runtime import load_quasimetric_checkpoint
    from graphcritic.bridges.single_object_graph import LAMBDA_T, TAU_MAX

    dtheta_dir = OUT / "dtheta/step_020000"
    model, params, metadata = load_quasimetric_checkpoint(
        dtheta_dir, input_dim=WINDOW * 10, expected_dataset_id=data.dataset_id
    )
    predictor = make_distance_predictor(model, params, batch_size=4096)
    obs = data.observations
    n = len(obs)
    own_cost = np.full(n, np.inf, dtype=np.float64)
    node_demo: list[int] = []
    node_row: list[int] = []
    node_goal: list[bool] = []
    nodes_by_demo: list[list[int]] = [[] for _ in data.demo_names]
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        goal = int(goal_rows[demo_id]) if success[demo_id] else -1
        if goal >= 0:
            own_cost[lo:hi] = np.maximum(0, goal - np.arange(lo, hi, dtype=np.int64))
        rows = set(range(lo + WINDOW, hi, WINDOW))
        for row in sorted(rows):
            nodes_by_demo[demo_id].append(len(node_row))
            node_demo.append(demo_id)
            node_row.append(row)
            node_goal.append(bool(goal >= 0 and row >= goal))

    node_demo_arr = np.asarray(node_demo, dtype=np.int32)
    node_row_arr = np.asarray(node_row, dtype=np.int64)
    node_goal_arr = np.asarray(node_goal, dtype=np.bool_)
    node_count = len(node_row_arr)
    node_obs = np.empty((node_count, 23), dtype=np.float32)
    raw_windows = np.empty((node_count, WINDOW * 9), dtype=np.float32)
    dtheta_windows = np.empty((node_count, WINDOW * 10), dtype=np.float32)
    cells: list[tuple[int, ...]] = []
    for idx, (demo_id, row) in enumerate(zip(node_demo_arr, node_row_arr)):
        lo, hi = map(int, data.demo_offsets[int(demo_id):int(demo_id) + 2])
        node_obs[idx] = _node_observation(data, lo, hi, int(row))
        frames = obs[lo:hi]
        if int(row) == hi:
            frames = np.concatenate((frames, data.next_observations[hi - 1:hi]), axis=0)
        raw_windows[idx] = _canonical_window(frames, int(row) - lo)
        dtheta_windows[idx] = _node_window(data, lo, hi, int(row), metadata)
        cells.append(object_cell(object_world_pose(node_obs[idx]), "can"))

    # v2.0g V1 normalizes five-frame robot windows, retrieves up to 64
    # cross-demo candidates in the same Can XY cell, and selects the single
    # bridge minimizing tau + destination own-cost + Lambda.
    win_mean = raw_windows.mean(axis=0, dtype=np.float64)
    win_std = raw_windows.std(axis=0, dtype=np.float64)
    win_std[win_std < 1e-6] = 1.0
    normalized_windows = ((raw_windows - win_mean) / win_std).astype(np.float32)
    by_cell: dict[tuple[int, ...], list[int]] = {}
    for idx, cell in enumerate(cells):
        by_cell.setdefault(tuple(cell), []).append(idx)
    phi = np.full(n, np.inf, dtype=np.float64)
    chosen_dest = np.full(node_count, -1, dtype=np.int32)
    candidate_count = bridge_count = 0
    bridge_jobs: list[tuple[int, np.ndarray]] = []
    for indices_list in by_cell.values():
        indices = np.asarray(indices_list, dtype=np.int32)
        finite_local = np.flatnonzero(np.asarray([
            np.isfinite(own_cost[int(node_row_arr[idx])]) if node_row_arr[idx] < n else node_goal_arr[idx]
            for idx in indices
        ], dtype=bool))
        if not len(finite_local):
            continue
        finite_indices = indices[finite_local]
        tree = cKDTree(normalized_windows[finite_indices])
        finite_demo_counts: dict[int, int] = {}
        for idx in finite_indices:
            demo = int(node_demo_arr[idx])
            finite_demo_counts[demo] = finite_demo_counts.get(demo, 0) + 1
        for source_idx in indices:
            source_demo = int(node_demo_arr[source_idx])
            n_same = finite_demo_counts.get(source_demo, 0)
            k = min(len(finite_indices), 64 + n_same)
            _, nearest_local = tree.query(normalized_windows[source_idx], k=k, workers=1)
            nearest_local = np.atleast_1d(nearest_local)
            destinations = [int(finite_indices[j]) for j in nearest_local
                            if int(node_demo_arr[int(finite_indices[j])]) != source_demo]
            destinations = destinations[:64]
            if destinations:
                dest = np.asarray(destinations, dtype=np.int32)
                candidate_count += len(dest)
                bridge_jobs.append((int(source_idx), dest))

    graph_dir = OUT / "graph"
    graph_dir.mkdir(parents=True, exist_ok=True)
    bridge_source = np.lib.format.open_memmap(
        graph_dir / "bridge_source.npy", mode="w+", dtype=np.int32, shape=(candidate_count,)
    )
    bridge_destination = np.lib.format.open_memmap(
        graph_dir / "bridge_destination.npy", mode="w+", dtype=np.int32, shape=(candidate_count,)
    )
    bridge_tau = np.lib.format.open_memmap(
        graph_dir / "bridge_tau.npy", mode="w+", dtype=np.float32, shape=(candidate_count,)
    )
    bridge_offsets = np.full(node_count + 1, -1, dtype=np.int64)
    cursor = 0
    for source_idx, destinations in bridge_jobs:
        bridge_offsets[source_idx] = cursor
        stop = cursor + len(destinations)
        bridge_source[cursor:stop] = source_idx
        bridge_destination[cursor:stop] = destinations
        cursor = stop
    bridge_offsets[-1] = cursor
    bridge_source.flush()
    bridge_destination.flush()

    phi_node = np.full(node_count, np.inf, dtype=np.float64)
    with RSSWatch("v20w-graph", memory_cap_bytes, abort_json, interval_s=1.0) as watch:
        for start in range(0, candidate_count, 4096):
            stop = min(candidate_count, start + 4096)
            src = np.asarray(bridge_source[start:stop], dtype=np.int32)
            dst = np.asarray(bridge_destination[start:stop], dtype=np.int32)
            tau = np.asarray(predictor(dtheta_windows[src], dtheta_windows[dst]), dtype=np.float32).reshape(-1)
            bridge_tau[start:stop] = tau
            if start % (4096 * 32) == 0:
                watch.set_counts(state_count=start, queue_size=candidate_count - stop)
                watch.check()
        bridge_tau.flush()
        for source_idx, destinations in bridge_jobs:
            start = int(bridge_offsets[source_idx])
            stop = start + len(destinations)
            tau = np.asarray(bridge_tau[start:stop], dtype=np.float64)
            dest_cost = own_cost[node_row_arr[destinations]]
            eligible = np.isfinite(tau) & (tau <= TAU_MAX) & np.isfinite(dest_cost)
            if np.any(eligible):
                valid_destinations = destinations[eligible]
                scores = tau[eligible] + dest_cost[eligible] + LAMBDA_T
                best = int(np.argmin(scores))
                chosen_dest[source_idx] = int(valid_destinations[best])
                phi_node[source_idx] = float(scores[best])
                phi[int(node_row_arr[source_idx])] = float(scores[best])
                bridge_count += 1

        graph_cost = np.full(n, np.inf, dtype=np.float64)
        for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
            lo, hi = int(lo_raw), int(hi_raw)
            goal = int(goal_rows[demo_id]) if success[demo_id] else hi + 1
            for row in range(hi - 1, lo - 1, -1):
                if row >= goal:
                    graph_cost[row] = 0.0
                else:
                    if row + 1 < hi:
                        tail = graph_cost[row + 1] + 1.0 if np.isfinite(graph_cost[row + 1]) else np.inf
                    elif goal == hi:
                        tail = 1.0
                    else:
                        tail = np.inf
                    graph_cost[row] = min(tail, phi[row])

        valid = np.zeros(n, dtype=np.bool_)
        target = np.zeros(n, dtype=np.float32)
        weight = np.zeros(n, dtype=np.float32)
        for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
            lo, hi = int(lo_raw), int(hi_raw)
            goal = int(goal_rows[demo_id]) if success[demo_id] else -1
            # A five-action target is valid only when all five action rows are
            # nonterminal actor rows; this is the compact DQC validity rule.
            for row in range(lo, max(lo, hi - H_GRAPH)):
                end = row + H_GRAPH
                valid[row] = True
                k = max(0, goal - row) if goal >= 0 else H_GRAPH + 1
                if k <= H_GRAPH:
                    target[row] = GAMMA ** k
                elif np.isfinite(graph_cost[end]):
                    target[row] = GAMMA ** (H_GRAPH + float(graph_cost[end]))
                else:
                    target[row] = 0.0
                cs, cn = float(graph_cost[row]), float(graph_cost[end])
                if np.isfinite(cs) and np.isfinite(cn):
                    weight[row] = float(np.exp((cs - (H_GRAPH + cn)) / H_GRAPH))

        loss_mask = valid.copy()
        success_rows = success[data.source_demo]
        c0_nodes = np.asarray([
            max(0, int(goal_rows[int(demo)]) - int(row)) if success[int(demo)] else np.inf
            for demo, row in zip(node_demo_arr, node_row_arr)
        ], dtype=np.float64)
        node_cost = graph_cost[node_row_arr]
        success_nodes = success[node_demo_arr]
        failed_nodes = ~success_nodes
        finite_nodes = np.isfinite(node_cost)
        shorter_nodes = success_nodes & finite_nodes & (node_cost < c0_nodes - 1e-8)
        shortening = c0_nodes[shorter_nodes] - node_cost[shorter_nodes]
        valid_weights = weight[valid]
        sum_w = float(valid_weights.sum())
        sum_w2 = float(np.square(valid_weights.astype(np.float64)).sum())
        target_zero = int(np.count_nonzero(target[valid] == 0.0))
        weight_zero = int(np.count_nonzero(valid_weights == 0.0))
        arrays_dir = graph_dir
        graph_cost32 = graph_cost.astype(np.float32)
        _write_memmap(arrays_dir / "cost_steps.npy", graph_cost32)
        _write_memmap(arrays_dir / "targets.npy", target)
        _write_memmap(arrays_dir / "valid.npy", valid)
        _write_memmap(arrays_dir / "loss_mask.npy", loss_mask)
        _write_memmap(arrays_dir / "graph_adv.npy", weight)
        filtered = success_rows.astype(np.float32)
        _write_memmap(arrays_dir / "filtered_bc_weights.npy", filtered)
        target_npz = arrays_dir / "graph_targets.npz"
        np.savez_compressed(target_npz, y=target, valid=valid, loss_mask=loss_mask)
        meta = {
            "schema_version": "robomimic_v20w_can_mg_graph_targets_v1",
            "dataset_id": data.dataset_id, "row_count": n, "h": H_GRAPH, "gamma": GAMMA,
            "graph_hash": hashlib.sha256(np.ascontiguousarray(graph_cost32).view(np.uint8)).hexdigest(),
            "observations_content_sha256": _array_hash(data.observations),
            "actions_content_sha256": _array_hash(data.actions),
            "y_content_sha256": _array_hash(target), "valid_content_sha256": _array_hash(valid),
            "loss_mask_content_sha256": _array_hash(loss_mask),
            "target_definition": "gamma^k for successful rows with k<=5; otherwise gamma^(5+C_graph(t+5)); zero for unreachable continuation",
            "heldout_demo_ids": [], "bridge_rule": "V1 nearest 64 normalized robot windows in Can 2 cm XY cell; one bridge minimizing tau + destination own-cost + 10.5, tau<=80",
        }
        target_npz.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        for name, values, schema, definition in (
            ("graph_adv", weight, "robomimic_v20w_can_mg_graph_adv_weights_v1", "zero if either graph cost is infinite; otherwise exp((C(s)-(5+C(s')))/5)"),
            ("filtered_bc_weights", filtered, "robomimic_v20w_can_mg_filtered_bc_weights_v1", "one on successful demonstrations, zero on failed demonstrations"),
        ):
            (arrays_dir / f"{name}.json").write_text(json.dumps({
                "schema_version": schema, "dataset_id": data.dataset_id, "row_count": n,
                "qc_observations_content_sha256": _array_hash(data.observations),
                "actions_content_sha256": _array_hash(data.actions),
                "weights_content_sha256": _array_hash(values), "normalization": "none",
                "definition": definition,
            }, indent=2, sort_keys=True) + "\n")

        g3 = {
            "node_count": node_count, "goal_node_count": int(np.count_nonzero(node_goal_arr)),
            "bridge_candidate_pairs": int(candidate_count), "bridge_edges": bridge_count,
            "successful_node_finite_fraction": float(np.mean(finite_nodes[success_nodes])) if np.any(success_nodes) else 0.0,
            "failed_node_finite_fraction": float(np.mean(finite_nodes[failed_nodes])) if np.any(failed_nodes) else 0.0,
            "C_graph_less_C0_success_nodes_fraction": float(np.mean(shorter_nodes[success_nodes])) if np.any(success_nodes) else None,
            "successful_node_shortening_p50_p90": [float(x) for x in np.quantile(shortening, [.5, .9])] if len(shortening) else [None, None],
            "success_nodes": int(np.count_nonzero(success_nodes)), "failed_nodes": int(np.count_nonzero(failed_nodes)),
            "passed_success_nodes_finite": bool(np.all(finite_nodes[success_nodes])),
        }
        g4 = {
            "valid_rows": int(valid.sum()), "y_zero_rows": target_zero,
            "y_zero_fraction": float(target_zero / max(1, int(valid.sum()))),
            "weight_zero_rows": weight_zero,
            "weight_zero_fraction": float(weight_zero / max(1, int(valid.sum()))),
            "effective_sample_size": float(sum_w * sum_w / sum_w2) if sum_w2 else 0.0,
            "weight_sum_success_rows": float(weight[valid & success_rows].sum()),
            "weight_sum_failed_rows": float(weight[valid & ~success_rows].sum()),
            "loss_mask_rows": int(loss_mask.sum()), "heldout_demos": "none",
        }
        direct_error, continuation_error = [], []
        for row in np.flatnonzero(valid):
            demo = int(data.source_demo[row])
            k = max(0, int(goal_rows[demo]) - row) if success[demo] else H_GRAPH + 1
            if k <= H_GRAPH:
                direct_error.append(abs(math.log(max(float(target[row]), 1e-30)) / math.log(GAMMA) - k))
            elif np.isfinite(graph_cost[row + H_GRAPH]) and target[row] > 0:
                continuation_error.append(abs(math.log(float(target[row])) / math.log(GAMMA) - (H_GRAPH + float(graph_cost[row + H_GRAPH]))))
        result = {
            "dataset_id": data.dataset_id, "graph_hash": meta["graph_hash"],
            "gamma": GAMMA, "h": H_GRAPH, "loss_mask_heldout_demos": [],
            "dtheta_path": str(dtheta_dir.relative_to(ROOT)),
            "dtheta_training": json.loads((OUT / "dtheta/summary.json").read_text()),
            "g3_graph": g3, "g4_targets_and_weights": g4,
            "graph_direct_exponent_error_max": max(direct_error, default=0.0),
            "graph_continuation_exponent_error_max": max(continuation_error, default=0.0),
            "target_path": str(target_npz.relative_to(ROOT)),
            "weight_path": str((arrays_dir / "graph_adv.npy").relative_to(ROOT)),
            "filtered_bc_weight_path": str((arrays_dir / "filtered_bc_weights.npy").relative_to(ROOT)),
        }
        result["passed"] = bool(
            g3["passed_success_nodes_finite"] and g2_gates_passed()
            and result["graph_direct_exponent_error_max"] < 1e-3
            and result["graph_continuation_exponent_error_max"] < 1e-3
        )
        watch.set_counts(state_count=node_count, queue_size=0)
        watch.check()
    (OUT / "gates_g3_g4.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def g2_gates_passed() -> bool:
    a0 = json.loads((OUT / "a0.json").read_text(encoding="utf-8"))
    return bool(a0["g2_sampler"]["passed"])


def stage_graph(memory_cap_bytes: int, abort_json: Path) -> dict:
    data = load_robomimic_mg("can", DATASET, cache_dir=CACHE)
    success = _success_by_demo(data)
    goal_rows = np.full(len(success), -1, dtype=np.int64)
    for i, (lo, hi) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        if success[i]:
            goal_rows[i] = int(lo) + int(np.flatnonzero(data.rewards[int(lo):int(hi)] > 0.0)[0]) + 1
    return _build_graph(data, success, goal_rows, memory_cap_bytes, abort_json)


def stage_b(memory_cap_bytes: int, abort_json: Path, output: Path | None = None) -> dict:
    base = ROOT / "outputs/robomimic/square_mh/v20v/states"
    summary = json.loads((ROOT / "outputs/robomimic/square_mh/v20v/collection_summary.json").read_text())
    states = []
    for item in summary["selected_states"]:
        state_id = int(item["state_number"])
        record = json.loads((base / f"state_{state_id:03d}.json").read_text())
        candidates = record["candidate_results"]
        outcomes = [candidate["continuation_outcomes"] for candidate in candidates]
        if len(candidates) != 4 or any(len(candidate_outcomes) != 3 for candidate_outcomes in outcomes):
            raise ValueError(f"v2.0v state {state_id} does not contain 4x3 continuation outcomes")
        p = np.asarray([
            np.mean([bool(outcome["success"]) for outcome in candidate_outcomes])
            for candidate_outcomes in outcomes
        ], dtype=np.float64)
        t_hat = np.asarray([candidate["t_hat_successor_frames"] for candidate in candidates], dtype=np.float64)
        support = np.asarray([candidate["support_distance_5nn_mean"] for candidate in candidates], dtype=np.float64)
        phase = {"boundary": "boundary", "early_approach": "early_approach",
                 "post_move": "post_movement", "post_movement": "post_movement"}.get(record["phase"])
        if phase is None:
            raise ValueError(f"unrecognized v2.0v phase {record['phase']!r}")
        states.append({**{k: record[k] for k in ("state_number", "reset_seed", "decision_number")},
                       "phase": phase, "p": p, "t": t_hat, "d": support,
                       "outcomes": outcomes})
    rules = ("crossfit_best", "progress", "lambda20")
    phase_names = ("boundary", "early_approach", "post_movement", "all")
    rng = np.random.default_rng(0)
    result = {"source": "outputs/robomimic/square_mh/v20v/states/", "holdout_continuations": [0, 1, 2],
              "selection_rule": "for each held-out continuation c, select argmax candidate mean success over the other two; evaluate on c; average over all three c",
              "rules": {}}
    with RSSWatch("v20w-heldout", memory_cap_bytes, abort_json, interval_s=1.0) as watch:
        for phase in phase_names:
            selected = states if phase == "all" else [state for state in states if state["phase"] == phase]
            state_differences = {rule: [] for rule in rules}
            for state_idx, state in enumerate(selected):
                p, t, d, outcomes = state["p"], state["t"], state["d"], state["outcomes"]
                per_rule = {rule: [] for rule in rules}
                for holdout in range(3):
                    train_p = np.asarray([
                        np.mean([bool(outcome["success"]) for c, outcome in enumerate(candidate_outcomes) if c != holdout])
                        for candidate_outcomes in outcomes
                    ], dtype=np.float64)
                    holdout_p = np.asarray([
                        float(bool(candidate_outcomes[holdout]["success"])) for candidate_outcomes in outcomes
                    ], dtype=np.float64)
                    random_mean = float(holdout_p.mean())
                    choices = {
                        "crossfit_best": int(np.argmax(train_p)),
                        "progress": int(np.argmin(t)),
                        "lambda20": int(np.argmin(t + 20.0 * d)),
                    }
                    for rule, choice in choices.items():
                        per_rule[rule].append(float(holdout_p[choice] - random_mean))
                for rule in rules:
                    state_differences[rule].append(float(np.mean(per_rule[rule])))
                if state_idx % 10 == 0:
                    watch.set_counts(state_count=state_idx, queue_size=len(selected) - state_idx - 1)
                    watch.check()
            result["rules"][phase] = {}
            for rule, differences in state_differences.items():
                values = np.asarray(differences, dtype=np.float64)
                boots = np.empty(2000, dtype=np.float64)
                for idx in range(len(boots)):
                    boots[idx] = float(np.mean(values[rng.integers(0, len(values), len(values))])) if len(values) else 0.0
                result["rules"][phase][rule] = {
                    "states": int(len(values)),
                    "mean_improvement_over_random": float(values.mean()) if len(values) else None,
                    "state_bootstrap_95_ci": [float(x) for x in np.quantile(boots, [.025, .975])] if len(values) else [None, None],
                }
        watch.set_counts(state_count=len(states), queue_size=0)
        watch.check()
    path = output or (OUT / "b_v20v_heldout.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("a0", "dtheta", "graph", "b"), required=True)
    parser.add_argument(
        "--memory-cap-bytes", type=int,
        default=int(os.environ.get("V20W_MEMORY_CAP_BYTES", "0")),
    )
    parser.add_argument(
        "--abort-json", type=Path,
        default=Path(os.environ["V20W_ABORT_JSON"]) if os.environ.get("V20W_ABORT_JSON") else None,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.memory_cap_bytes is None or args.abort_json is None:
        raise ValueError("all v2.0w stages require --memory-cap-bytes and --abort-json")
    if args.stage == "b":
        result = stage_b(args.memory_cap_bytes, args.abort_json, args.output)
    else:
        if args.stage == "a0":
            result = stage_a0(args.memory_cap_bytes, args.abort_json)
        elif args.stage == "dtheta":
            result = stage_dtheta(args.memory_cap_bytes, args.abort_json)
        else:
            result = stage_graph(args.memory_cap_bytes, args.abort_json)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    if args.stage == "a0" and not result.get("gates_passed", False):
        return 4
    if args.stage == "graph" and not result.get("passed", False):
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
