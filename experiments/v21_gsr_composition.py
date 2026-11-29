#!/usr/bin/env python3
"""v2.1 robomimic GSR-quality subsets, graph targets, weights, and summaries."""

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

from experiments.v19_memory import RSSWatch
from graphcritic.envs.robomimic import (
    load_robomimic_mh,
    make_dqc_absorbing_goal_arrays,
)
from graphcritic.bridges.robomimic_events import object_cell, object_world_pose, settling_movement_nodes


TASKS = {
    "can": {
        "fraction": 0.20,
        "gsr_reference": "Can",
        "beta1": 2.0,
        "beta2": 1.0,
        "alpha": 1.0,
        "source_sha256": "c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7",
    },
    "square": {
        "fraction": 0.50,
        "gsr_reference": "Nut Assembly",
        "beta1": 2.0,
        "beta2": 0.33,
        "alpha": 1.0,
        "source_sha256": "da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d",
    },
}
SKILLS = ("better", "okay", "worse")
SKILL_ID = {name: i for i, name in enumerate(SKILLS)}
GAMMA = 0.995
H = 5
K = 16
M = 16
KNN_BRIDGES = 64
TAU_MAX = 80.0
LAMBDA_T = 10.5
WINDOW = 5


def _out(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v21"


def _source(task: str) -> Path:
    return Path.home() / ".robomimic" / task / "mh" / "low_dim_v15.hdf5"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_hash(array) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return _decode(value.item())
    if isinstance(value, np.ndarray):
        return [_decode(x) for x in value.tolist()]
    return value


def _dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _subset_path(task: str) -> Path:
    return _out(task) / "data" / "gsr_subset.hdf5"


def _skill_masks(source: h5py.File, demos: list[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for skill in SKILLS:
        if f"mask/{skill}" not in source:
            raise RuntimeError(f"required worker-quality filter key mask/{skill} is absent")
        result[skill] = [_decode(x) for x in source[f"mask/{skill}"][:]]
    flattened = [name for values in result.values() for name in values]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(demos):
        raise RuntimeError("mask/{better,okay,worse} do not partition the HDF5 demonstrations")
    return result


def _first_move(task: str, obs: np.ndarray) -> int | None:
    from experiments.v20f_diagnostics import _demo_move_nodes
    if task == "square":
        return settling_movement_nodes(obs, enabled=True)[1]
    return _demo_move_nodes(obs)[0]


def stage_select(task: str, watch: RSSWatch) -> dict:
    """Read source quality masks and write only selected demos to a new HDF5."""
    if task not in TASKS:
        raise ValueError(task)
    source_path = _source(task)
    expected = TASKS[task]["source_sha256"]
    observed = _sha256(source_path)
    if observed != expected:
        raise RuntimeError(f"source HDF5 SHA256 mismatch for {task}: {observed}")
    pose_path = ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20f" / "pose_validation.json"
    pose_validation = json.loads(pose_path.read_text(encoding="utf-8"))
    if not pose_validation.get("gate", {}).get("passed", False):
        raise RuntimeError(f"{task} v2.0f pose validation is missing or failed")
    world_quaternion_order = pose_validation.get("selected_quaternion_order")
    if world_quaternion_order not in ("xyzw", "wxyz"):
        raise RuntimeError(f"unsupported {task} world quaternion order: {world_quaternion_order}")
    output = _subset_path(task)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source_path, "r") as src:
        demos = sorted(src["data"].keys(), key=lambda n: int(n.removeprefix("demo_")))
        masks = _skill_masks(src, demos)
        rng = np.random.default_rng(0)
        okay_n = int(round(TASKS[task]["fraction"] * len(masks["okay"])))
        chosen_okay = sorted(rng.choice(masks["okay"], size=okay_n, replace=False).tolist(),
                             key=lambda n: int(n.removeprefix("demo_")))
        chosen_by_skill = {"better": [], "okay": chosen_okay, "worse": list(masks["worse"])}
        chosen = set(chosen_by_skill["okay"] + chosen_by_skill["worse"])
        selected = [name for name in demos if name in chosen]
        tmp_path = output.with_suffix(".hdf5.tmp")
        if tmp_path.exists():
            tmp_path.unlink()
        with h5py.File(tmp_path, "w") as dst:
            for key, value in src.attrs.items():
                dst.attrs[key] = value
            data_group = dst.create_group("data")
            for key, value in src["data"].attrs.items():
                if key == "total":
                    data_group.attrs[key] = len(selected)
                elif key in ("num_samples", "num_transitions"):
                    data_group.attrs[key] = int(sum(len(src[f"data/{n}/actions"]) for n in selected))
                else:
                    data_group.attrs[key] = value
            for name in selected:
                src.copy(f"data/{name}", data_group, name=name)
            if "mask" in dst:
                del dst["mask"]
            mask_group = dst.create_group("mask")
            for skill in SKILLS:
                values = [name for name in chosen_by_skill[skill] if name in chosen]
                mask_group.create_dataset(skill, data=np.asarray(values, dtype=h5py.string_dtype("utf-8")))
        os.replace(tmp_path, output)

        lengths, successes, first_success, tails, failed_moves = [], [], [], [], []
        source_lengths, source_success, source_first_success, source_tails = [], [], [], []
        source_failed_moves = []
        quality_counts = {skill: len(masks[skill]) for skill in SKILLS}
        selected_rows_by_quality = {skill: 0 for skill in SKILLS}
        for name in demos:
            group = src[f"data/{name}"]
            rewards = np.asarray(group["rewards"], dtype=np.float32).reshape(-1)
            obs = np.concatenate([np.asarray(group[f"obs/{key}"]) for key in (
                "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"
            )], axis=-1).astype(np.float32)
            if world_quaternion_order == "wxyz":
                raw = obs[:, 19:23].copy()
                obs[:, 19:23] = raw[:, [1, 2, 3, 0]]
            length = len(rewards)
            hit = np.flatnonzero(rewards > 0.0)
            source_lengths.append(length)
            source_success.append(bool(len(hit)))
            if len(hit):
                source_first_success.append(int(hit[0]))
                source_tails.append(int(length - int(hit[0]) - 1))
            else:
                source_failed_moves.append(_first_move(task, obs) is not None)
            if name not in chosen:
                continue
            skill = next(s for s in SKILLS if name in masks[s])
            lengths.append(length)
            selected_rows_by_quality[skill] += length
            succeeds = bool(len(hit))
            successes.append(succeeds)
            if succeeds:
                first_success.append(int(hit[0]))
                tails.append(int(length - int(hit[0]) - 1))
            elif skill in ("okay", "worse"):
                moved = _first_move(task, obs)
                failed_moves.append(moved is not None)
        watch.set_counts(state_count=len(demos), queue_size=0)
        watch.check()
    output_digest = _sha256(output)
    result = {
        "task": task,
        "source_path": str(source_path.resolve()),
        "source_sha256": observed,
        "subset_path": str(output.resolve()),
        "subset_sha256": output_digest,
        "filter_key_names": [f"mask/{skill}" for skill in SKILLS],
        "quality_demo_counts": quality_counts,
        "source_demo_count": len(demos),
        "source_transition_count": int(sum(source_lengths)),
        "source_success_demo_count": int(sum(source_success)),
        "source_success_demo_fraction": float(np.mean(source_success)),
        "source_length_p0_p10_p50_p90_p100": [float(x) for x in np.quantile(source_lengths, [0,.1,.5,.9,1])],
        "source_first_success_frame_p10_p50_p90": [float(x) for x in np.quantile(source_first_success, [.1,.5,.9])] if source_first_success else None,
        "source_success_tail_length_p10_p50_p90": [float(x) for x in np.quantile(source_tails, [.1,.5,.9])] if source_tails else None,
        "source_failed_demos_with_first_movement": int(sum(source_failed_moves)),
        "source_failed_demo_count": len(source_failed_moves),
        "source_failed_first_movement_fraction": float(np.mean(source_failed_moves)) if source_failed_moves else None,
        "selected_demo_count_by_quality": {s: len(chosen_by_skill[s]) for s in SKILLS},
        "selected_transition_count_by_quality": selected_rows_by_quality,
        "selected_demo_count": len(selected),
        "selected_transition_count": int(sum(lengths)),
        "selected_success_demo_count": int(sum(successes)),
        "selected_success_demo_fraction": float(np.mean(successes)) if successes else None,
        "selected_length_p0_p10_p50_p90_p100": [float(x) for x in np.quantile(lengths, [0,.1,.5,.9,1])],
        "selected_first_success_frame_p10_p50_p90": [float(x) for x in np.quantile(first_success, [.1,.5,.9])] if first_success else None,
        "selected_success_tail_length_p10_p50_p90": [float(x) for x in np.quantile(tails, [.1,.5,.9])] if tails else None,
        "selected_failed_demos_with_first_movement": int(sum(failed_moves)),
        "selected_failed_demo_count": len(failed_moves),
        "selected_failed_first_movement_fraction": float(np.mean(failed_moves)) if failed_moves else None,
        "selected_demo_ids_by_quality": chosen_by_skill,
        "selected_demo_ids": selected,
        "selection": {
            "seed": 0, "okay_fraction": TASKS[task]["fraction"],
            "meaning": "all worse demos plus the stated fraction of okay demos; no better demos",
            "subset_count_rule": "round(fraction * okay demo count), NumPy default_rng(0), sorted back to source demo order",
        },
    }
    _dump(_out(task) / "g0_selection.json", result)
    return result


def _load_data(task: str):
    selected = _subset_path(task)
    data = load_robomimic_mh(task, selected)
    pose_path = ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20f" / "pose_validation.json"
    validation = json.loads(pose_path.read_text())
    if not validation.get("gate", {}).get("passed"):
        raise RuntimeError(f"{task} v2.0f pose validation is missing or failed")
    return data, validation["selected_quaternion_order"]


def stage_dtheta(task: str, watch: RSSWatch) -> dict:
    """Train the v2.0f QRL+IQE model on the selected subset only."""
    from experiments.v08_runtime import (
        DEFAULT_COMPONENT_DIM, DEFAULT_COMPONENTS, DEFAULT_ENCODER_WIDTHS,
        DEFAULT_PROJECTOR_WIDTHS, initialize_train_state, make_distance_predictor,
        make_quasimetric_model, make_train_step, save_quasimetric_checkpoint,
        _jax_modules,
    )
    from experiments.v20f_diagnostics import _robot_frame_features

    data, quat_order = _load_data(task)
    demos, n = len(data.demo_names), len(data.observations)
    if demos < 5:
        raise RuntimeError("selected subset has too few demos for held-out d_theta validation")
    rng = np.random.default_rng(0)
    heldout_demos = np.sort(rng.choice(demos, size=max(1, int(round(.10 * demos))), replace=False))
    train_demos = np.setdiff1d(np.arange(demos), heldout_demos, assume_unique=True)
    train_mask = np.isin(data.source_demo, train_demos)
    heldout_mask = np.isin(data.source_demo, heldout_demos)
    train_rows = np.flatnonzero(train_mask).astype(np.int32)
    terminal_rows = np.asarray(data.demo_offsets[1:] - 1, dtype=np.int64)

    base = _out(task) / "dtheta"
    base.mkdir(parents=True, exist_ok=True)
    frame_path = base / "frame_features.npy"
    frame = np.lib.format.open_memmap(frame_path, mode="w+", dtype=np.float32, shape=(n, 10))
    for lo in range(0, n, 8192):
        hi = min(n, lo + 8192)
        frame[lo:hi] = _robot_frame_features(data.observations[lo:hi])
    frame.flush()
    terminal = _robot_frame_features(data.next_observations[terminal_rows])
    train_terminal_mask = np.isin(np.arange(demos), train_demos)
    pool = np.concatenate((np.asarray(frame[train_mask]), terminal[train_terminal_mask]), axis=0)
    mean = np.mean(pool, axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(np.std(pool, axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    normalized = ((np.asarray(frame) - mean) / std).astype(np.float32)
    normalized_terminal = ((terminal - mean) / std).astype(np.float32)

    windows_path = base / "state_windows.npy"
    windows = np.lib.format.open_memmap(windows_path, mode="w+", dtype=np.float32,
                                        shape=(n + demos, WINDOW * 10))
    next_indices = np.empty(n, dtype=np.int32)
    constraint_next = np.full(n, -1, dtype=np.int32)
    constraint_rows, heldout_rows, heldout_targets = [], [], []
    terminal_index = {int(row): n + i for i, row in enumerate(terminal_rows)}
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        seq = np.concatenate((normalized[lo:hi], normalized_terminal[demo_id:demo_id + 1]), axis=0)
        length = hi - lo
        for t in range(length + 1):
            start = max(0, t - WINDOW + 1)
            segment = seq[start:t + 1]
            if len(segment) < WINDOW:
                segment = np.concatenate((np.repeat(segment[:1], WINDOW - len(segment), axis=0), segment), axis=0)
            idx = lo + t if t < length else terminal_index[hi - 1]
            windows[idx] = segment.reshape(-1)
        for t in range(length):
            row = lo + t
            next_indices[row] = lo + t + 1 if t + 1 < length else terminal_index[hi - 1]
            endpoint = t + WINDOW
            if endpoint <= length:
                target = lo + endpoint if endpoint < length else terminal_index[hi - 1]
                constraint_next[row] = target
                if train_mask[row]:
                    constraint_rows.append(row)
                else:
                    heldout_rows.append(row)
                    heldout_targets.append(target)
    windows.flush()
    constraints = np.asarray(constraint_rows, dtype=np.int32)
    heldout_rows = np.asarray(heldout_rows, dtype=np.int32)
    heldout_targets = np.asarray(heldout_targets, dtype=np.int32)
    if not len(constraints) or not len(heldout_rows):
        raise RuntimeError("d_theta train or held-out constraint set is empty")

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
    windows_jax, next_jax = jnp.asarray(windows), jnp.asarray(next_indices)
    train_jax, chunks_jax, next_map_jax = jnp.asarray(train_rows), jnp.asarray(constraints), jnp.asarray(constraint_next)
    history = base / "training.jsonl"
    started = time.perf_counter()
    with history.open("w", encoding="utf-8") as stream:
        for step in range(1, 20_001):
            params, primal_state, raw_lambda, dual_state, key, metrics = update(
                params, primal_state, raw_lambda, dual_state, key,
                windows_jax, next_jax, train_jax, chunks_jax, next_map_jax,
            )
            if step % 1000 == 0:
                record = {"step": step, "elapsed_seconds": time.perf_counter() - started,
                          "lambda": float(jax.device_get(jax.nn.softplus(raw_lambda))),
                          **{k: float(jax.device_get(v)) for k, v in metrics.items()}}
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
            if step % 100 == 0:
                watch.set_counts(state_count=step, queue_size=0)
                watch.check()
    dmeta = {
        "schema_version": "robomimic_v21_gsr_robot_window_dtheta_v1",
        "dataset_id": data.dataset_id, "subset_sha256": _sha256(_subset_path(task)),
        "task": task, "input_dim": WINDOW * 10, "frame_dim": 10, "window": WINDOW,
        "constraint_horizon": WINDOW, "state_mean": mean.tolist(), "state_std": std.tolist(),
        "encoder_widths": list(DEFAULT_ENCODER_WIDTHS), "projector_widths": list(DEFAULT_PROJECTOR_WIDTHS),
        "n_components": DEFAULT_COMPONENTS, "component_dim": DEFAULT_COMPONENT_DIM,
        "activation": "gelu", "layernorm": True, "iqe_head": "maxmean",
        "learning_rate": 5e-4, "dual_learning_rate": 1e-2, "epsilon": 1.25,
        "batch_size": 4096, "steps": 20_000, "seed": 0,
        "train_demo_ids": train_demos.tolist(), "heldout_demo_ids": heldout_demos.tolist(),
        "world_quaternion_order": quat_order,
        "feature_definition": "EEF xyz, first two xyzw rotation-matrix columns, gripper q0-q1; trailing 5-frame window",
    }
    checkpoint = base / "step_020000"
    save_quasimetric_checkpoint(checkpoint, params, dmeta)
    predictor = make_distance_predictor(model, params, batch_size=4096)
    dist_parts = []
    for lo in range(0, len(heldout_rows), 4096):
        hi = min(len(heldout_rows), lo + 4096)
        dist_parts.append(predictor(np.asarray(windows[heldout_rows[lo:hi]]),
                                    np.asarray(windows[heldout_targets[lo:hi]])))
    distances = np.concatenate(dist_parts).reshape(-1)
    violation = float(np.mean(distances > 6.25))
    result = {
        "task": task, "dataset_id": data.dataset_id, "subset_sha256": _sha256(_subset_path(task)),
        "train_demo_count": len(train_demos), "heldout_demo_count": len(heldout_demos),
        "train_transition_count": len(train_rows), "train_chunk_count": len(constraints),
        "heldout_chunk_count": len(heldout_rows), "steps": 20_000,
        "elapsed_seconds": time.perf_counter() - started, "checkpoint": str(checkpoint.relative_to(ROOT)),
        "heldout_chunk_violation_threshold": 6.25,
        "heldout_chunk_violation_fraction": violation,
        "heldout_distance_p50_p90": [float(np.quantile(distances, .5)), float(np.quantile(distances, .9))],
        "passed": bool(violation <= .05),
    }
    _dump(base / "summary.json", result)
    (base / "dtheta_config.json").write_text(json.dumps(dmeta, indent=2, sort_keys=True) + "\n")
    frame_path.unlink(missing_ok=True)
    return result


def _canonical_full_window(obs: np.ndarray, lo: int, row: int) -> np.ndarray:
    start = max(lo, row - WINDOW + 1)
    frames = np.asarray(obs[start:row + 1], dtype=np.float32).copy()
    if len(frames) < WINDOW:
        frames = np.concatenate((np.repeat(frames[:1], WINDOW - len(frames), axis=0), frames), axis=0)
    for begin, end in ((3, 7), (12, 16), (19, 23)):
        quat = frames[:, begin:end]
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
        quat *= np.where(quat[:, 3:4] < 0.0, -1.0, 1.0)
        frames[:, begin:end] = quat
    return frames.reshape(-1)


def _quantile(values, qs=(.1, .5, .9)):
    arr = np.asarray(values, dtype=np.float64)
    return [float(x) for x in np.quantile(arr, qs)] if len(arr) else [None] * len(qs)


def _graph_stage(task: str, watch: RSSWatch) -> dict:
    from experiments.v08_runtime import load_quasimetric_checkpoint, make_distance_predictor
    from experiments.v20f_diagnostics import _demo_move_nodes, _dtheta_window_for_demo
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.robomimic import array_content_sha256

    data, quat_order = _load_data(task)
    n, demos = len(data.observations), len(data.demo_names)
    # Keep the exact raw observation bytes for DQC sidecar hashes. Use a
    # separate copy in validated xyzw order only for world-pose geometry.
    geometry_obs = np.asarray(data.observations, dtype=np.float32).copy()
    if quat_order == "wxyz":
        raw = geometry_obs[:, 19:23].copy()
        geometry_obs[:, 19:23] = raw[:, [1, 2, 3, 0]]
    success = np.asarray([np.any(data.rewards[int(lo):int(hi)] > 0.0)
                          for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])], dtype=np.bool_)
    protocol = make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
    goal_rows = np.asarray(protocol["goal_state_rows"], dtype=np.int64)
    c0 = np.full(n, np.inf, dtype=np.float64)
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        if success[demo_id]:
            c0[lo:hi] = np.maximum(0, int(goal_rows[demo_id]) - np.arange(lo, hi))

    node_rows, node_demos, node_los, node_his, node_frames, node_settling_frames = [], [], [], [], [], []
    bridge_nodes = []
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        if task == "square":
            settling_frame, first_move, pre_frames = settling_movement_nodes(
                geometry_obs[lo:hi], enabled=True,
            )
        else:
            settling_frame = None
            first_move, pre_frames = _demo_move_nodes(geometry_obs[lo:hi])
        eligible = set(int(x) for x in pre_frames)
        for frame in range(0, hi - lo, WINDOW):
            idx = len(node_rows)
            row = lo + frame
            node_rows.append(row); node_demos.append(demo_id); node_los.append(lo); node_his.append(hi); node_frames.append(frame)
            node_settling_frames.append(settling_frame)
            if frame in eligible:
                bridge_nodes.append(idx)
    node_rows = np.asarray(node_rows, dtype=np.int64)
    node_demos = np.asarray(node_demos, dtype=np.int32)
    node_los = np.asarray(node_los, dtype=np.int64)
    node_his = np.asarray(node_his, dtype=np.int64)
    node_frames = np.asarray(node_frames, dtype=np.int32)
    bridge_nodes = np.asarray(bridge_nodes, dtype=np.int32)
    node_count = len(node_rows)
    node_dir = _out(task) / "graph"
    node_dir.mkdir(parents=True, exist_ok=True)
    raw_path = node_dir / "retrieval_windows.npy"
    raw = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float32,
                                    shape=(node_count, WINDOW * 23))
    sum_x = np.zeros(WINDOW * 23, dtype=np.float64)
    sum_x2 = np.zeros(WINDOW * 23, dtype=np.float64)
    for i, (lo, row) in enumerate(zip(node_los, node_rows)):
        value = _canonical_full_window(geometry_obs, int(lo), int(row))
        raw[i] = value
        sum_x += value
        sum_x2 += value.astype(np.float64) ** 2
        if i % 2048 == 0:
            watch.set_counts(state_count=i, queue_size=node_count - i)
            watch.check()
    raw.flush()
    mean = sum_x / node_count
    std = np.sqrt(np.maximum(sum_x2 / node_count - mean ** 2, 0.0))
    std[std < 1e-6] = 1.0
    norm_path = node_dir / "retrieval_windows_standardized.npy"
    normalized = np.lib.format.open_memmap(norm_path, mode="w+", dtype=np.float32,
                                            shape=(node_count, WINDOW * 23))
    for lo in range(0, node_count, 4096):
        hi = min(node_count, lo + 4096)
        normalized[lo:hi] = ((raw[lo:hi].astype(np.float64) - mean) / std).astype(np.float32)
    normalized.flush()

    node_cells: list[tuple[int, ...]] = []
    for demo, row, lo, settle in zip(node_demos, node_rows, node_los, node_settling_frames):
        cell_row = int(lo) + int(settle) if task == "square" and settle is not None else int(row)
        pose = object_world_pose(geometry_obs[cell_row])
        node_cells.append(tuple(object_cell(pose, task)))
    dtheta_dir = _out(task) / "dtheta" / "step_020000"
    model, params, dmeta = load_quasimetric_checkpoint(
        dtheta_dir, input_dim=WINDOW * 10, expected_dataset_id=data.dataset_id
    )
    predictor = make_distance_predictor(model, params, batch_size=4096)
    # v2.0g bridge geometry uses the robot-only canonical 5-frame window,
    # standardized over eligible successful source nodes.
    from experiments.v20f_diagnostics import _canonical_window
    eligible_dest = np.asarray([i for i in bridge_nodes if success[int(node_demos[i])]], dtype=np.int32)
    if not len(eligible_dest):
        raise RuntimeError("graph has no successful pre-movement bridge nodes")
    robot_windows = np.stack([
        _canonical_window(geometry_obs[int(node_los[i]):int(node_his[i])], int(node_frames[i]))
        for i in eligible_dest
    ])
    rmean = robot_windows.mean(axis=0)
    rstd = robot_windows.std(axis=0)
    rstd[rstd < 1e-6] = 1.0
    robot_norm = ((robot_windows - rmean) / rstd).astype(np.float32)
    robot_tree_by_cell: dict[tuple[int, ...], tuple[np.ndarray, cKDTree]] = {}
    for cell in set(node_cells[int(i)] for i in eligible_dest):
        ids = np.asarray([j for j, idx in enumerate(eligible_dest) if node_cells[int(idx)] == cell], dtype=np.int32)
        robot_tree_by_cell[cell] = (ids, cKDTree(robot_norm[ids]))

    edge_capacity = max(1, len(bridge_nodes) * min(KNN_BRIDGES, max(1, len(eligible_dest))))
    edge_source = np.lib.format.open_memmap(node_dir / "bridge_source.npy", mode="w+", dtype=np.int32, shape=(edge_capacity,))
    edge_dest = np.lib.format.open_memmap(node_dir / "bridge_destination.npy", mode="w+", dtype=np.int32, shape=(edge_capacity,))
    edge_offsets = np.zeros(len(bridge_nodes) + 1, dtype=np.int64)
    cursor = 0
    for local, source_idx in enumerate(bridge_nodes):
        cell = node_cells[int(source_idx)]
        cell_local, tree = robot_tree_by_cell.get(cell, (None, None))
        destinations = []
        if tree is not None:
            src_window = _canonical_window(
                geometry_obs[int(node_los[source_idx]):int(node_his[source_idx])], int(node_frames[source_idx])
            )
            src_window = ((src_window - rmean) / rstd).astype(np.float32)
            same_demo_n = int(np.count_nonzero(node_demos[eligible_dest[cell_local]] == node_demos[source_idx]))
            ask = min(len(cell_local), KNN_BRIDGES + same_demo_n)
            _, nearest = tree.query(src_window, k=ask, workers=1)
            nearest = np.atleast_1d(nearest).astype(np.int64)
            candidate_nodes = eligible_dest[cell_local[nearest]]
            destinations = [int(j) for j in candidate_nodes if node_demos[j] != node_demos[source_idx]][:KNN_BRIDGES]
        edge_offsets[local] = cursor
        for dest in destinations:
            if cursor >= edge_capacity:
                raise RuntimeError("bridge edge allocation estimate was exceeded")
            edge_source[cursor] = int(source_idx)
            edge_dest[cursor] = int(dest)
            cursor += 1
        if local % 256 == 0:
            watch.set_counts(state_count=local, queue_size=len(bridge_nodes) - local)
            watch.check()
    edge_offsets[-1] = cursor
    edge_source.flush(); edge_dest.flush()
    edge_source = edge_source[:cursor]
    edge_dest = edge_dest[:cursor]
    tau_path = node_dir / "bridge_dtheta.npy"
    bridge_tau = np.lib.format.open_memmap(tau_path, mode="w+", dtype=np.float32, shape=(cursor,))
    dtheta_windows_path = node_dir / "dtheta_windows.npy"
    dtheta_windows = np.lib.format.open_memmap(dtheta_windows_path, mode="w+", dtype=np.float32,
                                                shape=(node_count, WINDOW * 10))
    for i in range(node_count):
        node = {"lo": int(node_los[i]), "hi": int(node_his[i]), "frame": int(node_frames[i])}
        dtheta_windows[i] = _dtheta_window_for_demo(data, node, dmeta)[0]
    dtheta_windows.flush()
    for lo in range(0, cursor, 4096):
        hi = min(cursor, lo + 4096)
        src = np.asarray(edge_source[lo:hi], dtype=np.int64)
        dst = np.asarray(edge_dest[lo:hi], dtype=np.int64)
        bridge_tau[lo:hi] = np.asarray(predictor(dtheta_windows[src], dtheta_windows[dst]), dtype=np.float32).reshape(-1)
        if lo % (4096 * 16) == 0:
            watch.set_counts(state_count=lo, queue_size=cursor - hi)
            watch.check()
    bridge_tau.flush()

    phi = np.full(n, np.inf, dtype=np.float64)
    selected_destination = np.full(n, -1, dtype=np.int32)
    accepted_edges = 0
    for local, source_idx in enumerate(bridge_nodes):
        start, stop = int(edge_offsets[local]), int(edge_offsets[local + 1])
        if start == stop:
            continue
        taus = np.asarray(bridge_tau[start:stop], dtype=np.float64)
        destinations = np.asarray(edge_dest[start:stop], dtype=np.int32)
        dest_rows = node_rows[destinations]
        okay = np.isfinite(taus) & (taus <= TAU_MAX) & np.isfinite(c0[dest_rows])
        if not np.any(okay):
            continue
        scores = taus[okay] + c0[dest_rows[okay]] + LAMBDA_T
        best_local = int(np.argmin(scores))
        valid_dest = destinations[okay]
        row = int(node_rows[source_idx])
        phi[row] = float(scores[best_local])
        selected_destination[row] = int(valid_dest[best_local])
        accepted_edges += int(np.count_nonzero(okay))

    cost = np.full(n, np.inf, dtype=np.float64)
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        goal = int(goal_rows[demo_id]) if success[demo_id] else hi + 1
        for row in range(hi - 1, lo - 1, -1):
            if success[demo_id] and row >= goal:
                cost[row] = 0.0
                continue
            tail = cost[row + 1] + 1.0 if row + 1 < hi and np.isfinite(cost[row + 1]) else np.inf
            cost[row] = min(tail, phi[row])

    # Gamma-power targets and AWR are row aligned. Valid critic starts have a
    # complete five-action chunk and stop before the demo's terminal row.
    valid = np.zeros(n, dtype=np.bool_)
    y = np.zeros(n, dtype=np.float32)
    awr = np.zeros(n, dtype=np.float32)
    k_rows = np.full(n, H + 1, dtype=np.int32)
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        if hi - lo > H:
            valid[lo:hi - H] = True
        rows = np.arange(lo, hi, dtype=np.int64)
        if success[demo_id]:
            k = np.maximum(0, int(goal_rows[demo_id]) - rows)
            k_rows[lo:hi] = k.astype(np.int32)
            direct = k <= H
            y[lo:hi][direct] = np.power(GAMMA, k[direct]).astype(np.float32)
        for row in range(lo, hi):
            end = row + H
            if end >= hi:
                continue
            if success[demo_id] and k_rows[row] <= H:
                continue
            endpoint_cost = float(cost[end])
            if np.isfinite(endpoint_cost):
                y[row] = np.float32(GAMMA ** (H + endpoint_cost))
        for row in range(lo, hi):
            end = row + H
            if end >= hi:
                continue
            cs, ce = float(cost[row]), float(cost[end])
            if np.isfinite(cs) and np.isfinite(ce):
                awr[row] = np.float32(np.exp((cs - (H + ce)) / H))

    # Validate the compact absorbing sampler's direct targets on critic-valid rows.
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.datasets import CSingleDataset, Dataset
    from utils.robomimic import load_robomimic_fields
    fields, _ = load_robomimic_fields(task, str(_subset_path(task)), protocol="absorbing_goal", dataset_type="mh")
    compact_view = CSingleDataset(Dataset.create(**fields),
                                  {"backup_horizon": H, "discount": GAMMA, "critic_mode": "td", "policy_chunk_size": H},
                                  robomimic_absorbing_goals=True)
    direct_valid = valid & (k_rows <= H)
    direct_rows = np.flatnonzero(direct_valid)
    sampler_target = np.empty(len(direct_rows), dtype=np.float32)
    for lo in range(0, len(direct_rows), 4096):
        hi = min(len(direct_rows), lo + 4096)
        sampler_target[lo:hi] = compact_view.sample(hi-lo, idxs=direct_rows[lo:hi])["high_value_rewards"]
    direct_expected = np.power(GAMMA, k_rows[direct_rows]).astype(np.float32)
    sampler_error = np.abs(sampler_target - direct_expected)
    g1_passed = (
        int(np.count_nonzero(protocol["masks"] == 0.0)) == int(sum(
            max(0, int(hi) - int(goal_rows[i])) if success[i] else 0
            for i, hi in enumerate(data.demo_offsets[1:])
        ))
        and int(np.count_nonzero(protocol["terminals"])) == demos
        and int(np.count_nonzero(protocol["valids"] == 0.0)) == demos
        and int(np.count_nonzero(direct_valid)) > 0
        and (len(sampler_error) == 0 or float(np.max(sampler_error)) == 0.0)
    )
    graph_direct = valid & (k_rows <= H)
    direct_graph_error = np.abs(y[graph_direct] - np.power(GAMMA, k_rows[graph_direct]).astype(np.float32))
    continuation_rows = valid & (k_rows > H)
    continuation_exponents = []
    for row in np.flatnonzero(continuation_rows):
        end = int(row + H)
        if np.isfinite(cost[end]):
            continuation_exponents.append(abs((math.log(max(float(y[row]), 1e-38)) / math.log(GAMMA))
                                              - (H + float(cost[end]))))

    # GSR retrieval-only weights: all chunk nodes retrieve their self plus K
    # nearest nodes; V1 graph edges above remain unchanged and are not augmented.
    tree = cKDTree(np.asarray(normalized))
    M_eff, K_eff = min(M, node_count), min(K, max(0, node_count - 1))
    _, m_neighbors = tree.query(np.asarray(normalized), k=M_eff, workers=1)
    m_neighbors = np.asarray(m_neighbors, dtype=np.int64).reshape(node_count, M_eff)
    temporal_prev = np.full(node_count, -1, dtype=np.int64)
    temporal_next = np.full(node_count, -1, dtype=np.int64)
    demo_to_nodes: dict[int, list[int]] = {}
    for i, demo in enumerate(node_demos):
        demo_to_nodes.setdefault(int(demo), []).append(i)
    for ids in demo_to_nodes.values():
        for pos, idx in enumerate(ids):
            if pos:
                temporal_prev[idx] = ids[pos - 1]
            if pos + 1 < len(ids):
                temporal_next[idx] = ids[pos + 1]
    raw_tol = np.zeros(node_count, dtype=np.float64)
    for i in range(node_count):
        neighbors = [int(x) for x in (temporal_prev[i], temporal_next[i]) if x >= 0]
        if neighbors:
            raw_tol[i] = np.mean(np.linalg.norm(np.asarray(normalized[neighbors]) - normalized[i], axis=1))
    tau_v = np.maximum(raw_tol[m_neighbors].mean(axis=1), 1e-6)
    qtilde = np.full(node_count, -np.inf, dtype=np.float64)
    for i, row in enumerate(node_rows):
        lo, hi = int(node_los[i]), int(node_his[i])
        end = min(int(row) + H, hi - 1)
        if np.isfinite(cost[end]):
            qtilde[i] = -1.0 - float(cost[end]) / H
    node_weight = np.zeros(node_count, dtype=np.float64)
    for i in range(node_count):
        _, nearest = tree.query(np.asarray(normalized[i]), k=min(node_count, K_eff + 1), workers=1)
        nearest = np.atleast_1d(nearest).astype(np.int64)
        nearest = nearest[nearest != i][:K_eff]
        candidates = np.concatenate(([i], nearest))
        distances = np.linalg.norm(np.asarray(normalized[candidates]) - normalized[i], axis=1)
        logits = TASKS[task]["beta1"] * (-distances / tau_v[i]) + TASKS[task]["beta2"] * qtilde[candidates]
        finite_logits = np.isfinite(logits)
        if not np.any(finite_logits):
            node_weight[i] += 1.0
        else:
            vals = logits[finite_logits]
            probs = np.exp(vals - np.max(vals))
            probs /= probs.sum()
            np.add.at(node_weight, candidates[finite_logits], probs)
        if i % 2048 == 0:
            watch.set_counts(state_count=i, queue_size=node_count - i)
            watch.check()

    gsr_weights = np.zeros(n, dtype=np.float32)
    # A node is the v2.0g five-frame subsampled segment start; propagate its
    # accumulated retrieval mass to the corresponding five transition rows.
    for idx, (row, hi) in enumerate(zip(node_rows, node_his)):
        end = min(int(row) + H, int(hi))
        gsr_weights[int(row):end] = np.float32(node_weight[idx])

    # Metrics and row-alignment sidecars.
    graph_dir = _out(task) / "graph"
    graph_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in (("cost_steps.npy", cost.astype(np.float32)), ("own_cost_steps.npy", c0.astype(np.float32)),
                      ("graph_targets.npy", y), ("graph_target_valid.npy", valid),
                      ("graph_adv_weights.npy", awr), ("gsr_retrieval_weights.npy", gsr_weights),
                      ("goal_masks.npy", protocol["masks"]), ("terminals.npy", protocol["terminals"]),
                      ("valids.npy", protocol["valids"])):
        np.save(graph_dir / name, arr, allow_pickle=False)
    target_path = graph_dir / "graph_targets.npz"
    np.savez_compressed(target_path, y=y, valid=valid, loss_mask=valid)
    common_meta = {
        "dataset_id": data.dataset_id, "row_count": n, "h": H, "gamma": GAMMA,
        "observations_content_sha256": array_content_sha256(data.observations),
        "actions_content_sha256": array_content_sha256(data.actions),
        "y_content_sha256": array_content_sha256(y),
        "valid_content_sha256": array_content_sha256(valid),
        "loss_mask_content_sha256": array_content_sha256(valid),
        "graph_hash": _array_hash(cost.astype(np.float32)),
    }
    _dump(target_path.with_suffix(".json"), {
        "schema_version": "robomimic_v21_gsr_graph_targets_v1", **common_meta,
        "target_definition": "gamma^k for successful direct targets k<=5; otherwise gamma^(5+C_graph(t+5)); zero for unreachable continuation",
        "heldout_demo_ids": [],
    })
    for name, schema, arr, definition in (
        ("gsr_retrieval_weights", "robomimic_v21_gsr_retrieval_weights_v1", gsr_weights,
         "GSR retrieval softmax allocations over selected subset nodes; no GSR graph augmentation"),
        ("graph_adv_weights", "robomimic_v21_gsr_graph_adv_weights_v1", awr,
         "zero if either C endpoint is infinite; otherwise exp((C(s)-(5+C(s')))/5)"),
    ):
        npy = graph_dir / f"{name}.npy"
        _dump(npy.with_suffix(".json"), {
            "schema_version": schema, "dataset_id": data.dataset_id, "row_count": n,
            "qc_observations_content_sha256": array_content_sha256(data.observations),
            "actions_content_sha256": array_content_sha256(data.actions),
            "weights_content_sha256": array_content_sha256(arr), "normalization": "none",
            "graph_hash": common_meta["graph_hash"], "definition": definition,
        })

    actor_rows = np.zeros(n, dtype=np.bool_)
    # The DQC actor's final action of a five-step chunk must be a valid row.
    for lo_raw, hi_raw in zip(data.demo_offsets[:-1], data.demo_offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        if hi - lo >= H:
            actor_rows[lo:hi - H] = True
    goal_by_row = success[data.source_demo]
    qualities = data.worker_skill
    def weight_stats(weights):
        selected = weights[actor_rows]
        sum_w = float(selected.sum())
        sum_w2 = float(np.square(selected.astype(np.float64)).sum())
        by_quality = {}
        for skill in ("worse", "okay"):
            mask = (qualities == SKILL_ID[skill]) & actor_rows
            vals = weights[mask]
            by_quality[skill] = {
                "rows": int(mask.sum()), "weight_sum": float(vals.sum()),
                "mean_per_row": float(vals.mean()) if len(vals) else None,
            }
        return {
            "actor_rows": int(actor_rows.sum()), "p10_p50_p90": _quantile(selected),
            "zero_rows": int(np.count_nonzero(selected == 0.0)),
            "zero_fraction": float(np.mean(selected == 0.0)) if len(selected) else None,
            "effective_sample_size": (sum_w * sum_w / sum_w2) if sum_w2 else 0.0,
            "weight_sum": sum_w, "by_quality": by_quality,
            "all_rows_p10_p50_p90": _quantile(weights),
        }
    successful_nodes = success[node_demos]
    finite_cost = np.isfinite(cost[node_rows])
    shorter = successful_nodes & finite_cost & (cost[node_rows] < c0[node_rows] - 1e-8)
    reduction = c0[node_rows[shorter]] - cost[node_rows[shorter]]
    by_quality_g3 = {}
    for skill in ("worse", "okay"):
        subset = (data.demo_skill[node_demos] == SKILL_ID[skill])
        short = shorter & subset
        red = c0[node_rows[short]] - cost[node_rows[short]]
        by_quality_g3[skill] = {
            "node_count": int(subset.sum()),
            "C_less_C0_fraction": float(np.mean(short[subset])) if np.any(subset) else None,
            "shortening_frames_p50_p90": _quantile(red, (.5, .9)),
            "finite_C_fraction": float(np.mean(finite_cost[subset])) if np.any(subset) else None,
        }
    start_cost_by_skill = {}
    for skill in ("worse", "okay"):
        ids = np.flatnonzero(data.demo_skill == SKILL_ID[skill])
        values = [float(cost[int(data.demo_offsets[i])] / data.demo_lengths[i]) for i in ids]
        median_value = float(np.median(values)) if values else None
        start_cost_by_skill[skill] = {
            "finite_start_count": int(np.count_nonzero(np.isfinite(values))),
            "unreachable_start_count": int(np.count_nonzero(~np.isfinite(values))),
            "demo_count": int(len(ids)),
            "C_start_over_demo_length_median": median_value if median_value is None or np.isfinite(median_value) else "Infinity",
        }
    g1 = {
        "goal_rows": int(np.count_nonzero(protocol["masks"] == 0.0)),
        "masks_zero_rows": int(np.count_nonzero(protocol["masks"] == 0.0)),
        "goal_rows_in_failed_demos": int(np.count_nonzero((~success[data.source_demo]) & (protocol["masks"] == 0.0))),
        "terminal_rows": int(np.count_nonzero(protocol["terminals"])),
        "expected_terminals": demos,
        "valid_zero_rows": int(np.count_nonzero(protocol["valids"] == 0.0)),
        "valid_complete_h5_rows": int(valid.sum()),
        "direct_k_le_5_starts": int(np.count_nonzero(k_rows <= H)),
        "direct_critic_valid_starts": int(len(direct_rows)),
        "sampler_direct_target_max_abs_error": float(np.max(sampler_error)) if len(sampler_error) else None,
        "goal_start_target_one": bool(np.all(y[valid & (k_rows == 0)] == 1.0)),
        "graph_direct_target_max_abs_error": float(np.max(direct_graph_error)) if len(direct_graph_error) else None,
        "continuation_exponent_max_abs_error": max(continuation_exponents) if continuation_exponents else None,
    }
    g2 = {
        "dtheta_heldout_chunk_violation_fraction": json.loads((_out(task) / "dtheta/summary.json").read_text())["heldout_chunk_violation_fraction"],
        "dtheta_gate_threshold": .05,
        "passed": json.loads((_out(task) / "dtheta/summary.json").read_text())["passed"],
    }
    g3 = {
        "node_count": int(node_count), "bridge_eligible_node_count": int(len(bridge_nodes)),
        "finite_C_success_node_fraction": float(np.mean(finite_cost[success[node_demos]])) if np.any(success[node_demos]) else None,
        "finite_C_failure_node_fraction": float(np.mean(finite_cost[~success[node_demos]])) if np.any(~success[node_demos]) else None,
        "accepted_bridge_candidates": int(accepted_edges),
        "C_less_C0_success_node_fraction": float(np.mean(shorter[successful_nodes])) if np.any(successful_nodes) else None,
        "successful_node_shortening_frames_p50_p90": _quantile(reduction, (.5, .9)),
        "by_quality": by_quality_g3,
        "start_C_over_demo_length_by_quality": start_cost_by_skill,
        "all_success_rows_C_le_C0": bool(np.all(cost[np.isfinite(c0)] <= c0[np.isfinite(c0)] + 1e-8)),
    }
    g4 = {"gsr_retrieval": weight_stats(gsr_weights), "graph_adv": weight_stats(awr)}
    gates = {
        "task": task,
        "dataset_id": data.dataset_id,
        "subset_sha256": _sha256(_subset_path(task)),
        "row_count": n,
        "quality_demo_counts": {s: int(np.count_nonzero(data.demo_skill == SKILL_ID[s])) for s in SKILLS},
        "G1": g1, "G2": g2, "G3": g3, "G4": g4,
        "graph_config": {
            "node_stride": WINDOW, "bridge_rule": "v2.0g V1 pre-movement quiet chunk nodes, same 2 cm object cell, kNN 64, d_theta <= 80, Lambda=10.5",
            "bridge_candidates": "all selected nodes query; only successful nodes with finite C0 can be bridge destinations",
            "graph_loss_mask": "all complete h=5 selected-subset rows; no held-out demos",
            "gamma": GAMMA, "h": H, "quaternion_order": quat_order,
        },
        "gsr_config": {
            "paper_task": TASKS[task]["gsr_reference"],
            "beta1": TASKS[task]["beta1"], "beta2": TASKS[task]["beta2"],
            "alpha": TASKS[task]["alpha"], "M": M, "K": K,
            "M_K_note": "Table IV lists beta1, beta2, alpha only; paper gives no M or K. M=K=16 used as the missing-neighbor-count fallback.",
            "alpha_effect": "recorded from Table IV; no GSR graph augmentation is used",
            "retrieval_feature": "standardized canonical trailing 5x23 low-dimensional observation window; quaternion blocks normalized and sign-canonicalized",
        },
        "passed": bool(g1_passed and g2["passed"] and g3["all_success_rows_C_le_C0"]
                       and g1["goal_rows_in_failed_demos"] == 0
                       and g1["terminal_rows"] == demos and g1["valid_zero_rows"] == demos
                       and g1["direct_k_le_5_starts"] > 0
        and g1["sampler_direct_target_max_abs_error"] == 0.0
        and g1["goal_start_target_one"]
        and g1["graph_direct_target_max_abs_error"] == 0.0
        and (g1["continuation_exponent_max_abs_error"] is None
             or g1["continuation_exponent_max_abs_error"] < 1e-3)
        and g3["finite_C_success_node_fraction"] == 1.0),
    }
    _dump(graph_dir / "gates.json", gates)
    watch.set_counts(state_count=node_count, queue_size=0)
    watch.check()
    return gates


def stage_graph(task: str, watch: RSSWatch) -> dict:
    # Persist and print every gate result even when one fails. The ordered run
    # driver performs the cross-task training stop after both A0 audits.
    return _graph_stage(task, watch)


def stage_summarize() -> dict:
    """Aggregate run CSV metrics without launching or reevaluating policies."""
    import csv
    result = {}
    for task in ("can", "square"):
        result[task] = {}
        for condition in ("BC", "GSR", "GRAPH"):
            run = _out(task) / "runs" / condition / "seed0"
            eval_path = next(run.glob("**/eval.csv"), None)
            if eval_path is None:
                continue
            with eval_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            metrics = {}
            for row in rows:
                step = int(float(row.get("step", 0)))
                for key, value in row.items():
                    if value is None or value == "":
                        continue
                    if "overall_success" not in key and "success_episode_length" not in key:
                        continue
                    try:
                        metrics.setdefault(key, {})[step] = float(value)
                    except ValueError:
                        continue
            result[task][condition] = {key: {str(k): v for k, v in values.items()}
                                       for key, values in metrics.items()}
    _dump(ROOT / "outputs/robomimic/v21/summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("select", "dtheta", "graph", "summarize"))
    parser.add_argument("--task", choices=tuple(TASKS))
    parser.add_argument("--memory-cap-bytes", type=int,
                        default=int(os.environ.get("V21_MEMORY_CAP_BYTES", "0")))
    parser.add_argument("--abort-json", type=Path,
                        default=Path(os.environ["V21_ABORT_JSON"]) if os.environ.get("V21_ABORT_JSON") else None)
    args = parser.parse_args()
    if args.stage != "summarize" and args.task is None:
        parser.error("--task is required for this stage")
    if args.stage == "select":
        if args.memory_cap_bytes <= 0 or args.abort_json is None:
            raise ValueError("v2.1 preparation stages require a memory cap and abort JSON path")
        with RSSWatch("v21-select", args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
            result = stage_select(args.task, watch)
    elif args.stage == "dtheta":
        if args.memory_cap_bytes <= 0 or args.abort_json is None:
            raise ValueError("v2.1 preparation stages require a memory cap and abort JSON path")
        with RSSWatch("v21-dtheta", args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
            result = stage_dtheta(args.task, watch)
    elif args.stage == "graph":
        if args.memory_cap_bytes <= 0 or args.abort_json is None:
            raise ValueError("v2.1 preparation stages require a memory cap and abort JSON path")
        with RSSWatch("v21-graph", args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
            result = stage_graph(args.task, watch)
    else:
        result = stage_summarize()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    if args.stage == "graph" and not result["passed"]:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
