#!/usr/bin/env python3
"""Inverse graph-goal search and IK continuation study for v2.1iq."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]
import numpy as np

import v21fq_learned_arrival as fq
import v21fq_history as fqh
import v21oc_oracle_continuous_adv as oc

OUT = ROOT / "outputs/robomimic/square_mh/v21oc/inverse"
OLD = fq.OLD
LOCAL = fq.LOCAL
HIST = ROOT / "outputs/robomimic/square_mh/v21oc/learned_arrival_history"
BASELINE = ROOT / "outputs/robomimic/square_mh/v21oc/diag/baseline_100k"
ORACLE = ROOT / "outputs/robomimic/square_mh/v21oc/diag/oracle"
GRAPH = fq.GRAPH
DATA = fq.DATA
META_PATH = fq.META_PATH
RUN = fq.RUN
TAU = 6.2074664116
N_DECISIONS, N_CANDIDATES, K = 116, 32, 16
HORIZON, WORKERS = 400, 10
SUBSET_SHA = fq.EXPECTED["subset"]
COST_SHA = fq.EXPECTED["cost"]
META_SHA = fq.EXPECTED["metadata"]
ACTOR_SHA = "1d6e88ed6be82b20ebabad8f6c15ac8e33f1af082aea8770d99ff45d195be1d1"
CRITIC_TREE_SHA = "3b0b264947a1c333c0b71b650563d4b9eae7ce097c2b6e6b97ff24d38185feaa"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _append(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as dst:
        dst.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        dst.flush()
        os.fsync(dst.fileno())


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _save_npy(path: Path, values, dtype=None) -> None:
    arr = np.asarray(values, dtype=dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = np.lib.format.open_memmap(path, mode="w+", dtype=arr.dtype, shape=arr.shape)
    target[...] = arr
    target.flush()
    del target


def _local_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_file():
        return p
    for old in ("/home/url/graphcritic", "/home/yjw/graphcritic"):
        try:
            candidate = ROOT / p.relative_to(old)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(p)


def _gate() -> dict:
    import h5py

    required = {
        "subset_hdf5": DATA,
        "normalized_observation_memmap": OLD / "cache/normalized_obs.npy",
        "cost_steps": GRAPH / "cost_steps.npy",
        "candidate_x": fq.OUT / "candidate_x.npy",
        "candidate_actions": fq.OUT / "candidate_actions.npy",
        "candidate_s0": OLD / "candidate_s0.npy",
        "labels_r0": OLD / "labels_r0.npy",
        "labels_r1": OLD / "labels_r1.npy",
        "critic_sigma": OLD / "score_critic_sigma.npy",
        "support_u": OLD / "score_u.npy",
        "target_decisions": OLD / "target_decisions.json",
        "candidate_h1": HIST / "candidate_H1.npy",
        "candidate_h2": HIST / "candidate_H2.npy",
        "dataset_h1": HIST / "dataset_H1.npy",
        "dataset_h2": HIST / "dataset_H2.npy",
        "train_rows": fq.OUT / "train_rows.npy",
        "val_rows": fq.OUT / "val_rows.npy",
        "demo_offsets": fq.OUT / "demo_offsets.npy",
        "action_chunk_std_metadata": META_PATH,
        "actor_100k_ema": RUN / "params_100000.pkl",
        "g4_100k": ROOT / "outputs/robomimic/square_mh/v21oc/gates/g4_100000.json",
        "baseline_episode_jsonl": BASELINE / "episodes.jsonl",
        "oracle_decisions": ORACLE / "decisions.jsonl",
        "r0_seed_example": oc._single_run() / "flags.json",
        "o3_history_references": HIST / "offline_tables.json",
        "q_s0_reference": LOCAL / "q_d1_k16_s0.npy",
        "q_s3_h2_reference": HIST / "q_d1_k16_s3_H2.npy",
        "action_std_reference": META_PATH,
    }
    meta_for_paths, source_paths = fq._metadata()
    required.update({f"subset_{name}": path for name, path in source_paths.items()})
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("v2.1iq input missing: " + ", ".join(missing))
    paths = {"subset": DATA, "metadata": META_PATH, "cost_steps": GRAPH / "cost_steps.npy"}
    hashes = {key: _sha(path) for key, path in paths.items()}
    expected = {"subset": SUBSET_SHA, "metadata": META_SHA, "cost_steps": COST_SHA}
    if hashes != expected:
        raise RuntimeError(f"input SHA mismatch: {hashes}")
    arrays = {
        "normalized_obs": np.load(OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False),
        "cost_steps": np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False),
        "candidate_x": np.load(fq.OUT / "candidate_x.npy", mmap_mode="r", allow_pickle=False),
        "candidate_actions": np.load(fq.OUT / "candidate_actions.npy", mmap_mode="r", allow_pickle=False),
        "candidate_s0": np.load(OLD / "candidate_s0.npy", mmap_mode="r", allow_pickle=False),
        "labels_r0": np.load(OLD / "labels_r0.npy", mmap_mode="r", allow_pickle=False),
        "labels_r1": np.load(OLD / "labels_r1.npy", mmap_mode="r", allow_pickle=False),
        "critic_sigma": np.load(OLD / "score_critic_sigma.npy", mmap_mode="r", allow_pickle=False),
        "candidate_h1": np.load(HIST / "candidate_H1.npy", mmap_mode="r", allow_pickle=False),
        "candidate_h2": np.load(HIST / "candidate_H2.npy", mmap_mode="r", allow_pickle=False),
        "dataset_h1": np.load(HIST / "dataset_H1.npy", mmap_mode="r", allow_pickle=False),
        "dataset_h2": np.load(HIST / "dataset_H2.npy", mmap_mode="r", allow_pickle=False),
    }
    expected_shapes = {
        "normalized_obs": (48765, 23), "cost_steps": (48765,),
        "candidate_x": (116, 32, 23), "candidate_actions": (116, 32, 35),
        "candidate_s0": (116, 32, 23), "labels_r0": (116, 32), "labels_r1": (116, 32),
        "critic_sigma": (116, 32), "candidate_h1": (116, 23), "candidate_h2": (116, 35),
        "dataset_h1": (48765, 23), "dataset_h2": (48765, 35),
    }
    shapes = {}
    for name, arr in arrays.items():
        shapes[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        if arr.shape != expected_shapes[name]:
            raise RuntimeError(f"input shape mismatch {name}: {arr.shape}, expected {expected_shapes[name]}")
    source_shapes = {}
    for name, path in source_paths.items():
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        source_shapes[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    if source_shapes.get("observations", {}).get("shape") != [48765, 23] \
            or source_shapes.get("actions", {}).get("shape") != [48765, 7] \
            or source_shapes.get("action_chunks", {}).get("shape") != [48765, 35]:
        raise RuntimeError(f"subset action/observation source shape mismatch: {source_shapes}")
    meta = json.loads(META_PATH.read_text())
    sigma_a = np.asarray(meta.get("action_chunk_std_35d"), dtype=np.float64)
    if sigma_a.shape != (35,) or not np.isfinite(sigma_a).all() or np.any(sigma_a <= 0):
        raise RuntimeError(f"invalid action_chunk_std_35d: {sigma_a.shape}")
    actor_hash = _sha(RUN / "params_100000.pkl")
    if actor_hash != ACTOR_SHA:
        raise RuntimeError(f"actor EMA SHA mismatch: {actor_hash}")
    g4 = json.loads(required["g4_100k"].read_text())
    critic_hash = g4.get("evaluation_critic_tree_sha256")
    if critic_hash != CRITIC_TREE_SHA:
        raise RuntimeError(f"critic tree SHA mismatch: {critic_hash}")
    targets = json.loads((OLD / "target_decisions.json").read_text())
    if len(targets) != N_DECISIONS:
        raise RuntimeError(f"target decision count mismatch: {len(targets)}")
    target_counts = {str(t): sum(int(row["t"]) == t for row in targets) for t in (0, 50, 100, 150)}
    if target_counts != {"0": 29, "50": 29, "100": 29, "150": 29}:
        raise RuntimeError(f"target time counts mismatch: {target_counts}")
    train = np.load(fq.OUT / "train_rows.npy", mmap_mode="r", allow_pickle=False)
    val = np.load(fq.OUT / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(fq.OUT / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    split = json.loads((fq.OUT / "split.json").read_text())
    if len(split.get("training_demos", [])) != 135 or len(split.get("validation_demos", [])) != 15:
        raise RuntimeError(f"demo split mismatch: {split}")
    if len(offsets) != 151 or len(train) == 0 or len(val) == 0:
        raise RuntimeError(f"split row count mismatch train={len(train)} val={len(val)} offsets={len(offsets)}")
    with h5py.File(DATA, "r") as source:
        env_args = json.loads(source["data"].attrs["env_args"])
    controller = env_args["env_kwargs"]["controller_configs"]["body_parts"]["right"]
    if controller.get("type") != "OSC_POSE" or controller.get("input_ref_frame") != "world" \
            or not controller.get("control_delta"):
        raise RuntimeError(f"unexpected OSC config: {controller}")
    output_max_check = np.asarray(controller.get("output_max"), dtype=np.float64)
    if output_max_check.shape != (6,) or np.any(output_max_check <= 0) \
            or not np.all(output_max_check[:3] == output_max_check[0]) \
            or not np.all(output_max_check[3:] == output_max_check[3]):
        raise RuntimeError(f"OSC output_max is not compatible with scalar m_p/m_r: {output_max_check}")
    source_rows = sorted({(int(row["seed"]), int(row["decision"])) for row in targets})
    baseline = {int(row["seed"]): row for row in _jsonl(BASELINE / "episodes.jsonl")}
    if any(seed not in baseline for seed, _ in source_rows):
        raise FileNotFoundError("baseline episode JSONL missing a target seed")
    target_state_checks = []
    for seed, decision in source_rows:
        ep = baseline[seed]
        ep_path = Path(ep["episode_npz"])
        if not ep_path.is_absolute():
            ep_path = ROOT / ep_path
        if not ep_path.is_file():
            raise FileNotFoundError(ep_path)
        with np.load(ep_path, allow_pickle=False) as z:
            if decision >= len(z["env_t"]) or int(z["env_t"][decision]) != int(targets[next(i for i,r in enumerate(targets) if int(r["seed"]) == seed and int(r["decision"]) == decision)]["t"]):
                raise RuntimeError(f"baseline decision index mismatch {seed}:{decision}")
            if z["sim_state"].ndim != 2 or z["sim_state"].shape[1] <= 0:
                raise RuntimeError(f"sim_state shape mismatch {seed}:{decision}")
            target_state_checks.append({"seed": seed, "decision": decision,
                                        "sim_state_size": int(z["sim_state"].shape[1])})
    # The v2.1oc-r deterministic continuation seed function is the source for r=0 and r=1.
    seed_examples = {f"g0_{r}": oc._continuation_seed(1000, 0, 100) + r for r in (0, 1)}
    seed_examples.update({f"gtheta_{r}": oc._continuation_seed(1000, 0, 101) + r for r in (0, 1)})
    result = {
        "passed": True, "input_hashes": hashes, "actor_100k_ema_sha256": actor_hash,
        "critic_300k_tree_sha256": critic_hash, "shapes": shapes,
        "subset_source_shapes": source_shapes,
        "action_chunk_std_35d": sigma_a.tolist(), "demo_split": {
            "training_demos": 135, "validation_demos": 15,
            "training_rows_all": int(len(train)), "validation_rows_all": int(len(val))},
        "decision_count": len(targets), "candidate_count": N_DECISIONS * N_CANDIDATES,
        "target_counts_by_t": target_counts, "target_state_checks": target_state_checks,
        "continuation_seed_function": "v2.1oc._continuation_seed(blake2s(seed:decision:placeholder,digest_size=4)+r)",
        "continuation_seed_examples": seed_examples,
        "implementation_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "show", "-s", "--format=%H %s", "HEAD"], text=True).strip(),
        "osc_config": {key: controller.get(key) for key in
                       ("type", "input_ref_frame", "control_delta", "output_max", "output_min")},
        "env_name": env_args["env_name"], "env_kwargs": {
            "robots": env_args["env_kwargs"].get("robots"),
            "use_object_obs": env_args["env_kwargs"].get("use_object_obs"),
            "control_freq": env_args["env_kwargs"].get("control_freq")},
        "observation_slices": {
            "robot0_eef_pos": [0, 3], "robot0_eef_quat_xyzw": [3, 7],
            "robot0_gripper_qpos": [7, 9], "object_state": [9, 23],
            "nut_to_robot0_eef_pos": [9, 12], "nut_to_robot0_eef_quat": [12, 16],
            "SquareNut_world_pos": [16, 19], "SquareNut_world_quat_xyzw": [19, 23]},
        "osc_coordinate_convention": {
            "input_ref_frame": "world", "control_delta": True,
            "position_delta_frame": "world", "rotation_update": "R_delta @ R_current"},
        "source_files": {
            "nut_sensor_order": ".pixi/envs/bench/lib/python3.11/site-packages/robosuite/environments/manipulation/nut_assembly.py:564-575",
            "nut_world_quaternion_xyzw": ".pixi/envs/bench/lib/python3.11/site-packages/robosuite/environments/manipulation/nut_assembly.py:557-559",
            "eef_quaternion_xyzw": ".pixi/envs/bench/lib/python3.11/site-packages/robosuite/robots/robot.py:409-430",
            "osc_rotation_delta": ".pixi/envs/bench/lib/python3.11/site-packages/robosuite/controllers/parts/arm/osc.py:255-262,376-391",
            "osc_config_defaults": ".pixi/envs/bench/lib/python3.11/site-packages/robosuite/controllers/parts/arm/osc.py:120-123,168-172",
        },
        "reference_files": {
            "q_s0_d1_k16": str(LOCAL / "q_d1_k16_s0.npy"),
            "q_s3_h2_d1_k16": str(HIST / "q_d1_k16_s3_H2.npy"),
            "critic_sigma": str(OLD / "score_critic_sigma.npy"),
            "labels": [str(OLD / "labels_r0.npy"), str(OLD / "labels_r1.npy")],
        },
        "observation_standardization": {
            "mean_dimension": len(meta["observation_mean"]),
            "std_dimension": len(meta["observation_std"]),
            "metadata_sha256": hashes["metadata"]},
    }
    _json(OUT / "input_gate.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _quat_rotations(raw):
    from scipy.spatial.transform import Rotation
    a = np.asarray(raw, dtype=np.float64)
    return Rotation.from_quat(a)


def _goal_features(xnorm, vnorm, wnorm, mean, std):
    """Build target-conditioned features in the world-frame OSC coordinates."""
    xraw = np.asarray(xnorm, dtype=np.float64) * std + mean
    wraw = np.asarray(wnorm, dtype=np.float64) * std + mean
    current_nut_p, target_nut_p = xraw[..., 16:19], wraw[..., 16:19]
    current_eef_p, target_eef_p = xraw[..., 0:3], wraw[..., 0:3]
    open_mask = xraw[..., 7] >= 0.02
    pstar = current_eef_p + (target_nut_p - current_nut_p)
    pstar[open_mask] = current_nut_p[open_mask] + (target_eef_p[open_mask] - target_nut_p[open_mask])
    rx = _quat_rotations(xraw[..., 3:7])
    rw = _quat_rotations(wraw[..., 3:7])
    rnx = _quat_rotations(xraw[..., 19:23])
    rnw = _quat_rotations(wraw[..., 19:23])
    # open: R_nut,x R_nut,w^T R_w; closed: (R_nut,w R_nut,x^T) R_x
    rstar_closed = rnw * rnx.inv() * rx
    rstar_open = rnx * rnw.inv() * rw
    from scipy.spatial.transform import Rotation
    rstar_quat = rstar_closed.as_quat()
    rstar_quat[open_mask] = rstar_open.as_quat()[open_mask]
    rstar = Rotation.from_quat(rstar_quat)
    delta_p = pstar - current_eef_p
    delta_r = (rstar * rx.inv()).as_rotvec()
    # H1 is normalized x_t - x_(t-5); translation means cancel.
    velocity_p = np.asarray(vnorm, dtype=np.float64)[..., 0:3] * std[0:3]
    xprev_norm = np.asarray(xnorm, dtype=np.float64) - np.asarray(vnorm, dtype=np.float64)
    xprev_raw = xprev_norm * std + mean
    rprev = _quat_rotations(xprev_raw[..., 3:7])
    velocity_r = (rx * rprev.inv()).as_rotvec()
    goal_gripper = wraw[..., 7:9]
    return {"pstar": pstar, "rstar_quat": rstar.as_quat(), "delta_p": delta_p,
            "delta_r": delta_r, "velocity_p": velocity_p, "velocity_r": velocity_r,
            "goal_gripper": goal_gripper, "open": open_mask}


def _gtheta_extra(goals, vnorm):
    return np.concatenate([np.asarray(vnorm, dtype=np.float64), goals["delta_p"],
                           goals["delta_r"], goals["goal_gripper"]], axis=-1)


def _fit_g0_coefficients(features, actions, output_max):
    acts = np.asarray(actions, dtype=np.float64).reshape(-1, 5, 7)
    pos_x = np.stack([features["delta_p"] / (5.0 * output_max[0]),
                      -features["velocity_p"] / (5.0 * output_max[0])], axis=-1)
    rot_x = np.stack([features["delta_r"] / (5.0 * output_max[3]),
                      -features["velocity_r"] / (5.0 * output_max[3])], axis=-1)
    pos_x = np.broadcast_to(pos_x[:, None, :, :], (len(acts), 5, 3, 2)).reshape(-1, 2)
    rot_x = np.broadcast_to(rot_x[:, None, :, :], (len(acts), 5, 3, 2)).reshape(-1, 2)
    pos_coef = np.linalg.lstsq(pos_x, acts[..., 0:3].reshape(-1), rcond=None)[0]
    rot_coef = np.linalg.lstsq(rot_x, acts[..., 3:6].reshape(-1), rcond=None)[0]
    return {"k_p": float(pos_coef[0]), "k_v": float(pos_coef[1]),
            "k_r": float(rot_coef[0]), "k_w": float(rot_coef[1])}


def _g0_predict(features, neighbor_actions, coeffs, output_max):
    n = len(features["delta_p"])
    pos = coeffs["k_p"] * features["delta_p"] / (5.0 * output_max[0]) \
        - coeffs["k_v"] * features["velocity_p"] / (5.0 * output_max[0])
    rot = coeffs["k_r"] * features["delta_r"] / (5.0 * output_max[3]) \
        - coeffs["k_w"] * features["velocity_r"] / (5.0 * output_max[3])
    result = np.empty((n, 5, 7), dtype=np.float64)
    result[:, :, 0:3] = np.clip(pos[:, None, :], -1.0, 1.0)
    result[:, :, 3:6] = np.clip(rot[:, None, :], -1.0, 1.0)
    result[:, :, 6] = np.asarray(neighbor_actions, dtype=np.float64).reshape(n, 5, 7)[:, :, 6]
    return result.reshape(n, 35)


def _prepare() -> dict:
    _gate_passed()
    meta, paths = fq._metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    obs = np.load(OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    action_chunks = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    h1 = np.load(HIST / "dataset_H1.npy", mmap_mode="r", allow_pickle=False)
    h2 = np.load(HIST / "dataset_H2.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(fq.OUT / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    train_rows0 = np.load(fq.OUT / "train_rows.npy", mmap_mode="r", allow_pickle=False)
    val_rows0 = np.load(fq.OUT / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    ends = np.empty(len(obs), dtype=np.int64)
    for start, stop in zip(offsets[:-1], offsets[1:]):
        ends[int(start):int(stop)] = int(stop) - 1
    valid = np.arange(len(obs), dtype=np.int64) + 5 <= ends
    train_rows = np.asarray(train_rows0[valid[train_rows0]], dtype=np.int64)
    val_rows = np.asarray(val_rows0[valid[val_rows0]], dtype=np.int64)
    if len(train_rows) == 0 or len(val_rows) == 0:
        raise RuntimeError("no valid j -> j+5 rows after demo boundary filtering")
    goal_train = _goal_features(np.asarray(obs[train_rows]), np.asarray(h1[train_rows]),
                                np.asarray(obs[train_rows + 5]), mean, std)
    goal_val = _goal_features(np.asarray(obs[val_rows]), np.asarray(h1[val_rows]),
                              np.asarray(obs[val_rows + 5]), mean, std)
    extra_train = _gtheta_extra(goal_train, np.asarray(h1[train_rows], dtype=np.float64))
    extra_val = _gtheta_extra(goal_val, np.asarray(h1[val_rows], dtype=np.float64))
    extra_mean = extra_train.mean(axis=0)
    extra_std = extra_train.std(axis=0)
    extra_std[extra_std < 1e-8] = 1.0
    train_inputs = np.concatenate([np.asarray(obs[train_rows], dtype=np.float32),
                                   np.asarray(h2[train_rows], dtype=np.float32),
                                   ((extra_train - extra_mean) / extra_std).astype(np.float32)], axis=1)
    val_inputs = np.concatenate([np.asarray(obs[val_rows], dtype=np.float32),
                                 np.asarray(h2[val_rows], dtype=np.float32),
                                 ((extra_val - extra_mean) / extra_std).astype(np.float32)], axis=1)
    train_actions = np.asarray(action_chunks[train_rows], dtype=np.float32).reshape(-1, 35)
    val_actions = np.asarray(action_chunks[val_rows], dtype=np.float32).reshape(-1, 35)
    if train_inputs.shape[1] != 89 or val_inputs.shape[1] != 89:
        raise RuntimeError(f"g_theta input shape mismatch: {train_inputs.shape}, {val_inputs.shape}")
    _save_npy(OUT / "prepared/train_inputs.npy", train_inputs, np.float32)
    _save_npy(OUT / "prepared/train_actions.npy", train_actions, np.float32)
    _save_npy(OUT / "prepared/val_inputs.npy", val_inputs, np.float32)
    _save_npy(OUT / "prepared/val_actions.npy", val_actions, np.float32)
    _save_npy(OUT / "prepared/train_rows.npy", train_rows, np.int64)
    _save_npy(OUT / "prepared/val_rows.npy", val_rows, np.int64)
    _json(OUT / "prepared/extra_standardization.json", {
        "mean": extra_mean.tolist(), "std": extra_std.tolist(),
        "dimensions": ["v_0..v_22", "delta_p_0..delta_p_2", "delta_r_0..delta_r_2", "goal_gripper_qpos_0..1"]})
    output_max = np.asarray(meta["env_controller_output_max"], dtype=np.float64) \
        if "env_controller_output_max" in meta else None
    with __import__("h5py").File(DATA, "r") as source:
        env_args = json.loads(source["data"].attrs["env_args"])
    controller = env_args["env_kwargs"]["controller_configs"]["body_parts"]["right"]
    output_max = np.asarray(controller["output_max"], dtype=np.float64)
    coeffs = _fit_g0_coefficients(goal_train, train_actions, output_max)
    _json(OUT / "g0_coefficients.json", {**coeffs, "output_max": output_max.tolist(),
        "training_rows": int(len(train_rows)), "validation_rows": int(len(val_rows)),
        "gripper_open_threshold_qpos0": 0.02,
        "position_and_rotation_command_frame": "world"})
    # Persist only small validation/inference state; the 48,765-row state and action arrays stay memmapped.
    _json(OUT / "prepare.json", {"passed": True, "training_rows": int(len(train_rows)),
        "validation_rows": int(len(val_rows)), "g_theta_input_dim": int(train_inputs.shape[1]),
        "g_theta_output_dim": 35, "extra_feature_dim": int(extra_train.shape[1]),
        "extra_std_floor_dims": int(np.count_nonzero(extra_train.std(axis=0) < 1e-8)),
        "output_max": output_max.tolist(), "g0_coefficients": coeffs,
        "train_action_min": float(train_actions.min()), "train_action_max": float(train_actions.max()),
        "val_action_min": float(val_actions.min()), "val_action_max": float(val_actions.max())})
    print(json.dumps(json.loads((OUT / "prepare.json").read_text()), indent=2), flush=True)
    return json.loads((OUT / "prepare.json").read_text())


def _gate_passed() -> dict:
    path = OUT / "input_gate.json"
    if not path.is_file():
        raise FileNotFoundError("run input_gate first")
    result = json.loads(path.read_text())
    if not result.get("passed"):
        raise RuntimeError(f"input gate failed: {result}")
    return result


def _model_factory(action_dim=35):
    from flax import linen as nn

    class InverseMLP(nn.Module):
        @nn.compact
        def __call__(self, x):
            for _ in range(3):
                x = nn.Dense(512)(x)
                x = nn.LayerNorm()(x)
                x = nn.gelu(x)
            return nn.Dense(action_dim)(x)
    return InverseMLP()


def _train(seed: int) -> dict:
    import flax
    import jax
    import jax.numpy as jnp
    import optax

    _gate_passed()
    train_x = np.load(OUT / "prepared/train_inputs.npy", mmap_mode="r", allow_pickle=False)
    train_y = np.load(OUT / "prepared/train_actions.npy", mmap_mode="r", allow_pickle=False)
    val_x = np.load(OUT / "prepared/val_inputs.npy", mmap_mode="r", allow_pickle=False)
    val_y = np.load(OUT / "prepared/val_actions.npy", mmap_mode="r", allow_pickle=False)
    model = _model_factory()
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, 89), dtype=jnp.float32))["params"]
    optimizer = optax.adamw(learning_rate=1e-3, weight_decay=1e-4)
    state = optimizer.init(params)

    @jax.jit
    def update(p, st, xb, yb):
        def loss_fn(pp):
            return jnp.mean(jnp.square(model.apply({"params": pp}, xb) - yb))
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, st = optimizer.update(grads, st, p)
        return optax.apply_updates(p, updates), st, loss

    @jax.jit
    def val_loss(p, xv, yv):
        return jnp.mean(jnp.square(model.apply({"params": p}, xv) - yv))

    rng = np.random.default_rng(seed)
    best_loss, best_step, best_params, non_improve = math.inf, 0, None, 0
    history = []
    started = time.perf_counter()
    devices = [str(device) for device in jax.devices()]
    for step in range(1, 50001):
        ids = rng.integers(0, len(train_x), size=1024, endpoint=False)
        params, state, train_loss = update(params, state, jnp.asarray(train_x[ids]), jnp.asarray(train_y[ids]))
        if step % 1000 == 0:
            value = float(val_loss(params, jnp.asarray(val_x), jnp.asarray(val_y)))
            improved = value < best_loss
            if improved:
                best_loss, best_step = value, step
                best_params = jax.tree_util.tree_map(lambda leaf: leaf.copy(), params)
                non_improve = 0
            else:
                non_improve += 1
            history.append({"step": step, "train_batch_mse": float(train_loss),
                            "validation_mse": value, "best_validation_mse": best_loss,
                            "improved": bool(improved), "consecutive_non_improvements": non_improve})
            _json(OUT / f"training/seed_{seed}/history.json", {"seed": seed, "history": history})
            print(json.dumps({"seed": seed, "step": step, "validation_mse": value,
                              "best_validation_mse": best_loss}), flush=True)
            if non_improve >= 5:
                break
    if best_params is None:
        raise RuntimeError(f"no validation checkpoint for seed {seed}")
    dest = OUT / f"training/seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "best_params.msgpack").write_bytes(flax.serialization.to_bytes(best_params))
    result = {"seed": seed, "input_dim": 89, "output_dim": 35,
              "training_rows": int(len(train_x)), "validation_rows": int(len(val_x)),
              "best_step": int(best_step), "stopped_step": int(history[-1]["step"]),
              "best_validation_mse": float(best_loss),
              "validation_mse_at_stop": float(history[-1]["validation_mse"]),
              "training_seconds": float(time.perf_counter() - started), "devices": devices,
              "params_sha256": _sha(dest / "best_params.msgpack"),
              "passed": True}
    _json(dest / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _load_theta():
    import flax
    import jax
    import jax.numpy as jnp
    _gate_passed()
    model = _model_factory()
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 89), dtype=jnp.float32))["params"]
    params, results = [], []
    for seed in range(5):
        folder = OUT / f"training/seed_{seed}"
        if not (folder / "best_params.msgpack").is_file() or not (folder / "result.json").is_file():
            raise FileNotFoundError(f"g_theta seed {seed} missing")
        params.append(flax.serialization.from_bytes(template, (folder / "best_params.msgpack").read_bytes()))
        results.append(json.loads((folder / "result.json").read_text()))
    return model, params, results


def _theta_inputs(xnorm, h2, h1, wnorm, mean, std, extra_mean, extra_std):
    goals = _goal_features(xnorm, h1, wnorm, mean, std)
    extra = (_gtheta_extra(goals, h1) - extra_mean) / extra_std
    result = np.concatenate([np.asarray(xnorm, dtype=np.float32), np.asarray(h2, dtype=np.float32),
                             np.asarray(extra, dtype=np.float32)], axis=-1)
    return result, goals


def _theta_predict(model, params, inputs):
    import jax
    import jax.numpy as jnp
    x = jnp.asarray(inputs, dtype=jnp.float32)
    preds = [np.asarray(jax.device_get(model.apply({"params": p}, x)), dtype=np.float64) for p in params]
    return np.clip(np.mean(np.stack(preds), axis=0), -1.0, 1.0)


def _target_sets(obs_norm, offsets, query_x):
    from scipy.spatial import cKDTree
    ends = np.empty(len(obs_norm), dtype=np.int64)
    for start, stop in zip(offsets[:-1], offsets[1:]):
        ends[int(start):int(stop)] = int(stop) - 1
    valid_j = np.flatnonzero(np.arange(len(obs_norm), dtype=np.int64) + 5 <= ends)
    tree = cKDTree(np.asarray(obs_norm[valid_j], dtype=np.float64), compact_nodes=True, balanced_tree=True)
    d, local = tree.query(np.asarray(query_x, dtype=np.float64), k=K, workers=1)
    rows = valid_j[np.asarray(local, dtype=np.int64)]
    d = np.asarray(d, dtype=np.float64)
    order = np.lexsort((rows, d), axis=1)
    rows = np.take_along_axis(rows, order, axis=1)
    targets = rows + 5
    return valid_j, rows, targets


def _pstats(values):
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    return {"p50": float(np.percentile(np.abs(v), 50)),
            "p90": float(np.percentile(np.abs(v), 90))}


def _action_error(pred, ref):
    delta = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(ref, dtype=np.float64)).reshape(-1, 5, 7)
    return {"position_command": _pstats(delta[..., 0:3]),
            "rotation_command": _pstats(delta[..., 3:6]),
            "gripper_command": _pstats(delta[..., 6])}


def _choose_min(scores, allowed, tie_metric=None):
    out = np.empty(len(scores), dtype=np.int64)
    fallback = np.zeros(len(scores), dtype=bool)
    for row in range(len(scores)):
        eligible = np.flatnonzero(allowed[row])
        if len(eligible) == 0:
            eligible = np.arange(scores.shape[1], dtype=np.int64)
            fallback[row] = True
        vals = np.asarray(scores[row, eligible], dtype=np.float64)
        best = float(np.min(vals))
        tied = eligible[vals == best]
        if tie_metric is not None and len(tied) > 1:
            metrics = np.asarray(tie_metric[row, tied], dtype=np.float64)
            tied = tied[metrics == np.min(metrics)]
        out[row] = int(np.min(tied))
    return out, fallback


def _references(groups):
    source = json.loads((HIST / "offline_tables.json").read_text())["O3"]
    result = {}
    old_names = {"s0_d1_k16": "q_d1_k16_s0", "s3_h2_d1_k16": "q_d1_k16_s3-H2",
                 "critic_sigma": "critic_sigma"}
    for group, indices in groups.items():
        result[group] = {}
        for label in ("mean_r0_r1", "r1_only"):
            rows = {name: float(source["top1_success_rate"][label][group][key])
                    for name, key in old_names.items()}
            rows["candidate_mean"] = float(source["candidate_mean"][group][label])
            rows["random20_min"] = float(source["random20"][group][label]["minimum_top1_success_rate"])
            rows["random20_max"] = float(source["random20"][group][label]["maximum_top1_success_rate"])
            result[group][label] = rows
    return result


def _offline() -> dict:
    import jax
    _gate_passed()
    prepare = json.loads((OUT / "prepare.json").read_text())
    model, params, train_results = _load_theta()
    meta, paths = fq._metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    extra_info = json.loads((OUT / "prepared/extra_standardization.json").read_text())
    extra_mean = np.asarray(extra_info["mean"], dtype=np.float64)
    extra_std = np.asarray(extra_info["std"], dtype=np.float64)
    obs = np.load(OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    offsets = np.load(fq.OUT / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    train_rows = np.load(OUT / "prepared/train_rows.npy", mmap_mode="r", allow_pickle=False)
    val_rows = np.load(OUT / "prepared/val_rows.npy", mmap_mode="r", allow_pickle=False)
    h1_all = np.load(HIST / "dataset_H1.npy", mmap_mode="r", allow_pickle=False)
    h2_all = np.load(HIST / "dataset_H2.npy", mmap_mode="r", allow_pickle=False)
    val_x = np.asarray(obs[val_rows], dtype=np.float64)
    val_h1 = np.asarray(h1_all[val_rows], dtype=np.float64)
    val_h2 = np.asarray(h2_all[val_rows], dtype=np.float64)
    val_w = np.asarray(obs[val_rows + 5], dtype=np.float64)
    val_inputs_eval, val_goals = _theta_inputs(val_x, val_h2, val_h1, val_w, mean, std, extra_mean, extra_std)
    val_inputs_train = np.load(OUT / "prepared/val_inputs.npy", mmap_mode="r", allow_pickle=False)
    input_check = float(np.max(np.abs(val_inputs_eval - np.asarray(val_inputs_train))))
    theta_val_train_path = _theta_predict(model, params, np.asarray(val_inputs_train))
    theta_val_eval_path = _theta_predict(model, params, val_inputs_eval)
    prediction_check = float(np.max(np.abs(theta_val_train_path - theta_val_eval_path)))
    coordinate_check = max(input_check, prediction_check)
    _json(OUT / "theta_coordinate_check.json", {"training_path_vs_evaluation_path_input_max_abs": input_check,
          "training_path_vs_evaluation_path_prediction_max_abs": prediction_check,
          "maximum_abs_difference": coordinate_check, "limit": 1e-5,
          "passed": bool(coordinate_check <= 1e-5)})
    if coordinate_check > 1e-5:
        raise RuntimeError(f"g_theta validation path difference {coordinate_check} > 1e-5")
    val_actions = np.asarray(actions[val_rows], dtype=np.float64).reshape(-1, 35)
    coeffs = json.loads((OUT / "g0_coefficients.json").read_text())
    output_max = np.asarray(coeffs["output_max"], dtype=np.float64)
    g0_val = _g0_predict(val_goals, val_actions, coeffs, output_max)
    o1_val = {"g0": _action_error(g0_val, val_actions),
              "g_theta": _action_error(theta_val_eval_path, val_actions)}

    targets_manifest = json.loads((OLD / "target_decisions.json").read_text())
    candidate_x_all = np.load(fq.OUT / "candidate_x.npy", mmap_mode="r", allow_pickle=False)
    candidate_x = np.asarray(candidate_x_all[:, 0, :], dtype=np.float64)
    candidate_h1 = np.asarray(np.load(HIST / "candidate_H1.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    candidate_h2 = np.asarray(np.load(HIST / "candidate_H2.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    candidate_s0 = np.load(OLD / "candidate_s0.npy", mmap_mode="r", allow_pickle=False)
    candidate_actions = np.load(fq.OUT / "candidate_actions.npy", mmap_mode="r", allow_pickle=False)
    _valid_target_sources, target_sources, target_nodes = _target_sets(obs, offsets, candidate_x)
    target_x = np.asarray(obs[target_nodes], dtype=np.float64)
    target_actions = np.asarray(actions[target_sources], dtype=np.float64).reshape(N_DECISIONS, K, 35)
    target_x_flat = target_x.reshape(-1, 23)
    repeat_x = np.repeat(candidate_x[:, None, :], K, axis=1).reshape(-1, 23)
    repeat_h1 = np.repeat(candidate_h1[:, None, :], K, axis=1).reshape(-1, 23)
    repeat_h2 = np.repeat(candidate_h2[:, None, :], K, axis=1).reshape(-1, 35)
    target_goals = _goal_features(repeat_x, repeat_h1, target_x_flat, mean, std)
    target_inverse_g0 = _g0_predict(target_goals, target_actions.reshape(-1, 35), coeffs, output_max).reshape(
        N_DECISIONS, K, 35)
    target_inputs_theta, _ = _theta_inputs(repeat_x, repeat_h2, repeat_h1, target_x_flat,
                                            mean, std, extra_mean, extra_std)
    target_inverse_theta = _theta_predict(model, params, target_inputs_theta).reshape(N_DECISIONS, K, 35)

    # Candidate O1 evaluates inverse action at each candidate's observed five-step arrival s0.
    s0_flat = np.asarray(candidate_s0, dtype=np.float64).reshape(-1, 23)
    current_x_flat = np.repeat(candidate_x[:, None, :], N_CANDIDATES, axis=1).reshape(-1, 23)
    h1_flat = np.repeat(candidate_h1[:, None, :], N_CANDIDATES, axis=1).reshape(-1, 23)
    h2_flat = np.repeat(candidate_h2[:, None, :], N_CANDIDATES, axis=1).reshape(-1, 35)
    s0_dist2 = np.sum(np.square(s0_flat.reshape(N_DECISIONS, N_CANDIDATES, 1, 23) - target_x[:, None, :, :]), axis=-1)
    true_target_index = np.argmin(s0_dist2, axis=-1)
    chosen_source_rows = np.take_along_axis(np.broadcast_to(target_sources[:, None, :],
        (N_DECISIONS, N_CANDIDATES, K)), true_target_index[:, :, None], axis=2).reshape(-1)
    g0_candidate_features = _goal_features(current_x_flat, h1_flat, s0_flat, mean, std)
    g0_candidate_actions = _g0_predict(g0_candidate_features, np.asarray(actions[chosen_source_rows]), coeffs,
                                       output_max)
    candidate_theta_inputs, _ = _theta_inputs(current_x_flat, h2_flat, h1_flat, s0_flat,
                                               mean, std, extra_mean, extra_std)
    theta_candidate_actions = _theta_predict(model, params, candidate_theta_inputs)
    candidate_actions_flat = np.asarray(candidate_actions, dtype=np.float64).reshape(-1, 35)
    o1_candidates = {"g0": _action_error(g0_candidate_actions, candidate_actions_flat),
                     "g_theta": _action_error(theta_candidate_actions, candidate_actions_flat)}

    sigma_a = np.asarray(meta["action_chunk_std_35d"], dtype=np.float64)
    dist_g0 = np.linalg.norm((np.asarray(candidate_actions, dtype=np.float64)[:, :, None, :] -
                              target_inverse_g0[:, None, :, :]) / sigma_a, axis=-1)
    dist_theta = np.linalg.norm((np.asarray(candidate_actions, dtype=np.float64)[:, :, None, :] -
                                 target_inverse_theta[:, None, :, :]) / sigma_a, axis=-1)
    assigned_g0 = np.argmin(dist_g0, axis=2)
    assigned_theta = np.argmin(dist_theta, axis=2)
    costs_target = np.asarray(costs[target_nodes], dtype=np.float64)
    q_g0 = np.take_along_axis(costs_target, assigned_g0, axis=1)
    q_theta = np.take_along_axis(costs_target, assigned_theta, axis=1)
    q_true = np.take_along_axis(costs_target, true_target_index, axis=1)
    true_dist = np.sqrt(np.take_along_axis(s0_dist2, true_target_index[:, :, None], axis=2)[..., 0])
    u = np.asarray(np.load(OLD / "score_u.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    support = u <= TAU
    # Selection ties: Q_inv uses action distance; Q_true uses the state distance to its assigned target.
    d_g0 = np.take_along_axis(dist_g0, assigned_g0[:, :, None], axis=2)[..., 0]
    d_theta = np.take_along_axis(dist_theta, assigned_theta[:, :, None], axis=2)[..., 0]
    selected_g0, fallback_g0 = _choose_min(q_g0, support, d_g0)
    selected_theta, fallback_theta = _choose_min(q_theta, support, d_theta)
    selected_true, fallback_true = _choose_min(q_true, support, true_dist)
    labels0 = np.asarray(np.load(OLD / "labels_r0.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    labels1 = np.asarray(np.load(OLD / "labels_r1.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    labels_mean = (labels0 + labels1) / 2.0
    groups = {"overall": np.arange(N_DECISIONS, dtype=np.int64)}
    for t in (0, 50, 100, 150):
        groups[str(t)] = np.asarray([i for i, row in enumerate(targets_manifest) if int(row["t"]) == t], dtype=np.int64)
    selected = {"Q_inv_g0": selected_g0, "Q_inv_g_theta": selected_theta, "Q_true": selected_true}
    o3 = {"mean_r0_r1": {}, "r1_only": {}}
    for label_name, labels in (("mean_r0_r1", labels_mean), ("r1_only", labels1)):
        for group_name, rows in groups.items():
            o3[label_name][group_name] = {
                name: {"success_rate": float(np.mean(labels[rows, idx[rows]])),
                       "selected_candidate_indices": idx[rows].astype(int).tolist()}
                for name, idx in selected.items()}
            o3[label_name][group_name]["candidate_mean_success_rate"] = float(np.mean(labels[rows]))
    agreement = {"g0": float(np.mean(assigned_g0 == true_target_index)),
                 "g_theta": float(np.mean(assigned_theta == true_target_index)),
                 "matches": {"g0": int(np.count_nonzero(assigned_g0 == true_target_index)),
                             "g_theta": int(np.count_nonzero(assigned_theta == true_target_index))},
                 "candidate_count": N_DECISIONS * N_CANDIDATES}
    best_graph_index = np.argmin(costs_target, axis=1)
    best_goal_nodes = np.take_along_axis(target_nodes, best_graph_index[:, None], axis=1)[:, 0]
    best_goal_sources = np.take_along_axis(target_sources, best_graph_index[:, None], axis=1)[:, 0]
    best_goal_actions = {
        "g0": target_inverse_g0[np.arange(N_DECISIONS), best_graph_index],
        "g_theta": target_inverse_theta[np.arange(N_DECISIONS), best_graph_index]}
    from scipy.spatial import cKDTree
    all_node_tree = cKDTree(np.asarray(obs, dtype=np.float64), compact_nodes=True, balanced_tree=True)
    _, current_nearest_nodes = all_node_tree.query(candidate_x, k=1, workers=1)
    current_nearest_nodes = np.asarray(current_nearest_nodes, dtype=np.int64)
    current_nearest_cost = np.asarray(costs[current_nearest_nodes], dtype=np.float64)
    goal_cost = np.asarray(costs[best_goal_nodes], dtype=np.float64)
    refs = _references(groups)
    result = {
        "passed": True, "g_theta_training": train_results,
        "coordinate_check": json.loads((OUT / "theta_coordinate_check.json").read_text()),
        "g0_coefficients": coeffs, "O1_validation": o1_val, "O1_candidates": o1_candidates,
        "O2_target_agreement": agreement, "O3": o3, "O3_previous_references": refs,
        "support": {"tau": TAU, "candidate_count_per_decision": int(support.sum(axis=1).mean()),
                    "fallback_decisions": {"g0": int(fallback_g0.sum()),
                                           "g_theta": int(fallback_theta.sum()),
                                           "Q_true": int(fallback_true.sum())}},
        "target_set": {"target_nodes_shape": list(target_nodes.shape),
                       "best_goal_nodes": best_goal_nodes.tolist(),
                       "best_goal_source_rows": best_goal_sources.tolist(),
                       "current_nearest_nodes": current_nearest_nodes.tolist(),
                       "best_goal_rank": best_graph_index.tolist(),
                       "goal_cost_minus_current_nearest_cost_p50": float(np.percentile(goal_cost-current_nearest_cost, 50))},
        "resources": {"jax_devices": [str(device) for device in jax.devices()]},
    }
    _save_npy(OUT / "target_nodes.npy", target_nodes, np.int64)
    _save_npy(OUT / "target_source_rows.npy", target_sources, np.int64)
    _save_npy(OUT / "target_inverse_g0.npy", target_inverse_g0, np.float32)
    _save_npy(OUT / "target_inverse_g_theta.npy", target_inverse_theta, np.float32)
    _save_npy(OUT / "goal_nodes.npy", best_goal_nodes, np.int64)
    _save_npy(OUT / "goal_source_rows.npy", best_goal_sources, np.int64)
    _save_npy(OUT / "current_nearest_nodes.npy", current_nearest_nodes, np.int64)
    _save_npy(OUT / "goal_actions_g0.npy", best_goal_actions["g0"], np.float32)
    _save_npy(OUT / "goal_actions_g_theta.npy", best_goal_actions["g_theta"], np.float32)
    _save_npy(OUT / "candidate_q_inv_g0.npy", q_g0, np.float32)
    _save_npy(OUT / "candidate_q_inv_g_theta.npy", q_theta, np.float32)
    _save_npy(OUT / "candidate_q_true.npy", q_true, np.float32)
    _save_npy(OUT / "candidate_target_g0.npy", assigned_g0, np.int16)
    _save_npy(OUT / "candidate_target_g_theta.npy", assigned_theta, np.int16)
    _save_npy(OUT / "candidate_target_true.npy", true_target_index, np.int16)
    _json(OUT / "offline.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _rollout() -> dict:
    import v21oc_oracle_continuous_adv as base
    _gate_passed()
    offline = json.loads((OUT / "offline.json").read_text())
    if not offline.get("passed") or not offline["coordinate_check"].get("passed"):
        raise RuntimeError("offline inverse results/coordinate check are incomplete")
    actor_fields, data, context, support = base._load_context()
    actor = base._load_agent(context, 100_000)
    if actor["checkpoint_sha256"] != ACTOR_SHA or actor["critic_tree_sha256"] != CRITIC_TREE_SHA:
        raise RuntimeError("actor/critic runtime checkpoint hash mismatch")
    targets = json.loads((OLD / "target_decisions.json").read_text())
    goal_actions = {
        "g0": np.load(OUT / "goal_actions_g0.npy", mmap_mode="r", allow_pickle=False),
        "g_theta": np.load(OUT / "goal_actions_g_theta.npy", mmap_mode="r", allow_pickle=False),
    }
    goal_nodes = np.load(OUT / "goal_nodes.npy", mmap_mode="r", allow_pickle=False)
    goal_sources = np.load(OUT / "goal_source_rows.npy", mmap_mode="r", allow_pickle=False)
    current_nearest_nodes = np.load(OUT / "current_nearest_nodes.npy", mmap_mode="r", allow_pickle=False)
    goal_costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)[goal_nodes]
    current_costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)[current_nearest_nodes]
    out_path = OUT / "rollouts.jsonl"
    previous_rows = _jsonl(out_path)
    complete = {(str(r["method"]), int(r["seed"]), int(r["decision"]), int(r["repeat"]))
                for r in previous_rows}
    tasks = []
    for row_ix, target in enumerate(targets):
        seed, decision, t = int(target["seed"]), int(target["decision"]), int(target["t"])
        episode_path = BASELINE / "episodes" / f"seed_{seed}.npz"
        with np.load(episode_path, allow_pickle=False) as episode:
            if decision >= len(episode["env_t"]) or int(episode["env_t"][decision]) != t:
                raise RuntimeError(f"sim-state row mismatch {seed}:{decision}:{t}")
            state = np.asarray(episode["sim_state"][decision], dtype=np.float64).copy()
        for method, placeholder in (("g0", 100), ("g_theta", 101)):
            for repeat in (0, 1):
                key = (method, seed, decision, repeat)
                if key in complete:
                    continue
                continuation_seed = int(base._continuation_seed(seed, decision, placeholder) + repeat)
                tasks.append({"kind": "oracle", "eval_id": f"v2.1iq-{method}-{seed}-{decision}-r{repeat}",
                    "episode_seed": seed, "seed": seed, "decision": decision, "decision_index": decision,
                    "t": t, "candidate": placeholder, "candidate_placeholder": placeholder,
                    "method": method, "repeat": repeat, "continuation_seed": continuation_seed,
                    "initial_previous": np.zeros(112, dtype=np.float32).tolist(),
                    "first_actions": np.asarray(goal_actions[method][row_ix], dtype=np.float32).tolist(),
                    "sim_state": state, "chosen": True,
                    "goal_node": int(goal_nodes[row_ix]), "goal_source_row": int(goal_sources[row_ix]),
                    "goal_cost": float(goal_costs[row_ix]),
                    "goal_cost_minus_nearest_node_cost": float(goal_costs[row_ix] - current_costs[row_ix])})
    if not tasks:
        tasks = []
    pool = base.WorkerPool(WORKERS)
    task_by_eval = {str(task["eval_id"]): task for task in tasks}
    for task in tasks:
        pool.tasks.put(task)
    pending = len(tasks)
    policy_states = {}
    inference = 0.0
    run_started = time.perf_counter()
    completed_rows = []
    try:
        while pending:
            message = pool.messages.get(timeout=180.0)
            kind, worker_id, payload = message[:3]
            if kind == "action_request":
                _, _, req, eval_id, seed, decision, frame, obs, _state = message
                try:
                    key = (str(eval_id), int(seed))
                    previous = policy_states.get(key)
                    chosen_action, elapsed, detail = base._candidate_record(
                        actor, obs, seed, decision, eval_id, support, previous,
                        continuous=False, project=False)
                    inference += elapsed
                    policy_states[key] = np.asarray(
                        detail["proposals"][detail["selected_index"]], dtype=np.float32).copy()
                    pool.replies[worker_id].put((req, "ok", chosen_action,
                        {k: v for k, v in detail.items() if k not in ("proposals", "prefixes", "scores", "u")}))
                except BaseException as exc:
                    pool.replies[worker_id].put((req, "error", f"{type(exc).__name__}: {exc}"))
            elif kind == "task_done":
                result = payload
                policy_states.pop((str(result["eval_id"]), int(result["continuation_seed"])), None)
                result = {k: v for k, v in result.items() if k not in
                          ("sim_state", "first_actions", "initial_previous")}
                _append(out_path, result)
                completed_rows.append(result)
                pending -= 1
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps({"worker": worker_id, **payload}, ensure_ascii=False))
    finally:
        worker_memory = pool.close()
    wall = time.perf_counter() - run_started
    all_rows = _jsonl(out_path)
    expected = {(method, int(row["seed"]), int(row["decision"]), repeat)
                for row in targets for method in ("g0", "g_theta") for repeat in (0, 1)}
    got = {(str(row["method"]), int(row["seed"]), int(row["decision"]), int(row["repeat"]))
           for row in all_rows}
    if got != expected:
        raise RuntimeError(f"rollout rows incomplete: {len(got)}/{len(expected)}")
    summary = {}
    for method in ("g0", "g_theta"):
        method_rows = [r for r in all_rows if r["method"] == method]
        summary[method] = {"overall": {"rollout_count": len(method_rows),
            "success_count": int(sum(bool(r["success"]) for r in method_rows)),
            "success_rate": float(np.mean([bool(r["success"]) for r in method_rows]))}}
        for t in (0, 50, 100, 150):
            group = [r for r in method_rows if int(r["t"]) == t]
            summary[method][str(t)] = {"rollout_count": len(group),
                "success_count": int(sum(bool(r["success"]) for r in group)),
                "success_rate": float(np.mean([bool(r["success"]) for r in group]))}
    result = {"passed": True, "rollout_count": len(all_rows), "newly_completed": len(completed_rows),
        "expected_rollout_count": 464, "workers": WORKERS, "wall_seconds": wall,
        "rollouts_per_second": len(completed_rows) / wall if wall else None,
        "actor_100k_sha256": actor["checkpoint_sha256"], "critic_tree_sha256": actor["critic_tree_sha256"],
        "candidate_baseline_reference": offline["O3_previous_references"],
        "inverse_selector_reference": offline["O3"], "goal_cost_difference_p50":
            float(offline["target_set"]["goal_cost_minus_current_nearest_cost_p50"]),
        "summary": summary, "worker_memory": worker_memory,
        "inference_seconds": inference, "inference_occupancy": inference / wall if wall else None}
    _json(OUT / "rollout_summary.json", result)
    print(json.dumps(result, indent=2), flush=True)
    del actor_fields, data, context, support
    return result


def _report() -> None:
    gate = _gate_passed()
    prepare = json.loads((OUT / "prepare.json").read_text())
    offline = json.loads((OUT / "offline.json").read_text())
    rollout = json.loads((OUT / "rollout_summary.json").read_text())
    lines = ["# Graph Critic v2.1iq inverse", "",
        "## 1. 입력 및 좌표 확인", "",
        f"- subset SHA-256: `{gate['input_hashes']['subset']}`; 행: {gate['shapes']['normalized_obs']['shape'][0]}",
        f"- cost_steps SHA-256: `{gate['input_hashes']['cost_steps']}`",
        f"- actor EMA 100k SHA-256: `{gate['actor_100k_ema_sha256']}`",
        f"- critic 300k tree SHA-256: `{gate['critic_300k_tree_sha256']}`",
        f"- 결정 / 후보: {gate['decision_count']} / {gate['candidate_count']}",
        f"- train / val demo: {gate['demo_split']['training_demos']} / {gate['demo_split']['validation_demos']}",
        "- 관측 성분(23): `robot0_eef_pos` 0:3; `robot0_eef_quat` xyzw 3:7; `robot0_gripper_qpos` 7:9; `object-state` 9:23.",
        "- `object-state` SquareNut 센서 순서: nut→EEF 상대 위치 9:12, 상대 쿼터니언 12:16, SquareNut world 위치 16:19, SquareNut world 쿼터니언 xyzw 19:23.",
        f"- OSC: `{gate['osc_config']['input_ref_frame']}` 기준, control_delta={gate['osc_config']['control_delta']}; position delta는 world frame, 회전 적용은 `R_delta @ R_current`.",
        f"- OSC output_max: `{gate['osc_config']['output_max']}`; source: `{gate['source_files']['osc_config_defaults']}`.",
        f"- sensor / quaternion sources: `{gate['source_files']['nut_sensor_order']}`; `{gate['source_files']['nut_world_quaternion_xyzw']}`; `{gate['source_files']['eef_quaternion_xyzw']}`.",
        f"- rotation delta source: `{gate['source_files']['osc_rotation_delta']}`.",
        f"- g0 coefficients: k_p={offline['g0_coefficients']['k_p']:.10g}, k_v={offline['g0_coefficients']['k_v']:.10g}, k_r={offline['g0_coefficients']['k_r']:.10g}, k_w={offline['g0_coefficients']['k_w']:.10g}.",
        f"- gθ input/output dimensions: {prepare['g_theta_input_dim']} / {prepare['g_theta_output_dim']}; training rows: {prepare['training_rows']}; validation rows: {prepare['validation_rows']}.",
        "", "| seed | best step | stop step | validation MSE | device | parameter SHA-256 |",
        "|---:|---:|---:|---:|---|---|"]
    for row in offline["g_theta_training"]:
        lines.append(f"| {row['seed']} | {row['best_step']} | {row['stopped_step']} | {row['best_validation_mse']:.10g} | {', '.join(row['devices'])} | `{row['params_sha256']}` |")
    coord = offline["coordinate_check"]
    lines += ["", f"- gθ train/evaluation path max absolute difference: input={coord['training_path_vs_evaluation_path_input_max_abs']:.10g}, prediction={coord['training_path_vs_evaluation_path_prediction_max_abs']:.10g}, limit={coord['limit']:.10g}.",
        "", "## 2. 오프라인 ①", "", "### O1. inverse action absolute error", "",
        "| source | inverse | position p50/p90 | rotation p50/p90 | gripper p50/p90 |",
        "|---|---|---:|---:|---:|"]
    for source, rows in (("val demo", offline["O1_validation"]), ("3,712 candidates", offline["O1_candidates"])):
        for name, label in (("g0", "g0"), ("g_theta", "gθ")):
            item = rows[name]
            lines.append(f"| {source} | {label} | {item['position_command']['p50']:.8g} / {item['position_command']['p90']:.8g} | {item['rotation_command']['p50']:.8g} / {item['rotation_command']['p90']:.8g} | {item['gripper_command']['p50']:.8g} / {item['gripper_command']['p90']:.8g} |")
    lines += ["", "### O2. inverse target agreement with Q_true target", "",
        f"- g0: {offline['O2_target_agreement']['matches']['g0']} / {offline['O2_target_agreement']['candidate_count']} = {offline['O2_target_agreement']['g0']:.8g}",
        f"- gθ: {offline['O2_target_agreement']['matches']['g_theta']} / {offline['O2_target_agreement']['candidate_count']} = {offline['O2_target_agreement']['g_theta']:.8g}",
        "", "### O3. selected candidate success rate", "",
        "| label | group | Q_inv g0 | Q_inv gθ | Q_true | prior s0 d1·16 | prior s3-H2 d1·16 | prior critic σ | candidate mean | random20 min–max |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    group_names = (("overall", "overall"), ("0", "t=0"), ("50", "t=50"), ("100", "t=100"), ("150", "t=150"))
    for label, title in (("mean_r0_r1", "(r0+r1)/2"), ("r1_only", "r1")):
        for group, gtitle in group_names:
            q = offline["O3"][label][group]
            ref = offline["O3_previous_references"][group][label]
            lines.append(f"| {title} | {gtitle} | {q['Q_inv_g0']['success_rate']:.8g} | {q['Q_inv_g_theta']['success_rate']:.8g} | {q['Q_true']['success_rate']:.8g} | {ref['s0_d1_k16']:.8g} | {ref['s3_h2_d1_k16']:.8g} | {ref['critic_sigma']:.8g} | {ref['candidate_mean']:.8g} | {ref['random20_min']:.8g}–{ref['random20_max']:.8g} |")
    lines += ["", "## 3. IK 실행 시험 ②", "",
        f"- Rollouts: {rollout['rollout_count']} / {rollout['expected_rollout_count']}; W={rollout['workers']}; throughput={rollout['rollouts_per_second']:.8g} rollout/s.",
        "", "| method | group | success / rollouts | success rate | candidate mean | Q_inv g0 | Q_inv gθ | Q_true | critic σ | C(w*)−C(nearest current node) p50 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in ("g0", "g_theta"):
        for group, gtitle in group_names:
            stat = rollout["summary"][method][group]
            refs = offline["O3_previous_references"][group]
            labels = "mean_r0_r1"
            q = offline["O3"][labels][group]
            lines.append(f"| {method} | {gtitle} | {stat['success_count']} / {stat['rollout_count']} | {stat['success_rate']:.8g} | {refs[labels]['candidate_mean']:.8g} | {q['Q_inv_g0']['success_rate']:.8g} | {q['Q_inv_g_theta']['success_rate']:.8g} | {q['Q_true']['success_rate']:.8g} | {refs[labels]['critic_sigma']:.8g} | {rollout['goal_cost_difference_p50']:.8g} |")
    lines += ["", "## 4. 단계별 실행 자원", "", "| stage | MemoryMax bytes | W | wall seconds | throughput | max PSS bytes | max RSS bytes (record only) | exit code | GPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    stage_names = ["input_gate", "prepare", *[f"train_{i}" for i in range(5)], "offline", "rollout"]
    for stage in stage_names:
        p = OUT / "logs" / f"{stage}.resources.json"
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        wall = r.get("wall_seconds")
        throughput = r.get("throughput_per_second")
        lines.append(f"| {stage} | {r.get('memory_cap_bytes','')} | {r.get('workers','—')} | {wall if wall is not None else '—'} | {throughput if throughput is not None else '—'} | {r.get('max_process_tree_pss_bytes','')} | {r.get('max_process_tree_rss_bytes_record_only','')} | {r.get('exit_code','')} | {r.get('gpu','—')} |")
    push_commits = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "--oneline", "origin/quasi_develop..HEAD"], text=True).splitlines()
    lines += ["", "## 5. 산출물 및 커밋", "", f"- 산출물: `{OUT}`",
        f"- 코드 commit: `{gate['implementation_commit']}`.",
        "- 보고서 commit은 이 파일과 코드 commit을 함께 포함한다.",
        "- submodule: QC·FQL·DQC 변경 없음.", "", "### Push 대상 커밋(보고서 commit 이전)", ""]
    lines += [f"- `{row}`" for row in push_commits]
    lines += ["", "## push 명령", "",
        "- QC: 변경 없음.", "- FQL: 변경 없음.", "- DQC: 변경 없음.",
        "- 루트 push 대상 커밋은 아래 목록과 `git log --oneline origin/quasi_develop..HEAD`로 확인한다.",
        "```bash", "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc", "```", ""]
    report_path = ROOT / "docs/reports/v2.1iq_inverse.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("input_gate")
    sub.add_parser("prepare")
    p_train = sub.add_parser("train")
    p_train.add_argument("--seed", type=int, required=True)
    sub.add_parser("offline")
    sub.add_parser("rollout")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.stage == "input_gate":
        _gate()
    elif args.stage == "prepare":
        _prepare()
    elif args.stage == "train":
        _train(args.seed)
    elif args.stage == "offline":
        _offline()
    elif args.stage == "rollout":
        _rollout()
    elif args.stage == "report":
        _report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

