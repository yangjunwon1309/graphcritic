#!/usr/bin/env python3
"""Memory-capped v2.0d robomimic MH contract and graph diagnostics."""

from __future__ import annotations

import argparse
import json
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from experiments.v19_memory import RSSWatch
from graphcritic.bridges.robomimic_events import WINDOW, object_cell, quaternion_angle
from graphcritic.bridges.single_object_graph import LAMBDA_T, TAU_MAX, physical_tau, select_discount
from graphcritic.io import load_targets, save_targets
from graphcritic.types import TargetSet
from graphcritic.envs.robomimic import RobomimicMH, load_robomimic_mh


QC_OBS_ORDER = (
    ("robot0_eef_pos", "obs[0:3]", 3),
    ("robot0_eef_quat", "obs[3:7]", 4),
    ("robot0_gripper_qpos", "obs[7:9]", 2),
    ("object", "obs[9:23]", 14),
)
SKILLS = ("better", "okay", "worse")
SKILL_IDS = {name: index for index, name in enumerate(SKILLS)}


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_decode(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _decode(value.item())
    return value


def _env_args(value):
    decoded = _decode(value)
    return json.loads(decoded) if isinstance(decoded, str) else decoded


def _dataset_path(task: str) -> Path:
    return Path.home() / ".robomimic" / task / "mh" / "low_dim_v15.hdf5"


def _output(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20d"


def _demo_skill(source: h5py.File, demos: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for skill in SKILLS:
        for raw in source[f"mask/{skill}"][:]:
            name = _decode(raw)
            if name in mapping:
                raise ValueError(f"demo {name} appears in multiple skill masks")
            mapping[str(name)] = skill
    if set(mapping) != set(demos):
        raise ValueError("worker skill masks do not partition demos")
    return mapping


def stage_contract(task: str, watch: RSSWatch) -> dict:
    path = _dataset_path(task)
    output = _output(task)
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "r") as source:
        data = source["data"]
        demos = sorted(data.keys(), key=lambda name: int(name.removeprefix("demo_")))
        skill_by_demo = _demo_skill(source, demos)
        selected = []
        for skill in SKILLS:
            ids = [name for name in demos if skill_by_demo[name] == skill]
            selected.append(ids[0])

        env_args = _env_args(data.attrs.get("env_args", "{}"))
        sample_data = []
        early_jump_demo_count = 0
        early_jump_count = 0
        total_demos = 0
        for demo_name in demos:
            obs_group = data[f"{demo_name}/obs"]
            obj = np.asarray(obs_group["object"][:, :7], dtype=np.float64)
            n = len(obj)
            early = min(n, 10)
            jumps = np.linalg.norm(np.diff(obj[:early, :3], axis=0), axis=1) > 0.05
            demo_has_jump = bool(np.any(jumps))
            early_jump_demo_count += int(demo_has_jump)
            early_jump_count += int(np.count_nonzero(jumps))
            total_demos += 1

        for demo_name in selected:
            obs_group = data[f"{demo_name}/obs"]
            keys = sorted(obs_group.keys())
            shapes = {key: list(obs_group[key].shape) for key in keys}
            n = len(obs_group["robot0_eef_pos"])
            mid = sorted({int(round((n - 1) * k / 6.0)) for k in range(1, 6)})
            frames = list(range(min(10, n))) + [frame for frame in mid if frame >= 10]
            rows = []
            eef = np.asarray(obs_group["robot0_eef_pos"])
            object_pose = np.asarray(obs_group["object"][:, :7])
            for frame in frames:
                rows.append({
                    "frame": int(frame),
                    "robot0_eef_pos": np.asarray(eef[frame], dtype=np.float64).tolist(),
                    "object_0_7": np.asarray(object_pose[frame], dtype=np.float64).tolist(),
                })
            sample_data.append({
                "demo": demo_name,
                "skill": skill_by_demo[demo_name],
                "length": int(n),
                "obs_keys": keys,
                "obs_shapes": shapes,
                "sampled_frames": rows,
            })

        result = {
            "task": task,
            "dataset_path": str(path.resolve()),
            "dataset_sha256": _sha256(path),
            "demo_count": total_demos,
            "data_attrs": {str(k): _decode(v) for k, v in data.attrs.items()},
            "env_args": env_args,
            "qc_observation_concatenation": [
                {"hdf5_key": key, "qc_slice": slice_name, "dimension": dim}
                for key, slice_name, dim in QC_OBS_ORDER
            ],
            "samples": sample_data,
            "first_10_frame_jumps_over_5cm": {
                "demos_with_at_least_one_jump": early_jump_demo_count,
                "demo_fraction": early_jump_demo_count / total_demos,
                "jump_transitions": early_jump_count,
                "transitions_checked": total_demos * 9,
            },
        }
    watch.set_counts(state_count=total_demos, queue_size=0)
    target = output / "data_contract.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _qc_alignment(data: RobomimicMH) -> dict:
    from envs.robomimic_utils import get_dataset, make_env

    env = make_env(data.env_name, seed=0)
    try:
        qc = get_dataset(env, data.env_name)
    finally:
        env.close()
    checks = {
        "observations": np.array_equal(np.asarray(qc["observations"], dtype=np.float32), data.observations),
        "next_observations": np.array_equal(np.asarray(qc["next_observations"], dtype=np.float32), data.next_observations),
        "actions": np.array_equal(np.asarray(qc["actions"], dtype=np.float32), data.actions),
        "rewards": np.array_equal(np.asarray(qc["rewards"], dtype=np.float32).reshape(-1), data.rewards),
        "terminals": np.array_equal(np.asarray(qc["terminals"], dtype=bool).reshape(-1), data.terminals),
        "masks": np.array_equal(
            np.asarray(qc["masks"], dtype=np.float32).reshape(-1),
            1.0 - data.terminals.astype(np.float32),
        ),
    }
    return {
        "row_count": int(len(data.observations)),
        "qc_row_count": int(len(qc["observations"])),
        "checks": checks,
        "passed": bool(all(checks.values())),
    }


def _demo_move_nodes(obs: np.ndarray) -> tuple[int | None, list[int]]:
    """Movement frame and stationary pre-movement chunk-boundary nodes."""
    values = np.asarray(obs, dtype=np.float64)
    position = values[:, 9:12]
    quat = values[:, 12:16]
    first_move = None
    # Movement is scanned on every five-transition window whose first frame
    # is after the ignored initial three frames. Its endpoint need not be a
    # chunk boundary.
    for end in range(3 + WINDOW, len(values)):
        start = end - WINDOW
        if np.linalg.norm(position[end] - position[start]) >= 0.005:
            first_move = end
            break

    pre_nodes: list[int] = []
    # Potential candidates are chunk-boundary nodes. Their full five-frame
    # window must begin after frame 3 and end strictly before first movement.
    for end in range(WINDOW, len(values), WINDOW):
        start = end - WINDOW
        if start < 3 or first_move is None or end >= first_move:
            continue
        pos_span = float(np.max(np.linalg.norm(position[start:end + 1] - position[start], axis=1)))
        rot_span = float(np.max(quaternion_angle(
            np.broadcast_to(quat[start], quat[start:end + 1].shape), quat[start:end + 1]
        )))
        if pos_span < 0.003 and rot_span < np.deg2rad(3.0):
            pre_nodes.append(end)
    return first_move, pre_nodes


def stage_s1(task: str, watch: RSSWatch) -> dict:
    data = load_robomimic_mh(task)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    alignment = _qc_alignment(data)
    demo_rows = []
    for demo_id, demo_name in enumerate(data.demo_names):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = data.observations[lo:hi]
        first_move, pre_nodes = _demo_move_nodes(obs)
        success = np.flatnonzero(data.rewards[lo:hi] > 0.0)
        demo_rows.append({
            "demo_id": demo_id,
            "demo_name": demo_name,
            "skill": SKILLS[int(data.demo_skill[demo_id])],
            "length": int(hi - lo),
            "first_move_frame": first_move,
            "pre_move_node_count": int(len(pre_nodes)),
            "pre_move_node_frames": pre_nodes,
            "first_success_frame": int(success[0]) if len(success) else int(hi - lo),
            "success_detected": bool(len(success)),
        })
    detected = [row for row in demo_rows if row["first_move_frame"] is not None]
    by_skill = {}
    for skill in SKILLS:
        rows = [row for row in demo_rows if row["skill"] == skill]
        moves = [row["first_move_frame"] for row in rows if row["first_move_frame"] is not None]
        by_skill[skill] = {
            "demo_count": len(rows),
            "first_move_detected": len(moves),
            "first_move_frame_p10_p50_p90": [float(x) for x in np.quantile(moves, [0.1, 0.5, 0.9])] if moves else None,
            "pre_move_node_count_per_demo_p10_p50_p90": [
                float(x) for x in np.quantile([row["pre_move_node_count"] for row in rows], [0.1, 0.5, 0.9])
            ],
        }
    count = len(demo_rows)
    coverage = len(detected) / count if count else 0.0
    result = {
        "task": task,
        "dataset_id": data.dataset_id,
        "dataset_sha256": _sha256(data.path),
        "demo_count": count,
        "transition_alignment": alignment,
        "movement_rule": {
            "ignored_initial_frames": 3,
            "chunk_window_transitions": WINDOW,
            "position_stationary_threshold_m": 0.003,
            "orientation_stationary_threshold_deg": 3.0,
            "first_move_threshold_m": 0.005,
            "first_move_scan": "sliding five-transition windows whose first frame is at least 3",
            "pre_move_candidate_windows": "five-frame trailing windows at chunk boundaries, first frame at least 3",
        },
        "first_move_detected": len(detected),
        "first_move_detection_rate": coverage,
        "pre_move_source_candidate_excluded_demos": [row["demo_id"] for row in demo_rows if row["first_move_frame"] is None],
        "pre_move_node_count_per_demo_p10_p50_p90": [
            float(x) for x in np.quantile([row["pre_move_node_count"] for row in demo_rows], [0.1, 0.5, 0.9])
        ],
        "by_skill": by_skill,
        "demos": demo_rows,
        "gate_passed": bool(alignment["passed"] and coverage >= 0.80),
    }
    output = _output(task)
    output.mkdir(parents=True, exist_ok=True)
    (output / "s1_movement.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _v20d_output(task: str) -> Path:
    return _output(task)


def _canonical_window(obs: np.ndarray, row: int) -> np.ndarray:
    values = np.asarray(obs, dtype=np.float64)
    start = max(0, int(row) - WINDOW + 1)
    frames = values[start:int(row) + 1, :9].copy()
    if len(frames) < WINDOW:
        frames = np.concatenate((np.repeat(frames[:1], WINDOW - len(frames), axis=0), frames), axis=0)
    quat = frames[:, 3:7]
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
    quat *= np.where(quat[:, 3:4] < 0.0, -1.0, 1.0)
    frames[:, 3:7] = quat
    return frames.reshape(-1)


def _v2_rates(data: RobomimicMH, s1: dict) -> dict[str, float | int]:
    position_rates: list[np.ndarray] = []
    rotation_rates: list[np.ndarray] = []
    grip_rates: list[np.ndarray] = []
    for record in s1["demos"]:
        first = record["first_move_frame"]
        if first is None:
            continue
        demo_id = int(record["demo_id"])
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
        end = min(int(first), len(obs) - 1)
        if end <= 3:
            continue
        left = obs[3:end, :]
        right = obs[4:end + 1, :]
        position_rates.append(np.linalg.norm(right[:, :3] - left[:, :3], axis=1))
        rotation_rates.append(quaternion_angle(right[:, 3:7], left[:, 3:7]))
        left_opening = left[:, 7] - left[:, 8]
        right_opening = right[:, 7] - right[:, 8]
        grip_rates.append(np.abs(right_opening - left_opening))
    floor = 1e-8
    if not position_rates:
        return {
            "v_ref_m_per_frame_p75": floor,
            "omega_ref_rad_per_frame_p75": floor,
            "g_ref_opening_per_frame_p75": floor,
            "pre_move_transition_count": 0,
        }
    pos = np.concatenate(position_rates)
    rot = np.concatenate(rotation_rates)
    grip = np.concatenate(grip_rates)
    return {
        "v_ref_m_per_frame_p75": max(float(np.quantile(pos, 0.75)), floor),
        "omega_ref_rad_per_frame_p75": max(float(np.quantile(rot, 0.75)), floor),
        "g_ref_opening_per_frame_p75": max(float(np.quantile(grip, 0.75)), floor),
        "pre_move_transition_count": int(len(pos)),
    }


def _reset_observations(env_name: str, count: int = 50) -> np.ndarray:
    from envs.robomimic_utils import make_env

    env = make_env(env_name, seed=0)
    rows = []
    try:
        for seed in range(count):
            env.seed(seed)
            obs, _ = env.reset()
            rows.append(np.asarray(obs, dtype=np.float32))
    finally:
        env.close()
    return np.stack(rows)


def _cost_hash(cost: np.ndarray, self_cost: np.ndarray, phi: np.ndarray,
               included: np.ndarray, config: dict) -> str:
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode())
    for name, arr in (("cost", cost), ("self", self_cost), ("phi", phi), ("included", included)):
        value = np.ascontiguousarray(arr)
        digest.update(name.encode() + b"\0" + value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(value.tobytes())
    return digest.hexdigest()


def _own_demo_cost(data: RobomimicMH, s1: dict) -> np.ndarray:
    result = np.full(len(data.observations), np.inf, dtype=np.float64)
    for record in s1["demos"]:
        demo_id = int(record["demo_id"])
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        success = int(record["first_success_frame"])
        if success < hi - lo:
            result[lo:lo + success + 1] = np.arange(success, -1, -1, dtype=np.float64)
            result[lo + success:hi] = 0.0
    return result


def _graph_costs(data: RobomimicMH, s1: dict, own_cost: np.ndarray,
                 included_demos: np.ndarray, source_nodes: list[dict], variant: str,
                 rates: dict[str, float | int], watch: RSSWatch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    n = len(data.observations)
    included_demo_mask = np.zeros(len(data.demo_names), dtype=np.bool_)
    included_demo_mask[np.asarray(included_demos, dtype=np.int64)] = True
    included = included_demo_mask[data.source_demo]
    phi = np.full(n, np.inf, dtype=np.float64)
    selected_demo = np.full(n, -1, dtype=np.int32)
    selected_tau = np.full(n, np.nan, dtype=np.float32)
    candidate_nodes = [node for node in source_nodes if included_demo_mask[int(node["demo_id"])]
                       and np.isfinite(own_cost[int(node["row"])])]
    # No cross-demonstration pre-movement nodes means there are no valid
    # QRL/IQE training pairs and no switch candidates. V1 and V2 therefore
    # reduce to the same self-demonstration graph for this observed dataset.
    if candidate_nodes:
        if variant == "V1":
            raise RuntimeError("V1 QRL/IQE training is not implemented for a non-empty pre-movement set")
        windows = np.stack([_canonical_window(data.observations[int(node["lo"]):int(node["hi"])], int(node["frame"]))
                            for node in candidate_nodes])
        mean = windows.mean(axis=0)
        std = windows.std(axis=0)
        std[std < 1e-6] = 1.0
        cells: dict[tuple[int, ...], list[int]] = {}
        for local, node in enumerate(candidate_nodes):
            pose = data.observations[int(node["row"]), 9:16]
            cells.setdefault(object_cell(pose, data.task), []).append(local)
        for local_x, x in enumerate(candidate_nodes):
            x_id = int(x["demo_id"])
            same = cells.get(tuple(x["cell"]), [])
            alternatives = np.asarray([j for j in same if int(candidate_nodes[j]["demo_id"]) != x_id], dtype=np.int64)
            if not len(alternatives):
                continue
            x_feature = (windows[local_x] - mean) / std
            delta = (windows[alternatives] - mean) / std - x_feature[None, :]
            distance = np.einsum("ij,ij->i", delta, delta)
            nearest = alternatives[np.argsort(distance, kind="stable")[:64]]
            source_obs = data.observations[int(x["row"]), :9]
            dest_obs = np.stack([data.observations[int(candidate_nodes[j]["row"]), :9] for j in nearest])
            taus = np.asarray([physical_tau(source_obs, dest, rates) for dest in dest_obs], dtype=np.float64)
            own = np.asarray([own_cost[int(candidate_nodes[j]["row"])] for j in nearest], dtype=np.float64)
            eligible = (taus <= TAU_MAX) & np.isfinite(own)
            if not np.any(eligible):
                continue
            scores = taus[eligible] + own[eligible] + LAMBDA_T
            selected_local = int(nearest[np.flatnonzero(eligible)[int(np.argmin(scores))]])
            row = int(x["row"])
            phi[row] = float(np.min(scores))
            selected_demo[row] = int(candidate_nodes[selected_local]["demo_id"])
            selected_tau[row] = float(taus[np.flatnonzero(eligible)[int(np.argmin(scores))]])
            if local_x % 128 == 0:
                watch.set_counts(state_count=local_x, queue_size=0)
                watch.check()
    cost = np.full(n, np.inf, dtype=np.float64)
    for demo_id in included_demos:
        lo, hi = map(int, data.demo_offsets[int(demo_id):int(demo_id) + 2])
        for row in range(hi - 1, lo - 1, -1):
            if data.rewards[row] > 0.0:
                cost[row] = 0.0
            else:
                tail = cost[row + 1] + 1.0 if row + 1 < hi and np.isfinite(cost[row + 1]) else np.inf
                cost[row] = min(tail, phi[row])
    config = {
        "method": "robomimic_v20d_pre_move_cross_demo_switch",
        "task": data.task,
        "variant": variant,
        "dataset_id": data.dataset_id,
        "window": WINDOW,
        "grid_m": 0.02,
        "yaw_bin_deg": None if data.task == "can" else 15,
        "candidate_limit": 64,
        "tau_cap_frames": TAU_MAX,
        "lambda_frames": LAMBDA_T,
        "excluded_demos": np.flatnonzero(~included_demo_mask).tolist(),
        "rates": rates,
    }
    graph_hash = _cost_hash(cost, own_cost, phi, included, config)
    return cost, phi, selected_demo, selected_tau, {"config": config, "graph_hash": graph_hash, "included": included}


def _discounted_targets(data: RobomimicMH, cost: np.ndarray, included: np.ndarray,
                       graph_hash: str, gamma: float) -> TargetSet:
    h = WINDOW
    n = len(data.observations)
    valid = np.zeros(n, dtype=np.bool_)
    y = np.zeros(n, dtype=np.float32)
    source = np.full(n, 3, dtype=np.uint8)
    for demo_id in range(len(data.demo_names)):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        for row in range(lo, max(lo, hi - h)):
            end = row + h
            if end >= hi or np.any(data.terminals[row:end]):
                continue
            valid[row] = True
            hits = np.flatnonzero(data.rewards[row:end] > 0.0)
            if len(hits):
                elapsed = int(hits[0]) + 1
                y[row] = (1.0 - gamma ** elapsed) / (1.0 - gamma)
                source[row] = 0
            elif np.isfinite(cost[end]):
                y[row] = (1.0 - gamma ** (h + cost[end])) / (1.0 - gamma)
                source[row] = 1
            else:
                y[row] = 1.0 / (1.0 - gamma)
                source[row] = 2
    return TargetSet(y=y, valid=valid, h=h, unit="steps", graph_hash=graph_hash,
                     dataset_id=data.dataset_id, source=source, kind="discounted",
                     loss_mask=valid & included, discount_gamma=float(gamma))


def stage_graph(task: str, variant: str, watch: RSSWatch) -> dict:
    data = load_robomimic_mh(task)
    s1 = json.loads((_v20d_output(task) / "s1_movement.json").read_text(encoding="utf-8"))
    heldout = np.flatnonzero(data.demo_skill == SKILL_IDS["better"])
    rng = np.random.default_rng(0)
    heldout = np.sort(rng.choice(heldout, size=max(1, int(round(len(heldout) * 0.10))), replace=False))
    all_demos = np.arange(len(data.demo_names), dtype=np.int64)
    source_nodes = []
    for record in s1["demos"]:
        demo_id = int(record["demo_id"])
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        for frame in record["pre_move_node_frames"]:
            row = lo + int(frame)
            source_nodes.append({"demo_id": demo_id, "lo": lo, "hi": hi, "frame": int(frame),
                                 "row": row, "cell": object_cell(data.observations[row, 9:16], task)})
    own_cost = _own_demo_cost(data, s1)
    rates = _v2_rates(data, s1)
    cost_all, phi_all, selected_all, tau_all, meta_all = _graph_costs(
        data, s1, own_cost, all_demos, source_nodes, variant, rates, watch)
    training_demos = np.setdiff1d(all_demos, heldout, assume_unique=True)
    cost_train, phi_train, selected_train, tau_train, meta_train = _graph_costs(
        data, s1, own_cost, training_demos, source_nodes, variant, rates, watch)

    out = _v20d_output(task) / "graphs" / variant.lower()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "graph_arrays.npz", cost_steps=cost_train.astype(np.float32),
                        self_cost_steps=own_cost.astype(np.float32), phi_steps=phi_train.astype(np.float32),
                        selected_demo=selected_train, selected_tau=tau_train.astype(np.float32),
                        included_rows=meta_train["included"])
    np.savez_compressed(out / "g0_arrays.npz", cost_steps=own_cost.astype(np.float32),
                        included_rows=np.ones(len(own_cost), dtype=np.bool_))

    # D1 uses the full demonstration graph; G1's held-out graph is stored above.
    assigned = np.isfinite(phi_all)
    decreases = np.isfinite(own_cost) & np.isfinite(cost_all) & (cost_all < own_cost - 1e-8)
    recipients = [int(x) for x in selected_all[assigned] if x >= 0]
    recipient_skills = {name: sum(int(data.demo_skill[x]) == skill_id for x in recipients)
                        for skill_id, name in enumerate(SKILLS)}
    starts = _reset_observations(data.env_name, 50)
    source_cells = {tuple(node["cell"]) for node in source_nodes}
    start_matches = []
    c_start = []
    for start in starts:
        cell = object_cell(start[9:16], task)
        match = cell in source_cells
        start_matches.append(match)
        if not match:
            c_start.append(np.inf)
            continue
        candidate_nodes = [node for node in source_nodes if tuple(node["cell"]) == cell]
        if variant == "V1":
            c_start.append(np.inf)
            continue
        taus = [physical_tau(start[:9], data.observations[int(node["row"]), :9], rates)
                for node in candidate_nodes]
        values = [tau + own_cost[int(node["row"])] + LAMBDA_T
                  for tau, node in zip(taus, candidate_nodes, strict=True) if tau <= TAU_MAX]
        c_start.append(min(values) if values else np.inf)
    c_start_arr = np.asarray(c_start, dtype=np.float64)
    finite_start = c_start_arr[np.isfinite(c_start_arr)]
    gamma_info = select_discount(finite_start) if len(finite_start) else None
    skill_length_medians = {name: float(np.median(data.demo_lengths[data.demo_skill == skill_id]))
                            for skill_id, name in enumerate(SKILLS)}
    decrease_values = own_cost[decreases] - cost_all[decreases]
    d1 = {
        "source_nodes": len(source_nodes),
        "source_nodes_assigned": int(np.count_nonzero(assigned)),
        "source_assignment_fraction": float(np.mean(assigned[source_nodes_row]) if len(source_nodes_row := np.asarray([n["row"] for n in source_nodes], dtype=np.int64)) else 0.0),
        "g0_finite_nodes": int(np.count_nonzero(np.isfinite(own_cost))),
        "graph_finite_nodes": int(np.count_nonzero(np.isfinite(cost_all))),
        "nodes_with_lower_C_than_G0": int(np.count_nonzero(decreases)),
        "fraction_finite_nodes_with_lower_C_than_G0": float(np.count_nonzero(decreases) / max(1, np.count_nonzero(np.isfinite(own_cost) & np.isfinite(cost_all)))),
        "decrease_frames_p50_p90": [float(x) for x in np.quantile(decrease_values, [0.5, 0.9])] if len(decrease_values) else [None, None],
        "recipient_demo_skill_counts": recipient_skills,
        "evaluation_starts": {
            "count": len(starts), "object_cell_matches": int(sum(start_matches)),
            "object_cell_match_fraction": float(np.mean(start_matches)),
            "finite_C_start_count": int(len(finite_start)),
            "C_start_p10_p50_p90": [float(x) for x in np.quantile(finite_start, [0.1, 0.5, 0.9])] if len(finite_start) else [None, None, None],
            "C_start_over_skill_demo_length_p50": {
                name: (float(np.median(finite_start) / median) if len(finite_start) else None)
                for name, median in skill_length_medians.items()},
            "skill_demo_length_p50": skill_length_medians,
            "gamma_selection": gamma_info,
        },
        "v2_reference_rates": rates,
        "dtheta_training": {
            "status": "not_trainable_no_pre_movement_nodes" if not source_nodes else "not_run",
            "qrl_iqe_steps": 0,
            "training_pair_count": 0,
            "F3_heldout_chunk_violation_fraction": None,
        },
    }
    # Keep both own-only G0 and the variant graph/targets in each isolated artifact directory.
    np.savez_compressed(out / "d1_full_graph_arrays.npz", cost_steps=cost_all.astype(np.float32),
                        self_cost_steps=own_cost.astype(np.float32), phi_steps=phi_all.astype(np.float32),
                        selected_demo=selected_all, selected_tau=tau_all.astype(np.float32))
    target_summaries = {"variant_target": None, "g0_target": None}
    if gamma_info is not None:
        gamma = float(gamma_info["gamma_selected"])
        target_graph = _discounted_targets(data, cost_train, meta_train["included"], meta_train["graph_hash"], gamma)
        path = out / "targets.npz"
        target_hash = save_targets(target_graph, path, target_provenance={"kind": "learned", "source": "v2.0d object movement graph", "graph_hash": meta_train["graph_hash"]})
        loaded = load_targets(path, expected_dataset_id=data.dataset_id, require_loss_mask=True)
        if loaded.graph_hash != meta_train["graph_hash"] or loaded.h != WINDOW or loaded.kind != "discounted":
            raise ValueError("v2.0d graph targets did not reload with matching provenance")
        g0_hash = hashlib.sha256((meta_all["graph_hash"] + ":G0").encode()).hexdigest()
        g0_target = _discounted_targets(data, own_cost, np.ones(len(own_cost), dtype=np.bool_), g0_hash, gamma)
        g0_content = save_targets(g0_target, out / "g0_targets.npz", target_provenance={"kind": "learned", "source": "v2.0d G0 self-demo baseline", "graph_hash": g0_hash})
        target_summaries = {"variant_target": {"content_hash": target_hash, "gamma": gamma},
                            "g0_target": {"content_hash": g0_content, "gamma": gamma}}
    result = {
        "task": task, "variant": variant, "graph_hash_full": meta_all["graph_hash"],
        "graph_hash_heldout": meta_train["graph_hash"], "graph_config": meta_train["config"],
        "d1": d1, "target_summaries": target_summaries,
        "heldout_better_demo_ids": heldout.tolist(), "elapsed_seconds": None,
    }
    (out / "d1.json").write_text(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    watch.check()
    return result


def _g1_for_graph(task: str, variant: str, watch: RSSWatch) -> dict:
    data = load_robomimic_mh(task)
    s1 = json.loads((_v20d_output(task) / "s1_movement.json").read_text(encoding="utf-8"))
    heldout = np.flatnonzero(data.demo_skill == SKILL_IDS["better"])
    rng = np.random.default_rng(0)
    heldout = np.sort(rng.choice(heldout, size=max(1, int(round(len(heldout) * 0.10))), replace=False))
    graph_path = _v20d_output(task) / "graphs" / variant.lower() / "graph_arrays.npz"
    with np.load(graph_path) as saved:
        graph_cost = saved["cost_steps"].astype(np.float64)
        phi = saved["phi_steps"].astype(np.float64)
        included = saved["included_rows"].astype(np.bool_)
    training_rows = np.flatnonzero(included & np.isfinite(graph_cost)).astype(np.int64)
    if len(training_rows):
        windows = np.stack([_canonical_window(data.observations, int(row)) for row in training_rows])
        mean = windows.mean(axis=0)
        std = windows.std(axis=0)
        std[std < 1e-6] = 1.0
        windows_norm = (windows - mean) / std
        object_tree = cKDTree(data.observations[training_rows, 9:12].astype(np.float64))
    else:
        windows_norm = np.empty((0, WINDOW * 9), dtype=np.float64)
        mean, std, object_tree = np.zeros(WINDOW * 9), np.ones(WINDOW * 9), None
    eps = []
    all_points = 0
    unmatched = 0
    phase_deltas: dict[str, list[float]] = {"pre_move": [], "moving": [], "after_success": []}
    first_move_delta: list[float] = []
    episode_rhos: list[float] = []
    for demo_id in heldout:
        record = s1["demos"][int(demo_id)]
        lo, hi = map(int, data.demo_offsets[int(demo_id):int(demo_id) + 2])
        obs = data.observations[lo:hi]
        sampled = np.arange(0, len(obs), WINDOW, dtype=np.int64)
        first_move = record["first_move_frame"]
        first_success = int(record["first_success_frame"])
        pre_set = set(int(x) for x in record["pre_move_node_frames"])
        values: list[float | None] = []
        phases: list[str] = []
        for row in sampled:
            global_row = lo + int(row)
            if int(row) in pre_set:
                c_value = float(phi[global_row]) if np.isfinite(phi[global_row]) else None
            elif object_tree is None:
                c_value = None
            else:
                xyz = obs[int(row), 9:12].astype(np.float64)
                locals_ = object_tree.query_ball_point(xyz, 0.04)
                if not locals_:
                    c_value = None
                else:
                    rows = training_rows[np.asarray(locals_, dtype=np.int64)]
                    poses = data.observations[rows, 9:16].astype(np.float64)
                    keep = np.linalg.norm(poses[:, :3] - obs[int(row), 9:12][None, :], axis=1) <= 0.04
                    if np.any(keep):
                        angles = quaternion_angle(poses[:, 3:7], np.broadcast_to(obs[int(row), 12:16], poses[:, 3:7].shape))
                        keep &= angles <= np.deg2rad(15.0)
                    rows = rows[keep]
                    if not len(rows):
                        c_value = None
                    else:
                        local = np.searchsorted(training_rows, rows)
                        query = (_canonical_window(obs, int(row)) - mean) / std
                        delta = windows_norm[local] - query[None, :]
                        match = int(local[np.argmin(np.einsum("ij,ij->i", delta, delta))])
                        c_value = float(graph_cost[int(training_rows[match])])
            values.append(c_value)
            if first_move is None or int(row) < int(first_move):
                phases.append("pre_move")
            elif int(row) < first_success:
                phases.append("moving")
            else:
                phases.append("after_success")
        finite_mask = np.asarray([v is not None and math.isfinite(float(v)) for v in values])
        unmatched += int(np.count_nonzero(~finite_mask))
        all_points += len(values)
        finite_c = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
        finite_t = sampled[finite_mask].astype(np.float64)
        if len(finite_c) >= 3 and np.std(finite_c) > 0:
            rho = float(spearmanr(finite_c, finite_t).statistic)
            if math.isfinite(rho):
                episode_rhos.append(rho)
        for idx in range(1, len(values)):
            prev, curr = values[idx - 1], values[idx]
            if prev is None or curr is None:
                continue
            delta = float(curr - prev)
            phase_deltas[phases[idx - 1]].append(delta)
            if first_move is not None and sampled[idx - 1] < int(first_move) <= sampled[idx]:
                first_move_delta.append(delta)
        eps.append({"demo_id": int(demo_id), "sampled_frames": sampled.tolist(), "C": values,
                    "phase": phases})
        watch.set_counts(state_count=all_points, queue_size=0)
        watch.check()
    def qtile(values, q):
        return [float(x) for x in np.quantile(values, q)] if len(values) else [None] * len(q)
    phase_summary = {}
    for key, vals in phase_deltas.items():
        array = np.asarray(vals, dtype=np.float64)
        phase_summary[key] = {
            "n": len(array),
            "mean_delta_per_5frame_chunk": float(np.mean(array)) if len(array) else None,
            "median_delta_per_5frame_chunk": float(np.median(array)) if len(array) else None,
            "positive_fraction": float(np.mean(array > 0.0)) if len(array) else None,
        }
    rho_summary = qtile(episode_rhos, [0.1, 0.5, 0.9])
    pre_positive = phase_summary["pre_move"]["positive_fraction"]
    passed = rho_summary[1] is not None and rho_summary[1] <= -0.8 and pre_positive is not None and pre_positive <= 0.25
    result = {
        "task": task, "variant": variant, "heldout_demo_count": len(heldout),
        "sample_interval_frames": WINDOW, "sampled_state_count": all_points,
        "unmatched_state_count": unmatched, "unmatched_fraction": unmatched / max(1, all_points),
        "episode_spearman_C_vs_time_p10_p50_p90": rho_summary,
        "phase_delta": phase_summary,
        "first_move_transition_delta_C_p10_p50_p90": qtile(first_move_delta, [0.1, 0.5, 0.9]),
        "gate": {"spearman_p50_max": -0.8, "pre_move_positive_delta_fraction_max": 0.25},
        "gate_passed": bool(passed), "episodes": eps,
    }
    out = _v20d_output(task) / "graphs" / variant.lower()
    (out / "g1.json").write_text(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("contract", "s1", "graph", "g1"))
    parser.add_argument("--task", choices=("can", "square"), required=True)
    parser.add_argument("--variant", choices=("V1", "V2"))
    parser.add_argument("--abort-json", type=Path, required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.stage in {"graph", "g1"} and args.variant is None:
        parser.error("--variant is required for graph and g1 stages")
    with RSSWatch(args.stage, args.memory_cap_bytes, args.abort_json,
                  interval_s=1.0) as watch:
        if args.stage == "contract":
            result = stage_contract(args.task, watch)
        elif args.stage == "s1":
            result = stage_s1(args.task, watch)
        elif args.stage == "graph":
            result = stage_graph(args.task, args.variant, watch)
        else:
            result = _g1_for_graph(args.task, args.variant, watch)
    if args.stage == "graph":
        print(json.dumps({"task": args.task, "variant": args.variant,
                          "graph_hash_full": result["graph_hash_full"],
                          "d1": result["d1"], "target_summaries": result["target_summaries"],
                          "output": str(_v20d_output(args.task) / "graphs" / args.variant.lower() / "d1.json")},
                         indent=2, allow_nan=False))
        return 0
    if args.stage == "g1":
        print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2, allow_nan=False))
        return 0 if result["gate_passed"] else 2
    if args.stage == "s1":
        print(json.dumps({
            "task": result["task"],
            "transition_alignment": result["transition_alignment"],
            "first_move_detected": result["first_move_detected"],
            "first_move_detection_rate": result["first_move_detection_rate"],
            "pre_move_node_count_per_demo_p10_p50_p90": result["pre_move_node_count_per_demo_p10_p50_p90"],
            "by_skill": result["by_skill"],
            "gate_passed": result["gate_passed"],
            "output": str(_output(args.task) / "s1_movement.json"),
        }, indent=2, allow_nan=False))
        return 0 if result["gate_passed"] else 2
    print(json.dumps({
        "task": result["task"],
        "dataset_sha256": result["dataset_sha256"],
        "demo_count": result["demo_count"],
        "env_args": result["env_args"],
        "samples": result["samples"],
        "early_jumps": result["first_10_frame_jumps_over_5cm"],
        "output": str(_output(args.task) / "data_contract.json"),
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
