#!/usr/bin/env python3
"""v2.1.1a Square grasp-attempt EDA, rollouts, candidate audit, and verifier."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
if str(DQC) in sys.path:
    sys.path.remove(str(DQC))
sys.path.insert(0, str(DQC))
OUT = ROOT / "outputs/robomimic/square_mh/v2.1.1a"
SOURCE = Path.home() / ".robomimic/square/mh/low_dim_v15.hdf5"
SUBSET = ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"
RUN_ROOT = ROOT / "outputs/robomimic/square_mh/v21d/runs/BC_AdaLN_W512/seed0"
EXPECTED_SOURCE = "da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d"
EXPECTED_SUBSET = "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515"
EXPECTED_PARAMS = 3_966_064
CHECKPOINTS = (50_000, 300_000)
ROLLOUT_SEEDS = tuple(range(2000, 2050))
EXISTING_SEEDS = set(range(0, 50)) | set(range(1000, 1050))
OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _demo_names(group) -> list[str]:
    return sorted(group.keys(), key=lambda name: int(name.removeprefix("demo_")))


def _decode(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _masks(source) -> dict[str, list[str]]:
    return {q: [_decode(x) for x in source[f"mask/{q}"][:]] for q in ("better", "okay", "worse")}


def _quat_angle(q) -> float:
    q = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12 or not np.isfinite(norm):
        return float("nan")
    return float(2.0 * np.arccos(np.clip(abs(q[3] / norm), 0.0, 1.0)))


def detect_attempts(actions, observations, next_observations=None, *, max_frames: int = 80) -> list[dict]:
    """Detect close-onset attempts; states[t] is the observation before action[t]."""
    a = np.asarray(actions, dtype=np.float32)
    obs = np.asarray(observations, dtype=np.float32)
    if next_observations is None:
        states = obs
    else:
        nxt = np.asarray(next_observations, dtype=np.float32)
        states = np.concatenate((obs[:1], nxt), axis=0) if len(obs) else obs
    n = len(a)
    if len(obs) != n or (next_observations is not None and len(states) != n + 1):
        raise ValueError("actions and observations are not aligned")
    attempts = []
    i = 1
    while i < n:
        if a[i, 6] <= 0.0 or a[i - 1, 6] > 0.0 or i + 2 >= n or not np.all(a[i:i + 3, 6] > 0.0):
            i += 1
            continue
        tc = i
        last_action = min(n - 1, tc + max_frames - 1)
        end = last_action
        reopen = None
        for j in range(tc + 1, min(n - 2, last_action - 2) + 1):
            if np.all(a[j:j + 3, 6] <= 0.0):
                reopen = j
                end = j - 1
                break
        base_z = float(states[tc, 18])
        observed_states = states[tc + 1:min(end + 2, len(states)), 18]
        lift_hits = np.flatnonzero(observed_states >= base_z + 0.02)
        success = bool(len(lift_hits))
        attempts.append({
            "tc": int(tc), "end": int(end), "reopen_start": reopen,
            "success": success,
            "success_state": int(tc + 1 + lift_hits[0]) if success else None,
            "relative_position": np.asarray(states[tc, 9:12], dtype=np.float32).tolist(),
            "relative_rotation_angle_rad": _quat_angle(states[tc, 12:16]),
            "tc_world_nut_z_m": base_z,
        })
        i = tc + 3
    return attempts


def _raw_demo(group) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs = np.concatenate([np.asarray(group[f"obs/{key}"], dtype=np.float32) for key in OBS_KEYS], axis=-1)
    nxt = np.concatenate([np.asarray(group[f"next_obs/{key}"], dtype=np.float32) for key in OBS_KEYS], axis=-1)
    actions = np.asarray(group["actions"], dtype=np.float32)
    if obs.shape[1] != 23 or actions.shape[1] != 7 or len(obs) != len(nxt) or len(obs) != len(actions):
        raise ValueError(f"unexpected Square HDF5 row shape for {group.name}")
    return obs, nxt, actions


def _attempt_stats(rows: list[dict]) -> dict:
    attempts = [attempt for demo in rows for attempt in demo["attempts"]]
    successes = [attempt for attempt in attempts if attempt["success"]]
    failures = [attempt for attempt in attempts if not attempt["success"]]
    return {
        "demos": len(rows), "close_events": len(attempts),
        "successful_attempts": len(successes), "failed_attempts": len(failures),
        "demos_with_failed_attempt": int(sum(bool(r["failed_attempts"]) for r in rows)),
        "attempts_per_demo": [int(r["attempt_count"]) for r in rows],
        "attempts_per_demo_p10_p50_p90": [float(x) for x in np.percentile(
            [r["attempt_count"] for r in rows], [10, 50, 90]
        )] if rows else [None, None, None],
        "relative_position_m_p10_p50_p90_success": _quantiles(
            [a["relative_position"] for d in rows for a in d["attempts"] if a["success"]], vector=True
        ),
        "relative_position_m_p10_p50_p90_failure": _quantiles(
            [a["relative_position"] for d in rows for a in d["attempts"] if not a["success"]], vector=True
        ),
        "relative_rotation_angle_rad_p10_p50_p90_success": _quantiles(
            [a["relative_rotation_angle_rad"] for d in rows for a in d["attempts"] if a["success"]]
        ),
        "relative_rotation_angle_rad_p10_p50_p90_failure": _quantiles(
            [a["relative_rotation_angle_rad"] for d in rows for a in d["attempts"] if not a["success"]]
        ),
    }


def _quantiles(values, vector=False):
    if not values:
        return [None, None, None] if not vector else [[None] * 3 for _ in range(3)]
    a = np.asarray(values, dtype=np.float64)
    if vector:
        return np.quantile(a, [0.1, 0.5, 0.9], axis=0).T.tolist()
    return [float(x) for x in np.quantile(a, [0.1, 0.5, 0.9])]


def _episode_source_rows(max_frames: int):
    with h5py.File(SOURCE, "r") as src, h5py.File(SUBSET, "r") as sub:
        names = _demo_names(src["data"])
        masks = _masks(src)
        quality = {name: q for q, demos in masks.items() for name in demos}
        subset_names = set(_demo_names(sub["data"]))
        records = []
        for name in names:
            obs, nxt, actions = _raw_demo(src[f"data/{name}"])
            attempts = detect_attempts(actions, obs, nxt, max_frames=max_frames)
            records.append({
                "demo": name, "quality": quality[name], "in_wo50_subset": name in subset_names,
                "attempt_count": len(attempts), "failed_attempts": sum(not a["success"] for a in attempts),
                "attempts": attempts,
            })
        return records, masks, subset_names


def _inspect_attempt_window(actions, states, tc: int, max_frames: int) -> dict:
    n = len(actions)
    last_action = min(n - 1, tc + max_frames - 1)
    end = last_action
    reopen = None
    for j in range(tc + 1, min(n - 2, last_action - 2) + 1):
        if np.all(actions[j:j + 3, 6] <= 0.0):
            reopen = j
            end = j - 1
            break
    base_z = float(states[tc, 18])
    stop_state = min(end + 2, len(states))
    hit = np.flatnonzero(states[tc + 1:stop_state, 18] >= base_z + 0.02)
    first_frame = int(tc + 1 + hit[0]) if len(hit) else None
    return {
        "tc": int(tc), "window_first_action_frame": int(tc), "window_last_action_frame": int(end),
        "window_frame_count": int(end - tc + 1), "reopen_start_frame": reopen,
        "cap_frames": int(max_frames), "base_nut_z_m": base_z,
        "threshold_nut_z_m": base_z + 0.02, "first_threshold_frame": first_frame,
        "first_threshold_z_m": float(states[first_frame, 18]) if first_frame is not None else None,
        "successful": first_frame is not None,
    }


def diagnose_demo(demo: str) -> int:
    if demo != "demo_55":
        raise ValueError("this follow-up diagnostic is scoped to demo_55")
    with h5py.File(SOURCE, "r") as src:
        obs, nxt, actions = _raw_demo(src[f"data/{demo}"])
    states = np.concatenate((obs[:1], nxt), axis=0) if len(obs) else obs
    existing = detect_attempts(actions, obs, nxt, max_frames=40)
    current = [_inspect_attempt_window(actions, states, int(a["tc"]), 40) for a in existing]
    extended = [_inspect_attempt_window(actions, states, int(a["tc"]), 80) for a in existing]
    initial_closed = bool(len(actions) >= 3 and np.all(actions[:3, 6] > 0.0))
    initial = _inspect_attempt_window(actions, states, 0, 40) if initial_closed else None
    reason_i = initial_closed
    reason_ii_tcs = [int(old["tc"]) for old, new in zip(current, extended, strict=True)
                     if not old["successful"] and new["successful"]
                     and new["first_threshold_frame"] is not None
                     and new["first_threshold_frame"] - new["tc"] > 39]
    current_by_tc = {int(r["tc"]): r for r in current}
    extended_by_tc = {int(r["tc"]): r for r in extended}
    event_tcs = set(current_by_tc)
    if initial_closed:
        event_tcs.add(0)
    out_dir = OUT / "diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "demo_55_frames.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "frame", "action_6", "gripper_opening_obs_7_minus_8", "nut_z_obs_18",
            "detected_close_event_tc", "current_40_window_tc", "current_40_window_end",
            "current_40_threshold_first_frame", "candidate_t0_close_event",
            "candidate_t0_window_end", "candidate_t0_threshold_first_frame",
        ))
        writer.writeheader()
        for frame in range(len(actions)):
            tc = next((x for x in sorted(event_tcs) if (
                frame >= (0 if x == 0 and initial_closed else x)
                and frame <= (initial["window_last_action_frame"] if x == 0 and initial_closed
                              else current_by_tc[x]["window_last_action_frame"])
            )), None)
            writer.writerow({
                "frame": frame, "action_6": float(actions[frame, 6]),
                "gripper_opening_obs_7_minus_8": float(obs[frame, 7] - obs[frame, 8]),
                "nut_z_obs_18": float(obs[frame, 18]),
                "detected_close_event_tc": frame if frame in current_by_tc else "",
                "current_40_window_tc": tc if tc is not None and tc in current_by_tc else "",
                "current_40_window_end": current_by_tc[tc]["window_last_action_frame"]
                    if tc is not None and tc in current_by_tc else "",
                "current_40_threshold_first_frame": current_by_tc[tc]["first_threshold_frame"]
                    if tc is not None and tc in current_by_tc else "",
                "candidate_t0_close_event": int(initial_closed) if frame == 0 else "",
                "candidate_t0_window_end": initial["window_last_action_frame"]
                    if initial_closed and frame <= initial["window_last_action_frame"] else "",
                "candidate_t0_threshold_first_frame": initial["first_threshold_frame"] if initial_closed else "",
            })
    alignment = float(np.max(np.abs(obs[1:] - nxt[:-1]))) if len(obs) > 1 else 0.0
    result = {
        "schema_version": "robomimic_v211a_demo55_diagnostic_v1", "demo": demo,
        "frames": int(len(actions)), "max_abs_obs_next_obs_alignment_error": alignment,
        "initial_three_action6_values": actions[:3, 6].astype(float).tolist(),
        "initial_three_gripper_opening_values": (obs[:3, 7] - obs[:3, 8]).astype(float).tolist(),
        "initial_three_nut_z_values": obs[:3, 18].astype(float).tolist(),
        "initial_closed_for_three_frames": initial_closed,
        "current_rule_events_40_frames": current,
        "same_events_80_frame_audit": extended,
        "candidate_t0_event_40_frame_audit": initial,
        "reason_i_confirmed": reason_i, "reason_ii_tc_frames": reason_ii_tcs,
        "diagnostic_csv": str(csv_path.relative_to(ROOT)),
    }
    _write(out_dir / "demo_55_diagnostic.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


def gate0() -> int:
    from v21c_diagnostics import _config_agent
    source_hash = _sha(SOURCE)
    subset_hash = _sha(SUBSET)
    run_dir = _find_run_dir()
    checkpoints = {}
    for step in CHECKPOINTS:
        path = run_dir / f"params_{step}.pkl"
        agent, flags, fields, _ = _config_agent("square", "adaln_zero", run_dir, step)
        ema = agent.ema_actor_params
        param_count = int(sum(np.prod(np.shape(x), dtype=np.int64) for x in __import__("jax").tree_util.tree_leaves(ema)))
        checkpoints[str(step)] = {
            "path": str(path.resolve()), "sha256": _sha(path), "restored": True,
            "actor_type": flags["agent"].get("actor_type"), "ema_present": ema is not None,
            "ema_parameter_count": param_count, "expected_parameter_count": EXPECTED_PARAMS,
            "passed": bool(ema is not None and param_count == EXPECTED_PARAMS
                            and flags["agent"].get("actor_type") == "adaln_zero"),
        }
        del agent, fields
    record = {
        "schema_version": "robomimic_v211a_gate0_v1", "source_path": str(SOURCE.resolve()),
        "source_sha256": source_hash, "source_expected_sha256": EXPECTED_SOURCE,
        "subset_path": str(SUBSET.resolve()), "subset_sha256": subset_hash,
        "subset_expected_sha256": EXPECTED_SUBSET, "run_dir": str(run_dir.resolve()),
        "checkpoints": checkpoints,
        "passed": bool(source_hash == EXPECTED_SOURCE and subset_hash == EXPECTED_SUBSET
                        and all(x["passed"] for x in checkpoints.values())),
    }
    _write(OUT / "g0.json", record)
    print(json.dumps(record, indent=2), flush=True)
    return 0 if record["passed"] else 4


def _find_run_dir() -> Path:
    candidates = sorted(p.parent for p in RUN_ROOT.rglob("flags.json")
                        if all((p.parent / f"params_{s}.pkl").is_file() for s in CHECKPOINTS))
    if len(candidates) != 1:
        raise RuntimeError(f"expected one Square v2.1d run with 50k and 300k checkpoints; found {candidates}")
    return candidates[0]


def e1() -> int:
    g0_path = OUT / "g0.json"
    if not g0_path.is_file() or not json.loads(g0_path.read_text())["passed"]:
        raise RuntimeError("G0 must pass before E1")
    before_records, masks, subset_names = _episode_source_rows(40)
    after_records, masks_after, subset_names_after = _episode_source_rows(80)
    if masks != masks_after or subset_names != subset_names_after:
        raise ValueError("source or WO50 demo membership changed during E1")
    def group_records(records):
        groups = {}
        for quality in ("worse", "okay", "better"):
            groups[f"all_{quality}"] = [r for r in records if r["quality"] == quality]
            groups[f"wo50_{quality}"] = [r for r in records if r["quality"] == quality and r["in_wo50_subset"]]
        return groups
    groups_before = group_records(before_records)
    groups_after = group_records(after_records)
    e1_before = {name: _attempt_stats(rows) for name, rows in groups_before.items()}
    e1_after = {name: _attempt_stats(rows) for name, rows in groups_after.items()}
    before_by_demo = {r["demo"]: {int(a["tc"]): bool(a["success"]) for a in r["attempts"]}
                      for r in before_records}
    after_by_demo = {r["demo"]: {int(a["tc"]): bool(a["success"]) for a in r["attempts"]}
                     for r in after_records}
    changed_labels = []
    for name in sorted(after_by_demo, key=lambda n: int(n.removeprefix("demo_"))):
        for tc, label_after in after_by_demo[name].items():
            label_before = before_by_demo[name].get(tc)
            if label_before is not None and label_before != label_after:
                changed_labels.append({"demo": name, "tc": tc,
                    "before": "success" if label_before else "failure",
                    "after": "success" if label_after else "failure"})
    subset_mismatch = [r["demo"] for r in after_records
                       if r["in_wo50_subset"] and not any(a["success"] for a in r["attempts"])]
    rng_demo = np.random.default_rng(0)
    subset_order = np.asarray(sorted(subset_names, key=lambda n: int(n.removeprefix("demo_"))), dtype=object)
    perm = rng_demo.permutation(len(subset_order))
    held_n = int(round(0.2 * len(subset_order)))
    held = set(subset_order[perm[:held_n]].tolist())
    train = set(subset_order[perm[held_n:]].tolist())
    rng_roll = np.random.default_rng(0)
    rollout_ids = [f"{step}:{seed}" for step in CHECKPOINTS for seed in ROLLOUT_SEEDS]
    roll_perm = rng_roll.permutation(len(rollout_ids))
    roll_held = set(rollout_ids[i] for i in roll_perm[:len(rollout_ids) // 2])
    roll_train = set(rollout_ids) - roll_held
    g2 = {
        "demo_count": len(subset_names), "demo_train_count": len(train), "demo_validation_count": len(held),
        "demo_splits_disjoint": not bool(train & held),
        "rollout_episode_count": len(rollout_ids), "rollout_train_count": len(roll_train),
        "rollout_validation_count": len(roll_held), "rollout_splits_disjoint": not bool(roll_train & roll_held),
        "rollout_seeds": list(ROLLOUT_SEEDS), "existing_rollout_seeds": sorted(EXISTING_SEEDS),
        "rollout_seed_overlap": sorted(set(ROLLOUT_SEEDS) & EXISTING_SEEDS),
        "passed": bool(not (train & held) and not (roll_train & roll_held)
                        and not (set(ROLLOUT_SEEDS) & EXISTING_SEEDS)),
    }
    result = {
        "schema_version": "robomimic_v211a_e1_v2", "detection_rule": {
            "close": "action[6] transitions <=0 to >0 and remains >0 for 3 frames",
            "window_before": "tc through frame before 3 consecutive <=0 actions, capped at 40 frames",
            "window_after": "tc through frame before 3 consecutive <=0 actions, capped at 80 frames",
            "success": "any world nut z in obs[18] reaches z(tc)+0.02m during window",
            "relative_pose": "obs[9:12], relative quaternion obs[12:16], xyzw",
        },
        "quality_counts": {q: len(masks[q]) for q in ("worse", "okay", "better")},
        "wo50_subset_counts": {q: sum(r["in_wo50_subset"] and r["quality"] == q for r in after_records)
                                for q in ("worse", "okay", "better")},
        "groups_before_40": e1_before, "groups_after_80": e1_after,
        "changed_attempt_labels": changed_labels,
        "g1_subset_before_40": {"demos_checked": len(subset_names),
            "mismatching_demos": sorted(r["demo"] for r in before_records if r["in_wo50_subset"]
                                         and not any(a["success"] for a in r["attempts"])),
            "passed": not any(r["in_wo50_subset"] and not any(a["success"] for a in r["attempts"])
                               for r in before_records)},
        "g1_subset": {"demos_checked": len(subset_names),
            "mismatching_demos": sorted(subset_mismatch), "passed": not subset_mismatch},
        "g2": g2,
        "demo_split": {"train": sorted(train), "validation": sorted(held)},
        "rollout_split": {"train": sorted(roll_train), "validation": sorted(roll_held)},
    }
    _write(OUT / "e1.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("demo_split", "rollout_split")}, indent=2), flush=True)
    return 0 if result["g1_subset"]["passed"] and g2["passed"] else 4


def _success_info(info) -> bool:
    if not isinstance(info, dict):
        return False
    if float(info.get("success", 0.0) or 0.0) > 0:
        return True
    return any(_success_info(v) for v in info.values() if isinstance(v, dict))


def _load_actor(step: int):
    from v21c_diagnostics import _config_agent
    run_dir = _find_run_dir()
    agent, flags, fields, _ = _config_agent("square", "adaln_zero", run_dir, step)
    if flags["agent"].get("actor_type") != "adaln_zero":
        raise ValueError("checkpoint actor_type is not adaln_zero")
    del fields
    return agent, flags, run_dir


def _settling_frame(position, quaternion, *, window: int = 5) -> int | None:
    """Match v2.0g: first frame >=1 with a quiet following five-frame pose span."""
    p = np.asarray(position, dtype=np.float64)
    q = np.asarray(quaternion, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or q.shape != (len(p), 4):
        raise ValueError("settling inputs must be aligned position and xyzw quaternion arrays")
    for start in range(1, max(1, len(p) - window + 1)):
        end = start + window - 1
        if end >= len(p):
            break
        pos_span = float(np.max(np.linalg.norm(p[start:end + 1] - p[start], axis=1)))
        q0 = q[start] / np.linalg.norm(q[start])
        q_window = q[start:end + 1] / np.linalg.norm(q[start:end + 1], axis=1, keepdims=True)
        dot = np.abs(np.sum(q_window * q0[None, :], axis=1))
        rot_span = float(np.max(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))
        if pos_span < 0.003 and rot_span < np.deg2rad(3.0):
            return start
    return None


def _episode_pose_summary(observations, nut_pos, peg_pos, success_trace) -> dict:
    """Classify an episode relative to its v2.0g settling height."""
    obs = np.asarray(observations, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[1] != 23:
        raise ValueError("episode observations must have shape (frames, 23)")
    settle = _settling_frame(obs[:, 16:19], obs[:, 19:23])
    z_rest = float(obs[settle, 18]) if settle is not None else None
    post = np.asarray(nut_pos, dtype=np.float64)
    peg = np.asarray(peg_pos, dtype=np.float64)
    if len(post) != len(peg):
        raise ValueError("nut and peg transition arrays must have equal length")
    state_pos = np.concatenate((obs[:1, 16:19], post), axis=0)
    if z_rest is None:
        lift = np.empty(0, dtype=np.int64)
        drop = False
        near = np.flatnonzero(np.linalg.norm(post[:, :2] - peg[:, :2], axis=1) < 0.03)
        success = bool(np.any(success_trace))
        category = "no_settle"
    else:
        lift = np.flatnonzero(state_pos[:, 2] >= z_rest + 0.02)
        near = np.flatnonzero(np.linalg.norm(post[:, :2] - peg[:, :2], axis=1) < 0.03)
        success = bool(np.any(success_trace))
        raised = bool(len(lift))
        drop = bool(raised and np.any(state_pos[lift[0]:, 2] < z_rest + 0.01))
        category = "success" if success else ("grasp_failure" if not raised else
                    ("transport_failure" if drop or not len(near) else "insertion_failure"))
    raised = bool(len(lift))
    return {"success": success, "raised": raised, "ever_near_peg": bool(len(near)),
            "category": category, "drop_after_lift_below_1cm": drop,
            "settling_frame": settle, "z_rest_m": z_rest,
            "first_frame_minus_z_rest_m": float(obs[0, 18] - z_rest) if z_rest is not None else None,
            "first_lift_step": int(lift[0]) if len(lift) and lift[0] > 0 else (0 if len(lift) else None),
            "first_peg_3cm_step": int(near[0] + 1) if len(near) else None}


def _p4_summary(nut_pos, peg_pos, success_trace, observations=None) -> dict:
    """Use settled object height for episode labels; per-attempt labels stay unchanged."""
    if observations is None:
        raise ValueError("observations are required to compute the settling height")
    return _episode_pose_summary(observations, nut_pos, peg_pos, success_trace)


def _quantile_triplet(values):
    array = np.asarray([x for x in values if x is not None], dtype=np.float64)
    return ([float(x) for x in np.quantile(array, [0.1, 0.5, 0.9])] if len(array)
            else [None, None, None])


def reclassify_existing(step: int) -> int:
    """Recheck saved partial rollout labels and compare settled-height metrics."""
    import csv

    g0 = json.loads((OUT / "g0.json").read_text())
    e1 = json.loads((OUT / "e1.json").read_text())
    summary_path = OUT / "rollouts" / f"step_{step}_partial_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"existing partial summary is required: {summary_path}")
    old_summary = json.loads(summary_path.read_text())
    old_by_seed = {int(row["reset_seed"]): row for row in old_summary["episodes"]}
    episode_rows = []
    first_offsets, settling_frames = [], []
    frame_records = []
    for path in sorted((OUT / "rollouts" / str(step)).glob("episode_*.npz"),
                       key=lambda p: int(p.stem.split("_")[-1])):
        with np.load(path, allow_pickle=False) as z:
            obs, nxt, actions = z["observations"], z["next_observations"], z["actions"]
            seed = int(z["reset_seed"])
            new_p4 = _p4_summary(z["nut_position"], z["peg_position"], z["success"], obs)
        attempts = detect_attempts(actions, obs, nxt)
        successful_attempts = sum(bool(a["success"]) for a in attempts)
        old_category = old_by_seed[seed]["p4_category"]
        row = {"reset_seed": seed, "old_category": old_category,
               "new_category": new_p4["category"],
               "classification_changed": old_category != new_p4["category"],
               "settling_frame": new_p4["settling_frame"], "z_rest_m": new_p4["z_rest_m"],
               "first_frame_minus_z_rest_m": new_p4["first_frame_minus_z_rest_m"],
               "frames": int(len(actions)), "attempt_count": len(attempts),
               "successful_attempts": int(successful_attempts),
               "failed_attempts": int(len(attempts) - successful_attempts),
               "new_category_success": new_p4["success"], "new_category_raised": new_p4["raised"],
               "drop_after_lift_below_1cm": new_p4["drop_after_lift_below_1cm"]}
        episode_rows.append(row)
        if new_p4["settling_frame"] is not None:
            first_offsets.append(new_p4["first_frame_minus_z_rest_m"])
            settling_frames.append(new_p4["settling_frame"])
        success_mismatch = new_p4["category"] == "success" and successful_attempts < 1
        grasp_mismatch = new_p4["category"] == "grasp_failure" and successful_attempts != 0
        if success_mismatch or grasp_mismatch or new_p4["category"] == "no_settle":
            p = obs[:, 18].astype(np.float64)
            z_rest = new_p4["z_rest_m"]
            lift_indices = np.flatnonzero(p >= z_rest + 0.02) if z_rest is not None else np.array([], dtype=int)
            first_lift = int(lift_indices[0]) if len(lift_indices) else None
            for frame in range(len(obs)):
                nut_z = float(obs[frame, 18])
                frame_records.append({
                    "checkpoint_step": step, "seed": seed, "frame": frame,
                    "gripper_command_action6": float(actions[frame, 6]),
                    "gripper_opening_obs7_minus_obs8": float(obs[frame, 7] - obs[frame, 8]),
                    "nut_z_obs18": nut_z, "z_rest_m": z_rest,
                    "lifted_by_frame": bool(z_rest is not None and nut_z >= z_rest + 0.02),
                    "dropped_by_frame": bool(z_rest is not None and first_lift is not None
                                              and frame >= first_lift and nut_z < z_rest + 0.01),
                    "episode_classification": new_p4["category"],
                    "successful_attempts": int(successful_attempts),
                })
    old_counts = {name: sum(row["old_category"] == name for row in episode_rows)
                  for name in ("success", "grasp_failure", "transport_failure", "insertion_failure")}
    new_counts = {name: sum(row["new_category"] == name for row in episode_rows)
                  for name in ("success", "grasp_failure", "transport_failure", "insertion_failure", "no_settle")}
    success_mismatch = [row["reset_seed"] for row in episode_rows
                        if row["new_category"] == "success" and row["successful_attempts"] < 1]
    grasp_mismatch = [row["reset_seed"] for row in episode_rows
                      if row["new_category"] == "grasp_failure" and row["successful_attempts"] != 0]
    frame_path = OUT / "reclassification" / f"step_{step}_g1_mismatch_frames.csv"
    if frame_records:
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        with frame_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(frame_records[0]))
            writer.writeheader()
            writer.writerows(frame_records)
    result = {
        "schema_version": "robomimic_v211a_settled_height_reclassification_v1",
        "checkpoint_step": step, "episodes": episode_rows,
        "preexisting_gates": {"G0": bool(g0.get("passed")),
            "G1_subset": bool(e1.get("g1_subset", {}).get("passed")),
            "G2": bool(e1.get("g2", {}).get("passed"))},
        "old_category_counts": old_counts, "new_category_counts": new_counts,
        "changed_seeds": [row["reset_seed"] for row in episode_rows if row["classification_changed"]],
        "settled_height_metrics": {
            "episodes": len(episode_rows), "settling_frame_p50": float(np.quantile(settling_frames, 0.5))
                if settling_frames else None,
            "settling_frame_defined_count": len(settling_frames),
            "first_frame_z_minus_z_rest_m_p10_p50_p90": _quantile_triplet(first_offsets)},
        "G1_success_without_successful_attempt": success_mismatch,
        "G1_grasp_failure_with_successful_attempt": grasp_mismatch,
        "episodes_without_settling_frame": [row["reset_seed"] for row in episode_rows
                                              if row["settling_frame"] is None],
        "G1_passed": bool(len(episode_rows) == 35 and not success_mismatch and not grasp_mismatch
                           and len(settling_frames) == len(episode_rows)),
        "mismatch_frame_csv": str(frame_path.relative_to(ROOT)) if frame_records else None,
        "mismatch_frame_count": len(frame_records),
    }
    source_rows = []
    with h5py.File(SOURCE, "r") as src:
        for demo in _demo_names(src["data"]):
            obs, _, _ = _raw_demo(src[f"data/{demo}"])
            settle = _settling_frame(obs[:, 16:19], obs[:, 19:23])
            source_rows.append({"demo": demo, "settling_frame": settle,
                                "first_frame_minus_z_rest_m": (
                                    float(obs[0, 18] - obs[settle, 18]) if settle is not None else None)})
    result["square_mh_demo_metrics"] = {
        "demos": len(source_rows),
        "settling_frame_p50": float(np.quantile(
            [r["settling_frame"] for r in source_rows if r["settling_frame"] is not None], 0.5))
            if any(r["settling_frame"] is not None for r in source_rows) else None,
        "settling_frame_defined_count": sum(r["settling_frame"] is not None for r in source_rows),
        "first_frame_z_minus_z_rest_m_p10_p50_p90": _quantile_triplet(
            [r["first_frame_minus_z_rest_m"] for r in source_rows]),
    }
    _write(OUT / "reclassification" / f"step_{step}.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["G1_passed"] else 4


def e2(step: int) -> int:
    e1_data = json.loads((OUT / "e1.json").read_text())
    if not e1_data["g1_subset"]["passed"] or not e1_data["g2"]["passed"]:
        raise RuntimeError("G1 subset and G2 must pass before E2")
    if not json.loads((OUT / "g0.json").read_text())["passed"]:
        raise RuntimeError("G0 must pass before E2")
    import jax
    import jax.numpy as jnp
    from utils.robomimic import make_robomimic_env

    agent, _, run_dir = _load_actor(step)
    env = make_robomimic_env("square", seed=0, dataset_type="mh")
    suite = env.env.env
    peg_id = int(suite.peg1_body_id)
    episode_rows = []
    epi_dir = OUT / "rollouts" / str(step)
    epi_dir.mkdir(parents=True, exist_ok=True)
    try:
        for seed in ROLLOUT_SEEDS:
            obs, _ = env.reset(options={"seed": int(seed)})
            rng = jax.random.PRNGKey(int(seed))
            queue = []
            decision = 0
            obs_rows, next_rows, action_rows = [], [], []
            chunks, chunk_steps = [], []
            nut_pos, nut_quat, peg_pos, rewards, success_rows = [], [], [], [], []
            done = False
            info = {}
            while not done and len(action_rows) < 400:
                if not queue:
                    rng, key = jax.random.split(rng)
                    chunk = np.asarray(jax.device_get(agent.sample_actions(
                        observations=jnp.asarray(obs, dtype=jnp.float32), goals=None, seed=key,
                        best_of_n_override=1,
                    )), dtype=np.float32).reshape(5, 7)
                    queue = [x.copy() for x in chunk]
                    decision += 1
                within = 5 - len(queue)
                action = np.clip(queue.pop(0), -1.0, 1.0).astype(np.float32)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                obs_rows.append(np.asarray(obs, dtype=np.float32))
                next_rows.append(np.asarray(next_obs, dtype=np.float32))
                action_rows.append(action)
                chunks.append(decision - 1)
                chunk_steps.append(within)
                nut_pos.append(np.asarray(next_obs[16:19], dtype=np.float32))
                nut_quat.append(np.asarray(next_obs[19:23], dtype=np.float32))
                peg_pos.append(np.asarray(suite.sim.data.body_xpos[peg_id], dtype=np.float32).copy())
                rewards.append(float(reward))
                success_rows.append(bool(float(reward) > 0.0 or _success_info(info)))
                obs = next_obs
            arrays = {
                "observations": np.asarray(obs_rows, dtype=np.float32),
                "next_observations": np.asarray(next_rows, dtype=np.float32),
                "actions": np.asarray(action_rows, dtype=np.float32),
                "chunk_number": np.asarray(chunks, dtype=np.int32),
                "chunk_step": np.asarray(chunk_steps, dtype=np.int8),
                "nut_position": np.asarray(nut_pos, dtype=np.float32),
                "nut_quaternion_xyzw": np.asarray(nut_quat, dtype=np.float32),
                "peg_position": np.asarray(peg_pos, dtype=np.float32),
                "reward": np.asarray(rewards, dtype=np.float32),
                "success": np.asarray(success_rows, dtype=np.bool_),
                "reset_seed": np.asarray(seed, dtype=np.int32),
                "checkpoint_step": np.asarray(step, dtype=np.int32),
            }
            path = epi_dir / f"episode_{seed}.npz"
            np.savez_compressed(path, **arrays)
            attempts = detect_attempts(arrays["actions"], arrays["observations"], arrays["next_observations"])
            p4 = _p4_summary(arrays["nut_position"], arrays["peg_position"], arrays["success"],
                             arrays["observations"])
            row = {"checkpoint_step": step, "reset_seed": seed, "frames": len(action_rows),
                   "attempt_count": len(attempts), "successful_attempts": sum(a["success"] for a in attempts),
                   "failed_attempts": sum(not a["success"] for a in attempts), "attempts": attempts,
                   "p4": p4, "npz": str(path.relative_to(ROOT))}
            episode_rows.append(row)
            print(f"E2 step={step} seed={seed} category={p4['category']} attempts={len(attempts)} "
                  f"successful_attempts={row['successful_attempts']} frames={len(action_rows)}", flush=True)
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    grasp_mismatch = [r["reset_seed"] for r in episode_rows
                      if r["p4"]["category"] == "grasp_failure" and r["successful_attempts"] != 0]
    success_mismatch = [r["reset_seed"] for r in episode_rows
                        if r["p4"]["category"] == "success" and r["successful_attempts"] < 1]
    no_settle = [r["reset_seed"] for r in episode_rows if r["p4"]["category"] == "no_settle"]
    result = {
        "schema_version": "robomimic_v211a_e2_v1", "checkpoint_step": step,
        "checkpoint": str((run_dir / f"params_{step}.pkl").resolve()), "ema_actor": True,
        "reset_seeds": list(ROLLOUT_SEEDS), "horizon": 400, "episodes": episode_rows,
        "episode_category_counts": {key: sum(r["p4"]["category"] == key for r in episode_rows)
                                     for key in ("success", "grasp_failure", "transport_failure", "insertion_failure", "no_settle")},
        "transport_failures_with_drop": sum(r["p4"]["category"] == "transport_failure" and
                                             r["p4"]["drop_after_lift_below_1cm"] for r in episode_rows),
        "G1_rollout_success_without_successful_attempt": success_mismatch,
        "G1_grasp_failure_with_successful_attempt": grasp_mismatch,
        "episodes_without_settling_frame": no_settle,
    }
    result["G1_passed"] = not success_mismatch and not grasp_mismatch and not no_settle
    _write(OUT / "rollouts" / f"step_{step}.json", result)
    return 0 if result["G1_passed"] else 4


def g1_rollout_gate() -> int:
    records = [json.loads((OUT / "rollouts" / f"step_{step}.json").read_text()) for step in CHECKPOINTS]
    mismatch = {str(r["checkpoint_step"]): {
        "success_without_successful_attempt": r["G1_rollout_success_without_successful_attempt"],
        "grasp_failure_with_successful_attempt": r["G1_grasp_failure_with_successful_attempt"],
    } for r in records if not r["G1_passed"]}
    result = {"schema_version": "robomimic_v211a_gates_v1", "G0": json.loads((OUT / "g0.json").read_text()),
              "G1_subset": json.loads((OUT / "e1.json").read_text())["g1_subset"],
              "G1_rollout": {str(r["checkpoint_step"]): {"passed": r["G1_passed"],
                    "success_without_successful_attempt": r["G1_rollout_success_without_successful_attempt"],
                    "grasp_failure_with_successful_attempt": r["G1_grasp_failure_with_successful_attempt"]}
                    for r in records},
              "G2": json.loads((OUT / "e1.json").read_text())["g2"], "mismatches": mismatch,
              "passed": bool(all(r["G1_passed"] for r in records)
                              and json.loads((OUT / "g0.json").read_text())["passed"]
                              and json.loads((OUT / "e1.json").read_text())["g1_subset"]["passed"]
                              and json.loads((OUT / "e1.json").read_text())["g2"]["passed"])}
    _write(OUT / "gates.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 4


def summarize_partial(step: int) -> int:
    epi_dir = OUT / "rollouts" / str(step)
    episode_rows = []
    all_attempts = []
    for path in sorted(epi_dir.glob("episode_*.npz"), key=lambda p: int(p.stem.split("_")[-1])):
        with np.load(path, allow_pickle=False) as z:
            obs, nxt, actions = z["observations"], z["next_observations"], z["actions"]
            seed = int(z["reset_seed"])
            p4 = _p4_summary(z["nut_position"], z["peg_position"], z["success"], obs)
        attempts = detect_attempts(actions, obs, nxt)
        all_attempts.extend(attempts)
        episode_rows.append({
            "reset_seed": seed, "frames": int(len(actions)), "p4_category": p4["category"],
            "p4_success": p4["success"], "drop_after_lift_below_1cm": p4["drop_after_lift_below_1cm"],
            "attempt_count": len(attempts), "successful_attempts": sum(a["success"] for a in attempts),
            "failed_attempts": sum(not a["success"] for a in attempts),
        })
    grasp_mismatch = [r["reset_seed"] for r in episode_rows
                      if r["p4_category"] == "grasp_failure" and r["successful_attempts"] > 0]
    success_mismatch = [r["reset_seed"] for r in episode_rows
                        if r["p4_category"] == "success" and r["successful_attempts"] < 1]
    seen = len(episode_rows)
    result = {
        "schema_version": "robomimic_v211a_e2_partial_summary_v1", "checkpoint_step": step,
        "expected_episodes": 50, "episodes_recorded": seen, "complete": seen == 50,
        "reset_seeds_recorded": [r["reset_seed"] for r in episode_rows],
        "episode_category_counts": {key: sum(r["p4_category"] == key for r in episode_rows)
                                     for key in ("success", "grasp_failure", "transport_failure", "insertion_failure", "no_settle")},
        "transport_failures_with_drop": sum(r["p4_category"] == "transport_failure"
                                             and r["drop_after_lift_below_1cm"] for r in episode_rows),
        "attempts": {"count": len(all_attempts),
            "successful": sum(a["success"] for a in all_attempts),
            "failed": sum(not a["success"] for a in all_attempts)},
        "relative_position_m_p10_p50_p90_success": _quantiles(
            [a["relative_position"] for a in all_attempts if a["success"]], vector=True),
        "relative_position_m_p10_p50_p90_failure": _quantiles(
            [a["relative_position"] for a in all_attempts if not a["success"]], vector=True),
        "relative_rotation_angle_rad_p10_p50_p90_success": _quantiles(
            [a["relative_rotation_angle_rad"] for a in all_attempts if a["success"]]),
        "relative_rotation_angle_rad_p10_p50_p90_failure": _quantiles(
            [a["relative_rotation_angle_rad"] for a in all_attempts if not a["success"]]),
        "G1_success_without_successful_attempt": success_mismatch,
        "G1_grasp_failure_with_successful_attempt": grasp_mismatch,
        "episodes_without_settling_frame": [r["reset_seed"] for r in episode_rows
                                              if r["p4_category"] == "no_settle"],
        "episodes": episode_rows,
    }
    result["G1_passed"] = bool(seen == 50 and not success_mismatch and not grasp_mismatch
                               and not result["episodes_without_settling_frame"])
    path = OUT / "rollouts" / f"step_{step}_partial_summary.json"
    _write(path, result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


def e3(step: int) -> int:
    import jax
    import jax.numpy as jnp

    agent, _, _ = _load_actor(step)
    state_rows = []
    state_candidates = []
    state_meta = []
    state_obs = []
    for seed in ROLLOUT_SEEDS:
        path = OUT / "rollouts" / str(step) / f"episode_{seed}.npz"
        with np.load(path, allow_pickle=False) as z:
            obs, next_obs, actions = z["observations"], z["next_observations"], z["actions"]
            chunks, chunk_steps = z["chunk_number"], z["chunk_step"]
        attempts = detect_attempts(actions, obs, next_obs)
        for attempt_idx, attempt in enumerate(attempts):
            tc = attempt["tc"]
            decision_rows = [int(t) for t in range(max(0, tc - 10), tc + 1)
                             if t < len(chunks) and chunk_steps[t] == 0]
            for start in decision_rows:
                decision = int(chunks[start])
                key = jax.random.PRNGKey(0)
                key = jax.random.fold_in(key, int(step))
                key = jax.random.fold_in(key, int(seed))
                key = jax.random.fold_in(key, int(start))
                noise = jax.random.normal(key, (32, int(agent.config["actor_action_dim"])), dtype=jnp.float32)
                repeated = jnp.broadcast_to(jnp.asarray(obs[start], dtype=jnp.float32), (32, 23))
                params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
                acts = np.asarray(jax.device_get(agent.compute_flow_actions(repeated, noise, actor_params=params)),
                                  dtype=np.float32).reshape(32, 16, 7)[:, :5]
                executed = np.zeros((5, 7), dtype=np.float32)
                count = min(5, len(actions) - start)
                executed[:count] = actions[start:start + count]
                flat_exec = executed.reshape(-1)
                distance = float(np.min(np.linalg.norm(acts.reshape(32, -1) - flat_exec[None, :], axis=1)))
                state_id = len(state_rows)
                state_rows.append({
                    "state_id": state_id, "reset_seed": seed, "episode_key": f"{step}:{seed}",
                    "attempt_index": attempt_idx, "attempt_success": bool(attempt["success"]),
                    "tc": tc, "chunk_start_frame": start, "chunk_number": decision,
                    "position_action_dim_std_mean": float(np.std(acts[:, :, :3], axis=0).mean()),
                    "sum_position_action_dim_std_mean": float(np.std(acts[:, :, :3].sum(axis=1), axis=0).mean()),
                    "closing_candidate_fraction": float(np.mean(np.any(acts[:, :, 6] > 0.0, axis=1))),
                    "nearest_executed_chunk_l2": distance,
                })
                state_obs.append(obs[start].copy())
                state_candidates.append(acts.copy())
    npz = OUT / "candidate_states" / f"step_{step}.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, observations=np.asarray(state_obs, dtype=np.float32),
                        candidates=np.asarray(state_candidates, dtype=np.float32),
                        success=np.asarray([r["attempt_success"] for r in state_rows], dtype=np.bool_),
                        episode_key=np.asarray([r["episode_key"] for r in state_rows]),
                        reset_seed=np.asarray([r["reset_seed"] for r in state_rows], dtype=np.int32),
                        state_id=np.arange(len(state_rows), dtype=np.int32))
    summary = {}
    for label, success in (("successful_attempt_states", True), ("failed_attempt_states", False)):
        rows = [r for r in state_rows if r["attempt_success"] == success]
        summary[label] = {"decision_states": len(rows),
            "position_action_dim_std_mean": _mean([r["position_action_dim_std_mean"] for r in rows]),
            "sum_position_action_dim_std_mean": _mean([r["sum_position_action_dim_std_mean"] for r in rows]),
            "closing_candidate_fraction": _mean([r["closing_candidate_fraction"] for r in rows]),
            "nearest_executed_chunk_l2": _mean([r["nearest_executed_chunk_l2"] for r in rows])}
    result = {"schema_version": "robomimic_v211a_e3_v1", "checkpoint_step": step,
              "candidate_count": 32, "states": state_rows, "groups": summary,
              "state_archive": str(npz.relative_to(ROOT)),
              "definitions": {"position_std": "mean over first-five time positions and xyz dimensions of candidate std",
                  "summed_position_std": "mean over xyz dimensions of std across candidates after summing the five xyz action vectors",
                  "nearest_distance": "minimum Euclidean distance in flattened first-five 35-D action space"}}
    _write(OUT / "candidate_states" / f"step_{step}.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "states"}, indent=2), flush=True)
    return 0


def _mean(values):
    return float(np.mean(values)) if values else None


def _features(obs, actions, tc):
    rows = []
    labels = []
    ids = []
    for i, attempt in enumerate(tc):
        lo = max(0, int(attempt["tc"]) - 10)
        hi = int(attempt["tc"])
        for t in range(lo, hi + 1):
            chunk = np.zeros((5, 7), dtype=np.float32)
            take = min(5, len(actions) - t)
            if take > 0:
                chunk[:take] = actions[t:t + take]
            rows.append(np.concatenate((obs[t].astype(np.float32), chunk.reshape(-1))))
            labels.append(float(attempt["success"]))
            ids.append(i)
    return (np.asarray(rows, dtype=np.float32).reshape(-1, 58),
            np.asarray(labels, dtype=np.float32), np.asarray(ids, dtype=np.int32))


def _demo_feature_records(names: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats, ys, attempt_ids = [], [], []
    next_id = 0
    with h5py.File(SOURCE, "r") as src:
        for name in sorted(names, key=lambda n: int(n.removeprefix("demo_"))):
            obs, nxt, actions = _raw_demo(src[f"data/{name}"])
            attempts = detect_attempts(actions, obs, nxt)
            x, y, ids = _features(obs, actions, attempts)
            if len(x):
                feats.append(x); ys.append(y); attempt_ids.append(ids + next_id)
            next_id += len(attempts)
    if not feats:
        return np.empty((0, 58), np.float32), np.empty(0, np.float32), np.empty(0, np.int32)
    return np.concatenate(feats), np.concatenate(ys), np.concatenate(attempt_ids)


def _rollout_feature_records(episode_keys: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats, ys, attempt_ids = [], [], []
    next_id = 0
    for step in CHECKPOINTS:
        for seed in ROLLOUT_SEEDS:
            key = f"{step}:{seed}"
            if key not in episode_keys:
                continue
            with np.load(OUT / "rollouts" / str(step) / f"episode_{seed}.npz", allow_pickle=False) as z:
                obs, nxt, actions = z["observations"], z["next_observations"], z["actions"]
            attempts = detect_attempts(actions, obs, nxt)
            x, y, ids = _features(obs, actions, attempts)
            if len(x):
                feats.append(x); ys.append(y); attempt_ids.append(ids + next_id)
            next_id += len(attempts)
    if not feats:
        return np.empty((0, 58), np.float32), np.empty(0, np.float32), np.empty(0, np.int32)
    return np.concatenate(feats), np.concatenate(ys), np.concatenate(attempt_ids)


def _datasets():
    e1_data = json.loads((OUT / "e1.json").read_text())
    if not json.loads((OUT / "gates.json").read_text())["passed"]:
        raise RuntimeError("G0/G1/G2 must pass before verifier training")
    split = e1_data["demo_split"]
    all_subset = set(split["train"]) | set(split["validation"])
    train_demos = set(split["train"])
    held_demos = set(split["validation"])
    with h5py.File(SOURCE, "r") as src:
        masks = _masks(src)
    outside = (set(masks["okay"]) | set(masks["better"])) - all_subset
    expected_outside = 150
    if len(outside) != expected_outside:
        raise ValueError(f"expected {expected_outside} outside-subset okay/better demos, found {len(outside)}")
    x_train_d, y_train_d, id_train_d = _demo_feature_records(train_demos)
    x_a, y_a, id_a = _demo_feature_records(held_demos)
    x_c, y_c, id_c = _demo_feature_records(outside)
    rollout_split = e1_data["rollout_split"]
    x_rb, y_rb, id_rb = _rollout_feature_records(set(rollout_split["validation"]))
    x_rt, y_rt, id_rt = _rollout_feature_records(set(rollout_split["train"]))
    return {
        "train_demo": (x_train_d, y_train_d, id_train_d), "demo_validation": (x_a, y_a, id_a),
        "outside_validation": (x_c, y_c, id_c), "rollout_train": (x_rt, y_rt, id_rt),
        "rollout_validation": (x_rb, y_rb, id_rb),
    }


def _attempt_counts(y, ids):
    labels = {}
    for yy, ii in zip(y, ids, strict=True):
        labels[int(ii)] = bool(yy > 0.5)
    return {"positive_attempts": int(sum(labels.values())),
            "negative_attempts": int(len(labels) - sum(labels.values())), "rows": int(len(y))}


def _auc(y, scores):
    y = np.asarray(y, dtype=np.bool_)
    if not np.any(y) or np.all(y):
        return None
    from scipy.stats import rankdata
    ranks = rankdata(np.asarray(scores, dtype=np.float64), method="average")
    n_pos = int(np.count_nonzero(y)); n_neg = len(y) - n_pos
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _failure_threshold(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float32)
    failures = scores[labels <= 0.5]
    return float(np.quantile(failures, 0.9, method="higher")) if len(failures) else None


def _predict(params, x, mean, std, apply_fn):
    x = np.asarray(x, dtype=np.float32)
    out = []
    for lo in range(0, len(x), 4096):
        batch = x[lo:lo + 4096].copy()
        batch[:, :23] = (batch[:, :23] - mean) / std
        logits = np.asarray(apply_fn(params, batch), dtype=np.float32).reshape(-1)
        out.append(1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0))))
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def verifier(variant: str) -> int:
    import jax
    import jax.numpy as jnp
    import optax
    from flax import linen as nn

    data = _datasets()
    x_demo, y_demo, id_demo = data["train_demo"]
    if variant == "v1":
        x_train, y_train, ids_train = x_demo, y_demo, id_demo
    else:
        x_roll, y_roll, id_roll = data["rollout_train"]
        offset = int(id_demo.max() + 1) if len(id_demo) else 0
        x_train = np.concatenate((x_demo, x_roll))
        y_train = np.concatenate((y_demo, y_roll))
        ids_train = np.concatenate((id_demo, id_roll + offset))
    if len(x_train) == 0 or len(np.unique(y_train)) != 2:
        raise ValueError(f"{variant}: training rows must include both successful and failed attempts")
    mean = x_train[:, :23].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x_train[:, :23].std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    x_train_std = x_train.copy()
    x_train_std[:, :23] = (x_train_std[:, :23] - mean) / std
    class_count = np.bincount(y_train.astype(np.int32), minlength=2).astype(np.float32)
    row_weights = (len(y_train) / (2.0 * class_count))[y_train.astype(np.int32)]

    class Model(nn.Module):
        @nn.compact
        def __call__(self, x):
            for _ in range(3):
                x = nn.Dense(256)(x)
                x = nn.LayerNorm()(x)
                x = nn.gelu(x)
            return nn.Dense(1)(x)[..., 0]

    model = Model()
    key = jax.random.PRNGKey(0)
    params = model.init(key, jnp.zeros((1, 58), dtype=jnp.float32))["params"]
    apply_fn = lambda p, x: model.apply({"params": p}, x)
    optimizer = optax.adam(1e-3)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(p, state, xb, yb, wb):
        def loss_fn(pp):
            logits = apply_fn(pp, xb)
            loss = optax.sigmoid_binary_cross_entropy(logits, yb)
            return jnp.mean(loss * wb)
        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), state, loss

    sample_rng = np.random.default_rng(0)
    checkpoints = {}
    start = time.monotonic()
    for step in range(1, 20_001):
        idx = sample_rng.integers(0, len(x_train_std), size=256, dtype=np.int64)
        p, opt_state, loss = train_step(
            params, opt_state, jnp.asarray(x_train_std[idx]), jnp.asarray(y_train[idx]),
            jnp.asarray(row_weights[idx]),
        )
        params = p
        if step in (5_000, 10_000, 15_000, 20_000):
            jax.block_until_ready(loss)
            checkpoints[step] = jax.tree_util.tree_map(lambda x: np.asarray(x), params)
            print(f"{variant} step={step} loss={float(loss):.8f}", flush=True)

    eval_sets = {
        "a_subset_demo_heldout": data["demo_validation"],
        "b_rollout_heldout": data["rollout_validation"],
        "c_outside_okay_better": data["outside_validation"],
    }
    rows = {}
    scores_by_set = {}
    for set_name, (x, y, ids) in eval_sets.items():
        rows[set_name] = _attempt_counts(y, ids)
        scores_by_set[set_name] = {step: _predict(cp, x, mean, std, apply_fn) for step, cp in checkpoints.items()}
    final_step = 20_000
    tau = _failure_threshold(scores_by_set["a_subset_demo_heldout"][final_step],
                             data["demo_validation"][1])
    tau_b = _failure_threshold(scores_by_set["b_rollout_heldout"][final_step],
                               data["rollout_validation"][1])
    metrics = {}
    for set_name, (x, y, ids) in eval_sets.items():
        score = scores_by_set[set_name][final_step]
        thresholds = {}
        for threshold_name, threshold in (("tau", tau), ("tau_b", tau_b)):
            thresholds[threshold_name] = {
                "value": threshold,
                "success_pass_rate": float(np.mean(score[y > 0.5] > threshold))
                    if threshold is not None and np.any(y > 0.5) else None,
                "failure_pass_rate": float(np.mean(score[y <= 0.5] > threshold))
                    if threshold is not None and np.any(y <= 0.5) else None,
            }
        metrics[set_name] = {
            **rows[set_name], "auc_by_step": {str(step): _auc(y, scores_by_set[set_name][step])
                                               for step in checkpoints},
            "thresholds": thresholds,
        }
    cp_file = OUT / "verifier" / f"{variant}.pkl"
    cp_file.parent.mkdir(parents=True, exist_ok=True)
    with cp_file.open("wb") as f:
        pickle.dump({"variant": variant, "params": checkpoints[final_step], "mean": mean, "std": std,
                     "steps": [5000, 10000, 15000, 20000], "tau": tau, "tau_b": tau_b,
                     "model": "3x Dense(256)+LayerNorm+GELU, Dense(1)",
                     "input": "23 standardized observation values + 5x7 action values"}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    heldout_keys = set(json.loads((OUT / "e1.json").read_text())["rollout_split"]["validation"])
    candidate_results = _candidate_scores(checkpoints[final_step], mean, std, apply_fn,
                                          {"tau": tau, "tau_b": tau_b}, heldout_keys)
    result = {"schema_version": "robomimic_v211a_verifier_v1", "variant": variant,
              "training_rows": _attempt_counts(y_train, ids_train),
              "training_step_count": 20_000, "batch_size": 256, "learning_rate": 1e-3,
              "seed": 0, "balance_weights": [float(x) for x in class_count],
              "standardization_mean": mean.tolist(), "standardization_std": std.tolist(),
              "wall_seconds": time.monotonic() - start, "tau": tau, "tau_b": tau_b,
              "validation": metrics,
              "candidate_score_confirmation": candidate_results, "checkpoint": str(cp_file.relative_to(ROOT)),
              "candidate_note": "r > tau candidate pass is a model prediction; it is not verified by actual outcome."}
    _write(OUT / "verifier" / f"{variant}.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


def _candidate_scores(params, mean, std, apply_fn, thresholds, heldout_keys):
    output = {}
    for step in CHECKPOINTS:
        path = OUT / "candidate_states" / f"step_{step}.npz"
        with np.load(path, allow_pickle=False) as z:
            obs, cand, success, episode_key = z["observations"], z["candidates"], z["success"], z["episode_key"]
        keep = np.asarray([str(k) in heldout_keys for k in episode_key], dtype=bool)
        all_thresholds = {}
        for threshold_name, tau in thresholds.items():
            rows_by_label = {}
            for label, val in (("successful_attempt_states", True), ("failed_attempt_states", False)):
                ids = np.flatnonzero(keep & (success == val))
                pass_any, pass_fraction = [], []
                for idx in ids:
                    x = np.concatenate((np.repeat(obs[idx][None, :], 32, axis=0),
                                        cand[idx].reshape(32, 35)), axis=1)
                    scores = _predict(params, x, mean, std, apply_fn)
                    passing = scores > tau if tau is not None else np.zeros(32, dtype=bool)
                    pass_any.append(bool(np.any(passing)))
                    pass_fraction.append(float(np.mean(passing)))
                rows_by_label[label] = {"decision_states": len(ids),
                    "states_with_one_or_more_r_gt_threshold_fraction": _mean(pass_any),
                    "passing_candidates_fraction_mean": _mean(pass_fraction)}
            all_thresholds[threshold_name] = {"value": tau, "groups": rows_by_label}
        output[str(step)] = all_thresholds
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("gate0")
    sub.add_parser("e1")
    p = sub.add_parser("diagnose-demo"); p.add_argument("--demo", required=True)
    gate = sub.add_parser("g1-rollout")
    for name in ("e2", "e3"):
        p = sub.add_parser(name); p.add_argument("--checkpoint-step", type=int, choices=CHECKPOINTS, required=True)
    p = sub.add_parser("verifier"); p.add_argument("--variant", choices=("v1", "v2"), required=True)
    p = sub.add_parser("summarize-partial"); p.add_argument("--checkpoint-step", type=int, choices=CHECKPOINTS, required=True)
    p = sub.add_parser("reclassify-existing"); p.add_argument("--checkpoint-step", type=int, choices=CHECKPOINTS, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "gate0": return gate0()
    if args.stage == "e1": return e1()
    if args.stage == "diagnose-demo": return diagnose_demo(args.demo)
    if args.stage == "g1-rollout": return g1_rollout_gate()
    if args.stage == "summarize-partial": return summarize_partial(args.checkpoint_step)
    if args.stage == "reclassify-existing": return reclassify_existing(args.checkpoint_step)
    if args.stage == "e2": return e2(args.checkpoint_step)
    if args.stage == "e3": return e3(args.checkpoint_step)
    if args.stage == "verifier": return verifier(args.variant)
    raise AssertionError(args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
