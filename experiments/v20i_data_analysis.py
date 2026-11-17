#!/usr/bin/env python3
"""D-a--D-d descriptive analysis of robomimic MH stitching opportunities."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from experiments.v19_memory import RSSWatch
from experiments.v20g_diagnostics import _load_validated_data, _json_safe
from graphcritic.bridges.robomimic_events import (
    CLOSE_DELTA, WINDOW, object_world_pose, quaternion_angle, quaternion_yaw,
)

SKILLS = ("better", "okay", "worse")
SKILL_IDS = {name: i for i, name in enumerate(SKILLS)}
PHASES = ("approach", "grasp", "transport", "insertion")
RECOVERY_TYPES = ("regrasp", "slip", "drop", "insertion_retry")
LAMBDA = 10.5
TAU_CAP = 80.0
GRIPPER_CLOSED_OPENING_MAX = 0.06
H5_ROOT = Path.home() / ".robomimic"


def _out(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20i"


def _quantiles(values) -> list[float] | None:
    a = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    return [float(x) for x in np.quantile(a, [0.1, 0.5, 0.9])] if len(a) else None


def _opening(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs[:, 7] - obs[:, 8], dtype=np.float64)


def _closing_starts(opening: np.ndarray, valid_start: int) -> list[int]:
    falling = np.diff(opening) < -CLOSE_DELTA
    starts = np.flatnonzero(falling & ~np.r_[False, falling[:-1]]) + 1
    return [int(x) for x in starts if int(x) >= valid_start]


def _rotation_span(q: np.ndarray) -> float:
    if len(q) < 2:
        return 0.0
    return float(np.max(quaternion_angle(np.broadcast_to(q[0], q.shape), q)))


def _first_success(data, lo: int, hi: int) -> int | None:
    hits = np.flatnonzero(data.rewards[lo:hi] > 0.0)
    return int(hits[0]) if len(hits) else None


def _phase_at(frame: int, b: dict) -> str:
    close, lift, insertion, success = (b.get(x) for x in ("close", "lift", "insertion", "success"))
    if close is None or frame < close:
        return "approach"
    if lift is None or frame < lift:
        return "grasp"
    if insertion is None or frame < insertion:
        return "transport"
    if success is None or frame <= success:
        return "insertion"
    return "post_success"


def _local_minima(values: np.ndarray) -> list[int]:
    if len(values) < 3:
        return []
    return [i for i in range(1, len(values) - 1) if values[i] <= values[i - 1] and values[i] < values[i + 1]]


def _event_extract(obs: np.ndarray, success: int | None, task: str, target_xy: np.ndarray,
                   valid_start: int) -> dict:
    pose = object_world_pose(obs)
    xyz, quat = pose[:, :3], pose[:, 3:7]
    opening = _opening(obs)
    n = len(obs)
    limit = min(success if success is not None else n - 1, n - 1)
    close_starts = _closing_starts(opening, valid_start)
    close = close_starts[0] if close_starts else None
    preclose_end = close if close is not None else min(valid_start + 20, n)
    rest_segment = xyz[valid_start:max(valid_start + 1, preclose_end), 2]
    if not len(rest_segment):
        rest_segment = xyz[valid_start:min(n, valid_start + 5), 2]
    rest_z = float(np.median(rest_segment)) if len(rest_segment) else float(xyz[0, 2])
    closed = opening <= GRIPPER_CLOSED_OPENING_MAX
    lift = None
    if close is not None:
        hits = np.flatnonzero(closed[max(valid_start, close):limit + 1] &
                              (xyz[max(valid_start, close):limit + 1, 2] >= rest_z + 0.01))
        if len(hits):
            lift = int(max(valid_start, close) + hits[0])
    dist_goal = np.linalg.norm(xyz[:, :2] - target_xy[None, :], axis=1)
    insertion = None
    if lift is not None:
        hits = np.flatnonzero(dist_goal[lift:limit + 1] < 0.05)
        if len(hits):
            insertion = int(lift + hits[0])

    event_rows: list[dict] = []
    phase_boundaries = {"close": close, "lift": lift, "insertion": insertion, "success": success}
    if lift is not None:
        end = limit
        # Regrasp: after a low opening, a >=2 cm reopening followed by a new closing onset.
        cursor = lift
        while cursor < end:
            low = np.flatnonzero(opening[cursor:end + 1] <= GRIPPER_CLOSED_OPENING_MAX)
            if not len(low):
                break
            lo = cursor + int(low[0])
            reopen = np.flatnonzero(opening[lo:end + 1] >= opening[lo] + 0.02)
            if not len(reopen):
                break
            re = lo + int(reopen[0])
            later = [x for x in close_starts if x > re]
            if not later:
                break
            cl = later[0]
            event_rows.append({"type": "regrasp", "frame": int(re), "phase": _phase_at(re, phase_boundaries),
                               "recovery_frames": int(max(0, cl - re))})
            cursor = cl + 1

        # Slip: group overlapping qualifying 5-transition windows into one event.
        slip_hits = []
        rel_pos = obs[:, 9:12]
        rel_quat = obs[:, 12:16]
        for endpoint in range(lift + WINDOW, end + 1):
            if not np.all(closed[endpoint - WINDOW:end + 1]):
                continue
            dp = float(np.linalg.norm(rel_pos[endpoint] - rel_pos[endpoint - WINDOW]))
            da = float(quaternion_angle(rel_quat[endpoint], rel_quat[endpoint - WINDOW]))
            if dp > 0.01 or da > math.radians(10.0):
                slip_hits.append((endpoint - WINDOW, endpoint, dp, da))
        grouped = []
        for hit in slip_hits:
            if grouped and hit[0] <= grouped[-1][1]:
                prev = grouped[-1]
                grouped[-1] = (prev[0], max(prev[1], hit[1]), max(prev[2], hit[2]), max(prev[3], hit[3]))
            else:
                grouped.append(hit)
        for a, b, dp, da in grouped:
            recovered = None
            for endpoint in range(b + WINDOW, end + 1):
                if (np.all(closed[endpoint - WINDOW:end + 1]) and
                    np.linalg.norm(rel_pos[endpoint] - rel_pos[endpoint - WINDOW]) <= 0.01 and
                    float(quaternion_angle(rel_quat[endpoint], rel_quat[endpoint - WINDOW])) <= math.radians(10.0)):
                    recovered = endpoint
                    break
            event_rows.append({"type": "slip", "frame": int(a), "phase": _phase_at(a, phase_boundaries),
                               "recovery_frames": int(recovered - a) if recovered is not None else None,
                               "relative_position_change_m": float(dp), "relative_rotation_change_rad": float(da)})

        # A drop is a downward crossing back to within 5 mm of the table/stack rest height.
        drop_level = rest_z + 0.005
        dropped = np.flatnonzero((xyz[lift + 1:end + 1, 2] <= drop_level) &
                                 (xyz[lift:end, 2] > drop_level)) + lift + 1
        for frame in dropped:
            next_lift = np.flatnonzero(closed[frame:end + 1] & (xyz[frame:end + 1, 2] >= rest_z + 0.01))
            recovered = int(frame + next_lift[0]) if len(next_lift) else None
            event_rows.append({"type": "drop", "frame": int(frame), "phase": _phase_at(int(frame), phase_boundaries),
                               "recovery_frames": int(recovered - frame) if recovered is not None else None})

        if insertion is not None and insertion < limit:
            segment = dist_goal[insertion:limit + 1]
            minima = _local_minima(segment)
            retries = []
            last_retry = -1
            for left in minima:
                if left <= last_retry:
                    continue
                rises = np.flatnonzero(segment[left + 1:] > float(segment[left]) + 0.02)
                if not len(rises):
                    continue
                rise_frame = left + 1 + int(rises[0])
                later_minima = [m for m in minima if m > rise_frame]
                recovery_end = insertion + later_minima[0] if later_minima else None
                retry_frame = insertion + rise_frame
                retries.append((retry_frame, recovery_end))
                last_retry = rise_frame
            for frame, recovery_end in retries:
                event_rows.append({"type": "insertion_retry", "frame": int(frame), "phase": "insertion",
                                   "recovery_frames": int(recovery_end - frame) if recovery_end is not None else None})
    return {
        "boundaries": phase_boundaries,
        "rest_z_m": rest_z,
        "target_distance_m": dist_goal.tolist(),
        "events": sorted(event_rows, key=lambda x: (x["frame"], x["type"])),
        "lifted": lift is not None,
        "success": success is not None,
    }


def _duration_summaries(demos: list[dict]) -> dict:
    result = {}
    for skill in SKILLS:
        rows = [d for d in demos if d["skill"] == skill]
        phases = {phase: [d["phase_durations"].get(phase) for d in rows] for phase in PHASES}
        result[skill] = {
            "demo_count": len(rows),
            "phase_length_p10_p50_p90_frames": {p: _quantiles(v) for p, v in phases.items()},
            "boundary_missing_demo_count": {
                name: sum(d["boundaries"].get(key) is None for d in rows)
                for name, key in (("close", "close"), ("lift", "lift"), ("within_5cm", "insertion"), ("success", "success"))
            },
        }
    # Covariance decomposition: Var(T)=sum_i Cov(D_i,T), which includes phase covariance.
    for skill in [*SKILLS, "all"]:
        rows = [d for d in demos if skill == "all" or d["skill"] == skill]
        complete = [d for d in rows if all(d["phase_durations"].get(p) is not None for p in PHASES)]
        if len(complete) < 2:
            result.setdefault(skill, {})["variance_share_covariance"] = None
            continue
        matrix = np.asarray([[d["phase_durations"][p] for p in PHASES] for d in complete], dtype=np.float64)
        total = np.sum(matrix, axis=1)
        variance = float(np.var(total, ddof=1))
        shares = {}
        for i, phase in enumerate(PHASES):
            shares[phase] = float(np.cov(matrix[:, i], total, ddof=1)[0, 1] / variance) if variance > 0 else None
        result.setdefault(skill, {})["variance_share_covariance"] = shares
        result[skill]["complete_phase_demo_count"] = len(complete)
    # The requested worse-minus-better location of duration differences.
    result["worse_minus_better_p50_frames"] = {
        p: (result["worse"]["phase_length_p10_p50_p90_frames"][p][1] -
            result["better"]["phase_length_p10_p50_p90_frames"][p][1]
            if result["worse"]["phase_length_p10_p50_p90_frames"][p] and
            result["better"]["phase_length_p10_p50_p90_frames"][p] else None)
        for p in PHASES
    }
    return result


def _grasp_groups(demos: list[dict], task: str) -> list[dict]:
    eligible = [d for d in demos if d["boundaries"].get("lift") is not None]
    bins: dict[tuple[int, ...], list[dict]] = {}
    for d in eligible:
        rel = np.asarray(d["lift_rel_pos"], dtype=np.float64)
        key = tuple(np.floor(rel / 0.01).astype(int).tolist())
        if task == "square":
            yaw = quaternion_yaw(np.asarray(d["lift_rel_quat"], dtype=np.float64)) % (2 * math.pi)
            key += (int(np.rint(yaw / math.radians(15))) % 24,)
        bins.setdefault(key, []).append(d)
    kept: dict[str, list[dict]] = {str(k): v for k, v in bins.items() if len(v) >= 5}
    other = [d for v in bins.values() if len(v) < 5 for d in v]
    if other:
        kept["other"] = other
    result = []
    for key, rows in kept.items():
        result.append({
            "grasp_mode": key,
            "demo_count": len(rows),
            "skill_counts": {s: sum(d["skill"] == s for d in rows) for s in SKILLS},
            "remaining_frames_p50": float(np.median([d["remaining_after_lift"] for d in rows])),
            "recovery_event_demo_fraction": float(np.mean([d["recovery_event_count"] > 0 for d in rows])),
            "insertion_retry_demo_fraction": float(np.mean([d["event_counts"]["insertion_retry"] > 0 for d in rows])),
        })
    result.sort(key=lambda x: (-x["demo_count"], str(x["grasp_mode"])))
    return result


def _quat_yaw_diff(a: np.ndarray, b: np.ndarray) -> float:
    return abs((quaternion_yaw(a) - quaternion_yaw(b) + math.pi) % (2 * math.pi) - math.pi)


def _tau_vector(src: np.ndarray, dst: np.ndarray, rates: dict) -> np.ndarray:
    pos = np.linalg.norm(dst[:, :3] - src[None, :3], axis=1) / rates["v_ref_m_per_frame_p75"]
    rot = quaternion_angle(np.broadcast_to(src[3:7], (len(dst), 4)), dst[:, 3:7]) / rates["omega_ref_rad_per_frame_p75"]
    g0 = src[7] - src[8]
    g1 = dst[:, 7] - dst[:, 8]
    grip = np.abs(g1 - g0) / rates["g_ref_opening_per_frame_p75"]
    return np.maximum.reduce((pos, rot, grip))


def _stitch_analysis(data, demos: list[dict], rates: dict, task: str) -> dict:
    nodes = []
    for d in demos:
        demo_id = d["demo_id"]
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = data.observations[lo:hi]
        pose = object_world_pose(obs)
        b = d["boundaries"]
        for frame in range(WINDOW, len(obs), WINDOW):
            phase = _phase_at(frame, b)
            if phase not in {"approach", "transport", "insertion"}:
                continue
            if b.get("success") is not None and frame > b["success"]:
                continue
            lo_w = frame - WINDOW
            if task == "square" and frame <= 5:
                continue
            stationary = False
            if phase == "approach":
                pp = pose[lo_w:frame + 1, :3]
                qq = pose[lo_w:frame + 1, 3:7]
                stationary = (float(np.max(np.linalg.norm(pp - pp[0], axis=1))) < 0.003 and
                              _rotation_span(qq) < math.radians(3.0))
                if not stationary:
                    continue
            relp = obs[frame, 9:12].astype(np.float64)
            relq = obs[frame, 12:16].astype(np.float64)
            target_rel = np.r_[pose[frame, :2] - d["target_xy"], pose[frame, 2] - d["target_z"]]
            nodes.append({
                "demo_id": demo_id, "skill": d["skill"], "frame": frame,
                "row": lo + frame, "phase": phase, "pose": pose[frame].astype(np.float64),
                "robot": obs[frame, :9].astype(np.float64), "relp": relp, "relq": relq,
                "target_rel": target_rel, "own": float(max(0, (d["boundaries"].get("success")
                                        if d["boundaries"].get("success") is not None else len(obs) - 1) - frame)),
            })

    by_phase = {p: [n for n in nodes if n["phase"] == p] for p in ("approach", "transport", "insertion")}
    stats = {s: {p: {"nodes": 0, "matched": 0, "faster": 0, "reductions": [],
                     "self_future_recovery_nodes": 0, "recovery_avoided": 0} for p in by_phase}
             for s in SKILLS}
    # Precompute other-demo candidates through low-dimensional spatial indexes.
    phase_trees = {}
    approach_cells: dict[tuple[int, ...], list[dict]] = {}
    if by_phase["approach"]:
        for node in by_phase["approach"]:
            xy = tuple(np.rint(node["pose"][:2] / 0.02).astype(int).tolist())
            key = xy if task == "can" else xy + (int(np.rint((quaternion_yaw(node["pose"][3:7]) % (2 * math.pi)) / math.radians(15))) % 24,)
            approach_cells.setdefault(key, []).append(node)
    for phase, rows in by_phase.items():
        if phase == "transport" and rows:
            phase_trees[phase] = cKDTree(np.stack([n["relp"] for n in rows]))
        elif phase == "insertion" and rows:
            phase_trees[phase] = cKDTree(np.stack([n["target_rel"] for n in rows]))
    for number, x in enumerate(nodes):
        rec = stats[x["skill"]][x["phase"]]
        rec["nodes"] += 1
        pool = by_phase[x["phase"]]
        if x["phase"] == "approach":
            # Current object-cell rule: 2 cm world XY bins and Square yaw bins.
            xy = tuple(np.rint(x["pose"][:2] / 0.02).astype(int).tolist())
            key = xy if task == "can" else xy + (int(np.rint((quaternion_yaw(x["pose"][3:7]) % (2 * math.pi)) / math.radians(15))) % 24,)
            candidates = [y for y in approach_cells.get(key, ()) if y["demo_id"] != x["demo_id"]]
        elif x["phase"] == "transport":
            ids = phase_trees[x["phase"]].query_ball_point(x["relp"], 0.01)
            candidates = [pool[i] for i in ids if pool[i]["demo_id"] != x["demo_id"] and
                          quaternion_angle(pool[i]["relq"], x["relq"]) <= math.radians(10.0)]
            if candidates:
                candidates = sorted(candidates, key=lambda y: np.linalg.norm(y["robot"][:3] - x["robot"][:3]))[:64]
        else:
            ids = phase_trees[x["phase"]].query_ball_point(x["target_rel"], 0.005)
            candidates = [pool[i] for i in ids if pool[i]["demo_id"] != x["demo_id"] and
                          (task == "can" or _quat_yaw_diff(pool[i]["pose"][3:7], x["pose"][3:7]) <= math.radians(5.0))]
        if not candidates:
            continue
        rec["matched"] += 1
        src = x["robot"]
        dst = np.stack([y["robot"] for y in candidates])
        tau = _tau_vector(src, dst, rates)
        costs = tau + LAMBDA + np.asarray([y["own"] for y in candidates])
        eligible = tau <= TAU_CAP
        if not np.any(eligible):
            continue
        idx = np.flatnonzero(eligible)[int(np.argmin(costs[eligible]))]
        y = candidates[int(idx)]
        reduction = x["own"] - float(costs[idx])
        if reduction > 0:
            rec["faster"] += 1
            rec["reductions"].append(float(reduction))
        lo, hi = map(int, data.demo_offsets[x["demo_id"]:x["demo_id"] + 2])
        future_events = [e for e in demos[x["demo_id"]]["events"] if e["frame"] >= x["frame"]]
        if future_events:
            rec["self_future_recovery_nodes"] += 1
            faster_event_free = False
            for candidate_idx in np.flatnonzero(eligible & (costs < x["own"])):
                alt = candidates[int(candidate_idx)]
                alt_events = [e for e in demos[alt["demo_id"]]["events"] if e["frame"] >= alt["frame"]]
                if not alt_events:
                    faster_event_free = True
                    break
            if faster_event_free:
                rec["recovery_avoided"] += 1
    result = {}
    for skill in SKILLS:
        result[skill] = {}
        for phase, rec in stats[skill].items():
            result[skill][phase] = {
                "eligible_nodes": rec["nodes"],
                "matched_other_demo_node_fraction": rec["matched"] / rec["nodes"] if rec["nodes"] else None,
                "faster_alternative_node_fraction": rec["faster"] / rec["nodes"] if rec["nodes"] else None,
                "faster_cost_reduction_frames_p50_p90": _quantiles(rec["reductions"])[1:] if rec["reductions"] else None,
                "self_future_recovery_nodes": rec["self_future_recovery_nodes"],
                "recovery_avoided_fraction": (rec["recovery_avoided"] / rec["self_future_recovery_nodes"]
                                              if rec["self_future_recovery_nodes"] else None),
            }
    result["candidate_limits"] = {
        "transport": "match relative position <=1 cm and relative orientation <=10 degrees; nearest 64 matched nodes by EEF XYZ",
        "approach": "all other-demo stationary nodes in the same 2 cm XY / Square 15-degree yaw cell",
        "insertion": "all other-demo nodes within 5 mm target-relative XYZ / Square yaw <=5 degrees",
    }
    return result


def analyze(task: str, watch: RSSWatch) -> dict:
    data = _load_validated_data(task)
    valid_start = 6 if task == "square" else 1
    pose_all = object_world_pose(data.observations)
    success_rows = []
    per_demo_raw = []
    for demo_id in range(len(data.demo_names)):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
        success = _first_success(data, lo, hi)
        if success is not None and success >= valid_start:
            success_rows.append(object_world_pose(obs)[success, :2])
        per_demo_raw.append((demo_id, lo, hi, obs, success))
    if not success_rows:
        raise RuntimeError("dataset contains no first-success frames for target center")
    target_xy = np.median(np.stack(success_rows), axis=0)
    target_z = float(np.median([pose_all[int(data.demo_offsets[d]) + _first_success(data, int(data.demo_offsets[d]), int(data.demo_offsets[d + 1])) , 2]
                                for d in range(len(data.demo_names))
                                if _first_success(data, int(data.demo_offsets[d]), int(data.demo_offsets[d + 1])) is not None]))
    demos = []
    for demo_id, lo, hi, obs, success in per_demo_raw:
        skill = SKILLS[int(data.demo_skill[demo_id])]
        ev = _event_extract(obs, success, task, target_xy, valid_start)
        b = ev["boundaries"]
        close, lift, insertion = b["close"], b["lift"], b["insertion"]
        phase_durations = {
            "approach": max(0, close - valid_start) if close is not None else None,
            "grasp": max(0, lift - close) if lift is not None and close is not None else None,
            "transport": max(0, insertion - lift) if insertion is not None and lift is not None else None,
            "insertion": max(0, success - insertion) if success is not None and insertion is not None else None,
        }
        counts = {k: sum(e["type"] == k for e in ev["events"]) for k in RECOVERY_TYPES}
        event_phase = {k: {p: sum(e["type"] == k and e["phase"] == p for e in ev["events"])
                           for p in PHASES} for k in RECOVERY_TYPES}
        lift_idx = b["lift"]
        demos.append({
            "demo_id": demo_id, "demo_name": data.demo_names[demo_id], "skill": skill,
            "length": int(len(obs)), "success_frame": success, "target_xy": target_xy.tolist(),
            "target_z": target_z, "valid_start_frame": valid_start, "boundaries": b,
            "phase_durations": phase_durations, "event_counts": counts,
            "recovery_event_count": int(sum(counts.values())), "event_phase_counts": event_phase,
            "events": ev["events"], "rest_z_m": ev["rest_z_m"],
            "remaining_after_lift": int((success if success is not None else len(obs) - 1) - lift_idx) if lift_idx is not None else None,
            "lift_rel_pos": obs[lift_idx, 9:12].tolist() if lift_idx is not None else None,
            "lift_rel_quat": obs[lift_idx, 12:16].tolist() if lift_idx is not None else None,
        })
    # Data-dependent rate reference is reused from the exact v2.0g V2 graph build.
    rate_path = (ROOT / "outputs/robomimic" / f"{task}_mh" / "v20g" / "graphs/v2/d1.json")
    if task == "can":
        rate_path = ROOT / "outputs/robomimic/can_mh/v20f/graphs/v2/d1.json"
    d1 = json.loads(rate_path.read_text(encoding="utf-8"))
    rates = d1["d1"].get("v2_reference_rates") or d1.get("rates")
    if not rates:
        raise RuntimeError(f"could not load v2.0g V2 rates from {rate_path}")

    durations = _duration_summaries(demos)
    event_summary = {"by_skill": {}, "type_phase_skill_counts": {}, "recovery_frames_p10_p50_p90": {}}
    lengths, counts = [], []
    for skill in SKILLS:
        rows = [d for d in demos if d["skill"] == skill]
        event_summary["by_skill"][skill] = {
            "demo_count": len(rows),
            "event_count_per_demo_p10_p50_p90": _quantiles([d["recovery_event_count"] for d in rows]),
            "demos_with_each_event": {k: sum(d["event_counts"][k] > 0 for d in rows) for k in RECOVERY_TYPES},
            "event_counts_by_type": {k: sum(d["event_counts"][k] for d in rows) for k in RECOVERY_TYPES},
        }
        for d in rows:
            lengths.append(d["length"])
            counts.append(d["recovery_event_count"])
    for typ in RECOVERY_TYPES:
        event_summary["type_phase_skill_counts"][typ] = {
            s: {p: sum(d["event_phase_counts"][typ][p] for d in demos if d["skill"] == s) for p in PHASES}
            for s in SKILLS
        }
        event_summary["recovery_frames_p10_p50_p90"][typ] = {
            s: _quantiles([e["recovery_frames"] for d in demos if d["skill"] == s
                           for e in d["events"] if e["type"] == typ]) for s in SKILLS
        }
    rho = float(spearmanr(lengths, counts).statistic) if len(set(counts)) > 1 else None
    event_summary["spearman_event_count_vs_demo_length"] = rho
    event_summary["spearman_by_skill"] = {
        skill: (float(spearmanr([d["length"] for d in demos if d["skill"] == skill],
                                [d["recovery_event_count"] for d in demos if d["skill"] == skill]).statistic)
                if len({d["recovery_event_count"] for d in demos if d["skill"] == skill}) > 1 else None)
        for skill in SKILLS
    }

    groups = _grasp_groups(demos, task)
    stitching = _stitch_analysis(data, demos, rates, task)
    result = {
        "schema_version": "robomimic_v20i_data_analysis_v1",
        "task": task, "dataset_id": data.dataset_id, "dataset_path": str(data.path),
        "demo_count": len(demos), "row_count": int(len(data.observations)),
        "valid_start_frame": valid_start,
        "thresholds": {
            "closed_opening_max": GRIPPER_CLOSED_OPENING_MAX, "lift_above_rest_m": 0.01,
            "drop_within_rest_m": 0.005, "close_delta": CLOSE_DELTA,
            "slip_relative_position_m": 0.01, "slip_relative_rotation_deg": 10,
            "goal_xy_threshold_m": 0.05, "retry_goal_distance_reincrease_m": 0.02,
            "stitch_lambda_frames": LAMBDA, "tau_cap_frames": TAU_CAP,
        },
        "target_reference": {"definition": "median XY and median Z of first-success object world positions",
                             "center_xyz": [float(target_xy[0]), float(target_xy[1]), target_z],
                             "success_demo_count": len(success_rows)},
        "physical_time_v2_rates": rates,
        "phase_duration_summary": durations,
        "recovery_summary": event_summary,
        "grasp_modes": groups,
        "stitching_opportunities": stitching,
        "per_demo": [{k: v for k, v in d.items() if k not in {"target_xy", "target_z", "lift_rel_pos", "lift_rel_quat", "events"}}
                     for d in demos],
        "per_demo_events": [{"demo_id": d["demo_id"], "events": d["events"]} for d in demos],
    }
    target = _out(task)
    target.mkdir(parents=True, exist_ok=True)
    path = target / "data_analysis.json"
    path.write_text(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    watch.set_counts(state_count=len(nodes) if 'nodes' in locals() else len(data.observations), queue_size=0)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("square", "can"))
    parser.add_argument("--memory-cap-bytes", type=int, default=int(os.environ.get("V20I_MEMORY_CAP_BYTES", "0")))
    parser.add_argument("--abort-json", type=Path,
                        default=Path(os.environ.get("V20I_ABORT_JSON", "outputs/robomimic/v20i_memory_abort.json")))
    args = parser.parse_args()
    out = _out(args.task)
    with RSSWatch(f"v20i-data-{args.task}", args.memory_cap_bytes, args.abort_json) as watch:
        result = analyze(args.task, watch)
        print(json.dumps({"task": args.task, "phase_duration_summary": result["phase_duration_summary"],
                          "recovery_summary": result["recovery_summary"],
                          "stitching_opportunities": result["stitching_opportunities"]}, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
