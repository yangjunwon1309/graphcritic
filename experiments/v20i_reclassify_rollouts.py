#!/usr/bin/env python3
"""Recompute v2.0i D-e phase/failure labels from saved per-episode NPZ files."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from graphcritic.bridges.robomimic_events import CLOSE_DELTA, object_world_pose

ROOT = Path(__file__).resolve().parents[1]
CLOSED_OPENING_MAX = 0.06


def classify(observations: np.ndarray, success: bool, target_xyz: np.ndarray) -> tuple[str, dict, list[str]]:
    obs = np.asarray(observations, dtype=np.float64)
    xyz = object_world_pose(obs)[:, :3]
    opening = obs[:, 7] - obs[:, 8]
    close_hits = np.flatnonzero(np.diff(opening) < -CLOSE_DELTA)
    close = int(close_hits[0] + 1) if len(close_hits) else None
    rest_z = float(np.median(xyz[:min(5, len(xyz)), 2]))
    lift = None
    if close is not None:
        hits = np.flatnonzero((opening[close:] <= CLOSED_OPENING_MAX) &
                              (xyz[close:, 2] >= rest_z + 0.01))
        if len(hits):
            lift = close + int(hits[0])
    target_distance = np.linalg.norm(xyz[:, :2] - target_xyz[None, :2], axis=1)
    insertion = None
    if lift is not None:
        hits = np.flatnonzero(target_distance[lift:] < 0.05)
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
    if success:
        failure_type = "success"
    elif lift is None:
        failure_type = "failed_to_grasp"
    elif np.any(xyz[lift:, 2] <= rest_z + 0.005):
        failure_type = "dropped_after_lift"
    elif np.min(target_distance[lift:]) >= 0.05:
        failure_type = "never_within_5cm"
    else:
        failure_type = "insertion_timeout"
    return failure_type, {"close": close, "lift": lift, "insertion": insertion, "rest_z": rest_z}, phases


def update_result(path: Path, target_xyz: np.ndarray) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    rows_by_n = {}
    for n_text, aggregate in result["by_n"].items():
        rows = aggregate["episode_results"]
        pooled_ranges = []
        pooled_disagreements = []
        for row in rows:
            if not row.get("rollout_npz"):
                continue
            with np.load(row["rollout_npz"]) as archive:
                trace = np.concatenate((archive["initial_observation"][None], archive["next_observations"]), axis=0)
                scores = np.asarray(archive["candidate_scores"], dtype=np.float64)
                heads = np.asarray(archive["candidate_q_heads"], dtype=np.float64)
            ranges = np.max(scores, axis=1) - np.min(scores, axis=1)
            chosen = np.argmax(scores, axis=1)
            decision_ix = np.arange(len(chosen))
            disagreements = np.abs(heads[decision_ix, 0, chosen] - heads[decision_ix, 1, chosen])
            row["qhat_range_mean"] = float(np.mean(ranges))
            row["qhat_range_p50"] = float(np.median(ranges))
            row["ensemble_disagreement_mean"] = float(np.mean(disagreements))
            row["ensemble_disagreement_p50"] = float(np.median(disagreements))
            pooled_ranges.extend(ranges.tolist())
            pooled_disagreements.extend(disagreements.tolist())
            label, boundaries, phases = classify(trace, bool(row["success"]), target_xyz)
            row["failure_type"] = label
            row["phase_boundaries"] = boundaries
            row["phase_trace"] = phases
        if pooled_ranges:
            episode_range_means = [r["qhat_range_mean"] for r in rows]
            episode_disagreement_means = [r["ensemble_disagreement_mean"] for r in rows]
            aggregate["diagnostics_episode_mean_mean"] = float(np.mean(episode_range_means))
            aggregate["diagnostics_episode_mean_p50"] = float(np.median(episode_range_means))
            aggregate["disagreement_episode_mean_mean"] = float(np.mean(episode_disagreement_means))
            aggregate["disagreement_episode_mean_p50"] = float(np.median(episode_disagreement_means))
            aggregate["diagnostics_decision_mean"] = float(np.mean(pooled_ranges))
            aggregate["diagnostics_decision_p50"] = float(np.median(pooled_ranges))
            aggregate["disagreement_decision_mean"] = float(np.mean(pooled_disagreements))
            aggregate["disagreement_decision_p50"] = float(np.median(pooled_disagreements))
        counts = {label: sum(row["failure_type"] == label for row in rows if not row["success"])
                  for label in ("failed_to_grasp", "dropped_after_lift", "never_within_5cm", "insertion_timeout", "other")}
        aggregate["failure_type_counts"] = counts
        rows_by_n[int(n_text)] = rows
    if 1 in rows_by_n and 32 in rows_by_n:
        one = {r["reset_seed"]: r for r in rows_by_n[1]}
        thirty_two = {r["reset_seed"]: r for r in rows_by_n[32]}
        divergence = []
        for seed, low in one.items():
            high = thirty_two.get(seed)
            if high is None or not low["success"] or high["success"]:
                continue
            pa, pb = low.get("phase_trace", []), high.get("phase_trace", [])
            common = min(len(pa), len(pb))
            first = next((i for i in range(common) if pa[i] != pb[i]), None)
            divergence.append({
                "reset_seed": seed, "first_divergence_step": first,
                "N1_phase": pa[first] if first is not None else None,
                "N32_phase": pb[first] if first is not None else None,
                "N1_boundaries": {k: low["phase_boundaries"][k] for k in ("close", "lift", "insertion")},
                "N32_boundaries": {k: high["phase_boundaries"][k] for k in ("close", "lift", "insertion")},
            })
        result["paired_N1_success_N32_failure_first_phase_divergence"] = divergence
    result["failure_type_counts_by_n"] = {n: aggregate["failure_type_counts"] for n, aggregate in result["by_n"].items()}
    result["failure_detector"] = {"closed_opening_max": CLOSED_OPENING_MAX,
                                  "lift_above_rest_m": 0.01, "goal_distance_m": 0.05}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return result


def main() -> None:
    out = ROOT / "outputs/robomimic/square_mh/v20i"
    target = json.loads((out / "data_analysis.json").read_text(encoding="utf-8"))
    center = np.asarray(target["target_reference"]["center_xyz"], dtype=np.float64)
    paths = (out / "eval/graph_step_250000.json", out / "eval/td_step_250000.json")
    for path in paths:
        result = update_result(path, center)
        print(json.dumps({"path": str(path), "failure_type_counts_by_n": result["failure_type_counts_by_n"],
                          "paired_divergences": len(result.get("paired_N1_success_N32_failure_first_phase_divergence", []))},
                         sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
