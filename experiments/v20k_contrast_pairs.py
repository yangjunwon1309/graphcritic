#!/usr/bin/env python3
"""Build and audit Square neighbor-action contrast pairs for v2.0k."""

from __future__ import annotations

import argparse
import hashlib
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

from experiments.v19_memory import RSSWatch
from experiments.v20g_diagnostics import _load_validated_data
from experiments.v20i_data_analysis import _phase_at
from graphcritic.bridges.robomimic_events import object_world_pose, quaternion_angle, quaternion_yaw

TASK = "square"
HORIZON = 5
LAMBDA_C = 2.5
EPSILONS = (0.005, 0.01, 0.02)
PHASES = ("approach", "grasp", "transport", "insertion")
V20G = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1"
V20I = ROOT / "outputs/robomimic/square_mh/v20i/data_analysis.json"
OUT = ROOT / "outputs/robomimic/square_mh/v20k"


def _sha256_array(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    array = np.asarray(values)
    digest.update(array.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode() + b"\0")
    view = memoryview(np.ascontiguousarray(array)).cast("B")
    for start in range(0, len(view), 1024 * 1024):
        digest.update(view[start:start + 1024 * 1024])
    return digest.hexdigest()


def _pair_digest(x_row: np.ndarray, y_row: np.ndarray, target: np.ndarray) -> str:
    digest = hashlib.sha256()
    for arr in (x_row, y_row, target):
        digest.update(bytes.fromhex(_sha256_array(arr)))
    return digest.hexdigest()


def _open(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs[:, 7] - obs[:, 8], dtype=np.float64)


def _angle_degrees(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(quaternion_angle(a, b))


def _insertion_yaw_match(a: np.ndarray, b: np.ndarray) -> bool:
    delta = abs((quaternion_yaw(a) - quaternion_yaw(b) + math.pi) % (2 * math.pi) - math.pi)
    return delta <= math.radians(5.0)


def _load_inputs():
    data = _load_validated_data(TASK)
    with np.load(V20G / "graph_arrays.npz", allow_pickle=False) as graph:
        costs = np.asarray(graph["cost_steps"], dtype=np.float32)
    with np.load(V20G / "targets.npz", allow_pickle=False) as targets:
        valid = np.asarray(targets["valid"], dtype=np.bool_)
        loss_mask = np.asarray(targets["loss_mask"], dtype=np.bool_)
    graph_meta = json.loads((V20G / "targets.json").read_text())
    d1 = json.loads((V20G / "d1.json").read_text())
    analysis = json.loads(V20I.read_text())
    if len(costs) != len(data.observations) or len(valid) != len(costs) or len(loss_mask) != len(costs):
        raise ValueError("v2.0g graph/target arrays are not aligned with the QC dataset")
    if graph_meta["config"]["dataset_id"] != data.dataset_id or analysis["dataset_id"] != data.dataset_id:
        raise ValueError("Square dataset IDs do not agree across v2.0g, v2.0i, and QC rows")
    return data, costs, valid, loss_mask, graph_meta, d1, analysis


def _build_nodes(data, costs, valid, loss_mask, analysis):
    per_demo = analysis["per_demo"]
    if len(per_demo) != len(data.demo_names):
        raise ValueError("v2.0i phase metadata demo count does not match dataset")
    nodes = []
    for demo_id, d in enumerate(per_demo):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = data.observations[lo:hi]
        pose = object_world_pose(obs)
        target = np.asarray(analysis["target_reference"]["center_xyz"], dtype=np.float64)
        bounds = d["boundaries"]
        for frame in range(HORIZON, len(obs) - HORIZON + 1, HORIZON):
            if frame < int(d["valid_start_frame"]):
                continue
            if d.get("success_frame") is not None and frame > int(d["success_frame"]):
                continue
            row = lo + frame
            next_row = row + HORIZON
            if next_row >= hi or not valid[row] or not valid[next_row]:
                continue
            if not np.isfinite(costs[next_row]):
                continue
            phase = _phase_at(frame, bounds)
            if phase not in PHASES:
                continue
            nodes.append({
                "row": row, "next_row": next_row, "demo": demo_id, "frame": frame,
                "phase": phase, "obs": obs[frame], "next_obs": obs[frame + HORIZON],
                "pose": pose[frame], "target_rel": pose[frame, :3] - target,
                "cost_next": float(costs[next_row]),
                "train": bool(loss_mask[row] and loss_mask[next_row]),
                "opening": float(obs[frame, 7] - obs[frame, 8]),
            })
    return nodes


def _candidate_groups(nodes):
    groups: dict[str, dict] = {phase: {} for phase in PHASES}
    for i, node in enumerate(nodes):
        phase = node["phase"]
        if phase == "approach":
            pose = node["pose"]
            xy = tuple(np.rint(pose[:2] / 0.02).astype(np.int32).tolist())
            yaw = int(np.rint((quaternion_yaw(pose[3:7]) % (2 * math.pi)) / math.radians(15.0))) % 24
            key = xy + (yaw,)
            groups[phase].setdefault(key, []).append(i)
        else:
            groups[phase].setdefault("all", []).append(i)
    trees = {}
    for phase in ("grasp", "transport"):
        ids = groups[phase].get("all", [])
        if ids:
            trees[phase] = (np.asarray(ids, dtype=np.int32),
                            cKDTree(np.stack([nodes[i]["obs"][9:12] for i in ids])))
    ids = groups["insertion"].get("all", [])
    if ids:
        trees["insertion"] = (np.asarray(ids, dtype=np.int32),
                               cKDTree(np.stack([nodes[i]["target_rel"] for i in ids])))
    return groups, trees


def _object_candidates(x, nodes, groups, trees):
    phase = x["phase"]
    if phase == "approach":
        pose = x["pose"]
        xy = tuple(np.rint(pose[:2] / 0.02).astype(np.int32).tolist())
        yaw = int(np.rint((quaternion_yaw(pose[3:7]) % (2 * math.pi)) / math.radians(15.0))) % 24
        return groups[phase].get(xy + (yaw,), ())
    if phase in ("grasp", "transport"):
        if phase not in trees:
            return ()
        ids, tree = trees[phase]
        return [int(ids[i]) for i in tree.query_ball_point(x["obs"][9:12], 0.01)]
    if "insertion" not in trees:
        return ()
    ids, tree = trees["insertion"]
    return [int(ids[i]) for i in tree.query_ball_point(x["target_rel"], 0.005)]


def _tau(source: np.ndarray, destination: np.ndarray, rates: dict) -> float:
    dp = float(np.linalg.norm(destination[:3] - source[:3])) / float(rates["v_ref_m_per_frame_p75"])
    dr = float(quaternion_angle(source[3:7], destination[3:7])) / float(rates["omega_ref_rad_per_frame_p75"])
    dg = abs(float(destination[7] - destination[8] - (source[7] - source[8]))) / float(rates["g_ref_opening_per_frame_p75"])
    return min(80.0, max(dp, dr, dg))


def contrast_target(cost_after_y: float, tau_frames: float, *, horizon: int = HORIZON,
                   lambda_c: float = LAMBDA_C) -> float:
    return float(horizon + cost_after_y + tau_frames + lambda_c)


def _find_pairs(data, nodes, groups, trees, rates, epsilon: float, *, training_only: bool):
    pairs = []
    matched_nodes = set()
    action_diffs, grip_different, deltas = [], [], []
    close_neighbor = []
    close_delta: dict[str, list[float]] = {"1": [], "2": [], "3": []}
    close_rate: dict[str, list[bool]] = {"1": [], "2": [], "3": []}
    per_demo = json.loads(V20I.read_text())["per_demo"]
    close_nodes = {}
    for d in per_demo:
        close = d["boundaries"].get("close")
        if close is None:
            continue
        demo_id = int(d["demo_id"])
        for k in (1, 2, 3):
            frame = (int(close) // HORIZON - k) * HORIZON
            if frame < int(d["valid_start_frame"]):
                continue
            row = int(data.demo_offsets[demo_id]) + frame
            close_nodes[(demo_id, k)] = row
    by_row = {node["row"]: i for i, node in enumerate(nodes)}
    node_total = 0
    for i, x in enumerate(nodes):
        if training_only and not x["train"]:
            continue
        node_total += 1
        eligible = []
        source = x["obs"]
        for j in _object_candidates(x, nodes, groups, trees):
            y = nodes[j]
            if y["demo"] == x["demo"] or y["phase"] != x["phase"]:
                continue
            if training_only and not y["train"]:
                continue
            other = y["obs"]
            if np.linalg.norm(other[:3] - source[:3]) > epsilon:
                continue
            if float(quaternion_angle(source[3:7], other[3:7])) > math.radians(10.0):
                continue
            if abs(y["opening"] - x["opening"]) > 0.01:
                continue
            if x["phase"] == "grasp" and float(quaternion_angle(source[12:16], other[12:16])) > math.radians(10.0):
                continue
            if x["phase"] == "transport" and float(quaternion_angle(source[12:16], other[12:16])) > math.radians(10.0):
                continue
            if x["phase"] == "insertion" and not _insertion_yaw_match(x["pose"][3:7], y["pose"][3:7]):
                continue
            eligible.append((float(np.linalg.norm(other[:3] - source[:3])), j))
        if not eligible:
            continue
        eligible.sort(key=lambda item: (item[0], nodes[item[1]]["row"]))
        chosen = [j for _, j in eligible[:8]]
        matched_nodes.add(i)
        for j in chosen:
            y = nodes[j]
            # The data chunk is gathered later from QC row indices; never copy observations into pair artifacts.
            tau = _tau(source, y["obs"], rates)
            target_value = contrast_target(y["cost_next"], tau)
            baseline = HORIZON + x["cost_next"]
            delta = float(target_value - baseline)
            pairs.append((x["row"], y["row"], target_value))
            deltas.append(delta)
            action_x = data.actions[x["row"]:x["row"] + HORIZON]
            action_y = data.actions[y["row"]:y["row"] + HORIZON]
            action_diffs.append(float(np.linalg.norm(action_y - action_x)))
            grip_different.append(bool(np.any(np.abs(action_y[:, 6] - action_x[:, 6]) > 1e-6)))
            close_neighbor.append(bool(np.any(action_y[:, 6] > 0.0)))
            for k in (1, 2, 3):
                if close_nodes.get((x["demo"], k)) == x["row"]:
                    close_delta[str(k)].append(delta)
                    close_rate[str(k)].append(bool(np.any(action_y[:, 6] > 0.0)))
    return {
        "pairs": pairs,
        "node_total": node_total,
        "matched_nodes": len(matched_nodes),
        "action_diffs": action_diffs,
        "grip_different": grip_different,
        "deltas": deltas,
        "close_neighbor": close_neighbor,
        "close_delta": close_delta,
        "close_rate": close_rate,
    }


def _q(values, ps=(10, 50, 90)):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return None
    return [float(x) for x in np.percentile(a, ps)]


def _write_pair_arrays(directory: Path, rows, metadata: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    x = np.asarray([r[0] for r in rows], dtype=np.int32)
    y = np.asarray([r[1] for r in rows], dtype=np.int32)
    target = np.asarray([r[2] for r in rows], dtype=np.float32)
    np.save(directory / "x_row.npy", x, allow_pickle=False)
    np.save(directory / "y_row.npy", y, allow_pickle=False)
    np.save(directory / "target.npy", target, allow_pickle=False)
    record = dict(metadata)
    record.update({
        "schema_version": "robomimic_v20k_contrast_pairs_v1",
        "row_count": int(len(x)),
        "dtype": {"x_row": "int32", "y_row": "int32", "target": "float32"},
        "x_row_sha256": _sha256_array(x),
        "y_row_sha256": _sha256_array(y),
        "target_sha256": _sha256_array(target),
        "pairs_content_sha256": _pair_digest(x, y, target),
        "arrays": {"x_row": "x_row.npy", "y_row": "y_row.npy", "target": "target.npy"},
    })
    (directory / "contrast_pairs.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def run_c0(watch: RSSWatch) -> dict:
    data, costs, valid, loss_mask, graph_meta, d1, analysis = _load_inputs()
    nodes = _build_nodes(data, costs, valid, loss_mask, analysis)
    groups, trees = _candidate_groups(nodes)
    rates = d1["d1"]["v2_reference_rates"]
    overall = []
    by_epsilon = {}
    for epsilon in EPSILONS:
        result = _find_pairs(data, nodes, groups, trees, rates, epsilon, training_only=False)
        deltas = np.asarray(result["deltas"], dtype=np.float64)
        node_fraction = result["matched_nodes"] / max(1, result["node_total"])
        by_phase = {}
        for phase in PHASES:
            phase_nodes = [node for node in nodes if node["phase"] == phase]
            phase_rows = {node["row"] for node in phase_nodes}
            phase_pairs = [pair_index for pair_index, (x, _y, _target) in enumerate(result["pairs"])
                           if x in phase_rows]
            phase_deltas = deltas[phase_pairs] if phase_pairs else np.asarray([])
            phase_action_diffs = [result["action_diffs"][idx] for idx in phase_pairs]
            phase_grip = [result["grip_different"][idx] for idx in phase_pairs]
            phase_x = {node["row"] for node in phase_nodes if node["row"] in {p[0] for p in result["pairs"]}}
            by_phase[phase] = {
                "nodes": len(phase_nodes),
                "matched_nodes": len(phase_x),
                "matched_node_fraction": len(phase_x) / max(1, len(phase_nodes)),
                "pair_count": len(phase_pairs),
                "action_l2_p50_p90": _q(phase_action_diffs, (50, 90)),
                "gripper_command_different_fraction": float(np.mean(phase_grip)) if phase_grip else None,
                "result_delta_p10_p50_p90_frames": _q(phase_deltas),
                "better_by_at_least_5_frames_fraction": float(np.mean(phase_deltas <= -5.0)) if len(phase_deltas) else None,
                "worse_by_at_least_5_frames_fraction": float(np.mean(phase_deltas >= 5.0)) if len(phase_deltas) else None,
            }
        by_epsilon[f"{epsilon:.3f}"] = {
            "eligible_node_count": result["node_total"],
            "nodes_with_neighbor": result["matched_nodes"],
            "node_match_fraction": node_fraction,
            "pair_count": len(result["pairs"]),
            "result_delta_p10_p50_p90_frames": _q(deltas),
            "phases": by_phase,
        }
        overall.append((epsilon, node_fraction))

    selected = next((eps for eps, fraction in overall if fraction >= 0.30), 0.02)
    training = _find_pairs(data, nodes, groups, trees, rates, selected, training_only=True)
    if not training["pairs"]:
        raise RuntimeError("selected epsilon produced no train-split contrast pairs")
    pair_dir = OUT / "pairs" / f"eps_{selected:.3f}"
    pair_meta = _write_pair_arrays(pair_dir, training["pairs"], {
        "task": TASK,
        "dataset_id": data.dataset_id,
        "row_count": int(len(data.observations)),
        "dataset_row_count": int(len(data.observations)),
        "graph_hash": graph_meta["config"]["graph_hash"],
        "target_content_hash": graph_meta["content_hash"],
        "qc_observations_content_sha256": _sha256_array(data.observations),
        "epsilon_eef_position_m": selected,
        "horizon": HORIZON,
        "lambda_c_frames": LAMBDA_C,
        "training_only_loss_mask_rows": True,
        "target_definition": "h + C(y+h) + min(80,max(dp/v_ref,dtheta/omega_ref,dopening/g_ref)) + 2.5",
        "rates": rates,
    })
    output = {
        "schema_version": "robomimic_v20k_c0_v1",
        "dataset_id": data.dataset_id,
        "graph_hash": graph_meta["config"]["graph_hash"],
        "target_content_hash": graph_meta["content_hash"],
        "horizon": HORIZON,
        "lambda_c_frames": LAMBDA_C,
        "rates": rates,
        "epsilon_by_phase": by_epsilon,
        "selected_epsilon_m": selected,
        "epsilon_selection_rule": "smallest epsilon with overall matched-node fraction >= 0.30; otherwise 0.02 m",
        "training_pair_count": len(training["pairs"]),
        "training_pair_metadata": str((pair_dir / "contrast_pairs.json").relative_to(ROOT)),
        "training_matched_node_fraction": training["matched_nodes"] / max(1, training["node_total"]),
        "preclose_check": {},
    }
    # Pre-close nodes are a fixed subset; report all three epsilons from the full candidate universe.
    for epsilon in EPSILONS:
        result = _find_pairs(data, nodes, groups, trees, rates, epsilon, training_only=False)
        result_by_row = {}
        for xrow, yrow, target in result["pairs"]:
            result_by_row.setdefault(xrow, []).append((yrow, target))
        rows_for_epsilon = {}
        for k in (1, 2, 3):
            targets_k, closing_k, count_k = [], [], 0
            # Reconstruct the pre-close row set from the v2.0i close boundary list.
            per_demo = analysis["per_demo"]
            for d in per_demo:
                close = d["boundaries"].get("close")
                if close is None:
                    continue
                frame = (int(close) // HORIZON - k) * HORIZON
                if frame < int(d["valid_start_frame"]):
                    continue
                xrow = int(data.demo_offsets[int(d["demo_id"])]) + frame
                matches = result_by_row.get(xrow, [])
                if not matches:
                    continue
                count_k += 1
                for yrow, target in matches:
                    targets_k.append(float(target - (HORIZON + costs[xrow + HORIZON])))
                    closing_k.append(bool(np.any(data.actions[yrow:yrow + HORIZON, 6] > 0.0)))
            rows_for_epsilon[str(k)] = {
                "matched_preclose_nodes": count_k,
                "pairs": len(targets_k),
                "neighbor_chunks_with_close_command_fraction": float(np.mean(closing_k)) if closing_k else None,
                "result_delta_p10_p50_p90_frames": _q(targets_k),
            }
        output["preclose_check"][f"{epsilon:.3f}"] = rows_for_epsilon
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "c0.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    watch.set_counts(state_count=len(nodes), queue_size=0)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-cap-bytes", type=int, default=int(os.environ.get("V20K_MEMORY_CAP_BYTES", "0")))
    parser.add_argument("--abort-json", type=Path, default=OUT / "logs/memory_abort_c0.json")
    args = parser.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    with RSSWatch("v20k-square-c0", args.memory_cap_bytes, args.abort_json) as watch:
        result = run_c0(watch)
    print(json.dumps({k: result[k] for k in ("selected_epsilon_m", "training_pair_count", "training_matched_node_fraction")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
