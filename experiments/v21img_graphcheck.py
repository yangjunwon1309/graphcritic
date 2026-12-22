#!/usr/bin/env python3
"""Diagnostics for the saved DIRECT v2.1img graph and pose teachers.

This module reads the existing image graph/labels and the copied v21gf/v21b
pose baselines.  It does not rebuild either graph or any saved labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "third_party/dqc"),
                str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql")]
OUT = ROOT / "outputs/robomimic/v21img/graph_check"
TASKS = ("sqwo", "sqwb")
SOURCE = {
    "sqwo": ROOT / "outputs/robomimic/square_mh/v21gf_o",
    "sqwb": ROOT / "outputs/robomimic/square_mh/v21gf_wb",
}
POSE_GRAPH = {
    "sqwo": ROOT / "outputs/robomimic/square_mh/v21b/graph",
    "sqwb": ROOT / "outputs/robomimic/square_mh/v21wb/graph",
}
IMAGE_STATES_SHA = {
    "sqwo": "3c46f08fb96b751339d2cf1dc9b74c170b1fbbb29726254cb1bc879ac864794a",
    "sqwb": "62da227c3aa0bfc99c56720487280f2fab3adaa81230a58aec2a1c1d149634f4",
}
EXPECTED_POSE_BRIDGES = {"sqwo": (1294, 105), "sqwb": (997, 160)}
COMPONENTS = ("eef_position", "eef_rotation", "gripper_opening", "object_position",
              "object_rotation", "eef_relative_object_position")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pcts(values) -> list[float | None]:
    import numpy as np
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    return [float(x) for x in np.percentile(a, [50, 90])] if len(a) else [None, None]


def _metric_pack(values, units: float = 1.0) -> dict:
    import numpy as np
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)] * float(units)
    return {"n": int(len(a)), "p50": float(np.percentile(a, 50)) if len(a) else None,
            "p90": float(np.percentile(a, 90)) if len(a) else None}


def _rotation_matrices(obs):
    import numpy as np
    from scipy.spatial.transform import Rotation
    x = np.asarray(obs, dtype=np.float64)
    q_e = x[..., 3:7].copy()
    q_n = x[..., 19:23].copy()
    q_e /= np.maximum(np.linalg.norm(q_e, axis=-1, keepdims=True), 1e-12)
    q_n /= np.maximum(np.linalg.norm(q_n, axis=-1, keepdims=True), 1e-12)
    return Rotation.from_quat(q_e.reshape(-1, 4)).as_matrix().reshape(x.shape[:-1] + (3, 3)), \
        Rotation.from_quat(q_n.reshape(-1, 4)).as_matrix().reshape(x.shape[:-1] + (3, 3))


def _pair_differences(obs, u, left, right) -> dict:
    import numpy as np
    from scipy.spatial.transform import Rotation
    x = np.asarray(obs, dtype=np.float64)
    i = np.asarray(left, dtype=np.int64).reshape(-1)
    j = np.asarray(right, dtype=np.int64).reshape(-1)
    re, rn = _rotation_matrices(x)
    relp = np.einsum("nji,nj->ni", rn[i], x[i, :3] - x[i, 16:19])
    relq = np.einsum("nji,njk->nik", rn[i], re[i])
    relp2 = np.einsum("nji,nj->ni", rn[j], x[j, :3] - x[j, 16:19])
    relq2 = np.einsum("nji,njk->nik", rn[j], re[j])
    angles_rel = Rotation.from_matrix(np.matmul(np.swapaxes(relq, -1, -2), relq2)).magnitude()
    angles_nut = Rotation.from_matrix(np.matmul(np.swapaxes(rn[i], -1, -2), rn[j])).magnitude()
    return {
        "d_p_rel_mm": np.linalg.norm(relp - relp2, axis=1) * 1000.0,
        "d_R_rel_deg": np.degrees(angles_rel),
        "d_p_nut_mm": np.linalg.norm(x[i, 16:19] - x[j, 16:19], axis=1) * 1000.0,
        "d_R_nut_deg": np.degrees(angles_nut),
        "d_w_mm": np.abs((x[i, 7] - x[i, 8]) - (x[j, 7] - x[j, 8])) * 1000.0,
        "d_u": np.abs(np.asarray(u, dtype=np.float64)[i] - np.asarray(u, dtype=np.float64)[j]),
    }


def _pack_differences(values: dict, select=None) -> dict:
    import numpy as np
    result = {}
    for name, value in values.items():
        a = np.asarray(value)
        if select is not None:
            a = a[np.asarray(select, dtype=bool)]
        result[name] = _metric_pack(a)
    return result


def _alignment_u(phase, offsets):
    """Use the v2.1img phase-segment coordinate, including partial-phase demos."""
    import numpy as np
    phase = np.asarray(phase, dtype=np.uint8)
    offsets = np.asarray(offsets, dtype=np.int64)
    u = np.full(len(phase), np.nan, dtype=np.float64)
    phase_counts = []
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo), int(hi)
        local = phase[lo:hi]
        counts = [int(np.count_nonzero(local == p)) for p in range(3)]
        phase_counts.append(counts)
        for p in range(3):
            rows = np.flatnonzero(local == p)
            if len(rows):
                s, e = int(rows[0]), int(rows[-1])
                u[lo + rows] = p + (rows - s) / max(1, e - s)
    return u, phase_counts


def _nearest_external(query_feat, node_feat, query_trial, node_trial, max_per_demo):
    import numpy as np
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(node_feat, dtype=np.float64))
    k = min(len(node_feat), max(2, int(max_per_demo) + 1))
    _dist, raw = tree.query(np.asarray(query_feat, dtype=np.float64), k=k, workers=1)
    raw = np.asarray(raw, dtype=np.int64)
    if raw.ndim == 1:
        raw = raw[:, None]
    result = np.full(len(query_trial), -1, dtype=np.int64)
    for row, candidates in enumerate(raw):
        valid = candidates[(candidates >= 0) & (np.asarray(node_trial)[candidates] != query_trial[row])]
        if len(valid):
            result[row] = int(valid[0])
    if np.any(result < 0):
        raise RuntimeError("nearest external-demo node not found")
    return result


def _required_pose_paths(task: str) -> list[Path]:
    source, pg = SOURCE[task], POSE_GRAPH[task]
    old = "v21b" if task == "sqwo" else "v21wb"
    return [source / "constants.json", source / "normalized23.npy",
            *(source / "graph" / f"{name}.npy" for name in
              ("states", "normalized", "actions", "offsets", "cost_steps_v")),
            *(source / "inverse" / f"seed_{seed}.msgpack" for seed in range(5)),
            *(pg / f"{name}.npy" for name in ("node_rows", "local_radii", "component_edges_upper")),
            ROOT / f"outputs/robomimic/v21pm_cs/{task}_fullE/pf_constants.json"]


def _validate_inputs(task: str) -> dict:
    import numpy as np
    missing = [str(p) for p in _required_pose_paths(task) if not p.is_file()]
    if missing:
        raise FileNotFoundError(json.dumps({"task": task, "missing": missing}, ensure_ascii=False))
    source = SOURCE[task]
    states_path = source / "graph/states.npy"
    actual = _sha(states_path)
    if actual != IMAGE_STATES_SHA[task]:
        raise RuntimeError(f"pose state SHA mismatch {task}: {actual} != {IMAGE_STATES_SHA[task]}")
    states = np.load(states_path, mmap_mode="r", allow_pickle=False)
    offsets = np.asarray(np.load(source / "graph/offsets.npy", allow_pickle=False), dtype=np.int64)
    if states.ndim != 2 or states.shape[1] < 23 or int(offsets[-1]) != len(states):
        raise RuntimeError(f"pose state/offset shape mismatch for {task}: {states.shape}, {offsets.shape}")
    return {"state_sha256": actual, "rows": int(len(states)), "demo_count": int(len(offsets) - 1),
            "required_files": len(_required_pose_paths(task)), "missing": []}


def _g1_metrics(task: str) -> dict:
    import numpy as np
    from scipy.sparse import load_npz, triu
    started = time.perf_counter()
    gate = _validate_inputs(task)
    root, source = OUT.parent / task, SOURCE[task]
    image_graph = root / "graph"
    states_path = source / "graph/states.npy"
    states = np.load(states_path, mmap_mode="r", allow_pickle=False)
    actions = np.load(source / "graph/actions.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.asarray(np.load(source / "graph/offsets.npy", allow_pickle=False), dtype=np.int64)
    normalized = np.load(source / "normalized23.npy", mmap_mode="r", allow_pickle=False)
    with np.load(image_graph / "nodes.npz", allow_pickle=False) as z:
        nodes = {key: z[key].copy() for key in z.files}
    node_trial, node_row = nodes["trial"].astype(np.int64), nodes["row"].astype(np.int64)
    node_global = offsets[node_trial] + node_row
    n = len(states)
    row_trial = np.repeat(np.arange(len(offsets) - 1, dtype=np.int32), np.diff(offsets))
    row_local = np.arange(n, dtype=np.int64) - np.repeat(offsets[:-1], np.diff(offsets))
    lengths = np.diff(offsets)
    eligible_parts = [np.arange(int(lo), int(hi) - 5, dtype=np.int64)
                      for lo, hi in zip(offsets[:-1], offsets[1:])]
    eligible = np.concatenate(eligible_parts)
    if len(eligible) < 2000:
        raise RuntimeError(f"{task}: fewer than 2000 eligible rows")
    q = np.random.default_rng(0).choice(eligible, size=2000, replace=False)
    phase = np.load(image_graph / "phase.npy", mmap_mode="r", allow_pickle=False)
    u, phase_counts = _alignment_u(phase, offsets)
    obs = states[:, :23]
    is_open = np.asarray(obs[q, 7] >= 0.02)
    row_set = {"open": is_open, "closed": ~is_open}

    # Five identical node sets are used for all spatial searches.
    spaces = {}
    for name in ("phi", "psi"):
        row_features = np.load(image_graph / f"{name}_rows.npy", mmap_mode="r", allow_pickle=False)
        node_features = np.load(image_graph / f"{name}_nodes.npy", mmap_mode="r", allow_pickle=False)
        spaces[name] = (row_features, node_features)
    norm_nodes = np.asarray(normalized[node_global], dtype=np.float32)
    max_per_demo = int(np.bincount(node_trial, minlength=len(offsets) - 1).max())
    neighbor_indices: dict[str, np.ndarray] = {}
    for name in ("phi", "psi"):
        row_features, node_features = spaces[name]
        neighbor_indices[name] = _nearest_external(np.asarray(row_features[q]), node_features,
                                                    row_trial[q], node_trial, max_per_demo)
    neighbor_indices["pose"] = _nearest_external(np.asarray(normalized[q]), norm_nodes,
                                                   row_trial[q], node_trial, max_per_demo)
    rng = np.random.default_rng(1)
    progress_node = np.empty(len(q), dtype=np.int64)
    nodes_by_demo = [np.flatnonzero(node_trial == demo) for demo in range(len(offsets) - 1)]
    for k, row in enumerate(q):
        other = np.r_[0:int(row_trial[row]), int(row_trial[row]) + 1:len(offsets) - 1]
        demo = int(rng.choice(other))
        candidates = nodes_by_demo[demo]
        progress_node[k] = candidates[np.nanargmin(np.abs(u[node_global[candidates]] - u[row]))]
    neighbor_indices["progress"] = progress_node

    pairs = {name: (q, node_global[ids]) for name, ids in neighbor_indices.items()}
    pairs["self_plus5"] = (q, q + 5)
    neighbor_stats = {}
    for name, (left, right) in pairs.items():
        raw = _pair_differences(obs, u, left, right)
        neighbor_stats[name] = {group: _pack_differences(raw, selection)
                                for group, selection in row_set.items()}

    # Final image graph bridges: CSR includes temporal i->i+1 edges, removed here.
    graph = load_npz(image_graph / "edges_csr.npz").tocsr()
    upper = triu(graph, k=1, format="coo")
    edge_i, edge_j = np.asarray(upper.row, dtype=np.int64), np.asarray(upper.col, dtype=np.int64)
    same_demo = node_trial[edge_i] == node_trial[edge_j]
    temporal = same_demo & (nodes["node_order"][edge_j] - nodes["node_order"][edge_i] == 1)
    bridge_i, bridge_j = edge_i[~temporal], edge_j[~temporal]
    bridge_same = node_trial[bridge_i] == node_trial[bridge_j]
    bridge_diffs = _pair_differences(obs, u, node_global[bridge_i], node_global[bridge_j])
    bridge_summary = {"same_demo_count": int(np.count_nonzero(bridge_same)),
                      "cross_demo_count": int(np.count_nonzero(~bridge_same)),
                      "same_demo": _pack_differences(bridge_diffs, bridge_same),
                      "cross_demo": _pack_differences(bridge_diffs, ~bridge_same)}

    # Compare every image bridge against the six pose graph radii.
    pose_graph = POSE_GRAPH[task]
    pose_rows = np.asarray(np.load(pose_graph / "node_rows.npy", mmap_mode="r", allow_pickle=False), dtype=np.int64)
    radii = np.asarray(np.load(pose_graph / "local_radii.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    pose_edges = np.asarray(np.load(pose_graph / "component_edges_upper.npy", mmap_mode="r", allow_pickle=False), dtype=np.int64)
    pose_node_demo = np.searchsorted(offsets, pose_rows, side="right") - 1
    pose_cross = pose_node_demo[pose_edges[:, 0]] != pose_node_demo[pose_edges[:, 1]]
    expected_same, expected_cross = EXPECTED_POSE_BRIDGES[task]
    pose_counts = {"same_demo": int(np.count_nonzero(~pose_cross)), "cross_demo": int(np.count_nonzero(pose_cross)),
                   "expected_same_demo": expected_same, "expected_cross_demo": expected_cross,
                   "matches_expected": bool(np.count_nonzero(~pose_cross) == expected_same and
                                             np.count_nonzero(pose_cross) == expected_cross)}
    if not pose_counts["matches_expected"]:
        raise RuntimeError(f"{task} pose bridge count mismatch: {pose_counts}")
    from experiments import v21b_local_rate_graph as old
    comp = old._component_state("square", np.asarray(obs, dtype=np.float64), "xyzw", "xyzw")
    # image node rows are 5-frame samples; map to identical pose-graph rows.
    pose_index = {int(row): idx for idx, row in enumerate(pose_rows)}
    endpoint_rows = node_global[np.r_[bridge_i, bridge_j]]
    endpoint_targets = np.empty_like(endpoint_rows)
    for ix, global_row in enumerate(endpoint_rows):
        demo = int(np.searchsorted(offsets, global_row, side="right") - 1)
        local = int(global_row - offsets[demo])
        endpoint_targets[ix] = offsets[demo] + (local // 5) * 5
    try:
        pose_endpoint_indices = np.asarray([pose_index[int(r)] for r in endpoint_targets], dtype=np.int64)
    except KeyError as exc:
        raise RuntimeError(f"pose graph has no matching five-row node: {exc}") from exc
    m = len(bridge_i)
    map_i, map_j = pose_endpoint_indices[:m], pose_endpoint_indices[m:]
    d_components = old._component_distances("square", comp, map_i, map_j)
    local_r = np.minimum(radii[map_i], radii[map_j])
    gamma_components = d_components / np.maximum(local_r, 1e-12)
    gamma = np.max(gamma_components, axis=1)
    limiting = np.argmax(gamma_components, axis=1)
    pose_rule = {"gamma_le_1_count": int(np.count_nonzero(gamma <= 1.0)),
                 "bridge_count": int(len(gamma)), "gamma_le_1_fraction": float(np.mean(gamma <= 1.0)) if len(gamma) else None,
                 "gamma_gt_1_limiting_component_counts": {name: int(np.count_nonzero((gamma > 1.0) & (limiting == k)))
                                                            for k, name in enumerate(COMPONENTS)}}

    # Row costs and self-successor costs.
    img_cost_struct = np.load(image_graph / "cost_rows.npy", mmap_mode="r", allow_pickle=False)
    if len(img_cost_struct) != n or not {"trial_id", "row", "cost"}.issubset(img_cost_struct.dtype.names or ()):
        raise RuntimeError(f"{task}: malformed image cost_rows.npy")
    c_img = np.full(n, np.nan, dtype=np.float64)
    img_global = offsets[np.asarray(img_cost_struct["trial_id"], dtype=np.int64)] + np.asarray(img_cost_struct["row"], dtype=np.int64)
    c_img[img_global] = np.asarray(img_cost_struct["cost"], dtype=np.float64)
    if not np.isfinite(c_img).all():
        raise RuntimeError(f"{task}: image cost_rows does not cover every observation row")
    c_pose = np.asarray(np.load(source / "graph/cost_steps_v.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    if len(c_pose) != n:
        raise RuntimeError(f"{task}: pose cost rows mismatch {len(c_pose)} != {n}")
    c_own = np.repeat(lengths - 1, lengths).astype(np.float64) - row_local
    def cost_summary(cost):
        finite = np.isfinite(cost)
        shortened = finite & (cost < c_own)
        start = np.asarray([cost[int(lo)] / max(1, int(length) - 1)
                            for lo, length in zip(offsets[:-1], lengths) if int(length) > 1], dtype=np.float64)
        return {"finite_fraction": float(np.mean(finite)), "C_less_Cown_fraction": float(np.mean(shortened)),
                "shortening_frames_p50_p90": _pcts(c_own[shortened] - cost[shortened]),
                "start_C_over_Cown_median": float(np.median(start))}
    cost_summary_both = {"image": cost_summary(c_img), "pose": cost_summary(c_pose),
                         "abs_image_pose_frames_p50_p90": _pcts(np.abs(c_img - c_pose))}

    # Saved image MAP labels and pose MAP labels for the same Q.
    labels = root / "labels"
    weights = np.load(labels / "weights.npy", mmap_mode="r", allow_pickle=False)
    image_goals = np.load(root / "goals/goals.npy", mmap_mode="r", allow_pickle=False)
    map_slot = np.load(labels / "map_slot.npy", mmap_mode="r", allow_pickle=False)
    candidate_ids = np.load(labels / "candidate_ids.npy", mmap_mode="r", allow_pickle=False)
    constants = _read_json(source / "constants.json")
    mu_z, sigma_z = np.asarray(constants["mu_z"], dtype=np.float64), np.asarray(constants["sigma_z"], dtype=np.float64)
    def decode_goal(z):
        return np.asarray(z, dtype=np.float64) * sigma_z + mu_z
    best_slots = np.argmax(np.asarray(weights[q], dtype=np.float64), axis=1)
    image_z = np.asarray([image_goals[row, slot] for row, slot in zip(q, best_slots)], dtype=np.float64)
    image_raw_goal = decode_goal(image_z)
    own_raw = _own_plus5_goals(obs, q, offsets)
    image_node_mask = best_slots < 64
    image_node_diff = _pair_differences(obs, u, q[image_node_mask],
        node_global[np.asarray([candidate_ids[row, slot] for row, slot in zip(q[image_node_mask], best_slots[image_node_mask])], dtype=np.int64)])

    pose_goal_rows, pose_map_slots = _pose_goals_for_queries(task, q, obs, offsets)
    pose_z, pose_selected_node, pose_node_slots = pose_goal_rows
    pose_raw_goal = decode_goal(pose_z)
    pose_node_mask = pose_node_slots
    pose_node_diff = _pair_differences(obs, u, q[pose_node_mask],
        pose_selected_node[pose_node_mask]) if np.any(pose_node_mask) else {}
    def goal_stats(goal_raw):
        return {"translation_mm": _pcts(np.linalg.norm(goal_raw[:, :3], axis=1) * 1000.0),
                "rotation_deg": _pcts(np.degrees(np.linalg.norm(goal_raw[:, 3:6], axis=1)))}
    label_summary = {"image": {"map_slot_fraction": float(np.mean(best_slots == 64)),
                               "map_target": goal_stats(image_raw_goal),
                               "self_plus5_target": goal_stats(own_raw),
                               "node_slot_query_difference": _pack_differences(image_node_diff)},
                     "pose": {"map_slot_fraction": float(np.mean(pose_map_slots)),
                              "map_target": goal_stats(pose_raw_goal),
                              "self_plus5_target": goal_stats(own_raw),
                              "node_slot_query_difference": _pack_differences(pose_node_diff)},
                     "own_target_function_max_abs": float(_own_goal_check(obs, q, offsets, constants))}
    if label_summary["own_target_function_max_abs"] > 1e-5:
        raise RuntimeError(f"{task}: own +5 target calculation mismatch {label_summary['own_target_function_max_abs']}")

    truth = []
    for seed in range(1000, 1050):
        path = root / "eval_teacher" / f"sim_truth_seed_{seed}.json"
        if not path.is_file():
            continue
        value = _read_json(path)
        for decision in value.get("decisions", []):
            detail = decision.get("policy", {})
            if isinstance(detail, dict) and "zbar" in detail:
                z = decode_goal(detail["zbar"])
                truth.append([float(np.linalg.norm(z[:3]) * 1000), float(np.degrees(np.linalg.norm(z[3:6])))])
    label_summary["image_teacher_decision_goals"] = (None if not truth else
        {"translation_mm": _pcts(np.asarray(truth)[:, 0]), "rotation_deg": _pcts(np.asarray(truth)[:, 1])})

    pca = {}
    for cam, file in (("agentview", "pca_agentview.npz"), ("wrist", "pca_wrist.npz")):
        with np.load(image_graph / file, allow_pickle=False) as z:
            pca[cam] = float(np.asarray(z["explained_variance_ratio"], dtype=np.float64).sum())
    graph_summary = _read_json(image_graph / "summary.json")
    pca["alignment_loss_curve"] = graph_summary["align_head"]["loss_log"]
    pca["alignment_effective_rank"] = graph_summary["align_head"]["effective_rank"]
    pca["alignment_dimension_std_p10_p50_p90"] = graph_summary["align_head"]["std_p10_p50_p90"]
    result = {"task": task, "input": gate, "query_rows": q.tolist(), "open_query_count": int(is_open.sum()),
              "closed_query_count": int((~is_open).sum()), "neighbor_comparison": neighbor_stats,
              "phase_counts_by_demo": phase_counts, "bridges": bridge_summary,
              "pose_bridge_reference_counts": pose_counts, "pose_rule_gamma": pose_rule,
              "costs": cost_summary_both, "labels": label_summary, "pca_and_alignment": pca,
              "wall_time_s": time.perf_counter() - started}
    _write_json(OUT / "g1" / task / "metrics.json", result)
    return result


def _own_plus5_goals(obs, rows, offsets):
    import numpy as np
    from scipy.spatial.transform import Rotation
    rows = np.asarray(rows, dtype=np.int64)
    x, y = np.asarray(obs[rows], dtype=np.float64), np.asarray(obs[rows + 5], dtype=np.float64)
    re, rn = Rotation.from_quat(x[:, 3:7]), Rotation.from_quat(x[:, 19:23])
    rne = Rotation.from_quat(y[:, 19:23])
    ree = Rotation.from_quat(y[:, 3:7])
    closed_transfer = rne * rn.inv()
    open_transfer = closed_transfer.inv()
    open_mask = x[:, 7] >= 0.02
    pos = y[:, 16:19] + closed_transfer.apply(x[:, :3] - x[:, 16:19])
    open_pos = x[:, 16:19] + open_transfer.apply(y[:, :3] - y[:, 16:19])
    pos[open_mask] = open_pos[open_mask]
    ang = closed_transfer.as_rotvec()
    ang[open_mask] = (open_transfer * ree * re.inv()).as_rotvec()[open_mask]
    return np.column_stack((pos - x[:, :3], ang, y[:, 7:9]))


def _own_goal_check(obs, rows, offsets, constants):
    """Cross-check v21gf_data.goal, the saved S3 goal function, against this path."""
    import numpy as np
    import v21gf_data as data
    data.TASK = "square"
    raw = _own_plus5_goals(obs, rows, offsets)
    source_raw = data.goal(np.asarray(obs[np.asarray(rows, dtype=np.int64)], dtype=np.float64),
                           np.asarray(obs[np.asarray(rows, dtype=np.int64) + 5], dtype=np.float64))
    mu, sigma = np.asarray(constants["mu_z"], dtype=np.float64), np.asarray(constants["sigma_z"], dtype=np.float64)
    saved_path_value = (source_raw - mu) / sigma
    recovered = saved_path_value * sigma + mu
    return float(np.max(np.abs(recovered - raw))) if len(raw) else 0.0


def _pose_goals_for_queries(task, q, obs, offsets):
    import numpy as np
    import v21ab
    import v21gf_data as data
    import v21gf_candidates
    ctx = v21ab.context(task)
    raw_states = ctx["raw"]
    stats, constants = ctx["stats"], ctx["constants"]
    data.TASK = "square"
    q = np.asarray(q, dtype=np.int64)
    demo = np.searchsorted(offsets, q, side="right") - 1
    prior = q.copy()
    has_prior = q > offsets[demo]
    prior[has_prior] -= 1
    state = np.asarray(data.state(np.asarray(raw_states[q, :23], dtype=np.float64),
                                  np.asarray(raw_states[prior, :23], dtype=np.float64)), dtype=np.float64)
    state[~has_prior, 23:] = 0.0
    state_norm = ((state - np.asarray(stats["mu_s"], dtype=np.float64)) /
                  np.asarray(stats["sigma_s"], dtype=np.float64)).astype(np.float32)
    zhat = np.zeros((len(q), 8), dtype=np.float32)
    mprev = has_prior.astype(np.uint8)
    if np.any(has_prior):
        prior_goal = data.goal(np.asarray(raw_states[prior[has_prior]], dtype=np.float64),
                               np.asarray(raw_states[q[has_prior]], dtype=np.float64))
        zhat[has_prior] = ((prior_goal - np.asarray(stats["mu_z"])) /
                           np.asarray(stats["sigma_z"])).astype(np.float32)
    import v21pm_cs as base
    result = base._make_teacher_batch(task, state_norm, np.zeros(len(q), dtype=np.int64),
        stats=stats, constants=ctx["constants"], table=ctx["table"], graph_obs=ctx["raw"],
        phases=None, zhat=zhat, mprev=mprev, allow_replacement=True, use_full_E=True,
        candidate_radius="full")
    result_goals = np.asarray(result["goals"], dtype=np.float32)
    result_weights = np.asarray(result["weights"], dtype=np.float64)
    best_slots = np.argmax(result_weights, axis=1)
    # The same query table gives the graph node represented by each node-slot goal.
    table = ctx["table"]
    query = np.stack([base._query_feature(task, SOURCE[task], stats, row) for row in state_norm]).astype(np.float32)
    queried = v21gf_candidates.query_candidates(query, table, constants["tau"], constants["kappa"])
    pose_node = np.full(len(q), -1, dtype=np.int64)
    node_slot = best_slots < 16
    for i in np.flatnonzero(node_slot):
        candidate_id = int(queried.idx16[i, best_slots[i]])
        pose_node[i] = int(table.cand_succ_index[candidate_id] - 5)
    map_slot = best_slots == 16
    return (result_goals[np.arange(len(q)), best_slots], pose_node, node_slot), map_slot


def _model_predictor(task: str, model_kind: str):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import flax.serialization as serial
    import v21iq_inverse as iq
    if model_kind == "g2":
        model = iq._model_factory(action_dim=35)
        template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 25), dtype=jnp.float32))["params"]
        paths = [OUT.parent / task / "gtheta" / f"seed_{seed}.msgpack" for seed in range(5)]
        params = [serial.from_bytes(template, path.read_bytes()) for path in paths]
        @jax.jit
        def apply(x):
            return jnp.mean(jnp.stack([model.apply({"params": p}, x) for p in params]), axis=0)
        def predict(x):
            return np.clip(np.asarray(apply(np.asarray(x, dtype=np.float32)), dtype=np.float32), -1.0, 1.0)
        return predict
    if model_kind == "g3":
        import v21gf_learning as learning
        return learning.inverse_predictor(0, clip=True)
    raise ValueError(model_kind)


def _pose_teacher_policy(task: str, ctx: dict, model_kind: str):
    import numpy as np
    import v21ab
    import v21gf_data as data
    import v21pf_flow as pf
    from scipy.spatial.transform import Rotation
    pf._enable_pd_x64()
    pf.SOLVE_BATCH = 1
    predictor = _model_predictor(task, model_kind)
    data.TASK = "square"
    previous_cache = {}
    def choose(*, observation, previous, seed, decision, frame, previous_action=None):
        obs = np.asarray(observation, dtype=np.float64)
        prev = None if previous is None else np.asarray(previous, dtype=np.float64)
        state = np.asarray(data.state(obs, prev), dtype=np.float64)
        stats = ctx["stats"]
        state_norm = ((state - np.asarray(stats["mu_s"])) / np.asarray(stats["sigma_s"])).astype(np.float32)
        zhat = np.zeros(8, dtype=np.float32)
        m = 0
        if prev is not None:
            zraw = data.goal(prev[None], obs[None])[0]
            zhat = ((zraw - np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])).astype(np.float32)
            m = 1
        zbar = v21ab.teacher_batch(task, ctx, state_norm[None], zhat[None], np.asarray([m], np.uint8), None)[0]
        if model_kind == "g2":
            x = np.concatenate((state_norm[np.r_[0:9, 23:31]], zbar)).astype(np.float32)[None]
        else:
            x = np.concatenate((state_norm, zbar)).astype(np.float32)[None]
        action = np.asarray(predictor(x)[0], dtype=np.float32).reshape(5, 7)
        detail = {"model": model_kind, "frame": int(frame), "decision": int(decision),
                  "m": int(m), "zbar": zbar.astype(float).tolist()}
        return np.clip(action, -1.0, 1.0), detail
    return choose


def _close_eval_pool(pool, *, terminate: bool = False) -> None:
    """Close only this evaluator's workers, tolerating queued variable-length messages."""
    import time
    if terminate:
        for process in pool.procs:
            if process.is_alive():
                process.terminate()
    else:
        for _ in pool.procs:
            pool.tasks.put(None)
        stopped = set()
        deadline = time.monotonic() + 180.0
        while len(stopped) < pool.workers and time.monotonic() < deadline:
            try:
                message = pool.messages.get(timeout=1.0)
            except Exception:
                continue
            if message and message[0] == "stopped":
                stopped.add(int(message[1]))
    for process in pool.procs:
        process.join(timeout=20.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10.0)
    pool.stop_monitor.set()
    pool.monitor.join(timeout=5.0)
    for queue in (pool.tasks, pool.messages, *pool.replies):
        queue.close()


def _eval(task: str, model_kind: str) -> dict:
    import numpy as np
    import v21ab
    import v21rc as rc
    import v21oc_oracle_continuous_adv as oc
    started = time.perf_counter()
    ctx = v21ab.context(task)
    policy = _pose_teacher_policy(task, ctx, model_kind)
    rc._prepare_task_environment(task, ctx["cfg"])
    out = OUT / model_kind / task
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.jsonl"
    done = {int(row["seed"]): row for row in rc._jsonl_read(path)}
    expected = list(range(1000, 1050))
    if any(seed not in expected for seed in done):
        raise RuntimeError(f"unexpected episode seeds in {path}")
    todo = [seed for seed in expected if seed not in done]
    workers = int(os.environ.get("V21AB_WORKERS", "1"))
    pool = oc.WorkerPool(workers, target=rc._rc_worker_main) if todo else None
    try:
        for seed in todo:
            pool.tasks.put({"kind": "eval", "eval_id": f"graph_check/{model_kind}/{task}",
                            "seed": seed, "max_frames": rc.HORIZON, "capture_trajectory": True,
                            "raw_observation": True, "include_last_action": False,
                            "truth_path": str(out / "sim_truth" / f"seed_{seed}.json")})
        while len(done) < len(expected):
            message = pool.messages.get(timeout=180.0)
            kind, worker, payload = message[:3]
            if kind == "action_request":
                _, _, request, _, seed, decision, frame, obs, previous = message[:9]
                action, detail = policy(observation=obs, previous=previous, seed=seed,
                                        decision=decision, frame=frame,
                                        previous_action=message[9] if len(message) > 9 else None)
                pool.replies[worker].put((request, "ok", np.asarray(action, np.float32).reshape(35), detail))
            elif kind == "task_done":
                row = {k: payload[k] for k in ("seed", "success", "length", "decision_count", "decisions")}
                rc._jsonl_append(path, row)
                done[int(row["seed"])] = row
                print(f"{task} {model_kind} {len(done)}/50 seed={row['seed']} success={int(row['success'])}", flush=True)
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
    except BaseException:
        if pool is not None:
            _close_eval_pool(pool, terminate=True)
            pool = None
        raise
    finally:
        if pool is not None:
            _close_eval_pool(pool)
    rows = [done[seed] for seed in expected]
    success_lengths = [int(row["length"]) for row in rows if bool(row["success"])]
    grasp_count = 0
    for seed in expected:
        truth_path = out / "sim_truth" / f"seed_{seed}.json"
        if truth_path.is_file():
            truth = _read_json(truth_path)
            grasp_count += int(any(bool(x.get("grasp_true")) for x in truth.get("decisions", [])))
    result = {"task": task, "model": model_kind, "episodes": 50,
              "successes": len(success_lengths), "success_rate": len(success_lengths) / 50.0,
              "success_length_p50": float(np.median(success_lengths)) if success_lengths else None,
              "ever_grasped": grasp_count, "ever_grasped_rate": grasp_count / 50.0,
              "workers": workers, "wall_time_s": time.perf_counter() - started, "completed": True}
    _write_json(out / "summary.json", result)
    return result


def _gate() -> dict:
    image = {task: _read_json(OUT.parent / task / "eval_teacher/summary.json") for task in TASKS}
    counts = {task: int(image[task]["successes"]) for task in TASKS}
    passed = counts["sqwo"] >= 32 and counts["sqwb"] >= 38
    result = {"passed": bool(passed), "source": "saved image-based teacher evaluation only",
              "successes": counts, "thresholds": {"sqwo": 32, "sqwb": 38},
              "g2_g3_do_not_change_gate": True}
    _write_json(OUT / "gate.json", result)
    return result


def _report() -> dict:
    reports = {"g1": {}, "g2": {}, "g3": {}, "gate": _gate(), "resources": {},
               "prior_report": str(ROOT / "docs/reports/v2.1img_graph_and_map_teacher.md")}
    for task in TASKS:
        path = OUT / "g1" / task / "metrics.json"
        if path.is_file(): reports["g1"][task] = _read_json(path)
        for model in ("g2", "g3"):
            path = OUT / model / task / "summary.json"
            if path.is_file(): reports[model][task] = _read_json(path)
    for path in (OUT / "logs").glob("*.memory.json"):
        reports["resources"][path.stem] = _read_json(path)
    prior = ROOT / "docs/reports/v2.1img_graph_and_map_teacher.md"
    body = ["# DIRECT v2.1img-gc — 이미지 그래프 점검", "",
            "## v2.1img 기존 보고 표", "", prior.read_text(encoding="utf-8").strip(), "",
            "## G1 입력·PCA·정렬 head", ""]
    for task in TASKS:
        if task not in reports["g1"]: continue
        r = reports["g1"][task]
        body += [f"### {task}", "", f"- 상태 SHA-256: `{r['input']['state_sha256']}`; 행 {r['input']['rows']}; 시연 {r['input']['demo_count']}",
                 f"- 질의 행: open {r['open_query_count']}; closed {r['closed_query_count']}",
                 f"- PCA 설명 분산 합: agentview {r['pca_and_alignment']['agentview']:.8g}; wrist {r['pca_and_alignment']['wrist']:.8g}",
                 f"- alignment effective rank: {r['pca_and_alignment']['alignment_effective_rank']:.8g}", "",
                 "| 공간 | 그룹 | Δp_rel mm p50/p90 | ΔR_rel ° p50/p90 | Δp_nut mm p50/p90 | ΔR_nut ° p50/p90 | Δw mm p50/p90 | Δu p50/p90 | n |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        labels = {"d_p_rel_mm": 2, "d_R_rel_deg": 3, "d_p_nut_mm": 4, "d_R_nut_deg": 5, "d_w_mm": 6, "d_u": 7}
        for space in ("phi", "psi", "pose", "progress", "self_plus5"):
            for group in ("open", "closed"):
                values = r["neighbor_comparison"][space][group]
                pairs = []
                for key in ("d_p_rel_mm", "d_R_rel_deg", "d_p_nut_mm", "d_R_nut_deg", "d_w_mm", "d_u"):
                    entry = values[key]; pairs.append("—" if entry["p50"] is None else f"{entry['p50']:.5g}/{entry['p90']:.5g}")
                body.append(f"| {space} | {group} | " + " | ".join(pairs) + f" | {values['d_p_rel_mm']['n']} |")
        b = r["bridges"]
        body += ["", f"브릿지 수: 같은 demo {b['same_demo_count']}, 다른 demo {b['cross_demo_count']}.",
                 "", "| 브릿지 | Δp_rel mm | ΔR_rel ° | Δp_nut mm | ΔR_nut ° | Δw mm | Δu |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for label, group in (("same demo", "same_demo"), ("cross demo", "cross_demo")):
            values = b[group]
            pairs = []
            for key in ("d_p_rel_mm", "d_R_rel_deg", "d_p_nut_mm", "d_R_nut_deg", "d_w_mm", "d_u"):
                entry = values[key]
                pairs.append("—" if entry["p50"] is None else f"{entry['p50']:.5g}/{entry['p90']:.5g}")
            body.append(f"| {label} | " + " | ".join(pairs) + " |")
        body += [
                 f"Pose 규칙 Γ≤1: {r['pose_rule_gamma']['gamma_le_1_count']}/{r['pose_rule_gamma']['bridge_count']} ({r['pose_rule_gamma']['gamma_le_1_fraction']}).", "",
                 "| 비용 | C<C_own 비율 | 단축 p50/p90 (frame) | 시작 C/C_own 중앙값 |", "|---|---:|---:|---:|"]
        for name in ("image", "pose"):
            c = r["costs"][name]
            body.append(f"| {name} | {c['C_less_Cown_fraction']:.7g} | {c['shortening_frames_p50_p90']} | {c['start_C_over_Cown_median']:.7g} |")
        body += ["", f"pose/image 비용 절대차 p50/p90: {r['costs']['abs_image_pose_frames_p50_p90']}",
                 f"pose 브릿지 기준 수 일치: {r['pose_bridge_reference_counts']['matches_expected']}; {r['pose_bridge_reference_counts']}",
                 f"목표 MAP 슬롯 비율(image/pose): {r['labels']['image']['map_slot_fraction']:.7g}/{r['labels']['pose']['map_slot_fraction']:.7g}",
                 f"목표 이동 mm p50/p90(image/pose): {r['labels']['image']['map_target']['translation_mm']} / {r['labels']['pose']['map_target']['translation_mm']}",
                 f"목표 회전 ° p50/p90(image/pose): {r['labels']['image']['map_target']['rotation_deg']} / {r['labels']['pose']['map_target']['rotation_deg']}",
                 f"자기 +5 목표 이동 mm p50/p90: {r['labels']['image']['self_plus5_target']['translation_mm']}; 회전 ° p50/p90: {r['labels']['image']['self_plus5_target']['rotation_deg']}",
                 f"image node-slot/query 차이: {r['labels']['image']['node_slot_query_difference']}",
                 f"pose node-slot/query 차이: {r['labels']['pose']['node_slot_query_difference']}",
                 f"image teacher 평가 결정 목표: {r['labels']['image_teacher_decision_goals']}",
                 f"자기 +5 목표 함수 max abs: {r['labels']['own_target_function_max_abs']:.8g}", ""]
        body += ["| alignment step | loss | positive > max negative |", "|---:|---:|---:|"]
        for item in r["pca_and_alignment"]["alignment_loss_curve"]:
            body.append(f"| {item['step']} | {item['loss']:.8g} | {item['positive_beats_max_negative_fraction']:.8g} |")
        body.append("")
    body += ["## G2/G3 대조 평가", "", "| 데이터 | G2 성공 /50 | G2 성공 길이 p50 | G2 grasp /50 | G3 성공 /50 | G3 성공 길이 p50 | G3 grasp /50 | 판정 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for task in TASKS:
        g2, g3 = reports["g2"].get(task, {}), reports["g3"].get(task, {})
        if not g2 and not g3: continue
        g2pass = bool(g2 and ((task == "sqwo" and g2["successes"] >= 32) or (task == "sqwb" and g2["successes"] >= 38)))
        g3pass = bool(g3 and ((task == "sqwo" and g3["successes"] >= 32) or (task == "sqwb" and g3["successes"] >= 38)))
        decision = "G2 통과" if g2pass else ("G3 통과" if g3pass else ("G2/G3 미달" if g3 else "G2 미달"))
        body.append(f"| {task} | {g2.get('successes', '—')} | {g2.get('success_length_p50', '—')} | {g2.get('ever_grasped', '—')} | {g3.get('successes', '—')} | {g3.get('success_length_p50', '—')} | {g3.get('ever_grasped', '—')} | {decision} |")
    body += ["", f"Gate: passed={str(reports['gate']['passed']).lower()}, successes={reports['gate']['successes']}, thresholds={reports['gate']['thresholds']}.",
             "", "## 자원·실행 시간", "", "| 단계 | wall seconds | max process tree PSS (bytes) |", "|---|---:|---:|"]
    for task in TASKS:
        p = OUT / "g1" / task / "metrics.json"
        if p.is_file():
            r = _read_json(p); mem = reports["resources"].get(f"{task}_metrics.memory", {})
            body.append(f"| G1 {task} | {r['wall_time_s']:.3f} | {mem.get('maximum_process_tree_pss_bytes', '—')} |")
        for model in ("g2", "g3"):
            r = reports[model].get(task)
            if r:
                mem = reports["resources"].get(f"{model}_{task}.memory", {})
                body.append(f"| {model.upper()} {task} | {r['wall_time_s']:.3f} | {mem.get('maximum_process_tree_pss_bytes', '—')} |")
    temp = OUT.parent / "sqwo/.tokens.31296.npy.tmp"
    temp_record = {"path": str(temp), "exists": temp.is_file(), "bytes": temp.stat().st_size if temp.is_file() else 0}
    try:
        commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline", "origin/quasi_develop..HEAD"], text=True).splitlines()
    except Exception:
        commits = []
    body += ["", "## 중단 산출물·오류·커밋", "",
             f"- 기존 sqwo tokens 재계산: max abs 차이 0.0224609375; 임계값 0.01 초과.",
             f"- 중단 임시 파일: `{temp_record['path']}`; exists={str(temp_record['exists']).lower()}; bytes={temp_record['bytes']}.",
             "- 이 점검에서 tokens/train/eval_teacher 재실행: 0.", "", "| commit | subject |", "|---|---|"]
    for item in commits:
        commit, _, subject = item.partition(" ")
        body.append(f"| `{commit}` | {subject} |")
    body.append("")
    path = ROOT / "docs/reports/v2.1img_graph_check.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body), encoding="utf-8")
    _write_json(OUT / "report_summary.json", reports)
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("metrics",):
        p = sub.add_parser(command); p.add_argument("task", choices=TASKS)
    p = sub.add_parser("eval"); p.add_argument("task", choices=TASKS); p.add_argument("model", choices=("g2", "g3"))
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "metrics":
        result = _g1_metrics(args.task)
    elif args.command == "eval":
        result = _eval(args.task, args.model)
    else:
        result = _report()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
