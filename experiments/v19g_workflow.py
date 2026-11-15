#!/usr/bin/env python3
"""Build and diagnose the two simplified v1.9g task-1 graph variants."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
QC_ROOT = ROOT / "third_party" / "qc"
for entry in (str(ROOT), str(QC_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np
from scipy.stats import linregress, spearmanr

from graphcritic.bridges.cube_graph import (
    _graph_hash, _lift_node_costs, _robot_windows, _target_set, load_cube_context,
)
from graphcritic.bridges.insert import layered_reverse_dijkstra_with_potential
from graphcritic.bridges.layout_graph import (
    GRID_M, STACKED_ON_0, STACKED_ON_1, support_states,
)
from graphcritic.io import save_targets
from graphcritic.io import load_targets
from experiments.build_v19_graph import _cell_ids_allow_missing, _layout_costs, _node_stationary_mask
from experiments.v08_runtime import load_quasimetric_checkpoint, make_distance_predictor
from experiments.v19e_potential import _primitive_pregrasp_windows
from experiments.v19f_diagnostics import _load_rollout, _obs_objects, _stationary_window
from experiments.v19_memory import RSSWatch

PENALTY = 10.5
CLEARANCE = 0.06
TOP_K = 16
MAX_TIME = 80.0
PHASES = {0: "approach", 1: "transport", 2: "other"}


def _layout_rows(objects: np.ndarray, robot: np.ndarray, contact: np.ndarray) -> np.ndarray:
    result = np.zeros((len(objects), 2, 3), dtype=np.int32)
    result[:, :, :2] = np.rint(objects[:, :, :2] / GRID_M).astype(np.int32)
    for i in range(len(objects)):
        result[i, :, 2] = support_states(objects[i], bool(contact[i]), robot[i, 12:15])
    return result


def _cell_maps(cells0: np.ndarray, cells1: np.ndarray) -> tuple[dict, dict]:
    return (
        {tuple(map(int, cell)): i for i, cell in enumerate(cells0)},
        {tuple(map(int, cell)): i for i, cell in enumerate(cells1)},
    )


def _apply(layout: np.ndarray, pid: int, p: dict[str, np.ndarray]) -> np.ndarray | None:
    k = int(p["cube"][pid]); other = 1 - k
    if tuple(map(int, layout[k, :2])) != tuple(map(int, p["start_cell"][pid])):
        return None
    if int(layout[k, 2]) != int(p["start_support"][pid]):
        return None
    # A cube supporting the moved cube cannot itself be moved away.
    if int(layout[other, 2]) == (STACKED_ON_0 if k == 0 else STACKED_ON_1):
        return None
    end = tuple(map(int, p["end_cell"][pid]))
    kind = int(p["end_support"][pid])
    other_cell = tuple(map(int, layout[other, :2]))
    if kind in (STACKED_ON_0, STACKED_ON_1):
        expected = STACKED_ON_0 if k == 1 else STACKED_ON_1
        if kind != expected or end != other_cell:
            return None
    else:
        gap = np.linalg.norm((np.asarray(end) - np.asarray(other_cell)) * GRID_M)
        if gap + 1e-12 < CLEARANCE:
            return None
    updated = np.asarray(layout, dtype=np.int32).copy()
    updated[k] = (end[0], end[1], kind)
    return updated


def _layout_code(layout: np.ndarray, cells0: np.ndarray, cells1: np.ndarray,
                 state_ids: np.ndarray, costs: np.ndarray) -> tuple[int | None, float]:
    ids0, found0 = _cell_ids_allow_missing(cells0, np.asarray(layout)[None, 0, :2])
    ids1, found1 = _cell_ids_allow_missing(cells1, np.asarray(layout)[None, 1, :2])
    if not (found0[0] and found1[0]):
        return None, float("inf")
    code = (((int(ids0[0]) * 4 + int(layout[0, 2])) * len(cells1) + int(ids1[0])) * 4
             + int(layout[1, 2]))
    pos = int(np.searchsorted(state_ids, code))
    if pos >= len(state_ids) or int(state_ids[pos]) != code:
        return code, float("inf")
    return code, float(costs[pos])


def _robot_physical(obs: np.ndarray) -> tuple[np.ndarray, float, float]:
    row = np.asarray(obs, dtype=np.float64)
    xyz = row[12:15] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    yaw = math.atan2(float(row[16]), float(row[15]))
    opening = float(row[17]) / 3.0
    return xyz, yaw, opening


def _yaw_distance(a: float, b: float) -> float:
    period = math.pi / 2.0
    delta = (a - b + period / 2.0) % period - period / 2.0
    return abs(delta)


def _v2_reference_rates(ctx: dict) -> dict[str, float]:
    obs = np.asarray(ctx["observations"], dtype=np.float32)
    n = len(obs) - 1
    valid = ~np.asarray(ctx["raw_terminals"][:n], dtype=bool)
    valid &= (obs[:n, 18] <= 0.5) & (obs[1:n + 1, 18] <= 0.5)
    cube_a = np.stack((obs[:n, [19, 20, 21]], obs[:n, [28, 29, 30]]), axis=1) / 10.0
    cube_b = np.stack((obs[1:n + 1, [19, 20, 21]], obs[1:n + 1, [28, 29, 30]]), axis=1) / 10.0
    valid &= np.max(np.linalg.norm(cube_b - cube_a, axis=2), axis=1) < 0.01
    pa = obs[:n, 12:15] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    pb = obs[1:n + 1, 12:15] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    xyz_rate = np.linalg.norm(pb - pa, axis=1)
    ya = np.arctan2(obs[:n, 16], obs[:n, 15])
    yb = np.arctan2(obs[1:n + 1, 16], obs[1:n + 1, 15])
    yaw_rate = np.asarray([_yaw_distance(float(a), float(b)) for a, b in zip(ya, yb, strict=True)])
    grip_rate = np.abs(obs[1:n + 1, 17] - obs[:n, 17]) / 3.0
    if not np.any(valid):
        raise ValueError("no non-contact stationary data transitions for v2 reference rates")
    rates = {
        "v_ref_m_per_frame_p75": float(np.quantile(xyz_rate[valid], .75)),
        "omega_ref_rad_per_frame_p75": float(np.quantile(yaw_rate[valid], .75)),
        "g_ref_opening_per_frame_p75": float(np.quantile(grip_rate[valid], .75)),
        "reference_transition_count": int(np.count_nonzero(valid)),
    }
    for key in ("v_ref_m_per_frame_p75", "omega_ref_rad_per_frame_p75", "g_ref_opening_per_frame_p75"):
        if rates[key] <= 1e-12:
            raise ValueError(f"v2 physical reference rate is zero: {key}")
    return rates


def _v2_tau(source_obs: np.ndarray, dest_obs: np.ndarray, rates: dict[str, float]) -> float:
    src_xyz, src_yaw, src_grip = _robot_physical(source_obs)
    dst_xyz, dst_yaw, dst_grip = _robot_physical(dest_obs)
    return float(max(
        np.linalg.norm(src_xyz - dst_xyz) / rates["v_ref_m_per_frame_p75"],
        _yaw_distance(src_yaw, dst_yaw) / rates["omega_ref_rad_per_frame_p75"],
        abs(src_grip - dst_grip) / rates["g_ref_opening_per_frame_p75"],
    ))


def _v2_tau_batch(source_obs: np.ndarray, dest_obs: np.ndarray, rates: dict[str, float]) -> np.ndarray:
    src = np.asarray(source_obs, dtype=np.float64)
    dst = np.asarray(dest_obs, dtype=np.float64)
    src_xyz = src[:, 12:15] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    dst_xyz = dst[:, 12:15] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    src_yaw = np.arctan2(src[:, 16], src[:, 15])
    dst_yaw = np.arctan2(dst[:, 16], dst[:, 15])
    period = math.pi / 2.0
    yaw_delta = np.abs((src_yaw - dst_yaw + period / 2.0) % period - period / 2.0)
    xyz = np.linalg.norm(src_xyz - dst_xyz, axis=1) / rates["v_ref_m_per_frame_p75"]
    yaw = yaw_delta / rates["omega_ref_rad_per_frame_p75"]
    grip = np.abs(src[:, 17] - dst[:, 17]) / 3.0 / rates["g_ref_opening_per_frame_p75"]
    return np.maximum.reduce((xyz, yaw, grip))


def _load_primitives(path: Path) -> dict[str, np.ndarray]:
    names = ("cube", "start_cell", "end_cell", "start_support", "end_support", "length_frames",
             "raw_start", "raw_end", "release_raw_state_ids", "release_boundary_raw_state_ids",
             "raw_state_to_graph_state")
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in names}


def build_potential(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = load_cube_context(args.dataset)
    nodes = np.asarray(ctx["graph_node_state_ids"], dtype=np.int64)
    args.watch.set_counts(state_count=len(nodes), queue_size=0)
    args.watch.check()
    stationary = _node_stationary_mask(ctx, nodes)
    stationary_ids = nodes[stationary]
    node_layout = _layout_rows(ctx["objects"][stationary_ids], ctx["robot"][stationary_ids],
                               ctx["states"][stationary_ids, 18] > .5)
    import gymnasium
    import ogbench  # noqa: F401
    env = gymnasium.make("cube-double-singletask-task1-v0")
    reset_obs = []
    try:
        for seed in range(50):
            row, _ = env.reset(seed=seed)
            reset_obs.append(np.asarray(row, dtype=np.float32))
    finally:
        env.close()
    reset_obs = np.stack(reset_obs)
    reset_obj = _obs_objects(reset_obs)
    reset_layout = _layout_rows(reset_obj, reset_obs[:, :19], reset_obs[:, 18] > .5)
    layouts = np.concatenate((node_layout, reset_layout), axis=0)
    unique_layouts, inverse = np.unique(layouts.reshape(len(layouts), 6), axis=0, return_inverse=True)

    layout_meta = json.loads((args.layout_dir / "layout_graph.json").read_text())
    with np.load(args.layout_dir / "layout_graph.npz", allow_pickle=False) as archive:
        layout_ids = np.asarray(archive["state_indices"], dtype=np.int64)
        layout_cost = np.asarray(archive["C_layout"], dtype=np.float32)
    cells0 = np.asarray(layout_meta["cell_xy_0"], dtype=np.int32)
    cells1 = np.asarray(layout_meta["cell_xy_1"], dtype=np.int32)
    cell_maps = _cell_maps(cells0, cells1)
    p = _load_primitives(args.primitives)
    checkpoint_meta = json.loads((args.dtheta_checkpoint / "metadata.json").read_text())
    mean = np.asarray(checkpoint_meta["state_mean"], dtype=np.float32)
    std = np.asarray(checkpoint_meta["state_std"], dtype=np.float32)
    pregrasp, manip, pre_valid = _primitive_pregrasp_windows(ctx, p, mean, std)
    # Recover each pre-grasp window's final unnormalized observation for the physical-time variant.
    pre_last_obs = (pregrasp.reshape(-1, 5, 19)[:, -1] * std + mean).astype(np.float32)
    by_start: dict[tuple[int, int, int, int], list[int]] = {}
    for pid in range(len(p["cube"])):
        if pre_valid[pid]:
            key = (int(p["cube"][pid]), int(p["start_cell"][pid, 0]),
                   int(p["start_cell"][pid, 1]), int(p["start_support"][pid]))
            by_start.setdefault(key, []).append(pid)
    top_ids = np.full((len(unique_layouts), TOP_K), -1, dtype=np.int32)
    top_v = np.full((len(unique_layouts), TOP_K), np.inf, dtype=np.float32)
    for row, flat in enumerate(unique_layouts):
        layout = flat.reshape(2, 3)
        viable = []
        for cube in (0, 1):
            key = (cube, int(layout[cube, 0]), int(layout[cube, 1]), int(layout[cube, 2]))
            for pid in by_start.get(key, ()):
                nxt = _apply(layout, pid, p)
                if nxt is None:
                    continue
                _, tail = _layout_code(nxt, cells0, cells1, layout_ids, layout_cost)
                if math.isfinite(tail):
                    viable.append((float(manip[pid]) + PENALTY + tail, pid))
        viable.sort(key=lambda x: (x[0], x[1]))
        for j, (value, pid) in enumerate(viable[:TOP_K]):
            top_ids[row, j] = pid
            top_v[row, j] = value
        if row % 512 == 0:
            args.watch.set_counts(state_count=row, queue_size=0); args.watch.check()

    dtheta_predictor = None
    if args.variant == "v1":
        model, params, meta = load_quasimetric_checkpoint(
            args.dtheta_checkpoint, input_dim=95, expected_dataset_id=ctx["dataset_id_base"]
        )
        if meta.get("params_sha256") != "457edaaf0c4aed26963f130a414fd3de3862f45da0b1e2a07a7a01dd5c6f74da":
            raise ValueError("v1.9g requires the fixed r40k d_theta checkpoint")
        dtheta_predictor = make_distance_predictor(model, params, batch_size=4096)
        rates = None
    else:
        rates = _v2_reference_rates(ctx)
    # The unique-layout candidate table is expanded to stationary graph nodes and reset starts.
    node_features = _robot_windows(ctx, mean, std)[stationary_ids]
    reset_norm = ((reset_obs[:, :19].astype(np.float64) - mean) / std).astype(np.float32)
    source_features = np.concatenate((node_features, np.repeat(reset_norm[:, None, :], 5, axis=1).reshape(-1, 95)))
    source_obs = np.concatenate((ctx["states"][stationary_ids], reset_obs), axis=0)
    source_ids = top_ids[inverse]
    source_v = top_v[inverse]
    tau_table = np.full(source_ids.shape, np.inf, dtype=np.float32)
    for row_start in range(0, len(source_ids), 256):
        row_end = min(len(source_ids), row_start + 256)
        block_ids = source_ids[row_start:row_end]
        valid_pair = block_ids >= 0
        if np.any(valid_pair):
            dest_ids = block_ids[valid_pair]
            pair_rows = np.repeat(np.arange(row_start, row_end, dtype=np.int64), TOP_K)[valid_pair.reshape(-1)]
            if args.variant == "v1":
                src = source_features[pair_rows]
                tau = np.asarray(dtheta_predictor(src, pregrasp[dest_ids]), dtype=np.float32).reshape(-1)
            else:
                src = source_obs[pair_rows]
                tau = _v2_tau_batch(src, pre_last_obs[dest_ids], rates).astype(np.float32)
            positions = np.argwhere(valid_pair)
            tau_table[row_start + positions[:, 0], positions[:, 1]] = tau
        args.watch.set_counts(state_count=row_end, queue_size=0); args.watch.check()
    tau_table[~np.isfinite(tau_table) | (tau_table > MAX_TIME)] = np.inf
    scores = tau_table + source_v
    scores[source_ids < 0] = np.inf
    choice = np.argmin(scores, axis=1)
    selected_cost = np.min(scores, axis=1).astype(np.float32)
    has_candidate = np.isfinite(selected_cost)
    rows = np.flatnonzero(has_candidate)
    selected_tau = np.full(len(source_ids), np.nan, dtype=np.float32)
    selected_pid = np.full(len(source_ids), -1, dtype=np.int32)
    selected_tau[rows] = tau_table[rows, choice[rows]]
    selected_pid[rows] = source_ids[rows, choice[rows]]
    fallback_rows = np.flatnonzero(~has_candidate)
    if len(fallback_rows):
        fallback = _layout_costs(layouts[fallback_rows], cells0, cells1, layout_ids, layout_cost)
        finite_fallback = np.isfinite(fallback)
        selected_cost[fallback_rows[finite_fallback]] = fallback[finite_fallback] + PENALTY

    n_stationary = len(stationary_ids)
    phi_nodes = selected_cost[:n_stationary].copy()
    phi_nodes[~np.isfinite(phi_nodes)] = np.inf
    # Goal rows are explicit zero-cost terminals in the one-layer Dijkstra.
    with np.load(args.reference_graph / "graph.npz", allow_pickle=False) as ref:
        ref_goal = np.asarray(ref["node_is_goal"], dtype=bool)
        ref_ids = np.asarray(ref["node_state_ids"], dtype=np.int64)
    id_to_phi = {int(state): float(value) for state, value in zip(stationary_ids, phi_nodes, strict=True)
                 if np.isfinite(value)}
    goal_ids = ref_ids[ref_goal]
    potential_ids = np.asarray(list(id_to_phi.keys()) + [int(x) for x in goal_ids], dtype=np.int64)
    potential_values = np.asarray(list(id_to_phi.values()) + [0.0] * len(goal_ids), dtype=np.float64)
    if len(potential_ids):
        order = np.argsort(potential_ids, kind="stable")
        potential_ids = potential_ids[order]; potential_values = potential_values[order]
        unique_ids, starts = np.unique(potential_ids, return_index=True)
        potential_values = np.minimum.reduceat(potential_values, starts)
        potential_ids = unique_ids
    np.savez_compressed(args.out / "layout_potential.npz", state_ids=potential_ids,
                        cost_steps=potential_values, potential_kind=np.full(len(potential_ids), 2, np.uint8))
    starts = selected_cost[n_stationary:]
    finite_starts = starts[np.isfinite(starts)]
    c50 = float(np.quantile(finite_starts, .5)) if len(finite_starts) else None
    ideal = float(np.exp(-1.0 / c50)) if c50 and c50 > 0 else None
    gamma_values = (.99, .995, .999)
    gamma = min(gamma_values, key=lambda x: abs(x - ideal)) if ideal is not None else .99
    finite_tau = selected_tau[:n_stationary][np.isfinite(selected_tau[:n_stationary])]
    fallback_nodes = np.isfinite(phi_nodes) & ~np.isfinite(selected_tau[:n_stationary])
    first_start = int(selected_pid[n_stationary]) if selected_pid[n_stationary] >= 0 else None
    report = {
        "variant": args.variant, "task": 1, "dataset_id": ctx["dataset_id_base"],
        "layout_graph": str(args.layout_dir.resolve()), "reference_graph": str(args.reference_graph.resolve()),
        "stationary_nodes": int(n_stationary),
        "stationary_with_potential": int(np.count_nonzero(np.isfinite(phi_nodes))),
        "fallback_nodes": int(np.count_nonzero(fallback_nodes)),
        "fallback_fraction_stationary": float(np.mean(fallback_nodes)) if n_stationary else 0.0,
        "selected_tau_p50_p90": [float(np.quantile(finite_tau, q)) for q in (.5, .9)] if len(finite_tau) else None,
        "selected_time_term": "d_theta" if args.variant == "v1" else "max_xyz_yaw_gripper_time",
        "v2_reference_rates": rates,
        "reset_C_start": [float(x) if np.isfinite(x) else None for x in starts],
        "C_start_p10_p50_p90": [float(np.quantile(finite_starts, q)) for q in (.1, .5, .9)] if len(finite_starts) else None,
        "C_start_unreachable": int(len(starts) - len(finite_starts)),
        "gamma_rule": {"ideal": ideal, "candidates": gamma_values, "selected": gamma},
        "seed0_first_primitive": first_start,
        "seed0_first_cube": int(p["cube"][first_start]) if first_start is not None else None,
        "potential_node_count_including_goals": int(len(potential_ids)),
        "goal_nodes_zeroed": int(len(goal_ids)),
        "top_k": TOP_K, "time_cap_frames": MAX_TIME,
    }
    (args.out / "potential_diagnostics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    np.savez_compressed(args.out / "selected_potentials.npz", stationary_state_ids=stationary_ids,
                        stationary_cost_steps=phi_nodes,
                        stationary_selected_primitive=selected_pid[:n_stationary],
                        stationary_selected_tau=selected_tau[:n_stationary],
                        reset_cost_steps=starts,
                        reset_selected_primitive=selected_pid[n_stationary:],
                        reset_selected_tau=selected_tau[n_stationary:])
    return report


def build_graph(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = load_cube_context(args.dataset)
    reference_meta = json.loads((args.reference_graph / "graph.json").read_text())
    with np.load(args.reference_graph / "graph.npz", allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]).copy() for key in archive.files}
    if reference_meta.get("dataset_hash") != ctx["dataset_hash"] or int(reference_meta["task"]) != 1:
        raise ValueError("reference data graph does not match task 1 dataset")
    with np.load(args.potential / "layout_potential.npz", allow_pickle=False) as archive:
        state_ids = np.asarray(archive["state_ids"], dtype=np.int64)
        values = np.asarray(archive["cost_steps"], dtype=np.float64)
        kinds = np.asarray(archive["potential_kind"], dtype=np.uint8)
    local = {int(state): i for i, state in enumerate(arrays["node_state_ids"])}
    phi = np.full(len(arrays["node_state_ids"]), np.inf, dtype=np.float64)
    phi_kind = np.zeros(len(phi), dtype=np.uint8)
    for state, value, kind in zip(state_ids, values, kinds, strict=True):
        idx = local.get(int(state))
        if idx is None:
            raise ValueError(f"potential state {state} is not in reference data graph")
        if value < phi[idx]:
            phi[idx] = value; phi_kind[idx] = kind
    # Deliberately remove every v1.8b robot bridge. Keep only data temporal edges.
    arrays["bridge_src"] = np.empty(0, dtype=np.int32)
    arrays["bridge_dst"] = np.empty(0, dtype=np.int32)
    arrays["bridge_cost_steps"] = np.empty(0, dtype=np.float32)
    n = len(phi)
    solution = layered_reverse_dijkstra_with_potential(
        n, np.flatnonzero(arrays["node_is_goal"]), arrays["temporal_src"], arrays["temporal_dst"],
        arrays["temporal_weight_steps"], arrays["bridge_src"], arrays["bridge_dst"],
        arrays["bridge_cost_steps"], phi, phi_kind, b_max=0,
    )
    node_cost = solution.cost_steps[0]
    arrays["cost_steps"] = node_cost.astype(np.float32)
    succ = solution.successor[0]
    arrays["successor"] = np.where(succ >= 0, succ, -1).astype(np.int32)
    meta = {k: v for k, v in reference_meta.items() if k != "graph_hash"}
    for key in ("bridge_filter", "candidate_delta_pos_m", "candidate_delta_rot_rad", "candidate_delta_xy_m",
                "candidate_delta_z_m", "delta_pos_m", "delta_rot_deg", "delta_xy_m", "delta_z_m",
                "dtheta_max_steps", "k_free_steps", "n_accepted_bridges", "n_candidate_pairs",
                "n_optimistic_candidates", "n_retained_bridges", "object_match", "require_contact_match"):
        meta.pop(key, None)
    meta.update({"schema_version": "cube-graph-v1.9g", "spec_version": "v1.9g",
                 "b_max": 0, "robot_bridges_removed": True, "layout_potential": True,
                 "layout_potential_variant": args.variant, "layout_potential_source": str((args.potential / "layout_potential.npz").resolve()),
                 "n_accepted_bridges": 0, "n_retained_bridges": 0,
                 "layout_potential_seed_nodes": int(np.count_nonzero(np.isfinite(phi))),
                 "judge": "dataset temporal edges plus layout potential",
                 "time_term": "d_theta" if args.variant == "v1" else "eef_yaw_gripper_physical_time",
                 "layout_transplant_penalty_steps": PENALTY, "simplified_interference": "destination_clearance_and_support_only"})
    gh = _graph_hash(meta, arrays); meta["graph_hash"] = gh
    (args.out / "graph.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    np.savez_compressed(args.out / "graph.npz", **arrays)
    n_nodes = len(node_cost)
    state_cost = _lift_node_costs(ctx, 1, node_cost)
    target = _target_set(ctx, 1, state_cost, gh, str(meta["dataset_id"]), kind="discounted", h=5,
                         gamma=float(args.gamma))
    target_hash = save_targets(target, args.out / "targets.npz",
                               target_provenance={"kind": "learned", "spec_version": "v1.9g", "graph_hash": gh})
    terminal_kind = solution.terminal_kind[0]
    finite = np.isfinite(node_cost)
    route_counts = {"data": int(np.count_nonzero(finite & (terminal_kind == 0))),
                    "upper_layout": int(np.count_nonzero(finite & (terminal_kind == 2)))}
    result = {"variant": args.variant, "task": 1, "graph_hash": gh, "target_hash": target_hash,
              "gamma": float(args.gamma), "graph_reachable_fraction": float(np.mean(finite)),
              "route_type_node_counts": route_counts,
              "route_type_node_fractions": {k: v / max(1, int(np.count_nonzero(finite))) for k, v in route_counts.items()},
              "target_valid_fraction": float(np.mean(target.valid)),
              "target_loss_mask_fraction": float(np.mean(target.loss_mask)),
              "target_capped_fraction": float(np.mean(target.source[target.loss_mask] == 2)),
              "target_mean": float(np.mean(target.y[target.loss_mask])),
              "target_p50": float(np.quantile(target.y[target.loss_mask], .5)),
              "target_p90": float(np.quantile(target.y[target.loss_mask], .9)),
              "target_max": float(np.max(target.y[target.loss_mask])),
              "target_normalized_p10_p50_p90": [float(np.quantile(target.y[target.loss_mask] * (1.0 - args.gamma), q)) for q in (.1, .5, .9)],
              "target_rows": int(len(target.y)), "graph_node_count": n_nodes}
    (args.out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


class CostLookup:
    def __init__(self, args: argparse.Namespace):
        self.variant = args.variant
        self.ctx = load_cube_context(args.dataset)
        self.graph_meta = json.loads((args.graph_dir / "graph.json").read_text())
        with np.load(args.graph_dir / "graph.npz", allow_pickle=False) as archive:
            self.graph = {key: np.asarray(archive[key]) for key in archive.files}
        self.nodes = self.graph["node_state_ids"].astype(np.int64)
        self.node_cost = self.graph["cost_steps"].astype(np.float64)
        self.node_objects = self.ctx["objects"][self.nodes]
        self.node_contact = self.ctx["states"][self.nodes, 18] > .5
        self.node_windows = None
        layout_meta = json.loads((args.layout_dir / "layout_graph.json").read_text())
        with np.load(args.layout_dir / "layout_graph.npz", allow_pickle=False) as archive:
            self.layout_ids = np.asarray(archive["state_indices"], dtype=np.int64)
            self.layout_cost = np.asarray(archive["C_layout"], dtype=np.float32)
        self.cells0 = np.asarray(layout_meta["cell_xy_0"], dtype=np.int32)
        self.cells1 = np.asarray(layout_meta["cell_xy_1"], dtype=np.int32)
        self.p = _load_primitives(args.primitives)
        dmeta = json.loads((args.dtheta_checkpoint / "metadata.json").read_text())
        self.mean = np.asarray(dmeta["state_mean"], dtype=np.float32)
        self.std = np.asarray(dmeta["state_std"], dtype=np.float32)
        self.pregrasp, self.manip, self.pre_valid = _primitive_pregrasp_windows(self.ctx, self.p, self.mean, self.std)
        self.pre_last = (self.pregrasp.reshape(-1, 5, 19)[:, -1] * self.std + self.mean).astype(np.float32)
        self.by_start: dict[tuple[int, int, int, int], list[int]] = {}
        for pid in range(len(self.p["cube"])):
            if self.pre_valid[pid]:
                key = (int(self.p["cube"][pid]), int(self.p["start_cell"][pid, 0]),
                       int(self.p["start_cell"][pid, 1]), int(self.p["start_support"][pid]))
                self.by_start.setdefault(key, []).append(pid)
        if self.variant == "v1":
            model, params, meta = load_quasimetric_checkpoint(args.dtheta_checkpoint, input_dim=95,
                                                               expected_dataset_id=self.ctx["dataset_id_base"])
            if meta.get("params_sha256") != "457edaaf0c4aed26963f130a414fd3de3862f45da0b1e2a07a7a01dd5c6f74da":
                raise ValueError("unexpected d_theta params")
            self.predict = make_distance_predictor(model, params, batch_size=4096)
            self.rates = None
        else:
            self.predict = None
            self.rates = _v2_reference_rates(self.ctx)

    def _layout(self, obs: np.ndarray) -> np.ndarray:
        objects = _obs_objects(np.asarray(obs, dtype=np.float32)[None, :])[0]
        return _layout_rows(objects[None], np.asarray(obs, dtype=np.float32)[None, :19],
                            np.asarray([obs[18] > .5]))[0]

    def _top(self, layout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        candidates = []
        for cube in (0, 1):
            key = (cube, int(layout[cube, 0]), int(layout[cube, 1]), int(layout[cube, 2]))
            for pid in self.by_start.get(key, ()):
                nxt = _apply(layout, pid, self.p)
                if nxt is None:
                    continue
                _, tail = _layout_code(nxt, self.cells0, self.cells1, self.layout_ids, self.layout_cost)
                if math.isfinite(tail):
                    candidates.append((float(self.manip[pid]) + PENALTY + tail, pid))
        candidates.sort(key=lambda x: (x[0], x[1]))
        selected = candidates[:TOP_K]
        return np.asarray([x[1] for x in selected], dtype=np.int32), np.asarray([x[0] for x in selected], dtype=np.float32)

    def phi(self, obs: np.ndarray, window: np.ndarray) -> float:
        layout = self._layout(obs)
        ids, base = self._top(layout)
        norm = ((np.asarray(window, dtype=np.float64)[:, :19] - self.mean) / self.std).astype(np.float32).reshape(95)
        if len(ids):
            if self.variant == "v1":
                src = np.repeat(norm[None, :], len(ids), axis=0)
                tau = np.asarray(self.predict(src, self.pregrasp[ids]), dtype=np.float64).reshape(-1)
            else:
                tau = np.asarray([_v2_tau(np.asarray(obs), self.pre_last[i], self.rates) for i in ids])
            ok = np.isfinite(tau) & (tau <= MAX_TIME)
            if np.any(ok):
                return float(np.min(tau[ok] + base[ok]))
        _, layout_cost = _layout_code(layout, self.cells0, self.cells1, self.layout_ids, self.layout_cost)
        return float(layout_cost + PENALTY) if math.isfinite(layout_cost) else float("inf")

    def _ensure_windows(self):
        if self.node_windows is None:
            self.node_windows = _robot_windows(self.ctx, self.mean, self.std)[self.nodes]

    def cost(self, window: np.ndarray) -> tuple[float, str]:
        obs = np.asarray(window[-1], dtype=np.float32)
        if _stationary_window(window):
            c = self.phi(obs, window)
            return c, "phi" if np.isfinite(c) else "unreachable"
        objects = _obs_objects(obs[None])[0]
        diff = self.node_objects[:, :, :3] - objects[None, :, :3]
        dxy = np.max(np.linalg.norm(diff[:, :, :2], axis=-1), axis=1)
        dz = np.max(np.abs(diff[:, :, 2]), axis=1)
        mask = (dxy <= .04) & (dz <= .01) & (self.node_contact == bool(obs[18] > .5))
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return float("nan"), "unmatched"
        self._ensure_windows()
        robot = ((window[:, :19].astype(np.float64) - self.mean) / self.std).astype(np.float32).reshape(95)
        delta = self.node_windows[candidates].astype(np.float64) - robot[None, :]
        row = int(candidates[int(np.argmin(np.einsum("ij,ij->i", delta, delta)))])
        value = float(self.node_cost[row])
        return value, "matched" if np.isfinite(value) else "unreachable"


def trajectory(args: argparse.Namespace) -> dict:
    arrays, episodes = _load_rollout(args.rollouts)
    lookup = CostLookup(args)
    offsets = arrays["episode_offsets"]
    records = []
    rho_values = []; slopes = []; all_deltas = {k: [] for k in ("approach", "transport", "other")}
    transition_deltas = []
    total_points = 0
    for epi, ep in enumerate(episodes):
        if not ep["success"]:
            continue
        lo, hi = map(int, offsets[epi:epi + 2])
        ix = np.arange(lo, hi, 5, dtype=np.int64)
        if len(ix) == 0 or (ix[-1] != hi - 1 and (hi - 1 - lo) % 5 == 0):
            ix = np.r_[ix, hi - 1]
        costs=[]; phases=[]; times=[]; statuses=[]
        for idx in ix:
            wlo = max(lo, int(idx) - 4)
            window = arrays["observations"][wlo:int(idx) + 1]
            if len(window) < 5:
                window = np.concatenate((np.repeat(window[:1], 5-len(window), axis=0), window), axis=0)
            c, status = lookup.cost(window)
            costs.append(c); statuses.append(status)
            phases.append(PHASES.get(int(arrays["phases"][idx]), "other")); times.append(int(idx-lo))
        costs_a=np.asarray(costs, dtype=np.float64); finite=np.isfinite(costs_a)
        if np.count_nonzero(finite) >= 2:
            rho=float(spearmanr(np.asarray(times)[finite], costs_a[finite]).statistic)
            slope=float(linregress(np.asarray(times)[finite], costs_a[finite]).slope)
            rho_values.append(rho); slopes.append(slope)
        for j, dc in enumerate(np.diff(costs_a)):
            if np.isfinite(dc):
                all_deltas[phases[j]].append(float(dc))
                if phases[j] == "approach" and phases[j+1] == "transport":
                    transition_deltas.append(float(dc))
        records.append({"seed": int(ep["seed"]), "steps": int(ep["steps"]), "times": times,
                        "C_steps": [float(x) if np.isfinite(x) else None for x in costs],
                        "phases": phases, "statuses": statuses})
        total_points += len(ix)
        args.watch.set_counts(state_count=total_points, queue_size=0); args.watch.check()
    phase_summary = {}
    for phase, values in all_deltas.items():
        a=np.asarray(values, dtype=np.float64)
        phase_summary[phase]={"n":int(len(a)),"mean":float(np.mean(a)) if len(a) else None,
                              "median":float(np.median(a)) if len(a) else None,
                              "positive_fraction":float(np.mean(a>0)) if len(a) else None}
    unmatched=sum(row["statuses"].count("unmatched") for row in records)
    total=sum(len(row["statuses"]) for row in records)
    report={"variant":args.variant,"successful_episodes":len(records),"sampled_state_count":total,
            "episode_spearman_p10_p50_p90":[float(np.quantile(rho_values,q)) for q in (.1,.5,.9)] if rho_values else None,
            "episode_slope_C_per_frame_p10_p50_p90":[float(np.quantile(slopes,q)) for q in (.1,.5,.9)] if slopes else None,
            "phase_delta_C_per_5step":phase_summary,
            "approach_to_transport_delta_p10_p50_p90":[float(np.quantile(transition_deltas,q)) for q in (.1,.5,.9)] if transition_deltas else None,
            "approach_to_transport_transition_count":len(transition_deltas),
            "unmatched_count":unmatched,"unmatched_fraction":unmatched/max(1,total),
            "status_counts":{s:sum(row["statuses"].count(s) for row in records) for s in ("phi","matched","unmatched","unreachable")},
            "per_episode":records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def _start_diagnostics(args: argparse.Namespace, lookup: CostLookup) -> dict:
    import gymnasium
    import ogbench  # noqa: F401
    env = gymnasium.make("cube-double-singletask-task1-v0")
    values=[]; selected=[]; route_counts=[]
    try:
        for seed in range(50):
            obs, _ = env.reset(seed=seed)
            obs=np.asarray(obs,dtype=np.float32)
            window=np.repeat(obs[None,:],5,axis=0)
            c=lookup.phi(obs,window); values.append(c)
            layout=lookup._layout(obs); ids, base=lookup._top(layout)
            route=None
            if len(ids):
                norm=((window[:,:19].astype(np.float64)-lookup.mean)/lookup.std).astype(np.float32).reshape(95)
                if lookup.variant == "v1":
                    tau=np.asarray(lookup.predict(np.repeat(norm[None],len(ids),axis=0),lookup.pregrasp[ids])).reshape(-1)
                else:
                    tau=np.asarray([_v2_tau(obs,lookup.pre_last[i],lookup.rates) for i in ids])
                good=np.isfinite(tau)&(tau<=MAX_TIME)
                if np.any(good):
                    pos=np.flatnonzero(good)[int(np.argmin(tau[good]+base[good]))]
                    route=int(ids[pos]); selected.append(route)
            if route is not None:
                cur=_apply(layout,route,lookup.p); npr=1
                for _ in range(64):
                    if cur is None: break
                    _, cc=_layout_code(cur,lookup.cells0,lookup.cells1,lookup.layout_ids,lookup.layout_cost)
                    if cc<=1e-4: break
                    found=None
                    for pid in range(len(lookup.p["cube"])):
                        nxt=_apply(cur,pid,lookup.p)
                        if nxt is None: continue
                        _, nc=_layout_code(nxt,lookup.cells0,lookup.cells1,lookup.layout_ids,lookup.layout_cost)
                        edge=float(lookup.p["length_frames"][pid])+PENALTY
                        if np.isfinite(nc) and abs(cc-edge-nc)<=2e-3:
                            found=(pid,nxt); break
                    if found is None: break
                    npr+=1; cur=found[1]
                route_counts.append(npr)
    finally:
        env.close()
    finite=np.asarray(values,dtype=np.float64); finite=finite[np.isfinite(finite)]
    return {"reachable":int(len(finite)),"unreachable":50-int(len(finite)),
            "C_start_p10_p50_p90":[float(np.quantile(finite,q)) for q in (.1,.5,.9)] if len(finite) else None,
            "C_start_p50_over_TD_64":float(np.quantile(finite,.5)/64) if len(finite) else None,
            "first_primitive_cube_counts":{str(k):int(sum(lookup.p["cube"][x]==k for x in selected)) for k in (0,1)},
            "shortest_layout_primitive_count_p50":float(np.median(route_counts)) if route_counts else None,
            "shortest_layout_primitive_count_seed0":int(route_counts[0]) if route_counts else None}


def validate_target(args: argparse.Namespace) -> dict:
    meta = json.loads((args.graph_dir / "graph.json").read_text())
    target = load_targets(args.graph_dir / "targets.npz", expected_dataset_id=str(meta["dataset_id"]),
                          require_loss_mask=True)
    if target.graph_hash != meta["graph_hash"] or target.h != 5 or target.kind != "discounted":
        raise ValueError("v1.9g target metadata does not match its graph/horizon/kind")
    if args.gamma is not None and not np.isclose(float(target.discount_gamma), args.gamma, atol=1e-12):
        raise ValueError("v1.9g target gamma does not match the selected variant")
    result = {"variant": args.variant, "rows": int(len(target.y)), "valid_fraction": float(np.mean(target.valid)),
              "loss_mask_fraction": float(np.mean(target.loss_mask)), "graph_hash": target.graph_hash,
              "dataset_id": target.dataset_id, "h": int(target.h), "kind": target.kind,
              "gamma": float(target.discount_gamma)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("potential","graph","trajectory","starts","validate"),required=True)
    p.add_argument("--variant",choices=("v1","v2"),required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--primitives",type=Path,required=True)
    p.add_argument("--layout-dir",type=Path,required=True)
    p.add_argument("--reference-graph",type=Path,required=True)
    p.add_argument("--dtheta-checkpoint",type=Path,required=True)
    p.add_argument("--potential",type=Path)
    p.add_argument("--graph-dir",type=Path)
    p.add_argument("--rollouts",type=Path)
    p.add_argument("--gamma",type=float)
    p.add_argument("--memory-cap-bytes",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    abort_path=args.out.parent/f"memory_abort_{args.mode}_{args.variant}.json"
    with RSSWatch(f"v19g-{args.mode}-{args.variant}",args.memory_cap_bytes,abort_path,interval_s=1.0) as watch:
        args.watch=watch
        if args.mode=="potential":
            result=build_potential(args)
        elif args.mode=="graph":
            if args.potential is None or args.gamma is None: p.error("graph mode requires --potential and --gamma")
            result=build_graph(args)
        elif args.mode=="trajectory":
            if args.graph_dir is None or args.rollouts is None: p.error("trajectory mode requires --graph-dir and --rollouts")
            result=trajectory(args)
        elif args.mode=="validate":
            if args.graph_dir is None: p.error("validate mode requires --graph-dir")
            result=validate_target(args)
        else:
            if args.graph_dir is None: p.error("starts mode requires --graph-dir")
            lookup=CostLookup(args); result=_start_diagnostics(args,lookup)
            args.out.parent.mkdir(parents=True,exist_ok=True)
            args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        watch.check()
    print(json.dumps({k:v for k,v in result.items() if k not in ("per_episode",)},sort_keys=True,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
