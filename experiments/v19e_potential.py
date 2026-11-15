#!/usr/bin/env python3
"""Build robot-conditioned layout potentials for the v1.9e cube workflow.

All inference pairs are processed in bounded batches and persisted through a
memory-mapped distance table.  The output can be passed directly to
``build_v19_graph.py`` as the layout-potential artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np
from scipy.spatial import cKDTree

from graphcritic.bridges.cube_graph import _robot_windows, load_cube_context
from graphcritic.bridges.layout_graph import (
    GRID_M, STACKED_ON_0, STACKED_ON_1, support_states,
)
from experiments.build_v19_graph import (
    _cell_ids_allow_missing, _layout_costs, _node_stationary_mask, _release_layouts,
)
from experiments.v08_runtime import load_quasimetric_checkpoint, make_distance_predictor
from v19_memory import RSSWatch


PENALTY = 10.5
CLEARANCE = 0.06
MAX_DTHETA = 80.0
TOP_K = 16
PAIR_BATCH = 65_536


def _layout_rows(objects: np.ndarray, robots: np.ndarray, *, contact: np.ndarray | None = None) -> np.ndarray:
    objects = np.asarray(objects, dtype=np.float64)
    robots = np.asarray(robots, dtype=np.float64)
    if objects.ndim != 3 or objects.shape[1:] != (2, 7) or robots.shape != (len(objects), 19):
        raise ValueError("layout inputs must have aligned (N,2,7) objects and (N,19) robot states")
    out = np.empty((len(objects), 2, 3), dtype=np.int32)
    out[:, :, :2] = np.rint(objects[:, :, :2] / GRID_M).astype(np.int32)
    contacts = np.zeros(len(objects), dtype=bool) if contact is None else np.asarray(contact, dtype=bool)
    for row in range(len(objects)):
        out[row, :, 2] = support_states(objects[row], bool(contacts[row]), robots[row, 12:15])
    return out


def _packed_forbidden_masks(
    observations: np.ndarray, primitive_arrays: dict[str, np.ndarray],
    cells0: np.ndarray, cells1: np.ndarray, *, clearance: float = CLEARANCE,
) -> tuple[np.ndarray, np.ndarray]:
    """Recreate the v1.9d height-aware path bitsets for all primitives."""
    cube = primitive_arrays["cube"]
    n = len(cube)
    widths = (len(cells0), len(cells1))
    max_width = max(widths)
    bits = np.zeros((n, (max_width + 7) // 8), dtype=np.uint8)
    stack_eligible = np.zeros(n, dtype=bool)
    trees = (cKDTree(cells1.astype(np.float64) * GRID_M),
             cKDTree(cells0.astype(np.float64) * GRID_M))
    centers = (cells0.astype(np.float64) * GRID_M, cells1.astype(np.float64) * GRID_M)
    paths = primitive_arrays["path_xy"]
    offsets = primitive_arrays["path_offsets"]
    raw_start, raw_end = primitive_arrays["raw_start"], primitive_arrays["raw_end"]
    end_cell, end_support = primitive_arrays["end_cell"], primitive_arrays["end_support"]
    ee_xy_all = observations[:, 12:14] / np.float32(10.0) + np.asarray([0.425, 0.0], np.float32)

    for primitive_id in range(n):
        k = int(cube[primitive_id])
        other_vocab = cells1 if k == 0 else cells0
        other_centers = centers[1 - k]
        tree = trees[k]
        first, last = map(int, offsets[primitive_id:primitive_id + 2])
        full_cube = np.asarray(paths[first:last], dtype=np.float64)
        obs = observations[int(raw_start[primitive_id]):int(raw_end[primitive_id]) + 1]
        if len(obs) != len(full_cube) or not len(obs):
            raise ValueError(f"primitive {primitive_id}: observation/path rows do not align")
        moved_z_idx = 21 if k == 0 else 30
        other_z_idx = 30 if k == 0 else 21
        moved_z = obs[:, moved_z_idx] / 10.0
        other_top = obs[:, other_z_idx] / 10.0 + 0.02
        ee_z = obs[:, 14] / 10.0
        low = ((moved_z - 0.02) < (other_top + 0.02)) | (ee_z < (other_top + 0.04))
        low_cube = full_cube[low]
        ee_xy = np.asarray(ee_xy_all[int(raw_start[primitive_id]):int(raw_end[primitive_id]) + 1],
                           dtype=np.float64)
        low_ee = ee_xy[low]

        forbidden = np.zeros(len(other_vocab), dtype=bool)
        for points in (low_cube, low_ee):
            if len(points):
                close = tree.query_ball_point(points, r=clearance, workers=1)
                for cell_ids in close:
                    if len(cell_ids):
                        forbidden[np.asarray(cell_ids, dtype=np.int32)] = True
        destination = np.asarray(end_cell[primitive_id], dtype=np.float64) * GRID_M
        destination_gap = np.linalg.norm(other_centers - destination[None, :], axis=1)
        forbidden |= destination_gap < clearance
        packed = np.packbits(forbidden, bitorder="little")
        bits[primitive_id, :len(packed)] = packed

        end_kind = int(end_support[primitive_id])
        if end_kind in (STACKED_ON_0, STACKED_ON_1):
            supporter = 0 if end_kind == STACKED_ON_0 else 1
            if supporter == 1 - k:
                ee_full = ee_xy
                cube_gap = np.linalg.norm(full_cube - destination[None, :], axis=1)
                ee_gap = np.linalg.norm(ee_full - destination[None, :], axis=1)
                near = (cube_gap < clearance) | (ee_gap < clearance)
                near_ids = np.flatnonzero(near)
                suffix_ok = (not len(near_ids)) or (
                    near_ids[0] > 0 and near_ids[-1] == len(cube_gap) - 1
                    and np.all(np.diff(near_ids) == 1)
                )
                stack_eligible[primitive_id] = bool(
                    suffix_ok and cube_gap[-1] <= 0.02 + 1e-12
                )
    return bits, stack_eligible


def _primitive_pregrasp_windows(ctx: dict, primitive_arrays: dict[str, np.ndarray],
                                mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs = np.asarray(ctx["observations"], dtype=np.float32)
    terminals = np.asarray(ctx["raw_terminals"], dtype=bool)
    episode_ends = np.flatnonzero(terminals)
    episode_starts = np.r_[0, episode_ends[:-1] + 1]
    start_by_raw = np.empty(len(obs), dtype=np.int64)
    for start, end in zip(episode_starts, episode_ends, strict=True):
        start_by_raw[int(start):int(end) + 1] = int(start)
    normalized = ((obs[:, :19].astype(np.float64) - mean) / std).astype(np.float32)
    n = len(primitive_arrays["cube"])
    windows = np.zeros((n, 95), dtype=np.float32)
    manip = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    contacts = obs[:, 18] > 0.5
    for i, (raw_start, raw_end) in enumerate(zip(
        primitive_arrays["raw_start"], primitive_arrays["raw_end"], strict=True
    )):
        lo, hi = int(raw_start), int(raw_end)
        contact_rows = np.flatnonzero(contacts[lo:hi + 1])
        if not len(contact_rows):
            continue
        first_contact = lo + int(contact_rows[0])
        last_pre = first_contact - 5
        first_pre = last_pre - 4
        if first_pre < int(start_by_raw[lo]) or last_pre > hi:
            continue
        windows[i] = normalized[first_pre:last_pre + 1].reshape(-1)
        manip[i] = float(hi - last_pre)
        valid[i] = True
    return windows, manip, valid


def _cell_to_index(vocab: np.ndarray) -> dict[tuple[int, int], int]:
    return {tuple(map(int, cell)): i for i, cell in enumerate(np.asarray(vocab, dtype=np.int32))}


def _layout_code(layout: np.ndarray, cells0: np.ndarray, cells1: np.ndarray,
                 state_indices: np.ndarray, costs: np.ndarray) -> tuple[int | None, float]:
    row = np.asarray(layout, dtype=np.int32).reshape(1, 2, 3)
    ids0, found0 = _cell_ids_allow_missing(cells0, row[:, 0, :2])
    ids1, found1 = _cell_ids_allow_missing(cells1, row[:, 1, :2])
    if not (bool(found0[0]) and bool(found1[0])):
        return None, float("inf")
    code = (((int(ids0[0]) * 4 + int(row[0, 0, 2])) * len(cells1) + int(ids1[0])) * 4
            + int(row[0, 1, 2]))
    pos = int(np.searchsorted(state_indices, code))
    if pos >= len(state_indices) or int(state_indices[pos]) != code:
        return code, float("inf")
    return code, float(costs[pos])


def _applicable(
    layout: np.ndarray, primitive_id: int, arrays: dict[str, np.ndarray],
    cell_maps: tuple[dict, dict], forbidden_bits: np.ndarray, stack_eligible: np.ndarray,
) -> np.ndarray | None:
    k = int(arrays["cube"][primitive_id])
    other = 1 - k
    start = tuple(map(int, arrays["start_cell"][primitive_id]))
    end = tuple(map(int, arrays["end_cell"][primitive_id]))
    if tuple(map(int, layout[k, :2])) != start or int(layout[k, 2]) != int(arrays["start_support"][primitive_id]):
        return None
    if int(layout[other, 2]) == (STACKED_ON_0 if k == 0 else STACKED_ON_1):
        return None
    other_cell = tuple(map(int, layout[other, :2]))
    other_index = cell_maps[other].get(other_cell)
    if other_index is None:
        return None
    end_kind = int(arrays["end_support"][primitive_id])
    if end_kind in (STACKED_ON_0, STACKED_ON_1):
        expected = STACKED_ON_0 if k == 1 else STACKED_ON_1
        if end_kind != expected or end != other_cell or not stack_eligible[primitive_id]:
            return None
    else:
        byte = int(forbidden_bits[primitive_id, int(other_index) >> 3])
        if byte & (1 << (int(other_index) & 7)):
            return None
    result = np.asarray(layout, dtype=np.int32).copy()
    result[k] = (end[0], end[1], end_kind)
    return result


def _evaluation_starts(task: int, count: int = 50) -> tuple[np.ndarray, np.ndarray]:
    import gymnasium
    import ogbench  # noqa: F401
    env = gymnasium.make(f"cube-double-singletask-task{task}-v0")
    observations = []
    try:
        for seed in range(count):
            obs, _ = env.reset(seed=seed)
            observations.append(np.asarray(obs, dtype=np.float32))
    finally:
        env.close()
    return np.stack(observations), np.arange(count, dtype=np.int32)


def _layout_route_after_first(
    initial: np.ndarray, first_primitive: int, arrays: dict[str, np.ndarray],
    cells0: np.ndarray, cells1: np.ndarray, state_indices: np.ndarray,
    costs: np.ndarray, cell_maps: tuple[dict, dict], forbidden_bits: np.ndarray,
    stack_eligible: np.ndarray,
) -> list[int] | None:
    """Follow C_layout after the robot-conditioned first primitive."""
    current = _applicable(initial, first_primitive, arrays, cell_maps,
                          forbidden_bits, stack_eligible)
    if current is None:
        return None
    route = [int(first_primitive)]
    for _ in range(64):
        _, current_cost = _layout_code(current, cells0, cells1, state_indices, costs)
        if not np.isfinite(current_cost):
            return None
        if current_cost <= 1e-4:
            return route
        best = None
        for primitive_id in range(len(arrays["cube"])):
            successor = _applicable(current, primitive_id, arrays, cell_maps,
                                    forbidden_bits, stack_eligible)
            if successor is None:
                continue
            _, next_cost = _layout_code(successor, cells0, cells1, state_indices, costs)
            edge = float(arrays["length_frames"][primitive_id]) + PENALTY
            if np.isfinite(next_cost) and abs(current_cost - edge - next_cost) <= 2e-3:
                best = (int(primitive_id), successor)
                break
        if best is None:
            return None
        route.append(best[0])
        current = best[1]
    return None


def build(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = load_cube_context(args.cube_double_dataset)
    model, params, checkpoint_meta = load_quasimetric_checkpoint(
        args.checkpoint, input_dim=95, expected_dataset_id=ctx["dataset_id_base"]
    )
    expected_checkpoint_sha = "457edaaf0c4aed26963f130a414fd3de3862f45da0b1e2a07a7a01dd5c6f74da"
    if checkpoint_meta.get("params_sha256") != expected_checkpoint_sha:
        raise ValueError("v1.9e must use the fixed v1.8 d_theta r40k checkpoint")
    mean = np.asarray(checkpoint_meta["state_mean"], dtype=np.float32)
    std = np.asarray(checkpoint_meta["state_std"], dtype=np.float32)
    robot_windows = _robot_windows(ctx, mean, std)
    nodes = np.asarray(ctx["graph_node_state_ids"], dtype=np.int64)
    args.watch.set_counts(state_count=len(nodes), queue_size=0)
    args.watch.check()
    stationary = _node_stationary_mask(ctx, nodes)
    stationary_ids = nodes[stationary]
    node_layouts = _layout_rows(ctx["objects"][stationary_ids], ctx["robot"][stationary_ids])

    layout_meta = json.loads((args.layout_graph / "layout_graph.json").read_text())
    with np.load(args.layout_graph / "layout_graph.npz", allow_pickle=False) as archive:
        state_indices = np.asarray(archive["state_indices"], dtype=np.int64)
        c_layout = np.asarray(archive["C_layout"], dtype=np.float32)
    cells0 = np.asarray(layout_meta["cell_xy_0"], dtype=np.int32)
    cells1 = np.asarray(layout_meta["cell_xy_1"], dtype=np.int32)
    cell_maps = (_cell_to_index(cells0), _cell_to_index(cells1))

    names = ("cube", "start_cell", "end_cell", "start_support", "end_support", "length_frames",
             "raw_start", "raw_end", "path_offsets", "path_xy", "release_raw_state_ids",
             "release_boundary_raw_state_ids", "raw_state_to_graph_state")
    with np.load(args.primitives, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in names}
    pregrasp, t_manip, pregrasp_valid = _primitive_pregrasp_windows(
        ctx, arrays, mean, std
    )
    forbidden_bits, stack_eligible = _packed_forbidden_masks(
        ctx["observations"], arrays, cells0, cells1
    )

    # Build the set of graph-node and reset layouts, then rank applicable
    # primitives by the non-robot tail value v_p before any neural inference.
    reset_obs, _ = _evaluation_starts(args.task)
    reset_robot = np.asarray(reset_obs[:, :19], dtype=np.float32)
    reset_objects = np.zeros((len(reset_obs), 2, 7), dtype=np.float64)
    reset_objects[:, 0, :3] = reset_obs[:, [19, 20, 21]] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    reset_objects[:, 1, :3] = reset_obs[:, [28, 29, 30]] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    reset_objects[:, :, 3] = 1.0
    reset_layouts = _layout_rows(reset_objects, reset_robot, contact=reset_obs[:, 18] > 0.5)
    all_layouts = np.concatenate((node_layouts, reset_layouts), axis=0)
    flat_layouts = all_layouts.reshape(len(all_layouts), 6)
    unique_layouts, inverse = np.unique(flat_layouts, axis=0, return_inverse=True)
    layout_to_candidates = np.full((len(unique_layouts), TOP_K), -1, dtype=np.int32)
    layout_to_v = np.full((len(unique_layouts), TOP_K), np.inf, dtype=np.float32)

    by_start: dict[tuple[int, int, int, int], list[int]] = {}
    for p in range(len(arrays["cube"])):
        if not pregrasp_valid[p]:
            continue
        key = (int(arrays["cube"][p]), int(arrays["start_cell"][p, 0]),
               int(arrays["start_cell"][p, 1]), int(arrays["start_support"][p]))
        by_start.setdefault(key, []).append(p)

    for layout_row, flat in enumerate(unique_layouts):
        layout = flat.reshape(2, 3)
        viable_ids: list[int] = []
        viable_v: list[float] = []
        for k in (0, 1):
            key = (k, int(layout[k, 0]), int(layout[k, 1]), int(layout[k, 2]))
            for primitive_id in by_start.get(key, ()):
                successor = _applicable(layout, primitive_id, arrays, cell_maps,
                                        forbidden_bits, stack_eligible)
                if successor is None:
                    continue
                _, tail_cost = _layout_code(successor, cells0, cells1, state_indices, c_layout)
                if not np.isfinite(tail_cost):
                    continue
                viable_ids.append(primitive_id)
                viable_v.append(float(t_manip[primitive_id]) + PENALTY + tail_cost)
        if viable_ids:
            values = np.asarray(viable_v, dtype=np.float64)
            ids = np.asarray(viable_ids, dtype=np.int32)
            take = min(TOP_K, len(ids))
            selected = np.argpartition(values, take - 1)[:take]
            selected = selected[np.argsort(values[selected], kind="stable")]
            layout_to_candidates[layout_row, :take] = ids[selected]
            layout_to_v[layout_row, :take] = values[selected].astype(np.float32)
        if (layout_row & 1023) == 0:
            args.watch.set_counts(state_count=layout_row, queue_size=0)
            args.watch.check()

    stationary_features = robot_windows[stationary_ids]
    del robot_windows
    source_features = np.concatenate((stationary_features,
                                      np.tile(((reset_robot - mean) / std).astype(np.float32), (1, 5))), axis=0)
    del stationary_features
    source_candidate_ids = layout_to_candidates[inverse]
    source_v = layout_to_v[inverse]
    dist_path = args.out / f"pair_distances_task{args.task}.npy"
    distances = np.lib.format.open_memmap(dist_path, mode="w+", dtype=np.float32,
                                           shape=source_candidate_ids.shape)
    distances[:] = np.inf
    predictor = make_distance_predictor(model, params, batch_size=4096)
    for row_start in range(0, len(source_features), max(1, PAIR_BATCH // TOP_K)):
        row_end = min(len(source_features), row_start + max(1, PAIR_BATCH // TOP_K))
        ids_block = source_candidate_ids[row_start:row_end]
        valid_pair = ids_block >= 0
        if np.any(valid_pair):
            src = np.repeat(source_features[row_start:row_end], TOP_K, axis=0)[valid_pair.reshape(-1)]
            dst_ids = ids_block.reshape(-1)[valid_pair.reshape(-1)]
            dst = pregrasp[dst_ids]
            d = predictor(src, dst)
            block_view = distances[row_start:row_end]
            block_view[valid_pair] = d
            distances[row_start:row_end] = block_view
        distances.flush()
        args.watch.set_counts(state_count=row_end, queue_size=0)
        args.watch.check()

    n_stationary = len(stationary_ids)
    n_all = len(source_features)
    selected_cost = np.full(n_all, np.inf, dtype=np.float32)
    selected_d = np.full(n_all, np.nan, dtype=np.float32)
    selected_primitive = np.full(n_all, -1, dtype=np.int32)
    applicable_count = np.count_nonzero(source_candidate_ids >= 0, axis=1)
    for row in range(n_all):
        d = np.asarray(distances[row])
        v = source_v[row]
        keep = (source_candidate_ids[row] >= 0) & np.isfinite(d) & (d <= MAX_DTHETA)
        if np.any(keep):
            slots = np.flatnonzero(keep)
            score = d[slots] + v[slots]
            chosen_slot = int(slots[int(np.argmin(score))])
            selected_cost[row] = float(d[chosen_slot] + v[chosen_slot])
            selected_d[row] = float(d[chosen_slot])
            selected_primitive[row] = int(source_candidate_ids[row, chosen_slot])
        else:
            fallback = _layout_costs(
                all_layouts[row:row + 1], cells0, cells1, state_indices, c_layout
            )[0]
            if np.isfinite(fallback):
                selected_cost[row] = float(fallback) + PENALTY

    # Release-event potentials retain the v1.9d C_layout + Lambda_T convention.
    release_raw = arrays["release_raw_state_ids"].astype(np.int64)
    release_boundary = arrays["release_boundary_raw_state_ids"].astype(np.int64)
    raw_to_graph = arrays["raw_state_to_graph_state"].astype(np.int64)
    release_obs = np.asarray(ctx["observations"][release_raw], dtype=np.float32)
    event_layout = _release_layouts(release_obs)
    event_cost = _layout_costs(event_layout, cells0, cells1, state_indices, c_layout)
    event_cost[np.isfinite(event_cost)] += PENALTY
    event_ids = raw_to_graph[release_boundary]
    graph_id_set = np.asarray(ctx["graph_node_state_ids"], dtype=np.int64)
    in_graph = np.isin(event_ids, graph_id_set, assume_unique=False)
    event_ids, event_cost = event_ids[in_graph], event_cost[in_graph]

    node_cost = selected_cost[:n_stationary]
    finite_node = np.isfinite(node_cost)
    potential_ids = np.concatenate((event_ids, stationary_ids[finite_node]))
    potential_values = np.concatenate((event_cost, node_cost[finite_node]))
    order = np.argsort(potential_ids, kind="stable")
    sorted_ids, sorted_values = potential_ids[order], potential_values[order]
    unique_ids, starts = np.unique(sorted_ids, return_index=True)
    unique_values = np.minimum.reduceat(sorted_values, starts)
    np.savez_compressed(args.out / "layout_potential.npz", state_ids=unique_ids.astype(np.int64),
                        cost_steps=unique_values.astype(np.float64),
                        potential_kind=np.full(len(unique_ids), 2, dtype=np.uint8))

    start_rows = []
    for i, observation in enumerate(reset_obs):
        row = n_stationary + i
        value = float(selected_cost[row])
        start_rows.append({
            "seed": i, "status": "reachable" if np.isfinite(value) else "unreachable_or_oov",
            "C_start_steps": value if np.isfinite(value) else None,
            "layout": all_layouts[row].tolist(),
            "candidate_primitive_id": int(selected_primitive[row]) if selected_primitive[row] >= 0 else None,
            "candidate_cube": int(arrays["cube"][selected_primitive[row]]) if selected_primitive[row] >= 0 else None,
            "selected_dtheta": float(selected_d[row]) if np.isfinite(selected_d[row]) else None,
            "candidate_count_top16": int(applicable_count[row]),
        })
    seed0 = start_rows[0]
    seed0_route = None
    seed0_primitive = seed0["candidate_primitive_id"]
    if seed0_primitive is not None:
        seed0_route = _layout_route_after_first(
            all_layouts[n_stationary], int(seed0_primitive), arrays, cells0, cells1,
            state_indices, c_layout, cell_maps, forbidden_bits, stack_eligible,
        )
    cstarts = np.asarray([r["C_start_steps"] for r in start_rows if r["C_start_steps"] is not None],
                         dtype=np.float64)
    c50 = float(np.quantile(cstarts, .5)) if len(cstarts) else None
    gammas = (0.99, 0.995, 0.999)
    ideal = float(np.exp(-1.0 / c50)) if c50 is not None and c50 > 0 else None
    selected_gamma = min(gammas, key=lambda g: abs(g - ideal)) if ideal is not None else 0.99
    selected_ds = selected_d[:n_stationary]
    usable = np.isfinite(selected_cost[:n_stationary])
    fallback = usable & ~np.isfinite(selected_ds)
    selected_finite_d = selected_ds[np.isfinite(selected_ds)]
    report = {
        "spec_version": "v1.9e", "task": args.task,
        "dataset_id": ctx["dataset_id_base"],
        "dataset_hash": ctx["dataset_hash"],
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_params_sha256": checkpoint_meta["params_sha256"],
        "layout_graph": str(args.layout_graph.resolve()),
        "reference_graph": str(args.reference_graph.resolve()),
        "stationary_graph_nodes": int(n_stationary),
        "stationary_nodes_with_finite_potential": int(np.count_nonzero(usable)),
        "fallback_stationary_nodes": int(np.count_nonzero(fallback)),
        "fallback_fraction_all_stationary": float(np.mean(fallback)) if n_stationary else 0.0,
        "fallback_fraction_finite_potential": float(np.count_nonzero(fallback) / max(1, np.count_nonzero(usable))),
        "applicable_candidates_top16_p50_p90": [
            float(np.quantile(applicable_count[:n_stationary], .5)) if n_stationary else 0.0,
            float(np.quantile(applicable_count[:n_stationary], .9)) if n_stationary else 0.0,
        ],
        "selected_dtheta_p50_p90": [
            float(np.quantile(selected_finite_d, .5)) if len(selected_finite_d) else None,
            float(np.quantile(selected_finite_d, .9)) if len(selected_finite_d) else None,
        ],
        "potential_state_count_including_release_events": int(len(unique_ids)),
        "release_event_potential_nodes": int(len(event_ids)),
        "candidate_limit": TOP_K, "dtheta_max": MAX_DTHETA,
        "transplant_penalty_steps": PENALTY,
        "C_start": {
            "reachable": int(len(cstarts)), "episodes": len(start_rows),
            "unreachable_or_oov": int(len(start_rows) - len(cstarts)),
            "p10_p50_p90": [float(np.quantile(cstarts, q)) for q in (.1, .5, .9)] if len(cstarts) else None,
            "gamma_rule": {"ideal": ideal, "candidates": gammas, "selected": selected_gamma},
            "samples": start_rows,
        },
        "task1_seed0_shortest_route": ({
            "first_primitive_id": seed0_primitive,
            "first_moved_cube": seed0["candidate_cube"],
            "primitive_ids": seed0_route,
            "primitive_count": len(seed0_route) if seed0_route is not None else None,
            "clears_cube0_first": bool(seed0["candidate_cube"] == 0) if seed0_primitive is not None else None,
        } if args.task == 1 else None),
        "starts_and_stationary_pair_distance_artifact": str(dist_path.resolve()),
    }
    (args.out / "potential_diagnostics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    # Preserve selected start/graph-node diagnostics compactly; raw pair distances
    # remain separately available as a flushed memory-mapped NPY artifact.
    np.savez_compressed(
        args.out / "selected_potentials.npz",
        stationary_state_ids=stationary_ids,
        stationary_cost_steps=selected_cost[:n_stationary],
        stationary_selected_primitive=selected_primitive[:n_stationary],
        stationary_selected_dtheta=selected_d[:n_stationary],
        reset_cost_steps=selected_cost[n_stationary:],
        reset_selected_primitive=selected_primitive[n_stationary:],
        reset_selected_dtheta=selected_d[n_stationary:],
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-double-dataset", type=Path, required=True)
    parser.add_argument("--primitives", type=Path, required=True)
    parser.add_argument("--layout-graph", type=Path, required=True)
    parser.add_argument("--reference-graph", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=(1, 2), required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.watch = RSSWatch(f"v19e-conditioned-potentials-task{args.task}", args.memory_cap_bytes,
                          args.out / "memory_abort.json", interval_s=1.0)
    with args.watch:
        result = build(args)
    print(json.dumps({
        "task": result["task"],
        "stationary_graph_nodes": result["stationary_graph_nodes"],
        "fallback_stationary_nodes": result["fallback_stationary_nodes"],
        "selected_dtheta_p50_p90": result["selected_dtheta_p50_p90"],
        "C_start": result["C_start"]["p10_p50_p90"],
        "gamma": result["C_start"]["gamma_rule"]["selected"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
