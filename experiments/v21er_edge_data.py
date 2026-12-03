#!/usr/bin/env python3
"""Prepare v2.1er bridge edges and behavior cross-label pairs."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from graphcritic.envs.robomimic import load_robomimic_task

ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = ROOT / "outputs/robomimic/square_mh/v21b/graph"
OUT_DIR = ROOT / "outputs/robomimic/square_mh/v21er/graph"
GATE_DIR = ROOT / "outputs/robomimic/square_mh/v21er/gates"
GAMMA = 0.995
WINDOW = 5


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"p50": None, "p90": None}
    return {"p50": float(np.quantile(values, 0.50)),
            "p90": float(np.quantile(values, 0.90))}


def prepare() -> dict:
    from experiments.v21b_local_rate_graph import _component_distances

    g0_path = GATE_DIR / "g0.json"
    if not g0_path.is_file() or not json.loads(g0_path.read_text()).get("passed"):
        raise RuntimeError("G0 must pass before bridge preparation")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    edge_path = GRAPH_DIR / "component_edges_upper.npy"
    if not edge_path.is_file():
        raise FileNotFoundError(f"saved component edge list missing: {edge_path}")
    data = load_robomimic_task(
        "square", "mh", ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5",
        cache_dir=ROOT / "outputs/robomimic/square_mh/v21er/cache/subset",
    )
    rows = np.load(GRAPH_DIR / "node_rows.npy", mmap_mode="r", allow_pickle=False)
    node_demos = np.load(GRAPH_DIR / "node_demos.npy", mmap_mode="r", allow_pickle=False)
    components = np.load(GRAPH_DIR / "components.npy", mmap_mode="r", allow_pickle=False)
    radii = np.load(GRAPH_DIR / "local_radii.npy", mmap_mode="r", allow_pickle=False)
    saved_edges = np.load(edge_path, mmap_mode="r", allow_pickle=False).astype(np.int64, copy=False)
    frames = np.asarray(rows, dtype=np.int64) - np.asarray(data.demo_offsets, dtype=np.int64)[node_demos]
    same_demo = node_demos[saved_edges[:, 0]] == node_demos[saved_edges[:, 1]]
    temporal = same_demo & (np.abs(frames[saved_edges[:, 0]] - frames[saved_edges[:, 1]]) == WINDOW)
    bridges = np.asarray(saved_edges[~temporal], dtype=np.int32)
    if len(bridges):
        component_distance = _component_distances("square", components, bridges[:, 0], bridges[:, 1])
        rho = np.max(component_distance / np.minimum(radii[bridges[:, 0]], radii[bridges[:, 1]]), axis=1)
    else:
        rho = np.empty((0,), dtype=np.float64)
    row_pairs = np.asarray(rows[bridges], dtype=np.int64)
    bridge_out = OUT_DIR / "bridge_edges.npz"
    if bridge_out.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {bridge_out}")
    np.savez_compressed(bridge_out, node_pairs=bridges, row_pairs=row_pairs,
                        rho=np.asarray(rho, dtype=np.float32))

    with np.load(GRAPH_DIR / "graph_targets.npz", allow_pickle=False) as source:
        y = np.asarray(source["y"], dtype=np.float32)
        loss_mask = np.asarray(source["loss_mask"], dtype=np.bool_)
    if y.shape != (len(data.observations),) or loss_mask.shape != y.shape:
        raise RuntimeError(f"graph target row shapes do not match dataset: y={y.shape}, mask={loss_mask.shape}")
    offsets = np.asarray(data.demo_offsets, dtype=np.int64)
    actions = data.actions
    observations = data.observations
    records = []
    filtered_loss_mask = 0
    filtered_chunk = 0
    for u_raw, v_raw in bridges:
        u, v = int(u_raw), int(v_raw)
        row_u, row_v = int(rows[u]), int(rows[v])
        demo_v = int(node_demos[v])
        if not loss_mask[row_v]:
            filtered_loss_mask += 1
            continue
        if row_v + WINDOW > int(offsets[demo_v + 1]):
            filtered_chunk += 1
            continue
        label = float((GAMMA ** WINDOW) * float(y[row_v]))
        records.append((u, v, row_u, row_v, label, float(y[row_u])))
        demo_u = int(node_demos[u])
        if loss_mask[row_u]:
            if row_u + WINDOW <= int(offsets[demo_u + 1]):
                label = float((GAMMA ** WINDOW) * float(y[row_u]))
                records.append((v, u, row_v, row_u, label, float(y[row_v])))
            else:
                filtered_chunk += 1
        else:
            filtered_loss_mask += 1

    pair_meta = np.asarray(records, dtype=np.float64).reshape(-1, 6)
    src_nodes = pair_meta[:, 0].astype(np.int32) if len(pair_meta) else np.empty(0, np.int32)
    dst_nodes = pair_meta[:, 1].astype(np.int32) if len(pair_meta) else np.empty(0, np.int32)
    row_u = pair_meta[:, 2].astype(np.int64) if len(pair_meta) else np.empty(0, np.int64)
    row_v = pair_meta[:, 3].astype(np.int64) if len(pair_meta) else np.empty(0, np.int64)
    labels = pair_meta[:, 4].astype(np.float32) if len(pair_meta) else np.empty(0, np.float32)
    own_labels = pair_meta[:, 5].astype(np.float32) if len(pair_meta) else np.empty(0, np.float32)
    unique_src = np.unique(src_nodes)
    heldout_count = max(1, int(round(0.10 * len(unique_src)))) if len(unique_src) else 0
    heldout_nodes = np.sort(np.random.default_rng(0).choice(unique_src, size=heldout_count,
                                                            replace=False)) if heldout_count else np.empty(0, np.int32)
    heldout_mask = np.isin(src_nodes, heldout_nodes)
    split = {}
    for split_name, keep in (("train", ~heldout_mask), ("heldout", heldout_mask)):
        selected = np.flatnonzero(keep)
        obs = np.empty((len(selected), 23), dtype=np.float32)
        acts = np.empty((len(selected), WINDOW * 7), dtype=np.float32)
        for out_i, pair_i in enumerate(selected):
            obs[out_i] = observations[int(row_u[pair_i])]
            acts[out_i] = np.asarray(actions[int(row_v[pair_i]):int(row_v[pair_i]) + WINDOW],
                                     dtype=np.float32).reshape(-1)
        split[f"{split_name}_observations"] = obs
        split[f"{split_name}_actions"] = acts
        split[f"{split_name}_labels"] = labels[selected]
        split[f"{split_name}_own_labels"] = own_labels[selected]
        split[f"{split_name}_source_nodes"] = src_nodes[selected]
        split[f"{split_name}_behavior_nodes"] = dst_nodes[selected]
        split[f"{split_name}_source_rows"] = row_u[selected]
        split[f"{split_name}_behavior_rows"] = row_v[selected]
    cross_out = OUT_DIR / "cross_pairs.npz"
    if cross_out.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {cross_out}")
    np.savez_compressed(cross_out, **split,
                        heldout_node_ids=heldout_nodes.astype(np.int32),
                        bridge_node_pairs=bridges.astype(np.int32),
                        bridge_row_pairs=row_pairs.astype(np.int64))
    positive_labels = (labels > 0) & (own_labels > 0)
    label_frame_delta = np.abs(
        np.log(labels[positive_labels].astype(np.float64) /
               own_labels[positive_labels].astype(np.float64)) / math.log(GAMMA)
    )
    bridge_nodes = np.unique(bridges.reshape(-1)) if len(bridges) else np.empty(0, dtype=np.int32)
    return {
        "bridge_source": str(edge_path), "bridge_count": int(len(bridges)),
        "saved_component_edge_count": int(len(saved_edges)),
        "excluded_temporal_edge_count": int(np.count_nonzero(temporal)),
        "bridge_nodes_with_at_least_one_edge": int(len(bridge_nodes)),
        "node_count": int(len(rows)),
        "bridge_node_fraction": float(len(bridge_nodes) / len(rows)) if len(rows) else 0.0,
        "rho_max": float(np.max(rho)) if len(rho) else None,
        "rho_max_le_1": bool(not len(rho) or np.max(rho) <= 1.0),
        "filtered_by_loss_mask_direction_count": int(filtered_loss_mask),
        "filtered_by_demo_chunk_direction_count": int(filtered_chunk),
        "cross_pairs_train": int(len(split["train_labels"])),
        "cross_pairs_heldout": int(len(split["heldout_labels"])),
        "heldout_source_nodes": int(len(heldout_nodes)),
        "cross_labels_above_own_fraction": float(np.mean(labels > own_labels)) if len(labels) else None,
        "zero_cross_label_count": int(np.count_nonzero(labels <= 0.0)),
        "label_difference_frames_absolute": _summary(label_frame_delta),
        "label_difference_rows_with_positive_labels": int(np.count_nonzero(positive_labels)),
        "outputs": {"bridge_edges": str(bridge_out), "cross_pairs": str(cross_out)},
    }


def check_e0() -> dict:
    from graphcritic.envs.robomimic import make_dqc_absorbing_goal_arrays
    from experiments.v21b_local_rate_graph import _graph_costs, _row_costs
    from graphcritic.envs.robomimic import load_robomimic_task

    if not (GATE_DIR / "g0.json").is_file() or not json.loads((GATE_DIR / "g0.json").read_text()).get("passed"):
        raise RuntimeError("G0 must pass before E0")
    with np.load(OUT_DIR / "bridge_edges.npz", allow_pickle=False) as source:
        edges = np.asarray(source["node_pairs"], dtype=np.int32)
        row_pairs = np.asarray(source["row_pairs"], dtype=np.int64)
        rho = np.asarray(source["rho"], dtype=np.float64)
    with np.load(OUT_DIR / "cross_pairs.npz", allow_pickle=False) as pairs:
        train_labels = np.asarray(pairs["train_labels"], dtype=np.float32)
        heldout_labels = np.asarray(pairs["heldout_labels"], dtype=np.float32)
        train_own = np.asarray(pairs["train_own_labels"], dtype=np.float32)
        heldout_own = np.asarray(pairs["heldout_own_labels"], dtype=np.float32)
        all_labels = np.concatenate((train_labels, heldout_labels))
        all_own = np.concatenate((train_own, heldout_own))
    data = load_robomimic_task(
        "square", "mh", ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5",
        cache_dir=ROOT / "outputs/robomimic/square_mh/v21er/cache/subset",
    )
    node_rows = np.load(GRAPH_DIR / "node_rows.npy", mmap_mode="r", allow_pickle=False)
    node_demos = np.load(GRAPH_DIR / "node_demos.npy", mmap_mode="r", allow_pickle=False)
    node_frames = np.asarray(node_rows, dtype=np.int64) - np.asarray(data.demo_offsets, dtype=np.int64)[node_demos]
    demo_nodes = [np.flatnonzero(node_demos == demo).astype(np.int64) for demo in range(len(data.demo_names))]
    graph = {"node_rows": node_rows, "node_frames": node_frames, "demo_nodes": demo_nodes}
    goals = np.asarray(make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)["goal_state_rows"], dtype=np.int64)
    node_cost, _ = _graph_costs(graph, edges, goals, data.demo_offsets, WINDOW, "local")
    _, costs = _row_costs(node_cost, graph, goals, data.demo_offsets, len(data.observations))
    costs32 = np.asarray(costs, dtype=np.float32)
    existing = np.load(GRAPH_DIR / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    same_inf = np.array_equal(np.isinf(costs32), np.isinf(existing))
    finite = np.isfinite(costs32) & np.isfinite(existing)
    finite_max = float(np.max(np.abs(costs32[finite].astype(np.float64) - existing[finite].astype(np.float64)))) if np.any(finite) else 0.0
    exact = bool(same_inf and finite_max == 0.0 and np.array_equal(costs32, existing))
    positive = (all_labels > 0) & (all_own > 0)
    frame_delta = np.abs(np.log(all_labels[positive].astype(np.float64) / all_own[positive].astype(np.float64)) / math.log(GAMMA))
    bridge_nodes = np.unique(edges.reshape(-1)) if len(edges) else np.empty(0, dtype=np.int32)
    result = {
        "passed": bool(exact and (not len(rho) or np.max(rho) <= 1.0)),
        "bridge_count": int(len(edges)), "bridge_nodes_with_at_least_one_edge": int(len(bridge_nodes)),
        "node_count": int(len(node_rows)), "bridge_node_fraction": float(len(bridge_nodes) / len(node_rows)),
        "cross_pairs_train": int(len(train_labels)), "cross_pairs_heldout": int(len(heldout_labels)),
        "cross_label_above_own_fraction": float(np.mean(all_labels > all_own)) if len(all_labels) else None,
        "cross_label_zero_count": int(np.count_nonzero(all_labels <= 0.0)),
        "label_difference_frames_absolute": _summary(frame_delta),
        "label_difference_rows_with_positive_labels": int(np.count_nonzero(positive)),
        "recomputed_cost_rows": int(len(costs32)), "existing_cost_rows": int(len(existing)),
        "recomputed_cost_sha256": None,
        "row_cost_max_abs_difference": finite_max,
        "infinite_cost_masks_equal": bool(same_inf),
        "row_cost_exact_equal": exact,
        "rho_max": float(np.max(rho)) if len(rho) else None,
        "rho_max_le_1": bool(not len(rho) or np.max(rho) <= 1.0),
        "bridge_edge_rows_shape": list(row_pairs.shape),
        "outputs": {"bridge_edges": str(OUT_DIR / "bridge_edges.npz"),
                    "cross_pairs": str(OUT_DIR / "cross_pairs.npz")},
    }
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    path = GATE_DIR / "e0.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not result["passed"]:
        raise RuntimeError(f"E0 failed: {result}")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "e0"))
    args = parser.parse_args()
    result = prepare() if args.stage == "prepare" else check_e0()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
