#!/usr/bin/env python3
"""Offline phase and shortcut-edge diagnostics for the Tool Hang PH graph."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE = Path.home() / ".robomimic/tool_hang/ph/low_dim_v15.hdf5"
EXPECTED_SOURCE_SHA256 = "c5cb01b119a109a3d4842ca515906e86f1f35a8ee1a333d22b3503c1a513a8f4"
GRAPH = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th_gc/graph"
OUT = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th_gc/diag_phase"
EDGE_FILE = GRAPH / "component_edges_upper.npy"
ROWS = 95_962
DEMOS = 200
WINDOW = 5
FLAG_OBJECT_INDICES = (42, 43)  # absolute observation indices 51, 52; object starts at 9
FLAG_NAMES = ("frame_is_assembled", "tool_on_frame")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def _repo_state() -> dict:
    repos = {
        "root": (ROOT, "v2.1t-th-gc"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    result = {}
    for name, (repo, expected_branch) in repos.items():
        branch = subprocess.check_output(
            ["git", "-C", str(repo), "branch", "--show-current"], text=True
        ).strip()
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"], text=True
        ).strip())
        result[name] = {
            "path": str(repo), "branch": branch or "detached", "head": head,
            "dirty": dirty, "expected_branch": expected_branch or "detached",
            "passed": not dirty and branch == expected_branch,
        }
    return result


def _dataset_layout():
    import h5py

    with h5py.File(SOURCE, "r") as source:
        names = sorted(source["data"].keys(), key=lambda name: int(name.removeprefix("demo_")))
        lengths = [int(source[f"data/{name}/actions"].shape[0]) for name in names]
        offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        first = source[f"data/{names[0]}"]
        obs_dim = sum(int(first[f"obs/{key}"].shape[-1]) for key in
                      ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"))
        action_dim = int(first["actions"].shape[-1])
        object_dim = int(first["obs/object"].shape[-1])
    return names, np.asarray(lengths, dtype=np.int64), offsets, obs_dim, action_dim, object_dim


def _input_check() -> dict:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    repos = _repo_state()
    if not all(row["passed"] for row in repos.values()):
        raise RuntimeError(f"repository start state failed: {repos}")
    expected = {
        "third_party/qc": "d2d6234",
        "third_party/fql": "e8cd16eb490332924dfa2492097219f181765933",
        "third_party/dqc": "f9ba3c7",
    }
    pointers = {}
    for path, prefix in expected.items():
        actual = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", f"HEAD:{path}"], text=True
        ).strip()
        pointers[path] = {"actual": actual, "expected_prefix": prefix,
                          "passed": actual.startswith(prefix)}
    if not all(row["passed"] for row in pointers.values()):
        raise RuntimeError(f"root submodule pointer mismatch: {pointers}")
    ancestor = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "eea8424", "HEAD"],
        check=False,
    ).returncode == 0
    if not ancestor:
        raise RuntimeError("root does not contain eea8424")
    digest = _sha256(SOURCE)
    names, lengths, offsets, obs_dim, action_dim, object_dim = _dataset_layout()
    if digest != EXPECTED_SOURCE_SHA256 or len(names) != DEMOS or int(offsets[-1]) != ROWS:
        raise RuntimeError(
            f"source mismatch sha={digest} demos={len(names)} rows={int(offsets[-1])}"
        )
    if (obs_dim, action_dim, object_dim) != (53, 7, 44):
        raise RuntimeError(f"dataset dimensions mismatch: {(obs_dim, action_dim, object_dim)}")
    required = (
        "cost_steps.npy", "node_rows.npy", "node_demos.npy", "node_cost_steps.npy",
        "row_cost_steps.npy", "local_radii.npy", "components.npy", "graph_gates.json",
    )
    shapes = {}
    for name in required:
        path = GRAPH / name
        _require_file(path)
        if path.suffix == ".npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            shapes[name] = {"shape": list(array.shape), "dtype": array.dtype.str}
    if shapes["cost_steps.npy"]["shape"] != [ROWS] or shapes["node_rows.npy"]["shape"] != [19_270]:
        raise RuntimeError(f"graph row/node shape mismatch: {shapes}")
    edges_present = EDGE_FILE.is_file()
    if edges_present:
        edges = np.load(EDGE_FILE, mmap_mode="r", allow_pickle=False)
        if edges.ndim != 2 or edges.shape[1] != 2:
            raise RuntimeError(f"edge array shape mismatch: {edges.shape}")
        shapes[EDGE_FILE.name] = {"shape": list(edges.shape), "dtype": edges.dtype.str}
    result = {
        "passed": True, "root_branch": "v2.1t-th-gc",
        "root_head": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "root_contains_eea8424": ancestor, "repositories": repos,
        "submodule_pointers": pointers,
        "source": {"path": str(SOURCE), "sha256": digest, "demos": len(names),
                   "rows": int(offsets[-1]), "observation_dim": obs_dim,
                   "action_dim": action_dim, "object_dim": object_dim,
                   "demo_names": names, "demo_lengths": lengths.tolist()},
        "graph_dir": str(GRAPH), "graph_shapes": shapes,
        "edge_file": {"path": str(EDGE_FILE), "exists": edges_present,
                      "source": "existing" if edges_present else "recomputed_in_diag_phase"},
        "observation_names_from_E2": {
            "obs_51": FLAG_NAMES[0], "obs_52": FLAG_NAMES[1],
            "hdf5_object_indices": list(FLAG_OBJECT_INDICES),
        },
    }
    _write_json(OUT / "input_check.json", result)
    return result


def _require_stage(name: str) -> dict:
    path = OUT / f"{name}.json"
    _require_file(path)
    result = json.loads(path.read_text(encoding="utf-8"))
    if not result.get("passed", True):
        raise RuntimeError(f"required stage did not pass: {path}")
    return result


def _phase_progress() -> dict:
    import h5py

    _require_stage("input_check")
    names, lengths, offsets, *_ = _dataset_layout()
    row_path = OUT / "row_phase.npy"
    node_path = OUT / "node_phase.npy"
    for path in (row_path, node_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite diagnostic array: {path}")
    row_phase = np.lib.format.open_memmap(
        row_path, mode="w+", dtype=np.float32, shape=(ROWS, 2)
    )
    value_counts = [Counter(), Counter()]
    nonbinary_counts = [Counter(), Counter()]
    first_frames = [[], []]
    first_rows = [[], []]
    reversions = [{"demos": 0, "transitions_1_to_0": 0},
                  {"demos": 0, "transitions_1_to_0": 0}]
    per_demo = []
    with h5py.File(SOURCE, "r") as source:
        for demo_id, (name, lo_raw, hi_raw) in enumerate(zip(names, offsets[:-1], offsets[1:])):
            lo, hi = int(lo_raw), int(hi_raw)
            obj = source[f"data/{name}/obs/object"]
            if obj.shape[1] != 44:
                raise RuntimeError(f"{name} object dimension changed: {obj.shape}")
            values = np.asarray(obj[:, FLAG_OBJECT_INDICES[0]:FLAG_OBJECT_INDICES[1] + 1],
                                 dtype=np.float32)
            if values.shape != (hi - lo, 2):
                raise RuntimeError(f"{name} phase value shape mismatch: {values.shape}")
            row_phase[lo:hi] = values
            demo_result = {"demo": name, "length": int(hi - lo), "flags": {}}
            for flag_id, flag_name in enumerate(FLAG_NAMES):
                column = values[:, flag_id]
                counts = Counter(float(x) for x in column.tolist())
                value_counts[flag_id].update(counts)
                nonbinary = column[(column != 0.0) & (column != 1.0)]
                nonbinary_counts[flag_id].update(float(x) for x in nonbinary.tolist())
                on = np.flatnonzero(column == 1.0)
                first_frame = int(on[0]) if len(on) else None
                if first_frame is not None:
                    first_frames[flag_id].append(first_frame)
                    first_rows[flag_id].append(first_frame / int(hi - lo))
                    after = column[first_frame + 1:]
                    before = column[first_frame:-1]
                    returns = int(np.count_nonzero((before == 1.0) & (after == 0.0)))
                    if returns:
                        reversions[flag_id]["demos"] += 1
                        reversions[flag_id]["transitions_1_to_0"] += returns
                else:
                    returns = 0
                demo_result["flags"][flag_name] = {
                    "first_1_frame": first_frame,
                    "first_1_frame_over_demo_length": (
                        first_frame / int(hi - lo) if first_frame is not None else None
                    ),
                    "returns_to_0_after_first_1": returns,
                }
            per_demo.append(demo_result)
    row_phase.flush()
    node_rows = np.load(GRAPH / "node_rows.npy", mmap_mode="r", allow_pickle=False)
    node_phase = np.lib.format.open_memmap(
        node_path, mode="w+", dtype=np.float32, shape=(len(node_rows), 2)
    )
    for lo in range(0, len(node_rows), 4096):
        hi = min(len(node_rows), lo + 4096)
        node_phase[lo:hi] = row_phase[node_rows[lo:hi]]
    node_phase.flush()
    node_counts = Counter((float(phase[0]), float(phase[1])) for phase in np.asarray(node_phase))
    indicators = {}
    for flag_id, name in enumerate(FLAG_NAMES):
        values = value_counts[flag_id]
        fractions = first_rows[flag_id]
        indicators[name] = {
            "value_counts": [{"value": value, "count": count}
                             for value, count in sorted(values.items())],
            "nonbinary_count": int(sum(nonbinary_counts[flag_id].values())),
            "nonbinary_value_counts": [{"value": value, "count": count}
                                       for value, count in sorted(nonbinary_counts[flag_id].items())],
            "demos_with_first_1": len(first_frames[flag_id]),
            "demos_without_1": DEMOS - len(first_frames[flag_id]),
            "first_1_frame_p10_p50_p90": (
                [float(x) for x in np.quantile(first_frames[flag_id], [.1, .5, .9])]
                if first_frames[flag_id] else [None, None, None]
            ),
            "first_1_frame_over_demo_length_p10_p50_p90": (
                [float(x) for x in np.quantile(fractions, [.1, .5, .9])]
                if fractions else [None, None, None]
            ),
            "reversion_after_first_1": reversions[flag_id],
        }
    result = {
        "passed": True, "indicators": indicators,
        "nodes": {"count": int(len(node_rows)),
                  "phase_combination_counts": [
                      {"obs_51": key[0], "obs_52": key[1], "count": count}
                      for key, count in sorted(node_counts.items())
                  ]},
        "per_demo": per_demo,
        "arrays": {"row_phase": str(row_path), "node_phase": str(node_path)},
    }
    _write_json(OUT / "progress.json", result)
    del row_phase, node_phase
    return result


def _graph_arrays():
    node_rows = np.load(GRAPH / "node_rows.npy", mmap_mode="r", allow_pickle=False)
    node_demos = np.load(GRAPH / "node_demos.npy", mmap_mode="r", allow_pickle=False)
    return node_rows, node_demos


class _NoopWatch:
    def set_counts(self, **kwargs) -> None:
        pass

    def check(self) -> None:
        pass


def _dataset_goals():
    import h5py

    names, lengths, offsets, *_ = _dataset_layout()
    goals = np.empty(DEMOS, dtype=np.int64)
    with h5py.File(SOURCE, "r") as source:
        for i, name in enumerate(names):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            rewards = np.asarray(source[f"data/{name}/rewards"], dtype=np.float32).reshape(-1)
            hits = np.flatnonzero(rewards > 0.0)
            goals[i] = lo + (min(int(hits[0]) + 1, hi - lo) if len(hits) else hi - lo)
    return goals


def _cost_graph_dict(node_rows, node_demos, offsets):
    return {
        "node_rows": node_rows,
        "node_demos": node_demos,
        "node_frames": np.asarray(node_rows, dtype=np.int64)
        - offsets[np.asarray(node_demos, dtype=np.int64)],
        "demo_nodes": [np.flatnonzero(node_demos == i).astype(np.int64) for i in range(DEMOS)],
    }


def _edge_array():
    """Use saved edges, or reproduce them in diag_phase without touching graph/."""
    if EDGE_FILE.is_file():
        return np.load(EDGE_FILE, mmap_mode="r", allow_pickle=False), "existing"
    from experiments import v21b_local_rate_graph as local
    from experiments import v21t_th_gc as graph_source

    _require_stage("input_check")
    _require_stage("progress")
    node_rows, node_demos = _graph_arrays()
    offsets = _dataset_layout()[2]
    graph = {
        "node_rows": node_rows, "node_demo": node_demos,
        "node_frames": np.asarray(node_rows, dtype=np.int64)
        - offsets[np.asarray(node_demos, dtype=np.int64)],
        "components": np.load(GRAPH / "components.npy", mmap_mode="r", allow_pickle=False),
        "radii": np.load(GRAPH / "local_radii.npy", mmap_mode="r", allow_pickle=False),
        "f": None, "tau_f": None, "node_skill": np.zeros(len(node_rows), dtype=np.int8),
        "delta": None, "tree": None,
    }
    recompute_dir = OUT / "recomputed_edges"
    recompute_dir.mkdir(parents=True, exist_ok=False)
    scan = local._scan_edges(
        "tool_hang", graph, recompute_dir, _NoopWatch(),
        component_spec=graph_source.COMPONENT_SPEC,
        include_gsr_diagnostic=False, include_motion_stats=False,
    )
    edges = scan["component_edges"]
    same = int(scan["pair_scan"]["accepted_same_demo_nonadjacent"])
    cross = int(scan["pair_scan"]["accepted_cross_demo"])
    if len(edges) != 2_192 or same != 1_127 or cross != 1_065:
        raise RuntimeError(f"recomputed edge count mismatch: all={len(edges)} same={same} cross={cross}")
    goals = _dataset_goals()
    minimal_graph = _cost_graph_dict(node_rows, node_demos, offsets)
    node_cost, _ = local._graph_costs(minimal_graph, edges, goals, offsets, WINDOW, "local")
    _, row_cost = local._row_costs(node_cost, minimal_graph, goals, offsets, ROWS)
    stored = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    max_diff = float(np.max(np.abs(np.asarray(row_cost) - np.asarray(stored, dtype=np.float64))))
    if max_diff != 0.0:
        raise RuntimeError(f"recomputed row C differs from cost_steps.npy: max={max_diff}")
    out_path = recompute_dir / "component_edges_upper.npy"
    np.save(out_path, np.asarray(edges, dtype=np.int32), allow_pickle=False)
    return np.load(out_path, mmap_mode="r", allow_pickle=False), "recomputed_in_diag_phase"


def _edge_stage() -> dict:
    _require_stage("input_check")
    _require_stage("progress")
    from experiments import v21t_th_gc as graph_source

    edges, edge_source = _edge_array()
    node_rows, node_demos = _graph_arrays()
    node_phase = np.load(OUT / "node_phase.npy", mmap_mode="r", allow_pickle=False)
    components = np.load(GRAPH / "components.npy", mmap_mode="r", allow_pickle=False)
    radii = np.load(GRAPH / "local_radii.npy", mmap_mode="r", allow_pickle=False)
    edge_copy = np.asarray(edges, dtype=np.int32)
    u, v = edge_copy[:, 0], edge_copy[:, 1]
    distances = graph_source._distances(components, u, v)
    ratios = distances / np.minimum(radii[u], radii[v])
    rho = np.max(ratios, axis=1)
    limiting = np.argmax(ratios, axis=1).astype(np.int16)
    flags_differ = node_phase[u] != node_phase[v]
    d51 = flags_differ[:, 0]
    d52 = flags_differ[:, 1]
    subtype = np.full(len(edges), "same_stage", dtype=object)
    subtype[d51 & ~d52] = "obs51_only"
    subtype[~d51 & d52] = "obs52_only"
    subtype[d51 & d52] = "both"
    cross_demo = node_demos[u] != node_demos[v]
    component_names = list(graph_source.COMPONENT_NAMES)
    cells = {}
    for relation_name, relation_mask in (("within_demo", ~cross_demo), ("cross_demo", cross_demo)):
        cells[relation_name] = {}
        for cell_name, cell_mask in (
            ("same_stage", subtype == "same_stage"),
            ("different_stage", subtype != "same_stage"),
            ("obs51_only", subtype == "obs51_only"),
            ("obs52_only", subtype == "obs52_only"),
            ("both", subtype == "both"),
        ):
            mask = relation_mask & cell_mask
            limiter_counts = np.bincount(limiting[mask], minlength=len(component_names))
            cells[relation_name][cell_name] = {
                "edge_count": int(np.count_nonzero(mask)),
                "rho_p50": float(np.median(rho[mask])) if np.any(mask) else None,
                "rho_argmax_component_counts": {
                    name: int(limiter_counts[i]) for i, name in enumerate(component_names)
                },
            }
    phase_kind_ids = np.asarray(
        [0 if name == "same_stage" else 1 if name == "obs51_only" else
         2 if name == "obs52_only" else 3 for name in subtype], dtype=np.int8
    )
    metrics_path = OUT / "edge_diagnostics.npz"
    if metrics_path.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic array: {metrics_path}")
    np.savez_compressed(metrics_path, edges=edge_copy, rho=rho.astype(np.float64),
                        limiting_component=limiting, phase_kind=phase_kind_ids)
    result = {
        "passed": True, "edge_source": edge_source,
        "edge_count": int(len(edges)),
        "edge_count_within_demo": int(np.count_nonzero(~cross_demo)),
        "edge_count_cross_demo": int(np.count_nonzero(cross_demo)),
        "rho_p50_all": float(np.median(rho)) if len(rho) else None,
        "rho_argmax_component_counts_all": {
            name: int(value) for name, value in zip(
                component_names, np.bincount(limiting, minlength=len(component_names))
            )
        },
        "cells": cells, "edge_diagnostics": str(metrics_path),
        "component_names": component_names,
    }
    _write_json(OUT / "edges.json", result)
    return result


def _path_stage() -> dict:
    _require_stage("edges")
    from scipy.sparse.csgraph import dijkstra
    from experiments import v21b_local_rate_graph as local

    node_rows, node_demos = _graph_arrays()
    offsets = _dataset_layout()[2]
    goals = _dataset_goals()
    edges_data = np.load(OUT / "edge_diagnostics.npz", allow_pickle=False)
    edges = edges_data["edges"]
    edge_lookup = {tuple(map(int, pair)): i for i, pair in enumerate(edges.tolist())}
    node_phase = np.load(OUT / "node_phase.npy", mmap_mode="r", allow_pickle=False)
    graph = _cost_graph_dict(node_rows, node_demos, offsets)
    node_cost, matrix = local._graph_costs(graph, edges, goals, offsets, WINDOW, "local")
    super_goal = len(node_rows)
    distances, predecessors = dijkstra(
        matrix, directed=True, indices=super_goal, return_predecessors=True
    )
    stored_node_cost = np.load(GRAPH / "node_cost_steps.npy", mmap_mode="r", allow_pickle=False)
    max_cost_error = float(np.max(np.abs(np.asarray(node_cost) -
                                         np.asarray(stored_node_cost, dtype=np.float64))))
    rho = edges_data["rho"]
    limiting = edges_data["limiting_component"]
    component_names = json.loads((OUT / "edges.json").read_text())["component_names"]
    used_diff_counts = Counter()
    per_demo = []
    for demo_id in range(DEMOS):
        ids = graph["demo_nodes"][demo_id]
        start = int(ids[0])
        current = start
        augmented_count = 0
        different_count = 0
        guard = 0
        while current != super_goal:
            next_node = int(predecessors[current])
            if next_node < 0:
                raise RuntimeError(f"no predecessor route to goal for demo {demo_id}")
            if next_node != super_goal:
                pair = (min(current, next_node), max(current, next_node))
                edge_id = edge_lookup.get(pair)
                if edge_id is not None:
                    augmented_count += 1
                    if not np.array_equal(node_phase[current], node_phase[next_node]):
                        different_count += 1
                        used_diff_counts[edge_id] += 1
            current = next_node
            guard += 1
            if guard > len(node_rows) + 1:
                raise RuntimeError(f"predecessor cycle for demo {demo_id}")
        length = int(offsets[demo_id + 1] - offsets[demo_id])
        c_start = float(stored_node_cost[start])
        per_demo.append({
            "demo": f"demo_{demo_id}", "start_node": start,
            "start_row": int(node_rows[start]), "start_frame": 0,
            "path_augmented_edge_count": augmented_count,
            "path_different_stage_edge_count": different_count,
            "C_start": c_start, "demo_length": length,
            "C_start_over_demo_length": c_start / length,
        })
    used_augmented = [row for row in per_demo if row["path_augmented_edge_count"] > 0]
    used_different = [row for row in per_demo if row["path_different_stage_edge_count"] > 0]
    top_ids = sorted(used_diff_counts, key=lambda idx: (-used_diff_counts[idx],
                                                        int(edges[idx, 0]), int(edges[idx, 1])))[:10]
    top_edges = []
    for edge_id in top_ids:
        a, b = map(int, edges[edge_id])
        top_edges.append({
            "edge_id": int(edge_id), "used_path_count": int(used_diff_counts[edge_id]),
            "endpoint_a": {"demo": f"demo_{int(node_demos[a])}",
                           "frame": int(node_rows[a] - offsets[int(node_demos[a])]),
                           "stage": [float(x) for x in node_phase[a]]},
            "endpoint_b": {"demo": f"demo_{int(node_demos[b])}",
                           "frame": int(node_rows[b] - offsets[int(node_demos[b])]),
                           "stage": [float(x) for x in node_phase[b]]},
            "rho": float(rho[edge_id]),
            "rho_limiting_component": component_names[int(limiting[edge_id])],
        })
    result = {
        "passed": True, "demos": DEMOS, "dijkstra_cost_max_abs_vs_saved_node_C": max_cost_error,
        "paths_using_one_or_more_augmented_edges": len(used_augmented),
        "paths_using_one_or_more_different_stage_edges": len(used_different),
        "C_start_over_demo_length_median_with_augmented_edge": (
            float(np.median([r["C_start_over_demo_length"] for r in used_augmented]))
            if used_augmented else None
        ),
        "C_start_over_demo_length_median_with_different_stage_edge": (
            float(np.median([r["C_start_over_demo_length"] for r in used_different]))
            if used_different else None
        ),
        "per_demo": per_demo, "top_10_different_stage_edges": top_edges,
    }
    _write_json(OUT / "paths.json", result)
    return result


def _advantages(offsets, costs):
    row_count = len(costs)
    row = np.arange(row_count, dtype=np.int64)
    ends = np.empty(row_count, dtype=np.int64)
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        ends[int(lo):int(hi)] = int(hi) - 1
    end_row = np.minimum(row + WINDOW, ends)
    cost64 = np.asarray(costs, dtype=np.float64)
    return cost64 - ((end_row - row).astype(np.float64) + cost64[end_row])


def _graph_comparison(name, node_cost, row_cost, node_rows, node_demos,
                      node_phase, offsets, goals, edges):
    cost0_nodes = np.maximum(0, goals[np.asarray(node_demos, dtype=np.int64)] -
                             np.asarray(node_rows, dtype=np.int64))
    shortening = cost0_nodes - np.asarray(node_cost, dtype=np.float64)
    shortened = shortening > 1e-8
    starts = []
    for demo_id in range(DEMOS):
        start = int(np.flatnonzero(node_demos == demo_id)[0])
        length = int(offsets[demo_id + 1] - offsets[demo_id])
        starts.append(float(node_cost[start]) / length)
    advantages = _advantages(offsets, row_cost)
    cross = np.asarray(node_demos[edges[:, 0]]) != np.asarray(node_demos[edges[:, 1]])
    phase_rows = {}
    categories = sorted({(float(x[0]), float(x[1])) for x in np.asarray(node_phase)})
    for phase in categories:
        mask = (node_phase[:, 0] == phase[0]) & (node_phase[:, 1] == phase[1])
        short = shortening[mask]
        positive = short > 1e-8
        phase_rows[f"{phase[0]},{phase[1]}"] = {
            "nodes": int(np.count_nonzero(mask)),
            "C_lt_C0_fraction": float(np.mean(positive)) if np.any(mask) else None,
            "shortening_p50": float(np.median(short[positive])) if np.any(positive) else None,
            "shortened_nodes": int(np.count_nonzero(positive)),
        }
    return {
        "graph": name, "edge_count": int(len(edges)),
        "edge_count_within_demo": int(np.count_nonzero(~cross)),
        "edge_count_cross_demo": int(np.count_nonzero(cross)),
        "node_C_lt_C0_fraction": float(np.mean(shortened)),
        "node_shortening_p50_p90": (
            [float(x) for x in np.quantile(shortening[shortened], [.5, .9])]
            if np.any(shortened) else [None, None]
        ),
        "node_shortened_count": int(np.count_nonzero(shortened)),
        "C_start_over_demo_length_median": float(np.median(starts)),
        "all_rows_A_zero_fraction": float(np.mean(advantages == 0.0)),
        "node_phase": phase_rows,
        "arrays": {"node_cost": str(OUT / f"{name}_node_cost.npy"),
                   "row_cost": str(OUT / f"{name}_cost_steps.npy")},
    }


def _counterfactual_stage() -> dict:
    _require_stage("edges")
    from experiments import v21b_local_rate_graph as local

    node_rows, node_demos = _graph_arrays()
    offsets = _dataset_layout()[2]
    goals = _dataset_goals()
    phases = np.load(OUT / "node_phase.npy", mmap_mode="r", allow_pickle=False)
    edges_data = np.load(OUT / "edge_diagnostics.npz", allow_pickle=False)
    edges = edges_data["edges"]
    equal_phase = np.all(phases[edges[:, 0]] == phases[edges[:, 1]], axis=1)
    retained = np.asarray(edges[equal_phase], dtype=np.int32)
    graph = _cost_graph_dict(node_rows, node_demos, offsets)
    filtered_node_cost, _ = local._graph_costs(graph, retained, goals, offsets, WINDOW, "local")
    _, filtered_row_cost = local._row_costs(filtered_node_cost, graph, goals, offsets, ROWS)
    filtered_node_path = OUT / "without_different_stage_node_cost.npy"
    filtered_row_path = OUT / "without_different_stage_cost_steps.npy"
    reused_arrays = filtered_node_path.exists() or filtered_row_path.exists()
    if reused_arrays:
        if not (filtered_node_path.is_file() and filtered_row_path.is_file()):
            raise FileExistsError("incomplete counterfactual cost array pair")
        old_node = np.load(filtered_node_path, mmap_mode="r", allow_pickle=False)
        old_rows = np.load(filtered_row_path, mmap_mode="r", allow_pickle=False)
        if not np.array_equal(old_node, np.asarray(filtered_node_cost, dtype=np.float32)):
            raise RuntimeError("existing counterfactual node C differs from recomputed node C")
        if not np.array_equal(old_rows, np.asarray(filtered_row_cost, dtype=np.float32)):
            raise RuntimeError("existing counterfactual row C differs from recomputed row C")
    else:
        np.save(filtered_node_path, np.asarray(filtered_node_cost, dtype=np.float32), allow_pickle=False)
        np.save(filtered_row_path, np.asarray(filtered_row_cost, dtype=np.float32), allow_pickle=False)
    original_node = np.load(GRAPH / "node_cost_steps.npy", mmap_mode="r", allow_pickle=False)
    original_rows = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    original_graph = _graph_comparison(
        "original", original_node, original_rows, node_rows, node_demos,
        phases, offsets, goals, np.asarray(edges, dtype=np.int32),
    )
    filtered_graph = _graph_comparison(
        "without_different_stage", filtered_node_cost, filtered_row_cost,
        node_rows, node_demos, phases, offsets, goals, retained,
    )
    result = {
        "passed": True,
        "rule": "only augmented edges whose endpoint obs_51/obs_52 values differ are removed",
        "removed_edges": int(len(edges) - len(retained)),
        "retained_edges": int(len(retained)),
        "reused_existing_cost_arrays_after_prior_attempt": reused_arrays,
        "graphs": {"original": original_graph, "without_different_stage": filtered_graph},
    }
    _write_json(OUT / "counterfactual.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("input", "progress", "edges", "paths", "counterfactual"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stages = {
        "input": _input_check, "progress": _phase_progress, "edges": _edge_stage,
        "paths": _path_stage, "counterfactual": _counterfactual_stage,
    }
    result = stages[args.stage]()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result.get("passed", True) else 4


if __name__ == "__main__":
    raise SystemExit(main())
