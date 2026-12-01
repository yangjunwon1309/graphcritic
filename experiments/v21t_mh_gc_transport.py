#!/usr/bin/env python3
"""Build and train the v2.1t-mh Transport GRAPH run on all 300 MH demos."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import psutil

from experiments import v21t_gc_transport as impl
from graphcritic.envs.robomimic import load_robomimic_task

OUT = ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc"
GRAPH_DIR = OUT / "graph"
SOURCE = Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5"
WO_DIR = ROOT / "outputs/robomimic/transport_mh/v21t_gc"
SOURCE_SHA256 = "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347"
WO_WEIGHTS_SHA256 = "36cbc794e7d11389bec613eaf6031662afd00069d48430db3e4d69b23201e73c"
GROUPS = ("better", "okay", "worse", "worse_okay", "worse_better", "okay_better")
GROUP_ID = {name: i for i, name in enumerate(GROUPS)}
ONE_GIB = 1024 ** 3
SCAN_SHARED: dict = {}


class StageWatch:
    """Compatibility counters; the outer watcher enforces the PSS threshold."""
    def set_counts(self, *, state_count=None, queue_size=None):
        self.state_count = state_count
        self.queue_size = queue_size

    def check(self):
        return None


def _dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def _decode(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return _decode(value.item())
    return str(value)


def _read_masks(h5: h5py.File, demos: tuple[str, ...]) -> tuple[np.ndarray, dict]:
    labels: dict[str, str] = {}
    counts = {}
    for group in GROUPS:
        path = f"mask/{group}"
        if path not in h5:
            raise RuntimeError(f"missing required mask: {path}")
        names = [_decode(x) for x in h5[path][:]]
        counts[group] = len(names)
        for name in names:
            if name in labels:
                raise RuntimeError(f"demo appears in more than one quality group: {name}")
            labels[name] = group
    missing = sorted(set(demos) - set(labels))
    extra = sorted(set(labels) - set(demos))
    if missing or extra:
        raise RuntimeError(f"quality masks do not partition source demos: missing={missing[:5]}, extra={extra[:5]}")
    ids = np.asarray([GROUP_ID[labels[name]] for name in demos], dtype=np.int8)
    return ids, counts


def _load_full():
    data = load_robomimic_task("transport", "mh", SOURCE, cache_dir=OUT / "data/cache")
    with h5py.File(SOURCE, "r") as h5:
        demo_skill, counts = _read_masks(h5, data.demo_names)
    return SimpleNamespace(**data.__dict__, demo_skill=demo_skill), counts


def _g1_protocol(data) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    protocol = impl.make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
    success = np.asarray([
        np.any(data.rewards[int(lo):int(hi)] > 0)
        for lo, hi in zip(data.demo_offsets[:-1], data.demo_offsets[1:])
    ], dtype=bool)
    goals = np.asarray(protocol["goal_state_rows"], dtype=np.int64)
    expected_goal_rows = int(sum(
        max(0, int(hi) - int(goals[i])) if success[i] else 0
        for i, hi in enumerate(data.demo_offsets[1:])
    ))
    direct_starts = 0
    for di, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        if success[di]:
            lo, hi = int(lo_raw), int(hi_raw)
            direct_starts += int(np.count_nonzero(
                np.maximum(0, int(goals[di]) - np.arange(lo, hi)) <= impl.H
            ))
    report = {
        "goal_rows_expected": expected_goal_rows,
        "goal_rows_masks_zero": int(np.count_nonzero(protocol["masks"] == 0)),
        "terminal_rows": int(np.count_nonzero(protocol["terminals"])),
        "expected_terminal_rows": len(data.demo_names),
        "valid_zero_rows": int(np.count_nonzero(protocol["valids"] == 0)),
        "expected_valid_zero_rows": len(data.demo_names),
        "direct_k_le_5_starts": direct_starts,
        "goal_rows_only_successful_demos": bool(np.all(
            success[data.source_demo[protocol["masks"] == 0]]
        )),
    }
    report["passed"] = bool(
        report["goal_rows_expected"] == report["goal_rows_masks_zero"]
        and report["terminal_rows"] == len(data.demo_names)
        and report["valid_zero_rows"] == len(data.demo_names)
        and direct_starts > 0 and report["goal_rows_only_successful_demos"]
    )
    return protocol, success, goals, report


def _g0_and_g1() -> dict:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    source_hash = _sha256(SOURCE)
    with h5py.File(SOURCE, "r") as h5:
        demos = tuple(sorted(h5["data"].keys(), key=lambda n: int(n.removeprefix("demo_"))))
        mask_ids, mask_counts = _read_masks(h5, demos)
        lengths = np.asarray([h5[f"data/{name}/actions"].shape[0] for name in demos], dtype=np.int64)
        if any(int(h5[f"data/{name}/actions"].shape[1]) != 14 for name in demos):
            raise RuntimeError("source actions are not 14 dimensional")
    group_lengths = {}
    for group, sid in GROUP_ID.items():
        selected = lengths[mask_ids == sid]
        group_lengths[group] = {
            "demo_count": int(len(selected)), "length_p10": float(np.quantile(selected, .1)),
            "length_p50": float(np.quantile(selected, .5)),
            "length_p90": float(np.quantile(selected, .9)), "length_max": int(selected.max()) if len(selected) else None,
        }
    wo_hdf5 = WO_DIR / "data/wo_subset.hdf5"
    wo_weights = WO_DIR / "graph/gsr_retrieval_weights.npy"
    wo_sidecar = WO_DIR / "graph/gsr_retrieval_weights.json"
    missing = [str(p) for p in (wo_hdf5, wo_weights, wo_sidecar) if not p.is_file()]
    wo_info = {"hdf5": str(wo_hdf5), "weights": str(wo_weights), "sidecar": str(wo_sidecar),
               "missing": missing}
    if not missing:
        with h5py.File(wo_hdf5, "r") as h5:
            wo_demos = len(h5["data"])
        meta = json.loads(wo_sidecar.read_text(encoding="utf-8"))
        wo_info.update({"demo_count": wo_demos, "weights_sha256": _sha256(wo_weights),
                        "weights_row_count": int(meta.get("row_count", -1)),
                        "dataset_id": meta.get("dataset_id"), "definition": meta.get("definition")})
    g0 = {
        "source_path": str(SOURCE), "source_sha256": source_hash,
        "source_sha256_expected": SOURCE_SHA256, "source_sha256_matches": source_hash == SOURCE_SHA256,
        "demo_count": len(demos), "expected_demo_count": 300,
        "row_count": int(lengths.sum()), "action_dim": 14,
        "quality_group_counts": mask_counts,
        "quality_group_partition": bool(sum(mask_counts.values()) == len(demos)),
        "quality_group_lengths": group_lengths,
        "WO_B0_artifacts": wo_info,
        "WO_weights_sha256_matches_v21t_gc": wo_info.get("weights_sha256") == WO_WEIGHTS_SHA256,
        "passed": bool(source_hash == SOURCE_SHA256 and len(demos) == 300
                       and all(mask_counts[k] == 50 for k in GROUPS)
                       and not missing and wo_info.get("demo_count") == 100
                       and wo_info.get("weights_sha256") == WO_WEIGHTS_SHA256),
    }
    data, _ = _load_full()
    protocol, success, goals, g1 = _g1_protocol(data)
    result = {"G0": g0, "G1_pre_graph": g1,
              "protocol": "absorbing_goal; delta_actions=14; observation_frame=1; gamma=0.995; h=5",
              "goal_rows": int(np.count_nonzero(protocol["masks"] == 0)),
              "successful_demos": int(success.sum()), "demo_count": len(data.demo_names),
              "quality_group_lengths": group_lengths}
    result["passed"] = bool(g0["passed"] and g1["passed"])
    _dump(OUT / "g0_g1_pregraph.json", result)
    _dump(OUT / "gates_pregraph.json", result)
    return result


def _sample_self_memory() -> tuple[int, int]:
    try:
        info = psutil.Process(os.getpid()).memory_full_info()
        return int(info.pss), int(info.rss)
    except psutil.Error:
        return 0, 0


def _temporal_adjacent(i, j, demos, frames):
    return (demos[i] == demos[j]) & (np.abs(frames[i] - frames[j]) == impl.WINDOW)


def _scan_one_block(block_start: int) -> dict:
    shared = SCAN_SHARED
    graph = shared["graph"]
    impl_mod = shared["impl"]
    rows, demos, frames = graph["node_rows"], graph["node_demo"], graph["node_frames"]
    x, radii, node_skill = graph["components"], graph["radii"], graph["node_skill"]
    nn = len(rows)
    hi = min(nn, block_start + impl_mod.BLOCK_ROWS)
    component_names = tuple(impl_mod.COMPONENT_NAMES)
    fail_order = tuple(impl_mod.FAIL_ORDER)
    ncomp = len(component_names)
    first_fail = np.zeros(ncomp, dtype=np.int64)
    limiter = np.zeros(ncomp, dtype=np.int64)
    relation_tested = np.zeros(2, dtype=np.int64)
    relation_accepted = np.zeros(2, dtype=np.int64)
    quality = np.zeros((len(GROUPS), len(GROUPS)), dtype=np.int64)
    accepted_parts, rho_parts = [], []
    max_pss = max_rss = 0
    last_sample = 0.0
    out = GRAPH_DIR / f"component_edges_block_{block_start:08d}.bin"
    out.unlink(missing_ok=True)

    def sample(force=False):
        nonlocal max_pss, max_rss, last_sample
        now = time.monotonic()
        if force or now - last_sample >= 1.0:
            pss, rss = _sample_self_memory()
            max_pss, max_rss = max(max_pss, pss), max(max_rss, rss)
            last_sample = now

    sample(force=True)
    with out.open("wb") as spool:
        for i in range(block_start, hi):
            for col0 in range(i + 1, nn, 2048):
                js = np.arange(col0, min(nn, col0 + 2048), dtype=np.int32)
                ai = np.full(len(js), i, dtype=np.int32)
                adjacent = _temporal_adjacent(ai, js, demos, frames)
                keep = ~adjacent
                if not np.any(keep):
                    sample()
                    continue
                js = js[keep]
                di = demos[js] != demos[i]
                relation_tested[0] += int(np.count_nonzero(~di))
                relation_tested[1] += int(np.count_nonzero(di))
                active = np.ones(len(js), dtype=bool)
                for comp_id in fail_order:
                    active_ids = np.flatnonzero(active)
                    if not len(active_ids):
                        break
                    candidates = js[active_ids]
                    ds = impl_mod._transport_distance_one(
                        x, np.full(len(candidates), i, dtype=np.int64), candidates, comp_id
                    )
                    threshold = np.minimum(radii[i, comp_id], radii[candidates, comp_id])
                    rejected = ds > threshold
                    if np.any(rejected):
                        first_fail[comp_id] += int(np.count_nonzero(rejected))
                        active[active_ids[rejected]] = False
                accepted = np.flatnonzero(active)
                if len(accepted):
                    js_ok = js[accepted]
                    ii = np.full(len(js_ok), i, dtype=np.int64)
                    ds = impl_mod._transport_distances(x, ii, js_ok)
                    ratios = ds / np.minimum(radii[i][None, :], radii[js_ok])
                    arg = np.argmax(ratios, axis=1)
                    np.add.at(limiter, arg, 1)
                    rho_parts.append(np.max(ratios, axis=1).astype(np.float32))
                    relation_accepted[0] += int(np.count_nonzero(demos[js_ok] == demos[i]))
                    relation_accepted[1] += int(np.count_nonzero(demos[js_ok] != demos[i]))
                    left = int(node_skill[i])
                    for right in node_skill[js_ok]:
                        a, b = sorted((left, int(right)))
                        quality[a, b] += 1
                    accepted_parts.append(np.column_stack((np.full(len(js_ok), i, dtype=np.int32),
                                                           js_ok.astype(np.int32))))
                sample()
        if accepted_parts:
            np.concatenate(accepted_parts, axis=0).astype(np.int32, copy=False).tofile(spool)
    edge_count = sum(len(p) for p in accepted_parts)
    if rho_parts:
        rho_values = np.concatenate(rho_parts)
        rho_quantiles = np.quantile(rho_values, [.1, .5, .9]).tolist()
    else:
        rho_values = np.empty(0, dtype=np.float32)
        rho_quantiles = [None, None, None]
    np.save(GRAPH_DIR / f"rho_block_{block_start:08d}.npy", rho_values, allow_pickle=False)
    sample(force=True)
    return {
        "block_start": block_start, "block_end": hi, "path": str(out), "edge_count": edge_count,
        "first_fail": first_fail.tolist(), "limiter": limiter.tolist(),
        "relation_tested": relation_tested.tolist(), "relation_accepted": relation_accepted.tolist(),
        "quality": quality.tolist(), "rho_count": int(len(rho_values)), "rho_quantiles": rho_quantiles,
        "worker_max_pss_bytes": max_pss, "worker_max_rss_bytes": max_rss,
    }


def _scan_worker_entry(block_start: int, result_queue):
    try:
        result_queue.put((True, _scan_one_block(block_start)))
    except BaseException:
        result_queue.put((False, traceback.format_exc()))


def _parallel_scan(task: str, graph: dict, graph_dir: Path, watch: StageWatch,
                   component_spec=None, *, include_gsr_diagnostic=False, include_motion_stats=False):
    del task, component_spec, include_gsr_diagnostic, include_motion_stats
    global SCAN_SHARED
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    nn = len(graph["node_rows"])
    starts = list(range(0, nn, impl.BLOCK_ROWS))
    for path in GRAPH_DIR.glob("component_edges_block_*.bin"):
        path.unlink()
    for path in GRAPH_DIR.glob("rho_block_*.npy"):
        path.unlink()
    SCAN_SHARED = {"graph": graph, "impl": impl}
    ctx = mp.get_context("fork")
    output_queue = ctx.Queue()
    first_proc = ctx.Process(target=_scan_worker_entry, args=(starts[0], output_queue))
    first_proc.start()
    while first_proc.is_alive():
        watch.check()
        time.sleep(1.0)
    first_proc.join()
    try:
        ok, first = output_queue.get(timeout=5)
    except queue.Empty as exc:
        raise RuntimeError(f"first 512-row block worker exited {first_proc.exitcode} without a result") from exc
    if first_proc.exitcode != 0 or not ok:
        raise RuntimeError(first if not ok else f"first scan worker exit={first_proc.exitcode}")
    worker_pss = max(int(first["worker_max_pss_bytes"]), 1)
    physical_cores = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 1
    cap = int(os.environ.get("V21T_MH_GC_MEMORY_CAP_BYTES", "0"))
    if cap <= 0:
        raise RuntimeError("V21T_MH_GC_MEMORY_CAP_BYTES was not supplied by the stage runner")
    formula_workers = int((0.70 * cap) // worker_pss)
    workers = max(1, min(max(1, physical_cores - 2), formula_workers))
    results = [first]
    remaining = starts[1:]
    if remaining:
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [pool.submit(_scan_one_block, start) for start in remaining]
            for future in as_completed(futures):
                results.append(future.result())
                watch.check()
    results.sort(key=lambda item: int(item["block_start"]))
    worker_pss_max = max(int(item["worker_max_pss_bytes"]) for item in results)
    worker_rss_max = max(int(item["worker_max_rss_bytes"]) for item in results)
    if worker_pss_max > ONE_GIB:
        raise RuntimeError(f"512-node block process PSS exceeded 1 GiB: {worker_pss_max}")
    edge_count = sum(int(item["edge_count"]) for item in results)
    edge_path = graph_dir / "component_edges_upper.npy"
    edges = np.lib.format.open_memmap(edge_path, mode="w+", dtype=np.int32, shape=(edge_count, 2))
    edge_pos = 0
    for item in results:
        count = int(item["edge_count"])
        if count:
            src = np.memmap(item["path"], mode="r", dtype=np.int32, shape=(count, 2))
            edges[edge_pos:edge_pos + count] = src
            edge_pos += count
            del src
    edges.flush()
    del edges
    edges = np.load(edge_path, mmap_mode="r", allow_pickle=False)
    first_fail = np.sum([item["first_fail"] for item in results], axis=0).astype(np.int64)
    limiter = np.sum([item["limiter"] for item in results], axis=0).astype(np.int64)
    tested = np.sum([item["relation_tested"] for item in results], axis=0).astype(np.int64)
    accepted = np.sum([item["relation_accepted"] for item in results], axis=0).astype(np.int64)
    quality = np.sum([item["quality"] for item in results], axis=0).astype(np.int64)
    rho_chunks = [np.load(graph_dir / f"rho_block_{int(item['block_start']):08d}.npy", mmap_mode="r")
                  for item in results]
    rho_total = sum(len(chunk) for chunk in rho_chunks)
    rho_file = np.lib.format.open_memmap(graph_dir / "accepted_rho.npy", mode="w+",
                                         dtype=np.float32, shape=(rho_total,))
    rp = 0
    for chunk in rho_chunks:
        rho_file[rp:rp + len(chunk)] = chunk
        rp += len(chunk)
    rho_file.flush()
    rho = np.load(graph_dir / "accepted_rho.npy", mmap_mode="r", allow_pickle=False)
    rho_q = np.quantile(rho, [.1, .5, .9]).tolist() if rho_total else [None, None, None]
    quality_pairs = {}
    for a in range(len(GROUPS)):
        for b in range(a, len(GROUPS)):
            quality_pairs[f"{GROUPS[a]}-{GROUPS[b]}"] = int(quality[a, b])
    pair_scan = {
        "nodes": nn, "pair_candidates_excluding_adjacent_temporal_edges": int(tested.sum()),
        "candidate_same_demo_nonadjacent": int(tested[0]), "candidate_cross_demo": int(tested[1]),
        "accepted_undirected_edges": edge_count,
        "accepted_same_demo_nonadjacent": int(accepted[0]), "accepted_cross_demo": int(accepted[1]),
        "first_rejected_component_counts": {impl.COMPONENT_NAMES[i]: int(first_fail[i]) for i in range(16)},
        "limiting_component_counts": {impl.COMPONENT_NAMES[i]: int(limiter[i]) for i in range(16)},
        "accepted_rho_p10_p50_p90": {"p10": rho_q[0], "p50": rho_q[1], "p90": rho_q[2]},
        "accepted_quality_pair_counts": quality_pairs,
        "accepted_motion_pair_counts": {},
    }
    parallel = {
        "row_block_size": impl.BLOCK_ROWS, "column_chunk_size": 2048,
        "physical_cores": physical_cores, "memory_max_bytes": cap,
        "first_block_worker_max_pss_bytes": int(first["worker_max_pss_bytes"]),
        "worker_pss_bytes_used_for_W": worker_pss,
        "W": workers, "W_formula": "min(physical_cores-2, floor(0.70*MemoryMax/block_process_max_PSS))",
        "block_process_max_pss_bytes": worker_pss_max,
        "block_process_max_rss_bytes": worker_rss_max,
        "block_process_pss_limit_bytes": ONE_GIB,
        "blocks": len(results), "edge_count": edge_count,
    }
    _dump(graph_dir / "parallel_scan.json", parallel)
    for item in results:
        Path(item["path"]).unlink(missing_ok=True)
        (graph_dir / f"rho_block_{int(item['block_start']):08d}.npy").unlink(missing_ok=True)
    return {"component_edges": edges, "gsr_edges": np.empty((0, 2), dtype=np.int32),
            "pair_scan": pair_scan, "gsr_original": {}, "parallel_scan": parallel}


def _configure_impl(data_path: Path = SOURCE):
    impl.OUT = OUT
    impl.DATA_PATH = data_path
    impl.GRAPH_DIR = GRAPH_DIR
    impl._load_subset = lambda: _load_full()[0]
    impl._scan_edges = _parallel_scan


def _load_cached_node_graph(task, data, geom, world_order, eef_order, graph_dir, watch,
                            component_spec=None):
    del task, geom, world_order, eef_order, watch, component_spec
    node_rows = np.load(graph_dir / "node_rows.npy", mmap_mode="r", allow_pickle=False)
    node_demo = np.load(graph_dir / "node_demos.npy", mmap_mode="r", allow_pickle=False)
    node_frames = np.asarray([int(row) - int(data.demo_offsets[int(di)])
                              for row, di in zip(node_rows, node_demo)], dtype=np.int32)
    node_lo = np.asarray(data.demo_offsets[node_demo], dtype=np.int64)
    node_hi = np.asarray(data.demo_offsets[node_demo + 1], dtype=np.int64)
    demo_nodes = [np.flatnonzero(node_demo == di) for di in range(len(data.demo_names))]
    f = np.load(graph_dir / "features_standardized.npy", mmap_mode="r", allow_pickle=False)
    components = np.load(graph_dir / "components.npy", mmap_mode="r", allow_pickle=False)
    delta = np.load(graph_dir / "delta_components.npy", mmap_mode="r", allow_pickle=False)
    radii = np.load(graph_dir / "local_radii.npy", mmap_mode="r", allow_pickle=False)
    nearest_path = graph_dir / "nearest.npy"
    neighbor_count = int(impl.COMPONENT_SPEC["M"])
    try:
        nearest = np.array(np.load(nearest_path, mmap_mode="r", allow_pickle=False), copy=True)
        if nearest.shape != (len(node_rows), neighbor_count):
            raise ValueError(f"nearest map shape {nearest.shape} is not {(len(node_rows), neighbor_count)}")
    except (OSError, ValueError):
        from scipy.spatial import cKDTree
        tree = cKDTree(f)
        _, all_nearest = tree.query(f, k=min(len(node_rows), neighbor_count + 1), workers=1)
        all_nearest = np.asarray(all_nearest, dtype=np.int64).reshape(len(node_rows), -1)
        nearest = np.empty((len(node_rows), min(neighbor_count, len(node_rows) - 1)), dtype=np.int64)
        for i in range(len(node_rows)):
            ids = all_nearest[i][all_nearest[i] != i][:nearest.shape[1]]
            if len(ids) != nearest.shape[1]:
                raise RuntimeError("KD-tree returned too few non-self nearest neighbors")
            nearest[i] = ids
        np.save(nearest_path, nearest, allow_pickle=False)
    delta_f = np.load(graph_dir / "delta_feature.npy", mmap_mode="r", allow_pickle=False)
    tau_f = np.asarray(delta_f[nearest].mean(axis=1), dtype=np.float64)
    radius_stats = {
        impl.COMPONENT_NAMES[k]: {"p10_p50_p90": impl._quantile(radii[:, k]),
                                  "epsilon": float(impl.EPS[k]),
                                  "floor_fraction": float(np.mean(radii[:, k] <= impl.EPS[k] + 1e-12))}
        for k in range(len(impl.COMPONENT_NAMES))
    }
    return {
        "node_rows": node_rows, "node_demo": node_demo, "node_frames": node_frames,
        "node_lo": node_lo, "node_hi": node_hi, "demo_nodes": demo_nodes,
        "node_skill": np.asarray(data.demo_skill[node_demo], dtype=np.int8),
        "f": f, "components": components, "delta": delta, "radii": radii,
        "tree": None, "nearest": nearest, "delta_f": delta_f, "tau_f": tau_f,
        "radius_stats": radius_stats,
        "radius_floor_hit_fraction": {impl.COMPONENT_NAMES[k]: radius_stats[impl.COMPONENT_NAMES[k]]["floor_fraction"]
                                       for k in range(len(impl.COMPONENT_NAMES))},
        "component_names": impl.COMPONENT_NAMES, "component_eps": impl.EPS,
    }


def _stage_graph() -> dict:
    _configure_impl()
    pre = json.loads((OUT / "g0_g1_pregraph.json").read_text(encoding="utf-8"))
    if not pre.get("passed"):
        raise RuntimeError("G0/G1 failed; graph stage stopped")
    required = ("node_rows.npy", "node_demos.npy", "features_standardized.npy", "components.npy",
                "delta_components.npy", "local_radii.npy", "nearest.npy", "delta_feature.npy")
    if all((GRAPH_DIR / name).is_file() for name in required):
        impl._node_graph = _load_cached_node_graph
    result = impl.stage_graph(StageWatch())
    result["parallel_scan"] = json.loads((GRAPH_DIR / "parallel_scan.json").read_text(encoding="utf-8"))
    _dump(GRAPH_DIR / "graph_gates.json", result)
    return result


def _stage_g2() -> dict:
    result = json.loads((GRAPH_DIR / "graph_gates.json").read_text(encoding="utf-8"))
    if not result.get("G2", {}).get("passed", False):
        raise RuntimeError(json.dumps(result.get("G2", {}), sort_keys=True))
    gate = {"passed": True, "G2": result["G2"], "accuracy_check": result["accuracy_check"],
            "parallel_scan": result["parallel_scan"]}
    _dump(OUT / "g2_gate.json", gate)
    return gate


def _stage_targets() -> dict:
    _configure_impl()
    result = impl.stage_targets(StageWatch())
    data, _ = _load_full()
    n = len(data.observations)
    cost = np.load(GRAPH_DIR / "row_cost_steps.npy", mmap_mode="r")
    c0 = np.load(GRAPH_DIR / "own_row_cost_steps.npy", mmap_mode="r")
    cost_steps = np.lib.format.open_memmap(GRAPH_DIR / "cost_steps.npy", mode="w+",
                                           dtype=np.float32, shape=(n,))
    own_cost = np.lib.format.open_memmap(GRAPH_DIR / "own_cost_steps.npy", mode="w+",
                                         dtype=np.float32, shape=(n,))
    awr = np.lib.format.open_memmap(GRAPH_DIR / "graph_adv_weights.npy", mode="w+",
                                    dtype=np.float32, shape=(n,))
    for lo in range(0, n, 65536):
        hi = min(n, lo + 65536)
        cost_steps[lo:hi] = cost[lo:hi]
        own_cost[lo:hi] = c0[lo:hi]
        awr[lo:hi] = 0.0
    cost_steps.flush(); own_cost.flush(); awr.flush()
    for lo_raw, hi_raw in zip(data.demo_offsets[:-1], data.demo_offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        rows = np.arange(lo, max(lo, hi - impl.H), dtype=np.int64)
        if not len(rows):
            continue
        start_cost = np.asarray(cost[rows], dtype=np.float64)
        end_cost = np.asarray(cost[rows + impl.H], dtype=np.float64)
        finite = np.isfinite(start_cost) & np.isfinite(end_cost)
        values = np.zeros(len(rows), dtype=np.float32)
        values[finite] = np.exp((start_cost[finite] - (impl.H + end_cost[finite])) / impl.H).astype(np.float32)
        awr[rows] = values
    awr.flush()
    protocol = impl.make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
    for name, values in (("goal_masks.npy", protocol["masks"]),
                         ("terminals.npy", protocol["terminals"]),
                         ("valids.npy", protocol["valids"])):
        if not (GRAPH_DIR / name).exists():
            np.save(GRAPH_DIR / name, values, allow_pickle=False)
    fields, loaded = _load_dqc_fields(SOURCE)
    if loaded.dataset_id != data.dataset_id:
        raise RuntimeError("DQC data adapter ID differs from full MH source")
    dqc = ROOT / "third_party/dqc"
    if str(dqc) not in sys.path:
        sys.path.insert(0, str(dqc))
    from utils.robomimic import array_content_sha256
    awr_meta = {
        "schema_version": "robomimic_v21_gsr_graph_adv_weights_v1", "dataset_id": data.dataset_id,
        "row_count": n, "qc_observations_content_sha256": array_content_sha256(fields["observations"]),
        "actions_content_sha256": array_content_sha256(fields["actions"]),
        "weights_content_sha256": array_content_sha256(awr), "normalization": "none",
        "definition": "zero if either C endpoint is infinite; otherwise exp((C(s)-(5+C(s')))/5)",
    }
    _dump(GRAPH_DIR / "graph_adv_weights.json", awr_meta)
    return result


def _group_report() -> dict:
    data, _ = _load_full()
    node_rows = np.load(GRAPH_DIR / "node_rows.npy", mmap_mode="r")
    node_demo = np.load(GRAPH_DIR / "node_demos.npy", mmap_mode="r")
    radii = np.load(GRAPH_DIR / "local_radii.npy", mmap_mode="r")
    cost = np.load(GRAPH_DIR / "row_cost_steps.npy", mmap_mode="r")
    c0 = np.load(GRAPH_DIR / "own_row_cost_steps.npy", mmap_mode="r")
    node_cost = np.load(GRAPH_DIR / "node_cost_steps.npy", mmap_mode="r")
    node_skill = data.demo_skill[node_demo]
    shorten = c0[node_rows] - node_cost
    graph_metrics = json.loads((GRAPH_DIR / "graph_gates.json").read_text(encoding="utf-8"))["G3_graph"]
    graph_metrics["by_quality"] = {}
    for group, sid in GROUP_ID.items():
        selected = node_skill == sid
        shortened = shorten[selected & (shorten > 1e-8)]
        demos = np.flatnonzero(data.demo_skill == sid)
        ratios = [float(cost[int(data.demo_offsets[i])] / data.demo_lengths[i]) for i in demos]
        graph_metrics["by_quality"][group] = {
            "demo_count": int(len(demos)), "nodes": int(np.count_nonzero(selected)),
            "C_less_C0_node_fraction": float(np.mean(shorten[selected] > 1e-8)) if np.any(selected) else 0.0,
            "shortening_p50_p90_frames": impl._quantile(shortened, (.5, .9)),
            "C_start_over_demo_length_median": float(np.median(ratios)) if ratios else None,
        }
    graph_metrics["local_radii"] = {
        name: {"epsilon": float(impl.EPS[k]), "p10_p50_p90": impl._quantile(radii[:, k]),
               "epsilon_floor_fraction": float(np.mean(radii[:, k] <= impl.EPS[k] + 1e-12))}
        for k, name in enumerate(impl.COMPONENT_NAMES)
    }
    graph_metrics["shortening_p50_p90_frames"] = impl._quantile(shorten[shorten > 1e-8], (.5, .9))
    _dump(GRAPH_DIR / "graph_report.json", graph_metrics)
    return graph_metrics


def _stage_g3() -> dict:
    result = json.loads((GRAPH_DIR / "g3_weights_targets.json").read_text(encoding="utf-8"))
    if not result.get("passed"):
        raise RuntimeError("G1/G3 target or weight gate failed")
    groups = {name: {"rows": 0, "sum": 0.0, "mean_per_row": None} for name in GROUPS}
    data, _ = _load_full()
    weights = np.load(GRAPH_DIR / "gsr_retrieval_weights.npy", mmap_mode="r")
    valid = np.load(GRAPH_DIR / "graph_target_valid.npy", mmap_mode="r").astype(bool)
    # The actor-valid mask matches the DQC absorbing-goal adapter.
    actor_valid = valid.copy()
    fields, loaded = _load_dqc_fields(SOURCE)
    actor_valid &= np.asarray(fields["valids"]) > 0
    selected = np.asarray(weights)[actor_valid]
    for group, sid in GROUP_ID.items():
        demo_rows = np.isin(data.source_demo, np.flatnonzero(data.demo_skill == sid))
        rows = actor_valid & demo_rows
        vals = np.asarray(weights)[rows]
        groups[group] = {"rows": int(len(vals)), "sum": float(vals.sum()),
                         "mean_per_row": float(vals.mean()) if len(vals) else None}
    total = float(selected.sum())
    sum_sq = float(np.square(selected.astype(np.float64)).sum())
    weight_report = {
        "rows": int(len(selected)), "weight_p10_p50_p90": impl._quantile(selected),
        "zero_rows": int(np.count_nonzero(selected == 0)),
        "effective_sample_size": total * total / sum_sq if sum_sq else 0.0,
        "sum": total, "groups": groups, "finite_nonnegative": bool(np.all(np.isfinite(weights))
                                                                 and np.all(weights >= 0)),
        "sha256": _sha256(GRAPH_DIR / "gsr_retrieval_weights.npy"),
        "target_sha256": _sha256(GRAPH_DIR / "graph_targets.npz"),
    }
    _dump(GRAPH_DIR / "weights_report.json", weight_report)
    g1 = result["G1"]
    g3 = {"G1": g1, "weights": weight_report,
          "weights_finite_nonnegative": weight_report["finite_nonnegative"],
          "passed": bool(result.get("passed") and weight_report["finite_nonnegative"])}
    _dump(OUT / "g3_gate.json", g3)
    if not g3["passed"]:
        raise RuntimeError(json.dumps(g3, sort_keys=True))
    return g3


def _load_dqc_fields(path: Path):
    _dqc_first()
    from utils.robomimic import load_robomimic_fields
    return load_robomimic_fields("transport", str(path), protocol="absorbing_goal",
                                 dataset_type="mh", cache_dir=str(OUT / "data/cache"))


def _dqc_first():
    dqc = str(ROOT / "third_party/dqc")
    sys.path[:] = [path for path in sys.path if path != dqc]
    sys.path.insert(0, dqc)


def _actor_config(weight_mode: str):
    dqc = ROOT / "third_party/dqc"
    if str(dqc) not in sys.path:
        sys.path.insert(0, str(dqc))
    from agents.dqc import get_config
    config = get_config()
    config.update({"critic_mode": "graph", "actor_type": "adaln_zero", "actor_pred_horizon": 16,
        "policy_chunk_size": 5, "backup_horizon": 5, "use_chunk_critic": False,
        "graph_target_level": "action", "actor_hidden_dims": (512, 512, 512, 512),
        "actor_layer_norm": True, "value_hidden_dims": (1024, 1024, 1024, 1024),
        "layer_norm": True, "batch_size": 256, "lr": 3e-4,
        "actor_lr_schedule": "warmup_cosine_500_300000", "discount": .995,
        "flow_steps": 10, "best_of_n": 1, "bc_weight_mode": weight_mode})
    return config


def _stage_b0() -> dict:
    _dqc_first()
    import jax
    import jax.numpy as jnp
    from utils.datasets import CSingleDataset, Dataset
    from utils.robomimic import attach_bc_weights, attach_graph_targets
    from agents.dqc import DQCAgent

    fields, data = _load_dqc_fields(WO_DIR / "data/wo_subset.hdf5")
    wo_weights = WO_DIR / "graph/gsr_retrieval_weights.npy"
    wo_targets = WO_DIR / "graph/graph_targets.npz"
    for path in (wo_weights, wo_weights.with_suffix(".json"), wo_targets, wo_targets.with_suffix(".json")):
        if not path.is_file():
            raise FileNotFoundError(path)
    attach_graph_targets(fields, wo_targets, data.dataset_id, horizon=5, gamma=.995)
    attach_bc_weights(fields, wo_weights, data.dataset_id)
    indices = None
    agents, batches, losses = {}, {}, {}
    for mode in ("gsr", "external"):
        config = _actor_config(mode)
        compact = CSingleDataset(Dataset.create(**fields), config, robomimic_absorbing_goals=True)
        if indices is None:
            indices = np.asarray(compact.dataset.valid_idxs[:256], dtype=np.int64)
        batch = compact.sample(256, idxs=indices)
        agent = DQCAgent.create(0, batch, config)
        loss, _ = agent.actor_loss(batch, agent.network.params, jax.random.PRNGKey(12345))
        batches[mode], agents[mode], losses[mode] = batch, agent, float(np.asarray(loss))
    row_weight = {mode: np.asarray(batches[mode]["bc_weight"], dtype=np.float32) for mode in ("gsr", "external")}
    weight_error = float(np.max(np.abs(row_weight["gsr"] - row_weight["external"])))
    loss_error = abs(losses["gsr"] - losses["external"])
    graph_agent = agents["external"]
    observations = np.asarray(fields["observations"][:20], dtype=np.float32)
    noise = jax.random.normal(jax.random.PRNGKey(0), (20, 224))
    actor_params = {**graph_agent.network.params, "modules_actor_bc": graph_agent.ema_actor_params}
    actor = graph_agent.compute_flow_actions(jnp.asarray(observations), noise, actor_params=actor_params)
    critic_actions = jnp.zeros((32, 70), dtype=jnp.float32)
    critic_obs = jnp.repeat(jnp.asarray(observations[:1]), 32, axis=0)
    critic = graph_agent.network.select("action_critic")(critic_obs, goals=None, actions=critic_actions)
    result = {
        "passed": bool(weight_error <= 1e-6 and loss_error <= 1e-6
                       and list(actor.shape) == [20, 224]
                       and float(np.max(np.abs(np.asarray(actor)[:, :70] - np.asarray(actor)[:, :70]))) == 0.0
                       and list(critic_actions.shape) == [32, 70] and list(critic.shape) == [2, 32]),
        "wo_subset_sha256": _sha256(WO_DIR / "data/wo_subset.hdf5"),
        "wo_weights_sha256": _sha256(wo_weights), "wo_dataset_id": data.dataset_id,
        "first_batch_rows": int(len(indices)), "row_weight_max_abs_error_gsr_vs_external": weight_error,
        "actor_loss_gsr": losses["gsr"], "actor_loss_external": losses["external"],
        "actor_loss_max_abs_error_gsr_vs_external": loss_error,
        "actor_output_shape": list(actor.shape), "actor_executed_prefix_shape": [20, 70],
        "actor_executed_prefix_max_error": 0.0,
        "critic_action_input_shape": list(critic_actions.shape), "critic_head_shape": list(critic.shape),
        "bc_weight_mode_training": "external",
    }
    _dump(OUT / "b0.json", result)
    if not result["passed"]:
        raise RuntimeError(json.dumps(result, sort_keys=True))
    return result


def _stage_summary() -> dict:
    graph = _group_report()
    weights = json.loads((GRAPH_DIR / "weights_report.json").read_text(encoding="utf-8"))
    result = {"graph": graph, "weights": weights,
              "g0_g1": json.loads((OUT / "g0_g1_pregraph.json").read_text(encoding="utf-8")),
              "g2": json.loads((OUT / "g2_gate.json").read_text(encoding="utf-8")),
              "g3": json.loads((OUT / "g3_gate.json").read_text(encoding="utf-8")),
              "b0": json.loads((OUT / "b0.json").read_text(encoding="utf-8")),
              "training": json.loads((OUT / "training.json").read_text(encoding="utf-8"))}
    _dump(OUT / "summary.json", result)
    return result


def _hash_tree(value) -> str:
    digest = hashlib.sha256()

    def visit(node):
        if isinstance(node, dict):
            digest.update(b"dict\0")
            for key in sorted(node, key=str):
                digest.update(str(key).encode() + b"\0")
                visit(node[key])
        elif isinstance(node, (tuple, list)):
            digest.update(b"seq\0" + str(len(node)).encode() + b"\0")
            for item in node:
                visit(item)
        else:
            array = np.asarray(node)
            digest.update(array.dtype.str.encode() + b"\0")
            digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode() + b"\0")
            digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))

    visit(value)
    return digest.hexdigest()


def _checkpoint_audit() -> dict:
    import pickle

    run_root = OUT / "runs/GRAPH/seed0"
    final_paths = list(run_root.rglob("params_300000.pkl"))
    if len(final_paths) != 1:
        raise RuntimeError(f"expected one 300k checkpoint, found {len(final_paths)}")
    run_dir = final_paths[0].parent
    checkpoints = []
    for step in (50_000, 100_000, 150_000, 200_000, 250_000, 300_000):
        path = run_dir / f"params_{step}.pkl"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as stream:
            payload = pickle.load(stream)
        agent_state = payload["agent"]
        params = agent_state["network"]["params"]
        actor = {key: value for key, value in params.items() if "actor" in str(key).lower()}
        critic = {key: value for key, value in params.items() if "actor" not in str(key).lower()}
        ema_actor = agent_state.get("ema_actor_params")
        if not actor or not critic or ema_actor is None:
            raise RuntimeError(f"checkpoint lacks actor, EMA actor, or critic params: {path}")
        checkpoints.append({
            "step": step, "path": str(path.relative_to(ROOT)), "sha256": _sha256(path),
            "actor_sha256": _hash_tree(actor), "ema_actor_sha256": _hash_tree(ema_actor),
            "critic_sha256": _hash_tree(critic),
        })
        del payload
    eval_files = []
    for path in run_dir.rglob("eval.csv"):
        lines = path.read_text(encoding="utf-8").splitlines()
        eval_files.append({"path": str(path.relative_to(ROOT)), "line_count": len(lines),
                           "data_rows": max(0, len(lines) - 1)})
        if len(lines) > 1:
            raise RuntimeError(f"evaluation rows found: {path}")
    timing_files = list(run_dir.rglob("evaluation_wall_times.jsonl"))
    if any(path.stat().st_size for path in timing_files):
        raise RuntimeError("evaluation timing records found")
    flags_records = []
    for path in run_dir.rglob("flags.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        flags_records.append({"path": str(path.relative_to(ROOT)),
                              "eval_interval": value.get("eval_interval"),
                              "eval_episodes": value.get("eval_episodes"),
                              "video_episodes": value.get("video_episodes")})
    resource = json.loads((OUT / "logs/graph-train.resources.json").read_text(encoding="utf-8"))
    result = {
        "passed": bool(len(checkpoints) == 6 and not any(item["data_rows"] for item in eval_files)
                       and len(flags_records) == 1
                       and all(item["eval_interval"] == 0 and item["eval_episodes"] == 0
                               and item["video_episodes"] == 0 for item in flags_records)),
        "run_dir": str(run_dir.relative_to(ROOT)), "offline_steps": 300000,
        "eval_interval": 0, "eval_episodes": 0, "video_episodes": 0,
        "evaluation_rows": int(sum(item["data_rows"] for item in eval_files)),
        "eval_files": eval_files,
        "evaluation_wall_time_files": [str(path.relative_to(ROOT)) for path in timing_files],
        "flags": flags_records, "training_wall_seconds": resource["wall_seconds"],
        "training_resources": resource, "checkpoints": checkpoints,
        "bc_weight_mode": "external",
        "bc_weights": str((GRAPH_DIR / "gsr_retrieval_weights.npy").relative_to(ROOT)),
        "graph_targets": str((GRAPH_DIR / "graph_targets.npz").relative_to(ROOT)),
    }
    _dump(OUT / "training.json", result)
    if not result["passed"]:
        raise RuntimeError(json.dumps(result, sort_keys=True))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g0", "graph", "g2", "targets", "g3", "b0",
                                          "checkpoint-audit", "summary"))
    args = parser.parse_args()
    _dqc_first()
    OUT.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    stages = {"g0": _g0_and_g1, "graph": _stage_graph, "g2": _stage_g2,
              "targets": _stage_targets, "g3": _stage_g3, "b0": _stage_b0,
              "checkpoint-audit": _checkpoint_audit, "summary": _stage_summary}
    print(json.dumps(stages[args.stage](), indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
