#!/usr/bin/env python3
"""v2.1gf-trd: numeric diagnostics for Transport MH round-zero artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments"), str(ROOT)]
SOURCE = Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5"
TR2 = ROOT / "outputs/robomimic/transport_mh/v21gf_tr2/mh300"
BASE = ROOT / "outputs/robomimic/transport_mh/v21gf_tr/mh300"
GRAPH = TR2 / "graph"
OUT = ROOT / "outputs/robomimic/transport_mh/v21gf_trd/mh300"
CAN4 = ROOT / "outputs/robomimic/can_mh/v21gf_can4/wb20"
CAN2_GRAPH = ROOT / "outputs/robomimic/can_mh/v21gf_can2/wb20/graph"
EXPECTED_SOURCE = "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347"
EXPECTED_COST = "53d823d7fa780283bcb84a86de1b06987c2a46e4af35febc7a39daa884ff5cde"
OFFLINE_ROWS = 195800
FRAME_BINS = ((0, 200, "0–199"), (200, 400, "200–399"),
              (400, 600, "400–599"), (600, 10**9, "600+"))
OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat_site", "robot0_gripper_qpos",
            "robot1_eef_pos", "robot1_eef_quat_site", "robot1_gripper_qpos", "object-state")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _append_jsonl(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_jsonable(value), sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load(path: Path):
    return json.loads(path.read_text())


def _pct(values, qs=(10, 50, 90)):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, qs)] if len(x) else [None] * len(qs)


def _rate(n, d):
    return float(n / d) if d else None


def _input_paths():
    paths = [SOURCE, TR2 / "constants.json"]
    graph_names = ("cost_steps", "observations", "raw_s", "normalized", "neighbor_normalized",
                   "phase", "offsets", "val_demo", "skill", "node_rows", "node_cost",
                   "local_radii", "component_edges_upper", "success", "goals")
    paths.extend(GRAPH / f"{name}.npy" for name in graph_names)
    paths.extend(GRAPH / "candidates" / f"{name}.npy" for name in
                 ("cand_index", "cand_onew", "cand_C_self", "cand_C_succ", "cand_succ_index", "cand_is_online"))
    paths.extend(TR2 / "labels" / f"{name}.npy" for name in
                 ("states", "indices", "weights", "goals", "source_ids"))
    paths.append(TR2 / "labels/summary.json")
    paths.extend(TR2 / f"inverse/seed_{i}.msgpack" for i in range(5))
    paths.extend((TR2 / "inverse/train_x.npy", TR2 / "flow/ema_100000.msgpack",
                  TR2 / "eval/round_0/P/episodes.jsonl", TR2 / "eval/round_0/P/summary.json",
                  TR2 / "eval/round_0/flow_100000/episodes.jsonl",
                  TR2 / "eval/round_0/flow_100000/summary.json"))
    return paths


def _can_paths():
    return [CAN4 / "constants.json", CAN4 / "candidates/round_0/table.npz",
            CAN4 / "labels/states.npy", CAN4 / "labels/indices.npy", CAN4 / "labels/weights.npy",
            CAN4 / "labels/goals.npy", CAN4 / "graph/offsets.npy", CAN2_GRAPH / "neighbor_normalized.npy"]


def stage_gate():
    import shutil
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "gates").mkdir(parents=True, exist_ok=True)
    missing = [str(p) for p in _input_paths() if not p.is_file()]
    mismatches = {}
    files = {str(p): _sha(p) for p in _input_paths() if p.is_file()}
    if files.get(str(SOURCE)) != EXPECTED_SOURCE:
        mismatches[str(SOURCE)] = [EXPECTED_SOURCE, files.get(str(SOURCE))]
    cost = GRAPH / "cost_steps.npy"
    if files.get(str(cost)) != EXPECTED_COST:
        mismatches[str(cost)] = [EXPECTED_COST, files.get(str(cost))]
    constants = _load(TR2 / "constants.json") if (TR2 / "constants.json").is_file() else {}
    for name, expected, tolerance in (("perturb_scale", 0.40991856568319895, 1e-12),
                                      ("tau_T", 7.6383539, 5e-8),
                                      ("kappa_T", 6.1125458, 5e-8)):
        actual = constants.get(name)
        if actual is None or abs(float(actual) - expected) > tolerance:
            mismatches[f"constants.{name}"] = [expected, actual]
    graph_target = GRAPH.resolve()
    expected_graph = BASE / "graph"
    if graph_target != expected_graph.resolve():
        mismatches["graph_symlink_target"] = [str(expected_graph.resolve()), str(graph_target)]
    try:
        import h5py
        from graphcritic.envs.robomimic import TRANSPORT_OBS_KEYS
        with h5py.File(SOURCE, "r") as h5:
            demos = sorted(h5["data"], key=lambda x: int(x.removeprefix("demo_")))
            shape = [len(demos), sum(len(h5[f"data/{d}/actions"]) for d in demos),
                     sum(h5[f"data/{demos[0]}/obs/{k}"].shape[1] for k in TRANSPORT_OBS_KEYS),
                     h5[f"data/{demos[0]}/actions"].shape[1]]
        if shape != [300, 195800, 59, 14]:
            mismatches["source_shape"] = [[300, 195800, 59, 14], shape]
    except Exception as exc:
        shape = None
        mismatches["source_shape_error"] = repr(exc)
    array_meta = {}
    expected_shapes = {
        "observations": (195800, 59), "raw_s": (195800, 119), "normalized": (195800, 119),
        "neighbor_normalized": (195800, 85), "phase": (195800, 2), "offsets": (301,),
        "val_demo": (300,), "skill": (300,),
    }
    for name, wanted in expected_shapes.items():
        try:
            arr = np.load(GRAPH / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            array_meta[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            if arr.shape != wanted:
                mismatches[f"graph/{name}.npy shape"] = [wanted, arr.shape]
        except Exception as exc:
            mismatches[f"graph/{name}.npy"] = repr(exc)
    label_shapes = {"states": (587400, 119), "indices": (587400, 16), "weights": (587400, 16),
                    "goals": (587400, 16, 16), "source_ids": (587400, 2)}
    for name, wanted in label_shapes.items():
        try:
            arr = np.load(TR2 / "labels" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            array_meta[f"labels/{name}"] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            if arr.shape != wanted:
                mismatches[f"labels/{name} shape"] = [wanted, arr.shape]
        except Exception as exc:
            mismatches[f"labels/{name}"] = repr(exc)
    eval_meta = {}
    for name in ("P", "flow_100000"):
        p = TR2 / f"eval/round_0/{name}/episodes.jsonl"
        episodes = _read_jsonl(p) if p.is_file() else []
        seeds = sorted(int(e["seed"]) for e in episodes)
        eval_meta[name] = {"episodes": len(episodes), "seeds": seeds}
        if seeds != list(range(1000, 1050)):
            mismatches[f"eval/{name} seeds"] = [list(range(1000, 1050)), seeds]
    optional_paths = _can_paths()
    can_present = all(p.is_file() for p in optional_paths)
    can_files = {str(p): _sha(p) for p in optional_paths if p.is_file()}
    gate = {"passed": not missing and not mismatches, "missing": missing, "mismatches": mismatches,
            "branch": subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip(),
            "head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "ancestor_c594f6c": subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                                                    "c594f6c", "HEAD"]).returncode == 0,
            "submodules": subprocess.check_output(["git", "-C", str(ROOT), "submodule", "status"], text=True).splitlines(),
            "source_shape": shape, "graph_symlink_target": str(graph_target), "constants": constants,
            "files": files, "array_meta": array_meta, "eval": eval_meta,
            "can_wb20": {"present": can_present, "files": can_files,
                         "missing": [str(p) for p in optional_paths if not p.is_file()]}}
    _write_json(OUT / "gates/input.json", gate)
    if missing or mismatches or gate["branch"] != "v2.1oc" or not gate["ancestor_c594f6c"]:
        raise RuntimeError(f"Input gate failed: missing={missing}; mismatches={mismatches}")
    return gate


def _stats():
    return _load(TR2 / "constants.json")


def _graph_arrays():
    return {name: np.load(GRAPH / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in ("neighbor_normalized", "observations", "actions", "offsets", "val_demo",
                         "phase", "skill", "cost_steps")}


def _make_candidate_table(folder=GRAPH):
    from v21gf_candidates import CandTable
    values = {key: np.load(folder / "candidates" / f"{key}.npy", mmap_mode="r", allow_pickle=False)
              for key in ("cand_index", "cand_onew", "cand_C_self", "cand_C_succ",
                          "cand_succ_index", "cand_is_online")}
    return CandTable(**values, kappa=float(_stats()["kappa_T"]), highest_precision=True)


def _row_demos(offsets, rows):
    return np.searchsorted(offsets, np.asarray(rows), side="right") - 1


def _same_demo_step_distances(features, offsets, kappa):
    chunks = []
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        if hi - lo > 5:
            delta = features[lo + 5:hi] - features[lo:hi - 5]
            chunks.append(kappa * np.sqrt(np.einsum("ij,ij->i", delta, delta, dtype=np.float64)))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)


def _decision_records(episodes, features, offsets, kappa):
    decisions = []
    for ep in episodes:
        previous_target = None
        previous_demo = None
        for d in ep["decisions"]:
            q = np.asarray(d["query"], dtype=np.float64)
            target = int(d["target"])
            idx16 = np.asarray(d["idx16"], dtype=np.int64)
            nearest_row = int(idx16[0])
            target_demo = int(_row_demos(offsets, [target])[0])
            nearest_demo = int(_row_demos(offsets, [nearest_row])[0])
            d["target_demo"] = target_demo
            d["nearest_demo"] = nearest_demo
            d["d_step_target"] = float(kappa * np.linalg.norm(q - features[target]))
            d["d_step_nearest"] = float(kappa * np.linalg.norm(q - features[nearest_row]))
            d["target_same_demo_as_nearest"] = bool(target_demo == nearest_demo)
            d["demo_switch"] = (bool(target_demo != previous_demo) if previous_demo is not None else None)
            d["time_progress"] = (int(target - previous_target)
                                  if previous_target is not None and target_demo == previous_demo else None)
            decisions.append({**d, "episode_success": bool(ep["success"]), "seed": ep.get("seed"),
                              "frame": int(d["frame"]), "length": int(ep["length"])})
            previous_target, previous_demo = target, target_demo
    return decisions


def _runs(episodes):
    result = []
    for ep in episodes:
        ds = ep["decisions"]
        start = 0
        while start < len(ds):
            demo = ds[start]["target_demo"]
            end = start + 1
            while end < len(ds) and ds[end]["target_demo"] == demo:
                end += 1
            result.append({"length": end - start, "success": bool(ep["success"]),
                           "frame": int(ds[start]["frame"]), "demo": int(demo)})
            start = end
    return result


def _l1_group_stats(decisions, runs):
    modes = {}
    for mode in ("E", "return"):
        rows = [d for d in decisions if d["mode"] == mode]
        modes[mode] = {"decisions": len(rows),
                       "target_d_step_p10_p50_p90": _pct([d["d_step_target"] for d in rows]),
                       "nearest_d_step_p50": _pct([d["d_step_nearest"] for d in rows], (50,))[0]}
    paired = [d for d in decisions if d["demo_switch"] is not None]
    progress = [d["time_progress"] for d in decisions if d["time_progress"] is not None]
    run_lengths = [r["length"] for r in runs]
    transitions = [d for d in decisions if d["demo_switch"] is not None]
    return {"modes": modes, "decisions": len(decisions),
            "demo_transition_rate": _rate(sum(bool(d["demo_switch"]) for d in paired), len(paired)),
            "transition_count": sum(bool(d["demo_switch"]) for d in paired),
            "transition_denominator": len(paired),
            "consecutive_length_p50_p90": _pct(run_lengths, (50, 90)),
            "consecutive_run_count": len(run_lengths),
            "time_progress_p10_p50_p90": _pct(progress),
            "time_progress_count": len(progress),
            "time_progress_lt0_rate": _rate(sum(x < 0 for x in progress), len(progress)),
            "time_progress_gt15_rate": _rate(sum(x > 15 for x in progress), len(progress)),
            "target_same_demo_as_idx16_0_rate": _rate(sum(d["target_same_demo_as_nearest"] for d in decisions),
                                                         len(decisions))}


def _frame_bin(frame):
    for lo, hi, label in FRAME_BINS:
        if lo <= int(frame) < hi:
            return label
    return "600+"


def stage_l1():
    from v21gf_candidates import query_candidates
    features = np.load(GRAPH / "neighbor_normalized.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(GRAPH / "offsets.npy", mmap_mode="r", allow_pickle=False)
    kappa = float(_stats()["kappa_T"])
    p_file = TR2 / "eval/round_0/P/episodes.jsonl"
    f_file = TR2 / "eval/round_0/flow_100000/episodes.jsonl"
    p_eps, f_eps = _read_jsonl(p_file), _read_jsonl(f_file)
    decisions = _decision_records(p_eps, features, offsets, kappa)
    runs = _runs(p_eps)
    ref = _pct(_same_demo_step_distances(features, offsets, kappa))
    by_mode = _l1_group_stats(decisions, runs)
    split = {}
    for label in ("success", "failure"):
        for bin_label in [b[2] for b in FRAME_BINS]:
            group = [d for d in decisions if ("success" if d["episode_success"] else "failure") == label
                     and _frame_bin(d["frame"]) == bin_label]
            run_group = [r for r in runs if ("success" if r["success"] else "failure") == label
                         and _frame_bin(r["frame"]) == bin_label]
            split[f"{label}/{bin_label}"] = _l1_group_stats(group, run_group)
    table = _make_candidate_table()
    flow_rows, flow_frames = [], []
    for ep in f_eps:
        for d in ep["decisions"]:
            if "query" not in d:
                raise RuntimeError("Round-zero flow episodes are missing query vectors")
            flow_rows.append(np.asarray(d["query"], dtype=np.float32))
            flow_frames.append(int(d["frame"]))
    nearest_dstep = []
    for start in range(0, len(flow_rows), 4096):
        result = query_candidates(np.asarray(flow_rows[start:start+4096]), table,
                                  float(_stats()["tau_T"]), kappa)
        nearest_dstep.extend((kappa * result.nearest_dist).tolist())
    flow_by_bin = {}
    for _, _, label in FRAME_BINS:
        vals = [d for d, f in zip(nearest_dstep, flow_frames) if _frame_bin(f) == label]
        flow_by_bin[label] = {"decisions": len(vals), "nearest_d_step_p50": _pct(vals, (50,))[0]}
    result = {"same_demo_j_to_j5_d_step_p10_p50_p90": ref,
              "P_decisions": len(decisions), "P_by_mode": by_mode,
              "P_success_failure_frame_bins": split,
              "flow_100000_nearest_d_step_p50_by_frame_bin": flow_by_bin,
              "P_eval_sha256": _sha(p_file), "flow_eval_sha256": _sha(f_file)}
    _write_json(OUT / "L1.json", result)
    return result


def _outside_range(values, low, high):
    x = np.asarray(values)
    return np.any((x < low) | (x > high), axis=-1)


def _label_analysis(label_dir: Path, offsets, features, kappa, training_low=None, training_high=None,
                    *, can_mode=False, constants=None):
    state = np.load(label_dir / "states.npy", mmap_mode="r", allow_pickle=False)
    indices = np.load(label_dir / "indices.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(label_dir / "weights.npy", mmap_mode="r", allow_pickle=False)
    goals = np.load(label_dir / "goals.npy", mmap_mode="r", allow_pickle=False)
    source_path = label_dir / "source_ids.npy"
    source_ids = (np.load(source_path, mmap_mode="r", allow_pickle=False) if source_path.is_file() else None)
    summary_path = label_dir / "summary.json"
    summary = _load(summary_path) if summary_path.is_file() else {}
    n = int(summary.get("rows", len(state)))
    inferred_source_rows = None
    if can_mode and source_ids is None:
        # Can labels omit source_ids. Their summary preserves the three pass
        # counts; analyze only the original pass and recover its exact source
        # rows by matching the stored normalized state vectors.
        pass_counts = summary.get("counts", [])
        if not pass_counts:
            raise RuntimeError("Can WB20 labels have neither source_ids nor pass counts")
        n = int(pass_counts[0])
        graph_norm = np.load(label_dir.parent / "graph/normalized.npy", mmap_mode="r", allow_pickle=False)
        original_states = np.asarray(state[:n], dtype=np.float32)
        row_lookup = {np.asarray(graph_norm[i], dtype=np.float32).tobytes(): i
                      for i in range(len(graph_norm))}
        inferred_source_rows = np.fromiter(
            (row_lookup.get(row.tobytes(), -1) for row in original_states), dtype=np.int64, count=n)
        if np.any(inferred_source_rows < 0):
            raise RuntimeError(f"Can WB20 original label rows not matched: {int(np.count_nonzero(inferred_source_rows < 0))}")
    variants = ([0] if can_mode else [0, 1, 2])
    counts = {}
    offsets = np.asarray(offsets, dtype=np.int64)
    same_demo_k_means = []
    same_mass_values = []
    mass_gt10, mass_gt20, mass_lt0 = 0., 0., 0.
    mass_query_count = 0
    for lo in range(0, n, 4096):
        hi = min(n, lo + 4096)
        ids = np.asarray(indices[lo:hi], dtype=np.int64)
        w = np.asarray(weights[lo:hi], dtype=np.float64)
        if source_ids is None and can_mode:
            variant_ids = np.zeros(hi-lo, dtype=np.int32)
            source_rows = inferred_source_rows[lo:hi]
        elif source_ids is None:
            variant_ids = np.zeros(hi-lo, dtype=np.int32)
            source_rows = np.arange(lo, hi, dtype=np.int64)
        else:
            variant_ids = np.asarray(source_ids[lo:hi, 0], dtype=np.int32)
            source_rows = np.asarray(source_ids[lo:hi, 1], dtype=np.int64)
        for variant in variants:
            use = variant_ids == variant
            if not np.any(use):
                continue
            v_ids, v_w = ids[use], w[use]
            v_rows = source_rows[use]
            demo_ids = _row_demos(offsets, v_rows)
            cand_demo = np.zeros_like(v_ids)
            valid = v_ids >= 0
            if np.any(valid):
                cand_demo[valid] = _row_demos(offsets, v_ids[valid])
            same = valid & (cand_demo == demo_ids[:, None])
            same_w = np.where(same, v_w, 0.0)
            same_total = same_w.sum(axis=1)
            has_same = same_total > 0
            if variant == 0:
                counts.setdefault("0", {"rows": 0, "z_out_candidates": 0, "z_total_candidates": 0})
                counts["0"]["rows"] += int(len(v_rows))
            if variant == 0 and np.any(has_same):
                k = (v_ids + 5) - v_rows[:, None]
                mean_k = (np.where(same, v_w * k, 0.0).sum(axis=1)[has_same] /
                          same_total[has_same])
                same_demo_k_means.extend(mean_k.tolist())
                mass_gt10 += float(np.sum(np.where(same & (k > 10), v_w, 0.0)))
                mass_gt20 += float(np.sum(np.where(same & (k > 20), v_w, 0.0)))
                mass_lt0 += float(np.sum(np.where(same & (k < 0), v_w, 0.0)))
                mass_query_count += int(len(v_rows))
                same_mass_values.append(same_total[has_same])
            state_rows = np.asarray(state[lo:hi][use], dtype=np.float32)
            if variant > 0 and not can_mode:
                mu_s = np.asarray(constants["mu_s"], dtype=np.float64)
                sigma_s = np.asarray(constants["sigma_s"], dtype=np.float64)
                mu_T = np.asarray(constants["mu_T"], dtype=np.float64)
                sigma_T = np.asarray(constants["sigma_T"], dtype=np.float64)
                pert_raw = state_rows[:, :85].astype(np.float64) * sigma_s[:85] + mu_s[:85]
                pert_T = ((pert_raw - mu_T) / sigma_T).astype(np.float32)
                orig_T = features[v_rows]
                d_orig = kappa * np.linalg.norm(pert_T.astype(np.float64) - orig_T.astype(np.float64), axis=1)
                best = np.argmax(v_w, axis=1)
                best_rows = v_ids[np.arange(len(v_ids)), best]
                valid_best = best_rows >= 0
                target_rows = best_rows[valid_best] + 5
                d_target = kappa * np.linalg.norm(pert_T[valid_best].astype(np.float64) -
                                                  features[target_rows].astype(np.float64), axis=1)
                counts.setdefault(str(variant), {"rows": 0, "distance_to_source": [], "distance_to_top_weight_goal": [],
                                                  "z_out_candidates": 0, "z_total_candidates": 0})
                counts[str(variant)]["rows"] += int(len(v_rows))
                counts[str(variant)]["distance_to_source"].extend(d_orig.tolist())
                counts[str(variant)]["distance_to_top_weight_goal"].extend(d_target.tolist())
            if training_low is not None and training_high is not None:
                goal_batch = np.asarray(goals[lo:hi][use], dtype=np.float32)
                active = (v_w > .01) & (v_ids >= 0)
                outside = _outside_range(goal_batch, training_low, training_high)
                counts.setdefault(str(variant), {"rows": 0, "z_out_candidates": 0, "z_total_candidates": 0})
                counts[str(variant)]["z_out_candidates"] += int(np.count_nonzero(outside & active))
                counts[str(variant)]["z_total_candidates"] += int(np.count_nonzero(active))
    for value in counts.values():
        for key in ("distance_to_source", "distance_to_top_weight_goal"):
            if key in value:
                value[key + "_p50_p90"] = _pct(value[key], (50, 90))
                del value[key]
        value["z_out_rate_w_gt_0_01"] = _rate(value.get("z_out_candidates", 0), value.get("z_total_candidates", 0))
    return {"variants": counts,
            "same_demo_weighted_k_p10_p50_p90": _pct(same_demo_k_means),
            "same_demo_weighted_k_queries": len(same_demo_k_means),
            "same_demo_weight_mass_k_gt10_gt20_lt0": [
                _rate(mass_gt10, mass_query_count), _rate(mass_gt20, mass_query_count),
                _rate(mass_lt0, mass_query_count)] if mass_query_count else [None]*3,
            "weight_mass_query_count": mass_query_count,
            "same_demo_mass_sum_p50": _pct(np.concatenate(same_mass_values) if same_mass_values else [], (50,))[0]}


def stage_l2():
    features = np.load(GRAPH / "neighbor_normalized.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(GRAPH / "offsets.npy", mmap_mode="r", allow_pickle=False)
    train_x = np.load(TR2 / "inverse/train_x.npy", mmap_mode="r", allow_pickle=False)
    train_z = np.asarray(train_x[:, 119:135], dtype=np.float32)
    bounds = np.percentile(train_z, [0.5, 99.5], axis=0)
    constants = _stats()
    trans = _label_analysis(TR2 / "labels", offsets, features, constants["kappa_T"],
                             bounds[0], bounds[1], constants=constants)
    result = {"training_z_bounds_p0_5_p99_5": bounds.tolist(), "transport": trans,
              "can_wb20": {"present": False, "reason": "없음"}}
    can_files = _can_paths()
    if all(p.is_file() for p in can_files):
        can_table_path = CAN4 / "candidates/round_0/table.npz"
        with np.load(can_table_path, allow_pickle=False) as table:
            can_candidate_rows = table["cand_index"].astype(np.int64)
        can_offsets = np.load(CAN4 / "graph/offsets.npy", mmap_mode="r", allow_pickle=False)
        can_features = np.load(CAN2_GRAPH / "neighbor_normalized.npy", mmap_mode="r", allow_pickle=False)
        can_consts = _load(CAN4 / "constants.json")
        ckappa = float(can_consts.get("kappa_new", 9.02490250731))
        can = _label_analysis(CAN4 / "labels", can_offsets, can_features, ckappa,
                              can_mode=True, constants=can_consts)
        can["candidate_table_rows"] = int(len(can_candidate_rows))
        can["kappa_new"] = ckappa
        result["can_wb20"] = {"present": True, "analysis": can,
                               "files": {str(p): _sha(p) for p in can_files}}
    _write_json(OUT / "L2.json", result)
    return result


def _inverse_raw_predictor():
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import v21gf_transport_data as data
    import v21iq_inverse
    model = v21iq_inverse._model_factory(data.CHUNK_DIM)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, data.STATE_DIM + data.GOAL_DIM), jnp.float32))["params"]
    params = [serial.from_bytes(template, (TR2 / f"inverse/seed_{i}.msgpack").read_bytes()) for i in range(5)]

    @jax.jit
    def apply(x):
        return jnp.stack([model.apply({"params": p}, x) for p in params])

    def predict(x):
        return np.asarray(apply(np.asarray(x, dtype=np.float32)), dtype=np.float64).mean(axis=0)
    return predict


def _nearest_other_demo(features, candidate_rows, candidate_demos, query_rows, query_demos, batch_size=64):
    import jax
    import jax.numpy as jnp
    feature_device = jnp.asarray(features[candidate_rows], dtype=jnp.float32)
    demo_device = jnp.asarray(candidate_demos, dtype=jnp.int32)

    @jax.jit
    def shortlist(q, qdemo):
        qn = jnp.sum(q*q, axis=1, keepdims=True)
        fn = jnp.sum(feature_device*feature_device, axis=1)[None, :]
        d2 = jnp.maximum(qn + fn - 2*jnp.matmul(q, feature_device.T, precision="highest"), 0.0)
        d2 = jnp.where(qdemo[:, None] == demo_device[None, :], jnp.inf, d2)
        return jax.lax.top_k(-d2, 32)[1]

    indices = np.empty(len(query_rows), dtype=np.int64)
    for start in range(0, len(query_rows), batch_size):
        end = min(start + batch_size, len(query_rows))
        q = np.asarray(features[query_rows[start:end]], dtype=np.float32)
        near = np.asarray(shortlist(jnp.asarray(q), jnp.asarray(query_demos[start:end], dtype=jnp.int32)), dtype=np.int64)
        target_rows = candidate_rows[near]
        target_features = features[target_rows].astype(np.float64)
        exact = np.sum((q.astype(np.float64)[:, None, :] - target_features)**2, axis=2, dtype=np.float64)
        for i in range(end-start):
            order = np.lexsort((target_rows[i], exact[i]))
            indices[start+i] = target_rows[i, order[0]]
    return indices


def stage_l3():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as learning
    from v21gf_task import TRANSPORT, goal
    from v21gf_transport_learning import inverse_predictor
    transport.OUT = TR2
    transport.SOURCE = SOURCE
    data.OUT = TR2
    data.SOURCE = SOURCE
    learning.OUT = TR2
    learning.SOURCE = SOURCE
    features = np.load(GRAPH / "neighbor_normalized.npy", mmap_mode="r", allow_pickle=False)
    observations = np.load(GRAPH / "observations.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(GRAPH / "offsets.npy", mmap_mode="r", allow_pickle=False)
    val_demo = np.load(GRAPH / "val_demo.npy", mmap_mode="r", allow_pickle=False)
    table = _make_candidate_table()
    cand_rows = np.asarray(table.cand_index, dtype=np.int64)
    cand_demo = _row_demos(offsets, cand_rows)
    pair_rows = np.concatenate([np.arange(int(lo), max(int(lo), int(hi)-5))
                                for lo, hi in zip(offsets[:-1], offsets[1:])])
    pair_val = val_demo[_row_demos(offsets, pair_rows)]
    val_rows = pair_rows[pair_val]
    selected = np.sort(np.random.default_rng(0).choice(val_rows, 2000, replace=False))
    query_demos = _row_demos(offsets, selected)
    target_b_source = _nearest_other_demo(features, cand_rows, cand_demo, selected, query_demos)
    target_a = selected + 5
    target_b = target_b_source + 5
    stats = _stats()
    predictor = inverse_predictor(0)
    raw_predictor = _inverse_raw_predictor()
    rows = {"A": [], "B": []}
    delta_z, delta_out = [], []
    actions = np.load(GRAPH / "actions.npy", mmap_mode="r", allow_pickle=False)
    phase = np.load(GRAPH / "phase.npy", mmap_mode="r", allow_pickle=False)
    normalized_s = np.load(GRAPH / "normalized.npy", mmap_mode="r", allow_pickle=False)
    # Keep the training bounds resident once; recomputing these percentiles in
    # every prediction batch scans the complete training memmap repeatedly.
    train_x = np.load(TR2 / "inverse/train_x.npy", mmap_mode="r", allow_pickle=False)
    train_z = np.asarray(train_x[:, 119:135], dtype=np.float32)
    train_low, train_high = np.percentile(train_z, [0.5, 99.5], axis=0)
    for lo in range(0, len(selected), 256):
        hi = min(len(selected), lo+256)
        rr = selected[lo:hi]
        s_obs = np.asarray(normalized_s[rr], dtype=np.float32)
        current = np.asarray(observations[rr], dtype=np.float64)
        for label, target_rows in (("A", target_a[lo:hi]), ("B", target_b[lo:hi])):
            target_obs = np.asarray(observations[target_rows], dtype=np.float64)
            z_raw = goal(TRANSPORT, current, target_obs, np.asarray(phase[rr], dtype=bool),
                         reference_distance=0.10)[0]
            z = data.normalize(z_raw, stats, "z")
            x = np.column_stack((s_obs, z)).astype(np.float32)
            raw_pred = raw_predictor(x)
            clipped = predictor(x)
            saturated = np.abs(raw_pred) > 1.0
            action_error = clipped.reshape(-1, 5, 14) - np.asarray(
                actions[rr[:, None] + np.arange(5)], dtype=np.float32).reshape(-1, 5, 14)
            arm_error = {}
            for arm, sl in (("robot0", slice(0, 7)), ("robot1", slice(7, 14))):
                e = action_error[..., sl]
                arm_error[arm] = {"position_p50_p90": _pct(np.linalg.norm(e[..., :3], axis=-1).ravel(), (50, 90)),
                                  "rotation_p50_p90": _pct(np.linalg.norm(e[..., 3:6], axis=-1).ravel(), (50, 90)),
                                  "gripper_p50_p90": _pct(np.abs(e[..., 6]).ravel(), (50, 90)),
                                  "saturated_fraction": _rate(np.count_nonzero(saturated.reshape(-1, 5, 14)[..., sl]),
                                                               saturated.reshape(-1, 5, 14)[..., sl].size)}
            rows[label].extend([{"row": int(r), "goal_z": z[i].tolist(),
                                 "goal_outside_train_range": bool(_outside_range(z[i], train_low, train_high)),
                                 "output": raw_pred[i].tolist(), "saturated": saturated[i].tolist(),
                                 "error": action_error[i].tolist()} for i, r in enumerate(rr)])
            if label == "A":
                rows["A_metrics"] = arm_error
            else:
                rows["B_metrics"] = arm_error
        za = np.asarray([x["goal_z"] for x in rows["A"][-len(rr):]], dtype=np.float64)
        zb = np.asarray([x["goal_z"] for x in rows["B"][-len(rr):]], dtype=np.float64)
        pa = np.asarray([x["output"] for x in rows["A"][-len(rr):]], dtype=np.float64)
        pb = np.asarray([x["output"] for x in rows["B"][-len(rr):]], dtype=np.float64)
        delta_z.extend(np.linalg.norm(za-zb, axis=1).tolist())
        delta_out.extend(np.linalg.norm(pa-pb, axis=1).tolist())
    lows, highs = train_low, train_high
    result = {"queries": len(selected), "seed": 0, "target_A_same_demo_successor_rows": int(len(target_a)),
              "target_B_cross_demo_nearest_source_rows": int(len(target_b_source)),
              "target_z_delta_l2_p50_p90": _pct(delta_z, (50, 90)),
              "raw_output_delta_l2_p50_p90": _pct(delta_out, (50, 90)),
              "A": {"output_saturation_fraction": _rate(sum(np.count_nonzero(x["saturated"]) for x in rows["A"]),
                                                            len(rows["A"])*70),
                    "z_outside_train_fraction": _rate(sum(x["goal_outside_train_range"] for x in rows["A"]), len(rows["A"])),
                    "action_error_by_arm": rows["A_metrics"]},
              "B": {"output_saturation_fraction": _rate(sum(np.count_nonzero(x["saturated"]) for x in rows["B"]),
                                                            len(rows["B"])*70),
                    "z_outside_train_fraction": _rate(sum(x["goal_outside_train_range"] for x in rows["B"]), len(rows["B"])),
                    "action_error_by_arm": rows["B_metrics"]},
              "train_z_p0_5_p99_5": [lows.tolist(), highs.tolist()],
              "sample_row_ids": selected.tolist(), "target_A_rows": target_a.tolist(),
              "target_B_source_rows": target_b_source.tolist(), "target_B_rows": target_b.tolist()}
    _write_json(OUT / "L3.json", result)
    return result


class _Pool:
    def __init__(self, workers):
        self.workers = int(workers)
        self.ctx = mp.get_context("spawn")
        self.tasks, self.messages = self.ctx.Queue(), self.ctx.Queue()
        self.replies = [self.ctx.Queue() for _ in range(self.workers)]
        self.procs = [self.ctx.Process(target=_env_worker, args=(i, self.tasks, self.messages, self.replies[i]),
                                       name=f"trd-env-{i}") for i in range(self.workers)]
        for p in self.procs:
            p.start()
        ready = {}
        while len(ready) < self.workers:
            kind, wid, body = self.messages.get(timeout=180.)
            if kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps(body, ensure_ascii=False))
            if kind == "ready":
                ready[int(wid)] = body
        if any(x["torch_loaded"] or x["jax_loaded"] for x in ready.values()):
            raise RuntimeError(f"forbidden framework imported in env worker: {ready}")
        if any((x["horizon"], x["action_dim"], x["observation_dim"]) != (800, 14, 59)
               for x in ready.values()):
            raise RuntimeError(f"Transport env schema mismatch: {ready}")
        self.ready = ready

    def execute(self, jobs, on_action, on_episode):
        for job in jobs:
            self.tasks.put(job)
        remaining = len(jobs)
        while remaining:
            msg = self.messages.get(timeout=180.)
            kind, wid, *payload = msg
            if kind == "action_request":
                req, task_id, frame, observation, previous, commands = payload
                try:
                    chunk, detail = on_action(task_id, int(frame), np.asarray(observation),
                                              None if previous is None else np.asarray(previous), commands)
                    self.replies[wid].put((req, "ok", chunk, detail))
                except BaseException as exc:
                    self.replies[wid].put((req, "error", f"{type(exc).__name__}: {exc}"))
                    raise
            elif kind == "task_done":
                on_episode(payload[0])
                remaining -= 1
            elif kind in ("task_error", "worker_error"):
                raise RuntimeError(json.dumps(payload[0], ensure_ascii=False))
        return {"worker_count": self.workers, "worker_ready": self.ready}

    def close(self):
        for _ in self.procs:
            self.tasks.put(None)
        stopped = set()
        deadline = time.monotonic() + 180.
        while len(stopped) < self.workers and time.monotonic() < deadline:
            try:
                kind, wid, _ = self.messages.get(timeout=1.)
            except queue.Empty:
                continue
            if kind == "stopped":
                stopped.add(wid)
        for p in self.procs:
            p.join(timeout=15.)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.)
        return {"stopped_workers": len(stopped)}


def _env_worker(worker_id, tasks, messages, replies):
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    env = None
    try:
        from v21gf_transport_env import make_env
        env = make_env(SOURCE)
        env.max_episode_length = 800
        import sys as _sys
        messages.put(("ready", worker_id, {"horizon": env.max_episode_length, "action_dim": env.action_space.shape[0],
                                           "observation_dim": len(env.get_observation()),
                                           "torch_loaded": "torch" in _sys.modules,
                                           "jax_loaded": "jax" in _sys.modules}))
        req_num = 0
        while True:
            job = tasks.get()
            if job is None:
                break
            try:
                task_id = str(job["task_id"])
                if job["kind"] == "demo":
                    env.reset()
                    observation = env.reset_to({"states": np.asarray(job["reset_state"], dtype=np.float64)})
                    reset_diff = float(np.max(np.abs(observation - np.asarray(job["data_obs"], dtype=np.float64))))
                else:
                    observation, _ = env.reset(options={"seed": int(job["seed"])})
                    reset_diff = None
                start_obs = np.asarray(observation, dtype=np.float64).copy()
                progress = [None] * 5
                _update_progress(progress, observation, start_obs, 0)
                frames, success, done = 0, False, False
                decisions, actions = [], []
                if job["policy"] == "R0":
                    demo_actions = np.asarray(job["actions"], dtype=np.float32)
                    for action in demo_actions:
                        if done or frames >= env.max_episode_length:
                            break
                        observation, reward, terminated, truncated, info = env.step(action)
                        frames += 1
                        actions.append(np.asarray(action, dtype=np.float32))
                        success = bool(success or float(reward) > 0 or float(info.get("success", 0)))
                        done = bool(terminated or truncated)
                        _update_progress(progress, observation, start_obs, frames)
                else:
                    previous = None
                    while not done and frames < env.max_episode_length:
                        req = (worker_id, req_num)
                        req_num += 1
                        messages.put(("action_request", worker_id, req, task_id, frames,
                                      np.asarray(observation, dtype=np.float64).copy(),
                                      None if previous is None else previous.copy(), tuple(actions[-5:])))
                        response = replies.get(timeout=180.)
                        if response[0] != req or response[1] != "ok":
                            raise RuntimeError(f"policy response mismatch: {response[1:]}")
                        chunk = np.asarray(response[2], dtype=np.float32).reshape(5, 14)
                        detail = response[3]
                        chunk_start = frames
                        chunk_actions = []
                        for action in np.clip(chunk, -1., 1.):
                            if done or frames >= env.max_episode_length:
                                break
                            previous = np.asarray(observation, dtype=np.float64).copy()
                            observation, reward, terminated, truncated, info = env.step(action)
                            actions.append(np.asarray(action, dtype=np.float32))
                            chunk_actions.append(np.asarray(action, dtype=np.float32))
                            frames += 1
                            success = bool(success or float(reward) > 0 or float(info.get("success", 0)))
                            done = bool(terminated or truncated)
                            _update_progress(progress, observation, start_obs, frames)
                        detail["executed_steps"] = int(frames - chunk_start)
                        decisions.append(detail)
                result = {"task_id": task_id, "policy": job["policy"], "kind": job["kind"],
                          "seed": job.get("seed"), "demo_id": job.get("demo_id"),
                          "success": bool(success), "length": int(frames),
                          "success_frame": int(frames) if success else None,
                          "demo_length": job.get("demo_length"),
                          "reset_max_abs_diff": reset_diff,
                          "success_frame_over_demo_length": (float(frames / job["demo_length"])
                              if success and job.get("demo_length") else None),
                          "progress_first_frame": progress, "decisions": decisions}
                messages.put(("task_done", worker_id, result))
            except BaseException as exc:
                messages.put(("task_error", worker_id, {"task_id": job.get("task_id"),
                                    "error_type": type(exc).__name__, "error": str(exc),
                                    "traceback": traceback.format_exc()}))
                break
    except BaseException as exc:
        messages.put(("worker_error", worker_id, {"error_type": type(exc).__name__, "error": str(exc),
                                                   "traceback": traceback.format_exc()}))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        messages.put(("stopped", worker_id, None))


def _update_progress(progress, observation, start, frame):
    obs = np.asarray(observation, dtype=np.float64)
    if progress[0] is None and np.linalg.norm(obs[32:35] - start[32:35]) >= .05:
        progress[0] = int(frame)
    if progress[1] is None and obs[20] - start[20] >= .05:
        progress[1] = int(frame)
    if progress[2] is None and np.linalg.norm(obs[9:12] - obs[18:21]) <= .05:
        progress[2] = int(frame)
    if progress[3] is None and obs[45] > 0:
        progress[3] = int(frame)
    if progress[4] is None and obs[46] > 0:
        progress[4] = int(frame)


def _runtime():
    import v21gf_transport as tr
    tr.OUT = TR2
    tr.SOURCE = SOURCE
    import v21gf_transport_data as data
    data.OUT = TR2
    data.SOURCE = SOURCE
    import v21gf_transport_learning as learning
    learning.OUT = TR2
    learning.SOURCE = SOURCE
    from v21gf_candidates import planner_decide, query_candidates
    from v21gf_phase import phase_sequence
    from v21gf_task import TRANSPORT, goal, raw_state
    stats = _stats()
    table = _make_candidate_table()
    features = np.load(GRAPH / "neighbor_normalized.npy", mmap_mode="r", allow_pickle=False)
    observations = np.load(GRAPH / "observations.npy", mmap_mode="r", allow_pickle=False)
    normalized_s = np.load(GRAPH / "normalized.npy", mmap_mode="r", allow_pickle=False)
    train_x = np.load(TR2 / "inverse/train_x.npy", mmap_mode="r", allow_pickle=False)
    train_z = np.asarray(train_x[:, 119:135], dtype=np.float32)
    z_bounds = np.percentile(train_z, [0.5, 99.5], axis=0)
    inverse_clip = learning.inverse_predictor(0)
    inverse_raw = _inverse_raw_predictor()
    flow_predict = learning.shared_flow().flow_predictor(0, 100000, 1)
    return {"data": data, "learning": learning, "planner_decide": planner_decide,
            "query_candidates": query_candidates, "phase_sequence": phase_sequence,
            "TRANSPORT": TRANSPORT, "goal": goal, "raw_state": raw_state, "stats": stats,
            "table": table, "features": features, "observations": observations,
            "normalized_s": normalized_s, "z_bounds": z_bounds,
            "inverse_clip": inverse_clip, "inverse_raw": inverse_raw, "flow_predict": flow_predict}


def _phase_from_commands(task_id, commands, phase_state, phase_sequence):
    tail, closed = phase_state.get(task_id, (np.empty((0, 14)), [False, False]))
    if commands:
        last = np.asarray(commands, dtype=np.float64)
        closed = [bool(phase_sequence(np.r_[last[:, index], 0.], preceding=tail[:, index],
                                      initial=closed[arm])[-1])
                  for arm, index in enumerate((6, 13))]
        tail = last[-4:]
    phase_state[task_id] = (tail, closed)
    return closed


def _predict_action(ctx, task, frame, observation, previous, commands, decision, phase_state,
                    t_prev, t_demo_bounds):
    data, stats = ctx["data"], ctx["stats"]
    phase = _phase_from_commands(task, commands, phase_state, ctx["phase_sequence"])
    obs = np.asarray(observation, dtype=np.float64)
    prev = None if previous is None else np.asarray(previous, dtype=np.float64)
    s = data.state_from_observations(obs, prev, stats)[None]
    target_row = None
    target_demo = None
    mode = None
    world_modes = None
    references = None
    d_current = None
    d_target = None
    if ctx["policy"] == "R1":
        if not task.startswith("demo_"):
            raise ValueError(f"R1 requires a demo-start task, got {task}")
        lo, hi = t_demo_bounds[task]
        q = data.normalize(ctx["raw_state"](ctx["TRANSPORT"], obs).astype(np.float32), stats, "T")
        last_start = max(0, hi - lo - 6)
        t0 = int(t_prev.get(task, 0))
        candidates = np.arange(t0, min(t0 + 20, last_start) + 1, dtype=np.int64)
        global_rows = lo + candidates
        distance = np.linalg.norm(np.asarray(ctx["features"][global_rows], dtype=np.float64) - q.astype(np.float64), axis=1)
        t_star = int(candidates[int(np.argmin(distance))])
        t_star_progress = int(t_star - t0)
        t_prev[task] = t_star
        target_row = int(lo + t_star + 5)
        target_demo = int(task[5:])
        d_current = float(_stats()["kappa_T"] * np.min(distance))
        d_target = float(_stats()["kappa_T"] * np.linalg.norm(q.astype(np.float64) - ctx["features"][target_row]))
        target_obs = ctx["observations"][target_row]
        z_raw, references, _, world_modes = ctx["goal"](ctx["TRANSPORT"], obs, target_obs,
                                                          phase, reference_distance=0.10)
        z_bar = data.normalize(z_raw, stats, "z")
        extra = {"t_star": t_star, "t_star_progress": t_star_progress}
    elif ctx["policy"] in ("R2", "R3"):
        q = data.normalize(ctx["raw_state"](ctx["TRANSPORT"], obs).astype(np.float32), stats, "T")
        query = ctx["query_candidates"](q, ctx["table"], float(stats["tau_T"]), float(stats["kappa_T"])).row(0)
        mode, target_row = ctx["planner_decide"](query, ctx["table"])
        selected_demo_row = int(target_row)
        target_demo = int(_row_demos(ctx["offsets"], [selected_demo_row])[0])
        d_current = float(stats["kappa_T"] * query.nearest_dist)
        d_target = float(stats["kappa_T"] * np.linalg.norm(q.astype(np.float64) -
                                                              ctx["features"][selected_demo_row].astype(np.float64)))
        target_obs = ctx["observations"][selected_demo_row]
        z_raw, refs_idx, _, world = ctx["goal"](ctx["TRANSPORT"], obs, target_obs, phase,
                                                 reference_distance=0.10)
        references = refs_idx
        world_modes = world
        z_bar = data.normalize(z_raw, stats, "z")
        extra = {"idx16_rows": ctx["table"].cand_index[query.idx16].tolist(),
                 "E_size": int(query.E_size), "nearest_dist": float(query.nearest_dist)}
    elif ctx["policy"] == "R4":
        if not task.startswith("seed_"):
            raise ValueError(f"R4 requires a seed-start task, got {task}")
        state = s[0]
        z_bar = ctx["flow_predict"](state, int(task.removeprefix("seed_")), int(decision))[0]
        extra = {}
    else:
        raise ValueError(f"unsupported policy task/decision: {task} {ctx['policy']}")
    model_input = np.column_stack((s, np.asarray(z_bar, dtype=np.float32).reshape(1, 16))).astype(np.float32)
    raw_action = ctx["inverse_raw"](model_input)[0]
    clipped_action = ctx["inverse_clip"](model_input)[0]
    detail = {"frame": int(frame), "decision": int(decision), "mode": mode,
              "target_row": target_row, "target_demo": target_demo,
              "d_step_current": d_current, "d_step_target": d_target,
              "z_bar": np.asarray(z_bar).reshape(-1).tolist(),
              "g_theta_preclip": np.asarray(raw_action).reshape(-1).tolist(),
              "world_modes": None if world_modes is None else np.asarray(world_modes, dtype=bool).reshape(-1).tolist(),
              "reference_objects": None if references is None else np.asarray(references, dtype=np.int64).reshape(-1).tolist(),
              "phase": list(phase), **extra}
    return clipped_action.reshape(5, 14), detail


def _demo_jobs(stage, selected):
    import h5py
    arrays = _graph_arrays()
    offsets, val_demo = arrays["offsets"], arrays["val_demo"]
    actions, obs = arrays["actions"], arrays["observations"]
    jobs, bounds, metadata = [], {}, {}
    with h5py.File(SOURCE, "r") as h5:
        demos = sorted(h5["data"], key=lambda x: int(x.removeprefix("demo_")))
        for demo_id in selected:
            lo, hi = int(offsets[demo_id]), int(offsets[demo_id+1])
            name = demos[demo_id]
            demo = h5[f"data/{name}"]
            job_id = f"demo_{demo_id:03d}"
            bounds[job_id] = (lo, hi)
            metadata[job_id] = {"demo_id": int(demo_id), "split": "val" if bool(val_demo[demo_id]) else "train",
                                "demo_length": hi-lo, "bounds": [lo, hi]}
            base = {"task_id": job_id, "kind": "demo", "policy": stage,
                    "demo_id": int(demo_id), "reset_state": np.asarray(demo["states"][0], dtype=np.float64),
                    "data_obs": np.asarray(obs[lo], dtype=np.float64), "demo_length": hi-lo}
            if stage == "R0":
                base["actions"] = np.asarray(actions[lo:hi], dtype=np.float32)
            jobs.append(base)
    return jobs, bounds, metadata


def _selected_demo_ids():
    val = np.asarray(np.load(GRAPH / "val_demo.npy", mmap_mode="r", allow_pickle=False), dtype=bool)
    val_ids = np.flatnonzero(val)
    train_ids = np.flatnonzero(~val)
    chosen_train = np.sort(np.random.default_rng(0).choice(train_ids, 20, replace=False))
    return np.sort(np.r_[val_ids, chosen_train]).astype(int).tolist(), set(map(int, val_ids)), chosen_train.tolist()


def _rollout_jobs(stage):
    if stage in ("R0", "R1", "R2"):
        selected, val, train = _selected_demo_ids()
        jobs, bounds, metadata = _demo_jobs(stage, selected)
        return jobs, bounds, metadata, {"demo_ids": selected, "val_demo_ids": sorted(val), "train_selected": train}
    jobs = [{"task_id": f"seed_{seed}", "kind": "seed", "policy": stage, "seed": seed}
            for seed in range(1000, 1050)]
    return jobs, {}, {j["task_id"]: {"seed": j["seed"], "split": "evaluation"} for j in jobs}, {}


def _stage_rollout(stage, workers):
    from v21gf_phase import phase_sequence
    jobs, bounds, metadata, sample_meta = _rollout_jobs(stage)
    directory = OUT / stage
    directory.mkdir(parents=True, exist_ok=True)
    episode_path = directory / "episodes.jsonl"
    existing = _read_jsonl(episode_path)
    done_ids = {e["task_id"] for e in existing}
    jobs = [j for j in jobs if j["task_id"] not in done_ids]
    if not jobs:
        return _summarize_rollout(stage, existing, sample_meta)
    runtime = _runtime()
    ctx = {**runtime, "policy": stage, "offsets": np.load(GRAPH / "offsets.npy", mmap_mode="r", allow_pickle=False)}
    phase_state, t_prev = {}, {}
    pool = _Pool(workers)
    started = time.perf_counter()
    try:
        def on_action(task_id, frame, observation, previous, commands):
            epmeta = metadata[task_id]
            if task_id.startswith("demo_"):
                decision = len([x for x in phase_state.get(task_id + "_decision_count", [])])
                # Decision number is exactly frame // 5 for all 5-step chunks.
                decision = frame // 5
            else:
                decision = frame // 5
            chunk, detail = _predict_action(ctx, task_id, frame, observation, previous, commands,
                                            decision, phase_state, t_prev, bounds)
            return chunk, detail

        def on_episode(result):
            meta = metadata.get(result["task_id"], {})
            result.update(meta)
            _append_jsonl(episode_path, result)
            existing.append(result)
            print(f"{stage} episode {len(existing)}/50 {result['task_id']} success={int(result['success'])}", flush=True)

        pool_meta = pool.execute(jobs, on_action, on_episode)
    finally:
        pool_close = pool.close()
    wall = time.perf_counter() - started
    result = _summarize_rollout(stage, existing, sample_meta)
    result.update({"wall_seconds_python": wall, "pool": pool_meta, "pool_close": pool_close,
                   "jobs_completed_this_stage_process": len(jobs)})
    if stage == "R3":
        baseline = {int(e["seed"]): bool(e["success"]) for e in _read_jsonl(TR2 / "eval/round_0/P/episodes.jsonl")}
        current = {int(e["seed"]): bool(e["success"]) for e in existing}
        result["reproduction"] = {"seed_matches": sum(current[k] == baseline[k] for k in current if k in baseline),
                                   "seeds_compared": len(set(current) & set(baseline)),
                                   "success_rate_difference": float(result["success_rate"] -
                                       _load(TR2 / "eval/round_0/P/summary.json")["success_rate"])}
    elif stage == "R4":
        baseline = {int(e["seed"]): bool(e["success"]) for e in _read_jsonl(TR2 / "eval/round_0/flow_100000/episodes.jsonl")}
        current = {int(e["seed"]): bool(e["success"]) for e in existing}
        result["reproduction"] = {"seed_matches": sum(current[k] == baseline[k] for k in current if k in baseline),
                                   "seeds_compared": len(set(current) & set(baseline)),
                                   "success_rate_difference": float(result["success_rate"] -
                                       _load(TR2 / "eval/round_0/flow_100000/summary.json")["success_rate"])}
    if stage in ("R1", "R2"):
        for split in ("val", "train"):
            group = [e for e in existing if e.get("split") == split]
            lengths = [e["length"] for e in group if e["success"]]
            result.setdefault("split_results", {})[split] = {
                "episodes": len(group), "successes": len(lengths), "success_rate": _rate(len(lengths), len(group)),
                "success_length_p50": _pct(lengths, (50,))[0]}
    _write_json(OUT / f"{stage}.json", result)
    return result


def _summarize_rollout(stage, episodes, sample_meta):
    lengths = [int(e["length"]) for e in episodes if e["success"]]
    progress_names = ("lid moved", "payload lifted", "payload delivered", "payload bin", "trash bin")
    progress = {}
    for success, label in ((True, "success"), (False, "failure")):
        group = [e for e in episodes if bool(e["success"]) == success]
        progress[label] = {"episodes": len(group), "reach_rate": {
            name: _rate(sum(e["progress_first_frame"][i] is not None for e in group), len(group))
            for i, name in enumerate(progress_names)}}
    result = {"stage": stage, "episodes": len(episodes), "successes": len(lengths),
              "success_rate": _rate(len(lengths), len(episodes)),
              "success_length_p50": _pct(lengths, (50,))[0],
              "demo_reset_max_abs_diff": max((e["reset_max_abs_diff"] for e in episodes
                                                if e.get("reset_max_abs_diff") is not None), default=None),
              "progress": progress, "sample": sample_meta}
    return result


def stage_rollout(stage, workers):
    result = _stage_rollout(stage, workers)
    return result


def stage_r0(workers): return stage_rollout("R0", workers)
def stage_r1(workers): return stage_rollout("R1", workers)
def stage_r2(workers): return stage_rollout("R2", workers)
def stage_r3(workers): return stage_rollout("R3", workers)
def stage_r4(workers): return stage_rollout("R4", workers)


def _rollout_decision_metrics(stage, episodes, low, high):
    flat = []
    run_lengths = []
    for ep in episodes:
        decisions = ep.get("decisions", [])
        previous_demo = None
        previous_row = None
        run_demo, run_length, run_start = None, 0, None
        for d in decisions:
            demo = d.get("target_demo")
            row = d.get("target_row")
            d["demo_switch"] = (None if previous_demo is None or demo is None else demo != previous_demo)
            d["time_progress"] = (int(row - previous_row) if row is not None and previous_row is not None
                                   and demo == previous_demo else None)
            if demo is not None and demo == run_demo:
                run_length += 1
            else:
                if run_demo is not None:
                    run_lengths.append({"length": run_length, "success": bool(ep["success"]),
                                        "frame": run_start})
                run_demo, run_length, run_start = demo, 1 if demo is not None else 0, int(d["frame"])
            d["episode_success"] = bool(ep["success"])
            z = d.get("z_bar")
            if z is not None:
                z = np.asarray(z, dtype=np.float64)
                if z.shape == (16,):
                    d["z_out"] = bool(np.any((z < low) | (z > high)))
                    d["z_out_arm0"] = bool(np.any((z[:8] < low[:8]) | (z[:8] > high[:8])))
                    d["z_out_arm1"] = bool(np.any((z[8:] < low[8:]) | (z[8:] > high[8:])))
            raw = d.get("g_theta_preclip")
            if raw is not None:
                x = np.asarray(raw, dtype=np.float64).reshape(5, 14)
                d["sat_arm0"] = float(np.mean(np.abs(x[:, :7]) > 1.0))
                d["sat_arm1"] = float(np.mean(np.abs(x[:, 7:]) > 1.0))
                d["sat_all"] = float(np.mean(np.abs(x) > 1.0))
            flat.append(d)
            previous_demo, previous_row = demo, row
        if run_demo is not None:
            run_lengths.append({"length": run_length, "success": bool(ep["success"]), "frame": run_start})
    def one(rows, runs):
        dcur = [d.get("d_step_current") for d in rows if d.get("d_step_current") is not None]
        dtgt = [d.get("d_step_target") for d in rows if d.get("d_step_target") is not None]
        transitions = [d for d in rows if d.get("demo_switch") is not None and
                       d.get("target_demo") is not None]
        prog = [d["time_progress"] for d in rows if d.get("time_progress") is not None]
        action_rows = [np.asarray(d["g_theta_preclip"], dtype=np.float64).reshape(5, 14)
                       for d in rows if d.get("g_theta_preclip") is not None]
        sat0 = sum(int(np.count_nonzero(np.abs(x[:, :7]) > 1.0)) for x in action_rows)
        sat1 = sum(int(np.count_nonzero(np.abs(x[:, 7:]) > 1.0)) for x in action_rows)
        sat0_n = sum(int(x[:, :7].size) for x in action_rows)
        sat1_n = sum(int(x[:, 7:].size) for x in action_rows)
        return {"decisions": len(rows), "d_step_current_p10_p50_p90": _pct(dcur),
                "d_step_target_p10_p50_p90": _pct(dtgt),
                "z_out_rate": _rate(sum(d.get("z_out", False) for d in rows if "z_out" in d),
                                    sum("z_out" in d for d in rows)),
                "z_out_arm0_rate": _rate(sum(d.get("z_out_arm0", False) for d in rows if "z_out_arm0" in d),
                                          sum("z_out_arm0" in d for d in rows)),
                "z_out_arm1_rate": _rate(sum(d.get("z_out_arm1", False) for d in rows if "z_out_arm1" in d),
                                          sum("z_out_arm1" in d for d in rows)),
                "g_theta_saturation_arm0_rate": _rate(sat0, sat0_n),
                "g_theta_saturation_arm1_rate": _rate(sat1, sat1_n),
                "demo_transition_rate": _rate(sum(d["demo_switch"] for d in transitions), len(transitions)),
                "consecutive_length_p50": _pct([r["length"] for r in runs], (50,))[0],
                "time_progress_p50": _pct(prog, (50,))[0],
                "world_mode_arm0_rate": _rate(sum(bool(d["world_modes"][0]) for d in rows
                                                    if d.get("world_modes") is not None),
                                                sum(d.get("world_modes") is not None for d in rows)),
                "world_mode_arm1_rate": _rate(sum(bool(d["world_modes"][1]) for d in rows
                                                    if d.get("world_modes") is not None),
                                                sum(d.get("world_modes") is not None for d in rows))}
    result = {"all": one(flat, run_lengths), "success": {}, "failure": {}, "frame_bins": {}}
    for success, label in ((True, "success"), (False, "failure")):
        rows = [d for d in flat if d["episode_success"] == success]
        runs = [r for r in run_lengths if r["success"] == success]
        result[label] = one(rows, runs)
    for _, _, label in FRAME_BINS:
        result["frame_bins"][label] = {}
        for success, outcome in ((True, "success"), (False, "failure")):
            rows = [d for d in flat if d["episode_success"] == success and _frame_bin(d["frame"]) == label]
            runs = [r for r in run_lengths if r["success"] == success and _frame_bin(r["frame"]) == label]
            result["frame_bins"][label][outcome] = one(rows, runs)
    return result


def _read_rollout(stage):
    return _read_jsonl(OUT / stage / "episodes.jsonl")


def _episode_progress_table(episodes):
    names = ("lid moved", "payload lifted", "payload delivered", "payload bin", "trash bin")
    result = {}
    for label, success in (("success", True), ("failure", False)):
        group = [e for e in episodes if bool(e["success"]) == success]
        result[label] = {"episodes": len(group), **{
            name: {"reach_fraction": _rate(sum(e["progress_first_frame"][i] is not None for e in group), len(group)),
                   "first_frame_p50_p90": _pct([e["progress_first_frame"][i] for e in group
                                                 if e["progress_first_frame"][i] is not None], (50, 90))}
            for i, name in enumerate(names)}}
    return result


def _git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def _nvidia_summary():
    p = OUT / "logs/nvidia-smi.txt"
    if not p.is_file():
        return "없음"
    text = p.read_text(errors="replace")
    lines = [x.strip() for x in text.splitlines() if "NVIDIA" in x or "CUDA Version" in x or "GPU  Name" in x]
    return " / ".join(lines[:3]) if lines else text.strip().splitlines()[0]


def stage_report():
    l1, l2, l3 = [_load(OUT / f"{x}.json") for x in ("L1", "L2", "L3")]
    stages = ["gate", "L1", "L2", "L3", "R0", "R1", "R2", "R3", "R4"]
    results = {s: _load(OUT / f"{s}.json") for s in ("R0", "R1", "R2", "R3", "R4")}
    episodes = {s: _read_rollout(s) for s in results}
    train_x = np.load(TR2 / "inverse/train_x.npy", mmap_mode="r", allow_pickle=False)
    z_bounds = np.percentile(np.asarray(train_x[:, 119:135]), [0.5, 99.5], axis=0)
    decision_metrics = {s: _rollout_decision_metrics(s, episodes[s], z_bounds[0], z_bounds[1])
                        for s in ("R1", "R2", "R3", "R4")}
    report = []
    def section(title): report.extend((f"## {title}", ""))
    def table(headers, rows):
        report.append("| " + " | ".join(map(str, headers)) + " |")
        report.append("|" + "|".join("---" for _ in headers) + "|")
        for row in rows:
            report.append("| " + " | ".join("—" if x is None else str(x) for x in row) + " |")
        report.append("")
    section("1. 동기화·입력")
    sync = OUT / "gates/input.json"
    gate = _load(sync)
    report.extend((f"- branch `{gate['branch']}`, HEAD `{gate['head']}`, c594f6c ancestor `{int(gate['ancestor_c594f6c'])}`.",
                   f"- rollout implementation HEAD `d8ceffa`.",
                   f"- 원본 SHA256 `{gate['files'].get(str(SOURCE))}`, shape `{gate['source_shape']}`.",
                   f"- graph symlink `{gate['graph_symlink_target']}`.",
                   f"- constants: perturb_scale `{gate['constants'].get('perturb_scale')}`, τ_T `{gate['constants'].get('tau_T')}`, κ_T `{gate['constants'].get('kappa_T')}`.",
                   f"- Can WB20 comparison `{ 'available' if gate['can_wb20']['present'] else '없음' }`.",
                   f"- nvidia-smi `{_nvidia_summary()}`.",
                   f"- 절전 억제 `{_load(OUT / 'sleep_inhibit.json').get('method','unknown') if (OUT/'sleep_inhibit.json').is_file() else 'systemd-inhibit'}`, 절전 이벤트 수 `{_load(OUT / 'sleep_inhibit.json').get('suspend_event_count',0) if (OUT/'sleep_inhibit.json').is_file() else 0}`.", ""))
    table(("입력 경로", "SHA256"), ((str(p.relative_to(ROOT)) if ROOT in p.parents else str(p), h)
                                      for p, h in sorted(((Path(k), v) for k,v in gate["files"].items()), key=lambda x:x[0].as_posix())))
    section("2. L1 기존 P 결정")
    table(("mode", "결정 수", "목표 d_step p10/p50/p90", "nearest d_step p50"),
          ((mode, item["decisions"], item["target_d_step_p10_p50_p90"], item["nearest_d_step_p50"])
           for mode,item in l1["P_by_mode"]["modes"].items()))
    report.extend((f"- 같은 demo `(j,j+5)` d_step p10/p50/p90 `{l1['same_demo_j_to_j5_d_step_p10_p50_p90']}`.", ""))
    top=l1["P_by_mode"]
    table(("항목", "값"), ((k, top[k]) for k in ("demo_transition_rate", "transition_count", "transition_denominator",
             "consecutive_length_p50_p90", "time_progress_p10_p50_p90", "time_progress_lt0_rate",
             "time_progress_gt15_rate", "target_same_demo_as_idx16_0_rate")))
    table(("success/failure", "frame", "decisions", "E n", "E target d_step", "E nearest p50", "return n",
           "return target d_step", "return nearest p50", "demo transition", "same-demo run p50/p90", "progress p10/p50/p90", "back rate", ">15 rate"),
          ((outcome, frame, d["decisions"], d["modes"]["E"]["decisions"], d["modes"]["E"]["target_d_step_p10_p50_p90"],
            d["modes"]["E"]["nearest_d_step_p50"], d["modes"]["return"]["decisions"],
            d["modes"]["return"]["target_d_step_p10_p50_p90"], d["modes"]["return"]["nearest_d_step_p50"],
            d["demo_transition_rate"], d["consecutive_length_p50_p90"], d["time_progress_p10_p50_p90"],
            d["time_progress_lt0_rate"], d["time_progress_gt15_rate"])
           for (key,d) in l1["P_success_failure_frame_bins"].items()
           for outcome,frame in [key.split("/",1)]))
    report.extend((f"- 목표 demo가 idx16[0]과 같은 비율 `{l1['P_by_mode']['target_same_demo_as_idx16_0_rate']}`.", ""))
    table(("flow frame", "결정 수", "nearest d_step p50"),
          ((frame, d["decisions"], d["nearest_d_step_p50"])
           for frame,d in l1["flow_100000_nearest_d_step_p50_by_frame_bin"].items()))
    section("3. L2 라운드 0 라벨")
    table(("데이터/variant", "original label rows", "same-demo k queries", "same-demo k p10/p50/p90", "k>10 mass", "k>20 mass", "k<0 mass",
           "z out rate w>0.01", "pert source d_step p50/p90", "pert top-goal d_step p50/p90"),
          [("Transport original", l2["transport"]["variants"]["0"].get("rows"),
            l2["transport"]["same_demo_weighted_k_queries"],
            l2["transport"]["same_demo_weighted_k_p10_p50_p90"],
            *l2["transport"]["same_demo_weight_mass_k_gt10_gt20_lt0"],
            l2["transport"]["variants"]["0"].get("z_out_rate_w_gt_0_01"), None, None)] +
          [(f"Transport perturbation {variant}", v.get("rows"), None, None, None, None, None,
            v.get("z_out_rate_w_gt_0_01"),
            v.get("distance_to_source_p50_p90"), v.get("distance_to_top_weight_goal_p50_p90"))
           for variant,v in l2["transport"]["variants"].items() if variant != "0"] +
          ([("Can WB20 original", l2["can_wb20"]["analysis"]["variants"]["0"].get("rows"),
             l2["can_wb20"]["analysis"]["same_demo_weighted_k_queries"],
             l2["can_wb20"]["analysis"]["same_demo_weighted_k_p10_p50_p90"],
             *l2["can_wb20"]["analysis"]["same_demo_weight_mass_k_gt10_gt20_lt0"], None, None, None, None)]
           if l2["can_wb20"]["present"] else [("Can WB20", "없음", "없음", "없음", "없음", "없음", "없음", "없음", "없음", "없음")]))
    report.extend((f"- train z̄ p0.5/p99.5 `{l2['training_z_bounds_p0_5_p99_5']}`.", ""))
    section("4. L3 gθ")
    table(("항목", "값"), ((k,v) for k,v in l3.items() if k not in
                             ("sample_row_ids", "target_A_rows", "target_B_source_rows", "target_B_rows")))
    section("5. Rollout 요약")
    table(("기준", "성공률", "성공 길이 p50"),
          (("v2.1gf-tr2 P", 0.22, 363), ("v2.1gf-tr2 flow 100k", 0.20, 455.5),
           ("BC", 0.436, 594.9), ("GSR", 0.42, 463.2)))
    table(("run", "episodes", "successes", "success rate", "success length p50", "reset max abs diff"),
          ((s,results[s]["episodes"],results[s]["successes"],results[s]["success_rate"],
            results[s]["success_length_p50"],results[s]["demo_reset_max_abs_diff"]) for s in results))
    for s in ("R0","R1","R2","R3","R4"):
        table((s,"outcome","episodes", "progress reach rate: lid/lift/deliver/payload-bin/trash-bin"),
              ((s,outcome,values["episodes"],[values["reach_rate"][n] for n in
               ("lid moved","payload lifted","payload delivered","payload bin","trash bin")])
               for outcome,values in results[s]["progress"].items()))
    table(("demo", "split", "demo length", "success", "length", "success frame", "success frame/demo length", "reset max abs diff"),
          ((e.get("demo_id"),e.get("split"),e.get("demo_length"),int(e["success"]),e["length"],e.get("success_frame"),
            e.get("success_frame_over_demo_length"),e.get("reset_max_abs_diff")) for e in episodes["R0"]))
    table(("run", "split", "episodes", "successes", "success rate", "success length p50"),
          ((s,k,v["episodes"],v["successes"],v["success_rate"],v["success_length_p50"])
           for s in ("R1","R2") for k,v in results[s].get("split_results",{}).items()))
    table(("reproduction", "seed matches", "seeds compared", "success rate difference"),
          ((s,results[s]["reproduction"]["seed_matches"],results[s]["reproduction"]["seeds_compared"],
            results[s]["reproduction"]["success_rate_difference"]) for s in ("R3","R4")))
    section("6. Rollout 결정 지표")
    for s in ("R1","R2","R3","R4"):
        metrics=decision_metrics[s]
        table((s,"group","decisions","d_step current p10/p50/p90","d_step target p10/p50/p90","z̄ outside all/arm0/arm1",
               "gθ saturation arm0/arm1","demo transition","same-demo run p50","time progress p50","world arm0/arm1"),
              [(s,"all",metrics["all"]["decisions"],metrics["all"]["d_step_current_p10_p50_p90"],
                metrics["all"]["d_step_target_p10_p50_p90"],
                [metrics["all"]["z_out_rate"],metrics["all"]["z_out_arm0_rate"],metrics["all"]["z_out_arm1_rate"]],
                [metrics["all"]["g_theta_saturation_arm0_rate"],metrics["all"]["g_theta_saturation_arm1_rate"]],
                metrics["all"]["demo_transition_rate"],metrics["all"]["consecutive_length_p50"],
                metrics["all"]["time_progress_p50"],[metrics["all"]["world_mode_arm0_rate"],metrics["all"]["world_mode_arm1_rate"]])] +
              [(s,outcome,m["decisions"],m["d_step_current_p10_p50_p90"],m["d_step_target_p10_p50_p90"],
                [m["z_out_rate"],m["z_out_arm0_rate"],m["z_out_arm1_rate"]],
                [m["g_theta_saturation_arm0_rate"],m["g_theta_saturation_arm1_rate"]],m["demo_transition_rate"],
                m["consecutive_length_p50"],m["time_progress_p50"],
                [m["world_mode_arm0_rate"],m["world_mode_arm1_rate"]]) for outcome,m in
               (("success",metrics["success"]),("failure",metrics["failure"]))] +
              [(s,f"{frame}/{outcome}",m["decisions"],m["d_step_current_p10_p50_p90"],m["d_step_target_p10_p50_p90"],
                [m["z_out_rate"],m["z_out_arm0_rate"],m["z_out_arm1_rate"]],
                [m["g_theta_saturation_arm0_rate"],m["g_theta_saturation_arm1_rate"]],m["demo_transition_rate"],
                m["consecutive_length_p50"],m["time_progress_p50"],
                [m["world_mode_arm0_rate"],m["world_mode_arm1_rate"]]) for frame,bins in metrics["frame_bins"].items()
               for outcome,m in bins.items()])
    actions = np.load(GRAPH / "actions.npy", mmap_mode="r", allow_pickle=False)
    sat = np.mean(np.abs(np.asarray(actions, dtype=np.float32)) >= .999, axis=0)
    table(("data action |a|≥0.999", "arm0", "arm1"), (("fraction over dataset",float(np.mean(sat[:7])),float(np.mean(sat[7:14]))),))
    section("7. Rollout sources")
    table(("source", "episode JSONL", "episodes"),
          ((s,str((OUT/s/"episodes.jsonl").relative_to(ROOT)),len(episodes[s])) for s in episodes))
    section("8. 단계 자원")
    resource_rows=[]
    for s in stages:
        p=OUT/f"logs/{s}.resources.json"
        if not p.is_file():
            continue
        x=_load(p)
        resource_rows.append((s,x.get("memory_max_bytes"),x.get("workers"),x.get("wall_seconds"),
                              x.get("throughput_per_second"),x.get("max_process_tree_pss_bytes"),
                              x.get("max_process_tree_rss_bytes_record_only"),x.get("exit_code"),x.get("gpu")))
    table(("stage","MemoryMax B","W","wall s","throughput/s","PSS max B","RSS max B","exit","GPU"),resource_rows)
    attempts=[]
    for p in sorted((OUT/"logs").glob("*.attempt.*")):
        for exit_file in p.glob("*.exit-code"):
            attempts.append((str(p.relative_to(OUT)),exit_file.read_text().strip()))
    table(("failed/archived attempt","exit code"),attempts or [("없음","없음")])
    section("9. 산출물·커밋")
    report.append(f"- `{OUT.relative_to(ROOT)}`")
    for line in _git("log","--oneline","origin/quasi_develop..HEAD").splitlines():
        report.append(f"- `{line}`")
    report.extend(("", "## push 명령", "", "- QC: 변경 없음", "- FQL: 변경 없음", "- DQC: 변경 없음", "", "```bash",
                   "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
                   "```", ""))
    path=ROOT/"docs/reports/v2.1gf_trd_transport_diag.md"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("\n".join(report))
    return {"report":str(path),"lines":len(report),"commit_entries":len(_git("log","--oneline","origin/quasi_develop..HEAD").splitlines())}


def main():
    stage = sys.argv[1]
    workers = int(os.environ.get("V21GF_WORKERS", "1"))
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "gate": result=stage_gate()
    elif stage == "L1": result=stage_l1()
    elif stage == "L2": result=stage_l2()
    elif stage == "L3": result=stage_l3()
    elif stage == "R0": result=stage_r0(workers)
    elif stage == "R1": result=stage_r1(workers)
    elif stage == "R2": result=stage_r2(workers)
    elif stage == "R3": result=stage_r3(workers)
    elif stage == "R4": result=stage_r4(workers)
    elif stage == "report": result=stage_report()
    else: raise ValueError(f"unknown stage {stage}")
    _write_json(OUT / f"{stage}.result.json", result)
    print(json.dumps(_jsonable(result), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
