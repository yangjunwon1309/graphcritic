#!/usr/bin/env python3
"""Offline diagnosis of v2.1fq arrival-model coordinate paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]
import numpy as np
import v21fq_learned_arrival as fq

SOURCE = fq.OUT
CHECK = ROOT / "outputs/robomimic/square_mh/v21oc/learned_arrival_check"
META = fq.META_PATH
DATA = fq.DATA


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def save_npy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _check_files():
    expected = [
        SOURCE / "candidate_x.npy", SOURCE / "candidate_actions.npy", fq.OLD / "candidate_s0.npy",
        fq.OLD / "candidate_s2.npy", SOURCE / "candidate_s3.npy", SOURCE / "candidate_row_map.json",
        SOURCE / "offline_tables.json", SOURCE / "train_rows.npy", SOURCE / "val_rows.npy",
        SOURCE / "demo_offsets.npy", SOURCE / "demo_ids.npy", SOURCE / "end_rows.npy",
        SOURCE / "split.json", SOURCE / "input_gate.json", SOURCE / "prepare.json",
        DATA, fq.GRAPH / "cost_steps.npy", fq.OLD / "cache/normalized_obs.npy",
        fq.OLD / "cache/local_cov_inverse.npy", fq.LOCAL / "q_d1_k16_s0.npy",
        fq.LOCAL / "q_d1_k16_s2.npy", fq.LOCAL / "q_d2_k16_s0.npy",
        fq.LOCAL / "q_d2_k16_s2.npy", META,
    ]
    expected += [SOURCE / f"training/seed_{seed}/{name}"
                 for seed in range(5) for name in ("best_params.msgpack", "result.json", "history.json")]
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing v2.1fq inputs: " + ", ".join(missing))
    meta = json.loads(META.read_text())
    if sha(DATA) != fq.EXPECTED["subset"] or sha(META) != fq.EXPECTED["metadata"]:
        raise RuntimeError("subset or metadata SHA mismatch")
    if sha(fq.GRAPH / "cost_steps.npy") != fq.EXPECTED["cost"]:
        raise RuntimeError("cost_steps SHA mismatch")
    models = []
    for seed in range(5):
        result = json.loads((SOURCE / f"training/seed_{seed}/result.json").read_text())
        model_path = SOURCE / f"training/seed_{seed}/best_params.msgpack"
        digest = sha(model_path)
        if digest != result["params_sha256"]:
            raise RuntimeError(f"seed {seed} params SHA mismatch")
        models.append({"seed": seed, "params_sha256": digest, "best_step": result["best_step"],
                       "stopped_step": result["stopped_step"],
                       "best_validation_mse": result["best_validation_mse"],
                       "stored_convention": result.get("input_output_convention", "raw_observation_and_raw_delta")})
    arrays = {}
    array_paths = {"candidate_x": SOURCE / "candidate_x.npy",
                   "candidate_actions": SOURCE / "candidate_actions.npy",
                   "candidate_s0": fq.OLD / "candidate_s0.npy",
                   "candidate_s2": fq.OLD / "candidate_s2.npy",
                   "candidate_s3": SOURCE / "candidate_s3.npy"}
    for name, path in array_paths.items():
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        arrays[name] = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if arrays["candidate_x"]["shape"] != [116, 32, 23] or arrays["candidate_actions"]["shape"] != [116, 32, 35]:
        raise RuntimeError(f"candidate shapes mismatch: {arrays}")
    value = {"passed": True, "source_dir": str(SOURCE), "subset_sha256": sha(DATA),
             "metadata_sha256": sha(META), "cost_steps_sha256": sha(fq.GRAPH / "cost_steps.npy"),
             "standardization_mean_23": meta["observation_mean"],
             "standardization_std_23": meta["observation_std"], "candidate_arrays": arrays,
             "predictor_models": models, "candidate_count": 3712, "decision_count": 116}
    write_json(CHECK / "input_gate.json", value)
    print(json.dumps(value, indent=2), flush=True)


def _raw_hdf5():
    import h5py
    meta = json.loads(META.read_text())
    out_path = CHECK / "raw_observations_hdf5.npy"
    if out_path.is_file():
        return np.load(out_path, mmap_mode="r", allow_pickle=False), meta
    pieces = []
    with h5py.File(DATA, "r") as hdf:
        for name in meta["demo_order"]:
            group = hdf[f"data/{name}/obs"]
            pieces.append(np.concatenate([np.asarray(group[key], dtype=np.float64) for key in
                ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")], axis=1))
    rows = np.concatenate(pieces, axis=0)
    if rows.shape != (fq.N_NODES, 23):
        raise RuntimeError(f"HDF5 observation shape mismatch: {rows.shape}")
    save_npy(out_path, rows)
    return np.load(out_path, mmap_mode="r", allow_pickle=False), meta


def alignment():
    import h5py
    raw, meta = _raw_hdf5()
    paths = {key: fq._local_path(value) for key, value in meta["files"].items()}
    source_obs = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    with h5py.File(DATA, "r") as hdf:
        lengths = [int(hdf[f"data/{name}/actions"].shape[0]) for name in meta["demo_order"]]
        offsets = np.r_[0, np.cumsum(lengths)]
        per_demo = []
        source_first = []
        hdf_first = []
        for ix, (name, start, stop) in enumerate(zip(meta["demo_order"], offsets[:-1], offsets[1:])):
            left = np.asarray(source_obs[int(start):int(stop)], dtype=np.float64)
            right = np.asarray(raw[int(start):int(stop)], dtype=np.float64)
            per_demo.append({"demo": name, "rows": int(stop-start),
                             "max_abs_difference": float(np.max(np.abs(left-right))),
                             "first_row_max_abs_difference": float(np.max(np.abs(left[0]-right[0])))})
            source_first.append(left[0])
            hdf_first.append(right[0])
        first_matrix = np.asarray(source_first)
        best = []
        for i, value in enumerate(first_matrix):
            distance = np.max(np.abs(np.asarray(hdf_first) - value[None, :]), axis=1)
            j = int(np.argmin(distance))
            best.append({"source_demo_index": i, "closest_hdf5_order_index": j,
                         "closest_demo": meta["demo_order"][j], "max_abs_difference": float(distance[j])})
    result = {"source_shape": list(source_obs.shape), "hdf5_shape": list(raw.shape),
              "demo_count": len(per_demo), "rows_by_demo_match": int(sum(x["rows"] for x in per_demo)),
              "all_demo_row_lengths": [x["rows"] for x in per_demo], "per_demo_comparison": per_demo,
              "source_first_row_to_hdf5_first_row_nearest": best}
    write_json(CHECK / "hdf5_memmap_alignment.json", result)
    print(json.dumps(result, indent=2), flush=True)


def data():
    raw, meta = _raw_hdf5()
    paths = {key: fq._local_path(value) for key, value in meta["files"].items()}
    raw_mmap = np.load(paths["observations"], mmap_mode="r", allow_pickle=False)
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    val_rows = np.load(SOURCE / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    train_rows = np.load(SOURCE / "train_rows.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    ids = np.load(SOURCE / "demo_ids.npy", mmap_mode="r", allow_pickle=False)
    xnorm = np.load(fq.OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    raw_diff = float(np.max(np.abs(np.asarray(raw) - np.asarray(raw_mmap))))
    normalized_diff = float(np.max(np.abs((np.asarray(raw) - mean) / std - np.asarray(xnorm))))
    phi_train = fq._phi(actions[train_rows])
    train_delta = (np.asarray(raw[train_rows + 5]) - np.asarray(raw[train_rows])) / std
    train_delta = np.asarray(train_delta, dtype=np.float64)
    val_x = (np.asarray(raw[val_rows], dtype=np.float64) - mean) / std
    val_target = (np.asarray(raw[val_rows + 5], dtype=np.float64) - mean) / std
    val_a = np.asarray(actions[val_rows], dtype=np.float64)
    train_open = np.asarray(raw[train_rows, 7] >= 0.02)
    val_open = np.asarray(raw[val_rows, 7] >= 0.02)
    s2 = np.empty_like(val_x)
    s2_models = {}
    for label, tr_mask, va_mask in (("open", train_open, val_open), ("closed", ~train_open, ~val_open)):
        w, b = fq._fit_ridge(phi_train[tr_mask], train_delta[tr_mask])
        s2[va_mask] = val_x[va_mask] + fq._phi(val_a[va_mask]) @ w + b
        s2_models[label] = {"training_rows": int(tr_mask.sum()), "coef_shape": list(w.shape)}
    # Save only the small validation arrays; the full raw HDF5 reconstruction is a memmap artifact.
    for name, value in (("val_rows", val_rows), ("val_raw_x", raw[val_rows]),
                        ("val_raw_target", raw[val_rows + 5]), ("val_x_normalized", val_x),
                        ("val_target_normalized", val_target), ("val_actions", val_a),
                        ("val_s2_normalized", s2), ("val_open", val_open), ("val_demo_ids", ids[val_rows])):
        save_npy(CHECK / f"{name}.npy", value)
    value = {"hdf5_observation_shape": list(raw.shape), "hdf5_vs_source_memmap_max_abs": raw_diff,
             "hdf5_standardized_vs_graph_memmap_max_abs": normalized_diff,
             "validation_rows": int(len(val_rows)), "validation_demos": 15,
             "train_demos": 135, "train_only_s2_models": s2_models,
             "eef_position_mean_3": mean[:3].tolist(), "eef_position_std_3": std[:3].tolist()}
    write_json(CHECK / "data_alignment.json", value)
    print(json.dumps(value, indent=2), flush=True)


def _error_stats(pred, target, mean, std, helper):
    values = helper(pred, target, mean, std)
    return {name: {"p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90))}
            for name, a in values.items()}


def inputs():
    meta, _ = fq._metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    rows = json.loads((SOURCE / "candidate_row_map.json").read_text())["rows"]
    targets = json.loads(fq.TARGETS.read_text())
    if len(rows) != 116 or len(targets) != 116:
        raise RuntimeError(f"candidate row counts differ: {len(rows)} vs {len(targets)}")
    stored_x = np.load(SOURCE / "candidate_x.npy", mmap_mode="r", allow_pickle=False)
    stored_a = np.load(SOURCE / "candidate_actions.npy", mmap_mode="r", allow_pickle=False)
    s2_x = np.empty_like(stored_x, dtype=np.float64)
    s2_a = np.empty_like(stored_a, dtype=np.float64)
    raw_base = np.empty_like(s2_x)
    proposal_a = np.empty_like(s2_a)
    dataset_chunks = np.load(fq._metadata()[1]["action_chunks"], mmap_mode="r", allow_pickle=False)
    episode_cache = {}
    max_proposal_execution = 0.0
    for ix, (row, detail) in enumerate(zip(rows, targets)):
        if int(row["row"]) != ix or (int(row["seed"]) != int(detail["seed"])) \
                or int(row["decision"]) != int(detail["decision"]) or int(row["t"]) != int(detail["t"]):
            raise RuntimeError(f"candidate row ordering mismatch at {ix}")
        seed, decision = int(detail["seed"]), int(detail["decision"])
        if seed not in episode_cache:
            with np.load(fq.BASELINE / f"seed_{seed}.npz", allow_pickle=False) as ep:
                episode_cache[seed] = {key: np.asarray(ep[key]) for key in
                                       ("observation", "proposals", "execution_chunks", "env_t")}
        episode = episode_cache[seed]
        raw = np.asarray(episode["observation"][decision], dtype=np.float64)
        proposal = np.asarray(episode["proposals"][decision, :, :35], dtype=np.float64)
        executed = np.asarray(episode["execution_chunks"][decision], dtype=np.float64)
        if int(episode["env_t"][decision]) != int(detail["t"]):
            raise RuntimeError(f"candidate frame mismatch at {ix}")
        raw_base[ix] = raw
        s2_x[ix] = (raw - mean) / std
        proposal_a[ix] = proposal
        s2_a[ix] = proposal
        max_proposal_execution = max(max_proposal_execution,
                                     float(np.max(np.abs(proposal - executed))))
    x_expected = (raw_base - mean) / std
    dataset_flat = np.asarray(dataset_chunks, dtype=np.float64).reshape(-1, 5, 7)
    cand_flat = np.asarray(stored_a, dtype=np.float64).reshape(-1, 5, 7)
    candidate_range = {"min": float(np.min(stored_a)), "max": float(np.max(stored_a))}
    dataset_range = {"min": float(np.min(dataset_chunks)), "max": float(np.max(dataset_chunks))}
    outside = np.asarray(stored_a) < np.asarray(dataset_chunks).min(axis=0) - 1e-12
    outside |= np.asarray(stored_a) > np.asarray(dataset_chunks).max(axis=0) + 1e-12
    max_x = float(np.max(np.abs(s2_x - stored_x)))
    max_a = float(np.max(np.abs(s2_a - stored_a)))
    if max_x > 1e-7 or max_a > 1e-7 or max_proposal_execution > 1e-7:
        raise RuntimeError(f"candidate input mismatch x={max_x} a={max_a} proposal_execution={max_proposal_execution}")
    np.savez_compressed(CHECK / "candidate_inputs_s2.npz", x=s2_x, actions=s2_a, raw_observation=raw_base)
    np.savez_compressed(CHECK / "candidate_inputs_s3.npz", x=np.asarray(stored_x), actions=np.asarray(stored_a))
    value = {"candidate_rows": len(rows), "row_order_equal": True,
             "x_max_abs_difference_s2_vs_f_theta": max_x,
             "x_max_abs_difference_by_dimension": np.max(np.abs(s2_x - stored_x), axis=(0, 1)).tolist(),
             "action_max_abs_difference_s2_vs_f_theta": max_a,
             "action_max_abs_difference_by_dimension": np.max(np.abs(s2_a - stored_a), axis=(0, 1)).tolist(),
             "max_abs_proposal_vs_execution_chunk": max_proposal_execution,
             "raw_observation_to_standardized_x_max_abs": float(np.max(np.abs(x_expected - stored_x))),
             "standardized_x_mean_min_max": [float(np.min(stored_x)), float(np.max(stored_x))],
             "raw_x_mean_min_max": [float(np.min(raw_base)), float(np.max(raw_base))],
             "x_is_standardized": bool(max_x < 1e-7),
             "action_shape_flat_step_order": [5, 7],
             "candidate_action_shape": list(stored_a.shape),
             "proposal_prefix_vs_execution_chunk_max_abs": max_proposal_execution,
             "candidate_action_range": candidate_range, "dataset_chunk_range": dataset_range,
             "candidate_action_fraction_outside_per_dimension_dataset_minmax":
                 np.mean(outside, axis=(0, 1)).tolist(),
             "candidate_action_min_per_dimension": np.min(stored_a, axis=(0, 1)).tolist(),
             "candidate_action_max_per_dimension": np.max(stored_a, axis=(0, 1)).tolist(),
             "dataset_chunk_min_per_dimension": np.min(dataset_chunks, axis=0).tolist(),
             "dataset_chunk_max_per_dimension": np.max(dataset_chunks, axis=0).tolist(),
             "candidate_chunk_values_reshape_order": "[a_0(7), a_1(7), a_2(7), a_3(7), a_4(7)]"}
    write_json(CHECK / "candidate_input_comparison.json", value)
    print(json.dumps(value, indent=2), flush=True)


def reproduce():
    import v21gq_graph_q_diag as gq
    import jax
    meta, _ = fq._metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    val_rows = np.load(CHECK / "val_rows.npy", mmap_mode="r", allow_pickle=False)
    raw_x = np.load(CHECK / "val_raw_x.npy", mmap_mode="r", allow_pickle=False)
    raw_target = np.load(CHECK / "val_raw_target.npy", mmap_mode="r", allow_pickle=False)
    xnorm = np.load(CHECK / "val_x_normalized.npy", mmap_mode="r", allow_pickle=False)
    ynorm = np.load(CHECK / "val_target_normalized.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(CHECK / "val_actions.npy", mmap_mode="r", allow_pickle=False)
    s2norm = np.load(CHECK / "val_s2_normalized.npy", mmap_mode="r", allow_pickle=False)
    opened = np.load(CHECK / "val_open.npy", mmap_mode="r", allow_pickle=False).astype(bool)
    _, raw_params, raw_stacked, raw_predict, model_results = fq._load_predictors(convert_legacy=False)
    raw_inputs = np.concatenate([np.asarray(raw_x, np.float32), np.asarray(actions, np.float32)], axis=1)
    raw_delta = fq._predict(raw_predict, raw_stacked, raw_inputs)
    raw_pred = np.asarray(raw_x, np.float64) + raw_delta
    direct_norm = (raw_pred - mean) / std
    _, fixed_params, fixed_stacked, fixed_predict, _ = fq._load_predictors(convert_legacy=True)
    fixed_norm, _ = fq._predict_arrival(fixed_predict, fixed_stacked, xnorm, actions)
    max_reproduction = float(np.max(np.abs(fixed_norm - direct_norm)))
    if max_reproduction > 2e-5:
        raise RuntimeError(f"standardized candidate path does not reproduce raw training path: {max_reproduction}")

    legacy_in = np.concatenate([np.asarray(xnorm, np.float32), np.asarray(actions, np.float32)], axis=1)
    legacy_delta = fq._predict(raw_predict, raw_stacked, legacy_in)
    legacy_candidate_norm = np.asarray(xnorm, np.float64) + legacy_delta
    # Historical FQ candidate evaluation: normalized x passed to raw-coordinate weights.
    old_candidate_x = np.load(SOURCE / "candidate_x.npy", mmap_mode="r", allow_pickle=False)
    old_candidate_a = np.load(SOURCE / "candidate_actions.npy", mmap_mode="r", allow_pickle=False)
    old_candidate_input = np.concatenate([np.asarray(old_candidate_x).reshape(-1, 23),
                                          np.asarray(old_candidate_a).reshape(-1, 35)], axis=1).astype(np.float32)
    old_candidate_delta = fq._predict(raw_predict, raw_stacked, old_candidate_input)
    old_candidate_rebuilt = np.asarray(old_candidate_x) + old_candidate_delta.reshape(116, 32, 23)
    old_candidate_stored = np.load(SOURCE / "candidate_s3.npy", mmap_mode="r", allow_pickle=False)
    old_candidate_rebuild_diff = float(np.max(np.abs(old_candidate_rebuilt - old_candidate_stored)))
    candidate_fixed, _ = fq._predict_arrival(fixed_predict, fixed_stacked, old_candidate_x, old_candidate_a)
    with np.load(CHECK / "candidate_inputs_s2.npz", allow_pickle=False) as saved_inputs:
        candidate_raw_x = np.asarray(saved_inputs["raw_observation"], dtype=np.float64)
    raw_candidate_inputs = np.concatenate([candidate_raw_x.reshape(-1, 23).astype(np.float32),
                                           np.asarray(old_candidate_a).reshape(-1, 35).astype(np.float32)], axis=1)
    raw_candidate_delta = fq._predict(raw_predict, raw_stacked, raw_candidate_inputs)
    direct_candidate_norm = ((candidate_raw_x.reshape(-1, 23) + raw_candidate_delta - mean) / std).reshape(116, 32, 23)

    # Direct raw comparison, legacy FQ O1 argument convention, and normalized D4(a) convention.
    raw_s2 = np.asarray(s2norm) * std + mean
    raw_s3 = raw_pred
    result = {"validation_prediction_path_max_abs_difference_raw_vs_shared_candidate_function_normalized":
                  max_reproduction,
              "candidate_evaluator_rebuild_vs_stored_legacy_candidate_s3_max_abs": old_candidate_rebuild_diff,
              "legacy_candidate_prediction_vs_raw_training_prediction_normalized_max_abs":
                  float(np.max(np.abs(legacy_candidate_norm - direct_norm))),
              "corrected_candidate_s3_shape": list(candidate_fixed.shape),
              "corrected_candidate_s3_vs_raw_prediction_parameter_conversion_max_abs":
                  float(np.max(np.abs(candidate_fixed - direct_candidate_norm))),
              "validation_error_tables": {"s2_train_demo_ridge": {}, "s3_f_theta": {}},
              "f_theta_training_models": model_results,
              "validation_open_rows": int(opened.sum()), "validation_closed_rows": int((~opened).sum()),
              "hdf5_validation_raw_target_shape": list(raw_target.shape),
              "gq_d4a_helper": "v21gq_graph_q_diag._component_errors"}
    for name, normalized_pred, raw_prediction in (("s2_train_demo_ridge", s2norm, raw_s2),
                                                   ("s3_f_theta", direct_norm, raw_s3)):
        result["validation_error_tables"][name] = {}
        for group, mask in (("open", opened), ("closed", ~opened), ("all", np.ones(len(opened), dtype=bool))):
            target_norm = ynorm[mask]
            pred_norm = np.asarray(normalized_pred)[mask]
            target_raw = raw_target[mask]
            pred_raw = np.asarray(raw_prediction)[mask]
            result["validation_error_tables"][name][group] = {
                "direct_raw_hdf5": _raw_error_stats(pred_raw, target_raw),
                "v21fq_O1_legacy_raw_arguments": _error_stats(pred_raw, target_raw, mean, std,
                                                                fq._component_errors),
                "v21gq_D4a_standardized_arguments": {
                    "fq_component_helper": _error_stats(pred_norm, target_norm, mean, std, fq._component_errors),
                    "gq_component_helper": _error_stats(pred_norm, target_norm, mean, std, gq._component_errors),
                },
            }
    # Historical candidate O1 values and corrected candidate values.
    s0 = np.load(fq.OLD / "candidate_s0.npy", mmap_mode="r", allow_pickle=False)
    s2c = np.load(fq.OLD / "candidate_s2.npy", mmap_mode="r", allow_pickle=False)
    old_s3 = np.asarray(old_candidate_stored)
    result["candidate_error_tables"] = {}
    for name, pred in (("s2", s2c), ("s3_legacy", old_s3), ("s3_corrected", candidate_fixed)):
        result["candidate_error_tables"][name] = _error_stats(pred, s0, mean, std, fq._component_errors)
    save_npy(CHECK / "candidate_s3_corrected.npy", candidate_fixed)
    save_npy(CHECK / "candidate_s3_legacy_rebuilt.npy", old_candidate_rebuilt)
    save_npy(CHECK / "val_s2_normalized.npy", s2norm)
    save_npy(CHECK / "val_s3_direct_raw_normalized.npy", direct_norm)
    save_npy(CHECK / "val_s3_legacy_candidate_path_normalized.npy", legacy_candidate_norm)
    write_json(CHECK / "reproduction.json", result)
    print(json.dumps(result, indent=2), flush=True)


def _raw_error_stats(pred, ref):
    import v21gq_graph_q_diag as gq
    meta, _ = fq._metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    return _error_stats((np.asarray(pred) - mean) / std, (np.asarray(ref) - mean) / std,
                        mean, std, gq._component_errors)


def offline():
    meta, _ = fq._metadata()
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    nodes = np.load(fq.OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    inv = np.load(fq.OLD / "cache/local_cov_inverse.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(fq.GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    s3 = np.load(CHECK / "candidate_s3_corrected.npy", mmap_mode="r", allow_pickle=False)
    s2 = np.load(fq.OLD / "candidate_s2.npy", mmap_mode="r", allow_pickle=False)
    s0 = np.load(fq.OLD / "candidate_s0.npy", mmap_mode="r", allow_pickle=False)
    labels0 = np.load(fq.OLD / "labels_r0.npy", mmap_mode="r", allow_pickle=False)
    labels1 = np.load(fq.OLD / "labels_r1.npy", mmap_mode="r", allow_pickle=False)
    critic = np.load(fq.OLD / "score_critic_sigma.npy", mmap_mode="r", allow_pickle=False)
    target_rows = json.loads(fq.TARGETS.read_text())
    for metric, kappa in ((1, fq.KAPPA1), (2, fq.KAPPA2)):
        q, node, distance, cost = fq._score_all(s3, metric, nodes, costs, inv, kappa, batch=16)
        shape = (fq.N_DECISIONS, fq.N_CANDIDATES)
        save_npy(CHECK / f"q_d{metric}_k16_s3.npy", q.reshape(shape))
        save_npy(CHECK / f"best_node_d{metric}_k16_s3.npy", node.reshape(shape))
        save_npy(CHECK / f"best_dist_d{metric}_k16_s3.npy", distance.reshape(shape))
        save_npy(CHECK / f"best_cost_d{metric}_k16_s3.npy", cost.reshape(shape))
    old_out = json.loads((SOURCE / "offline_tables.json").read_text())
    fq.OUT = CHECK
    tables = fq._make_offline_tables(s3, s2, s0, labels0, labels1, critic, target_rows,
                                     np.load(CHECK / "q_d1_k16_s3.npy", mmap_mode="r", allow_pickle=False))
    repro = json.loads((CHECK / "reproduction.json").read_text())
    candidate_metrics = {}
    for name, pred in (("s2", s2), ("s3_legacy", np.load(SOURCE / "candidate_s3.npy", mmap_mode="r", allow_pickle=False)),
                       ("s3_corrected", s3)):
        candidate_metrics[name] = _error_stats(pred, s0, mean, std, fq._component_errors)
    value = {"old_v2_1fq_offline_tables": old_out,
             "corrected_candidate_O1": candidate_metrics,
             "corrected_validation_O1": repro["validation_error_tables"],
             "corrected_O2_pair_order": tables["O2_pair_order"],
             "corrected_O3_top1_success_rate": tables["O3_top1_success_rate"],
             "corrected_O3_candidate_mean": tables["O3_candidate_mean"],
             "corrected_O3_random20": tables["O3_random20"],
             "candidate_s3_corrected_shape": list(s3.shape)}
    write_json(CHECK / "offline_comparison.json", value)
    print(json.dumps(value, indent=2), flush=True)


def report():
    gate = json.loads((CHECK / "input_gate.json").read_text())
    align = json.loads((CHECK / "data_alignment.json").read_text())
    inputs_value = json.loads((CHECK / "candidate_input_comparison.json").read_text())
    repro = json.loads((CHECK / "reproduction.json").read_text())
    offline_value = json.loads((CHECK / "offline_comparison.json").read_text())
    report_path = ROOT / "docs/reports/v2.1fq_check.md"
    lines = ["# v2.1fq-c — 입력 경로 확인", "", "## 1. 입력·원본 데이터·validation 오차", "",
             f"- 원본 subset SHA-256: `{gate['subset_sha256']}`",
             f"- metadata SHA-256: `{gate['metadata_sha256']}`",
             f"- cost_steps SHA-256: `{gate['cost_steps_sha256']}`",
             f"- 원본 HDF5 / memmap 최대 절대 차이: {align['hdf5_vs_source_memmap_max_abs']:.12g}",
             f"- 표준화 / graph memmap 최대 절대 차이: {align['hdf5_standardized_vs_graph_memmap_max_abs']:.12g}",
             f"- validation 행·demo: {align['validation_rows']} / {align['validation_demos']}; train demo: {align['train_demos']}",
             f"- EE 위치 평균: `{json.dumps(align['eef_position_mean_3'])}`",
             f"- EE 위치 표준편차: `{json.dumps(align['eef_position_std_3'])}`", "",
             "| seed | best step | validation MSE | parameter SHA-256 | stored input/output |",
             "|---:|---:|---:|---|---|"]
    for model in gate["predictor_models"]:
        lines.append(f"| {model['seed']} | {model['best_step']} | {model['best_validation_mse']:.12g} | "
                     f"`{model['params_sha256']}` | {model['stored_convention']} |")
    lines += ["",
             "### validation 오차 p50 / p90", "",
             "| predictor | 경로 | 그룹 | EE 위치 mm | EE 회전 deg | nut 위치 mm |", "|---|---|---|---:|---:|---:|"]
    for predictor, groups in repro["validation_error_tables"].items():
        for group, paths in groups.items():
            for path_name, stats in paths.items():
                if path_name == "v21gq_D4a_standardized_arguments":
                    stats = stats["gq_component_helper"]
                lines.append(f"| {predictor} | {path_name} | {group} | "
                    f"{stats['ee_position_mm']['p50']:.6g}/{stats['ee_position_mm']['p90']:.6g} | "
                    f"{stats.get('ee_rotation_deg', stats.get('ee_quaternion_deg'))['p50']:.6g}/"
                    f"{stats.get('ee_rotation_deg', stats.get('ee_quaternion_deg'))['p90']:.6g} | "
                    f"{stats['nut_position_mm']['p50']:.6g}/{stats['nut_position_mm']['p90']:.6g} |")
    lines += ["", "## 2. 후보 입력 배열", "",
              f"- 후보 수: {inputs_value['candidate_rows'] * 32}; 결정 수: {inputs_value['candidate_rows']}",
              f"- s2 경로 x와 fθ 경로 x 최대 차이: {inputs_value['x_max_abs_difference_s2_vs_f_theta']:.12g}",
              f"- x 차원별 최대 차이: `{json.dumps(inputs_value['x_max_abs_difference_by_dimension'])}`",
              f"- s2 경로 a와 fθ 경로 a 최대 차이: {inputs_value['action_max_abs_difference_s2_vs_f_theta']:.12g}",
              f"- a 차원별 최대 차이: `{json.dumps(inputs_value['action_max_abs_difference_by_dimension'])}`",
              f"- proposal prefix와 execution chunk 최대 차이: {inputs_value['max_abs_proposal_vs_execution_chunk']:.12g}",
              f"- 표준화 x 판정: {inputs_value['x_is_standardized']}",
              f"- 행동 reshape 순서: `{inputs_value['candidate_chunk_values_reshape_order']}`",
              f"- 후보 행동 범위: {inputs_value['candidate_action_range']}; 데이터 chunk 범위: {inputs_value['dataset_chunk_range']}", "",
              f"- 데이터 chunk 범위 밖 후보 비율(행동 차원 순): `{json.dumps(inputs_value['candidate_action_fraction_outside_per_dimension_dataset_minmax'])}`", "",
              "## 3. 후보 평가 함수 재현 및 O1–O3", "",
              f"- validation raw 경로와 표준화 shared evaluator 최대 차이: {repro['validation_prediction_path_max_abs_difference_raw_vs_shared_candidate_function_normalized']:.12g}",
              f"- 기존 후보 s3 재생성 최대 차이: {repro['candidate_evaluator_rebuild_vs_stored_legacy_candidate_s3_max_abs']:.12g}",
              "- 기존 O1 및 corrected O1–O3 수치는 `offline_comparison.json`에 기록했다.", "",
              "### O1 후보 오차 p50 / p90", "",
              "| predictor | EE 위치 mm | EE 회전 deg | nut 위치 mm |", "|---|---:|---:|---:|"]
    for name, stats in offline_value["corrected_candidate_O1"].items():
        lines.append(f"| {name} | {stats['ee_position_mm']['p50']:.6g}/{stats['ee_position_mm']['p90']:.6g} | "
                     f"{stats.get('ee_rotation_deg', stats.get('ee_quaternion_deg'))['p50']:.6g}/"
                     f"{stats.get('ee_rotation_deg', stats.get('ee_quaternion_deg'))['p90']:.6g} | "
                     f"{stats['nut_position_mm']['p50']:.6g}/{stats['nut_position_mm']['p90']:.6g} |")
    old = offline_value["old_v2_1fq_offline_tables"]
    new = offline_value
    lines += ["", "### O2 순서 일치 기존 / 수정", "", "| 거리 | predictor | qualifying pairs | old fraction | corrected fraction |",
              "|---|---|---:|---:|---:|"]
    for distance in ("d1_k16", "d2_k16"):
        for predictor in ("s2", "s3"):
            old_metric = old["O2_pair_order"][distance][predictor]
            new_metric = new["corrected_O2_pair_order"][distance][predictor]
            lines.append(f"| {distance} | {predictor} | {new_metric['qualifying_pair_count']} | "
                         f"{old_metric['same_order_fraction']:.6g} | {new_metric['same_order_fraction']:.6g} |")
    lines += ["", "### O3 top-1 성공률 기존 / 수정", "",
              "| group | label | score | old | corrected |", "|---|---|---|---:|---:|"]
    strategies = [f"q_d{d}_k16_{state}" for d in (1, 2) for state in ("s0", "s2", "s3")] + ["critic_sigma"]
    for group in ("overall", "0", "50", "100", "150"):
        for label in ("mean_r0_r1", "r1_only"):
            for strategy in strategies:
                old_rate = old["O3_top1_success_rate"][label][group][strategy]
                new_rate = new["corrected_O3_top1_success_rate"][label][group][strategy]
                lines.append(f"| {group} | {label} | {strategy} | {old_rate:.6g} | {new_rate:.6g} |")
            old_mean = old["O3_candidate_mean"][group][label]
            new_mean = new["corrected_O3_candidate_mean"][group][label]
            lines.append(f"| {group} | {label} | candidate_mean | {old_mean:.6g} | {new_mean:.6g} |")
            old_random = old["O3_random20"][label][group]
            new_random = new["corrected_O3_random20"][label][group]
            lines.append(f"| {group} | {label} | random20_min | {old_random['minimum_top1_success_rate']:.6g} | "
                         f"{new_random['minimum_top1_success_rate']:.6g} |")
            lines.append(f"| {group} | {label} | random20_max | {old_random['maximum_top1_success_rate']:.6g} | "
                         f"{new_random['maximum_top1_success_rate']:.6g} |")
    lines += ["", "## 단계 자원", "", "| stage | MemoryMax bytes | wall time s | max PSS bytes | max RSS bytes | exit |",
              "|---|---:|---:|---:|---:|---:|"]
    stage_paths = [(name, CHECK / "logs", name) for name in
                   ("gate", "alignment", "data", "inputs", "reproduce", "offline", "report")]
    stage_paths += [(f"{label}", CHECK / "logs" / folder, prefix) for label, folder, prefix in
                    (("gate_attempt1", "gate_attempt1", "gate"),
                     ("gate_attempt2", "gate_attempt2", "gate"),
                     ("data_attempt1", "data_attempt1", "data"),
                     ("reproduce_attempt1", "reproduce_attempt1", "reproduce"),
                     ("reproduce_attempt2", "reproduce_attempt2", "reproduce"),
                     ("report_attempt1", "report_attempt1", "report"),
                     ("inputs_attempt1", "inputs_attempt1", "inputs"))]
    for stage, log, prefix in stage_paths:
        metric_path = log / f"{prefix}.memory.json"
        cap_path = log / f"{prefix}.memory-cap-bytes"
        time_path = log / f"{prefix}.time-v.txt"
        if not metric_path.exists():
            continue
        metric = json.loads(metric_path.read_text())
        cap = int(cap_path.read_text()) if cap_path.exists() else metric.get("memory_cap_bytes", 0)
        wall = None
        if time_path.exists():
            for line in time_path.read_text(errors="replace").splitlines():
                if line.strip().startswith("Elapsed (wall clock) time"):
                    raw = line.strip().rsplit(": ", 1)[1].strip()
                    try:
                        parts = raw.split(":")
                        wall = float(parts[-1]) + (float(parts[-2]) * 60 if len(parts) > 1 else 0) + (float(parts[-3]) * 3600 if len(parts) > 2 else 0)
                    except (ValueError, IndexError):
                        pass
        lines.append(f"| {stage} | {cap} | {wall if wall is not None else 'n/a'} | "
                     f"{metric.get('max_process_tree_pss_bytes')} | {metric.get('max_process_tree_rss_bytes_record_only')} | "
                     f"{metric.get('exit_code')} |")
    import subprocess
    commits = subprocess.check_output(["git", "log", "--oneline", "origin/quasi_develop..HEAD"],
                                      cwd=ROOT, text=True).splitlines()
    lines += ["", "## 산출물 및 커밋", "", f"- 산출물: `{CHECK}`", "- 변경 저장소: 루트만", "- QC, FQL, DQC: 변경 없음",
              "- 커밋 목록(origin/quasi_develop..HEAD):", ""]
    lines += [f"  - `{commit}`" for commit in commits]
    lines += ["", "## push 명령", "",
              "QC, FQL, DQC: 변경 없음", "", "```bash",
              "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
              "```", ""]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))
    print(str(report_path), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("gate", "alignment", "data", "inputs", "reproduce", "offline", "report"))
    args = parser.parse_args()
    {"gate": _check_files, "alignment": alignment, "data": data, "inputs": inputs, "reproduce": reproduce,
     "offline": offline, "report": report}[args.stage]()


if __name__ == "__main__":
    main()
