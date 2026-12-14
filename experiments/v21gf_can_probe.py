#!/usr/bin/env python3
"""Input and Can-coordinate records for the v2.1gf-can offline/online run."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = os.environ.get("V21GF_CAN_DATASET")
if DATASET not in ("wo20", "wb20"):
    DATASET = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("wo20", "wb20") else "wo20"
BASE = ROOT / "outputs/robomimic/can_mh"
if DATASET == "wo20":
    DATA = BASE / "v21/data/gsr_subset.hdf5"
    GRAPH = BASE / "v21b/graph"
    MEMMAP = ROOT / "outputs/robomimic/v21e/selection_ood_diag/subset_memmap/can"
    EXPECTED_SHA = "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8"
    EXPECTED_QUALITY = {"worse": 100, "okay": 20, "better": 0}
    REPORT = ROOT / "docs/reports/v2.1.1d_selection_ood_diagnostic.md"
else:
    DATA = BASE / "v21wb/data/wb_subset.hdf5"
    GRAPH = BASE / "v21wb/graph"
    MEMMAP = ROOT / "outputs/robomimic/v21wb/subset_memmap/can"
    EXPECTED_SHA = "a0ec63d1340d1f3ce26d93c64e290b1b04e30058ec7569c94fa74e6085e9d6cd"
    EXPECTED_QUALITY = {"worse": 100, "okay": 0, "better": 20}
    REPORT = ROOT / "docs/reports/v2.1wb.md"
OUT = BASE / "v21gf_can" / DATASET
GATES = OUT / "gates"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_read(path: Path):
    return json.loads(path.read_text())


def json_write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def input_gate():
    required = [DATA, REPORT, GRAPH / "gates.json", GRAPH / "cost_steps.npy",
                GRAPH / "node_rows.npy", GRAPH / "node_demos.npy", GRAPH / "local_radii.npy",
                GRAPH / "component_edges_upper.npy", MEMMAP / "metadata.json",
                MEMMAP / "observations.npy", MEMMAP / "actions.npy", MEMMAP / "action_chunks.npy"]
    missing = [str(path) for path in required if not path.is_file()]
    hashes = {}
    if not missing:
        meta = json_read(MEMMAP / "metadata.json")
        gates = json_read(GRAPH / "gates.json")
        hashes = {key: sha(path) for key, path in (
            ("subset_hdf5", DATA), ("graph_cost_steps", GRAPH / "cost_steps.npy"),
            ("graph_node_rows", GRAPH / "node_rows.npy"),
            ("graph_edges", GRAPH / "component_edges_upper.npy"),
            ("memmap_metadata", MEMMAP / "metadata.json"),
            ("memmap_observations", MEMMAP / "observations.npy"),
            ("memmap_actions", MEMMAP / "actions.npy"),
            ("memmap_action_chunks", MEMMAP / "action_chunks.npy"))}
        with h5py.File(DATA, "r") as h5:
            names = sorted(h5["data"], key=lambda n: int(n.removeprefix("demo_")))
            lengths = [int(h5[f"data/{n}"].attrs["num_samples"]) for n in names]
            order = json.loads(h5["data"].attrs["env_args"])
        rows = sum(lengths)
        g0 = gates["G0"]
        quality = g0.get("composition", g0.get("quality_demo_counts"))
        if quality is None:
            quality = {key: len(value) for key, value in g0.get("demo_ids_by_quality", {}).items()}
        errors = []
        if hashes["subset_hdf5"] != EXPECTED_SHA:
            errors.append(f"subset SHA-256 mismatch: {hashes['subset_hdf5']}")
        if meta.get("source_sha256") != EXPECTED_SHA:
            errors.append(f"memmap source SHA-256 mismatch: {meta.get('source_sha256')}")
        if rows != int(meta.get("rows", -1)) or rows != len(np.load(GRAPH / "cost_steps.npy", mmap_mode="r")):
            errors.append("HDF5, memmap, and graph row counts differ")
        if len(names) != 120 or int(meta.get("demos", -1)) != 120:
            errors.append("demo count mismatch")
        if names != meta.get("demo_order"):
            errors.append("HDF5 and memmap demo order mismatch")
        if quality != EXPECTED_QUALITY:
            errors.append(f"quality composition mismatch: {quality}")
        shapes = {"observations.npy": [rows, 23], "actions.npy": [rows, 7],
                  "action_chunks.npy": [rows, 35]}
        for filename, shape in shapes.items():
            if list(np.load(MEMMAP / filename, mmap_mode="r").shape) != shape:
                errors.append(f"memmap shape mismatch: {filename}")
        passed = not errors
    else:
        meta, gates, names, lengths, rows, quality, errors, passed = {}, {}, [], [], 0, {}, [f"missing: {p}" for p in missing], False
    record = {"dataset": DATASET, "passed": passed, "errors": errors, "copied": False,
              "subset_sha256_expected": EXPECTED_SHA, "hashes": hashes, "rows": rows,
              "demo_count": len(names), "quality_demo_counts": quality,
              "lengths": {"p10": float(np.percentile(lengths, 10)) if lengths else None,
                          "p50": float(np.percentile(lengths, 50)) if lengths else None,
                          "p90": float(np.percentile(lengths, 90)) if lengths else None,
                          "max": int(max(lengths)) if lengths else None},
              "source_report": str(REPORT), "memmap_path": str(MEMMAP),
              "task_env_name": order.get("env_name") if not missing else None,
              "task_env_kwargs": order.get("env_kwargs") if not missing else None}
    json_write(GATES / "input.json", record)
    print(json.dumps(record, indent=2), flush=True)
    if not passed:
        raise SystemExit(2)
    return record


def can_body_pose(env):
    raw = env.env
    objects = getattr(raw, "objects", [])
    # PickPlaceCan keeps all four objects in its MuJoCo model and disables
    # three of them. Select the active object by object_id instead of taking
    # objects[0] (Milk), which is only the first model object.
    object_id = getattr(raw, "object_id", None)
    active = objects[object_id] if object_id is not None and object_id < len(objects) else None
    possible = [str(getattr(active, "root_body"))] if active is not None else []
    possible.extend(str(getattr(obj, "root_body")) for obj in objects
                    if "can" in str(getattr(obj, "name", "")).lower())
    for name in possible:
        try:
            body_id = raw.sim.model.body_name2id(name)
            pos = np.asarray(raw.sim.data.body_xpos[body_id], dtype=np.float64).copy()
            quat_wxyz = np.asarray(raw.sim.data.body_xquat[body_id], dtype=np.float64).copy()
            return name, pos, quat_wxyz[[1, 2, 3, 0]]
        except Exception:
            continue
    raise RuntimeError(f"Can body not found; candidate names={possible}")


def coordinate_probe():
    import v21oc_oracle_continuous_adv as oc

    oc.DATA = DATA
    env = oc._make_light_env()
    layout = {"robot0_eef_pos": [0, 3], "robot0_eef_quat_xyzw": [3, 7],
              "robot0_gripper_qpos": [7, 9], "can_to_eef_relative_pos": [9, 12],
              "can_to_eef_relative_quat_xyzw": [12, 16], "can_world_pos": [16, 19],
              "can_world_quat_xyzw": [19, 23]}
    record = {"dataset": DATASET, "observation_dim": 23, "layout": layout,
              "quaternion_order": "xyzw", "control_frame": "world",
              "rotation_update": "R_delta @ R_current",
              "output_max": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
              "horizon": 400, "body_comparisons": [], "first_row_checks": {},
              "phase_distribution": {}, "observable_order": []}
    try:
        raw = env.env
        env.reset(options={"seed": 0})
        for key, observable in raw._observables.items():
            if not observable.is_enabled() or not observable.is_active():
                continue
            value = np.asarray(observable._current_observed_value)
            record["observable_order"].append({"key": key, "shape": list(value.shape),
                                               "modality": observable.modality})
        with h5py.File(DATA, "r") as h5:
            names = sorted(h5["data"], key=lambda n: int(n.removeprefix("demo_")))
            first_names = names[:3]
            body_name = None
            for name in first_names:
                sim_states = h5[f"data/{name}/states"]
                count = int(sim_states.shape[0])
                for frame in (0, 50, 100):
                    if frame >= count:
                        continue
                    obs = oc._reset_saved_state(env, sim_states[frame], frame)
                    selected_body, body_pos, body_quat = can_body_pose(env)
                    body_name = selected_body
                    obs_pos = np.asarray(obs[16:19], dtype=np.float64)
                    obs_quat = np.asarray(obs[19:23], dtype=np.float64)
                    record["body_comparisons"].append({
                        "demo": name, "frame": frame, "body": selected_body,
                        "position_max_abs": float(np.max(np.abs(obs_pos-body_pos))),
                        "quaternion_max_abs": float(np.max(np.abs(obs_quat-body_quat))),
                        "quaternion_sign_invariant_max_abs": float(min(np.max(np.abs(obs_quat-body_quat)),
                                                                        np.max(np.abs(obs_quat+body_quat))))})
                env.reset(options={"seed": 0})
                corrected = np.asarray(oc._reset_saved_state(env, sim_states[0], 0), dtype=np.float64)
                stored = np.concatenate([np.asarray(h5[f"data/{name}/obs/{key}"][0]).reshape(-1)
                                         for key in ("robot0_eef_pos", "robot0_eef_quat",
                                                     "robot0_gripper_qpos", "object")])
                record["first_row_checks"][name] = {
                    "relative_block_max_abs": float(np.max(np.abs(corrected[9:16]-stored[9:16]))),
                    "corrected_relative": corrected[9:16].tolist(),
                    "stored_relative": stored[9:16].tolist()}
            record["can_body_name"] = body_name
            all_obs = np.load(MEMMAP / "observations.npy", mmap_mode="r")
            actions = np.load(MEMMAP / "actions.npy", mmap_mode="r")
            meta = json_read(MEMMAP / "metadata.json")
            offsets = np.r_[0, np.cumsum([int(h5[f"data/{n}"].attrs["num_samples"]) for n in names])]
            lifted = np.zeros(len(all_obs), dtype=bool)
            for lo, hi in zip(offsets[:-1], offsets[1:]):
                lifted[lo:hi] = all_obs[lo:hi, 18] >= all_obs[lo, 18] + 0.02
            for label, mask in (("lifted", lifted), ("not_lifted", ~lifted)):
                vals = np.asarray(all_obs[mask, 7], dtype=np.float64)
                record["phase_distribution"][label] = {
                    "frames": int(len(vals)), "qpos0_p1_p50_p99": np.percentile(vals, [1, 50, 99]).tolist() if len(vals) else [],
                    "fraction_qpos0_below_0_02": float(np.mean(vals < 0.02)) if len(vals) else None}
            previous_positive = 0
            for lo, hi in zip(offsets[:-1], offsets[1:]):
                if hi-lo > 1:
                    previous_positive += int(np.count_nonzero(actions[lo:hi-1, 6] > 0))
            record["offline_previous_action_positive_count"] = previous_positive
            record["offline_noninitial_transitions"] = int(len(all_obs)-len(offsets)+1)
            record["phase_mode_candidate"] = ("qpos_threshold" if record["phase_distribution"]["lifted"]["fraction_qpos0_below_0_02"] >= 0.99
                                              else "previous_action_sign")
            record["nvidia_smi"] = "recorded by stage launcher"
    finally:
        env.close()
    json_write(OUT / "coordinates.json", record)
    return record


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "input_gate":
        input_gate()
    elif len(sys.argv) > 2 and sys.argv[2] == "coordinate_probe":
        result = coordinate_probe()
        print(json.dumps(result, indent=2), flush=True)
    else:
        raise SystemExit("stage must be input_gate or coordinate_probe")
