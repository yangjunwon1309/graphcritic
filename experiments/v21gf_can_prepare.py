#!/usr/bin/env python3
"""Can subset preparation for the v2.1gf-wb recipe."""
from __future__ import annotations

import math
import time

import h5py
import numpy as np
from scipy.spatial import cKDTree

import v21gf_data as data
import v21oc_oracle_continuous_adv as oc


def prepare(dataset, *, out, data_path, memmap_path):
    started = time.perf_counter()
    meta = data.read_json(memmap_path / "metadata.json")
    names = list(meta["demo_order"])
    rows_count = int(meta["rows"])
    permutation = np.random.RandomState(0).permutation(len(names))
    val_count = int(math.ceil(0.10 * len(names)))
    validation = {names[int(i)] for i in permutation[:val_count]}
    split = {"seed": 0, "method": "RandomState(0) permutation; first ceil(10%) demos validation",
             "demo_order": names, "validation_demos": [n for n in names if n in validation],
             "training_demos": [n for n in names if n not in validation], "demo_count": len(names),
             "training_demo_count": len(names)-val_count, "validation_demo_count": val_count,
             "subset_rows": rows_count}
    data.write_json(data.SPLIT, split)

    with h5py.File(data_path, "r") as h5:
        actual_names = sorted(h5["data"], key=lambda n: int(n.removeprefix("demo_")))
        lengths = [int(h5[f"data/{name}/actions"].shape[0]) for name in actual_names]
    if names != actual_names or sum(lengths) != rows_count:
        raise RuntimeError(f"{dataset} memmap/HDF5 ordering mismatch: demos={len(actual_names)}, rows={sum(lengths)}")

    # offline_data corrects the stale first-row relative Can observation in a
    # derived state array. Source HDF5 and source memmap remain untouched.
    data.offline_data()
    graph = data.graph_dir(0)
    raw = data.array(graph, "states")
    actions = data.array(graph, "actions")
    offsets = data.array(graph, "offsets")
    with h5py.File(data_path, "r") as h5:
        env = oc._make_light_env()
        checks = {}
        try:
            for name, lo, hi in zip(names[:3], offsets[:3], offsets[1:4]):
                demo = h5[f"data/{name}"]
                count = min(50, int(hi-lo))
                env.reset(options={"seed": 0})
                replay = np.asarray([oc._reset_saved_state(env, sim, t)
                                     for t, sim in enumerate(demo["states"][:count])], dtype=np.float64)
                diff = np.abs(replay[:, 9:16] - raw[int(lo):int(lo)+count, 9:16])
                checks[name] = {"frames": count, "frame_0_max_abs": float(diff[0].max()),
                                "frames_1_49_nonzero_values": int(np.count_nonzero(diff[1:] > 1e-6)),
                                "frames_1_49_max_abs_record_only": float(diff[1:].max()) if count > 1 else 0.0}
        finally:
            env.close()

    mu_s, sigma_s = data.scale(raw)
    pair = data.pair_rows(offsets)
    phase = data.phase_closed_for_rows(pair, offsets, actions)
    z = data.goal(raw[pair], raw[pair+5], phase_closed=phase)
    mu_z, sigma_z = data.scale(z)
    obs_mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    obs_std = np.asarray(meta["observation_std"], dtype=np.float64)
    norm23 = np.lib.format.open_memmap(out / "normalized23.npy", mode="w+", dtype="float64",
                                        shape=(rows_count, 23))
    for start in range(0, rows_count, 4096):
        end = min(start+4096, rows_count)
        norm23[start:end] = (raw[start:end, :23] - obs_mean) / obs_std
    norm23.flush()

    demo_ids = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
    tree = cKDTree(norm23, compact_nodes=True, balanced_tree=True)
    sample_count = min(5000, rows_count)
    sample = np.random.default_rng(0).choice(rows_count, size=sample_count, replace=False)
    tau_distances = data.cross_demo_distances(tree, norm23, demo_ids, sample, 16)
    nearest_other = data.cross_demo_distances(tree, norm23, demo_ids, np.arange(rows_count), 1)
    displacement = np.linalg.norm(norm23[pair+5] - norm23[pair], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = 5.0 / displacement
    constants = {"mu_s": mu_s.tolist(), "sigma_s": sigma_s.tolist(),
                 "mu_z": mu_z.tolist(), "sigma_z": sigma_z.tolist(),
                 "obs_mean": obs_mean.tolist(), "obs_std": obs_std.tolist(),
                 "tau_s": float(np.percentile(tau_distances, 90)),
                 "kappa": float(np.percentile(kappa, 50)),
                 "sigma_p": float(np.median(nearest_other) / np.sqrt(23)),
                 "rows": rows_count, "demos": len(names), "tau_seed": 0,
                 "tau_sample_rows": sample_count, "tau_rank": 16,
                 "zero_observation_displacements": int(np.count_nonzero(displacement == 0)),
                 "observation_dimensions": 23,
                 "phase_rule": "previous_action_sign", "can_orientation": "minimum world-z to can-z tilt; yaw removed"}
    data.write_json(out / "constants.json", constants)
    np.save(out / "tau_sample_rows.npy", sample, allow_pickle=False)
    np.save(out / "tau_cross16.npy", tau_distances, allow_pickle=False)
    np.save(out / "perturbation_nearest.npy", nearest_other, allow_pickle=False)
    data.normalized_data(0)
    source_graph = data.read_json(data.iq.GRAPH / "gates.json")
    quality = source_graph["G0"].get("composition")
    result = {"dataset": dataset, "rows": rows_count, "demos": len(names),
              "training_demos": len(split["training_demos"]), "validation_demos": len(split["validation_demos"]),
              "first_rows_corrected": int(len(names)), "first_row_checks": checks,
              "tau_s": constants["tau_s"], "kappa": constants["kappa"],
              "sigma_p23": constants["sigma_p"],
              "zero_observation_displacements": constants["zero_observation_displacements"],
              "quality_demo_counts": quality, "wall_seconds": time.perf_counter()-started}
    data.write_json(out / "prepare.json", result)
    return result
