"""Prepare WB50 observations and constants for the v2.1gf-wb recipe."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

import v21gf_data as data
import v21iq_inverse as iq
import v21oc_oracle_continuous_adv as oc

ROOT = iq.ROOT
OUT = ROOT / "outputs/robomimic/square_mh/v21gf_wb"
DATA = ROOT / "outputs/robomimic/square_mh/v21wb/data/wb_subset.hdf5"
GRAPH = ROOT / "outputs/robomimic/square_mh/v21wb/graph"
MEMMAP = ROOT / "outputs/robomimic/v21wb/subset_memmap/square"


def prepare() -> dict:
    started = time.perf_counter()
    meta = data.read_json(MEMMAP / "metadata.json")
    names = list(meta["demo_order"])
    expected_rows = int(meta["rows"])
    split_rng = np.random.RandomState(0)
    permutation = split_rng.permutation(len(names))
    val_count = int(math.ceil(0.10 * len(names)))
    validation = {names[int(i)] for i in permutation[:val_count]}
    split = {"seed": 0, "method": "RandomState(0) permutation; first ceil(10%) demos validation",
             "demo_order": names, "validation_demos": [n for n in names if n in validation],
             "training_demos": [n for n in names if n not in validation],
             "demo_count": len(names), "training_demo_count": len(names)-val_count,
             "validation_demo_count": val_count, "subset_rows": expected_rows}
    data.write_json(OUT / "split.json", split)

    with h5py.File(DATA, "r") as h5:
        actual_names = sorted(h5["data"], key=lambda n: int(n.removeprefix("demo_")))
        lengths = [int(h5[f"data/{name}/actions"].shape[0]) for name in actual_names]
    if names != actual_names or sum(lengths) != expected_rows:
        raise RuntimeError(f"WB50 memmap/HDF5 ordering mismatch: metadata={len(names)}, HDF5={len(actual_names)}, rows={sum(lengths)}")

    # Build the 37-dimensional state/action trajectory arrays using the shared v2.1gf path.
    data.offline_data()
    directory = data.graph_dir(0)
    raw = np.lib.format.open_memmap(directory / "states.npy", mode="r+", dtype="float64",
                                    shape=(expected_rows, 37))
    offsets = data.array(directory, "offsets")
    first = np.empty((len(names), 7), dtype=np.float64)
    checks = {}
    env = oc._make_light_env()
    try:
        with h5py.File(DATA, "r") as h5:
            for i, (name, lo, hi) in enumerate(zip(names, offsets[:-1], offsets[1:])):
                env.reset(options={"seed": 0})
                obs = oc._reset_saved_state(env, h5[f"data/{name}/states"][0], 0)
                first[i] = obs[9:16]
                raw[int(lo), 9:16] = first[i]
            for name in names[:3]:
                i = names.index(name)
                lo, hi = int(offsets[i]), int(offsets[i+1])
                count = min(50, hi-lo)
                env.reset(options={"seed": 0})
                observations = np.asarray([oc._reset_saved_state(env, sim, t)
                                           for t, sim in enumerate(h5[f"data/{name}/states"][:count])])
                error = np.abs(observations[:, 9:16] - raw[lo:lo+count, 9:16])
                checks[name] = {"max_abs": float(error.max()),
                                "frames_1_49_nonzero": int(np.count_nonzero(error[1:] > 1e-6)),
                                "frames_1_49_max_abs": float(error[1:].max()) if count > 1 else 0.0}
    finally:
        env.close()
    raw.flush()
    np.save(OUT / "first_observations.npy", first, allow_pickle=False)

    # WB50 state and goal normalization use only this subset.
    mu_s, sigma_s = data.scale(raw)
    rows = data.pair_rows(offsets)
    z = data.goal(raw[rows], raw[rows+5])
    mu_z, sigma_z = data.scale(z)
    obs_mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    obs_std = np.asarray(meta["observation_std"], dtype=np.float64)
    normalized23 = np.lib.format.open_memmap(OUT / "normalized23.npy", mode="w+", dtype="float64",
                                              shape=(expected_rows, 23))
    normalized37 = np.lib.format.open_memmap(OUT / "normalized37.npy", mode="w+", dtype="float64",
                                              shape=(expected_rows, 37))
    for begin in range(0, expected_rows, 4096):
        end = min(begin+4096, expected_rows)
        normalized23[begin:end] = (raw[begin:end, :23] - obs_mean) / obs_std
        normalized37[begin:end] = (raw[begin:end] - mu_s) / sigma_s
    normalized23.flush(); normalized37.flush()
    ids = np.repeat(np.arange(len(names), dtype=np.int32), np.diff(offsets))
    tree = cKDTree(normalized23, compact_nodes=True, balanced_tree=True)
    sample = np.random.default_rng(0).choice(expected_rows, size=5000, replace=False)
    tau_distances = data.cross_demo_distances(tree, normalized23, ids, sample, 16)
    nearest_other = data.cross_demo_distances(tree, normalized23, ids, np.arange(expected_rows), 1)
    displacement = np.linalg.norm(normalized23[rows+5] - normalized23[rows], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa_values = 5.0 / displacement
    constants = {"mu_s": mu_s.tolist(), "sigma_s": sigma_s.tolist(),
                 "mu_z": mu_z.tolist(), "sigma_z": sigma_z.tolist(),
                 "obs_mean": obs_mean.tolist(), "obs_std": obs_std.tolist(),
                 "tau_s": float(np.percentile(tau_distances, 90)),
                 "kappa": float(np.percentile(kappa_values, 50)),
                 "sigma_p": float(np.median(nearest_other) / np.sqrt(23)),
                 "rows": expected_rows, "demos": len(names), "tau_seed": 0,
                 "tau_sample_rows": 5000, "tau_rank": 16,
                 "zero_observation_displacements": int(np.count_nonzero(displacement == 0)),
                 "observation_dimensions": 23}
    data.write_json(OUT / "constants.json", constants)
    np.save(OUT / "tau_sample_rows.npy", sample, allow_pickle=False)
    np.save(OUT / "tau_cross16.npy", tau_distances, allow_pickle=False)
    np.save(OUT / "perturbation_nearest.npy", nearest_other, allow_pickle=False)
    quality = data.read_json(GRAPH / "gates.json")["G0"]["composition"]
    result = {"rows": expected_rows, "demos": len(names), "quality_demo_counts": quality,
              "training_demos": len(split["training_demos"]), "validation_demos": len(split["validation_demos"]),
              "first_rows_corrected": len(names), "checks": checks,
              "tau_s": constants["tau_s"], "kappa": constants["kappa"],
              "sigma_p23": constants["sigma_p"], "zero_observation_displacements": constants["zero_observation_displacements"],
              "wall_seconds": time.perf_counter()-started}
    data.write_json(OUT / "prepare.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2), flush=True)
