"""Prepare the corrected offline observations for v2.1gf-o."""
from pathlib import Path
import json
import numpy as np
import h5py
from scipy.spatial import cKDTree

import v21gf_data as gf
import v21oc_oracle_continuous_adv as oc
import v21iq_inverse as iq

OUT = gf.ROOT / "outputs/robomimic/square_mh/v21gf_o"
OLD = gf.graph_dir(0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    states = gf.array(OLD, "states")
    offsets = gf.array(OLD, "offsets")
    demos = gf.read_json(OLD / "demos.json")["names"]
    if len(demos) != 150:
        raise RuntimeError(f"expected 150 demonstrations, got {len(demos)}")
    stats = gf.read_json(gf.OUT / "constants.json")
    meta = gf.read_json(iq.META_PATH)
    corrected = np.lib.format.open_memmap(OUT / "states.npy", mode="w+", dtype="float64", shape=states.shape)
    corrected[:] = states[:]
    first = np.empty((150, 7), dtype=np.float64)
    env = oc._make_light_env()
    try:
        with h5py.File(iq.DATA, "r") as h5:
            for i, (demo, lo, hi) in enumerate(zip(demos, offsets[:-1], offsets[1:])):
                env.reset(options={"seed": 0})
                frame0 = oc._reset_saved_state(env, h5[f"data/{demo}/states"][0], 0)
                first[i] = frame0[9:16]
                corrected[lo, 9:16] = first[i]
            checks = {}
            for demo in ("demo_50", "demo_51", "demo_52"):
                i = demos.index(demo)
                lo, hi = int(offsets[i]), int(offsets[i+1])
                env.reset(options={"seed": 0})
                observations = np.asarray([oc._reset_saved_state(env, s, t) for t, s in
                                            enumerate(h5[f"data/{demo}/states"][:min(50, hi-lo)])])
                error = np.abs(observations[:,9:16] - corrected[lo:lo+len(observations),9:16])
                checks[demo] = {"max": float(error.max()), "after_first_nonzero_values": int(np.count_nonzero(error[1:] > 1e-6)),
                                "after_first_max": float(error[1:].max())}
    finally:
        env.close()
    corrected.flush()
    np.save(OUT / "first_observations.npy", first, allow_pickle=False)
    norm = np.lib.format.open_memmap(OUT / "normalized37.npy", mode="w+", dtype="float64", shape=states.shape)
    obs = np.lib.format.open_memmap(OUT / "normalized23.npy", mode="w+", dtype="float64", shape=(len(states), 23))
    for lo in range(0, len(states), 4096):
        hi = min(lo+4096, len(states))
        norm[lo:hi] = (corrected[lo:hi] - stats["mu_s"]) / stats["sigma_s"]
        obs[lo:hi] = (corrected[lo:hi,:23] - meta["observation_mean"]) / meta["observation_std"]
    norm.flush()
    obs.flush()
    ids = np.repeat(np.arange(len(demos)), np.diff(offsets))
    distances = gf.cross_demo_distances(cKDTree(obs), obs, ids, np.arange(len(obs)), 1)
    np.save(OUT / "cross_demo_nearest.npy", distances, allow_pickle=False)
    result = {"checks": checks, "rows": len(states), "sigma_p23": float(np.median(distances)/np.sqrt(23)),
              "first_rows_corrected": len(first)}
    gf.write_json(OUT / "prepare.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
