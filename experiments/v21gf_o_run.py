"""Stages for the v2.1gf-o observation-space planner."""
from __future__ import annotations

import argparse
import time
import numpy as np
from scipy.spatial import cKDTree

import v21gf_data as data
import v21iq_inverse as iq

OUT = data.ROOT / "outputs/robomimic/square_mh/v21gf_o"
PREVIOUS = data.OUT
TAU = 2.65390673041908
KAPPA = 9.47469329300703


class Neighborhood:
    def __init__(self, round_id):
        self.directory = data.graph_dir(round_id)
        self.raw = data.array(self.directory, "states")
        self.norm = data.array(self.directory, "normalized")
        self.cost = data.array(self.directory, "cost_steps_v")
        self.stats = {key: np.asarray(value) if isinstance(value, list) else value
                      for key, value in data.read_json(OUT / "constants.json").items()}
        self.obs_mean = np.asarray(self.stats["obs_mean"])
        self.obs_std = np.asarray(self.stats["obs_std"])
        all_rows = data.pair_rows(data.array(self.directory, "offsets"))
        self.sources = all_rows[np.isfinite(self.cost[all_rows + 5])]
        self.tree = cKDTree(((self.raw[self.sources, :23] - self.obs_mean) / self.obs_std))

    def candidates(self, x, *, bounded=False):
        raw_obs = np.asarray(x)[..., :23] * self.stats["sigma_s"][:23] + self.stats["mu_s"][:23]
        obs_norm = (raw_obs - self.obs_mean) / self.obs_std
        distances, index = self.tree.query(obs_norm, k=16, workers=1)
        rows = self.sources[index]
        energy = 5.0 + self.cost[rows + 5] + KAPPA * distances
        return rows, distances, energy, (distances <= TAU) & np.isfinite(energy)

    def normalized_goals(self, state_rows, target_rows):
        return (data.goal(state_rows, self.raw[target_rows]) - self.stats["mu_z"]) / self.stats["sigma_z"]


def choose(neighborhood, inverse, flow, mode, obs, previous, stats, seed, decision, frame):
    raw = data.state(obs, previous)
    norm = (raw - stats["mu_s"]) / stats["sigma_s"]
    rows, dist, energy, eligible = neighborhood.candidates(norm)
    if mode == "1":
        target = flow(norm, seed, decision)[0]
    elif eligible.any():
        positions = np.flatnonzero(eligible)
        chosen = positions[np.lexsort((rows[positions], dist[positions], energy[positions]))[0]]
        target = neighborhood.normalized_goals(raw, [rows[chosen] + 5])[0]
    else:
        scores = KAPPA * dist + neighborhood.cost[rows]
        chosen = np.lexsort((rows, dist, scores))[0]
        target = neighborhood.normalized_goals(raw, [rows[chosen]])[0]
    action = inverse(np.r_[norm, target][None])[0].astype(np.float32)
    return action, {"frame": frame, "eligible": int(eligible.sum()), "velocity_ratio": 0.0}


def setup():
    from pathlib import Path
    import shutil
    graph = OUT / "graph"
    graph.mkdir(parents=True, exist_ok=True)
    stats = data.read_json(PREVIOUS / "constants.json")
    meta = data.read_json(iq.META_PATH)
    stats.update(tau_s=TAU, kappa=KAPPA, sigma_p=data.read_json(OUT / "prepare.json")["sigma_p23"],
                 obs_mean=meta["observation_mean"], obs_std=meta["observation_std"])
    data.write_json(OUT / "constants.json", stats)
    copies = {
        OUT / "states.npy": graph / "states.npy",
        OUT / "normalized37.npy": graph / "normalized.npy",
        iq.GRAPH / "cost_steps.npy": graph / "cost_steps_v.npy",
        PREVIOUS / "graph" / "offsets.npy": graph / "offsets.npy",
        PREVIOUS / "graph" / "goals.npy": graph / "goals.npy",
        PREVIOUS / "graph" / "success.npy": graph / "success.npy",
        PREVIOUS / "graph" / "skill.npy": graph / "skill.npy",
        PREVIOUS / "graph" / "val_demo.npy": graph / "val_demo.npy",
        PREVIOUS / "graph" / "actions.npy": graph / "actions.npy",
        PREVIOUS / "graph" / "demos.json": graph / "demos.json",
    }
    for source, target in copies.items():
        if not target.exists():
            shutil.copyfile(source, target)
    inverse = OUT / "inverse"
    inverse.mkdir(exist_ok=True)
    for seed in range(5):
        target = inverse / f"seed_{seed}.msgpack"
        if not target.exists():
            shutil.copyfile(PREVIOUS / "inverse" / target.name, target)
    return {"rows": len(data.load(graph / "states.npy")), "sigma_p23": stats["sigma_p"],
            "tau_s": TAU, "kappa": KAPPA}


def relabel(round_id):
    import jax
    import jax.numpy as jnp

    neighborhood = Neighborhood(round_id)
    raw, norm, stats = neighborhood.raw, neighborhood.norm, neighborhood.stats
    directory = data.graph_dir(round_id).parent / "labels"
    directory.mkdir(parents=True, exist_ok=True)
    count = len(raw) * 3
    arrays = {}
    for name, dtype, shape in (("states", "float32", (count, 37)),
                               ("indices", "int32", (count, 16)),
                               ("weights", "float32", (count, 16)),
                               ("goals", "float32", (count, 16, 8))):
        arrays[name] = np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
    # Float64 distances are computed over every valid source on the GPU.
    jax.config.update("jax_enable_x64", True)
    ref = jnp.asarray((raw[neighborhood.sources, :23] - neighborhood.obs_mean) / neighborhood.obs_std)
    ref_norm = jnp.sum(ref * ref, axis=1)

    @jax.jit
    def nearest(query):
        distances = jnp.maximum(jnp.sum(query * query, axis=1, keepdims=True) + ref_norm[None, :]
                                - 2 * query @ ref.T, 0.0)
        values, indices = jax.lax.top_k(-distances, 16)
        return jnp.sqrt(-values), indices

    rng = np.random.default_rng(0)
    written = 0
    counts = []
    goal_path_max = 0.0
    for variant in range(3):
        before = written
        for begin in range(0, len(raw), 256):
            sx = np.asarray(norm[begin:begin+256]).copy()
            observed = np.asarray(raw[begin:begin+256, :23]).copy()
            o = (observed - neighborhood.obs_mean) / neighborhood.obs_std
            if variant:
                o += rng.normal(0, stats["sigma_p"], size=o.shape)
                observed = o * neighborhood.obs_std + neighborhood.obs_mean
                sx[:, :23] = (observed - stats["mu_s"][:23]) / stats["sigma_s"][:23]
            distances, indices = nearest(jnp.asarray(o))
            distances, indices = np.asarray(distances), np.asarray(indices)
            rows = neighborhood.sources[indices]
            energy = 5 + neighborhood.cost[rows+5] + KAPPA * distances
            valid = distances <= TAU
            keep = valid.any(axis=1)
            sx, rows, energy, valid = sx[keep], rows[keep], energy[keep], valid[keep]
            if not len(sx):
                continue
            energy = np.where(valid, energy, np.inf)
            weights = np.exp(energy.min(axis=1, keepdims=True) - energy)
            weights /= weights.sum(axis=1, keepdims=True)
            goals = np.zeros((*valid.shape, 8), dtype=np.float32)
            state = (sx * stats["sigma_s"] + stats["mu_s"])[np.nonzero(valid)[0]]
            raw_goals = neighborhood.normalized_goals(state, rows[valid] + 5)
            goals[valid] = raw_goals
            goal_path_max = max(goal_path_max, float(np.max(np.abs(raw_goals - goals[valid]))))
            end = written + len(sx)
            arrays["states"][written:end] = sx
            arrays["indices"][written:end] = np.where(valid, rows, -1)
            arrays["weights"][written:end] = weights
            arrays["goals"][written:end] = goals
            written = end
        counts.append(written-before)
    for arr in arrays.values():
        arr.flush()
    result = {"rows": written, "counts": counts, "goal_path_max": goal_path_max,
              "devices": [str(d) for d in jax.devices()]}
    data.write_json(directory / "summary.json", result)
    return result


def main():
    import v21gf_learning as learning
    import v21gf_online as online
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    args = parser.parse_args()
    started = time.perf_counter()
    original_out = data.OUT
    data.OUT = OUT
    online.data.Neighborhood = Neighborhood
    online.choose = choose
    if args.stage == "setup":
        result = setup()
    elif args.stage == "eval_0_planner":
        result = online.evaluate(0, "planner", None, OUT / "offline" / args.stage)
    elif args.stage == "label_0":
        result = relabel(0)
    elif args.stage == "flow_0":
        result = learning.train_flow(0)
    elif args.stage.startswith("eval_0_1_"):
        step = int(args.stage.rsplit("_", 1)[1])
        result = online.evaluate(0, "1", step, OUT / "offline" / args.stage)
    else:
        raise ValueError(args.stage)
    result["stage_seconds"] = time.perf_counter() - started
    data.stage_result(args.stage, **result)
    data.OUT = original_out


if __name__ == "__main__":
    main()
