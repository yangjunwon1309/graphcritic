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
    else:
        raise ValueError(args.stage)
    result["stage_seconds"] = time.perf_counter() - started
    data.stage_result(args.stage, **result)
    data.OUT = original_out


if __name__ == "__main__":
    main()
