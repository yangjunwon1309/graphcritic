#!/usr/bin/env python3
"""v2.1gf-can2: sign-invariant Can retrieval and shared graph extension."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

import numpy as np
import v21gf_data as data
import v21iq_inverse as iq
import v21gf_o_run as shared
import v21oc_oracle_continuous_adv as oc
from v21gf_can2_geometry import compute_dataset, raw_new

BASE = ROOT / "outputs/robomimic/can_mh"
SOURCE = BASE / "v21gf_can"
SETTINGS = {
    "wo20": {"out": BASE / "v21gf_can2/wo20", "source": SOURCE / "wo20",
             "data": BASE / "v21/data/gsr_subset.hdf5", "graph": BASE / "v21b/graph",
             "rows": 34402,
             "subset_sha": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
             "cost_sha": "b713b616d467fda803bdded0257418cc7c379173bb5760d8b991889ac414a07e",
             "probe_demos": ["demo_50", "demo_51", "demo_52"],
             "old_rounds": {0: (0.88, 0.86), 1: (0.86, 0.84), 2: (0.80, 0.64),
                            3: (0.76, 0.72), 4: (0.74, 0.62)}},
    "wb20": {"out": BASE / "v21gf_can2/wb20", "source": SOURCE / "wb20",
             "data": BASE / "v21wb/data/wb_subset.hdf5", "graph": BASE / "v21wb/graph",
             "rows": 33203,
             "subset_sha": "a0ec63d1340d1f3ce26d93c64e290b1b04e30058ec7569c94fa74e6085e9d6cd",
             "cost_sha": "f138b23acc27a21ba3ab4c1b0d4fef87ad3297914decc6276cfbbb68fa5d5824",
             "probe_demos": ["demo_1", "demo_3", "demo_11"],
             "old_rounds": {0: (0.84, 0.76), 1: (0.74, 0.70), 2: (0.70, 0.68),
                            3: (0.66, 0.62), 4: (0.58, 0.44)}}
}
CFG = None


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def configure(dataset: str) -> None:
    global CFG
    if dataset not in SETTINGS:
        raise SystemExit("dataset must be wo20 or wb20")
    CFG = {**SETTINGS[dataset], "name": dataset}
    data.OUT = CFG["out"]
    data.ROWS = CFG["rows"]
    data.TASK = "can"
    iq.DATA = CFG["data"]
    iq.GRAPH = data.OUT / "graph"
    iq.META_PATH = CFG["source"] / "inverse/metadata.json"
    os.environ["V21GF_CAN_DATASET"] = dataset
    os.environ["V21GF_CAN_DATA_PATH"] = str(CFG["data"])
    online.WORKERS = 10
    online.data.Neighborhood = Neighborhood
    online.choose = choose


def input_gate():
    required = [
        CFG["data"], CFG["graph"] / "cost_steps.npy",
        CFG["source"] / "graph/states.npy", CFG["source"] / "graph/actions.npy",
        CFG["source"] / "graph/offsets.npy", CFG["source"] / "graph/goals.npy",
        CFG["source"] / "graph/success.npy", CFG["source"] / "graph/skill.npy",
        CFG["source"] / "graph/val_demo.npy", CFG["source"] / "graph/demos.json",
        CFG["source"] / "graph/node_rows.npy", CFG["source"] / "graph/node_demos.npy",
        CFG["source"] / "graph/local_radii.npy", CFG["source"] / "graph/component_edges_upper.npy",
        CFG["source"] / "graph/cost_steps_v.npy", CFG["source"] / "constants.json",
        CFG["source"] / "flow/ema_100000.msgpack", CFG["source"] / "flow/training_state.msgpack",
        *(CFG["source"] / f"inverse/seed_{seed}.msgpack" for seed in range(5)),
        ROOT / "experiments/v21gf_o_run.py", ROOT / "experiments/v21gf_online.py",
        ROOT / "experiments/v21gf_learning.py", ROOT / "experiments/v21gf_data.py",
        ROOT / "experiments/v21b_local_rate_graph.py",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    hashes = {}
    for path in required:
        if path.is_file():
            hashes[str(path)] = sha(path)
    if CFG["data"].is_file():
        if hashes[str(CFG["data"])] != CFG["subset_sha"]:
            missing.append(f"sha256 mismatch: {CFG['data']} expected {CFG['subset_sha']} got {hashes[str(CFG['data'])]}")
    cost_path = CFG["graph"] / "cost_steps.npy"
    if cost_path.is_file():
        if hashes[str(cost_path)] != CFG["cost_sha"]:
            missing.append(f"sha256 mismatch: {cost_path} expected {CFG['cost_sha']} got {hashes[str(cost_path)]}")
    for seed in range(5):
        path = CFG["source"] / f"inverse/seed_{seed}.msgpack"
        if path.is_file():
            hashes[f"g_theta_seed_{seed}"] = {"path": str(path), "sha256": hashes[str(path)]}
    hashes["first_row_fixed_observations"] = {"path": str(CFG["source"] / "graph/states.npy"),
                                               "sha256": hashes[str(CFG["source"] / "graph/states.npy")]}
    hashes["sbar37_zbar_stats"] = {"path": str(CFG["source"] / "constants.json"),
                                    "sha256": hashes[str(CFG["source"] / "constants.json")]}
    hashes["flow_100k_ema"] = {"path": str(CFG["source"] / "flow/ema_100000.msgpack"),
                               "sha256": hashes[str(CFG["source"] / "flow/ema_100000.msgpack")]}
    try:
        shared_commit = data.git("merge-base", "--is-ancestor", "36e8928", "HEAD")
        del shared_commit
        square_code = data.git("show", "36e8928:experiments/v21gf_o_run.py")
        if "def augment(" not in square_code:
            missing.append("Square graph augmentation function absent at commit 36e8928")
    except Exception as exc:
        missing.append(f"Square graph augmentation source 36e8928 unavailable: {type(exc).__name__}: {exc}")
    result = {"dataset": CFG["name"], "passed": not missing, "missing": missing,
              "hashes": hashes, "source_v21gf_can": str(CFG["source"]),
              "offline_graph": str(CFG["graph"]),
              "square_augmentation": {"commit": "36e8928", "file": "experiments/v21gf_o_run.py",
                                      "function": "augment", "current_shared_helper": "augment_graph"},
              "head": data.git("rev-parse", "HEAD"),
              "b769ee3_ancestor": data.git("merge-base", "--is-ancestor", "b769ee3", "HEAD") == ""}
    data.write_json(CFG["out"] / "gates/input.json", result)
    data.stage_result("input_gate", **result)
    if missing:
        raise SystemExit(2)
    return result


def _copy(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(source) != sha(target):
            raise RuntimeError(f"existing can2 file differs from source: {target}")
        return
    shutil.copyfile(source, target)


def prepare0():
    graph = data.graph_dir(0)
    graph.mkdir(parents=True, exist_ok=True)
    source_graph = CFG["source"] / "graph"
    graph_names = ("states.npy", "actions.npy", "offsets.npy", "goals.npy", "success.npy", "skill.npy",
                   "val_demo.npy", "demos.json", "node_rows.npy", "node_demos.npy", "local_radii.npy",
                   "component_edges_upper.npy", "cost_steps_v.npy", "normalized.npy")
    for name in graph_names:
        _copy(source_graph / name, graph / name)
    _copy(CFG["graph"] / "cost_steps.npy", graph / "cost_steps.npy")
    # The shared Square extension expects node-level costs on its prior graph.
    if not (graph / "node_cost.npy").exists():
        rows = data.load(graph / "node_rows.npy")
        costs = data.load(graph / "cost_steps_v.npy")
        data.save(graph / "node_cost.npy", np.asarray(costs[rows]))
    _copy(CFG["source"] / "flow/ema_100000.msgpack", data.OUT / "flow/ema_100000.msgpack")
    _copy(CFG["source"] / "flow/training_state.msgpack", data.OUT / "flow/training_state.msgpack")
    for seed in range(5):
        _copy(CFG["source"] / f"inverse/seed_{seed}.msgpack", data.OUT / f"inverse/seed_{seed}.msgpack")
    constants = data.read_json(CFG["source"] / "constants.json")
    geometry = compute_dataset(data.array(graph, "states"), data.array(graph, "offsets"),
                               data.read_json(graph / "demos.json"), CFG["data"],
                               data.OUT / "geometry", CFG["name"], CFG["data"])
    constants.update(mu_new=geometry["mu_new"], sigma_new=geometry["sigma_new"],
                     tau_new=geometry["tau_new"], kappa_new=geometry["kappa_new"],
                     zero_new_displacements=geometry["excluded_zero_displacement_pairs"])
    data.write_json(data.OUT / "constants.json", constants)
    _copy(data.OUT / "geometry/neighbor_normalized.npy", graph / "neighbor_normalized.npy")
    data.normalized_data(0)
    result = {"dataset": CFG["name"], "rows": CFG["rows"], "demos": len(data.array(graph, "offsets"))-1,
              "geometry": geometry, "source_constants": str(CFG["source"] / "constants.json"),
              "source_flow_ema": str(CFG["source"] / "flow/ema_100000.msgpack"),
              "source_inverse_ensemble": [str(CFG["source"] / f"inverse/seed_{s}.msgpack") for s in range(5)]}
    data.write_json(data.OUT / "prepare.json", result)
    return result


class Neighborhood:
    def __init__(self, round_id):
        from scipy.spatial import cKDTree
        self.directory = data.graph_dir(round_id)
        self.raw = data.array(self.directory, "states")
        self.norm = data.array(self.directory, "normalized")
        self.cost = data.array(self.directory, "cost_steps_v")
        self.offsets = data.array(self.directory, "offsets")
        self.stats = {k: np.asarray(v) if isinstance(v, list) else v
                      for k, v in data.read_json(data.OUT / "constants.json").items()}
        self.new_norm = data.array(self.directory, "neighbor_normalized")
        if len(self.new_norm) != len(self.raw):
            raise RuntimeError("ō_new row array and graph state rows differ")
        all_rows = data.pair_rows(self.offsets)
        self.sources = all_rows[np.isfinite(self.cost[all_rows+5])]
        self.online_mask = self.sources >= data.ROWS
        self.tree = cKDTree(np.asarray(self.new_norm[self.sources], dtype=np.float64))
        self.offline_sources = self.sources[~self.online_mask]
        self.online_sources = self.sources[self.online_mask]
        self.offline_tree = (cKDTree(np.asarray(self.new_norm[self.offline_sources], dtype=np.float64))
                             if len(self.offline_sources) else None)
        self.online_tree = (cKDTree(np.asarray(self.new_norm[self.online_sources], dtype=np.float64))
                            if len(self.online_sources) else None)

    def query_new(self, observation):
        raw = np.asarray(observation, dtype=np.float64)[:23]
        value = raw_new(raw)
        return (value-np.asarray(self.stats["mu_new"], dtype=np.float64))/np.asarray(self.stats["sigma_new"], dtype=np.float64)

    def candidates(self, state37, *, bounded=False):
        query = self.query_new(np.asarray(state37)[:23])
        k = min(16, len(self.sources))
        dist, index = self.tree.query(query, k=k, workers=1)
        dist, index = np.atleast_1d(dist), np.atleast_1d(index)
        rows = self.sources[index]
        energy = 5.0 + np.asarray(self.cost[rows+5], dtype=np.float64) + float(self.stats["kappa_new"])*dist
        eligible = (dist <= float(self.stats["tau_new"])) & np.isfinite(energy)
        return rows, dist, energy, eligible

    def nearest_distances(self, query):
        offline = float(self.offline_tree.query(query, k=1, workers=1)[0]) if self.offline_tree is not None else None
        on = float(self.online_tree.query(query, k=1, workers=1)[0]) if self.online_tree is not None else None
        return offline, on

    def normalized_goals(self, state_rows, target_rows, phase_closed=None):
        raw_goal = data.goal(state_rows, self.raw[target_rows], phase_closed=phase_closed)
        return (raw_goal-np.asarray(self.stats["mu_z"])) / np.asarray(self.stats["sigma_z"])


def choose(neighborhood, inverse, flow, mode, observation, previous, stats, seed, decision, frame,
           previous_action=None):
    state37 = data.state(observation, previous)
    norm = (state37-stats["mu_s"]) / stats["sigma_s"]
    rows, dist, energy, eligible = neighborhood.candidates(norm)
    raw_query = neighborhood.query_new(observation)
    nearest_offline, nearest_online = neighborhood.nearest_distances(raw_query)
    phase_closed = bool(previous_action is not None and float(previous_action[6]) > 0.0)
    phase = np.asarray([phase_closed])
    if mode == "1":
        target = flow(norm, seed, decision)[0]
        selected = None
        fallback = False
    elif eligible.any():
        positions = np.flatnonzero(eligible)
        chosen = positions[np.lexsort((rows[positions], dist[positions], energy[positions]))[0]]
        selected = int(rows[chosen] + 5)
        target = neighborhood.normalized_goals(norm, [selected], phase_closed=phase)[0]
        fallback = False
    else:
        scores = float(stats["kappa_new"])*dist + neighborhood.cost[rows]
        chosen = np.lexsort((rows, dist, scores))[0]
        selected = int(rows[chosen])
        target = neighborhood.normalized_goals(norm, [selected], phase_closed=phase)[0]
        fallback = True
    action = np.asarray(inverse(np.r_[norm, target][None])[0], dtype=np.float32)
    chunk = np.clip(action.reshape(5, 7), -1.0, 1.0)
    signs = np.sign(chunk[:, 6])
    detail = {"frame": int(frame), "eligible": int(eligible.sum()), "velocity_ratio": 0.0,
              "target_row": selected, "n16_online_fraction": float(np.mean(rows >= data.ROWS)),
              "e_online_fraction": float(np.mean(rows[eligible] >= data.ROWS)) if eligible.any() else 0.0,
              "nearest_offline_distance": nearest_offline,
              "nearest_online_distance": nearest_online,
              "fallback": bool(fallback), "phase_closed": bool(phase_closed),
              "chunk_gripper_sign_changed": bool(np.any(signs[1:] != signs[:-1]))}
    return action, detail


def node_spec():
    from experiments import v21b_local_rate_graph as old

    constants = data.read_json(data.OUT / "constants.json")
    mean = np.asarray(constants["mu_new"], dtype=np.float64)
    std = np.asarray(constants["sigma_new"], dtype=np.float64)

    def feature_window(obs, lo, row):
        ids = np.maximum(int(lo), np.arange(int(row)-4, int(row)+1, dtype=np.int64))
        values = raw_new(np.asarray(obs[ids, :23], dtype=np.float64))
        return ((values-mean)/std).astype(np.float32).reshape(-1)

    def state_fn(obs, world_order, eef_order):
        return old._component_state("can", np.asarray(obs)[:23], world_order, eef_order)

    def dist_one(x, i, j, component):
        i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
        if component == 0:
            return np.linalg.norm(x[i, 0:3]-x[j, 0:3], axis=1)
        if component == 1:
            return old.quaternion_angle(x[i, 3:7], x[j, 3:7])
        if component == 2:
            return np.abs(x[i, 7]-x[j, 7])
        if component == 3:
            return np.linalg.norm(x[i, 8:11]-x[j, 8:11], axis=1)
        if component == 4:
            z = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (len(i), 3))
            qi = old._rotation(x[i, 11:15], "xyzw")
            qj = old._rotation(x[j, 11:15], "xyzw")
            zi = old.rotate_vector_xyzw(qi, z)
            zj = old.rotate_vector_xyzw(qj, z)
            return np.arccos(np.clip(np.sum(zi*zj, axis=1), -1.0, 1.0))
        if component == 5:
            return np.linalg.norm(x[i, 15:18]-x[j, 15:18], axis=1)
        raise IndexError(component)

    spec = {"names": old.COMPONENTS, "eps": old.EPS.copy(), "state_fn": state_fn,
            "state_dim": 18, "feature_obs_dim": 23, "feature_fn": feature_window,
            "distance_fn": lambda x, i, j: np.column_stack([dist_one(x, i, j, c) for c in range(6)]),
            "distance_one_fn": dist_one, "fail_order": old.FAIL_ORDER, "M": 16}
    return spec


def _graph_diagnostics(round_id, result):
    current = data.graph_dir(round_id)
    previous = data.graph_dir(round_id-1)
    node_demo = data.array(current, "node_demos")
    radii = np.asarray(data.array(current, "local_radii"), dtype=np.float64)
    cost = data.array(current, "node_cost")
    prev_cost = data.array(previous, "node_cost")
    prev_demo = data.array(previous, "node_demos")
    prev_count = len(prev_cost)
    offline_demo_count = len(data.array(data.graph_dir(0), "offsets"))-1
    current_edges = np.asarray(data.array(current, "component_edges_upper"), dtype=np.int64)
    previous_edges = np.asarray(data.array(previous, "component_edges_upper"), dtype=np.int64)
    total_nodes = len(node_demo)
    key_scale = max(1, total_nodes)
    cur_keys = np.sort(current_edges[:, 0]*key_scale+current_edges[:, 1])
    old_keys = np.sort(previous_edges[:, 0]*key_scale+previous_edges[:, 1])
    added_mask = ~np.isin(cur_keys, old_keys, assume_unique=True)
    added = current_edges[np.searchsorted(np.sort(current_edges[:,0]*key_scale+current_edges[:,1]), cur_keys[added_mask])]
    if len(current_edges):
        edge_keys = current_edges[:,0]*key_scale+current_edges[:,1]
        added = current_edges[np.isin(edge_keys, cur_keys[added_mask], assume_unique=False)]
    if len(added):
        di, dj = node_demo[added[:,0]], node_demo[added[:,1]]
        online_i, online_j = di >= offline_demo_count, dj >= offline_demo_count
        bridge = {"online_offline": int(np.count_nonzero(online_i ^ online_j)),
                  "online_same_episode": int(np.count_nonzero(online_i & online_j & (di == dj))),
                  "online_cross_episode": int(np.count_nonzero(online_i & online_j & (di != dj)))}
    else:
        bridge = {"online_offline": 0, "online_same_episode": 0, "online_cross_episode": 0}
    new_node_count = total_nodes-prev_count
    new_episode_count = 50
    violation = cost[:prev_count] > prev_cost
    offline_old = prev_demo < offline_demo_count
    online_old = ~offline_old
    online_mask = node_demo >= offline_demo_count
    radii_stats = {"online_p50": np.percentile(radii[online_mask], 50, axis=0).tolist() if online_mask.any() else [None]*6,
                   "offline_p50": np.percentile(radii[~online_mask], 50, axis=0).tolist() if (~online_mask).any() else [None]*6}
    result.update({"added_time_edges": int(max(0, new_node_count-new_episode_count)),
                   "added_bridges": bridge,
                   "radii_p50": radii_stats,
                   "reachable_node_fraction": float(np.isfinite(cost).mean()),
                   "monotonic_violations": {"offline": int(np.count_nonzero(violation & offline_old)),
                                            "online": int(np.count_nonzero(violation & online_old))},
                   "new_nodes": new_node_count})
    data.write_json(current / "summary.json", result)
    return result


def augment(round_id):
    data.augmented_data(round_id)
    graph_dir = data.graph_dir(round_id)
    states = data.array(graph_dir, "states")
    target = np.lib.format.open_memmap(graph_dir/"neighbor_normalized.npy", mode="w+",
                                       dtype=np.float32, shape=(len(states),23))
    base = np.load(data.OUT/"geometry/neighbor_normalized.npy", mmap_mode="r")
    target[:data.ROWS] = base[:data.ROWS]
    stats = data.read_json(data.OUT/"constants.json")
    for begin in range(data.ROWS, len(states), 8192):
        end = min(len(states), begin+8192)
        values = raw_new(np.asarray(states[begin:end,:23], dtype=np.float64))
        target[begin:end] = ((values-stats["mu_new"])/stats["sigma_new"]).astype(np.float32)
    target.flush()
    result = shared.augment_graph(round_id, node_spec())
    return _graph_diagnostics(round_id, result)


def relabel(round_id):
    import jax
    import jax.numpy as jnp

    neighborhood = Neighborhood(round_id)
    raw, norm, stats = neighborhood.raw, neighborhood.norm, neighborhood.stats
    offsets = neighborhood.offsets
    directory = data.graph_dir(round_id).parent / "labels"
    directory.mkdir(parents=True, exist_ok=True)
    cap = len(raw)*3
    arrays = {
        "states": np.lib.format.open_memmap(directory/"states.npy", mode="w+", dtype=np.float32, shape=(cap,37)),
        "indices": np.lib.format.open_memmap(directory/"indices.npy", mode="w+", dtype=np.int32, shape=(cap,16)),
        "weights": np.lib.format.open_memmap(directory/"weights.npy", mode="w+", dtype=np.float32, shape=(cap,16)),
        "goals": np.lib.format.open_memmap(directory/"goals.npy", mode="w+", dtype=np.float32, shape=(cap,16,8)),
    }
    jax.config.update("jax_enable_x64", True)
    ref = jnp.asarray(np.asarray(neighborhood.new_norm[neighborhood.sources], dtype=np.float64))
    ref_norm = jnp.sum(ref*ref, axis=1)

    @jax.jit
    def nearest(query):
        d2 = jnp.maximum(jnp.sum(query*query, axis=1, keepdims=True) + ref_norm[None,:] - 2*query@ref.T, 0.0)
        values, indices = jax.lax.top_k(-d2, 16)
        return jnp.sqrt(-values), indices

    written = 0
    per_variant = []
    goal_path_max = 0.0
    for variant in range(3):
        rng = np.random.default_rng(0)
        if variant == 2:
            rng.normal(0, float(stats["sigma_p"]), size=(data.ROWS,23))
        before = written
        for begin in range(0, len(raw), 4096):
            end = min(len(raw), begin+4096)
            sx = np.asarray(norm[begin:end], dtype=np.float32).copy()
            raw_obs = sx[:,:23].astype(np.float64)*stats["sigma_s"][:23] + stats["mu_s"][:23]
            if variant:
                sx[:,:23] += rng.normal(0, float(stats["sigma_p"]), size=sx[:,:23].shape).astype(np.float32)
                raw_obs = sx[:,:23].astype(np.float64)*stats["sigma_s"][:23] + stats["mu_s"][:23]
            query_raw = raw_new(raw_obs)
            query = ((query_raw-stats["mu_new"])/stats["sigma_new"]).astype(np.float64)
            d, idx = nearest(jnp.asarray(query))
            d, idx = np.asarray(d), np.asarray(idx, dtype=np.int64)
            rows = neighborhood.sources[idx]
            energy = 5.0 + np.asarray(neighborhood.cost[rows+5], dtype=np.float64) + float(stats["kappa_new"])*d
            valid = (d <= float(stats["tau_new"])) & np.isfinite(energy)
            keep = valid.any(axis=1)
            if not np.any(keep):
                continue
            sx, rows, energy, valid = sx[keep], rows[keep], energy[keep], valid[keep]
            energy = np.where(valid, energy, np.inf)
            minimum = np.min(energy, axis=1, keepdims=True)
            weights = np.exp(-(energy-minimum))
            weights[~valid] = 0.0
            weights /= weights.sum(axis=1, keepdims=True)
            qids = np.nonzero(valid)[0]
            current = (sx*np.asarray(stats["sigma_s"])+np.asarray(stats["mu_s"]))[qids]
            source_ids = begin + np.arange(end-begin, dtype=np.int64)
            phase = data.phase_closed_for_rows(source_ids, offsets, data.array(neighborhood.directory,"actions"))[keep][qids]
            targets = rows[valid]+5
            goal_raw = data.goal(current, raw[targets], phase_closed=phase)
            goal_norm = ((goal_raw-np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])).astype(np.float32)
            goal_values = np.zeros((len(sx),16,8), dtype=np.float32)
            goal_values[valid] = goal_norm
            goal_path_max = max(goal_path_max, float(np.max(np.abs(goal_values[valid]-goal_norm))) if len(goal_norm) else 0.0)
            stop = written+len(sx)
            arrays["states"][written:stop] = sx
            arrays["indices"][written:stop] = np.where(valid, rows, -1)
            arrays["weights"][written:stop] = weights.astype(np.float32)
            arrays["goals"][written:stop] = goal_values
            written = stop
        per_variant.append(written-before)
    for arr in arrays.values():
        arr.flush()
    summary = {"rows": written, "counts": per_variant, "chunk_size": 4096,
               "goal_path_max": goal_path_max,
               "devices": [str(device) for device in jax.devices()]}
    data.write_json(directory/"summary.json", summary)
    return summary


def _episode_diagnostics(path):
    rows = oc._jsonl_read(path)
    transitions = []
    changed = []
    d1 = []
    for episode in rows:
        decisions = episode.get("decisions", [])
        phases = [bool(x.get("phase_closed", False)) for x in decisions]
        transitions.append(sum(a != b for a,b in zip(phases, phases[1:])))
        changed.extend(bool(x.get("chunk_gripper_sign_changed", False)) for x in decisions)
        d1.extend(x for x in decisions if "n16_online_fraction" in x)
    result = {"episodes": len(rows),
              "phase_transitions_per_episode_p50_p90": np.percentile(transitions,[50,90]).tolist() if transitions else [None,None],
              "chunk_gripper_sign_changed_fraction": float(np.mean(changed)) if changed else None,
              "episodes_detail": [{"seed": int(row["seed"]),
                                   "phase_transitions": sum(bool(a.get("phase_closed",False)) != bool(b.get("phase_closed",False))
                                                            for a,b in zip(row.get("decisions",[]),row.get("decisions",[])[1:])),
                                   "chunk_sign_changed_fraction": float(np.mean([bool(x.get("chunk_gripper_sign_changed",False))
                                                                                for x in row.get("decisions",[])]))
                                                               if row.get("decisions") else None}
                                  for row in rows]}
    if d1:
        result["D1"] = {
            "N16_online_fraction_mean": float(np.mean([x["n16_online_fraction"] for x in d1])),
            "E_online_fraction_mean": float(np.mean([x["e_online_fraction"] for x in d1])),
            "nearest_offline_distance_p50": float(np.median([x["nearest_offline_distance"] for x in d1
                                                              if x.get("nearest_offline_distance") is not None])),
            "nearest_online_distance_p50": (float(np.median([x["nearest_online_distance"] for x in d1
                                                               if x.get("nearest_online_distance") is not None]))
                                              if any(x.get("nearest_online_distance") is not None for x in d1) else None),
            "E_size_p50": float(np.median([x["eligible"] for x in d1])),
            "graph_fallback_fraction": float(np.mean([x["fallback"] for x in d1]))}
    return result


def _evaluate(round_id, mode, step, *, collect=False):
    if collect:
        directory = data.OUT / f"r{round_id+1}/collect"
        if directory.exists():
            shutil.rmtree(directory)
        used_step = 100000+round_id*20000
    elif mode == "planner":
        directory = data.OUT / "offline/eval_0_planner" if round_id == 0 else data.OUT/f"r{round_id}/eval_{round_id}_planner"
        used_step = None
    else:
        directory = data.OUT/f"r{round_id}/eval_{round_id}_1"
        used_step = step
    start = time.perf_counter()
    result = online.evaluate(round_id, mode, used_step, directory, collect=collect,
                             collect_seed_start=(2000+50*round_id if collect else None))
    result["episode_diagnostics"] = _episode_diagnostics(directory/"episodes.jsonl")
    if mode == "planner":
        result["D1"] = result["episode_diagnostics"].get("D1", {})
    if collect:
        flow_path = data.OUT/f"flow/ema_{used_step}.msgpack"
        if not flow_path.is_file() and round_id > 0:
            flow_path = data.OUT/f"r{round_id}/flow/ema_{used_step}.msgpack"
        result["flow_sha256"] = sha(flow_path)
        trajectory_paths = sorted((directory/"trajectories").glob("*.npz"))
        result["collected_episodes"] = len(trajectory_paths)
        result["collection_seeds"] = [2000+50*round_id, 2000+50*round_id+49]
        result["collected_env_steps"] = int(sum(int(np.load(path, allow_pickle=False)["length"]) for path in trajectory_paths))
    result["stage_seconds"] = time.perf_counter()-start
    return result


def record_collection(round_id):
    """Record metadata for a completed collection without rerunning its episodes."""
    directory = data.OUT/f"r{round_id}/collect"
    summary_path = directory/"summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    result = json.loads(summary_path.read_text())
    used_step = 100000 + (round_id-1)*20000
    flow_path = data.OUT/"flow"/f"ema_{used_step}.msgpack" if round_id == 1 else data.OUT/f"r{round_id-1}/flow"/f"ema_{used_step}.msgpack"
    result.update({
        "dataset": CFG["name"],
        "flow_sha256": sha(flow_path),
        "collection_seeds": [2000+50*(round_id-1), 2000+50*(round_id-1)+49],
        "episode_diagnostics": _episode_diagnostics(directory/"episodes.jsonl"),
        "collected_episodes": len(list((directory/"trajectories").glob("*.npz"))),
        "collected_env_steps": int(sum(int(np.load(path, allow_pickle=False)["length"])
                                        for path in (directory/"trajectories").glob("*.npz"))),
    })
    return result


def main():
    global online
    import argparse
    import v21gf_online as online
    import v21gf_learning as learning
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(SETTINGS))
    parser.add_argument("stage")
    args = parser.parse_args()
    configure(args.dataset)
    stage = args.stage
    started = time.perf_counter()
    if stage == "input_gate":
        result = input_gate()
    elif stage == "prepare0":
        result = prepare0()
    elif stage.startswith("eval_0_planner"):
        result = _evaluate(0, "planner", None)
    elif stage == "label_0":
        result = relabel(0)
    elif stage.startswith("collect_record_"):
        round_id = int(stage.rsplit("_",1)[1])
        result = record_collection(round_id)
    elif stage.startswith("collect_"):
        round_id = int(stage.rsplit("_",1)[1])
        result = _evaluate(round_id-1, "1", 100000+(round_id-1)*20000, collect=True)
    elif stage.startswith("graph_"):
        result = augment(int(stage.rsplit("_",1)[1]))
    elif stage.startswith("label_"):
        result = relabel(int(stage.rsplit("_",1)[1]))
    elif stage.startswith("flow_"):
        result = learning.train_flow(int(stage.rsplit("_",1)[1]))
    elif stage.startswith("inverse_"):
        result = shared.train_inverse(int(stage.rsplit("_",1)[1]))
    elif stage.startswith("compare_"):
        result = shared.compare_weights(int(stage.rsplit("_",1)[1]))
    elif stage.startswith("eval_"):
        parts = stage.split("_")
        round_id = int(parts[1])
        if parts[2] == "planner":
            result = _evaluate(round_id, "planner", None)
        elif parts[2] == "1":
            step = 100000+round_id*20000
            result = _evaluate(round_id, "1", step)
        else:
            raise ValueError(stage)
    else:
        raise ValueError(stage)
    result["dataset"] = CFG["name"]
    result["stage_seconds"] = time.perf_counter()-started
    data.stage_result(stage, **result)


if __name__ == "__main__":
    main()
