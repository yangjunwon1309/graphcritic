"""States, SE(3) goals, graph distances, and flow labels for Square WO50."""
from __future__ import annotations

import json
import os
import subprocess
import time
from types import SimpleNamespace

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import v21iq_inverse as iq
import v21oc_oracle_continuous_adv as oc
from experiments import v21b_local_rate_graph as old
from graphcritic.envs.robomimic import OBS_KEYS, make_dqc_absorbing_goal_arrays, _skill_by_demo

ROOT = iq.ROOT
OUT = ROOT / "outputs/robomimic/square_mh/v21gf"
SPLIT = iq.fq.OUT / "split.json"
ROWS = 48765
K = 16
TASK = "square"
ANCESTOR = "8af3ee78b8093f34e8322959447ddec0362484e1"
load = lambda path: np.load(path, mmap_mode="r", allow_pickle=False)
save = iq._save_npy
write_json = iq._json


def read_json(path):
    return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def graph_dir(round_id):
    return OUT / "graph" if not round_id else OUT / f"r{round_id}/graph"


def array(directory, name):
    return load(directory / f"{name}.npy")


def stage_result(stage, **values):
    write_json(OUT / "logs" / f"{stage}.result.json", values)
    print(json.dumps(values, sort_keys=True), flush=True)
    return values


def input_gate():
    required = [iq.DATA, iq.GRAPH / "cost_steps.npy", iq.GRAPH / "gates.json",
                ROOT / "experiments/v21b_local_rate_graph.py", ROOT / "experiments/v21iq_inverse.py",
                ROOT / "experiments/v21ig_online.py", ROOT / "experiments/v21oc_oracle_continuous_adv.py",
                iq.OUT / "input_gate.json", iq.OUT / "theta_coordinate_check.json", SPLIT]
    errors = [f"missing {p}" for p in required if not p.is_file()]
    hashes = {}
    for path, expected in ((iq.DATA, iq.SUBSET_SHA), (iq.GRAPH / "cost_steps.npy", iq.COST_SHA)):
        if path.is_file():
            hashes[path.name] = iq._sha(path)
            if hashes[path.name] != expected:
                errors.append(f"{path}: {hashes[path.name]} != {expected}")
    if errors:
        stage_result("gate", passed=False, errors=errors, hashes=hashes)
        raise SystemExit(2)
    coordinate = read_json(iq.OUT / "input_gate.json")
    split = read_json(SPLIT)
    if (not coordinate["passed"] or not read_json(iq.OUT / "theta_coordinate_check.json")["passed"]
            or coordinate["osc_coordinate_convention"]["input_ref_frame"] != "world"
            or coordinate["osc_coordinate_convention"]["rotation_update"] != "R_delta @ R_current"
            or coordinate["osc_config"]["output_max"] != [0.05] * 3 + [0.5] * 3):
        errors.append("v2.1iq coordinate record mismatch")
    if len(split["training_demos"]) != 135 or len(split["validation_demos"]) != 15:
        errors.append("v2.1iq 135/15 split mismatch")
    result = stage_result("gate", passed=not errors, errors=errors, hashes=hashes,
                          root=git("rev-parse", "HEAD"), ancestor=ANCESTOR,
                          submodules=git("submodule", "status").splitlines(),
                          coordinate=coordinate["osc_coordinate_convention"],
                          output_max=coordinate["osc_config"]["output_max"])
    if not result["passed"]:
        raise SystemExit(2)


def rot(quat):
    quat = np.asarray(quat, dtype=np.float64)
    return Rotation.from_matrix(Rotation.from_quat(quat.reshape(-1, 4)).as_matrix())


def state(current, previous=None):
    """Accept a single observation or a batch of matched pairs."""
    current = np.asarray(current, dtype=np.float64)
    single = current.ndim == 1
    current = np.atleast_2d(current)
    previous = current if previous is None else np.atleast_2d(previous)
    diff = current - previous
    ee_angular = (rot(current[:, 3:7]) * rot(previous[:, 3:7]).inv()).as_rotvec()
    if TASK == "can":
        can_angular = (can_tilt(current[:, 19:23]) * can_tilt(previous[:, 19:23]).inv()).as_rotvec()
    else:
        can_angular = (rot(current[:, 19:23]) * rot(previous[:, 19:23]).inv()).as_rotvec()
    velocity = np.column_stack((diff[:, :3], ee_angular, diff[:, 7:9], diff[:, 16:19], can_angular))
    result = np.column_stack((current, velocity))
    return result[0] if single else result


def can_tilt(quat_xyzw):
    """Minimum rotation mapping world z onto the can's z axis (yaw removed)."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1, 4)
    target = rot(q).apply(np.broadcast_to(np.array([0., 0., 1.]), (len(q), 3)))
    source = np.broadcast_to(np.array([0., 0., 1.]), target.shape)
    cross = np.cross(source, target)
    sine = np.linalg.norm(cross, axis=1)
    cosine = np.clip(np.sum(source * target, axis=1), -1., 1.)
    angle = np.arctan2(sine, cosine)
    axis = cross / np.maximum(sine[:, None], 1e-15)
    antipodal = (sine < 1e-15) & (cosine < 0.)
    axis[antipodal] = np.array([1., 0., 0.])
    rotvec = axis * angle[:, None]
    return Rotation.from_rotvec(rotvec)


def phase_closed_for_rows(rows, offsets=None, actions=None):
    """Can's specified phase: previous executed gripper action is positive."""
    if TASK != "can":
        return None
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    if offsets is None:
        offsets = array(graph_dir(0), "offsets")
    if actions is None:
        actions = array(graph_dir(0), "actions")
    phase = np.zeros(len(rows), dtype=bool)
    demo = np.searchsorted(offsets, rows, side="right") - 1
    valid = rows > np.asarray(offsets)[demo]
    phase[valid] = np.asarray(actions)[rows[valid] - 1, 6] > 0
    return phase


def trajectory_states(obs):
    previous = np.concatenate((obs[:1], obs[:-1]), axis=0)
    return state(obs, previous)


def goal(current, target, phase_closed=None):
    """Return world OSC displacement, rotation vector, and target gripper qpos."""
    current = np.atleast_2d(current)
    target = np.atleast_2d(target)
    ee = rot(current[:, 3:7])
    nut = can_tilt(current[:, 19:23]) if TASK == "can" else rot(current[:, 19:23])
    target_ee = rot(target[:, 3:7])
    target_nut = can_tilt(target[:, 19:23]) if TASK == "can" else rot(target[:, 19:23])
    closed_transfer = target_nut * nut.inv()
    open_transfer = closed_transfer.inv()
    if TASK == "can":
        if phase_closed is None:
            raise ValueError("Can goal requires the previous-action phase mask")
        closed = np.asarray(phase_closed, dtype=bool).reshape(-1)
        if len(closed) == 1 and len(current) != 1:
            closed = np.repeat(closed, len(current))
        if len(closed) != len(current):
            raise ValueError(f"Can phase count {len(closed)} != goal batch {len(current)}")
        open_mask = ~closed
    else:
        open_mask = current[:, 7] >= 0.02
    position = target[:, 16:19] + closed_transfer.apply(current[:, :3] - current[:, 16:19])
    open_position = current[:, 16:19] + open_transfer.apply(target[:, :3] - target[:, 16:19])
    position[open_mask] = open_position[open_mask]
    angle = closed_transfer.as_rotvec()
    angle[open_mask] = (open_transfer * target_ee * ee.inv()).as_rotvec()[open_mask]
    return np.column_stack((position - current[:, :3], angle, target[:, 7:9]))


def obs_from_h5(demo):
    return np.concatenate([demo[f"obs/{key}"][:] for key in OBS_KEYS], axis=1)


def offline_data():
    directory = graph_dir(0)
    directory.mkdir(parents=True, exist_ok=True)
    split = read_json(SPLIT)
    with h5py.File(iq.DATA, "r") as h5:
        demos = sorted(h5["data"], key=lambda name: int(name[5:]))
        lengths = [len(h5[f"data/{name}/actions"]) for name in demos]
        offsets = np.r_[0, np.cumsum(lengths)]
        raw = np.lib.format.open_memmap(directory / "states.npy", mode="w+", dtype="float64",
                                        shape=(int(offsets[-1]), 37))
        actions = np.lib.format.open_memmap(directory / "actions.npy", mode="w+", dtype="float32",
                                            shape=(len(raw), 7))
        rewards = np.empty(len(raw), dtype=np.float32)
        a_error = 0.0
        env = oc._make_light_env() if TASK == "can" else None
        first_row_checks = {}
        try:
            for name, lo, hi in zip(demos, offsets[:-1], offsets[1:]):
                demo = h5[f"data/{name}"]
                obs = obs_from_h5(demo)
                if env is not None:
                    env.reset(options={"seed": 0})
                    corrected = np.asarray(oc._reset_saved_state(env, demo["states"][0], 0), dtype=np.float64)
                    first_row_checks[name] = float(np.max(np.abs(obs[0, 9:16] - corrected[9:16])))
                    obs[0, 9:16] = corrected[9:16]
                raw[lo:hi] = trajectory_states(obs)
                actions[lo:hi] = demo["actions"][:]
                rewards[lo:hi] = demo["rewards"][:].reshape(-1)
                for t, observation in enumerate(obs):
                    row = state(observation, obs[t-1] if t else None)
                    a_error = max(a_error, float(np.max(np.abs(row - raw[lo+t]))))
        finally:
            if env is not None:
                env.close()
        skills = _skill_by_demo(h5, demos)
    raw.flush()
    actions.flush()
    goals = make_dqc_absorbing_goal_arrays(rewards, offsets)["goal_state_rows"]
    save(directory / "offsets.npy", offsets)
    save(directory / "goals.npy", goals)
    save(directory / "success.npy", np.ones(len(demos), dtype=bool))
    save(directory / "skill.npy", skills)
    save(directory / "val_demo.npy", np.isin(demos, split["validation_demos"]))
    write_json(directory / "demos.json", {"names": demos})
    if first_row_checks:
        write_json(OUT / "first_row_correction.json", {
            "corrected_rows": len(first_row_checks),
            "stored_vs_env_max_abs_p50_p90_max": np.percentile(list(first_row_checks.values()), [50, 90]).tolist()
                + [float(max(first_row_checks.values()))],
            "per_demo_max_abs": first_row_checks})
    if a_error > 1e-6:
        raise RuntimeError(f"state path difference {a_error}; align the two paths before proceeding")
    return a_error


def augmented_data(round_id):
    offline, directory = graph_dir(0), graph_dir(round_id)
    directory.mkdir(parents=True, exist_ok=True)
    offline_demo_count = len(array(offline, "offsets")) - 1
    collection_layout = os.environ.get("V21GF_COLLECTION_LAYOUT", "legacy")
    if collection_layout == "can3":
        sources = [path for r in range(1, round_id + 1)
                   for path in sorted((OUT / "collect" / f"round_{r}" / "trajectories").glob("*.npz"))]
    else:
        sources = [path for r in range(1, round_id + 1)
                   for path in sorted((OUT / f"r{r}/collect/trajectories").glob("*.npz"))]
    if len(sources) != 50 * round_id:
        raise RuntimeError(f"expected {50 * round_id} collected episodes, got {len(sources)}")
    goals = array(offline, "goals").tolist()
    offsets = array(offline, "offsets").tolist()
    success = array(offline, "success").tolist()
    for path in sources:
        with np.load(path, allow_pickle=False) as episode:
            length = int(episode["length"])
            reached = bool(episode["success"])
        goals.append(offsets[-1] + length if reached else -1)
        offsets.append(offsets[-1] + length + 1)
        success.append(reached)
    for name, width, dtype in (("states", 37, "float64"), ("actions", 7, "float32")):
        mmap = np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+", dtype=dtype,
                                         shape=(offsets[-1], width))
        mmap[:ROWS] = array(offline, name)
        for path, lo, hi in zip(sources, offsets[offline_demo_count:-1],
                                 offsets[offline_demo_count+1:]):
            with np.load(path, allow_pickle=False) as episode:
                if name == "states":
                    mmap[lo:hi] = trajectory_states(episode["observations"])
                else:
                    mmap[lo:hi-1] = episode["executed_actions"]
                    mmap[hi-1] = 0  # terminal observation, never used as a supervised action
        mmap.flush()
    save(directory / "offsets.npy", offsets)
    save(directory / "goals.npy", goals)
    save(directory / "success.npy", success)
    save(directory / "skill.npy", np.r_[array(offline, "skill"), np.zeros(len(sources), dtype=np.int8)])
    save(directory / "val_demo.npy", np.r_[array(offline, "val_demo"), np.zeros(len(sources), dtype=bool)])


def pair_rows(offsets):
    return np.concatenate([np.arange(lo, hi - 5) for lo, hi in zip(offsets[:-1], offsets[1:])])


def scale(values):
    std = np.std(values, axis=0)
    return np.mean(values, axis=0), np.where(std < 1e-8, 1.0, std)


class ScopeWatch:
    """Pair builder progress interface. Memory policing is in the scope watchdog."""

    def set_counts(self, **_counts):
        pass

    def check(self):
        pass


def component_state(obs, world_order, eef_order):
    original = old._component_state(TASK, obs[:23], world_order, eef_order)
    return np.r_[original, obs[23:29], obs[29] - obs[30], obs[31:37]]


def distance_one(x, i, j, component):
    if component == 1:
        return old.quaternion_angle(x[i, 3:7], x[j, 3:7])
    if component == 4:
        if TASK == "can":
            z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            qi = old._rotation(x[i, 11:15], "xyzw")
            qj = old._rotation(x[j, 11:15], "xyzw")
            zi = old.rotate_vector_xyzw(qi, np.broadcast_to(z, (len(i), 3)))
            zj = old.rotate_vector_xyzw(qj, np.broadcast_to(z, (len(i), 3)))
            return np.arccos(np.clip(np.sum(zi * zj, axis=1), -1.0, 1.0))
        return old.quaternion_angle(x[i, 11:15], x[j, 11:15])
    if component in (2, 8):
        col = 7 if component == 2 else 24
        return np.abs(x[i, col] - x[j, col])
    start = {0: 0, 3: 8, 5: 15, 6: 18, 7: 21, 9: 25, 10: 28}[component]
    return np.linalg.norm(x[i, start:start+3] - x[j, start:start+3], axis=1)


def graph_build(round_id):
    started = time.perf_counter()
    directory = graph_dir(round_id)
    states = array(directory, "states")
    offsets = array(directory, "offsets")
    dataset = SimpleNamespace(observations=states, demo_offsets=offsets, demo_skill=array(directory, "skill"))
    obj_name = "can" if TASK == "can" else "nut"
    spec = {"names": old.COMPONENTS + ("ee_linear", "ee_angular", "gripper_speed", f"{obj_name}_linear", f"{obj_name}_angular"),
            "eps": np.r_[old.EPS, .0006, np.deg2rad(.6), .0004, .0006, np.deg2rad(.6)],
            "state_fn": component_state, "state_dim": 31, "feature_obs_dim": 23,
            "feature_fn": lambda obs, lo, row: old._canonical_full_window(obs[:, :23], lo, row),
            "distance_fn": lambda x, i, j: np.column_stack([distance_one(x, i, j, c) for c in range(11)]),
            "distance_one_fn": distance_one, "fail_order": old.FAIL_ORDER + tuple(range(6, 11))}
    watch = ScopeWatch()
    graph = old._node_graph(TASK, dataset, states, "xyzw", "xyzw", directory, watch, spec)
    edges = old._scan_edges(TASK, graph, directory, watch, spec, include_gsr_diagnostic=False,
                            include_motion_stats=False)
    success, goals = array(directory, "success"), array(directory, "goals")
    node_cost, _ = old._graph_costs(graph, edges["component_edges"], goals, offsets, 5, "local",
                                    success_by_demo=success)
    c0, costs = old._row_costs(node_cost, graph, goals, offsets, len(states), success_by_demo=success)
    for name, values in (("cost_steps_v", costs), ("own_cost_steps", c0), ("node_cost", node_cost)):
        save(directory / f"{name}.npy", values)
    scan = edges["pair_scan"]
    result = {"wall_seconds": time.perf_counter() - started, "nodes": len(node_cost),
              "rows": len(states), "bridge_same": scan["accepted_same_demo_nonadjacent"],
              "bridge_cross": scan["accepted_cross_demo"], "temporal": len(node_cost) - len(success),
              "finite_node_rate": float(np.isfinite(node_cost).mean()),
              "shortened_node_rate": float(np.mean(node_cost < c0[graph["node_rows"]])),
              "nonfinite_rows": int(np.count_nonzero(~np.isfinite(costs))),
              "online_steps": len(states) - ROWS - 50 * round_id}
    if not round_id:
        result["absolute_cost_difference_p50_p90"] = np.percentile(
            np.abs(costs - load(iq.GRAPH / "cost_steps.npy")), [50, 90]).tolist()
    write_json(directory / "summary.json", result)
    return result


def cross_demo_distances(tree, states, demo_ids, rows, rank):
    output = np.empty(len(rows))
    for start in range(0, len(rows), 256):
        pending = np.arange(start, min(start + 256, len(rows)))
        k = 2 * rank
        while len(pending):
            d, indices = tree.query(states[rows[pending]], k=k, workers=4)
            eligible = demo_ids[indices] != demo_ids[rows[pending], None]
            hits = eligible.cumsum(axis=1) == rank
            found = hits.any(axis=1)
            output[pending[found]] = d[found, hits[found].argmax(axis=1)]
            pending = pending[~found]
            k = min(len(states), k * 2)
    return output


def normalized_data(round_id):
    directory = graph_dir(round_id)
    stats = read_json(OUT / "constants.json")
    raw = array(directory, "states")
    result = np.lib.format.open_memmap(directory / "normalized.npy", mode="w+", dtype="float64", shape=raw.shape)
    for start in range(0, len(raw), 4096):
        result[start:start+4096] = (raw[start:start+4096] - stats["mu_s"]) / stats["sigma_s"]
    result.flush()


def constants():
    directory = graph_dir(0)
    raw, offsets = array(directory, "states"), array(directory, "offsets")
    pairs = pair_rows(offsets)
    current, target = raw[pairs], raw[pairs+5]
    phase = phase_closed_for_rows(pairs, offsets, array(directory, "actions"))
    z = goal(current, target, phase_closed=phase)
    mu_z, sigma_z = scale(z)
    mu_s, sigma_s = scale(raw)
    normalized = (raw - mu_s) / sigma_s
    ids = np.repeat(np.arange(len(offsets)-1), np.diff(offsets))
    sample = np.random.default_rng(0).choice(len(raw), size=5000, replace=False)
    tree = cKDTree(normalized)
    tau = cross_demo_distances(tree, normalized, ids, sample, 16)
    near = cross_demo_distances(tree, normalized, ids, np.arange(len(raw)), 1)
    save(OUT / "tau_sample_rows.npy", sample)
    save(OUT / "tau_cross16.npy", tau)
    save(OUT / "perturbation_nearest.npy", near)
    ds = np.linalg.norm(normalized[pairs+5] - normalized[pairs], axis=1)
    dz = np.linalg.norm((z - goal(current, current, phase_closed=phase)) / sigma_z, axis=1)
    with np.errstate(divide="ignore"):
        value = {"mu_s": mu_s.tolist(), "sigma_s": sigma_s.tolist(),
                 "mu_z": mu_z.tolist(), "sigma_z": sigma_z.tolist(),
                 "tau_s": float(np.percentile(tau, 90)),
                 "kappa": float(np.median(5 / ds)), "kappa_z": float(np.median(5 / dz)),
                 "sigma_p": float(np.median(near) / np.sqrt(37)),
                 "zero_displacements_s": int(np.count_nonzero(ds == 0)),
                 "zero_displacements_z": int(np.count_nonzero(dz == 0))}
    write_json(OUT / "constants.json", value)
    normalized_data(0)
    return value


def reset_check():
    directory = graph_dir(0)
    raw, offsets = array(directory, "states"), array(directory, "offsets")
    env = oc._make_light_env()
    results = {}
    try:
        with h5py.File(iq.DATA, "r") as source:
            for name, lo, hi in zip(read_json(directory / "demos.json")["names"][:3], offsets[:3], offsets[1:4]):
                demo = source[f"data/{name}"]
                env.reset(options={"seed": 0})
                obs = np.asarray([oc._reset_saved_state(env, sim, t)
                                  for t, sim in enumerate(demo["states"][:min(50, hi-lo)])])
                results[name] = np.max(np.abs(trajectory_states(obs) - raw[lo:lo+len(obs)]), axis=0).tolist()
    finally:
        env.close()
    return results


def goal_check():
    directory = graph_dir(0)
    raw = array(directory, "states")
    rows = pair_rows(array(directory, "offsets"))
    current, target = raw[rows], raw[rows+5]
    phase = phase_closed_for_rows(rows, array(directory, "offsets"), array(directory, "actions"))
    z = goal(current, target, phase_closed=phase)
    dp = np.linalg.norm(z[:, :3] - (target[:, :3] - current[:, :3]), axis=1)
    direct_r = rot(target[:, 3:7]) * rot(current[:, 3:7]).inv()
    dr = (Rotation.from_rotvec(z[:, 3:6]) * direct_r.inv()).magnitude()
    is_open = ~phase if TASK == "can" else current[:, 7] >= 0.02
    return {name: {"count": int(mask.sum()), "position_m": np.percentile(dp[mask], [50, 90]).tolist(),
                   "rotation_rad": np.percentile(dr[mask], [50, 90]).tolist()}
            for name, mask in (("open", is_open), ("closed", ~is_open))}


class Neighborhood:
    def __init__(self, round_id):
        self.directory = graph_dir(round_id)
        self.raw = array(self.directory, "states")
        self.norm = array(self.directory, "normalized")
        self.cost = array(self.directory, "cost_steps_v")
        self.stats = {k: np.asarray(v) if isinstance(v, list) else v
                      for k, v in read_json(OUT / "constants.json").items()}
        self.sources = pair_rows(array(self.directory, "offsets"))
        self.tree = cKDTree(self.norm[self.sources])

    def candidates(self, inputs, *, bounded=False):
        limit = np.nextafter(self.stats["tau_s"], np.inf) if bounded else np.inf
        d, idx = self.tree.query(inputs, k=K, distance_upper_bound=limit, workers=4 if bounded else 1)
        valid_idx = idx < len(self.sources)
        rows = self.sources[np.minimum(idx, len(self.sources) - 1)]
        energy = 5 + self.cost[rows+5] + self.stats["kappa"] * d
        valid = valid_idx & (d <= self.stats["tau_s"]) & np.isfinite(energy)
        return rows, d, energy, valid

    def normalized_goals(self, state_rows, target_rows, phase_closed=None):
        return (goal(state_rows, self.raw[target_rows], phase_closed=phase_closed)
                - self.stats["mu_z"]) / self.stats["sigma_z"]


def relabel(round_id):
    neighborhood = Neighborhood(round_id)
    directory = graph_dir(round_id).parent / "labels"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    raw, norm, stats = neighborhood.raw, neighborhood.norm, neighborhood.stats
    hi = len(raw) * 3
    outputs = {}
    for key, dtype, shape in (("states", "float32", (hi,37)), ("indices", "int32", (hi,K)),
                              ("weights", "float32", (hi,K)), ("goals", "float32", (hi,K,8))):
        outputs[key] = np.lib.format.open_memmap(directory / f"{key}.npy", mode="w+", dtype=dtype, shape=shape)
    begin = 0
    count = [0, 0, 0]
    path_error = 0.0
    for kind in range(3):
        for start in range(0, len(raw), 512):
            sx = norm[start:start+512]
            if kind:
                sx = sx + rng.normal(0, stats["sigma_p"], size=sx.shape)
            rows, _, e, valid = neighborhood.candidates(sx, bounded=True)
            keep = valid.any(axis=1)
            if not keep.any():
                continue
            sx, rows, e, valid = sx[keep], rows[keep], e[keep], valid[keep]
            energy = np.where(valid, e, np.inf)
            w = np.exp(energy.min(axis=1, keepdims=True) - energy)
            w /= w.sum(axis=1, keepdims=True)
            targets = np.zeros((*valid.shape, 8), dtype=np.float64)
            current = (sx * stats["sigma_s"] + stats["mu_s"])[np.nonzero(valid)[0]]
            source_rows = start + np.arange(len(norm[start:start+512]), dtype=np.int64)
            source_phase = phase_closed_for_rows(source_rows, array(graph_dir(round_id), "offsets"),
                                                   array(graph_dir(round_id), "actions"))
            current_phase = source_phase[keep][np.nonzero(valid)[0]] if source_phase is not None else None
            targets[valid] = neighborhood.normalized_goals(current, rows[valid] + 5,
                                                            phase_closed=current_phase)
            # The evaluator builds goals in raw coordinates and normalizes once.
            actual_raw_goals = goal(current, raw[rows[valid] + 5], phase_closed=current_phase)
            evaluation = (actual_raw_goals - stats["mu_z"]) / stats["sigma_z"]
            path_error = max(path_error, float(np.max(np.abs(evaluation - targets[valid].astype(np.float32)))))
            end = begin + len(sx)
            outputs["states"][begin:end] = sx
            outputs["indices"][begin:end] = np.where(valid, rows, -1)
            outputs["weights"][begin:end] = w
            outputs["goals"][begin:end] = targets
            begin = end
            count[kind] += len(sx)
    for mm in outputs.values():
        mm.flush()
    write_json(directory / "summary.json", {"rows": begin, "counts": count, "goal_path_max": path_error})
    return {"rows": begin, "counts": count, "goal_path_max": path_error}
