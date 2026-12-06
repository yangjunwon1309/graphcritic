"""Transport memmaps, frozen normalization, and cross-episode calibration."""
import h5py
import numpy as np

from graphcritic.envs.robomimic import make_dqc_absorbing_goal_arrays, TRANSPORT_OBS_KEYS
from v21gf_phase import phase_sequence
from v21gf_task import CAN as CAN_SPEC, SQUARE as SQUARE_SPEC, TRANSPORT, goal, raw_state, velocity
from v21gf_transport import CAN, OFFLINE_ROWS, OUT, SOURCE, SQUARE, load, write

SITE_KEYS = tuple(k + "_site" if k.endswith("eef_quat") else k for k in TRANSPORT_OBS_KEYS)
GROUPS = ("better", "okay", "worse", "worse_okay", "worse_better", "okay_better", "online")
STATE_DIM, GOAL_DIM, CHUNK_DIM = 119, 16, 70


def graph_dir(round_id):
    return OUT / "graph" if round_id == 0 else OUT / f"round_{round_id}/graph"


def array(folder, name):
    return np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def allocate(folder, name, shape, dtype="float32"):
    folder.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)


def save(folder, name, values):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{name}.npy", values, allow_pickle=False)


def pair_rows(offsets):
    return np.concatenate([np.arange(lo, max(lo, hi - 5)) for lo, hi in zip(offsets[:-1], offsets[1:])])


def trajectory(observations, actions):
    raw = raw_state(TRANSPORT, observations)
    previous = np.concatenate((observations[:1], observations[:-1]))
    u = velocity(TRANSPORT, observations, previous)
    u[0] = 0.0
    closed = np.column_stack([phase_sequence(actions[:, a.gripper_action]) for a in TRANSPORT.arms])
    return raw, u, closed


def state_from_observations(observation, previous, stats):
    state = np.concatenate((raw_state(TRANSPORT, observation), velocity(TRANSPORT, observation, previous)), axis=-1)
    # Follow the saved float32 state coordinate before applying the frozen stats.
    return normalize(state.astype(np.float32), stats, "s")


def normalize(values, stats, key):
    return ((values - stats[f"mu_{key}"]) / stats[f"sigma_{key}"]).astype(np.float32)


def stats_of(values):
    total = np.zeros(values.shape[1])
    squares = np.zeros_like(total)
    for start in range(0, len(values), 8192):
        x = values[start:start+8192].astype(np.float64)
        total += x.sum(axis=0)
        squares += (x * x).sum(axis=0)
    mean = total / len(values)
    std = np.sqrt(np.maximum(squares / len(values) - mean**2, 0.0))
    std[std < 1e-8] = 1
    return mean.tolist(), std.tolist()


def normalize_storage(folder, stats, first=0):
    raw = array(folder, "raw_s")
    for name, key, values in (("normalized", "s", raw), ("neighbor_normalized", "T", raw[:, :85])):
        target = allocate(folder, name, values.shape)
        for start in range(first, len(values), 8192):
            target[start:start+8192] = normalize(values[start:start+8192], stats, key)
        target.flush()


def offline_data():
    folder = graph_dir(0)
    with h5py.File(SOURCE, "r") as file:
        demos = sorted(file["data"], key=lambda s: int(s.removeprefix("demo_")))
        counts = [len(file["data"][d]["actions"]) for d in demos]
        offsets = np.r_[0, np.cumsum(counts)]
        masks = {g: set(file[f"mask/{g}"].asstr()[:]) for g in GROUPS[:-1]}
        groups = np.asarray([next(g for g in range(6) if name in masks[GROUPS[g]]) for name in demos])
        val = np.zeros(len(demos), dtype=bool)
        val[np.random.default_rng(0).permutation(len(demos))[:30]] = True
        states = allocate(folder, "observations", (OFFLINE_ROWS, 59), "float64")
        graph_obs = allocate(folder, "graph_observations", (OFFLINE_ROWS, 59))
        raw_s = allocate(folder, "raw_s", (OFFLINE_ROWS, STATE_DIM))
        actions = allocate(folder, "actions", (OFFLINE_ROWS, 14))
        phase = allocate(folder, "phase", (OFFLINE_ROWS, 2), "bool")
        rewards = np.empty(OFFLINE_ROWS, dtype=np.float32)
        bad = {}
        for d, lo, hi in zip(demos, offsets[:-1], offsets[1:]):
            demo = file["data"][d]
            obs = np.concatenate([demo["obs"][k][:] for k in SITE_KEYS], axis=1).astype(np.float64)
            graph_obs[lo:hi] = np.concatenate([demo["obs"][k][:] for k in TRANSPORT_OBS_KEYS], axis=1)
            act = demo["actions"][:]
            traj, u, ph = trajectory(obs, act)
            raw_state(TRANSPORT, obs, bad_counts=bad)
            states[lo:hi], actions[lo:hi], phase[lo:hi] = obs, act, ph
            raw_s[lo:hi] = np.column_stack((traj, u))
            rewards[lo:hi] = demo["rewards"][:].reshape(-1)
    for item in (states, graph_obs, raw_s, actions, phase):
        item.flush()
    success = np.asarray([np.any(rewards[lo:hi] > 0) for lo, hi in zip(offsets[:-1], offsets[1:])])
    goals = make_dqc_absorbing_goal_arrays(rewards, offsets)["goal_state_rows"]
    for name, values in (("offsets", offsets), ("skill", groups), ("val_demo", val),
                         ("goals", goals), ("success", success)):
        save(folder, name, values)
    write(folder / "demos.json", {"names": demos, "quality_membership": {
        name: [g for g, hits in masks.items() if name in hits] for name in demos}})
    pairs = pair_rows(offsets)
    z = allocate(folder, "raw_z", (len(pairs), GOAL_DIM), "float64")
    references = np.empty((len(pairs), 2), dtype=np.int8)
    distances = np.empty((len(pairs), 2))
    for start in range(0, len(pairs), 4096):
        rows = pairs[start:start+4096]
        sl = slice(start, start + len(rows))
        z[sl], references[sl], distances[sl], _ = goal(
            TRANSPORT, states[rows], states[rows+5], phase[rows], reference_distance=0.10)
    z.flush()
    stats = {}
    for key, values in (("s", raw_s), ("T", raw_s[:, :85]), ("z", z), ("p", states[:, :39])):
        stats[f"mu_{key}"], stats[f"sigma_{key}"] = stats_of(values)
    normalize_storage(folder, stats)
    norm = array(folder, "normalized")
    maximum = 0.0
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        obs = states[lo:hi]
        evaluated = state_from_observations(obs, np.concatenate((obs[:1], obs[:-1])), stats)
        maximum = max(maximum, float(np.max(np.abs(evaluated - norm[lo:hi]))))
    if maximum > 1e-6:
        raise RuntimeError(f"Training/evaluation state difference {maximum}")
    transitions = [np.count_nonzero(phase[lo+1:hi] != phase[lo:hi-1], axis=0)
                   for lo, hi in zip(offsets[:-1], offsets[1:])]
    details = {"normalization_bad": bad, "state_path_max": maximum, "train_demos": int((~val).sum()),
               "val_demos": int(val.sum()), "pairs": len(pairs),
               "phase_transitions_p50_p90_max": [*np.percentile(transitions, [50, 90], axis=0).tolist(),
                                                 np.max(transitions, axis=0).tolist()],
               "reference_fraction": [{o.name: float(np.mean(references[:, a] == i))
                                        for i, o in enumerate(TRANSPORT.objects)} for a in range(2)],
               "reference_distance_p50_p90": np.percentile(distances, [50, 90], axis=0).tolist(),
               "reference_distance_gt_10cm": np.mean(distances > .10, axis=0).tolist()}
    write(OUT / "constants.json", stats)
    write(OUT / "gates/states.json", details)
    return details


def cross_demo(features, demo_ids, selected, rank):
    """Exact full candidate scan on GPU with float64 reranking of 32 candidates."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def top(q, q_demo, keys, key_norm, key_demo):
        d = (q*q).sum(1)[:, None] + key_norm - 2 * jnp.matmul(q, keys.T, precision="highest")
        d = jnp.where(q_demo[:, None] == key_demo, jnp.inf, d)
        return jax.lax.top_k(-d, 32)[1]

    keys = jnp.asarray(features)
    key_demo = jnp.asarray(demo_ids)
    key_norm = (keys*keys).sum(1)
    distances = np.empty(len(selected))
    for start in range(0, len(selected), 128):
        batch = selected[start:start+128]
        q = features[batch]
        ids = np.asarray(top(q, demo_ids[batch], keys, key_norm, key_demo))
        exact = np.linalg.norm(q.astype(np.float64)[:, None] - features[ids].astype(np.float64), axis=2)
        distances[start:start+len(batch)] = np.partition(exact, rank-1, axis=1)[:, rank-1]
    return distances


def calibration():
    folder = graph_dir(0)
    stats = load(OUT / "constants.json")
    offsets = array(folder, "offsets")
    normalized = array(folder, "neighbor_normalized")
    demo = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
    sample = np.random.default_rng(0).choice(len(demo), size=5000, replace=False)
    stats["tau_T"] = float(np.percentile(cross_demo(normalized, demo, sample, 16), 90))
    pairs = pair_rows(offsets)
    displacements = np.concatenate([np.linalg.norm(normalized[r+5].astype(np.float64) -
                                                   normalized[r].astype(np.float64), axis=1)
                                    for r in np.array_split(pairs, 48)])
    stats["kappa_T"] = float(np.median(5. / displacements[displacements > 1e-8]))
    stats["kappa_excluded"] = int((displacements <= 1e-8).sum())
    raw = array(folder, "observations")
    perturb = allocate(folder, "perturb_normalized", (len(raw), 39))
    for lo in range(0, len(raw), 8192):
        perturb[lo:lo+8192] = normalize(raw[lo:lo+8192, :39], stats, "p")
    perturb.flush()
    stats["sigma_p"] = float(np.median(cross_demo(perturb, demo, np.arange(len(demo)), 1)) / np.sqrt(39))
    write(OUT / "constants.json", stats)
    return {k: stats[k] for k in ("tau_T", "kappa_T", "kappa_excluded", "sigma_p")}


def calibration_tr2():
    """Recompute Transport goal/noise statistics without touching reused graph files."""
    import copy

    folder = graph_dir(0)
    stats = copy.deepcopy(load(OUT / "constants.json"))
    old_mu_p = np.asarray(stats["mu_p"], dtype=np.float64)
    old_mu_z = np.asarray(stats["mu_z"], dtype=np.float64)
    old_sigma_z = np.asarray(stats["sigma_z"], dtype=np.float64)
    old_perturb_scale = float(stats.get("sigma_p", np.nan))
    raw = array(folder, "observations")
    mu_p, sigma_p_dim = stats_of(raw[:, :39])
    mu_p = np.asarray(mu_p, dtype=np.float64)
    sigma_p_dim = np.asarray(sigma_p_dim, dtype=np.float64)
    mean_difference = float(np.max(np.abs(mu_p-old_mu_p)))

    perturb_dir = OUT / "calibration"
    standardized = allocate(perturb_dir, "perturb_standardized", (len(raw), 39))
    for lo in range(0, len(raw), 8192):
        hi = min(lo+8192, len(raw))
        standardized[lo:hi] = ((raw[lo:hi, :39]-mu_p)/sigma_p_dim).astype(np.float32)
    standardized.flush()
    offsets = array(folder, "offsets")
    demo = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
    perturb_scale = float(np.median(cross_demo(standardized, demo, np.arange(len(demo)), 1))/np.sqrt(39))

    pairs = pair_rows(offsets)
    z_raw = allocate(perturb_dir, "goal_raw", (len(pairs), GOAL_DIM), "float64")
    mode_world = np.zeros((len(pairs), len(TRANSPORT.arms)), dtype=bool)
    obs = array(folder, "observations")
    phase = array(folder, "phase")
    for lo in range(0, len(pairs), 4096):
        rows = pairs[lo:lo+4096]
        z, _, _, world = goal(TRANSPORT, obs[rows], obs[rows+5], phase[rows], reference_distance=0.10)
        z_raw[lo:lo+len(rows)] = z
        mode_world[lo:lo+len(rows)] = world
    z_raw.flush()
    mu_z, sigma_z = stats_of(z_raw)
    mu_z, sigma_z = np.asarray(mu_z, dtype=np.float64), np.asarray(sigma_z, dtype=np.float64)
    result = {
        "old_mu_p_max_abs_difference": mean_difference,
        "mu_p": mu_p.tolist(), "sigma_p_dim": sigma_p_dim.tolist(),
        "old_perturb_scale": old_perturb_scale, "perturb_scale": perturb_scale,
        "tau_T": float(stats["tau_T"]), "kappa_T": float(stats["kappa_T"]),
        "mu_z_old": old_mu_z.tolist(), "mu_z_new": mu_z.tolist(),
        "mu_z_difference": (mu_z-old_mu_z).tolist(),
        "mu_z_max_abs_difference": float(np.max(np.abs(mu_z-old_mu_z))),
        "sigma_z_old": old_sigma_z.tolist(), "sigma_z_new": sigma_z.tolist(),
        "sigma_z_difference": (sigma_z-old_sigma_z).tolist(),
        "sigma_z_max_abs_difference": float(np.max(np.abs(sigma_z-old_sigma_z))),
        "same_demo_pair_count": int(len(pairs)),
        "data_world_mode_fraction_by_arm": np.mean(mode_world, axis=0).tolist(),
        "data_object_mode_fraction_by_arm": np.mean(~mode_world, axis=0).tolist(),
    }
    stats.update({"mu_p": mu_p.tolist(), "sigma_p_dim": sigma_p_dim.tolist(),
                  "perturb_scale": perturb_scale, "mu_z": mu_z.tolist(), "sigma_z": sigma_z.tolist()})
    stats.pop("sigma_p", None)
    write(OUT / "constants.json", stats)
    write(OUT / "gates/calibration_tr2.json", result)
    if mean_difference > 1e-12:
        raise RuntimeError(f"mu_p differs from v2.1gf-tr by {mean_difference}")
    return result


def regression(include_phase=True):
    import v21gf_data as legacy
    from v21gf_can2_geometry import raw_new
    from v21gf_can4_wb20 import phase_unit_checks

    result = {}
    task_before = legacy.TASK
    try:
        for task, spec, path in (("can", CAN_SPEC, CAN / "v21wb/data/wb_subset.hdf5"),
                                 ("square", SQUARE_SPEC, SQUARE)):
            legacy.TASK = task
            errors = {"velocity": 0., "goal": 0.}
            if task == "can":
                errors["raw"] = 0.
            rows = 0
            with h5py.File(path, "r") as file:
                for demo in file["data"].values():
                    obs = legacy.obs_from_h5(demo)
                    rows += len(obs)
                    previous = np.concatenate((obs[:1], obs[:-1]))
                    v = velocity(spec, obs, previous)
                    ref = legacy.state(obs, previous)[:, 23:]
                    errors["velocity"] = max(errors["velocity"], float(np.max(np.abs(v-ref))))
                    if task == "can":
                        phase = phase_sequence(demo["actions"][:, 6])
                        values = raw_state(spec, obs)[:, np.r_[0:11, 17:23, 11:17]]
                        errors["raw"] = max(errors["raw"], float(np.max(np.abs(values-raw_new(obs)))))
                        legacy_phase = phase[:-5]
                    else:
                        phase = obs[:, 7] < .02
                        legacy_phase = None
                    general = goal(spec, obs[:-5], obs[5:], phase[:-5, None])[0]
                    target = legacy.goal(obs[:-5], obs[5:], phase_closed=legacy_phase)
                    errors["goal"] = max(errors["goal"], float(np.max(np.abs(general-target))))
            result[task] = {"rows": rows, "max_abs": errors}
    finally:
        legacy.TASK = task_before
    if include_phase:
        result["phase_unit"] = phase_unit_checks(OUT)
    write(OUT / "gates/regression.json", result)
    if any(max(result[name]["max_abs"].values()) > 1e-12 for name in ("can", "square")):
        raise RuntimeError(f"Task geometry regression failed: {result}")
    return result


read_json = load
