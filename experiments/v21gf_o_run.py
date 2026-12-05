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
        energy = 5.0 + self.cost[rows + 5] + float(self.stats["kappa"]) * distances
        return rows, distances, energy, (distances <= float(self.stats["tau_s"])) & np.isfinite(energy)

    def normalized_goals(self, state_rows, target_rows, phase_closed=None):
        return (data.goal(state_rows, self.raw[target_rows], phase_closed=phase_closed)
                - self.stats["mu_z"]) / self.stats["sigma_z"]


def choose(neighborhood, inverse, flow, mode, obs, previous, stats, seed, decision, frame,
           previous_action=None):
    raw = data.state(obs, previous)
    norm = (raw - stats["mu_s"]) / stats["sigma_s"]
    rows, dist, energy, eligible = neighborhood.candidates(norm)
    phase_closed = None
    if data.TASK == "can":
        phase_closed = np.asarray([previous_action is not None and float(previous_action[6]) > 0.0])
    if mode == "1":
        target = flow(norm, seed, decision)[0]
    elif eligible.any():
        positions = np.flatnonzero(eligible)
        chosen = positions[np.lexsort((rows[positions], dist[positions], energy[positions]))[0]]
        target = neighborhood.normalized_goals(raw, [rows[chosen] + 5], phase_closed=phase_closed)[0]
    else:
        scores = float(stats["kappa"]) * dist + neighborhood.cost[rows]
        chosen = np.lexsort((rows, dist, scores))[0]
        target = neighborhood.normalized_goals(raw, [rows[chosen]], phase_closed=phase_closed)[0]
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

    written = 0
    counts = []
    goal_path_max = 0.0
    for variant in range(3):
        rng = np.random.default_rng(0)
        if variant == 2:
            # Match the offline second perturbation for rows present in every round.
            rng.normal(0, stats["sigma_p"], size=(data.ROWS, 23))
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
            energy = 5 + neighborhood.cost[rows+5] + float(stats["kappa"]) * distances
            valid = (distances <= float(stats["tau_s"])) & np.isfinite(energy)
            keep = valid.any(axis=1)
            sx, rows, energy, valid = sx[keep], rows[keep], energy[keep], valid[keep]
            if not len(sx):
                continue
            energy = np.where(valid, energy, np.inf)
            weights = np.exp(energy.min(axis=1, keepdims=True) - energy)
            weights /= weights.sum(axis=1, keepdims=True)
            goals = np.zeros((*valid.shape, 8), dtype=np.float32)
            state = (sx * stats["sigma_s"] + stats["mu_s"])[np.nonzero(valid)[0]]
            source_rows = begin + np.arange(len(norm[begin:begin+256]), dtype=np.int64)
            source_phase = data.phase_closed_for_rows(source_rows, data.array(neighborhood.directory, "offsets"),
                                                       data.array(neighborhood.directory, "actions"))
            phase_for_goals = (source_phase[keep][np.nonzero(valid)[0]]
                               if source_phase is not None else None)
            raw_goals = neighborhood.normalized_goals(state, rows[valid] + 5,
                                                       phase_closed=phase_for_goals)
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


def augment_graph(round_id, component_spec=None, online_radius_cap=None, *, task_spec=None):
    """Extend the graph using the study's task geometry and storage layout."""
    if task_spec is not None:
        from v21gf_transport_graph import augment
        return augment(round_id, task_spec, component_spec, online_radius_cap)

    from types import SimpleNamespace
    from experiments import v21b_local_rate_graph as old
    import time

    started = time.perf_counter()
    data.augmented_data(round_id)
    directory = data.graph_dir(round_id)
    states = data.array(directory, "states")
    offsets = data.array(directory, "offsets")
    previous = data.graph_dir(round_id-1)
    previous_rows = data.load(iq.GRAPH / "node_rows.npy") if round_id == 1 else data.array(previous, "node_rows")
    offline_radii = data.load(iq.GRAPH / "local_radii.npy")
    previous_edges = data.load(iq.GRAPH / "component_edges_upper.npy") if round_id == 1 else data.array(previous, "component_edges_upper")
    previous_cost = data.load(iq.GRAPH / "cost_steps.npy")[previous_rows] if round_id == 1 else data.array(previous, "node_cost")
    dataset = SimpleNamespace(observations=states, demo_offsets=offsets, demo_skill=data.array(directory, "skill"))
    graph = old._node_graph(data.TASK, dataset, states, "xyzw", "xyzw", directory,
                            data.ScopeWatch(), component_spec)
    if not np.array_equal(graph["node_rows"][:len(previous_rows)], previous_rows):
        raise RuntimeError("graph node ordering changed across rounds")
    # Offline radii and edges remain fixed; if a task adds graph-only motion
    # components, retain their freshly computed radii while restoring every
    # frozen offline component.
    graph["radii"][:len(offline_radii), :offline_radii.shape[1]] = offline_radii
    radius_cap_result = None
    if online_radius_cap is not None:
        cap = np.asarray(online_radius_cap, dtype=np.float64).reshape(-1)
        online_radii = np.asarray(graph["radii"][len(offline_radii):], dtype=np.float64)
        if cap.shape != (online_radii.shape[1],):
            raise ValueError(f"online radius cap shape {cap.shape} != {(online_radii.shape[1],)}")
        if np.any(~np.isfinite(cap)) or np.any(cap <= 0.0):
            raise ValueError("online radius cap must be finite and positive")
        before = online_radii.copy()
        # Store a representable float32 radius strictly no larger than the
        # float64 cap, including when the cap lies between float32 values.
        cap32 = np.nextafter(cap.astype(np.float32), np.float32(-np.inf)).astype(np.float64)
        graph["radii"][len(offline_radii):] = np.minimum(before, cap32[None, :]).astype(graph["radii"].dtype)
        after = np.asarray(graph["radii"][len(offline_radii):], dtype=np.float64)
        radius_cap_result = {
            "cap": cap.tolist(),
            "online_nodes": int(len(after)),
            "capped_fraction_by_component": np.mean(before > cap[None, :], axis=0).tolist(),
            "pre_cap_online_p50": np.percentile(before, 50, axis=0).tolist(),
            "post_cap_online_p50": np.percentile(after, 50, axis=0).tolist(),
            "cap_violations": int(np.count_nonzero(after > cap[None, :])),
        }
    np.save(directory / "local_radii.npy", graph["radii"].astype(np.float32), allow_pickle=False)
    scan = old._scan_edges(data.TASK, graph, directory, data.ScopeWatch(), component_spec, include_gsr_diagnostic=False,
                           include_motion_stats=False)
    fresh = np.asarray(scan["component_edges"])
    # Keep all existing edges; add accepted bridges with at least one new endpoint.
    new = fresh[(fresh[:, 0] >= len(previous_rows)) | (fresh[:, 1] >= len(previous_rows))]
    edges = np.unique(np.concatenate((np.asarray(previous_edges), new)), axis=0)
    data.save(directory / "component_edges_upper.npy", edges, np.int32)
    success = data.array(directory, "success")
    goals = data.array(directory, "goals")
    costs, _ = old._graph_costs(graph, edges, goals, offsets, 5, "local", success_by_demo=success)
    _, row_cost = old._row_costs(costs, graph, goals, offsets, len(states), success_by_demo=success)
    data.save(directory / "node_cost.npy", costs)
    data.save(directory / "cost_steps_v.npy", row_cost)
    data.normalized_data(round_id)
    same = graph["node_demo"][edges[:, 0]] == graph["node_demo"][edges[:, 1]]
    result = {"nodes": len(costs), "bridge_same": int(same.sum()), "bridge_cross": int((~same).sum()),
              "temporal": len(costs)-len(success), "finite_node_rate": float(np.isfinite(costs).mean()),
              "monotonic_violations": int(np.count_nonzero(costs[:len(previous_cost)] > previous_cost)),
              "online_steps": len(states)-data.ROWS-50*round_id,
              "wall_seconds": time.perf_counter()-started}
    if radius_cap_result is not None:
        result["online_radius_cap"] = radius_cap_result
    data.write_json(directory / "summary.json", result)
    return result


def augment(round_id):
    from experiments import v21b_local_rate_graph as old
    spec = {"names": old.COMPONENTS + ("ee_linear", "ee_angular", "gripper_speed", "can_linear", "can_angular"),
            "eps": np.r_[old.EPS, .0006, np.deg2rad(.6), .0004, .0006, np.deg2rad(.6)],
            "state_fn": data.component_state, "state_dim": 31, "feature_obs_dim": 23,
            "feature_fn": lambda obs, lo, row: old._canonical_full_window(obs[:, :23], lo, row),
            "distance_fn": lambda x, i, j: np.column_stack([data.distance_one(x, i, j, c) for c in range(11)]),
            "distance_one_fn": data.distance_one, "fail_order": old.FAIL_ORDER + tuple(range(6, 11))}
    return augment_graph(round_id, spec)


def train_inverse(round_id):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    import v21gf_learning as learning

    started = time.perf_counter()
    learning.inverse_arrays(round_id)
    folder = data.graph_dir(round_id).parent / "inverse"
    x, y, vx, vy = [data.array(folder, k) for k in ("train_x", "train_y", "val_x", "val_y")]
    graph = data.graph_dir(round_id)
    offsets = data.array(graph, "offsets")
    val_mask = np.repeat(data.array(graph, "val_demo"), np.diff(offsets))
    all_rows = data.pair_rows(offsets)
    training_rows = all_rows[~val_mask[all_rows]]
    mask = np.ones((len(training_rows), 35), dtype=np.float32)
    mask[training_rows >= data.ROWS, 6::7] = 0
    model = iq._model_factory()
    optimizer = optax.adamw(1e-3, weight_decay=1e-4)

    @jax.jit
    def update(params, state, xb, yb, mb):
        def objective(p):
            error = (model.apply({"params": p}, xb) - yb)**2
            return jnp.sum(error * mb) / jnp.sum(mb)
        loss, grad = jax.value_and_grad(objective)(params)
        delta, state = optimizer.update(grad, state, params)
        return optax.apply_updates(params, delta), state, loss

    @jax.jit
    def val_loss(params):
        return jnp.mean((model.apply({"params": params}, jnp.asarray(vx)) - jnp.asarray(vy))**2)

    records = []
    for seed in range(5):
        params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, 45), dtype=jnp.float32))["params"]
        params = serial.from_bytes(params, learning.inverse_path(round_id-1, seed).read_bytes())
        opt_state = optimizer.init(params)
        rng = np.random.default_rng(seed)
        best, misses, best_params, best_step = np.inf, 0, params, 0
        for step in range(1, 10001):
            picks = rng.integers(0, len(x), 1024)
            params, opt_state, loss = update(params, opt_state, x[picks], y[picks], mask[picks])
            if step % 1000 == 0:
                value = float(val_loss(params))
                if value < best:
                    best, misses, best_params, best_step = value, 0, params, step
                else:
                    misses += 1
                print(f"inverse round={round_id} seed={seed} step={step} val={value}", flush=True)
                if misses == 5:
                    break
        digest = learning.save_params(learning.inverse_path(round_id, seed), best_params)
        records.append({"seed": seed, "best_step": best_step, "steps": step, "val_mse": best, "sha256": digest})
    predicted = learning.inverse_predictor(round_id)(vx)
    return {"models": records, "steps": sum(r["steps"] for r in records),
            "training_rows": len(x), "online_masked_rows": int(np.count_nonzero(training_rows >= data.ROWS)),
            "validation_rows": len(vx), "val_error": iq._action_error(predicted, vy),
            "seconds": time.perf_counter()-started}


def compare_weights(round_id):
    """Align identical stored training states and compare weights by source-row identity."""
    old_dir = data.graph_dir(round_id-1).parent / "labels"
    new_dir = data.graph_dir(round_id).parent / "labels"
    old_count = data.read_json(old_dir / "summary.json")["rows"]
    new_count = data.read_json(new_dir / "summary.json")["rows"]
    old_states = np.asarray(data.array(old_dir, "states")[:old_count])
    new_states = np.asarray(data.array(new_dir, "states")[:new_count])
    width = old_states.dtype.itemsize * old_states.shape[1]
    old_keys = np.ascontiguousarray(old_states).view(f"V{width}").reshape(-1)
    new_keys = np.ascontiguousarray(new_states).view(f"V{width}").reshape(-1)
    _, old_ids, new_ids = np.intersect1d(old_keys, new_keys, assume_unique=False, return_indices=True)
    old_indices = data.array(old_dir, "indices")[old_ids]
    new_indices = data.array(new_dir, "indices")[new_ids]
    old_weights = data.array(old_dir, "weights")[old_ids].astype(np.float64)
    new_weights = data.array(new_dir, "weights")[new_ids].astype(np.float64)
    old_top = old_indices[np.arange(len(old_ids)), np.argmax(old_weights, axis=1)]
    new_top = new_indices[np.arange(len(new_ids)), np.argmax(new_weights, axis=1)]
    total_variation = 0.0
    for start in range(0, len(old_ids), 4096):
        end = start + 4096
        oi, ni = old_indices[start:end], new_indices[start:end]
        ow, nw = old_weights[start:end], new_weights[start:end]
        # Probability mass on common rows plus each side's unmatched mass.
        matches = (oi[:, :, None] == ni[:, None, :]) & (oi[:, :, None] >= 0)
        common = np.minimum(ow[:, :, None], nw[:, None, :]) * matches
        total_variation += float(np.sum(1.0 - common.sum(axis=(1, 2))))
    return {"common_unique_states": len(old_ids), "old_states": old_count, "new_states": new_count,
            "top_changed_fraction": float(np.mean(old_top != new_top)) if len(old_ids) else None,
            "mean_total_variation": total_variation / len(old_ids) if len(old_ids) else None}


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
    elif args.stage == "report":
        from v21gf_o_report import report
        report()
        return
    elif args.stage == "eval_0_planner":
        result = online.evaluate(0, "planner", None, OUT / "offline" / args.stage)
    elif args.stage == "label_0":
        result = relabel(0)
    elif args.stage == "flow_0":
        result = learning.train_flow(0)
    elif args.stage.startswith("eval_0_1_"):
        step = int(args.stage.rsplit("_", 1)[1])
        result = online.evaluate(0, "1", step, OUT / "offline" / args.stage)
    elif args.stage.startswith("collect_"):
        round_id = int(args.stage.rsplit("_", 1)[1])
        previous = round_id-1
        result = online.evaluate(previous, "1", 100000+previous*20000, OUT / f"r{round_id}/collect", collect=True)
    elif args.stage.startswith("graph_"):
        result = augment(int(args.stage.rsplit("_", 1)[1]))
    elif args.stage.startswith("label_"):
        result = relabel(int(args.stage.rsplit("_", 1)[1]))
    elif args.stage.startswith("flow_"):
        result = learning.train_flow(int(args.stage.rsplit("_", 1)[1]))
    elif args.stage.startswith("inverse_"):
        result = train_inverse(int(args.stage.rsplit("_", 1)[1]))
    elif args.stage.startswith("compare_"):
        result = compare_weights(int(args.stage.rsplit("_", 1)[1]))
    elif args.stage.startswith("eval_"):
        parts = args.stage.split("_")
        round_id = int(parts[1])
        mode = parts[2]
        step = 100000 + round_id*20000 if mode == "1" else None
        result = online.evaluate(round_id, mode, step, OUT / f"r{round_id}" / args.stage)
    else:
        raise ValueError(args.stage)
    result["stage_seconds"] = time.perf_counter() - started
    data.stage_result(args.stage, **result)
    data.OUT = original_out


if __name__ == "__main__":
    main()
