"""Transport inverse training and graph-energy labels."""
import numpy as np

import v21gf_transport_data as data
from v21gf_task import TRANSPORT, goal, raw_state
from v21gf_transport import OFFLINE_ROWS, OUT, load, table_for, write


def shared_flow():
    import v21gf_learning as learning

    # The shared recipe uses this process-local data adapter. Legacy stages
    # continue to use v21gf_data with their original dimensions and paths.
    learning.data = data
    return learning


def labels_dir(round_id):
    return data.graph_dir(round_id).parent / "labels"


def relabel(round_id):
    from v21gf_candidates import query_candidates
    from v21gf_learning import roundtrip

    table = table_for(round_id)
    folder, dest = data.graph_dir(round_id), labels_dir(round_id)
    stats = load(OUT / "constants.json")
    obs, raw_s, normalized, phases = [data.array(folder, k) for k in
                                      ("observations", "raw_s", "normalized", "phase")]
    capacity = 3 * len(obs)
    states = data.allocate(dest, "states", (capacity, data.STATE_DIM))
    indices = data.allocate(dest, "indices", (capacity, 16), "int32")
    weights = data.allocate(dest, "weights", (capacity, 16))
    goals = data.allocate(dest, "goals", (capacity, 16, data.GOAL_DIM))
    row_ids = data.allocate(dest, "source_ids", (capacity, 2), "int32")
    mu_p, sigma_p_dim = map(np.asarray, (stats["mu_p"], stats["sigma_p_dim"]))
    perturb_scale = float(stats["perturb_scale"])
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    # The offset is frozen so common rows have the same perturbations each round.
    rngs[2].normal(0., perturb_scale, size=(OFFLINE_ROWS, 39))
    written, counts, goal_path_max = 0, [], 0.
    neighbor_rows = data.array(folder, "neighbor_normalized")
    offsets = data.array(folder, "offsets")
    weight_mass = np.zeros(4, dtype=np.float64)
    weight_queries = 0
    self_ge_09 = 0
    perturb_checks = {1: {"nearest": [], "distance_to_original": []},
                      2: {"nearest": [], "distance_to_original": []}}
    noise_sample = []
    raw_noise_sample = []
    for variant, rng in enumerate(rngs):
        previous = written
        for lo in range(0, len(obs), 4096):
            hi = min(lo+4096, len(obs))
            source = np.array(obs[lo:hi])
            if rng is not None:
                p = (source[:, :39] - mu_p) / sigma_p_dim
                noise = rng.normal(0., perturb_scale, size=p.shape)
                p += noise
                source[:, :39] = p * sigma_p_dim + mu_p
                if variant == 1 and lo < 10000:
                    take = min(hi, 10000) - lo
                    noise_sample.append(noise[:take].copy())
                    raw_noise_sample.append((source[:take, :39] - obs[lo:lo+take, :39]).copy())
                raw = raw_state(TRANSPORT, source).astype(np.float32)
                sx = data.normalize(np.column_stack((raw, raw_s[lo:hi, 85:])), stats, "s")
            else:
                raw, sx = raw_s[lo:hi, :85], normalized[lo:hi]
            q = data.normalize(raw, stats, "T")
            candidates = query_candidates(q, table, stats["tau_T"], stats["kappa_T"])
            if rng is not None:
                perturb_checks[variant]["nearest"].append(np.asarray(candidates.nearest_dist, dtype=np.float64))
                perturb_checks[variant]["distance_to_original"].append(
                    np.linalg.norm(q.astype(np.float64) - neighbor_rows[lo:hi].astype(np.float64), axis=1))
            keep = candidates.E_size > 0
            if not np.any(keep):
                continue
            valid = candidates.in_E[keep]
            energy = candidates.energy16[keep]
            mass = np.exp(-(energy-energy.min(axis=1, keepdims=True)))
            mass /= mass.sum(axis=1, keepdims=True)
            chosen = candidates.idx16[keep]
            u, v = np.nonzero(valid)
            target = obs[table.cand_succ_index[chosen[u, v]]]
            source_phase = phases[lo:hi][keep][u]
            z_raw = goal(TRANSPORT, source[keep][u], target, source_phase,
                         reference_distance=0.10)[0]
            z = data.normalize(z_raw, stats, "z")
            goal_path_max = max(goal_path_max, roundtrip(z, stats["mu_z"], stats["sigma_z"]))
            result = np.zeros((int(keep.sum()), 16, data.GOAL_DIM), dtype=np.float32)
            result[u, v] = z
            end = written + len(result)
            candidate_rows = np.where(valid, table.cand_index[chosen], -1)
            states[written:end], indices[written:end] = sx[keep], candidate_rows
            weights[written:end], goals[written:end] = mass, result
            row_ids[written:end, 0] = variant
            row_ids[written:end, 1] = np.arange(lo, hi)[keep]
            if variant == 0:
                source_rows = np.arange(lo, hi)[keep]
                offline_query = source_rows < OFFLINE_ROWS
                if np.any(offline_query):
                    ids = candidate_rows[offline_query]
                    mass_rows = mass[offline_query]
                    query_rows = source_rows[offline_query]
                    q_demo = np.searchsorted(offsets, query_rows, side="right") - 1
                    safe_ids = np.maximum(ids, 0)
                    c_demo = np.searchsorted(offsets, safe_ids, side="right") - 1
                    online = ids >= OFFLINE_ROWS
                    same_demo = (c_demo == q_demo[:, None]) & ~online & (ids >= 0)
                    self_row = (ids == query_rows[:, None])
                    weight_mass[0] += np.sum(np.where(self_row, mass_rows, 0.0))
                    weight_mass[1] += np.sum(np.where(same_demo & ~self_row, mass_rows, 0.0))
                    weight_mass[2] += np.sum(np.where(~same_demo & ~online & (ids >= 0), mass_rows, 0.0))
                    weight_mass[3] += np.sum(np.where(online, mass_rows, 0.0))
                    self_ge_09 += int(np.count_nonzero(np.sum(np.where(self_row, mass_rows, 0.0), axis=1) >= .9))
                    weight_queries += len(query_rows)
            written = end
        counts.append(written-previous)
        print(f"label pass {variant}: {counts[-1]} rows", flush=True)
    for values in (states, indices, weights, goals, row_ids):
        values.flush()
    output = {"rows": written, "counts": counts, "goal_path_max": goal_path_max, "queries_per_block": 4096}
    output["M3_2_weight_origin"] = {
        "query_count": weight_queries,
        "mean_mass": (weight_mass / weight_queries).tolist() if weight_queries else None,
        "self_mass_ge_0_9_fraction": self_ge_09 / weight_queries if weight_queries else None,
        "groups": ["self row", "same demo other row", "other demo", "online candidate"],
    }
    if round_id == 0:
        standardized_noise = np.concatenate(noise_sample, axis=0)
        raw_noise = np.concatenate(raw_noise_sample, axis=0)
        std_ratio = np.std(standardized_noise, axis=0, ddof=0) / perturb_scale
        raw_ratio = np.std(raw_noise, axis=0, ddof=0) / (perturb_scale * sigma_p_dim)
        result = {str(k): {
            "nearest_dist_p50_p90": np.percentile(np.concatenate(v["nearest"]), [50, 90]).tolist(),
            "distance_to_original_o_bar_p50_p90": np.percentile(
                np.concatenate(v["distance_to_original"]), [50, 90]).tolist(),
        } for k, v in perturb_checks.items()}
        output["M1_5"] = {
            "checked_rows": int(len(standardized_noise)),
            "standardized_noise_std": np.std(standardized_noise, axis=0, ddof=0).tolist(),
            "standardized_noise_std_ratio": std_ratio.tolist(),
            "raw_noise_std_ratio_by_dimension": raw_ratio.tolist(),
            "standardized_noise_ratio_min_max": [float(std_ratio.min()), float(std_ratio.max())],
            "raw_noise_ratio_min_max": [float(raw_ratio.min()), float(raw_ratio.max())],
            "perturbed_state_distances": result,
            "perturbation_label_counts": counts[1:3],
        }
        if (len(standardized_noise) != 10000 or np.any(std_ratio < .97) or np.any(std_ratio > 1.03)
                or np.any(raw_ratio < .97) or np.any(raw_ratio > 1.03)
                or min(counts[1:3]) <= 0):
            raise RuntimeError(f"M1-5 perturbation checks failed: {output['M1_5']}")
    write(dest / "summary.json", output)
    return output


def compare(round_id):
    old, new = (labels_dir(r) for r in (round_id-1, round_id))
    before, after = (load(d / "summary.json")["rows"] for d in (old, new))
    old_ids, new_ids = (data.array(d, "source_ids")[:n] for d, n in ((old, before), (new, after)))
    _, i, j = np.intersect1d(old_ids[:, 0].astype(np.int64) * (1 << 32) + old_ids[:, 1],
                             new_ids[:, 0].astype(np.int64) * (1 << 32) + new_ids[:, 1],
                             assume_unique=True, return_indices=True)
    old_idx, new_idx = (data.array(d, "indices") for d in (old, new))
    old_w, new_w = (data.array(d, "weights") for d in (old, new))
    top_changed = 0
    total = 0.
    for start in range(0, len(i), 4096):
        a, b = i[start:start+4096], j[start:start+4096]
        left, right = old_idx[a], new_idx[b]
        lw, rw = old_w[a].astype(np.float64), new_w[b].astype(np.float64)
        top_changed += np.count_nonzero(left[np.arange(len(a)), lw.argmax(1)] !=
                                       right[np.arange(len(a)), rw.argmax(1)])
        matches = left[:, :, None] == right[:, None, :]
        overlap = np.sum(np.minimum(lw[:, :, None], rw[:, None, :]) * matches, axis=(1, 2))
        total += float(np.sum(1. - overlap))
    return {"common_states": len(i), "top_changed_fraction": top_changed / len(i) if len(i) else None,
            "mean_total_variation": total / len(i) if len(i) else None}


def inverse_inputs(round_id, rows):
    folder = data.graph_dir(round_id)
    observations = data.array(folder, "observations")
    phase = data.array(folder, "phase")
    z = goal(TRANSPORT, observations[rows], observations[rows+5], phase[rows],
             reference_distance=0.10)[0]
    stats = load(OUT / "constants.json")
    return np.column_stack((data.array(folder, "normalized")[rows], data.normalize(z, stats, "z")))


def inverse_arrays(round_id):
    graph = data.graph_dir(round_id)
    directory = graph.parent / "inverse"
    offsets = data.array(graph, "offsets")
    val_demo = data.array(graph, "val_demo")
    actions = data.array(graph, "actions")
    rows = data.pair_rows(offsets)
    is_val = val_demo[np.searchsorted(offsets, rows, side="right")-1]
    for split, select in (("train", ~is_val), ("val", is_val)):
        selected = rows[select]
        x = data.allocate(directory, f"{split}_x", (len(selected), data.STATE_DIM+data.GOAL_DIM))
        y = data.allocate(directory, f"{split}_y", (len(selected), data.CHUNK_DIM))
        for lo in range(0, len(selected), 4096):
            batch = selected[lo:lo+4096]
            x[lo:lo+len(batch)] = inverse_inputs(round_id, batch)
            y[lo:lo+len(batch)] = actions[batch[:, None]+np.arange(5)].reshape(-1, data.CHUNK_DIM)
        x.flush()
        y.flush()
    return directory, rows[~is_val], rows[is_val]


def inverse_predictor(round_id, *, clip=True):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    from v21iq_inverse import _model_factory

    model = _model_factory(data.CHUNK_DIM)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, data.STATE_DIM+data.GOAL_DIM)))["params"]
    folder = data.graph_dir(round_id).parent / "inverse"
    params = [serial.from_bytes(template, (folder / f"seed_{i}.msgpack").read_bytes()) for i in range(5)]

    @jax.jit
    def apply(x):
        return jnp.stack([model.apply({"params": p}, x) for p in params])

    def predict(x):
        value = np.asarray(apply(np.asarray(x, dtype=np.float32)), dtype=np.float64).mean(0)
        return np.clip(value, -1, 1) if clip else value

    return predict


def train_inverse(round_id):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from v21gf_learning import save_params
    from v21iq_inverse import _model_factory, _action_error

    folder, train_rows, val_rows = inverse_arrays(round_id)
    x, y, vx, vy = [data.array(folder, k) for k in ("train_x", "train_y", "val_x", "val_y")]
    model = _model_factory(data.CHUNK_DIM)
    optimizer = optax.adamw(1e-3, weight_decay=1e-4)
    mask = np.ones((len(train_rows), 70), dtype=np.float32)
    mask[train_rows >= OFFLINE_ROWS, 6::7] = 0
    val_dev = (jnp.asarray(vx), jnp.asarray(vy))

    @jax.jit
    def update(params, state, xb, yb, mb):
        def objective(p):
            error = (model.apply({"params": p}, xb) - yb)**2
            return jnp.sum(error * mb) / jnp.sum(mb)
        value, grad = jax.value_and_grad(objective)(params)
        updates, state = optimizer.update(grad, state, params)
        return optax.apply_updates(params, updates), state, value

    @jax.jit
    def validation(params, xb, yb):
        return jnp.mean((model.apply({"params": params}, xb) - yb)**2)

    records = []
    for seed in range(5):
        params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, x.shape[1]), dtype=jnp.float32))["params"]
        if round_id:
            last = data.graph_dir(round_id-1).parent / "inverse" / f"seed_{seed}.msgpack"
            params = serial.from_bytes(params, last.read_bytes())
        state = optimizer.init(params)
        rng = np.random.default_rng(seed)
        best, best_step, best_params, misses = np.inf, 0, params, 0
        for step in range(1, (10_000 if round_id else 50_000)+1):
            ids = rng.integers(0, len(x), 1024)
            params, state, loss = update(params, state, x[ids], y[ids], mask[ids])
            if step % 1000:
                continue
            value = float(validation(params, *val_dev))
            if value < best:
                best, best_step, best_params, misses = value, step, params, 0
            else:
                misses += 1
            print(f"inverse round={round_id} seed={seed} step={step} val={value:.8g}", flush=True)
            if misses == 5:
                break
        records.append({"seed": seed, "steps": step, "best_step": best_step, "val_mse": best,
                        "sha256": save_params(folder / f"seed_{seed}.msgpack", best_params)})
    predict = inverse_predictor(round_id)
    predictions = []
    path_input, path_output = 0., 0.
    stats = load(OUT / "constants.json")
    obs = data.array(data.graph_dir(round_id), "observations")
    offsets = data.array(data.graph_dir(round_id), "offsets")
    for lo in range(0, len(vx), 2048):
        rows = val_rows[lo:lo+2048]
        inds = np.searchsorted(offsets, rows, side="right") - 1
        previous = np.maximum(rows-1, offsets[inds])
        fresh = inverse_inputs(round_id, rows)
        fresh[:, :data.STATE_DIM] = data.state_from_observations(obs[rows], obs[previous], stats)
        stored = vx[lo:lo+len(rows)]
        prediction = predict(stored)
        predictions.append(prediction)
        path_input = max(path_input, float(np.max(np.abs(fresh - stored))))
        path_output = max(path_output, float(np.max(np.abs(predict(fresh) - prediction))))
    if max(path_input, path_output) > 1e-5:
        raise RuntimeError(f"Inverse path input/output difference {path_input}, {path_output}")
    pred = np.concatenate(predictions).reshape(-1, 5, 14)
    truth = vy.reshape(-1, 5, 14)
    return {"models": records, "steps": sum(r["steps"] for r in records), "train_rows": len(x),
            "val_rows": len(vx), "path_input_max": path_input, "path_prediction_max": path_output,
            "val_error": {arm.name: _action_error(pred[..., arm.action], truth[..., arm.action])
                          for arm in TRANSPORT.arms}}
