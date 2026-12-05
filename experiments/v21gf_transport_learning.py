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
    mu_p, std_p = map(np.asarray, (stats["mu_p"], stats["sigma_p"]))
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    # The offset is frozen so common rows have the same perturbations each round.
    rngs[2].normal(0., stats["sigma_p"], size=(OFFLINE_ROWS, 39))
    written, counts, goal_path_max = 0, [], 0.
    for variant, rng in enumerate(rngs):
        previous = written
        for lo in range(0, len(obs), 4096):
            hi = min(lo+4096, len(obs))
            source = np.array(obs[lo:hi])
            if rng is not None:
                p = (source[:, :39] - mu_p) / std_p
                p += rng.normal(0., stats["sigma_p"], size=p.shape)
                source[:, :39] = p * std_p + mu_p
                raw = raw_state(TRANSPORT, source).astype(np.float32)
                sx = data.normalize(np.column_stack((raw, raw_s[lo:hi, 85:])), stats, "s")
            else:
                raw, sx = raw_s[lo:hi, :85], normalized[lo:hi]
            q = data.normalize(raw, stats, "T")
            candidates = query_candidates(q, table, stats["tau_T"], stats["kappa_T"])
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
            z = data.normalize(goal(TRANSPORT, source[keep][u], target, source_phase)[0], stats, "z")
            goal_path_max = max(goal_path_max, roundtrip(z, stats["mu_z"], stats["sigma_z"]))
            result = np.zeros((int(keep.sum()), 16, data.GOAL_DIM), dtype=np.float32)
            result[u, v] = z
            end = written + len(result)
            states[written:end], indices[written:end] = sx[keep], np.where(valid, table.cand_index[chosen], -1)
            weights[written:end], goals[written:end] = mass, result
            row_ids[written:end, 0] = variant
            row_ids[written:end, 1] = np.arange(lo, hi)[keep]
            written = end
        counts.append(written-previous)
        print(f"label pass {variant}: {counts[-1]} rows", flush=True)
    for values in (states, indices, weights, goals, row_ids):
        values.flush()
    output = {"rows": written, "counts": counts, "goal_path_max": goal_path_max, "queries_per_block": 4096}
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
    z = goal(TRANSPORT, observations[rows], observations[rows+5], phase[rows])[0]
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


def inverse_predictor(round_id):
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
        return np.clip(np.asarray(apply(np.asarray(x, dtype=np.float32)), dtype=np.float64).mean(0), -1, 1)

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
