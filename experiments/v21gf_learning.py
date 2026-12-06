"""Inverse dynamics and graph energy flow training."""
from __future__ import annotations

import time

import v21gf_data as data
import v21iq_inverse as iq

import flax.serialization as serial
import jax
import jax.numpy as jnp
import numpy as np
import optax

from agents.dqc import DQCAgent, actor_warmup_cosine_lr
from utils.networks import ActorAdaLNZeroVectorField

PEAK_LR = 3e-4
FLOW_STEPS = 10
FLOW_BATCH = 256


def save_params(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(serial.to_bytes(jax.device_get(value)))
    temporary.replace(path)
    return iq._sha(path)


def inverse_path(round_id, seed):
    return data.graph_dir(round_id).parent / "inverse" / f"seed_{seed}.msgpack"


def flow_path(round_id, step):
    return data.graph_dir(round_id).parent / "flow" / f"ema_{step}.msgpack"


def inverse_arrays(round_id):
    directory = data.graph_dir(round_id).parent / "inverse"
    directory.mkdir(parents=True, exist_ok=True)
    graph = data.graph_dir(round_id)
    raw, norm, actions = [data.array(graph, label) for label in ("states", "normalized", "actions")]
    offsets, val_demo = [data.array(graph, label) for label in ("offsets", "val_demo")]
    split = np.repeat(val_demo, np.diff(offsets))
    rows = data.pair_rows(offsets)
    constants = data.read_json(data.OUT / "constants.json")
    mu_z, sigma_z = np.asarray(constants["mu_z"]), np.asarray(constants["sigma_z"])
    for label, select in (("train", ~split[rows]), ("val", split[rows])):
        use = rows[select]
        x = np.lib.format.open_memmap(directory / f"{label}_x.npy", mode="w+",
                                      dtype="float32", shape=(len(use),45))
        y = np.lib.format.open_memmap(directory / f"{label}_y.npy", mode="w+",
                                      dtype="float32", shape=(len(use),35))
        for start in range(0, len(use), 4096):
            idx = use[start:start+4096]
            phase = data.phase_closed_for_rows(idx, offsets, actions)
            z = (data.goal(raw[idx], raw[idx+5], phase_closed=phase) - mu_z) / sigma_z
            x[start:start+len(idx)] = np.column_stack((norm[idx], z))
            y[start:start+len(idx)] = actions[idx[:,None] + np.arange(5)].reshape(-1,35)
        x.flush()
        y.flush()
        if label == "val":
            data.save(directory / "val_rows.npy", use)


def train_inverse(round_id):
    started = time.perf_counter()
    inverse_arrays(round_id)
    path = inverse_path(round_id, 0).parent
    train_x, train_y, val_x, val_y = [data.array(path, key) for key in
                                      ("train_x", "train_y", "val_x", "val_y")]
    model = iq._model_factory()
    optimizer = optax.adamw(1e-3, weight_decay=1e-4)

    @jax.jit
    def update(params, state, x, y):
        loss, grad = jax.value_and_grad(lambda p: jnp.mean((model.apply({"params": p}, x) - y)**2))(params)
        updates, state = optimizer.update(grad, state, params)
        return optax.apply_updates(params, updates), state, loss

    @jax.jit
    def loss(params, x, y):
        return jnp.mean((model.apply({"params": params}, x) - y)**2)

    val_dev = (jnp.asarray(val_x), jnp.asarray(val_y))
    records = []
    for seed in range(5):
        params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1,45), dtype=jnp.float32))["params"]
        if round_id:
            params = serial.from_bytes(params, inverse_path(round_id-1, seed).read_bytes())
        state = optimizer.init(params)
        rng = np.random.default_rng(seed)
        best_loss, best_step, best_params, misses = np.inf, 0, params, 0
        history = []
        for step in range(1, (10_000 if round_id else 50_000) + 1):
            picks = rng.integers(0, len(train_x), 1024)
            params, state, train_loss = update(params, state, train_x[picks], train_y[picks])
            if step % 1000:
                continue
            value = float(loss(params, *val_dev))
            if value < best_loss:
                best_loss, best_step, best_params, misses = value, step, params, 0
            else:
                misses += 1
            history.append({"step": step, "val_mse": value, "train_mse": float(train_loss)})
            print(f"inverse round={round_id} seed={seed} step={step} val={value:.8g}", flush=True)
            if misses == 5:
                break
        digest = save_params(inverse_path(round_id, seed), best_params)
        records.append({"seed": seed, "best_step": best_step, "steps": step, "val_mse": best_loss,
                        "sha256": digest, "history": history})

    # Rebuild evaluation inputs from raw states and an inverse-standardized goal.
    norm_stats = data.read_json(data.OUT / "constants.json")
    graph = data.graph_dir(round_id)
    raw = data.array(graph, "states")
    rows = data.array(path, "val_rows")
    raw_s = raw[rows]
    eval_s = (raw_s - norm_stats["mu_s"]) / norm_stats["sigma_s"]
    phase = data.phase_closed_for_rows(rows, data.array(graph, "offsets"), data.array(graph, "actions"))
    raw_z = data.goal(raw_s, raw[rows+5], phase_closed=phase)
    eval_z = (raw_z - norm_stats["mu_z"]) / norm_stats["sigma_z"]
    eval_x = np.column_stack((eval_s, eval_z)).astype(np.float32)
    predict = inverse_predictor(round_id)
    predictions = predict(val_x)
    evaluation = predict(eval_x)
    input_max = float(np.max(np.abs(eval_x - val_x)))
    pred_max = float(np.max(np.abs(evaluation - predictions)))
    if max(input_max, pred_max) > 1e-5:
        raise RuntimeError(f"inverse input/output path difference: {input_max}, {pred_max}")
    return {"training_rows": len(train_x), "validation_rows": len(val_x), "models": records,
            "steps": sum(r["steps"] for r in records), "seconds": time.perf_counter() - started,
            "path_input_max": input_max, "path_prediction_max": pred_max,
            "val_error": iq._action_error(predictions, val_y), "devices": [str(d) for d in jax.devices()]}


def inverse_predictor(round_id, *, clip=True):
    model = iq._model_factory()
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1,45), dtype=jnp.float32))["params"]
    params = [serial.from_bytes(template, inverse_path(round_id, seed).read_bytes()) for seed in range(5)]

    @jax.jit
    def apply(x):
        return jnp.stack([model.apply({"params": p}, x) for p in params])

    def predict(inputs):
        value = np.asarray(apply(np.asarray(inputs, dtype=np.float32)), dtype=np.float64).mean(axis=0)
        return np.clip(value, -1, 1) if clip else value

    return predict


def flow_model():
    state_dim = getattr(data, "STATE_DIM", 37)
    goal_dim = getattr(data, "GOAL_DIM", 8)
    model = ActorAdaLNZeroVectorField(hidden_dim=512, action_dim=goal_dim)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, state_dim)),
                          actions=jnp.zeros((1, goal_dim)), times=jnp.zeros((1, 1)))["params"]
    return model, template


def train_flow(round_id):
    started = time.perf_counter()
    directory = data.graph_dir(round_id).parent / "labels"
    states, weights, goals = [data.array(directory, key) for key in ("states", "weights", "goals")]
    label_info = data.read_json(directory / "summary.json")
    rows = label_info["rows"]
    n_steps = 20_000 if round_id else 100_000
    model, params = flow_model()
    optimizer = optax.scale_by_adam()
    ema = params
    opt_state = optimizer.init(params)
    key = jax.random.PRNGKey(0)
    previous_count = 0 if not round_id else 100_000 + (round_id-1)*20_000
    if round_id:
        previous = flow_path(round_id-1, previous_count).parent / "training_state.msgpack"
        params, ema, opt_state, key = serial.from_bytes((params, ema, opt_state, key), previous.read_bytes())

    @jax.jit
    def update(params, ema, opt_state, key, step, x, z):
        key, kt, ke = jax.random.split(key, 3)
        t = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, z.shape)
        mixed = (1.0 - t) * noise + t * z

        def objective(p):
            prediction = model.apply({"params": p}, x, actions=mixed, times=t)
            return jnp.mean((prediction - (z - noise))**2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = PEAK_LR * 0.1 if round_id else actor_warmup_cosine_lr(step, total_steps=100_000)
        params = optax.apply_updates(params, jax.tree.map(lambda u: -lr*u, updates))
        decay = DQCAgent.ema_decay(step + previous_count)
        ema = jax.tree.map(lambda old, new: decay*old + (1-decay)*new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(round_id)
    checkpoints = {}
    for step in range(n_steps):
        idx = rng.integers(0, rows, FLOW_BATCH)
        cdf = np.cumsum(weights[idx], axis=1, dtype=np.float64)
        # Normalize in float64 so roundoff in float32 weights cannot select a padding slot.
        u = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        chosen = np.count_nonzero(cdf <= u, axis=1)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(step), states[idx], goals[idx, chosen])
        completed = step + 1
        if completed % 5000 == 0:
            print(f"flow round={round_id} step={completed}/{n_steps} mse={float(loss):.8g}", flush=True)
        if completed == n_steps or (not round_id and completed % 25_000 == 0):
            count = completed + previous_count
            checkpoints[str(count)] = save_params(flow_path(round_id, count), ema)
    save_params(flow_path(round_id, previous_count+n_steps).parent / "training_state.msgpack", (params, ema, opt_state, key))

    # Use the saved label coordinates and a fixed sample of 256 rows.
    z = np.asarray(goals[:256])
    s = np.asarray(states[:256])
    constants = data.read_json(data.OUT / "constants.json")
    path_max = max(roundtrip(s, constants["mu_s"], constants["sigma_s"]),
                   roundtrip(z, constants["mu_z"], constants["sigma_z"]), label_info["goal_path_max"])
    if path_max > 1e-5:
        raise RuntimeError(f"flow path difference: {path_max}")
    return {"steps": n_steps, "seconds": time.perf_counter() - started, "rows": rows, "lr_max": PEAK_LR,
            "path_max": path_max, "checkpoints": checkpoints, "devices": [str(d) for d in jax.devices()]}


def roundtrip(normalized, mu, std):
    mu, std = np.asarray(mu), np.asarray(std)
    raw = normalized.astype(np.float64) * std + mu
    return float(np.max(np.abs(((raw-mu)/std).astype(np.float32) - normalized)))


def flow_predictor(round_id, step, count):
    model, template = flow_model()
    params = serial.from_bytes(template, flow_path(round_id, step).read_bytes())

    state_dim = getattr(data, "STATE_DIM", 37)
    goal_dim = getattr(data, "GOAL_DIM", 8)

    @jax.jit
    def sample(s, key):
        keys = jax.random.split(key, count)
        initial = jax.vmap(lambda k: jax.random.normal(k, (goal_dim,)))(keys)
        observations = jnp.broadcast_to(s, (count, state_dim))

        def integrate(t, z):
            times = jnp.full((count,1), t / FLOW_STEPS, dtype=jnp.float32)
            return z + model.apply({"params": params}, observations, actions=z, times=times) / FLOW_STEPS

        return jax.lax.fori_loop(0, FLOW_STEPS, integrate, initial)

    def predict(s, seed, decision):
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), seed), decision)
        return np.asarray(sample(np.asarray(s, dtype=np.float32), key))

    return predict
