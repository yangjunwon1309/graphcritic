#!/usr/bin/env python3
"""Short-neighbor P_lambda labels and previous-motion-conditioned flow."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

import v21pf_flow as pf  # Must run first: fixes the shared v2.1pf workspace.
import numpy as np

ROOT = pf.ROOT
W_OUT = pf.W_OUT
OUT = pf.OUT
PS = W_OUT / "ps"
LOGS = OUT / "logs_ps"
REPORT = ROOT / "docs/reports/v2.1ps_short_plambda_flow.md"
LABELS = PS / "labels"
FLOW = PS / "flow"
EVAL = PS / "eval"
SEEDS = tuple(range(1000, 1050))
E_STEPS = (25000, 50000, 75000, 100000)
LABEL_BLOCK = 4096
FLOW_BATCH = 256
FLOW_TRAIN_STEPS = 100000
FLOW_EULER_STEPS = 10
FLOW_STATE_DIM = 136
FLOW_GOAL_DIM = 16
STAGES = ("PS_L", "PS_F", *(f"PS_E_{s}" for s in E_STEPS), "PS_report")

sys.path[:0] = [str(ROOT), str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def result_path(stage: str) -> Path:
    return LOGS / f"{stage}.result.json"


def output_path(stage: str) -> Path:
    if stage == "PS_L":
        return LABELS
    if stage == "PS_F":
        return FLOW
    if stage.startswith("PS_E_"):
        return EVAL / stage.removeprefix("PS_")
    if stage == "PS_report":
        return REPORT
    raise ValueError(stage)


def artifacts_exist(stage: str) -> bool:
    if stage == "PS_L":
        return all((LABELS / f"{name}.npy").is_file() for name in
                   ("states", "zhat", "mprev", "targets", "valid", "source_ids")) and \
            (LABELS / "summary.json").is_file()
    if stage == "PS_F":
        return all((FLOW / f"ema_{step}.msgpack").is_file() for step in E_STEPS) and \
            (FLOW / "training_state.msgpack").is_file() and (FLOW / "summary.json").is_file()
    if stage.startswith("PS_E_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "PS_report":
        return REPORT.is_file()
    return False


def completed(stage: str) -> bool:
    path = result_path(stage)
    if not path.is_file() or not artifacts_exist(stage):
        return False
    record = read_json(path)
    return record.get("status") == "completed" and record.get("exit_code") == 0


class MemoryLimitExceeded(RuntimeError):
    pass


class TreeMemoryWatch:
    def __init__(self, stage: str, memory_max: int):
        self.stage = stage
        self.memory_max = int(memory_max)
        self.threshold = int(self.memory_max * 0.8)
        self.peak_pss = 0
        self.peak_rss = 0
        self.exceeded = False
        self.stop_event = threading.Event()
        self.thread = None

    def _sample(self):
        import psutil
        try:
            root = psutil.Process(os.getpid())
            processes = [root, *root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            processes = []
        pss = rss = 0
        for process in processes:
            try:
                info = process.memory_full_info()
                pss += int(getattr(info, "pss", info.rss))
                rss += int(info.rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        self.peak_pss = max(self.peak_pss, pss)
        self.peak_rss = max(self.peak_rss, rss)
        if pss > self.threshold and not self.exceeded:
            self.exceeded = True
            write_json(LOGS / f"{self.stage}.memory_abort.json", {
                "stage": self.stage, "MemoryMax_bytes": self.memory_max,
                "threshold_bytes": self.threshold, "pss_bytes": pss, "rss_bytes": rss,
                "time_unix": time.time(), "action": "SIGUSR1"})
            os.kill(os.getpid(), signal.SIGUSR1)

    def start(self):
        if self.memory_max <= 0:
            return

        def loop():
            while not self.stop_event.is_set():
                self._sample()
                self.stop_event.wait(1.0)

        self.thread = threading.Thread(target=loop, name="v21ps-memory-watch", daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
            self._sample()
        return self.peak_pss, self.peak_rss, self.exceeded


def _handle_memory_signal(_signum, _frame):
    raise MemoryLimitExceeded("process-tree PSS crossed 80% of MemoryMax")


def _load_label_inputs():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    return transport, data


def make_ps_labels():
    started = time.perf_counter()
    transport, data = _load_label_inputs()
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, goal, raw_state

    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    kappa_t = float(pf_constants["kappa_T"])
    tau = float(pf_constants["tau_T"])
    kappa_z = float(pf_constants["kappa_z"])
    rho = float(pf_constants["rho"])
    eps = float(pf_constants["epsilon"])
    k_use = int(pf_constants["K"])
    sigma = float(pf_constants.get("centering_sigma", pf.PD_SIGMA))
    folder = data.graph_dir(0)
    observations, raw_s, normalized, phase, offsets = [
        data.array(folder, key) for key in ("observations", "raw_s", "normalized", "phase", "offsets")]
    n = len(observations)
    table = transport.table_for(0)
    if len(table) != len(table.cand_index):
        raise RuntimeError("candidate table length mismatch")
    out_n = 3 * n
    LABELS.mkdir(parents=True, exist_ok=True)
    arrays = {
        "states": np.lib.format.open_memmap(LABELS / "states.npy", mode="w+",
                                             dtype="float32", shape=(out_n, 119)),
        "zhat": np.lib.format.open_memmap(LABELS / "zhat.npy", mode="w+",
                                           dtype="float32", shape=(out_n, 16)),
        "mprev": np.lib.format.open_memmap(LABELS / "mprev.npy", mode="w+",
                                            dtype="uint8", shape=(out_n,)),
        "targets": np.lib.format.open_memmap(LABELS / "targets.npy", mode="w+",
                                              dtype="float32", shape=(out_n, 16)),
        "valid": np.lib.format.open_memmap(LABELS / "valid.npy", mode="w+",
                                            dtype="bool", shape=(out_n,)),
        "source_ids": np.lib.format.open_memmap(LABELS / "source_ids.npy", mode="w+",
                                                 dtype="int32", shape=(out_n, 2)),
    }
    for value in arrays.values():
        value[...] = 0

    mu_p = np.asarray(stats["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(stats["sigma_p_dim"], dtype=np.float64)
    perturb_scale = float(read_json(TRK_PATH / "constants.json")["perturb_scale"])
    n0 = len(data.array(data.graph_dir(0), "observations"))
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    rngs[2].normal(0.0, perturb_scale, size=(n0, 39))
    episode_id = np.searchsorted(np.asarray(offsets), np.arange(n), side="right") - 1
    has_previous = (np.arange(n) - 5) >= np.asarray(offsets)[episode_id]
    variants = []
    total_query_seconds = total_goal_seconds = total_solver_seconds = 0.0
    rows_written = [0, 0, 0]

    for variant, rng in enumerate(rngs):
        metric = {"valid_count": 0, "nearest_replacement_count": 0,
                  "solver_fallback_count": 0, "is_vertex_count": 0}
        metric_vectors = {name: [] for name in ("E_size", "other_demo_mass", "target_norm", "zhat_norm")}
        for lo in range(0, n, LABEL_BLOCK):
            hi = min(lo + LABEL_BLOCK, n)
            block_rows = np.arange(lo, hi, dtype=np.int64)
            source = np.asarray(observations[lo:hi]).copy()
            if rng is None:
                raw = np.asarray(raw_s[lo:hi, :85])
                state = np.asarray(normalized[lo:hi])
            else:
                p = (source[:, :39] - mu_p) / sigma_p
                p += rng.normal(0.0, perturb_scale, size=p.shape)
                source[:, :39] = p * sigma_p + mu_p
                raw = raw_state(TRANSPORT, source).astype(np.float32)
                state = data.normalize(np.column_stack((raw, raw_s[lo:hi, 85:])), stats, "s")
            q = data.normalize(raw, stats, "T")

            tick = time.perf_counter()
            queried = query_candidates(q, table, tau, kappa_t)
            total_query_seconds += time.perf_counter() - tick
            local_valid = np.flatnonzero(queried.E_size > 0)
            if not len(local_valid):
                arrays["source_ids"][variant*n+block_rows, 0] = block_rows
                arrays["source_ids"][variant*n+block_rows, 1] = variant
                continue
            candidate_mask = queried.in_E[local_valid] & (kappa_t * queried.dist16[local_valid] <= 5.0)
            short_size = candidate_mask.sum(axis=1)
            nearest_only = ~np.any(candidate_mask, axis=1)
            candidate_mask[nearest_only, 0] = True
            if np.any(nearest_only & ~queried.in_E[local_valid, 0]):
                raise AssertionError("nearest replacement candidate is outside E")
            metric["valid_count"] += int(len(local_valid))
            metric["nearest_replacement_count"] += int(nearest_only.sum())
            metric_vectors["E_size"].append(short_size.astype(np.float64))

            valid_global = block_rows[local_valid]
            out_indices = variant*n + valid_global
            arrays["states"][out_indices] = state[local_valid]
            previous_mask = has_previous[valid_global]
            arrays["mprev"][out_indices] = previous_mask.astype(np.uint8)
            arrays["source_ids"][variant*n+block_rows, 0] = block_rows
            arrays["source_ids"][variant*n+block_rows, 1] = variant

            zhat = np.zeros((len(local_valid), 16), dtype=np.float32)
            previous_local = np.flatnonzero(previous_mask)
            tick = time.perf_counter()
            if len(previous_local):
                previous_rows = valid_global[previous_local] - 5
                current_rows = local_valid[previous_local]
                zprev_raw = goal(TRANSPORT, observations[previous_rows], source[current_rows],
                                 phase[previous_rows], reference_distance=0.10)[0]
                zhat[previous_local] = data.normalize(zprev_raw, stats, "z")
            total_goal_seconds += time.perf_counter() - tick

            zbar = np.zeros((len(local_valid), 16, 16), dtype=np.float32)
            candidate_positions = queried.idx16[local_valid]
            successor_rows = table.cand_succ_index[candidate_positions]
            active_row, active_slot = np.nonzero(candidate_mask)
            source_local = local_valid[active_row]
            selected_rows = successor_rows[active_row, active_slot]
            closed = phase[valid_global[active_row]]
            tick = time.perf_counter()
            zraw = goal(TRANSPORT, source[source_local], observations[selected_rows], closed,
                        reference_distance=0.10)[0]
            z_norm = data.normalize(zraw, stats, "z")
            zbar[active_row, active_slot] = z_norm
            total_goal_seconds += time.perf_counter() - tick

            features = np.asarray(table.cand_onew[candidate_positions], dtype=np.float64)
            query_features = np.asarray(q[local_valid], dtype=np.float64)
            delta_t = features - query_features[:, None, :]
            delta_t[~candidate_mask] = 0.0
            delta_z = zbar.astype(np.float64) - zhat[:, None, :].astype(np.float64)
            delta_z[~candidate_mask] = 0.0
            ga = np.einsum("bpd,bqd->bpq", delta_t, delta_t, optimize=True)
            gz = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
            ga[~candidate_mask[:, :, None] & ~candidate_mask[:, None, :]] = 0.0
            gz[~candidate_mask[:, :, None] & ~candidate_mask[:, None, :]] = 0.0
            lin = 5.0 + np.asarray(table.cand_C_succ[candidate_positions], dtype=np.float64)
            lin[~candidate_mask] = 0.0
            tick = time.perf_counter()
            lam, _j, _iterations, _converged, fallback, _pg = pf.solve_pd(
                ga, gz, lin, previous_mask.astype(np.float64), candidate_mask,
                kappa_t=kappa_t, kappa_z=kappa_z, rho=rho, eps=eps, sigma=sigma,
                K_use=k_use, batch_size=pf.SOLVE_BATCH)
            total_solver_seconds += time.perf_counter() - tick
            metric["solver_fallback_count"] += int(np.count_nonzero(fallback))
            metric["is_vertex_count"] += int(np.count_nonzero(np.max(lam, axis=1) >= 0.999))
            target = np.einsum("bp,bpd->bd", np.asarray(lam, dtype=np.float64),
                               zbar.astype(np.float64), optimize=True)
            arrays["zhat"][out_indices] = zhat
            arrays["targets"][out_indices] = target.astype(np.float32)
            arrays["valid"][out_indices] = True
            candidate_demo = np.searchsorted(np.asarray(offsets),
                table.cand_index[candidate_positions], side="right") - 1
            query_demo = episode_id[valid_global]
            other_demo = candidate_demo != query_demo[:, None]
            metric_vectors["other_demo_mass"].append(
                np.sum(np.where(candidate_mask & other_demo, lam, 0.0), axis=1))
            metric_vectors["target_norm"].append(np.linalg.norm(target, axis=1))
            metric_vectors["zhat_norm"].append(np.linalg.norm(zhat, axis=1))
            rows_written[variant] += len(local_valid)
        variant_record = {**metric,
            "nearest_replacement_fraction": (metric["nearest_replacement_count"] / metric["valid_count"]
                                             if metric["valid_count"] else None),
            "is_vertex_fraction": (metric["is_vertex_count"] / metric["valid_count"]
                                   if metric["valid_count"] else None),
            "solver_fallback_fraction": (metric["solver_fallback_count"] / metric["valid_count"]
                                         if metric["valid_count"] else None),
            "m_prev_one_fraction": (float(np.mean(np.asarray(arrays["mprev"][variant*n:(variant+1)*n],
                                                              dtype=np.float64)[
                                                                  np.asarray(arrays["valid"][variant*n:(variant+1)*n],
                                                                             dtype=bool)]))
                                    if metric["valid_count"] else None)}
        for name, values in metric_vectors.items():
            joined = np.concatenate(values) if values else np.empty(0, dtype=np.float64)
            if name == "E_size":
                variant_record["E_size_p50_p90"] = [float(x) for x in np.percentile(joined, [50, 90])] if len(joined) else [None, None]
            elif name == "target_norm":
                variant_record["target_norm_p50_p90"] = [float(x) for x in np.percentile(joined, [50, 90])] if len(joined) else [None, None]
            elif name == "zhat_norm":
                variant_record["zhat_norm_p50"] = float(np.percentile(joined, 50)) if len(joined) else None
            elif name == "other_demo_mass":
                variant_record["other_demo_mass_mean"] = float(np.mean(joined)) if len(joined) else None
        variants.append(variant_record)
        print(f"PS_L variant={variant} valid={metric['valid_count']}/{n} "
              f"nearest_only={metric['nearest_replacement_count']} solver_fallback={metric['solver_fallback_count']}",
              flush=True)

    for value in arrays.values():
        value.flush()
    hashes = {name: sha(LABELS / f"{name}.npy") for name in
              ("states", "zhat", "mprev", "targets", "valid")}
    summary = {"rows_per_variant": int(n), "stored_rows": int(out_n), "valid_by_variant": rows_written,
        "variants": variants,
        "seconds_by_operation": {"query": total_query_seconds, "goal": total_goal_seconds,
                                 "solve_pd": total_solver_seconds},
        "seconds": time.perf_counter() - started, "array_sha256": hashes,
        "array_paths": {name: str(LABELS / f"{name}.npy") for name in
                        ("states", "zhat", "mprev", "targets", "valid", "source_ids")},
        "source_ids_semantics": ["graph_row_i", "variant_v"],
        "flow_condition_dim": FLOW_STATE_DIM, "goal_dim": FLOW_GOAL_DIM,
        "devices": [str(d) for d in __import__("jax").devices()]}
    write_json(LABELS / "summary.json", summary)
    return summary


def _flow_model():
    import jax
    import jax.numpy as jnp
    from utils.networks import ActorAdaLNZeroVectorField
    model = ActorAdaLNZeroVectorField(hidden_dim=512, action_dim=FLOW_GOAL_DIM)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, FLOW_STATE_DIM), jnp.float32),
                          actions=jnp.zeros((1, FLOW_GOAL_DIM), jnp.float32),
                          times=jnp.zeros((1, 1), jnp.float32))["params"]
    return model, template


def _save_tree(path: Path, value):
    import flax.serialization as serial
    import jax
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(serial.to_bytes(jax.device_get(value)))
    temporary.replace(path)
    return sha(path)


def train_ps():
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    started = time.perf_counter()
    states = np.load(LABELS / "states.npy", mmap_mode="r", allow_pickle=False)
    zhat = np.load(LABELS / "zhat.npy", mmap_mode="r", allow_pickle=False)
    mprev = np.load(LABELS / "mprev.npy", mmap_mode="r", allow_pickle=False)
    targets = np.load(LABELS / "targets.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(LABELS / "valid.npy", mmap_mode="r", allow_pickle=False)
    rows = np.flatnonzero(valid)
    model, params = _flow_model()
    optimizer = optax.scale_by_adam()
    ema = params
    opt_state = optimizer.init(params)
    key = jax.random.PRNGKey(0)

    @jax.jit
    def update(params, ema, opt_state, key, step, cond, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, cond, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(step, total_steps=FLOW_TRAIN_STEPS)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(0)
    checkpoints = {}
    mse_history = []
    for step in range(FLOW_TRAIN_STEPS):
        selected = rng.choice(rows, size=FLOW_BATCH)
        condition = np.concatenate((np.asarray(states[selected], np.float32),
            np.asarray(mprev[selected, None] * zhat[selected], np.float32),
            np.asarray(mprev[selected, None], np.float32)), axis=1)
        goal_target = np.asarray(targets[selected], dtype=np.float32)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(step), condition, goal_target)
        completed_steps = step + 1
        if completed_steps % 5000 == 0:
            value = float(loss)
            mse_history.append({"step": completed_steps, "mse": value})
            print(f"PS_F step={completed_steps}/{FLOW_TRAIN_STEPS} mse={value:.8g}", flush=True)
        if completed_steps % 25000 == 0:
            path = FLOW / f"ema_{completed_steps}.msgpack"
            checkpoints[str(completed_steps)] = _save_tree(path, ema)
    _save_tree(FLOW / "training_state.msgpack", (params, ema, opt_state, key))
    result = {"steps": FLOW_TRAIN_STEPS, "training_rows": int(len(rows)),
        "seconds": time.perf_counter() - started, "mse_every_5000": mse_history,
        "checkpoints": checkpoints, "training_state_sha256": sha(FLOW / "training_state.msgpack"),
        "xla_gpu_deterministic_ops": os.environ.get("XLA_FLAGS") == "--xla_gpu_deterministic_ops=true",
        "xla_deterministic_flag_retry": os.environ.get("V21PS_DETERMINISTIC_FLAG_RETRIED") == "1",
        "xla_flags": os.environ.get("XLA_FLAGS"), "devices": [str(d) for d in jax.devices()]}
    write_json(FLOW / "summary.json", result)
    return result


def _load_flow_predictor(step: int):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    model, template = _flow_model()
    params = serial.from_bytes(template, (FLOW / f"ema_{step}.msgpack").read_bytes())

    @jax.jit
    def sample(condition, key):
        initial_key = jax.random.split(key, 1)[0]
        z0 = jax.random.normal(initial_key, (FLOW_GOAL_DIM,), dtype=jnp.float32)

        def integrate(index, z):
            t = jnp.full((1, 1), index / FLOW_EULER_STEPS, dtype=jnp.float32)
            velocity = model.apply({"params": params}, condition[None, :],
                                   actions=z[None, :], times=t)[0]
            return z + velocity / FLOW_EULER_STEPS

        return jax.lax.fori_loop(0, FLOW_EULER_STEPS, integrate, z0)

    def predict(condition, seed, decision):
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
        return np.asarray(sample(jnp.asarray(condition, dtype=jnp.float32), key), dtype=np.float32)

    return predict


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _jsonl_append(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_ps(step: int, workers: int):
    import v21gf_transport_data as data
    import v21gf_transport_online as online
    import v21gf_transport_learning as inverse_learning
    from v21gf_phase import phase_sequence
    from v21gf_task import TRANSPORT, goal
    from v21gf_transport_env import worker
    from v21oc_oracle_continuous_adv import WorkerPool

    directory = EVAL / f"E_{step}"
    directory.mkdir(parents=True, exist_ok=True)
    episode_path = directory / "episodes.jsonl"
    episodes = _read_jsonl(episode_path)
    if any(int(episode.get("seed", -1)) not in SEEDS for episode in episodes):
        raise RuntimeError(f"unexpected seed in {episode_path}")
    remaining = sorted(set(SEEDS) - {int(episode["seed"]) for episode in episodes})
    stats = read_json(W_OUT / "constants.json")
    flow = _load_flow_predictor(step)
    predict = inverse_learning.inverse_predictor(0, clip=True)
    ranges = read_json(W_OUT / "gates/z_ranges.json")["old"]
    z_low, z_high = np.asarray(ranges["low"], np.float64), np.asarray(ranges["high"], np.float64)
    histories = {seed: (np.empty((0, 14), np.float64), [False, False]) for seed in remaining}
    previous = {seed: None for seed in remaining}
    pool = WorkerPool(workers, target=worker, schema=(800, 14, 59)) if remaining else None
    worker_memory = []
    started = time.perf_counter()
    try:
        for seed in remaining:
            pool.tasks.put({"seed": seed, "collect": False})
        while pool is not None and len(episodes) < len(SEEDS):
            kind, wid, payload = pool.messages.get(timeout=180.0)
            if kind == "action_request":
                req, seed, decision, frame, observation, _env_previous, commands = payload
                seed = int(seed)
                tail, closed = histories[seed]
                if commands:
                    last = np.asarray(commands, dtype=np.float64)
                    closed = [bool(phase_sequence(np.r_[last[:, arm_index], 0.0],
                        preceding=tail[:, arm_index], initial=closed[arm])[-1])
                        for arm, arm_index in enumerate((6, 13))]
                    histories[seed] = (last[-4:], closed)
                current = np.asarray(observation, dtype=np.float64)
                previous_item = previous[seed]
                previous_obs = None if previous_item is None else previous_item[0]
                condition_state = online.choose_inputs(current, previous_obs, stats)
                m = int(previous_item is not None)
                if m:
                    zhat_raw = goal(TRANSPORT, previous_item[0][None, :], current[None, :],
                                    np.asarray(previous_item[1], dtype=bool)[None, :],
                                    reference_distance=0.10)[0]
                    zhat = data.normalize(zhat_raw, stats, "z")[0]
                else:
                    zhat = np.zeros(16, dtype=np.float32)
                flow_input = np.concatenate((np.asarray(condition_state, np.float32),
                    np.asarray(m * zhat, np.float32), np.asarray([m], np.float32)))
                zbar = flow(flow_input, seed, int(decision))
                inverse_input = np.concatenate((np.asarray(condition_state, np.float32), zbar), axis=0)[None, :]
                action = np.asarray(predict(inverse_input)[0], dtype=np.float32)
                chunk = action.reshape(5, 14)
                out = (zbar < z_low) | (zbar > z_high)
                detail = {"frame": int(frame), "decision": int(decision), "phase": list(closed), "m": m,
                    "zbar": zbar.astype(float).tolist(),
                    "coherence": float(np.linalg.norm(zbar - zhat)) if m else None,
                    "zbar_outside_old_by_arm": [bool(np.any(out[:8])), bool(np.any(out[8:]))]}
                previous[seed] = (current.copy(), list(closed))
                pool.replies[wid].put((req, chunk, detail))
            elif kind == "task_done":
                result = payload
                for decision_record in result.get("decisions", []):
                    decision_record["gripper_sign_change_by_arm"] = decision_record.get("sign_change", [None, None])
                _jsonl_append(episode_path, result)
                episodes.append(result)
                print(f"E_{step} episode {len(episodes)}/50 seed={result['seed']} "
                      f"success={int(result['success'])}", flush=True)
            elif kind in ("task_error", "worker_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
    finally:
        if pool is not None:
            worker_memory = pool.close()
    episodes = sorted(episodes, key=lambda episode: int(episode["seed"]))
    if len(episodes) != 50 or [int(ep["seed"]) for ep in episodes] != list(SEEDS):
        raise RuntimeError(f"episode/seed verification failed: {len(episodes)}")
    summary = online.summarize(episodes, "flow")
    summary.update({"checkpoint": step, "stage": f"E_{step}", "workers": workers,
        "wall_time_seconds": time.perf_counter() - started,
        "worker_memory": worker_memory, "episodes_path": str(episode_path),
        "flow_sha256": sha(FLOW / f"ema_{step}.msgpack"),
        "inverse_sha256": [sha(W_OUT / "inverse" / f"seed_{i}.msgpack") for i in range(5)],
        "devices": [str(d) for d in __import__("jax").devices()],
        "failed_checks": []})
    write_json(directory / "summary.json", summary)
    return summary


def _stage_dispatch(stage: str, workers: int):
    if stage == "PS_L":
        pf._enable_pd_x64()
        return make_ps_labels()
    if stage == "PS_F":
        return train_ps()
    if stage.startswith("PS_E_"):
        return run_ps(int(stage.removeprefix("PS_E_")), workers)
    if stage == "PS_report":
        return {"report": str(REPORT), "generated": generate_report()}
    raise ValueError(stage)


def _result_record(stage, result, status, exit_code, memory_max, workers, watcher,
                   started, error=None):
    pss, rss, exceeded = watcher.close()
    record = {"stage": stage, "status": status, "exit_code": int(exit_code),
        "MemoryMax": int(memory_max), "W": int(workers),
        "wall_time_seconds": float(time.perf_counter() - started),
        "max_process_tree_PSS_bytes": int(pss), "max_process_tree_RSS_bytes": int(rss),
        "GPU": bool(result.get("devices") and any("cuda" in str(d).lower() for d in result["devices"])),
        "result": result, "failed_checks": [], "memory_limit_exceeded": bool(exceeded)}
    if error is not None:
        record["error"] = error
    write_json(result_path(stage), record)
    return record


def _run_cli_stage(stage: str):
    memory_max = int(os.environ.get("V21PS_MEMORY_MAX", "0"))
    workers = max(1, int(os.environ.get("V21PS_WORKERS", "1")))
    LOGS.mkdir(parents=True, exist_ok=True)
    watcher = TreeMemoryWatch(stage, memory_max)
    started = time.perf_counter()
    signal.signal(signal.SIGUSR1, _handle_memory_signal)
    watcher.start()
    try:
        result = _stage_dispatch(stage, workers)
        record = _result_record(stage, result, "completed", 0, memory_max, workers,
                                watcher, started)
        print(json.dumps({k: record[k] for k in ("stage", "status", "exit_code", "MemoryMax",
            "W", "wall_time_seconds", "max_process_tree_PSS_bytes", "max_process_tree_RSS_bytes", "GPU")},
            ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        _result_record(stage, {}, "failed", 1, memory_max, workers, watcher, started, error)
        print(json.dumps({"stage": stage, "status": "failed", "error": error}, ensure_ascii=False),
              file=sys.stderr, flush=True)
        return 1


def _record_launch_failure(stage: str, exit_code: int, memory_max: int, workers: int, console: str):
    record = {"stage": stage, "status": "failed", "exit_code": int(exit_code),
        "MemoryMax": int(memory_max), "W": int(workers), "failed_checks": [],
        "error": {"type": "process_exit", "message": "stage process exited before writing result",
                  "console": console}}
    write_json(result_path(stage), record)


def _record_skipped(stage: str, missing):
    write_json(result_path(stage), {"stage": stage, "status": "skipped_prerequisite",
        "exit_code": 0, "failed_checks": [], "missing_prerequisite": list(missing)})


def _fmt(value, digits=6):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _table(lines, headers, rows):
    lines.append("| " + " | ".join(map(str, headers)) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")


def _get_record(stage):
    path = result_path(stage)
    return read_json(path) if path.is_file() else {}


def _read_episodes(stage):
    if not stage.startswith("PS_E_"):
        return []
    return _read_jsonl(output_path(stage) / "episodes.jsonl")


def _decision_summary(stage):
    episodes = _read_episodes(stage)
    bins = ((0, 200), (200, 400), (400, 600), (600, math.inf))
    names = ("0–199", "200–399", "400–599", "600+")
    rows = []
    for (lo, hi), name in zip(bins, names):
        decisions = [decision for episode in episodes for decision in episode.get("decisions", [])
                     if lo <= int(decision.get("frame", -1)) < hi]
        outside = []
        coherence = []
        gripper = []
        for decision in decisions:
            values = decision.get("zbar_outside_old_by_arm", [None, None])
            if len(values) == 2:
                outside.extend(values)
            if decision.get("coherence") is not None:
                coherence.append(float(decision["coherence"]))
            sign = decision.get("gripper_sign_change_by_arm", [None, None])
            if len(sign) == 2:
                gripper.extend(sign)
        by_arm_out = [None, None]
        by_arm_sign = [None, None]
        for arm in range(2):
            arm_out = [bool(d["zbar_outside_old_by_arm"][arm]) for d in decisions
                       if d.get("zbar_outside_old_by_arm") and d["zbar_outside_old_by_arm"][arm] is not None]
            arm_sign = [bool(d["gripper_sign_change_by_arm"][arm]) for d in decisions
                        if d.get("gripper_sign_change_by_arm") and d["gripper_sign_change_by_arm"][arm] is not None]
            by_arm_out[arm] = sum(arm_out) / len(arm_out) if arm_out else None
            by_arm_sign[arm] = sum(arm_sign) / len(arm_sign) if arm_sign else None
        rows.append((stage, name, len(decisions), _fmt(by_arm_out[0]), _fmt(by_arm_out[1]),
                     _fmt(float(np.percentile(coherence, 50)) if coherence else None),
                     _fmt(by_arm_sign[0]), _fmt(by_arm_sign[1])))
    return rows


def generate_report():
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    lines = ["# Graph Critic v2.1ps — short-neighbor P_lambda labels and previous-motion flow", "",
        f"HEAD: `{head}`", "", "## 1. 단계별 시간", ""]
    stage_rows = []
    for stage in STAGES[:-1]:
        record = _get_record(stage)
        episodes_per_second = None
        if stage.startswith("PS_E_") and record.get("wall_time_seconds"):
            episodes_per_second = 50.0 / float(record["wall_time_seconds"])
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(episodes_per_second), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## 1a. Flow checkpoints", ""))
    flow_summary_path = FLOW / "summary.json"
    flow_summary = read_json(flow_summary_path) if flow_summary_path.is_file() else {}
    checkpoint_rows = [(step, flow_summary.get("checkpoints", {}).get(str(step))) for step in E_STEPS]
    _table(lines, ("step", "EMA SHA256"), checkpoint_rows)
    _table(lines, ("training item", "value"), [
        ("steps", flow_summary.get("steps")), ("training rows", flow_summary.get("training_rows")),
        ("elapsed seconds", _fmt(flow_summary.get("seconds"))),
        ("deterministic flag retry", flow_summary.get("xla_deterministic_flag_retry")),
        ("XLA_FLAGS", flow_summary.get("xla_flags")),
    ])
    lines.extend(("", "## 2. 결과", ""))
    compare_rows = []
    for step in E_STEPS:
        record = (_get_record(f"PS_E_{step}") or {}).get("result", {})
        compare_rows.append((str(step),
            f"{record.get('successes', '—')}/50 ({_fmt(record.get('success_length_p50'))})"))
    result_rows = [
        ("v2.1ps", *(row[1] for row in compare_rows)),
        ("v2.1gf-trf F1", "12%", "42%", "36%", "40%"),
        ("v2.1pf conditional", "2/50", "7/50", "9/50", "11/50"),
        ("Desktop P_lambda α=1 η=0", "28% (310)", "—", "—", "—"),
        ("Desktop P_lambda α=1 η=1", "32% (339)", "—", "—", "—"),
        ("Desktop P_lambda α=0 η=1", "18% (533)", "—", "—", "—"),
        ("BC", "43.6% (594.9)", "—", "—", "—")]
    _table(lines, ("policy", "25k", "50k", "75k", "100k"), result_rows)
    lines.extend(("", "## 3. 라벨 summary", ""))
    label_summary_path = LABELS / "summary.json"
    label_summary = read_json(label_summary_path) if label_summary_path.is_file() else {}
    variants = label_summary.get("variants", [])
    label_rows = []
    for index, variant in enumerate(variants):
        label_rows.append((index, variant.get("valid_count"), variant.get("E_size_p50_p90"),
            variant.get("nearest_replacement_fraction"), variant.get("is_vertex_fraction"),
            variant.get("other_demo_mass_mean"), variant.get("target_norm_p50_p90"),
            variant.get("zhat_norm_p50"), variant.get("m_prev_one_fraction"),
            variant.get("solver_fallback_count")))
    _table(lines, ("variant", "valid", "|E_s| p50/p90", "nearest replacement", "is_vertex",
        "other demo mass", "||y|| p50/p90", "||zhat|| p50", "m=1", "solver fallback"), label_rows)
    operation = label_summary.get("seconds_by_operation", {})
    _table(lines, ("operation", "seconds"), [(name, _fmt(operation.get(name)))
        for name in ("query", "goal", "solve_pd")])
    hashes = label_summary.get("array_sha256", {})
    _table(lines, ("array", "SHA256"), [(name, hashes.get(name)) for name in
        ("states", "zhat", "mprev", "targets", "valid")])
    lines.extend(("", "## 4. 결정 진단", ""))
    diag_rows = []
    for step in E_STEPS:
        diag_rows.extend(_decision_summary(f"PS_E_{step}"))
    _table(lines, ("checkpoint", "frame", "decisions", "zbar outside old arm0",
        "zbar outside old arm1", "coherence p50", "gripper sign-change arm0",
        "gripper sign-change arm1"), diag_rows)
    lines.extend(("", "## 5. 진행 단계 도달 비율", ""))
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    progress_rows = []
    for step in E_STEPS:
        episodes = _read_episodes(f"PS_E_{step}")
        for outcome in (True, False):
            selected = [episode for episode in episodes if bool(episode.get("success")) == outcome]
            reached = []
            for index in range(5):
                count = sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in selected)
                reached.append(_fmt(count / len(selected) if selected else None))
            progress_rows.append((step, "success" if outcome else "failure", len(selected), *reached))
    _table(lines, ("checkpoint", "outcome", "episodes", *progress_names), progress_rows)
    lines.extend(("", "## 6. 커밋 목록, push 명령", ""))
    try:
        commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
            "origin/v2.1oc..HEAD"], text=True).splitlines()
    except subprocess.CalledProcessError:
        commits = []
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "### push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(REPORT), "sha256": sha(REPORT)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-launch-failure", nargs=5,
                        metavar=("STAGE", "EXIT", "MEMORY", "WORKERS", "CONSOLE"))
    parser.add_argument("--record-skipped", nargs=2, metavar=("STAGE", "MISSING"))
    parser.add_argument("stage", nargs="?", choices=STAGES)
    args = parser.parse_args()
    if args.record_launch_failure:
        stage, exit_code, memory_max, workers, console = args.record_launch_failure
        _record_launch_failure(stage, int(exit_code), int(memory_max), int(workers), console)
        return 0
    if args.record_skipped:
        stage, missing = args.record_skipped
        _record_skipped(stage, missing.split(",") if missing else [])
        return 0
    if args.stage is None:
        parser.error("stage is required")
    return _run_cli_stage(args.stage)


TRK_PATH = ROOT / "outputs/robomimic/v21gf_trk/transport_mh300"

if __name__ == "__main__":
    raise SystemExit(main())
