#!/usr/bin/env python3
"""Kitchen evaluation coordinator; workers run in the separate Minari Pixi env."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/kitchen/v21k/partial"
TRAIN = OUT / "train_graph"
EVAL = OUT / "eval"
RAW = TRAIN / "raw"
KITCHEN_PY = ROOT / "experiments/kitchen_env/.pixi/envs/default/bin/python"
DATASET_ID = "D4RL/kitchen/partial-v2"
DATASET_HASH = "ac3ffba42a555753d0af81c6b7c3bfa5b32675a40b7939a800c3f93dd8f19174"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
SCREEN_SEEDS = tuple(range(50))
FINAL_SEEDS = tuple(range(1000, 1050))
OBS_DIM = 59
ACTION_DIM = 9
ACTOR_HORIZON = 16
EXEC_HORIZON = 5
EXEC_DIM = 45
ACTOR_DIM = 144
N = 32
M = 8
LAMBDA = 1.0
RHO = 0.5
TOP512 = 512
NEAREST = 16
BONUS_THRESH = 0.3
MAX_STEPS = 450
SCORE_CUTOFF = 280
TAU = None


def _write(path: Path, value: dict, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _jsonable(value):
    import numpy as np
    if isinstance(value, dict): return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray): return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.bool_, bool)): return bool(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        if math.isfinite(x): return x
        return "inf" if x > 0 else "-inf" if x < 0 else None
    return value


def _sha(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            d.update(block)
    return d.hexdigest()


def _tree_sha(tree) -> str:
    import jax
    import numpy as np
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _gpu(stage: str) -> dict:
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
                            capture_output=True, text=True, check=False)
    lines = [line.strip() for line in result.stdout.splitlines()[1:] if line.strip()]
    current_pid = os.getpid()
    own, others = [], []
    for line in lines:
        try:
            pid = int(line.split(",", 1)[0].strip())
        except ValueError:
            others.append(line)
            continue
        (own if pid == current_pid else others).append(line)
    return {"stage": stage, "returncode": result.returncode, "compute_processes": lines,
            "coordinator_pid": current_pid, "coordinator_compute_processes": own,
            "other_compute_processes": others,
            "passed": result.returncode == 0 and not others}


def _integration_state(env):
    import mujoco
    import numpy as np
    base = env.unwrapped
    model = getattr(base, "model", None)
    data = getattr(base, "data", None)
    if model is None or data is None:
        raise RuntimeError(f"Kitchen env MuJoCo model/data missing: {type(base).__name__}")
    model = getattr(model, "_model", model)
    data = getattr(data, "_data", data)
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty((mujoco.mj_stateSize(model, state_type),), dtype=np.float64)
    mujoco.mj_getState(model, data, state, state_type)
    return state


def _typed_f64(array) -> dict:
    import numpy as np
    value = np.ascontiguousarray(array, dtype=np.float64)
    return {"dtype": "<f8", "shape": list(value.shape), "data": value.tobytes()}


def _decode_f64(payload, expected_shape):
    import numpy as np
    if payload.get("dtype") != "<f8" or tuple(payload.get("shape", ())) != tuple(expected_shape):
        raise ValueError(f"float64 protocol shape/dtype mismatch: {payload.get('dtype')}, {payload.get('shape')}")
    value = np.frombuffer(payload["data"], dtype="<f8")
    if value.size != math.prod(expected_shape):
        raise ValueError("float64 byte payload length mismatch")
    return value.reshape(expected_shape).copy()


def _kitchen_compat() -> None:
    import gymnasium_robotics.utils.mujoco_utils as robotics_mujoco_utils
    import mujoco

    def span(model, data, name, velocity):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id == -1:
            raise AssertionError(f"joint {name!r} missing")
        kind = int(model.jnt_type[joint_id])
        if velocity:
            size = {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3,
                    int(mujoco.mjtJoint.mjJNT_HINGE): 1, int(mujoco.mjtJoint.mjJNT_SLIDE): 1}[kind]
            start = int(model.jnt_dofadr[joint_id])
            return data.qvel[start:start + size].copy()
        size = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4,
                int(mujoco.mjtJoint.mjJNT_HINGE): 1, int(mujoco.mjtJoint.mjJNT_SLIDE): 1}[kind]
        start = int(model.jnt_qposadr[joint_id])
        return data.qpos[start:start + size].copy()
    robotics_mujoco_utils.get_joint_qpos = lambda model, data, name: span(model, data, name, False)
    robotics_mujoco_utils.get_joint_qvel = lambda model, data, name: span(model, data, name, True)


def _target_status(observation, target_tasks):
    import numpy as np
    ag = observation["achieved_goal"]
    dg = observation["desired_goal"]
    return {task: bool(np.linalg.norm(np.asarray(ag[task], dtype=np.float64)
                                      - np.asarray(dg[task], dtype=np.float64)) < BONUS_THRESH)
            for task in target_tasks}


def _worker_main(worker_id, task_queue, messages, reply_queue, dataset_id: str, target_tasks: list[str],
                 message_binary_protocol: bool = True) -> None:
    import os
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    import gymnasium as gym
    import gymnasium_robotics
    import minari
    import numpy as np
    env = None
    try:
        _kitchen_compat()
        gym.register_envs(gymnasium_robotics)
        dataset = minari.load_dataset(dataset_id)
        env = dataset.recover_environment()
        horizon = int(env.spec.max_episode_steps)
        if horizon != MAX_STEPS or tuple(env.action_space.shape) != (ACTION_DIM,):
            raise RuntimeError(f"Kitchen worker spec mismatch: horizon={horizon}, action={env.action_space.shape}")
        messages.put(("ready", worker_id, {"horizon": horizon, "action_shape": list(env.action_space.shape)}))
        request_counter = 0
        while True:
            task = task_queue.get()
            if task is None:
                break
            try:
                seed = int(task["seed"])
                observation, _ = env.reset(seed=seed)
                if not isinstance(observation, dict) or np.asarray(observation.get("observation")).shape != (OBS_DIM,):
                    raise RuntimeError(f"reset observation mismatch: {type(observation)}, {getattr(observation, 'keys', lambda: [])()}")
                first = np.asarray(observation["observation"], dtype=np.float64).reshape(OBS_DIM)
                reset_diff = None
                if task.get("compare_initial", False):
                    first_episode = next(iter(dataset.iterate_episodes()))
                    expected = np.asarray(first_episode.observations["observation"][0], dtype=np.float64).reshape(OBS_DIM)
                    reset_diff = float(np.max(np.abs(first - expected)))
                goals = {key: None for key in target_tasks}
                statuses = _target_status(observation, target_tasks)
                for key, done in statuses.items():
                    if done: goals[key] = 0
                success = bool(all(statuses.values()))
                success_frame = 0 if success else None
                frames = decisions = 0
                selection_trace, action_trace = [], []
                capture_action_trace = bool(task.get("capture_action_trace", False))
                capture_state = bool(task.get("capture_integration_state", False))
                frame_limit = int(task.get("max_frames", MAX_STEPS))
                done = False
                while not done and frames < frame_limit:
                    request_id = (worker_id, request_counter)
                    request_counter += 1
                    payload = _typed_f64(first)
                    messages.put(("action_request", worker_id, request_id, str(task["eval_id"]), seed,
                                  decisions, payload if message_binary_protocol else first))
                    try:
                        reply = reply_queue.get(timeout=180.0)
                    except queue.Empty as exc:
                        raise TimeoutError("no action response from coordinator in 180 seconds") from exc
                    if reply[0] != request_id or reply[1] != "ok":
                        raise RuntimeError(f"coordinator response mismatch/error: {reply[:2]}")
                    actions = _decode_f64(reply[2], (EXEC_DIM,)).reshape(EXEC_HORIZON, ACTION_DIM)
                    if reply[3] is not None: selection_trace.append(reply[3])
                    decisions += 1
                    for action in actions:
                        if done or frames >= frame_limit: break
                        if capture_action_trace: action_trace.append(action.copy())
                        observation, reward, terminated, truncated, info = env.step(action.astype(env.action_space.dtype, copy=False))
                        frames += 1
                        statuses = _target_status(observation, target_tasks)
                        for key, value in statuses.items():
                            if value and goals[key] is None: goals[key] = frames
                        if all(statuses.values()) and success_frame is None:
                            success = True; success_frame = frames
                        done = bool(terminated or truncated)
                        first = np.asarray(observation["observation"], dtype=np.float64).reshape(OBS_DIM)
                all_frames = [value for value in goals.values() if value is not None]
                goals_280 = {key: (value if value is not None and value <= SCORE_CUTOFF else None)
                             for key, value in goals.items()}
                success_280 = bool(success_frame is not None and success_frame <= SCORE_CUTOFF)
                result = {**task, "success": bool(success), "success_frame": success_frame,
                          "length": int(frames), "decision_count": int(decisions),
                          "goal_first_frames": goals, "score": len(all_frames),
                          "normalized_score": len(all_frames) * 25.0,
                          "success_280": success_280, "goal_first_frames_280": goals_280,
                          "score_280": sum(value is not None for value in goals_280.values()),
                          "normalized_score_280": sum(value is not None for value in goals_280.values()) * 25.0,
                          "reset_observation_max_abs_difference": reset_diff,
                          "final_integration_state": _integration_state(env).tolist() if capture_state else None,
                          "action_trace": np.asarray(action_trace, dtype=np.float64).reshape(-1).tolist() if capture_action_trace else None,
                          "selection_trace": selection_trace, "worker_id": worker_id}
                messages.put(("task_done", worker_id, result))
            except BaseException as exc:
                messages.put(("task_error", worker_id, {"task": task, "error_type": type(exc).__name__,
                                                           "error": str(exc), "traceback": traceback.format_exc()}))
                break
    except BaseException as exc:
        messages.put(("worker_error", worker_id, {"error_type": type(exc).__name__, "error": str(exc),
                                                    "traceback": traceback.format_exc()}))
    finally:
        if env is not None:
            try: env.close()
            except Exception: pass
        messages.put(("stopped", worker_id, None))


def _memory_monitor(stop: threading.Event, pids: list[int], records: list[dict]) -> None:
    import psutil
    processes = []
    for pid in pids:
        try: processes.append(psutil.Process(pid))
        except psutil.Error: processes.append(None)
    while True:
        for i, proc in enumerate(processes):
            if proc is None: continue
            try:
                mem = proc.memory_full_info()
                records[i]["max_pss_bytes"] = max(records[i]["max_pss_bytes"], int(mem.pss))
                records[i]["max_rss_bytes"] = max(records[i]["max_rss_bytes"], int(mem.rss))
            except psutil.Error: pass
        if stop.wait(1.0): return


def _read_cache() -> dict:
    import numpy as np
    cache = EVAL / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache / "support.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("dataset_sha256") != DATASET_HASH:
            raise RuntimeError("support cache dataset hash mismatch")
        return meta
    obs = np.load(TRAIN / "observations.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(TRAIN / "actions.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(TRAIN / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    demo = np.load(TRAIN / "source_demo.npy", mmap_mode="r", allow_pickle=False)
    n = len(obs)
    chunk_path = cache / "action_chunks.npy"
    chunks = np.lib.format.open_memmap(chunk_path, mode="w+", dtype=np.float32, shape=(n, EXEC_DIM))
    for lo_raw, hi_raw in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        local = np.arange(hi - lo, dtype=np.int64)[:, None]
        ids = np.minimum(local + np.arange(EXEC_HORIZON, dtype=np.int64)[None, :], hi - lo - 1)
        chunks[lo:hi] = np.asarray(actions[lo:hi][ids], dtype=np.float32).reshape(hi - lo, EXEC_DIM)
    chunks.flush()
    obs_mean = np.mean(np.asarray(obs, dtype=np.float64), axis=0)
    obs_std = np.std(np.asarray(obs, dtype=np.float64), axis=0)
    active = np.flatnonzero(obs_std >= 1e-8)
    action_std = np.std(np.asarray(chunks, dtype=np.float64), axis=0)
    action_std[action_std < 1e-8] = 1.0
    obs32_path = cache / "observations_z32.npy"
    obs64_path = cache / "observations_z64.npy"
    z32 = np.lib.format.open_memmap(obs32_path, mode="w+", dtype=np.float32, shape=(n, len(active)))
    z64 = np.lib.format.open_memmap(obs64_path, mode="w+", dtype=np.float64, shape=(n, len(active)))
    for lo in range(0, n, 4096):
        hi = min(n, lo + 4096)
        z = (np.asarray(obs[lo:hi], dtype=np.float64)[:, active] - obs_mean[active]) / obs_std[active]
        z64[lo:hi] = z; z32[lo:hi] = z.astype(np.float32)
    z32.flush(); z64.flush()
    meta = {"dataset_sha256": DATASET_HASH, "dataset_id": DATASET_ID, "rows": n,
            "demo_count": int(len(offsets) - 1), "observation_dim": OBS_DIM,
            "observation_mean": obs_mean.tolist(), "observation_std": obs_std.tolist(),
            "active_dimensions": active.tolist(), "excluded_dimensions": np.flatnonzero(obs_std < 1e-8).tolist(),
            "action_chunk_std": action_std.tolist(), "action_chunk_rule": "five actions, clipped to retained episode end",
            "files": {"action_chunks": str(chunk_path), "observations_z32": str(obs32_path),
                      "observations_z64": str(obs64_path), "source_demo": str(TRAIN / "source_demo.npy")}}
    _write(meta_path, meta)
    return meta


class _GpuSearch:
    def __init__(self, meta: dict):
        import jax
        import jax.numpy as jnp
        import numpy as np
        self.meta = meta
        self.z32 = np.load(meta["files"]["observations_z32"], mmap_mode="r", allow_pickle=False)
        self.z64 = np.load(meta["files"]["observations_z64"], mmap_mode="r", allow_pickle=False)
        self.chunks = np.load(meta["files"]["action_chunks"], mmap_mode="r", allow_pickle=False)
        self.demo = np.load(meta["files"]["source_demo"], mmap_mode="r", allow_pickle=False)
        self.device_obs = jax.device_put(jnp.asarray(self.z32, dtype=jnp.float32))
        self.norm = jnp.sum(self.device_obs * self.device_obs, axis=1)
        self.device_demo = jax.device_put(jnp.asarray(self.demo, dtype=jnp.int32))
        device_obs, norm, device_demo = self.device_obs, self.norm, self.device_demo
        @jax.jit
        def top512(query, excluded):
            qnorm = jnp.sum(query * query, axis=1, keepdims=True)
            d2 = jnp.maximum(qnorm + norm[None, :] - 2.0 * (query @ device_obs.T), 0.0)
            d2 = jnp.where((excluded[:, None] >= 0) & (device_demo[None, :] == excluded[:, None]), jnp.inf, d2)
            _, ids = jax.lax.top_k(-d2, TOP512)
            return ids
        self._top512 = top512
        jax.block_until_ready(self.norm)

    def query(self, raw_observation, excluded_demo=None):
        import jax
        import jax.numpy as jnp
        import numpy as np
        raw = np.asarray(raw_observation, dtype=np.float64).reshape(-1, OBS_DIM)
        mean = np.asarray(self.meta["observation_mean"], dtype=np.float64)
        std = np.asarray(self.meta["observation_std"], dtype=np.float64)
        active = np.asarray(self.meta["active_dimensions"], dtype=np.int64)
        q64 = (raw[:, active] - mean[active]) / std[active]
        q32 = q64.astype(np.float32)
        if excluded_demo is None: excluded = np.full(len(raw), -1, dtype=np.int32)
        else: excluded = np.asarray(excluded_demo, dtype=np.int32).reshape(len(raw))
        candidates = np.asarray(jax.device_get(self._top512(jnp.asarray(q32), jnp.asarray(excluded))), dtype=np.int64)
        refs = np.asarray(self.z64[candidates], dtype=np.float64)
        delta = refs - q64[:, None, :]
        d2 = np.sum(delta * delta, axis=-1)
        if excluded_demo is not None:
            demos = np.asarray(self.demo[candidates], dtype=np.int32)
            d2[demos == excluded[:, None]] = np.inf
        idx = np.empty((len(raw), NEAREST), dtype=np.int64)
        dist = np.empty((len(raw), NEAREST), dtype=np.float64)
        for row in range(len(raw)):
            order = np.lexsort((candidates[row], d2[row]))[:NEAREST]
            idx[row] = candidates[row, order]
            dist[row] = np.sqrt(d2[row, order])
        return idx, dist


def _support(query_obs, proposals, search: _GpuSearch, action_std):
    import numpy as np
    nearest, _ = search.query(query_obs)
    rows = nearest.reshape(-1)
    refs = np.asarray(search.chunks[rows], dtype=np.float64)
    prefix = np.asarray(proposals, dtype=np.float64).reshape(N, ACTOR_DIM)[:, :EXEC_DIM]
    std = np.asarray(action_std, dtype=np.float64).reshape(EXEC_DIM)
    delta = (prefix[:, None, :] - refs[None, :, :]) / std
    distances = np.sqrt(np.sum(delta * delta, axis=-1))
    best = np.argmin(distances, axis=1)
    return distances[np.arange(N), best].astype(np.float32), rows[best]


def _advantages(offsets, costs):
    import numpy as np
    cost = np.asarray(costs, dtype=np.float64)
    a = np.zeros(len(cost), dtype=np.float64)
    end = np.empty(len(cost), dtype=np.int64)
    for lo_raw, hi_raw in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        row = np.arange(lo, hi, dtype=np.int64)
        endpoint = np.minimum(row + EXEC_HORIZON, hi - 1)
        end[lo:hi] = endpoint
        c, ce = cost[row], cost[endpoint]
        finite = np.isfinite(c) & np.isfinite(ce)
        values = np.zeros(len(row), dtype=np.float64)
        values[finite] = c[finite] - ((endpoint[finite] - row[finite]) + ce[finite])
        values[np.isfinite(c) & ~np.isfinite(ce)] = -np.inf
        a[lo:hi] = values
    return a, end


def _choose(vprime, support, advantage, proposals, previous):
    import numpy as np
    top = np.argsort(-np.asarray(vprime), kind="stable")[:M]
    eligible = [int(i) for i in top if float(support[i]) <= float(TAU)]
    if not eligible:
        return int(top[int(np.argmax(np.asarray(vprime)[top]))]), "a"
    best = max(float(advantage[i]) for i in eligible)
    tied = [i for i in eligible if float(advantage[i]) == best or abs(float(advantage[i]) - best) < 1e-6]
    if len(tied) == 1: return tied[0], "b"
    if previous is not None:
        rho = np.power(RHO, np.arange(11, dtype=np.float64))
        losses = {}
        prev_suffix = np.asarray(previous, dtype=np.float64).reshape(ACTOR_HORIZON, ACTION_DIM)[EXEC_HORIZON:]
        for i in tied:
            current = np.asarray(proposals[i], dtype=np.float64).reshape(ACTOR_HORIZON, ACTION_DIM)[:11]
            losses[i] = float(np.sum(rho[:, None] * (current - prev_suffix) ** 2))
        return min(tied, key=lambda i: (losses[i], i)), "c"
    return int(tied[int(np.argmax(np.asarray(vprime)[tied]))]), "d"


def _run_calibration() -> dict:
    import jax
    import numpy as np
    meta = _read_cache()
    search = _GpuSearch(meta)
    gpu = _gpu("calib")
    if not gpu["passed"]: raise RuntimeError(f"calibration GPU check failed: {gpu}")
    obs = np.load(TRAIN / "observations.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(TRAIN / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    demo = np.load(TRAIN / "source_demo.npy", mmap_mode="r", allow_pickle=False)
    chunks = np.load(meta["files"]["action_chunks"], mmap_mode="r", allow_pickle=False)
    output_path = EVAL / "cache/self_u.npy"
    if output_path.exists(): raise FileExistsError(f"refusing to overwrite {output_path}")
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32, shape=(len(obs),))
    action_std = np.asarray(meta["action_chunk_std"], dtype=np.float64)
    for begin in range(0, len(obs), 32):
        end = min(begin + 32, len(obs))
        rows, _ = search.query(np.asarray(obs[begin:end], dtype=np.float64), excluded_demo=np.asarray(demo[begin:end]))
        ref = np.asarray(chunks[rows], dtype=np.float64)
        own = np.asarray(chunks[begin:end], dtype=np.float64)
        dist = np.sqrt(np.sum(((own[:, None, :] - ref) / action_std) ** 2, axis=-1))
        output[begin:end] = np.min(dist, axis=1).astype(np.float32)
    output.flush()
    q = np.quantile(np.asarray(output), [0.5, 0.9, 0.99]).astype(np.float64)
    record = {"passed": bool(np.all(np.isfinite(q)) and q[1] > 0), "rows": len(obs),
              "tau": float(q[1]), "self_u_p50": float(q[0]), "self_u_p90": float(q[1]),
              "self_u_p99": float(q[2]), "observation_dim": OBS_DIM,
              "active_dimensions": meta["active_dimensions"], "excluded_dimensions": meta["excluded_dimensions"],
              "topk_gpu_float32": TOP512, "refinement_float64": NEAREST,
              "same_demo_excluded": True, "self_u_path": str(output_path), "gpu": gpu}
    _write(EVAL / "calib.json", record)
    global TAU
    TAU = record["tau"]
    jax.clear_caches()
    return record


def _start_kitchen_worker(proc) -> None:
    site_packages = (KITCHEN_PY.resolve().parents[1] / "lib"
                     / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")
    if not site_packages.is_dir():
        raise FileNotFoundError(f"Kitchen environment site-packages not found: {site_packages}")
    parent_path = sys.path[:]
    try:
        sys.path.insert(0, str(site_packages))
        proc.start()
    finally:
        sys.path[:] = parent_path


def _env_probe(compare_data: bool = True) -> dict:
    import numpy as np
    ctx = mp.get_context("spawn")
    task_q, msg_q, reply_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=_worker_main, args=(0, task_q, msg_q, reply_q, DATASET_ID,
                                                json.loads((RAW / "metadata.json").read_text())["target_tasks"]))
    mp.set_executable(str(KITCHEN_PY))
    _start_kitchen_worker(proc)
    ready = None
    try:
        while ready is None:
            msg = msg_q.get(timeout=180)
            if msg[0] == "ready": ready = msg[2]
            elif msg[0] == "worker_error": raise RuntimeError(json.dumps(msg[2]))
        task_q.put({"eval_id": "E0", "seed": 0, "max_frames": 0, "compare_initial": True})
        task_q.put(None)
        while True:
            msg = msg_q.get(timeout=180)
            if msg[0] == "task_done": result = msg[2]; break
            if msg[0] == "task_error": raise RuntimeError(json.dumps(msg[2]))
        proc.join(timeout=30)
        first = np.load(RAW / "observations.npy", mmap_mode="r", allow_pickle=False)[0]
        diff = result.get("reset_observation_max_abs_difference")
        return {"ready": ready, "action_dim": ACTION_DIM, "reset_observation_shape": [OBS_DIM],
                "first_observation_max_abs_difference": diff, "dataset_first_observation_shape": list(first.shape),
                "passed": bool(ready and ready.get("horizon") == MAX_STEPS and diff is not None and math.isfinite(diff))}
    finally:
        if proc.is_alive(): proc.terminate()
        proc.join(timeout=10)
        task_q.close(); msg_q.close(); reply_q.close()


def _load_training(mode: str):
    import numpy as np
    import flax
    import jax
    from ml_collections import ConfigDict
    from agents.dqc import DQCAgent
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent
    mode_file = TRAIN / ("bc_training.json" if mode == "BC" else "graph_training.json")
    train_record = json.loads(mode_file.read_text())
    run_dir = Path(train_record["run_dir"])
    flags = json.loads((run_dir / "flags.json").read_text())
    cfg = ConfigDict(flags["agent"])
    fields = {key: np.load(TRAIN / f"{key}.npy", mmap_mode="r", allow_pickle=False)
              for key in ("observations", "actions", "masks", "terminals", "valids")}
    fields["rewards"] = np.zeros(len(fields["actions"]), dtype=np.float32)
    if mode == "GRAPH":
        for key, file in (("bc_weight", "gsr_retrieval_weights.npy"), ("graph_target", "graph_targets.npy"),
                          ("graph_target_valid", "graph_target_valid.npy"),
                          ("graph_target_loss_mask", "graph_target_loss_mask.npy")):
            fields[key] = np.load(TRAIN / file, mmap_mode="r", allow_pickle=False)
    data = Dataset.create(**fields)
    sampler = CSingleDataset(data, cfg, robomimic_absorbing_goals=True)
    sample = sampler.sample(1, idxs=np.asarray([int(data.valid_idxs[0])], dtype=np.int64))
    template = DQCAgent.create(0, sample, cfg)
    return {"cfg": cfg, "data": data, "sampler": sampler, "template": template,
            "run_dir": run_dir, "restore": restore_agent, "flax": flax, "jax": jax}


def _load_agents(specs: list[dict], *, gpu_stage: str) -> dict:
    import flax
    import jax
    import numpy as np
    from utils.flax_utils import restore_agent
    needed_bc = sorted({int(s["step"]) for s in specs if s["condition"] == "BC"})
    needed_graph = sorted({int(s["step"]) for s in specs if s["condition"] in ("GSR", "GC")})
    result = {}
    if needed_bc:
        ctx = _load_training("BC")
        for step in needed_bc:
            agent = restore_agent(ctx["template"], str(ctx["run_dir"]), step)
            result[("BC", step)] = {"agent": agent, "condition": "BC", "step": step,
                                     "checkpoint_sha256": _sha(ctx["run_dir"] / f"params_{step}.pkl")}
        del ctx
    if needed_graph:
        ctx = _load_training("GRAPH")
        critic_agent = restore_agent(ctx["template"], str(ctx["run_dir"]), 300_000)
        critic_params = flax.core.unfreeze(critic_agent.network.params)
        modules = {k: critic_params[k] for k in ("modules_action_critic", "modules_target_action_critic")
                   if k in critic_params}
        critic_hash = _tree_sha(modules["modules_action_critic"])
        for step in needed_graph:
            actor = restore_agent(ctx["template"], str(ctx["run_dir"]), step)
            actor_params = flax.core.unfreeze(actor.network.params)
            actor_params.update(modules)
            if isinstance(actor.network.params, flax.core.FrozenDict): actor_params = flax.core.freeze(actor_params)
            actor = actor.replace(network=actor.network.replace(params=jax.device_put(actor_params)),
                                  ema_actor_params=jax.device_put(actor.ema_actor_params))
            jax.block_until_ready(actor.ema_actor_params)
            actor_hash = _sha(ctx["run_dir"] / f"params_{step}.pkl")
            for condition in ("GSR", "GC"):
                if any(s["condition"] == condition and int(s["step"]) == step for s in specs):
                    result[(condition, step)] = {"agent": actor, "condition": condition, "step": step,
                                                 "checkpoint_sha256": actor_hash,
                                                 "critic_checkpoint_step": 300000,
                                                 "critic_sha256": critic_hash}
        del ctx, critic_agent
    devices = [str(device) for device in jax.devices()]
    if not any("gpu" in x.lower() or "cuda" in x.lower() for x in devices):
        raise RuntimeError(f"GPU backend not active for {gpu_stage}: {devices}")
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
                         capture_output=True, text=True, check=False)
    pids = [line.strip() for line in gpu.stdout.splitlines()[1:] if line.strip()]
    if gpu.returncode != 0 or pids != [f"{os.getpid()}, {Path(sys.argv[0]).name}, [N/A]"]:
        # NVIDIA process formatting varies; require that a compute process is present and ours is represented.
        if not any(str(os.getpid()) in line for line in pids):
            raise RuntimeError(f"coordinator GPU process missing after startup: {gpu.stdout}")
        others = [line for line in pids if str(os.getpid()) not in line]
        if others: raise RuntimeError(f"other GPU compute processes detected: {others}")
    return result


def _search_context() -> dict:
    import numpy as np
    global TAU
    calib = json.loads((EVAL / "calib.json").read_text())
    if not calib.get("passed"): raise RuntimeError("Kitchen tau calibration has not passed")
    TAU = float(calib["tau"])
    meta = _read_cache()
    search = _GpuSearch(meta)
    offsets = np.load(TRAIN / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(TRAIN / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    advantages, end = _advantages(offsets, costs)
    return {"meta": meta, "search": search, "advantages": advantages,
            "action_std": np.asarray(meta["action_chunk_std"], dtype=np.float64),
            "tau": TAU, "end_rows": end}


def _actor_action(actor_info: dict, observation, seed: int, decision: int,
                  eval_id: str, support: dict | None, states: dict):
    import jax
    import jax.numpy as jnp
    import numpy as np
    agent = actor_info["agent"]
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
    obs = jnp.asarray(observation, dtype=jnp.float32).reshape(1, OBS_DIM)
    start = time.perf_counter()
    condition = actor_info["condition"]
    if condition in ("BC", "GSR"):
        sample_key = jax.random.split(key, 1)[0]
        noise = jax.random.normal(sample_key, (1, ACTOR_DIM), dtype=jnp.float32)
        actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
        full = agent.compute_flow_actions(obs, noise, actor_params=actor_params)
        actions = np.asarray(jax.device_get(full), dtype=np.float32).reshape(ACTOR_DIM)
        return actions[:EXEC_DIM].astype(np.float64), time.perf_counter() - start, None
    selected, prefixes, scores, _, proposals = agent.sample_actions_with_scores_and_proposals(
        obs, goals=None, seed=key, best_of_n_override=N)
    scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(N)
    proposals = np.asarray(jax.device_get(proposals), dtype=np.float32).reshape(N, ACTOR_DIM)
    u, nearest_rows = _support(observation, proposals, support["search"], support["action_std"])
    advantages = support["advantages"][nearest_rows].astype(np.float64)
    from scipy.special import expit
    vprime = expit(scores.astype(np.float64)) - LAMBDA * np.maximum(0.0, u.astype(np.float64) - float(TAU))
    state_key = (str(eval_id), int(seed))
    previous = states.get(state_key)
    index, stage = _choose(vprime, u, advantages, proposals, previous)
    argmax = int(np.argmax(vprime))
    choice = {"decision": int(decision), "stage": stage, "selected_index": int(index),
              "argmax_vprime_index": argmax, "selected_differs_from_argmax": bool(index != argmax),
              "selected_score": float(scores[index]), "selected_u": float(u[index]),
              "selected_A": float(advantages[index]), "selected_u_top10pct": bool(u[index] >= np.quantile(u, .9)),
              "scores": [float(x) for x in scores], "u": [float(x) for x in u],
              "A": [float(x) for x in advantages], "Vprime": [float(x) for x in vprime],
              "selected_index": int(index), "tau": float(TAU)}
    states[state_key] = proposals[index].copy()
    return proposals[index, :EXEC_DIM].astype(np.float64), time.perf_counter() - start, choice


def _run_tasks(agents: dict, tasks: list[dict], workers: int, support: dict | None, on_result=None):
    import numpy as np
    if workers < 1: raise ValueError(f"worker count must be positive: {workers}")
    context = mp.get_context("spawn")
    mp.set_executable(str(KITCHEN_PY))
    task_q, messages = context.Queue(), context.Queue()
    reply_qs = [context.Queue() for _ in range(workers)]
    target_tasks = json.loads((RAW / "metadata.json").read_text())["target_tasks"]
    processes = [context.Process(target=_worker_main, args=(wid, task_q, messages, reply_qs[wid], DATASET_ID, target_tasks),
                                 name=f"v21k-kitchen-worker-{wid}") for wid in range(workers)]
    old_env = {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS", "OMP_NUM_THREADS",
                                                    "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    try:
        for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
                           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items(): os.environ[key] = value
        for p in processes: _start_kitchen_worker(p)
    finally:
        for key, value in old_env.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value
    worker_memory = [{"worker_id": i, "max_pss_bytes": 0, "max_rss_bytes": 0} for i in range(workers)]
    stop = threading.Event()
    monitor = threading.Thread(target=_memory_monitor, args=(stop, [p.pid for p in processes], worker_memory), daemon=True)
    monitor.start()
    ready = set()
    results = []
    inference_seconds = 0.0
    states = {}
    task_by_key = {(str(row["eval_id"]), int(row["seed"])): row for row in tasks}
    try:
        while len(ready) < workers:
            msg = messages.get(timeout=180)
            if msg[0] == "ready": ready.add(int(msg[1]))
            elif msg[0] == "worker_error": raise RuntimeError(json.dumps(msg[2]))
        for task in tasks: task_q.put(task)
        for _ in processes: task_q.put(None)
        stopped = set()
        while len(stopped) < workers:
            msg = messages.get(timeout=180)
            kind, worker_id, payload = msg[:3]
            if kind == "action_request":
                _, _, request, eval_id, seed, decision, obs_payload = msg
                try:
                    obs = _decode_f64(obs_payload, (OBS_DIM,))
                    key = (eval_id, int(seed))
                    if key not in task_by_key: raise KeyError(f"unknown evaluation {key}")
                    spec = task_by_key[key]
                    actor = agents[(spec["condition"], int(spec["step"]))]
                    action, elapsed, selected = _actor_action(actor, obs, int(seed), int(decision), eval_id, support, states)
                    inference_seconds += elapsed
                    reply_qs[worker_id].put((request, "ok", _typed_f64(action), selected))
                except BaseException as exc:
                    reply_qs[worker_id].put((request, "error", f"{type(exc).__name__}: {exc}", None))
            elif kind == "task_done":
                if on_result is not None:
                    on_result(payload)
                results.append(payload)
                states.pop((str(payload["eval_id"]), int(payload["seed"])), None)
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
            elif kind == "stopped": stopped.add(int(worker_id))
        for p in processes: p.join(timeout=30)
        bad = [(p.name, p.exitcode) for p in processes if p.exitcode != 0]
        if bad: raise RuntimeError(f"worker exit codes: {bad}")
        if len(results) != len(tasks): raise RuntimeError(f"worker result count {len(results)}/{len(tasks)}")
        return results, worker_memory, inference_seconds
    finally:
        stop.set(); monitor.join(timeout=5)
        for p in processes:
            if p.is_alive(): p.terminate()
        for p in processes: p.join(timeout=10)
        task_q.close(); messages.close()
        for q in reply_qs: q.close()


def _p0() -> dict:
    import math
    import psutil
    started = time.perf_counter()
    specs = [{"condition": cond, "step": step, "eval_id": f"{cond}-{step}"}
             for cond in ("BC", "GSR", "GC") for step in STEPS]
    agents = _load_agents(specs, gpu_stage="p0")
    support = _search_context()
    main_pss = int(psutil.Process().memory_full_info().pss)
    probes = [{"eval_id": "P0-B0", "condition": "BC", "step": 50_000, "seed": 9100, "max_frames": 0},
              {"eval_id": "P0-G0", "condition": "GC", "step": 50_000, "seed": 9101, "max_frames": 0}]
    results, worker_memory, inference = _run_tasks(agents, probes, 2, support)
    pw = max((int(row["max_pss_bytes"]) for row in worker_memory), default=0)
    cap = int(os.environ["V21K_MEMORY_CAP_BYTES"])
    physical = psutil.cpu_count(logical=False)
    workers = min(int(physical) - 2, math.floor((0.7 * cap - main_pss) / pw)) if physical and pw else 0
    passed = bool(physical and physical > 2 and pw > 0 and workers >= 1 and len(results) == 2)
    record = {"passed": passed, "P_main_bytes": main_pss, "P_w_bytes": pw,
              "physical_cores": physical, "W": workers, "memory_cap_bytes": cap,
              "formula": "min(physical_cores - 2, floor((0.7*MemoryMax - P_main)/P_w))",
              "probe_workers": 2, "probe_episode_frames": 0,
              "max_worker_pss_bytes": max((int(x["max_pss_bytes"]) for x in worker_memory), default=0),
              "elapsed_seconds": time.perf_counter() - started,
              "GPU_compute_processes": _gpu("p0")["compute_processes"]}
    _write(EVAL / "p0.json", record)
    return record


def _episode_path(stage: str) -> Path:
    return EVAL / stage / "episodes.jsonl"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file(): return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_jsonable(row), sort_keys=True, allow_nan=False) + "\n")
        stream.flush(); os.fsync(stream.fileno())


def _specs_screen() -> list[dict]:
    return [{"condition": condition, "run": "BC" if condition == "BC" else "GRAPH", "step": step,
             "eval_id": f"{condition}-{step}", "n": N if condition == "GC" else 1}
            for condition in ("BC", "GSR", "GC") for step in STEPS]


def _run_eval_stage(stage: str, workers: int, specs: list[dict], seeds: tuple[int, ...]) -> dict:
    started = time.perf_counter()
    agents = _load_agents(specs, gpu_stage=stage)
    support = _search_context()
    path = _episode_path(stage)
    existing = {(str(row["eval_id"]), int(row["seed"])) for row in _read_jsonl(path)}
    expected = {(str(spec["eval_id"]), int(seed)) for spec in specs for seed in seeds}
    tasks = [{"eval_id": spec["eval_id"], "condition": spec["condition"], "run": spec["run"],
              "step": int(spec["step"]), "n": int(spec.get("n", 1)), "seed": int(seed),
              "W": workers, "max_frames": MAX_STEPS,
              "checkpoint_sha256": agents[(spec["condition"], int(spec["step"]))]["checkpoint_sha256"],
              "critic_checkpoint_step": 300_000 if spec["condition"] == "GC" else None,
              "critic_sha256": agents[(spec["condition"], int(spec["step"]))].get("critic_sha256")}
             for spec in specs for seed in seeds if (str(spec["eval_id"]), int(seed)) not in existing]
    def persist(result):
        result.pop("action_trace", None); result.pop("final_integration_state", None)
        _append_jsonl(path, result)
    results, worker_memory, inference = _run_tasks(agents, tasks, workers, support, on_result=persist)
    got = {(str(row["eval_id"]), int(row["seed"])) for row in _read_jsonl(path)}
    if not expected.issubset(got): raise RuntimeError(f"episode records incomplete: {len(got)}/{len(expected)}")
    wall = time.perf_counter() - started
    total_eps = len(expected)
    worker_pss = max((int(x["max_pss_bytes"]) for x in worker_memory), default=0)
    record = {"passed": True, "stage": stage, "expected_episodes": total_eps,
              "new_episodes": len(results), "resumed_episodes": total_eps - len(results),
              "W": workers, "wall_seconds": wall, "episodes_per_second": total_eps / wall if wall else None,
              "inference_seconds": inference, "inference_occupancy": inference / wall if wall else None,
              "max_worker_pss_bytes": worker_pss, "max_worker_rss_bytes_record_only": max(
                  (int(x["max_rss_bytes"]) for x in worker_memory), default=0),
              "worker_memory": worker_memory, "jsonl": str(path), "memory_cap_bytes": int(os.environ["V21K_MEMORY_CAP_BYTES"]),
              "gpu": _gpu(stage)}
    _write(EVAL / stage / "resources.json", record)
    return record


def _select() -> dict:
    rows = _read_jsonl(_episode_path("screen"))
    selected = {}
    summaries = {}
    for condition in ("BC", "GSR", "GC"):
        checkpoints = []
        for step in STEPS:
            eval_id = f"{condition}-{step}"
            matched = [row for row in rows if row["eval_id"] == eval_id]
            if len(matched) != 50 or {int(row["seed"]) for row in matched} != set(SCREEN_SEEDS):
                raise RuntimeError(f"screen results incomplete for {eval_id}: {len(matched)}")
            n = len(matched)
            score = sum(float(r["normalized_score"]) for r in matched) / n
            score280 = sum(float(r["normalized_score_280"]) for r in matched) / n
            success = sum(bool(r["success"]) for r in matched) / n
            success280 = sum(bool(r["success_280"]) for r in matched) / n
            goals = json.loads((RAW / "metadata.json").read_text())["target_tasks"]
            goal_rates = {goal: sum(r["goal_first_frames"].get(goal) is not None for r in matched) / n for goal in goals}
            checkpoints.append({"condition": condition, "step": step, "episodes": n,
                                "normalized_score_mean": score, "success_rate": success,
                                "normalized_score_280_mean": score280, "success_280_rate": success280,
                                "goal_completion_rates": goal_rates})
        ranked = sorted(checkpoints, key=lambda r: (r["normalized_score_mean"], r["step"]), reverse=True)
        for row in checkpoints: row["selected"] = row["step"] in {r["step"] for r in ranked[:3]}
        selected[condition] = [int(r["step"]) for r in ranked[:3]]
        summaries[condition] = {"checkpoints": checkpoints, "top3": ranked[:3]}
    result = {"passed": True, "selection_metric": "mean normalized score (mean completed goals * 25)",
              "tie_break": "later checkpoint step", "conditions": summaries, "selected_steps": selected}
    _write(EVAL / "screen/selection.json", result)
    return result


def _p1(workers: int) -> dict:
    import numpy as np
    started = time.perf_counter()
    specs = [{"condition": "BC", "run": "BC", "step": 50_000, "eval_id": "P1-BC-50000", "n": 1},
             {"condition": "GC", "run": "GRAPH", "step": 50_000, "eval_id": "P1-GC-50000", "n": N}]
    # P1-only identifiers map to the corresponding trained checkpoints while preserving a dedicated RNG key id.
    base_specs = [{"condition": row["condition"], "run": row["run"], "step": row["step"],
                   "eval_id": row["eval_id"]} for row in specs]
    agents = _load_agents(base_specs, gpu_stage="p1")
    support = _search_context()
    tasks = [{**spec, "seed": seed, "max_frames": MAX_STEPS, "capture_action_trace": True,
              "capture_integration_state": True, "checkpoint_sha256": agents[(spec["condition"], spec["step"])]["checkpoint_sha256"]}
             for spec in specs for seed in range(4)]
    # Sequential and W-worker evaluation use the same restored agents and state-keyed keys.
    seq_start = time.perf_counter(); seq, seq_mem, seq_inf = _run_tasks(agents, tasks, 1, support); seq_wall = time.perf_counter() - seq_start
    par_start = time.perf_counter(); par, par_mem, par_inf = _run_tasks(agents, tasks, workers, support); par_wall = time.perf_counter() - par_start
    a = {(r["eval_id"], int(r["seed"])): r for r in seq}
    b = {(r["eval_id"], int(r["seed"])): r for r in par}
    comparisons = []
    for key in sorted(a):
        left, right = a[key], b[key]
        lt, rt = left["selection_trace"], right["selection_trace"]
        selector_equal = [(x["decision"], x["selected_index"], x["stage"]) for x in lt] == [
            (x["decision"], x["selected_index"], x["stage"]) for x in rt]
        left_actions, right_actions = left["action_trace"], right["action_trace"]
        action_diff = (max((abs(x-y) for x,y in zip(left_actions,right_actions)), default=0.0)
                       if len(left_actions) == len(right_actions) else None)
        left_state, right_state = left["final_integration_state"], right["final_integration_state"]
        state_diff = (max((abs(x-y) for x,y in zip(left_state,right_state)), default=0.0)
                      if left_state is not None and right_state is not None and len(left_state)==len(right_state) else None)
        passed = bool(left["normalized_score"] == right["normalized_score"] and left["success"] == right["success"]
                      and left["length"] == right["length"] and left["decision_count"] == right["decision_count"]
                      and selector_equal and action_diff == 0.0 and state_diff is not None and state_diff <= 1e-9)
        comparisons.append({"eval_id": key[0], "seed": key[1], "score_equal": left["normalized_score"] == right["normalized_score"],
                            "success_equal": left["success"] == right["success"], "length_equal": left["length"] == right["length"],
                            "decision_count_equal": left["decision_count"] == right["decision_count"],
                            "selection_index_stage_equal": selector_equal, "action_max_abs_diff": action_diff,
                            "final_integration_state_max_abs_diff": state_diff, "passed": passed})
    record = {"passed": len(comparisons) == 8 and all(row["passed"] for row in comparisons),
              "W": workers, "episodes_per_condition": 4, "conditions": ["BC N=1", "Graph Critic N=32"],
              "sequential_wall_seconds": seq_wall, "parallel_wall_seconds": par_wall,
              "sequential_inference_seconds": seq_inf, "parallel_inference_seconds": par_inf,
              "sequential_worker_memory": seq_mem, "parallel_worker_memory": par_mem,
              "comparisons": comparisons, "elapsed_seconds": time.perf_counter() - started}
    _write(EVAL / "p1.json", record)
    return record


def _e0() -> dict:
    result = _env_probe()
    _write(EVAL / "e0.json", result)
    return result


def _final_specs() -> list[dict]:
    selection = json.loads((EVAL / "screen/selection.json").read_text())["selected_steps"]
    return [{"condition": condition, "run": "BC" if condition == "BC" else "GRAPH", "step": step,
             "eval_id": f"FINAL-{condition}-{step}", "n": N if condition == "GC" else 1}
            for condition in ("BC", "GSR", "GC") for step in selection[condition]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("e0", "calib", "p0", "p1", "screen", "select", "final"))
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    EVAL.mkdir(parents=True, exist_ok=True)
    if args.stage == "e0": record = _e0()
    elif args.stage == "calib": record = _run_calibration()
    elif args.stage == "p0": record = _p0()
    elif args.stage == "p1":
        if args.workers is None: parser.error("p1 requires --workers")
        record = _p1(args.workers)
    elif args.stage == "screen":
        if args.workers is None: parser.error("screen requires --workers")
        record = _run_eval_stage("screen", args.workers, _specs_screen(), SCREEN_SEEDS)
    elif args.stage == "select": record = _select()
    else:
        if args.workers is None: parser.error("final requires --workers")
        record = _run_eval_stage("final", args.workers, _final_specs(), FINAL_SEEDS)
    print(json.dumps(record, indent=2, sort_keys=True), flush=True)
    return 0 if record.get("passed", False) else 4


if __name__ == "__main__":
    raise SystemExit(main())
