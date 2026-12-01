#!/usr/bin/env python3
"""N=1 BC/GSR Transport WO checkpoint evaluation and parallel gates."""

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

ROOT = Path(os.environ.get("GRAPHCRITIC_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = ROOT / "outputs/robomimic/transport_mh/v21t_gc"
EVAL = OUT / "eval"
DATA = OUT / "data/wo_subset.hdf5"
TARGETS = OUT / "graph/graph_targets.npz"
WEIGHTS = OUT / "graph/gsr_retrieval_weights.npy"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
SCREEN_SEEDS = tuple(range(50))
FINAL_SEEDS = tuple(range(1000, 1050))
EXPECTED_FILE_HASHES = {
    "data/wo_subset.hdf5": "a98392819da8cf4216a44b37da758735cad96aa41a8871b0eff509e2506ee7b5",
    "graph/graph_targets.npz": "a2c76aa3552a8475c7c54ca3c23c4b62f0acca5953d55c040bb0813818076dbc",
    "graph/gsr_retrieval_weights.npy": "36cbc794e7d11389bec613eaf6031662afd00069d48430db3e4d69b23201e73c",
}
RUN_DIRS = {
    "BC": OUT / "runs/BC/seed0/dqc/v21t-gc-transport-wo-bc-s0/sd00020261201_190329",
    "GRAPH": OUT / "runs/GRAPH/seed0/dqc/v21t-gc-transport-wo-graph-s0/sd00020261201_192159",
}
CHECKPOINT_HASHES = {
    "BC": {
        50_000: "12949950c88100c3b27901f125488bbe2d4b43e632c340fb5f7ddf8b79559337",
        100_000: "9aeadc65d8eeb1fbb0d93e388d04dec22225dab5dbaf7d6edf6c22b316a66f22",
        150_000: "8545daf4b33bd85f54ab5ab1d04ebc2d5e5b30f6d89833b6f7f165a6b1da5480",
        200_000: "fce17f2535c75c7b9c39c81ec4dc9c0c36c14b1717df6a613bbfb513b4430b93",
        250_000: "d3204e46b83a20c94809b2d60f3586de61a7e69a6b01c03ad7528a69d91bcdd9",
        300_000: "4749ee48a484963209d740ba7ea4a6edb1c4a01bcd059b929e543ebe8b9d5784",
    },
    "GRAPH": {
        50_000: "79819077afe418c2ef9b72a83bcbe777d2240b1db0015fd0fb3eaa6a773f6358",
        100_000: "8ab56cd062fb8b3b24a222e7ea34224fd51c639d2f8d502e2201a152a4e20d6a",
        150_000: "42c8456a8ddcbf21a70ebdd4ab35f6965395955a01f5a2d8476a3af1f4a2ba69",
        200_000: "4886ed8de0dc64fecd5902d9b00d649fc0a53850fb6f3f7eb2279ad785f558a2",
        250_000: "12e98e514538da072e859915846459aceae318fc0dcce2d42c309346ed983cb2",
        300_000: "1ee20bf3f6529a21c348e748995d059fcaa044c4bacfdc75f8dfdab5553f7b67",
    },
}


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_state() -> dict:
    repos = {
        "root": (ROOT, "v2.1t-gc"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    result = {}
    for name, (repo, expected_branch) in repos.items():
        branch = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
        result[name] = {"path": str(repo), "branch": branch, "expected_branch": expected_branch,
                        "head": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
                        "dirty": dirty, "passed": not dirty and branch == expected_branch}
    return result


def _gpu_snapshot(stage: str, require_self: bool = False) -> dict:
    command = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"]
    raw = subprocess.check_output(command, text=True)
    EVAL.joinpath("logs").mkdir(parents=True, exist_ok=True)
    (EVAL / "logs" / f"{stage}.gpu-during.csv").write_text(raw)
    rows = [line.strip() for line in raw.splitlines()[1:] if line.strip()]
    pids = []
    for row in rows:
        try:
            pids.append(int(row.split(",", 1)[0].strip()))
        except ValueError:
            continue
    own = os.getpid()
    return {"pid": own, "compute_pids": pids, "raw": raw,
            "passed": pids == [own] if require_self else not pids}


def _g0() -> dict:
    repos = _repo_state()
    for name, row in repos.items():
        if not row["passed"]:
            raise RuntimeError(f"starting repository state failed for {name}: {row}")
    root_head = repos["root"]["head"]
    dqc_head = repos["dqc"]["head"]
    for commit, head, label in (("9e3cebe", root_head, "root"), ("978f34a", dqc_head, "DQC")):
        ok = subprocess.run(["git", "-C", str(ROOT if label == "root" else ROOT / "third_party/dqc"),
                             "merge-base", "--is-ancestor", commit, head], check=False).returncode == 0
        if not ok:
            raise RuntimeError(f"required ancestor {commit} missing from {label}")
    expected_pointers = {"third_party/qc": ("d2d6234", "qc"),
                         "third_party/fql": ("e8cd16e", "fql"),
                         "third_party/dqc": ("978f34a", "dqc")}
    pointers = {}
    for path, (prefix, repo_name) in expected_pointers.items():
        actual = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", f"HEAD:{path}"], text=True).strip()
        pointers[path] = {"actual": actual, "expected_prefix": prefix, "passed": actual.startswith(prefix)}
        if not pointers[path]["passed"] or actual != repos[repo_name]["head"]:
            raise RuntimeError(f"submodule pointer mismatch: {path}: {pointers[path]}")
    bench = ROOT / ".pixi/envs/bench/bin/python"
    if not bench.is_file():
        raise RuntimeError(f"bench Python missing: {bench}")
    files = {}
    for rel, expected in EXPECTED_FILE_HASHES.items():
        path = OUT / rel
        actual = _sha256(path) if path.is_file() else None
        files[rel] = {"path": str(path), "sha256": actual, "expected": expected, "passed": actual == expected}
        if actual != expected:
            raise RuntimeError(f"required data hash mismatch or missing: {files[rel]}")
    checkpoints = {}
    for run, run_dir in RUN_DIRS.items():
        flags = run_dir / "flags.json"
        if not flags.is_file():
            raise RuntimeError(f"missing flags: {flags}")
        checkpoints[run] = {}
        for step in STEPS:
            path = run_dir / f"params_{step}.pkl"
            actual = _sha256(path) if path.is_file() else None
            expected = CHECKPOINT_HASHES[run][step]
            checkpoints[run][str(step)] = {"path": str(path), "sha256": actual,
                                           "expected": expected, "passed": actual == expected}
            if actual != expected:
                raise RuntimeError(f"required checkpoint hash mismatch or missing: {checkpoints[run][str(step)]}")
    from third_party.dqc.utils.robomimic import make_robomimic_env
    env = make_robomimic_env("transport", seed=0, dataset_type="mh", dataset_path=str(DATA))
    try:
        horizon = int(env.max_episode_length)
    finally:
        env.close()
    if horizon != 800:
        raise RuntimeError(f"Transport max_episode_length={horizon}, expected 800")
    result = {"passed": True, "repositories": repos, "submodule_pointers": pointers,
              "bench_python": str(bench), "files": files, "checkpoints": checkpoints,
              "max_episode_length": horizon}
    _write(EVAL / "g0.json", result)
    return result


def _load_agents(specs: list[dict], *, gpu_stage: str) -> dict:
    """Constructs agents through the v2.1e restore path and places params on GPU once."""
    import flax
    import jax
    import jax.numpy as jnp
    import numpy as np
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent
    from utils.robomimic import (attach_bc_weights, attach_graph_targets,
                                 default_graph_bc_weights_path, load_robomimic_fields)

    cache = OUT / "data/cache"
    fields, data = load_robomimic_fields("transport", str(DATA), protocol="absorbing_goal",
                                         dataset_type="mh", cache_dir=str(cache))
    graph_fields = dict(fields)
    attach_graph_targets(graph_fields, TARGETS, data.dataset_id, horizon=5, gamma=0.995)
    attach_bc_weights(graph_fields, default_graph_bc_weights_path("transport"), data.dataset_id)
    templates = {}
    restored = {}
    for spec in specs:
        run, step = spec["run"], int(spec["step"])
        mode = "bc" if run == "BC" else "graph"
        if mode not in templates:
            run_dir = RUN_DIRS[run]
            flags = json.loads((run_dir / "flags.json").read_text())
            config = ConfigDict(flags["agent"])
            config.critic_mode = flags["critic_mode"]
            config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
            selected_fields = fields if mode == "bc" else graph_fields
            dataset = Dataset.create(**selected_fields)
            sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
            sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
            templates[mode] = (agents[config["agent_name"]].create(0, sample, config), config)
        template, config = templates[mode]
        actor = restore_agent(template, str(RUN_DIRS[run]), step)
        actor = actor.replace(
            network=actor.network.replace(params=jax.device_put(actor.network.params)),
            ema_actor_params=jax.device_put(actor.ema_actor_params),
        )
        # Force device placement completion before starting environment workers.
        jax.block_until_ready(actor.ema_actor_params)
        eval_id = spec.get("eval_id", f"{run}-{step}")
        restored[eval_id] = {"agent": actor, "run": run, "step": step,
                             "checkpoint_sha256": CHECKPOINT_HASHES[run][step],
                             "config": config}
    devices = [str(device) for device in jax.devices()]
    if not any("gpu" in device.lower() or "cuda" in device.lower() for device in devices):
        raise RuntimeError(f"GPU backend not active for {gpu_stage}: {devices}")
    gpu = _gpu_snapshot(gpu_stage, require_self=True)
    if not gpu["passed"]:
        raise RuntimeError(f"GPU process list must contain only coordinator PID {os.getpid()}: {gpu}")
    return restored


def _proc_mem(pid: int) -> tuple[int, int]:
    pss = rss = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("Pss:"):
                    pss = int(line.split()[1]) * 1024
                elif line.startswith("Rss:"):
                    rss = int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        pass
    return pss, rss


def _worker_memory_monitor(stop: threading.Event, record: dict) -> None:
    import psutil
    own = psutil.Process()
    max_pss = max_rss = 0
    while True:
        tree = [own]
        try:
            tree.extend(own.children(recursive=True))
        except psutil.Error:
            pass
        pss = rss = 0
        for proc in tree:
            one_pss, one_rss = _proc_mem(proc.pid)
            pss += one_pss
            rss += one_rss
        max_pss, max_rss = max(max_pss, pss), max(max_rss, rss)
        if stop.wait(1.0):
            break
    record.update({"maximum_pss_bytes": max_pss, "maximum_rss_bytes": max_rss})


def _integration_state(env):
    import mujoco
    raw = getattr(env, "env", env)
    sim = getattr(raw, "sim", None)
    if sim is None:
        sim = getattr(getattr(raw, "env", None), "sim", None)
    if sim is None:
        raise RuntimeError(f"cannot find MuJoCo sim on {type(raw).__name__}")
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    size = int(mujoco.mj_stateSize(model, state_type))
    state = __import__("numpy").empty((size,), dtype=__import__("numpy").float64)
    mujoco.mj_getState(model, data, state, state_type)
    return state


def _worker_main(worker_id, task_queue, messages, reply_queue, dataset_path: str) -> None:
    # The parent starts this process with CPU-only variables set before Python imports.
    import os
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu",
                       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    import numpy as np
    import psutil
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    from third_party.dqc.utils.robomimic import make_robomimic_env
    env = None
    stop = threading.Event()
    memory = {}
    monitor = threading.Thread(target=_worker_memory_monitor, args=(stop, memory), daemon=True)
    try:
        env = make_robomimic_env("transport", seed=0, dataset_type="mh", dataset_path=dataset_path)
        if int(env.max_episode_length) != 800:
            raise RuntimeError(f"worker env horizon is {env.max_episode_length}, expected 800")
        monitor.start()
        messages.put(("ready", worker_id, None))
        request_counter = 0
        while True:
            task = task_queue.get()
            if task is None:
                break
            try:
                seed = int(task["seed"])
                observation, _ = env.reset(options={"seed": seed})
                done = False
                success = False
                frames = decisions = 0
                info = {}
                action_trace = []
                capture_action_trace = bool(task.get("capture_action_trace", False))
                capture_integration_state = bool(task.get("capture_integration_state", False))
                max_frames = int(task.get("max_frames", 800))
                while not done and frames < max_frames:
                    request_id = (worker_id, request_counter)
                    request_counter += 1
                    messages.put(("action_request", worker_id, request_id,
                                  str(task["eval_id"]), seed, decisions,
                                  np.asarray(observation, dtype=np.float32)))
                    try:
                        reply = reply_queue.get(timeout=180.0)
                    except queue.Empty as exc:
                        raise TimeoutError("no coordinator response for 180 seconds") from exc
                    if reply[0] != request_id or reply[1] != "ok":
                        raise RuntimeError(f"actor reply mismatch/error: {reply}")
                    actions = np.asarray(reply[2], dtype=np.float32).reshape(-1)
                    if actions.size != 70:
                        raise RuntimeError(f"actor returned {actions.size} values, expected 70")
                    actions = np.clip(actions, -1.0, 1.0).reshape(5, 14)
                    if capture_action_trace:
                        action_trace.append(actions.copy())
                    decisions += 1
                    for action in actions:
                        if done or frames >= max_frames:
                            break
                        observation, reward, terminated, truncated, info = env.step(action)
                        frames += 1
                        success = bool(success or float(reward) > 0.0 or float(info.get("success", 0)) > 0.0)
                        done = bool(terminated or truncated)
                last_state = _integration_state(env) if capture_integration_state else None
                result = {**task, "success": bool(success), "length": int(frames),
                          "decision_count": int(decisions), "executed_action_frames": int(frames),
                          "final_integration_state": last_state.tolist() if last_state is not None else None,
                          "action_trace": (np.concatenate(action_trace, axis=0).reshape(-1).tolist()
                                           if capture_action_trace else None),
                          "last_info_success": float(info.get("success", 0.0)),
                          "worker_id": worker_id}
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
            try:
                env.close()
            except Exception:
                pass
        if monitor.is_alive():
            stop.set()
            monitor.join(timeout=5.0)
        messages.put(("stopped", worker_id, memory))


def _actor_action(actor_info: dict, observation, seed: int, decision: int):
    import jax
    import jax.numpy as jnp
    import numpy as np
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
    start = time.perf_counter()
    actions = actor_info["agent"].sample_actions(
        jnp.asarray(observation, dtype=jnp.float32), seed=key, best_of_n_override=1
    )
    actions = np.asarray(jax.device_get(actions), dtype=np.float32)
    elapsed = time.perf_counter() - start
    return np.clip(actions, -1.0, 1.0).reshape(-1), elapsed


def _run_tasks(agents_by_id: dict, tasks: list[dict], workers: int,
               result_callback=None) -> tuple[list[dict], list[dict], float]:
    if workers < 1:
        raise ValueError(f"worker count must be positive: {workers}")
    import multiprocessing as multiprocessing
    context = multiprocessing.get_context("spawn")
    task_queue = context.Queue()
    message_queue = context.Queue()
    reply_queues = [context.Queue() for _ in range(workers)]
    processes = [context.Process(target=_worker_main,
                 args=(wid, task_queue, message_queue, reply_queues[wid], str(DATA)),
                 name=f"v21t-gc-env-{wid}") for wid in range(workers)]
    old_env = {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS",
                                                      "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                      "OPENBLAS_NUM_THREADS")}
    try:
        for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu",
                           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                           "OPENBLAS_NUM_THREADS": "1"}.items():
            os.environ[key] = value
        for process in processes:
            process.start()
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    pending = []
    results = []
    worker_memory = [None] * workers
    inference_seconds = 0.0
    ready, completed, stopped = set(), 0, set()
    try:
        for task in tasks:
            task_queue.put(task)
        for _ in processes:
            task_queue.put(None)
        while len(stopped) < workers:
            try:
                message = message_queue.get(timeout=180.0)
            except queue.Empty as exc:
                raise TimeoutError("env-worker stage made no progress for 180 seconds") from exc
            kind, worker_id, payload = message[:3]
            if kind == "ready":
                ready.add(worker_id)
            elif kind == "action_request":
                _, _, request_id, eval_id, seed, decision, observation = message
                if eval_id not in agents_by_id:
                    reply_queues[worker_id].put((request_id, "error", f"unknown eval_id {eval_id}"))
                    continue
                try:
                    action, elapsed = _actor_action(agents_by_id[eval_id], observation, seed, decision)
                    inference_seconds += elapsed
                    reply_queues[worker_id].put((request_id, "ok", action))
                except BaseException as exc:
                    reply_queues[worker_id].put((request_id, "error", f"{type(exc).__name__}: {exc}"))
            elif kind == "task_done":
                if result_callback is not None:
                    result_callback(payload)
                results.append(payload)
                completed += 1
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps({"worker": worker_id, **payload}, ensure_ascii=False))
            elif kind == "stopped":
                stopped.add(worker_id)
                worker_memory[worker_id] = payload
        if completed != len(tasks):
            raise RuntimeError(f"worker task count mismatch: {completed}/{len(tasks)}")
        for process in processes:
            process.join(timeout=30.0)
        bad = [(process.name, process.exitcode) for process in processes if process.exitcode != 0]
        if bad:
            raise RuntimeError(f"worker exit codes: {bad}")
        return results, worker_memory, inference_seconds
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=10.0)
        for q in [task_queue, message_queue, *reply_queues]:
            q.close()


def _stage_metrics(stage: str, started: float, count: int, inference: float, workers: int,
                   worker_memory: list[dict], extra: dict | None = None) -> dict:
    wall = time.perf_counter() - started
    pss_values = [int(row.get("maximum_pss_bytes", 0)) for row in worker_memory if row]
    rss_values = [int(row.get("maximum_rss_bytes", 0)) for row in worker_memory if row]
    result = {"stage": stage, "workers": workers, "episodes": count, "wall_seconds": wall,
              "episodes_per_second": count / wall if wall else None,
              "inference_seconds": inference, "inference_occupancy": inference / wall if wall else None,
              "worker_max_pss_bytes": max(pss_values, default=0),
              "worker_max_rss_bytes": max(rss_values, default=0),
              "worker_memory": worker_memory,
              "memory_cap_bytes": int(os.environ.get("V21T_MEMORY_CAP_BYTES", "0")),
              "exit_code": 0}
    if extra:
        result.update(extra)
    return result


def _check_stage_gpu(stage: str) -> dict:
    # GPU visibility is checked after model placement, when nvidia-smi should report this coordinator.
    return _gpu_snapshot(stage, require_self=True)


def _g0_stage() -> int:
    result = _g0()
    print(json.dumps(result, indent=2), flush=True)
    return 0


def _p0() -> int:
    import psutil
    started = time.perf_counter()
    specs = [{"run": run, "step": step, "eval_id": f"{run}-{step}"}
             for run in ("BC", "GRAPH") for step in STEPS]
    agents = _load_agents(specs, gpu_stage="p0")
    main_pss = int(psutil.Process().memory_full_info().pss)
    tasks = [{"eval_id": "BC-50000", "run": "BC", "step": 50_000,
              "checkpoint_sha256": CHECKPOINT_HASHES["BC"][50_000], "seed": 0, "max_frames": 100}
             for _ in range(2)]
    results, worker_memory, inference = _run_tasks(agents, tasks, 2)
    if len(results) != 2 or any(row["length"] != 100 for row in results):
        raise RuntimeError(f"P0 workers did not each execute exactly 100 frames: {results}")
    pw = max((int(row.get("maximum_pss_bytes", 0)) for row in worker_memory), default=0)
    cap = int(os.environ["V21T_MEMORY_CAP_BYTES"])
    physical = psutil.cpu_count(logical=False)
    w = min(int(physical) - 2, math.floor((0.7 * cap - main_pss) / pw)) if pw else 0
    record = _stage_metrics("P0", started, 2, inference, 2, worker_memory,
                            {"P_main_bytes": main_pss, "P_w_bytes": pw,
                             "physical_cores": physical, "W": w,
                             "memory_cap_bytes": cap, "formula": "min(physical_cores-2, floor((0.7*cap-P_main)/P_w))",
                             "passed": bool(physical and physical > 2 and w >= 1),
                             "probe_results": [{k: v for k, v in row.items()
                                                if k not in ("action_trace", "final_integration_state")}
                                               for row in results]})
    _write(EVAL / "p0.json", record)
    print(json.dumps(record, indent=2), flush=True)
    return 0 if record["passed"] else 4


def _p1(workers: int, attempt: int) -> int:
    started = time.perf_counter()
    specs = [{"run": run, "step": 50_000, "eval_id": f"{run}-50000"} for run in ("BC", "GRAPH")]
    agents = _load_agents(specs, gpu_stage=f"p1-attempt{attempt}")
    reports = []
    total_inference = 0.0
    all_worker_memory = []
    p1_runs = []
    for run in ("BC", "GRAPH"):
        tasks = [{"eval_id": f"{run}-50000", "run": run, "step": 50_000,
                  "checkpoint_sha256": CHECKPOINT_HASHES[run][50_000], "seed": seed,
                  "capture_action_trace": True, "capture_integration_state": True}
                 for seed in range(4)]
        seq_started = time.perf_counter()
        sequential, mem1, inf1 = _run_tasks(agents, tasks, 1)
        seq_wall = time.perf_counter() - seq_started
        par_started = time.perf_counter()
        concurrent, memw, infw = _run_tasks(agents, tasks, workers)
        par_wall = time.perf_counter() - par_started
        total_inference += inf1 + infw
        all_worker_memory.extend(mem1 + memw)
        p1_runs.append({"run": run,
                        "W1": {"wall_seconds": seq_wall, "episodes_per_second": len(sequential) / seq_wall,
                               "inference_seconds": inf1, "inference_occupancy": inf1 / seq_wall,
                               "worker_max_pss_bytes": max((int(x.get("maximum_pss_bytes", 0)) for x in mem1), default=0),
                               "worker_max_rss_bytes": max((int(x.get("maximum_rss_bytes", 0)) for x in mem1), default=0)},
                        "W": {"workers": workers, "wall_seconds": par_wall,
                              "episodes_per_second": len(concurrent) / par_wall,
                              "inference_seconds": infw, "inference_occupancy": infw / par_wall,
                              "worker_max_pss_bytes": max((int(x.get("maximum_pss_bytes", 0)) for x in memw), default=0),
                              "worker_max_rss_bytes": max((int(x.get("maximum_rss_bytes", 0)) for x in memw), default=0)}})
        left = {(row["eval_id"], row["seed"]): row for row in sequential}
        right = {(row["eval_id"], row["seed"]): row for row in concurrent}
        comparisons = []
        for key in sorted(left):
            a, b = left[key], right[key]
            action_lengths_equal = len(a["action_trace"]) == len(b["action_trace"])
            action_diff = (float(max((abs(x - y) for x, y in zip(a["action_trace"], b["action_trace"])),
                                     default=0.0)) if action_lengths_equal else None)
            state_a = a["final_integration_state"]
            state_b = b["final_integration_state"]
            state_lengths_equal = len(state_a) == len(state_b)
            state_diff = (max((abs(x - y) for x, y in zip(state_a, state_b)), default=0.0)
                          if state_lengths_equal else None)
            comparisons.append({"seed": key[1], "success_equal": a["success"] == b["success"],
                                "length_equal": a["length"] == b["length"],
                                "decision_count_equal": a["decision_count"] == b["decision_count"],
                                "action_max_abs_diff": action_diff,
                                "integration_state_max_abs_diff": state_diff,
                                "passed": bool(a["success"] == b["success"] and a["length"] == b["length"]
                                               and a["decision_count"] == b["decision_count"]
                                               and action_lengths_equal and action_diff == 0.0
                                               and state_lengths_equal and state_diff <= 1e-9)})
        reports.append({"run": run, "W1": [{k: v for k, v in row.items() if k != "action_trace"} for row in sequential],
                        "W": [{k: v for k, v in row.items() if k != "action_trace"} for row in concurrent],
                        "comparisons": comparisons, "passed": all(row["passed"] for row in comparisons)})
    metrics = _stage_metrics(f"P1-attempt{attempt}", started, 16, total_inference, workers, all_worker_memory)
    cap = int(os.environ["V21T_MEMORY_CAP_BYTES"])
    record = {"attempt": attempt, "workers": workers, "memory_cap_bytes": cap,
              "max_total_pss_bytes": None, "max_total_rss_bytes": None,
              "stage_metrics": metrics, "p1_run_resources": p1_runs, "runs": reports,
              "comparison_passed": all(row["passed"] for row in reports),
              "passed": all(row["passed"] for row in reports)}
    path = EVAL / "p1" / f"attempt{attempt}.json"
    _write(path, record)
    print(json.dumps(record, indent=2), flush=True)
    return 0 if record["passed"] else 4


def _record_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _run_eval_stage(stage: str, workers: int, specs: list[dict], seeds: tuple[int, ...],
                    jsonl_path: Path) -> int:
    started = time.perf_counter()
    agents = _load_agents(specs, gpu_stage=stage)
    existing = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                existing.add((row["eval_id"], int(row["seed"])))
    tasks = []
    for spec in specs:
        for seed in seeds:
            key = (spec["eval_id"], int(seed))
            if key in existing:
                continue
            tasks.append({"eval_id": spec["eval_id"], "run": spec["run"], "step": int(spec["step"]),
                          "n": 1, "seed": int(seed), "W": workers,
                          "checkpoint_sha256": spec["checkpoint_sha256"]})
    def persist_result(result: dict) -> None:
        result.pop("action_trace", None)
        result.pop("final_integration_state", None)
        _record_jsonl(jsonl_path, result)

    results, worker_memory, inference = _run_tasks(
        agents, tasks, workers, result_callback=persist_result
    )
    expected = len(specs) * len(seeds)
    final_rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    got = {(row["eval_id"], int(row["seed"])) for row in final_rows}
    if not set((spec["eval_id"], seed) for spec in specs for seed in seeds).issubset(got):
        raise RuntimeError(f"evaluation result count incomplete: {len(got)} expected at least {expected}")
    metrics = _stage_metrics(stage, started, len(results), inference, workers, worker_memory,
                             {"expected_episodes": expected, "resumed_episodes": expected - len(results),
                              "jsonl": str(jsonl_path)})
    _write(EVAL / stage / "resources.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


def _screen(workers: int) -> int:
    specs = [{"run": run, "step": step, "eval_id": f"{run}-{step}",
              "checkpoint_sha256": CHECKPOINT_HASHES[run][step]}
             for run in ("BC", "GRAPH") for step in STEPS]
    return _run_eval_stage("screen", workers, specs, SCREEN_SEEDS, EVAL / "screen" / "episodes.jsonl")


def _read_records(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _summarize(rows: list[dict]) -> dict:
    successful = [int(row["length"]) for row in rows if row["success"]]
    return {"episodes": len(rows), "successes": len(successful),
            "success_rate": len(successful) / len(rows) if rows else None,
            "success_length_p50": float(__import__("numpy").median(successful)) if successful else None}


def _select() -> int:
    records = _read_records(EVAL / "screen/episodes.jsonl")
    output = {"conditions": {}}
    for run in ("BC", "GRAPH"):
        rows_by_id = {}
        for step in STEPS:
            eval_id = f"{run}-{step}"
            rows = [row for row in records if row["eval_id"] == eval_id]
            if len(rows) != 50 or {int(row["seed"]) for row in rows} != set(SCREEN_SEEDS):
                raise RuntimeError(f"screen records incomplete for {eval_id}: {len(rows)}")
            rows_by_id[eval_id] = {"run": run, "step": step,
                                   "checkpoint_sha256": CHECKPOINT_HASHES[run][step],
                                   **_summarize(rows)}
        ranked = sorted(rows_by_id.values(), key=lambda row: (row["success_rate"], row["step"]), reverse=True)
        selected = ranked[:3]
        for row in selected:
            row["selected"] = True
        output["conditions"][run] = {"checkpoints": list(rows_by_id.values()), "top3": selected,
                                     "top3_mean_success_rate": sum(row["success_rate"] for row in selected) / 3}
    output["passed"] = True
    _write(EVAL / "screen/selection.json", output)
    print(json.dumps(output, indent=2), flush=True)
    return 0


def _final(workers: int) -> int:
    selection = json.loads((EVAL / "screen/selection.json").read_text())
    specs = []
    for run in ("BC", "GRAPH"):
        for row in selection["conditions"][run]["top3"]:
            step = int(row["step"])
            specs.append({"run": run, "step": step, "eval_id": f"FINAL-{run}-{step}",
                          "checkpoint_sha256": CHECKPOINT_HASHES[run][step]})
    return _run_eval_stage("final", workers, specs, FINAL_SEEDS, EVAL / "final" / "episodes.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g0", "p0", "p1", "screen", "select", "final"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "g0":
        return _g0_stage()
    if args.stage == "p0":
        return _p0()
    if args.stage == "p1":
        if args.workers is None:
            parser.error("p1 requires --workers")
        return _p1(args.workers, args.attempt)
    if args.stage == "screen":
        if args.workers is None:
            parser.error("screen requires --workers")
        return _screen(args.workers)
    if args.stage == "select":
        return _select()
    if args.stage == "final":
        if args.workers is None:
            parser.error("final requires --workers")
        return _final(args.workers)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
