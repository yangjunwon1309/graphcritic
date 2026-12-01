#!/usr/bin/env python3
"""Revision 7 success-label, parallel counterfactual and verifier stages."""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time
import traceback

import numpy as np
import psutil

import v211b_precision_verifier as base

ROOT = base.ROOT
OUT = base.OUT / "rev7"
STATE_DIR = OUT / "states"
CF_NPZ = OUT / "counterfactual_rev7.npz"
CF_JSON = OUT / "counterfactual_rev7.json"
P0_JSON = OUT / "gates/p0_rev7.json"
P1_JSON = OUT / "gates/p1_rev7.json"
NOISE_JSON = OUT / "noise_rev7.json"
SELECTION = OUT / "states/manifest_rev7.json"
MAX_WORKERS = 12
MAX_HORIZON = 400


def _write(path: Path, value) -> None:
    base._write(path, value)


def _graph_rev7() -> dict:
    graph = base._load_graph_and_data()
    graph["loss_threshold"] = float(np.quantile(graph["node_loss"], 0.5))
    graph["node_fine"] = np.asarray(graph["node_loss"] <= graph["loss_threshold"], dtype=bool)
    return graph


def stage_select_rev7() -> int:
    base._require_gates("G0", "G1", "G2", "G3")
    if not (ROOT / "outputs/robomimic/square_mh/v2.1.1b/e1.json").is_file():
        raise RuntimeError("E1 must complete before revision 7 state selection")
    if SELECTION.exists():
        raise FileExistsError(f"refusing to overwrite revision 7 state manifest: {SELECTION}")
    graph = _graph_rev7()
    demo_names = sorted(graph["data"].demo_names,
                        key=lambda value: int(value.removeprefix("demo_")))
    splits = base._split_units(demo_names, list(base.ROLLOUT_SEEDS))
    demo_split = {name: label for label in ("train", "val", "test")
                  for name in splits[f"demo_{label}"]}
    roll_split = {int(seed): label for label in ("train", "val", "test")
                  for seed in splits[f"rollout_{label}"]}
    demos = base._demo_nodes(graph, max_frame=375, min_frame=5)
    demo_observations = np.asarray([graph["data"].observations[row["row"]]
                                    for row in demos], dtype=np.float32)
    demo_map = base._map_observations(demo_observations, graph)
    rollouts = base._rollout_decisions(max_frame=375)
    rollout_observations = np.asarray([row["observation"] for row in rollouts], dtype=np.float32)
    rollout_map = base._map_observations(rollout_observations, graph)
    pools = {
        "D-P": [("demo", i) for i, row in enumerate(demos)
                if graph["node_fine"][row["node_index"]]],
        "D-C": [("demo", i) for i, row in enumerate(demos)
                if not graph["node_fine"][row["node_index"]]],
        "R-P": [("rollout", i) for i in range(len(rollouts))
                if rollout_map["fine_candidate"][i]],
        "R-C": [("rollout", i) for i in range(len(rollouts))
                if not rollout_map["fine_candidate"][i]],
    }
    chosen, group_sizes = [], {}
    rng = np.random.default_rng(0)
    for group in base.GROUP_ORDER:
        pool = pools[group]
        count = min(base.GROUP_COUNTS[group], len(pool))
        group_sizes[group] = {"available": len(pool), "requested": base.GROUP_COUNTS[group],
                              "selected": count}
        for pos in rng.permutation(len(pool))[:count]:
            source, index = pool[int(pos)]
            if source == "demo":
                row = demos[index]
                mapped = {key: value[index] for key, value in demo_map.items()}
                chosen.append({
                    "group": group, "source": "demo", "unit": row["demo"],
                    "frame": int(row["frame"]), "source_id": f"{row['demo']}:{row['frame']}",
                    "observation": demo_observations[index].copy(), "sim_state": None,
                    "mujoco_state": None, "gripper_current_action": None,
                    "wrapper_state": np.asarray([row["frame"], 0.0, 0.0], dtype=np.float64),
                    "mapped_node": int(mapped["nearest_node"]),
                    "min_rho": float(mapped["min_rho"]),
                    "fine_candidate": bool(mapped["fine_candidate"]),
                    "start_cost": float(mapped["start_cost"])
                    if np.isfinite(mapped["start_cost"]) else None,
                    "split": demo_split[row["demo"]], "demo": row["demo"],
                    "seed": None, "decision_index": None,
                })
            else:
                row = rollouts[index]
                chosen.append({
                    "group": group, "source": "rollout", "unit": row["unit"],
                    "frame": int(row["frame"]),
                    "source_id": f"episode_{row['seed']}:{row['decision_index']}",
                    "observation": row["observation"].copy(), "sim_state": row["sim_state"].copy(),
                    "mujoco_state": row["mujoco_state"].copy(),
                    "gripper_current_action": row["gripper_current_action"].copy(),
                    "wrapper_state": row["wrapper_state"].copy(),
                    "mapped_node": int(rollout_map["nearest_node"][index]),
                    "min_rho": float(rollout_map["min_rho"][index]),
                    "fine_candidate": bool(rollout_map["fine_candidate"][index]),
                    "start_cost": float(rollout_map["start_cost"][index])
                    if np.isfinite(rollout_map["start_cost"][index]) else None,
                    "split": roll_split[int(row["seed"])], "demo": None,
                    "seed": int(row["seed"]), "decision_index": int(row["decision_index"]),
                })
    if not chosen:
        raise RuntimeError("revision 7 state selection produced no states")
    with base.h5py.File(base.SOURCE, "r") as source_file:
        for row in chosen:
            if row["source"] != "demo":
                continue
            demo = source_file[f"data/{row['demo']}"]
            frame = int(row["frame"])
            if frame < 5 or frame > 375 or frame >= len(demo["states"]):
                raise IndexError(f"{row['demo']} state frame {frame} outside allowed range")
            row["sim_state"] = np.asarray(demo["states"][frame])
            row["gripper_current_action"] = base._reconstruct_gripper_current_action(
                np.asarray(demo["actions"][:frame])
            )
            row["mujoco_state"] = np.zeros_like(rollouts[0]["mujoco_state"], dtype=np.float64)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    first = chosen[0]
    state_shape = np.asarray(first["sim_state"]).shape
    integration_shape = np.asarray(first["mujoco_state"]).shape
    paths = {
        "simulator_states": STATE_DIR / "simulator_states_rev7.npy",
        "mujoco_integration_states": STATE_DIR / "mujoco_integration_states_rev7.npy",
        "gripper_current_actions": STATE_DIR / "gripper_current_actions_rev7.npy",
        "wrapper_states": STATE_DIR / "wrapper_states_rev7.npy",
        "observations": STATE_DIR / "observations_rev7.npy",
    }
    arrays = {
        "simulator_states": np.lib.format.open_memmap(
            paths["simulator_states"], mode="w+", dtype=np.asarray(first["sim_state"]).dtype,
            shape=(len(chosen), *state_shape)),
        "mujoco_integration_states": np.lib.format.open_memmap(
            paths["mujoco_integration_states"], mode="w+", dtype=np.float64,
            shape=(len(chosen), *integration_shape)),
        "gripper_current_actions": np.lib.format.open_memmap(
            paths["gripper_current_actions"], mode="w+", dtype=np.float64, shape=(len(chosen), 2)),
        "wrapper_states": np.lib.format.open_memmap(
            paths["wrapper_states"], mode="w+", dtype=np.float64, shape=(len(chosen), 3)),
        "observations": np.lib.format.open_memmap(
            paths["observations"], mode="w+", dtype=np.float32, shape=(len(chosen), 23)),
    }
    manifest_rows = []
    for index, row in enumerate(chosen):
        arrays["simulator_states"][index] = row["sim_state"]
        arrays["mujoco_integration_states"][index] = row["mujoco_state"]
        arrays["gripper_current_actions"][index], size = base._pack_gripper_current_action(
            row["gripper_current_action"])
        arrays["wrapper_states"][index] = row["wrapper_state"]
        arrays["observations"][index] = row["observation"]
        row["gripper_current_action_size"] = size
        manifest_rows.append({key: value for key, value in row.items()
                              if key not in {"sim_state", "mujoco_state", "gripper_current_action",
                                             "wrapper_state", "observation"}})
    for array in arrays.values():
        array.flush()
    manifest = {
        "schema_version": "robomimic_v211b_selected_states_rev7_v1",
        "state_count": len(chosen), "groups": group_sizes,
        "group_counts_selected": {name: sum(row["group"] == name for row in chosen)
                                  for name in base.GROUP_ORDER},
        "demo_split_counts": [90, 30, 30], "rollout_split_counts": [30, 10, 10],
        "split_seed": 0, "fine_quantile": 0.5,
        "loss_threshold": graph["loss_threshold"],
        "state_arrays": {name: str(path.relative_to(ROOT)) for name, path in paths.items()},
        "states": manifest_rows,
    }
    _write(SELECTION, manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "states"},
                     indent=2), flush=True)
    return 0


def _monitor_worker(stop: threading.Event, record: dict) -> None:
    process = psutil.Process()
    maximum = 0
    while not stop.wait(1.0):
        try:
            maximum = max(maximum, int(process.memory_info().rss))
        except psutil.Error:
            pass
    try:
        maximum = max(maximum, int(process.memory_info().rss))
    except psutil.Error:
        pass
    record["maximum_rss_bytes"] = maximum


def _worker_main(worker_id: int, tasks, messages, replies, manifest_path: str,
                 error_path: str) -> None:
    import gc

    monitor_stop = threading.Event()
    monitor_record = {}
    monitor = threading.Thread(target=_monitor_worker,
                               args=(monitor_stop, monitor_record), daemon=True)
    monitor.start()
    env = None
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        arrays = {
            name: np.load(base._state_array_path(manifest, name), mmap_mode="r", allow_pickle=False)
            for name in ("mujoco_integration_states", "gripper_current_actions", "wrapper_states")
        }
        env = base._make_env()
        messages.put(("ready", worker_id, None))
        while True:
            task = tasks.get()
            if task is None:
                break
            state_index, candidate_index, action35, continuation_keys = task
            state_row = manifest["states"][int(state_index)]
            try:
                if state_row["source"] == "demo":
                    base._prepare_demo_snapshot(env, state_row["demo"], int(state_row["frame"]))
                else:
                    rollout = {
                        "mujoco_state": np.asarray(arrays["mujoco_integration_states"][state_index],
                                                   dtype=np.float64),
                        "gripper_current_action": base._unpack_gripper_current_action(
                            arrays["gripper_current_actions"][state_index],
                            state_row["gripper_current_action_size"]),
                        "wrapper_state": np.asarray(arrays["wrapper_states"][state_index], dtype=np.float64),
                    }
                    base._prepare_rollout_snapshot(env, rollout)
                branch, clone = base._deepcopy_env(
                    env, state_id=state_row["source_id"],
                    clone_label=f"rev7:{state_index}:{candidate_index}",
                    error_path=Path(error_path),
                )
                observation = None
                success = False
                success_frame = -1
                terminal_reason = None
                executed = 0
                for action in np.asarray(action35, dtype=np.float32).reshape(5, 7):
                    observation, reward, terminated, truncated, info = branch.step(action)
                    executed += 1
                    success = success or bool(float(reward) > 0.0 or base._success_info(info))
                    if success and success_frame < 0:
                        success_frame = int(branch.t)
                    terminal_reason = base._step_terminal_reason(
                        branch, success, bool(terminated), bool(truncated))
                    if terminal_reason is not None:
                        break
                chunk_index = 0
                while terminal_reason is None and int(branch.t) < MAX_HORIZON:
                    if chunk_index >= len(continuation_keys):
                        raise RuntimeError("revision 7 continuation key sequence ended before horizon")
                    request_id = (worker_id, int(state_index), int(candidate_index), chunk_index)
                    messages.put(("action_request", worker_id, request_id,
                                  np.asarray(observation, dtype=np.float32),
                                  np.asarray(continuation_keys[chunk_index], dtype=np.uint32)))
                    reply = replies.get()
                    if reply[0] != request_id:
                        raise RuntimeError(f"actor reply id mismatch: {reply[0]} != {request_id}")
                    if reply[1] != "ok":
                        raise RuntimeError(f"actor inference failed: {reply[2]}")
                    chunk = np.asarray(reply[2], dtype=np.float32).reshape(5, 7)
                    chunk_index += 1
                    for action in chunk:
                        if terminal_reason is not None or int(branch.t) >= MAX_HORIZON:
                            break
                        observation, reward, terminated, truncated, info = branch.step(action)
                        executed += 1
                        success = success or bool(float(reward) > 0.0 or base._success_info(info))
                        if success and success_frame < 0:
                            success_frame = int(branch.t)
                        terminal_reason = base._step_terminal_reason(
                            branch, success, bool(terminated), bool(truncated))
                        if terminal_reason is not None:
                            break
                final_state = base._get_mujoco_integration_state(branch)
                result = {
                    "state_index": int(state_index), "candidate_index": int(candidate_index),
                    "label": bool(success), "success": bool(success),
                    "success_frame": int(success_frame) if success else None,
                    "executed_frames": int(executed),
                    "terminal_reason": terminal_reason or "horizon",
                    "final_integration_state": final_state.tolist(),
                    "snapshot_copy_seconds": float(clone["seconds"]),
                    "snapshot_copy_rss_delta_bytes": int(clone["rss_delta_bytes"]),
                }
                del branch
                gc.collect()
                messages.put(("task_done", worker_id, result))
            except BaseException as error:
                messages.put(("task_error", worker_id, {
                    "state_index": int(state_index), "candidate_index": int(candidate_index),
                    "error_type": type(error).__name__, "error": str(error),
                    "traceback": traceback.format_exc(),
                }))
                break
    except BaseException as error:
        messages.put(("worker_error", worker_id, {
            "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(),
        }))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        monitor_stop.set()
        monitor.join(timeout=3.0)
        messages.put(("stopped", worker_id, monitor_record.get("maximum_rss_bytes", 0)))


def _run_tasks(agent, manifest: dict, tasks_list: list[tuple], workers: int) -> tuple[list[dict], list[int]]:
    if workers < 1:
        raise ValueError(f"worker count must be positive, got {workers}")
    context = mp.get_context("spawn")
    task_queue = context.Queue()
    message_queue = context.Queue()
    reply_queues = [context.Queue() for _ in range(workers)]
    processes = [context.Process(
        target=_worker_main,
        args=(worker, task_queue, message_queue, reply_queues[worker], str(SELECTION),
              str(OUT / "errors/deepcopy_exception.json")),
        name=f"v211b-rev7-worker-{worker}") for worker in range(workers)]
    for process in processes:
        process.start()
    for task in tasks_list:
        task_queue.put(task)
    for _ in processes:
        task_queue.put(None)
    results, worker_rss = [], [0] * workers
    ready, completed, stopped = set(), 0, set()
    try:
        while len(stopped) < workers:
            try:
                message = message_queue.get(timeout=180.0)
            except queue.Empty as error:
                raise TimeoutError("revision 7 worker pool made no progress for 180 seconds") from error
            kind, worker_id, payload = message[:3]
            if kind == "ready":
                ready.add(worker_id)
            elif kind == "action_request":
                _, _, request_id, observation, key = message
                try:
                    action = base._sample_one_chunk(agent, observation, base.jnp.asarray(key, dtype=base.jnp.uint32))
                    reply_queues[worker_id].put((request_id, "ok", action))
                except BaseException as error:
                    reply_queues[worker_id].put((request_id, "error",
                                                 f"{type(error).__name__}: {error}"))
            elif kind == "task_done":
                results.append(payload)
                completed += 1
            elif kind == "task_error" or kind == "worker_error":
                raise RuntimeError(json.dumps({"worker": worker_id, **payload}, ensure_ascii=False))
            elif kind == "stopped":
                stopped.add(worker_id)
                worker_rss[worker_id] = int(payload)
        if completed != len(tasks_list):
            raise RuntimeError(f"worker tasks completed {completed}/{len(tasks_list)}")
        for process in processes:
            process.join(timeout=30.0)
        bad = [(process.name, process.exitcode) for process in processes if process.exitcode != 0]
        if bad:
            raise RuntimeError(f"revision 7 worker exit codes: {bad}")
        return results, worker_rss
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=10.0)
        task_queue.close()
        message_queue.close()
        for reply_queue in reply_queues:
            reply_queue.close()


def _load_manifest() -> dict:
    if not SELECTION.is_file():
        raise RuntimeError("revision 7 state selection must complete first")
    return json.loads(SELECTION.read_text(encoding="utf-8"))


def _load_actor():
    actor, flags, run_dir, data, critic_hash = base._load_agent()
    del flags, run_dir, data
    return actor, critic_hash


def _prepare_candidates(actor, manifest: dict, state_indices: list[int]) -> dict[int, dict]:
    observations = np.load(base._state_array_path(manifest, "observations"),
                           mmap_mode="r", allow_pickle=False)
    result = {}
    for index in state_indices:
        key = base.jax.random.fold_in(base.jax.random.PRNGKey(0), int(index))
        selected, candidates, scores, chosen = base._dqc_sample_actions_with_scores(
            actor, np.asarray(observations[index], dtype=np.float32), key)
        result[int(index)] = {
            "selected": int(np.asarray(chosen).reshape(-1)[0]),
            "candidates": np.asarray(candidates, dtype=np.float32).reshape(8, -1)[:, :35].copy(),
            "scores": np.asarray(scores, dtype=np.float64).reshape(8).copy(),
            "selected_action": np.asarray(selected, dtype=np.float32).reshape(-1)[:35].copy(),
        }
    return result


def _continuation_keys(state_index: int, *, alternate: bool = False) -> list[np.ndarray]:
    root_key = base.jax.random.PRNGKey(177 if alternate else 91)
    root_key = base.jax.random.fold_in(root_key, int(state_index))
    keys = base.jax.random.split(root_key, 80)
    return [np.asarray(base.jax.device_get(key), dtype=np.uint32) for key in keys]


def _task(state_index: int, candidate_index: int, action: np.ndarray,
          keys: list[np.ndarray]) -> tuple:
    return (int(state_index), int(candidate_index), np.asarray(action, dtype=np.float32), keys)


def _repo_clean() -> None:
    import subprocess

    for name, repo in (("root", ROOT), ("QC", ROOT / "third_party/qc"),
                       ("FQL", ROOT / "third_party/fql"), ("DQC", ROOT / "third_party/dqc")):
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True)
        if dirty.strip():
            raise RuntimeError(f"{name} worktree must be clean before revision 7 stages:\n{dirty}")


def stage_p0_rev7() -> int:
    _repo_clean()
    manifest = _load_manifest()
    actor, critic_hash = _load_actor()
    candidate = _prepare_candidates(actor, manifest, [0])[0]
    task = _task(0, 0, candidate["candidates"][0], _continuation_keys(0))
    _, worker_rss_rows = _run_tasks(actor, manifest, [task], 1)
    worker_rss = max(worker_rss_rows, default=0)
    parent_rss = int(psutil.Process().memory_info().rss)
    cap = int(os.environ.get("V20_MEMORY_CAP_BYTES", "0"))
    if cap <= 0:
        raise RuntimeError("V20_MEMORY_CAP_BYTES is missing")
    formula_w = min(MAX_WORKERS, math.floor(0.6 * cap / max(worker_rss, 1)))
    if formula_w < 1:
        raise RuntimeError(f"P0 worker RSS {worker_rss} leaves no worker under the W formula")
    workers = formula_w
    while workers > 1 and parent_rss + workers * worker_rss > 0.70 * cap:
        workers -= 1
    projected = parent_rss + workers * worker_rss
    if projected > 0.70 * cap:
        raise RuntimeError(f"P0 projected scope RSS {projected} exceeds 70% of MemoryMax {cap}")
    pooled_worker_rss = []
    if workers > 1:
        _, pooled_worker_rss = _run_tasks(actor, manifest, [], workers)
    result = {
        "schema_version": "robomimic_v211b_p0_rev7_v1",
        "memory_max_bytes": cap,
        "single_worker_max_rss_bytes": int(worker_rss),
        "parent_rss_bytes_after_probe": parent_rss,
        "formula_worker_count": int(formula_w),
        "projected_scope_max_rss_bytes": int(projected),
        "projected_scope_limit_bytes": int(0.70 * cap),
        "workers": int(workers),
        "worker_rss_bytes": worker_rss_rows,
        "warm_pool_worker_rss_bytes": pooled_worker_rss,
        "scope_rss_bytes": None,
        "scope_within_70_percent": None,
        "critic_300k_sha256": critic_hash,
    }
    OUT.joinpath("gates").mkdir(parents=True, exist_ok=True)
    _write(P0_JSON, result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


def _p1_state_indices(manifest: dict) -> list[int]:
    selected = []
    rng = np.random.default_rng(0)
    for source in ("demo", "rollout"):
        ids = np.asarray([index for index, row in enumerate(manifest["states"])
                          if row["source"] == source], dtype=np.int64)
        if len(ids) < 5:
            raise RuntimeError(f"P1 needs five {source} states, found {len(ids)}")
        selected.extend(int(value) for value in rng.permutation(ids)[:5])
    return selected


def _tasks_for_indices(candidate_map: dict[int, dict], state_indices: list[int],
                       candidate_count: int) -> list[tuple]:
    tasks = []
    for state_index in state_indices:
        keys = _continuation_keys(state_index)
        for candidate_index in range(candidate_count):
            tasks.append(_task(state_index, candidate_index,
                               candidate_map[state_index]["candidates"][candidate_index], keys))
    return tasks


def stage_p1_rev7() -> int:
    _repo_clean()
    p0 = json.loads(P0_JSON.read_text(encoding="utf-8"))
    if p0.get("projected_scope_after_scope_check_bytes", p0.get("projected_scope_max_rss_bytes", 0)) > \
            p0.get("scope_limit_bytes", 0.70 * p0.get("memory_max_bytes", 0)):
        raise RuntimeError("P0 cannot fit one or more workers under the 70% scope RSS limit")
    manifest = _load_manifest()
    actor, _ = _load_actor()
    state_indices = _p1_state_indices(manifest)
    candidates = _prepare_candidates(actor, manifest, state_indices)
    tasks = _tasks_for_indices(candidates, state_indices, 2)
    sequential, sequential_rss = _run_tasks(actor, manifest, tasks, 1)
    parallel, parallel_rss = _run_tasks(actor, manifest, tasks, int(p0["workers"]))
    sequential_by_id = {(row["state_index"], row["candidate_index"]): row for row in sequential}
    parallel_by_id = {(row["state_index"], row["candidate_index"]): row for row in parallel}
    rows = []
    maximum_integration_error = 0.0
    fields_equal = True
    for identity in sorted(sequential_by_id):
        left, right = sequential_by_id[identity], parallel_by_id[identity]
        state_error = base._max_abs_difference(left["final_integration_state"],
                                               right["final_integration_state"])
        maximum_integration_error = max(maximum_integration_error, state_error)
        equal = all(left[key] == right[key] for key in
                    ("label", "success_frame", "executed_frames"))
        fields_equal &= equal
        rows.append({
            "state_index": identity[0], "source_id": manifest["states"][identity[0]]["source_id"],
            "candidate_index": identity[1], "sequential": left, "parallel": right,
            "label_equal": left["label"] == right["label"],
            "success_frame_equal": left["success_frame"] == right["success_frame"],
            "executed_frames_equal": left["executed_frames"] == right["executed_frames"],
            "final_integration_state_max_abs_error": state_error,
        })
    result = {
        "schema_version": "robomimic_v211b_p1_rev7_v1", "state_count": 10,
        "demo_state_count": 5, "rollout_state_count": 5,
        "candidate_count_per_state": 2, "task_count": len(tasks), "workers": p0["workers"],
        "sequential_worker_max_rss_bytes": sequential_rss,
        "parallel_worker_max_rss_bytes": parallel_rss,
        "maximum_final_integration_state_abs_error": maximum_integration_error,
        "final_integration_state_limit": 1e-9,
        "labels_success_frames_executed_frames_equal": bool(fields_equal),
        "states": rows,
        "passed": bool(len(rows) == 20 and fields_equal and maximum_integration_error <= 1e-9),
    }
    _write(P1_JSON, result)
    print(json.dumps({key: value for key, value in result.items() if key != "states"},
                     indent=2), flush=True)
    return 0 if result["passed"] else 4


def _require_p1() -> tuple[dict, dict]:
    p0 = json.loads(P0_JSON.read_text(encoding="utf-8"))
    p1 = json.loads(P1_JSON.read_text(encoding="utf-8"))
    if not p1.get("passed"):
        raise RuntimeError("P1 must pass before revision 7 counterfactual")
    return p0, p1


def _write_cf_summary(manifest: dict, labels: np.ndarray, scores: np.ndarray,
                      selected: np.ndarray) -> dict:
    groups = []
    for group_name in base.GROUP_ORDER:
        ids = np.asarray([i for i, row in enumerate(manifest["states"])
                          if row["group"] == group_name], dtype=np.int64)
        group_labels = labels[ids]
        confirmed = np.any(group_labels, axis=1) & np.any(~group_labels, axis=1)
        confirmed_ids = ids[confirmed]
        critic_fail = [not bool(labels[index, selected[index]]) for index in confirmed_ids]
        random_fail = [1.0 - float(np.mean(labels[index])) for index in confirmed_ids]
        groups.append({
            "group": group_name, "state_count": int(len(ids)),
            "candidate_mean_y": float(np.mean(group_labels)) if len(ids) else None,
            "confirmed_count": int(np.count_nonzero(confirmed)),
            "confirmed_fraction": float(np.mean(confirmed)) if len(ids) else None,
            "all_success_fraction": float(np.mean(np.all(group_labels, axis=1))) if len(ids) else None,
            "all_failure_fraction": float(np.mean(np.all(~group_labels, axis=1))) if len(ids) else None,
            "critic_selected_failure_rate_confirmed": float(np.mean(critic_fail)) if critic_fail else None,
            "random_failure_rate_confirmed": float(np.mean(random_fail)) if random_fail else None,
            "noise_rerun_count": 0, "noise_label_changed_count": 0,
            "noise_label_changed_fraction": None,
        })
    return {"groups": groups}


def stage_counterfactual_rev7() -> int:
    _repo_clean()
    p0, p1 = _require_p1()
    if CF_NPZ.exists() or CF_JSON.exists():
        raise FileExistsError("refusing to overwrite revision 7 counterfactual output")
    manifest = _load_manifest()
    actor, critic_hash = _load_actor()
    state_indices = list(range(len(manifest["states"])))
    candidate_map = _prepare_candidates(actor, manifest, state_indices)
    tasks = _tasks_for_indices(candidate_map, state_indices, 8)
    results, worker_rss = _run_tasks(actor, manifest, tasks, int(p0["workers"]))
    count = len(manifest["states"])
    candidate_actions = np.zeros((count, 8, 35), dtype=np.float32)
    critic_scores = np.zeros((count, 8), dtype=np.float64)
    critic_selected = np.zeros(count, dtype=np.int8)
    labels = np.zeros((count, 8), dtype=np.bool_)
    success_frames = np.full((count, 8), -1, dtype=np.int16)
    executed_frames = np.zeros((count, 8), dtype=np.int16)
    clone_seconds = np.zeros((count, 8), dtype=np.float64)
    clone_rss_delta = np.zeros((count, 8), dtype=np.int64)
    final_states = {}
    for index, row in candidate_map.items():
        candidate_actions[index] = row["candidates"]
        critic_scores[index] = row["scores"]
        critic_selected[index] = row["selected"]
    for row in results:
        state_index, candidate_index = row["state_index"], row["candidate_index"]
        labels[state_index, candidate_index] = bool(row["success"])
        if row["success_frame"] is not None:
            success_frames[state_index, candidate_index] = int(row["success_frame"])
        executed_frames[state_index, candidate_index] = int(row["executed_frames"])
        clone_seconds[state_index, candidate_index] = float(row["snapshot_copy_seconds"])
        clone_rss_delta[state_index, candidate_index] = int(row["snapshot_copy_rss_delta_bytes"])
        final_states[(state_index, candidate_index)] = row["final_integration_state"]
    final_integration_states = np.asarray(
        [[final_states[(i, j)] for j in range(8)] for i in range(count)], dtype=np.float64)
    summary = _write_cf_summary(manifest, labels, critic_scores, critic_selected)
    np.savez_compressed(
        CF_NPZ, candidate_actions=candidate_actions, critic_scores=critic_scores,
        critic_selected=critic_selected, labels=labels, success=labels,
        success_frames=success_frames, executed_frames=executed_frames,
        snapshot_copy_seconds=clone_seconds, snapshot_copy_rss_delta_bytes=clone_rss_delta,
        final_integration_states=final_integration_states,
    )
    result = {
        "schema_version": "robomimic_v211b_counterfactual_rev7_v1",
        "state_count": count, "candidate_count": int(count * 8),
        "confirmed_state_count": int(np.count_nonzero(np.any(labels, axis=1) & np.any(~labels, axis=1))),
        "workers": int(p0["workers"]), "worker_max_rss_bytes": worker_rss,
        "critic_300k_sha256": critic_hash,
        "snapshot_copy_count": int(count * 8),
        "snapshot_copy_seconds_total": float(np.sum(clone_seconds)),
        "snapshot_copy_rss_delta_bytes_max": int(np.max(clone_rss_delta)) if clone_rss_delta.size else 0,
        "groups": summary["groups"], "candidate_data": str(CF_NPZ.relative_to(ROOT)),
        "state_manifest": str(SELECTION.relative_to(ROOT)),
        "p0_workers": int(p0["workers"]), "p1_passed": bool(p1["passed"]),
    }
    _write(CF_JSON, result)
    print(json.dumps({key: value for key, value in result.items() if key != "groups"},
                     indent=2), flush=True)
    print(json.dumps({"groups": result["groups"]}, indent=2), flush=True)
    return 0


def stage_noise_rev7() -> int:
    _repo_clean()
    p0, _ = _require_p1()
    if not CF_NPZ.is_file() or NOISE_JSON.exists():
        raise RuntimeError("counterfactual must exist and noise output must not exist")
    manifest = _load_manifest()
    actor, _ = _load_actor()
    with np.load(CF_NPZ, allow_pickle=False) as cf:
        labels = np.asarray(cf["labels"], dtype=np.bool_)
        candidates = np.asarray(cf["candidate_actions"], dtype=np.float32)
    confirmed = np.any(labels, axis=1) & np.any(~labels, axis=1)
    state_indices = np.flatnonzero(confirmed)[:50].astype(np.int64).tolist()
    tasks = [_task(index, 0, candidates[index, 0], _continuation_keys(index, alternate=True))
             for index in state_indices]
    results, worker_rss = _run_tasks(actor, manifest, tasks, int(p0["workers"])) if tasks else ([], [])
    reruns = {}
    for row in results:
        reruns[int(row["state_index"])] = bool(row["success"])
    changed = [int(index) for index in state_indices
               if bool(labels[index, 0]) != reruns[index]]
    result = {
        "schema_version": "robomimic_v211b_noise_rev7_v1",
        "confirmed_state_count": int(np.count_nonzero(confirmed)),
        "noise_check_state_count": len(state_indices),
        "noise_label_changed_count": len(changed),
        "noise_label_changed_fraction": float(len(changed) / len(state_indices)) if state_indices else None,
        "changed_state_indices": changed, "workers": int(p0["workers"]),
        "worker_max_rss_bytes": worker_rss,
        "state_ids": [manifest["states"][index]["source_id"] for index in state_indices],
        "original_labels": [bool(labels[index, 0]) for index in state_indices],
        "alternate_labels": [reruns[index] for index in state_indices],
    }
    _write(NOISE_JSON, result)
    cf_record = json.loads(CF_JSON.read_text(encoding="utf-8"))
    noise_group_map = {}
    for index in state_indices:
        group = manifest["states"][index]["group"]
        noise_group_map.setdefault(group, []).append(bool(labels[index, 0]) != reruns[index])
    for group in cf_record["groups"]:
        values = noise_group_map.get(group["group"], [])
        group["noise_rerun_count"] = len(values)
        group["noise_label_changed_count"] = int(sum(values))
        group["noise_label_changed_fraction"] = float(np.mean(values)) if values else None
    cf_record["noise_check_state_count"] = len(state_indices)
    cf_record["noise_label_changed_count"] = len(changed)
    cf_record["noise_label_changed_fraction"] = result["noise_label_changed_fraction"]
    cf_record["noise_worker_max_rss_bytes"] = worker_rss
    _write(CF_JSON, cf_record)
    print(json.dumps(result, indent=2), flush=True)
    return 0


def _rev7_features(manifest: dict, observations: np.ndarray,
                   candidate_actions: np.ndarray, labels_by_state: np.ndarray) -> dict:
    state_count = len(manifest["states"])
    state_index = np.repeat(np.arange(state_count, dtype=np.int64), 8)
    labels = np.asarray(labels_by_state, dtype=np.int8).reshape(-1)
    splits = np.asarray([row["split"] for row in manifest["states"]], dtype=object)
    sources = np.asarray([row["source"] for row in manifest["states"]], dtype=object)
    groups = np.asarray([row["group"] for row in manifest["states"]], dtype=object)
    train_state_ids = np.flatnonzero(splits == "train")
    train_obs = np.asarray(observations[train_state_ids], dtype=np.float64)
    mean, std = np.mean(train_obs, axis=0), np.std(train_obs, axis=0)
    std[std < 1e-8] = 1.0
    state_rows = ((np.asarray(observations[state_index], dtype=np.float64) - mean) / std).astype(np.float32)
    action_rows = np.asarray(candidate_actions.reshape(-1, 35), dtype=np.float32)
    return {
        "state_index": state_index, "labels": labels,
        "row_splits": splits[state_index], "state_splits": splits,
        "sources": sources[state_index], "groups": groups[state_index],
        "labels_by_state": np.asarray(labels_by_state, dtype=np.int8),
        "state_features": state_rows,
        "joint_features": np.concatenate((state_rows, action_rows), axis=1),
        "state_mean": mean.astype(np.float32), "state_std": std.astype(np.float32),
    }


def stage_verifier_rev7(model_name: str) -> int:
    import copy as copy_module
    import torch
    import torch.nn.functional as functional

    if model_name not in base.MODEL_NAMES:
        raise ValueError(f"model must be one of {base.MODEL_NAMES}")
    base._require_gates("G0", "G1", "G2", "G3")
    p0, _ = _require_p1()
    manifest = _load_manifest()
    observations = np.load(base._state_array_path(manifest, "observations"),
                           mmap_mode="r", allow_pickle=False)
    with np.load(CF_NPZ, allow_pickle=False) as cf:
        labels_by_state = np.asarray(cf["labels"], dtype=np.int8)
        candidate_actions = np.asarray(cf["candidate_actions"], dtype=np.float32)
        critic_scores = np.asarray(cf["critic_scores"], dtype=np.float64)
    features = _rev7_features(manifest, observations, candidate_actions, labels_by_state)
    x_np = features["state_features"] if model_name == "S-LR" else features["joint_features"]
    y_np = features["labels"]
    train_rows = np.flatnonzero(features["row_splits"] == "train")
    val_rows = np.flatnonzero(features["row_splits"] == "val")
    test_rows = np.flatnonzero(features["row_splits"] == "test")
    if not len(train_rows) or not len(val_rows):
        raise RuntimeError(f"{model_name}: empty train or validation split")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = base._verifier_model(model_name, int(x_np.shape[1]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
    y = torch.from_numpy(np.ascontiguousarray(y_np.astype(np.float32)))
    train_weights = torch.from_numpy(base._balanced_row_weights(y_np[train_rows]))
    val_weights = torch.from_numpy(base._balanced_row_weights(y_np[val_rows]))
    generator = torch.Generator(device="cpu").manual_seed(0)
    best_loss, best_step, best_parameters, patience = float("inf"), 0, None, 0
    max_steps, batch_size = 5000, 256
    train_ids_tensor = torch.from_numpy(train_rows)
    for step in range(1, max_steps + 1):
        batch_positions = torch.randint(len(train_rows), (batch_size,), generator=generator)
        batch_ids = train_ids_tensor[batch_positions]
        logits = model(x[batch_ids]).reshape(-1)
        losses = functional.binary_cross_entropy_with_logits(
            logits, y[batch_ids], reduction="none")
        loss = torch.mean(losses * train_weights[batch_positions])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 250:
            continue
        model.eval()
        with torch.no_grad():
            val_logits = model(x[val_rows]).reshape(-1)
            val_loss = torch.mean(functional.binary_cross_entropy_with_logits(
                val_logits, y[val_rows], reduction="none") * val_weights).item()
        model.train()
        if val_loss < best_loss:
            best_loss, best_step = float(val_loss), step
            best_parameters = copy_module.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= 4:
                break
    if best_parameters is None:
        raise RuntimeError(f"{model_name}: no validation checkpoint was selected")
    model.load_state_dict(best_parameters)
    model.eval()
    with torch.no_grad():
        train_logits = model(x[train_rows]).reshape(-1)
        train_loss = float(torch.mean(functional.binary_cross_entropy_with_logits(
            train_logits, y[train_rows], reduction="none") * train_weights).item())
        val_logits = model(x[val_rows]).reshape(-1)
        validation_loss = float(torch.mean(functional.binary_cross_entropy_with_logits(
            val_logits, y[val_rows], reduction="none") * val_weights).item())
        probabilities = torch.sigmoid(model(x[test_rows]).reshape(-1)).cpu().numpy().astype(np.float64)
    test_labels = y_np[test_rows]
    confirmed_auc = []
    if model_name != "S-LR":
        probabilities_all = np.full(len(y_np), np.nan, dtype=np.float64)
        probabilities_all[test_rows] = probabilities
        for state_index, state_row in enumerate(manifest["states"]):
            if state_row["split"] != "test":
                continue
            state_labels = features["labels_by_state"][state_index]
            if np.any(state_labels == 1) and np.any(state_labels == 0):
                row_ids = np.arange(state_index * 8, state_index * 8 + 8, dtype=np.int64)
                auc = base._auc(state_labels, probabilities_all[row_ids])
                if auc is not None:
                    confirmed_auc.append(auc)
    selection = None
    if model_name in {"V-MLP", "V-LR"}:
        probabilities_all = np.full(len(y_np), np.nan, dtype=np.float64)
        probabilities_all[test_rows] = probabilities
        selection = {}
        for source in ("demo", "rollout"):
            state_ids = [idx for idx, row in enumerate(manifest["states"])
                         if row["split"] == "test" and row["source"] == source
                         and np.any(features["labels_by_state"][idx] == 1)
                         and np.any(features["labels_by_state"][idx] == 0)]
            samples = {"random": [], "critic": [], "verifier_argmax": [], "verifier_pass_critic": []}
            for state_index in state_ids:
                row_ids = np.arange(state_index * 8, state_index * 8 + 8, dtype=np.int64)
                ys, probs = features["labels_by_state"][state_index], probabilities_all[row_ids]
                critic_choice = int(np.argmax(critic_scores[state_index]))
                verifier_choice = int(np.argmax(probs))
                passed = np.flatnonzero(probs >= 0.5)
                policy_choice = (int(passed[np.argmax(critic_scores[state_index, passed])])
                                 if len(passed) else verifier_choice)
                samples["random"].append(float(np.mean(ys)))
                samples["critic"].append(float(ys[critic_choice]))
                samples["verifier_argmax"].append(float(ys[verifier_choice]))
                samples["verifier_pass_critic"].append(float(ys[policy_choice]))
            selection[source] = {
                "confirmed_test_state_count": len(state_ids),
                "random_success_rate": float(np.mean(samples["random"])) if state_ids else None,
                "critic_success_rate": float(np.mean(samples["critic"])) if state_ids else None,
                "verifier_argmax_success_rate": float(np.mean(samples["verifier_argmax"])) if state_ids else None,
                "verifier_pass_critic_success_rate": float(np.mean(samples["verifier_pass_critic"])) if state_ids else None,
            }
    overconfident = int(np.count_nonzero((probabilities > 0.99) | (probabilities < 0.01)))
    metrics = {
        "schema_version": "robomimic_v211b_verifier_metrics_rev7_v1",
        "model": model_name, "best_step": int(best_step), "train_loss": train_loss,
        "validation_loss": validation_loss, "test_candidate_rows": int(len(test_rows)),
        "test_positive_rows": int(np.count_nonzero(test_labels)),
        "test_auc": base._auc(test_labels, probabilities),
        "test_confirmed_state_auc_mean": float(np.mean(confirmed_auc)) if confirmed_auc else None,
        "test_confirmed_state_auc_count": len(confirmed_auc) if model_name != "S-LR" else None,
        "test_overconfident_rows": overconfident,
        "test_overconfidence_fraction": float(overconfident / len(test_rows)) if len(test_rows) else None,
        "selection_success": selection, "train_rows": int(len(train_rows)),
        "validation_rows": int(len(val_rows)), "max_steps": max_steps,
        "batch_size": batch_size, "state_mean": features["state_mean"].astype(float).tolist(),
        "state_std": features["state_std"].astype(float).tolist(),
        "labels": "task success by frame 400",
    }
    slug = {"V-MLP": "v_mlp", "V-LR": "v_lr", "S-LR": "s_lr"}[model_name]
    model_dir = OUT / "verifier"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model_name, "best_step": int(best_step),
                "state_dict": model.state_dict(), "state_mean": features["state_mean"],
                "state_std": features["state_std"], "input_dim": int(x_np.shape[1]), "seed": 0},
               model_dir / f"{slug}.pt")
    _write(model_dir / f"{slug}.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


def stage_report_rev7() -> int:
    """Regenerate the revision 6 report, then append revision 7 numeric comparisons."""
    base.stage_report()
    path = ROOT / "docs/reports/v2.1.1b_precision_verifier.md"
    old = path.read_text(encoding="utf-8")
    rev6_cf_path = base.OUT / "counterfactual_rev5.json"
    rev6_cf = json.loads(rev6_cf_path.read_text(encoding="utf-8")) if rev6_cf_path.is_file() else {}
    rev7_cf = json.loads(CF_JSON.read_text(encoding="utf-8")) if CF_JSON.is_file() else {}
    noise = json.loads(NOISE_JSON.read_text(encoding="utf-8")) if NOISE_JSON.is_file() else {}
    p0 = json.loads(P0_JSON.read_text(encoding="utf-8")) if P0_JSON.is_file() else {}
    p1 = json.loads(P1_JSON.read_text(encoding="utf-8")) if P1_JSON.is_file() else {}
    cell = lambda value: "—" if value is None else str(value)
    rev6_groups = {row["group"]: row for row in rev6_cf.get("groups", [])}
    rev7_groups = {row["group"]: row for row in rev7_cf.get("groups", [])}
    noise_by_group = {row["group"]: row for row in rev7_groups.values()}
    lines = [
        "## Revision 7", "",
        "### P0 · P1", "",
        "| 항목 | 값 |", "|---|---:|",
        f"| MemoryMax bytes | `{p0.get('memory_max_bytes', '—')}` |",
        f"| 작업 프로세스 최대 RSS bytes | `{p0.get('single_worker_max_rss_bytes', '—')}` |",
        f"| W 공식 결과 | `{p0.get('formula_worker_count', '—')}` |",
        f"| W | `{p0.get('workers', '—')}` |",
        f"| 예측 scope 최대 RSS bytes | `{p0.get('projected_scope_max_rss_bytes', '—')}` |",
        f"| P0 실측 scope 최대 RSS bytes | `{p0.get('scope_rss_bytes', '—')}` |",
        f"| scope 70% 이내 | `{p0.get('scope_within_70_percent', '—')}` |",
        f"| 공식 W 이후 최종 W 조정 | `{int(p0.get('workers', 0) < p0.get('formula_worker_count', 0)) if p0 else '—'}` |",
        f"| P1 상태 × 후보 | `{p1.get('state_count', '—')} × {p1.get('candidate_count_per_state', '—')}` |",
        f"| P1 tasks | `{p1.get('task_count', '—')}` |",
        f"| P1 label/frame/result 동일 | `{p1.get('labels_success_frames_executed_frames_equal', '—')}` |",
        f"| P1 적분 상태 최대 오차 | `{p1.get('maximum_final_integration_state_abs_error', '—')}` |",
        f"| P1 | `{p1.get('passed', '미실행')}` |", "",
        "### Counterfactual: revision 6 · revision 7", "",
        "| 그룹 | 지표 | Rev6 | Rev7 |", "|---|---|---:|---:|",
    ]
    metrics = (
        ("상태 수", "state_count"), ("후보 평균 y", "candidate_mean_y"),
        ("확정 비율", "confirmed_fraction"), ("전부 성공 비율", "all_success_fraction"),
        ("전부 실패 비율", "all_failure_fraction"),
        ("critic 선택 실패율", "critic_selected_failure_rate_confirmed"),
        ("무작위 실패율", "random_failure_rate_confirmed"),
    )
    for group in base.GROUP_ORDER:
        row6, row7 = rev6_groups.get(group, {}), rev7_groups.get(group, {})
        for label, key in metrics:
            lines.append(f"| {group} | {label} | `{cell(row6.get(key))}` | `{cell(row7.get(key))}` |")
        noise_row = noise_by_group.get(group, {})
        lines.append(f"| {group} | 노이즈 재실행 수 | `{cell(row6.get('noise_rerun_count'))}` | `{cell(noise_row.get('noise_rerun_count'))}` |")
        lines.append(f"| {group} | 노이즈 label 변경 비율 | `{cell(row6.get('noise_label_changed_fraction'))}` | `{cell(noise_row.get('noise_label_changed_fraction'))}` |")
    lines.extend(["", "### Verifier: revision 6 · revision 7", "",
                  "| 모델 | 지표 | Rev6 | Rev7 |", "|---|---|---:|---:|"])
    for name, slug in (("V-MLP", "v_mlp"), ("V-LR", "v_lr"), ("S-LR", "s_lr")):
        old_path = base.OUT / "verifier" / f"{slug}.json"
        new_path = OUT / "verifier" / f"{slug}.json"
        old_metrics = json.loads(old_path.read_text(encoding="utf-8")) if old_path.is_file() else {}
        new_metrics = json.loads(new_path.read_text(encoding="utf-8")) if new_path.is_file() else {}
        for label, key in (("test AUC", "test_auc"),
                           ("상태 내 AUC", "test_confirmed_state_auc_mean"),
                           ("과신 비율", "test_overconfidence_fraction")):
            lines.append(f"| {name} | {label} | `{cell(old_metrics.get(key))}` | `{cell(new_metrics.get(key))}` |")
        if name in {"V-MLP", "V-LR"}:
            for source in ("demo", "rollout"):
                for label, key in (("무작위 성공률", "random_success_rate"),
                                   ("critic 성공률", "critic_success_rate"),
                                   ("verifier argmax 성공률", "verifier_argmax_success_rate"),
                                   ("verifier 통과 후보 중 critic 성공률", "verifier_pass_critic_success_rate")):
                    old_value = (old_metrics.get("selection_success") or {}).get(source, {}).get(key)
                    new_value = (new_metrics.get("selection_success") or {}).get(source, {}).get(key)
                    lines.append(f"| {name} {source} | {label} | `{cell(old_value)}` | `{cell(new_value)}` |")
    lines.extend(["", "### Revision 7 label and worker data", "",
                  f"상태 수: `{rev7_cf.get('state_count', '—')}`; 후보 수: `{rev7_cf.get('candidate_count', '—')}`; "
                  f"확정 상태 수: `{rev7_cf.get('confirmed_state_count', '—')}`; "
                  f"noise check: `{noise.get('noise_check_state_count', '—')}` / "
                  f"`{noise.get('noise_label_changed_count', '—')}` / "
                  f"`{noise.get('noise_label_changed_fraction', '—')}`.",
                  f"Counterfactual snapshot copy count: `{rev7_cf.get('snapshot_copy_count', '—')}`; "
                  f"copy seconds sum: `{rev7_cf.get('snapshot_copy_seconds_total', '—')}`; "
                  f"copy RSS delta max bytes: `{rev7_cf.get('snapshot_copy_rss_delta_bytes_max', '—')}`.",
                  f"Worker count: `{rev7_cf.get('workers', '—')}`; worker max RSS bytes: "
                  f"`{rev7_cf.get('worker_max_rss_bytes', '—')}`.", ""])
    marker = "## 5. 수치"
    if marker in old:
        old = old.replace(marker, "\n".join(lines) + "\n\n" + marker, 1)
    else:
        marker = "## 6. 단계별 자원"
        old = old.replace(marker, "\n".join(lines) + "\n\n" + marker, 1)
    resource_start = old.find("## 6. 단계별 자원")
    push_start = old.find("## 7. 산출물, 커밋, push 명령", resource_start)
    if resource_start >= 0 and push_start > resource_start:
        section = old[resource_start:push_start]
        section = section.replace(
            "| 단계 | MemoryMax GiB | wall time | 최대 RSS KiB | 종료 코드 |",
            "| 단계 | MemoryMax GiB | wall time | 최대 RSS KiB | scope 최대 RSS KiB | 종료 코드 |",
            1,
        ).replace("|---|---:|---:|---:|---:|", "|---|---:|---:|---:|---:|---:|", 1)
        section_lines = section.splitlines()
        transformed = []
        for line in section_lines:
            if line.startswith("| ") and not line.startswith("| 단계 ") and not line.startswith("|---"):
                cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                if len(cells) == 5:
                    line = "| " + " | ".join(cells[:4] + ["—", cells[4]]) + " |"
            transformed.append(line)
        section = "\n".join(transformed)
        resource_rows = []
        for resource_path in sorted((OUT / "logs").rglob("*.resources.json")):
            try:
                record = json.loads(resource_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            stage = "rev7/" + resource_path.name.removesuffix(".resources.json")
            scope_kib = (record.get("maximum_scope_rss_bytes") // 1024
                         if record.get("maximum_scope_rss_bytes") is not None else "—")
            main_kib = record.get("maximum_rss_kib", "—")
            resource_rows.append(
                f"| {stage} | `{record.get('memory_max_gib', '—')}` | "
                f"`{record.get('wall_time', '—')}` | `{main_kib}` | `{scope_kib}` | "
                f"`{record.get('exit_code', '—')}` |"
            )
        if resource_rows:
            section = section.rstrip() + "\n" + "\n".join(resource_rows) + "\n\n"
        old = old[:resource_start] + section + old[push_start:]
    path.write_text(old, encoding="utf-8")
    print(json.dumps({"report": str(path), "revision7_counterfactual": CF_JSON.is_file(),
                      "revision7_verifiers": len(list((OUT / "verifier").glob("*.json")))},
                     indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select_rev7", "p0_rev7", "p1_rev7",
                                           "counterfactual_rev7", "noise_rev7",
                                           "verifier_rev7", "report_rev7"))
    parser.add_argument("--model", choices=base.MODEL_NAMES)
    args = parser.parse_args()
    if args.stage == "verifier_rev7":
        if args.model is None:
            parser.error("verifier_rev7 requires --model")
        return stage_verifier_rev7(args.model)
    dispatch = {
        "select_rev7": stage_select_rev7, "p0_rev7": stage_p0_rev7,
        "p1_rev7": stage_p1_rev7, "counterfactual_rev7": stage_counterfactual_rev7,
        "noise_rev7": stage_noise_rev7, "report_rev7": stage_report_rev7,
    }
    return dispatch[args.stage]()


if __name__ == "__main__":
    raise SystemExit(main())
