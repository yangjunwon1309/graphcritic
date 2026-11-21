#!/usr/bin/env python3
"""Full-state branch rollback and v2.0u D0/O1 oracle evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
for entry in (str(ROOT), str(DQC), str(ROOT / "experiments")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import jax
import mujoco
import numpy as np
from scipy.stats import binomtest

import v20t_oracle_lookahead as v20t
from utils.robomimic import make_robomimic_env


OUT = ROOT / "outputs/robomimic/square_mh/v20u"
R0 = ROOT / "outputs/robomimic/square_mh/v20q/r0"
EPISODES = 50
N_CANDIDATES = 4
HORIZON = 5
ACTION_DIM = 7
ACTION_SIZE = HORIZON * ACTION_DIM
GAMMA = 0.995
D0_TOLERANCES = {"qpos": 1e-8, "qvel": 1e-6}
INTEGRATION_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
_NO_VALUE = object()


@dataclass(frozen=True)
class _RandomStateSnapshot:
    kind: str
    state: Any


@dataclass(frozen=True)
class _ObjectStateSnapshot:
    object_type: type
    attributes: dict[str, Any]


def _clone_state_value(value: Any):
    """Copy only state trees; preserve references to runtime objects."""
    if isinstance(value, np.random.RandomState):
        return _RandomStateSnapshot("numpy_random_state", value.get_state())
    if isinstance(value, np.random.Generator):
        return _RandomStateSnapshot("numpy_generator", _clone_state_value(value.bit_generator.state))
    if isinstance(value, random.Random):
        return _RandomStateSnapshot("python_random", value.getstate())
    if isinstance(value, _RandomStateSnapshot):
        return _RandomStateSnapshot(value.kind, _clone_state_value(value.state))
    if isinstance(value, _ObjectStateSnapshot):
        return _ObjectStateSnapshot(value.object_type, _clone_state_value(value.attributes))
    if type(value).__module__ == "robosuite.utils.buffers":
        attrs = _clone_state_value(vars(value))
        if attrs is not _NO_VALUE:
            return _ObjectStateSnapshot(type(value), attrs)
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, np.generic):
        return value.copy()
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            copied_key = _clone_state_value(key)
            copied_item = _clone_state_value(item)
            if copied_key is _NO_VALUE or copied_item is _NO_VALUE:
                return _NO_VALUE
            items.append((copied_key, copied_item))
        try:
            return type(value)(items)
        except Exception:
            return dict(items)
    if isinstance(value, list):
        result = [_clone_state_value(item) for item in value]
        return _NO_VALUE if any(item is _NO_VALUE for item in result) else result
    if isinstance(value, tuple):
        result = tuple(_clone_state_value(item) for item in value)
        if any(item is _NO_VALUE for item in result):
            return _NO_VALUE
        if hasattr(value, "_fields"):
            return type(value)(*result)
        return result
    if isinstance(value, set):
        result = [_clone_state_value(item) for item in value]
        return _NO_VALUE if any(item is _NO_VALUE for item in result) else set(result)
    return _NO_VALUE


def _runtime_objects(wrapper) -> list[tuple[str, object]]:
    """Objects whose mutable Python state participates in robosuite stepping."""
    robomimic_env = wrapper.env
    suite_env = robomimic_env.env
    objects: list[tuple[str, object]] = [
        ("lowdim_wrapper", wrapper),
        ("env_robosuite", robomimic_env),
        ("robosuite_env", suite_env),
    ]
    for robot_index, robot in enumerate(getattr(suite_env, "robots", ())):
        prefix = f"robot[{robot_index}]"
        objects.append((prefix, robot))
        composite = getattr(robot, "composite_controller", None)
        if composite is not None:
            objects.append((f"{prefix}.composite_controller", composite))
            for part_name, controller in getattr(composite, "part_controllers", {}).items():
                part_prefix = f"{prefix}.controller[{part_name}]"
                objects.append((part_prefix, controller))
                for interp_name in ("interpolator_pos", "interpolator_ori"):
                    interpolator = getattr(controller, interp_name, None)
                    if interpolator is not None:
                        objects.append((f"{part_prefix}.{interp_name}", interpolator))
            for part_name, gripper in getattr(composite, "grippers", {}).items():
                objects.append((f"{prefix}.gripper[{part_name}]", gripper))
        robot_grippers = getattr(robot, "gripper", None)
        if isinstance(robot_grippers, dict):
            for part_name, gripper in robot_grippers.items():
                label = f"{prefix}.robot_gripper[{part_name}]"
                if all(existing is not gripper for _, existing in objects):
                    objects.append((label, gripper))
    for name, observable in getattr(suite_env, "_observables", {}).items():
        objects.append((f"observable[{name}]", observable))
    # Some wrapper versions keep the active observable set on the viewer.
    viewer = getattr(suite_env, "viewer", None)
    if viewer is not None:
        objects.append(("viewer", viewer))
        for name, observable in getattr(viewer, "_observables", {}).items():
            objects.append((f"viewer.observable[{name}]", observable))
    return objects


def _global_rng_state():
    return {"numpy": np.random.get_state(), "python": random.getstate()}


def _set_global_rng_state(state) -> None:
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def _snapshot_wrapper(wrapper) -> dict:
    suite_env = wrapper.env.env
    model = suite_env.sim.model._model
    data = suite_env.sim.data._data
    state = np.empty(mujoco.mj_stateSize(model, INTEGRATION_STATE), dtype=np.float64)
    mujoco.mj_getState(model, data, state, INTEGRATION_STATE)
    entries = []
    for label, obj in _runtime_objects(wrapper):
        attrs = {}
        for name, value in vars(obj).items():
            snapshot_value = _clone_state_value(value)
            if snapshot_value is not _NO_VALUE:
                attrs[name] = snapshot_value
        entries.append((label, attrs))
    return {
        "state": state,
        "objects": entries,
        "global_rng": _global_rng_state(),
    }


def _runtime_state_manifest(wrapper) -> dict[str, dict[str, list[str]]]:
    manifest = {}
    for label, obj in _runtime_objects(wrapper):
        present = sorted(vars(obj))
        restored = []
        for name, value in vars(obj).items():
            if _clone_state_value(value) is not _NO_VALUE:
                restored.append(name)
        manifest[label] = {
            "present": present,
            "restored": sorted(restored),
            "not_restored": sorted(set(present) - set(restored)),
        }
    return manifest


def _restore_attribute(obj, name: str, value: Any) -> None:
    current = getattr(obj, name, None)
    if isinstance(value, _RandomStateSnapshot):
        if value.kind == "numpy_random_state" and isinstance(current, np.random.RandomState):
            current.set_state(value.state)
        elif value.kind == "numpy_generator" and isinstance(current, np.random.Generator):
            current.bit_generator.state = _clone_state_value(value.state)
        elif value.kind == "python_random" and isinstance(current, random.Random):
            current.setstate(value.state)
        else:
            raise RuntimeError(f"runtime RNG type mismatch while restoring {name}")
        return
    setattr(obj, name, _restore_state_value(current, value))


def _restore_state_value(current: Any, value: Any) -> Any:
    if isinstance(value, _RandomStateSnapshot):
        if value.kind == "numpy_random_state" and isinstance(current, np.random.RandomState):
            current.set_state(value.state)
        elif value.kind == "numpy_generator" and isinstance(current, np.random.Generator):
            current.bit_generator.state = _clone_state_value(value.state)
        elif value.kind == "python_random" and isinstance(current, random.Random):
            current.setstate(value.state)
        else:
            raise RuntimeError("runtime RNG type mismatch in nested state")
        return current
    if isinstance(value, _ObjectStateSnapshot):
        target = current if type(current) is value.object_type else value.object_type.__new__(value.object_type)
        for name, child in value.attributes.items():
            old_child = getattr(target, name, None)
            setattr(target, name, _restore_state_value(old_child, child))
        return target
    if isinstance(value, dict):
        try:
            result = type(value)()
        except Exception:
            result = {}
        for key, child in value.items():
            old_child = current.get(key) if isinstance(current, dict) else None
            result[_restore_state_value(None, key)] = _restore_state_value(old_child, child)
        return result
    if isinstance(value, list):
        return [_restore_state_value(current[i] if isinstance(current, list) and i < len(current) else None, child)
                for i, child in enumerate(value)]
    if isinstance(value, tuple):
        restored = tuple(_restore_state_value(current[i] if isinstance(current, tuple) and i < len(current) else None, child)
                         for i, child in enumerate(value))
        if hasattr(value, "_fields"):
            return type(value)(*restored)
        return restored
    if isinstance(value, set):
        return {_restore_state_value(None, child) for child in value}
    return _clone_state_value(value)


def _restore_wrapper(snapshot: dict, wrapper) -> None:
    suite_env = wrapper.env.env
    model = suite_env.sim.model._model
    data = suite_env.sim.data._data
    expected_size = mujoco.mj_stateSize(model, INTEGRATION_STATE)
    if snapshot["state"].shape != (expected_size,):
        raise ValueError("MuJoCo integration-state shape mismatch across branch environments")
    mujoco.mj_setState(model, data, snapshot["state"], INTEGRATION_STATE)
    mujoco.mj_forward(model, data)

    objects = dict(_runtime_objects(wrapper))
    if set(objects) != {label for label, _ in snapshot["objects"]}:
        raise RuntimeError("branch and main runtime object topology differs")
    for label, attrs in snapshot["objects"]:
        obj = objects[label]
        for name, value in attrs.items():
            _restore_attribute(obj, name, value)
    _set_global_rng_state(snapshot["global_rng"])


def _mujoco_integration_fields(env) -> list[str]:
    data = env.env.env.sim.data
    names = (
        "time", "qpos", "qvel", "act", "history", "qacc_warmstart", "ctrl",
        "qfrc_applied", "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat",
        "userdata", "plugin_state",
    )
    return [name for name in names if hasattr(data, name)]


def _data_arrays(env) -> tuple[np.ndarray, np.ndarray]:
    data = env.env.env.sim.data
    return np.asarray(data.qpos).copy(), np.asarray(data.qvel).copy()


def _max_delta(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        return float("inf")
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def _execute_chunk(env, chunk: np.ndarray, max_steps: int = HORIZON) -> dict:
    observation = None
    success = False
    used = 0
    done = False
    trace = []
    last_info = {}
    for action in np.asarray(chunk[:max_steps], dtype=np.float32):
        observation, _, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
        observation = np.asarray(observation, dtype=np.float32)
        trace.append(observation.copy())
        last_info = info
        used += 1
        success = success or bool(info.get("success", 0))
        done = bool(terminated or truncated)
        if done:
            break
    qpos, qvel = _data_arrays(env)
    return {"observation": observation, "success": success, "done": done,
            "used": used, "qpos": qpos, "qvel": qvel, "trace": trace,
            "info": last_info}


def _flat_state(env) -> np.ndarray:
    return np.asarray(env.env.get_state()["states"], dtype=np.float64)


def _read_r0_episode(seed: int) -> dict[str, np.ndarray | str | bool | int]:
    path = R0 / f"episode_{seed:02d}.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {
            "observations": np.asarray(archive["observations"], dtype=np.float32),
            "action_chunks": np.asarray(archive["action_chunks"], dtype=np.float32).reshape(-1, HORIZON, ACTION_DIM),
            "frames": np.asarray(archive["frames"], dtype=np.int32),
            "sim_states": np.asarray(archive["sim_states"], dtype=np.float64),
            "executed_action_counts": np.asarray(archive["executed_action_counts"], dtype=np.int8),
            "episode_meta": str(archive["episode_meta"].item()),
            "sim_model_xml": str(archive["sim_model_xml"].item()),
            "success": bool(archive["success"].item()),
            "length": int(archive["length"].item()),
        }


def _replay_r0_episode(
    env, seed: int, snapshot_decisions: set[int] | None = None,
) -> dict:
    saved = _read_r0_episode(seed)
    observation, _ = env.reset(options={"seed": seed})
    observation = np.asarray(observation, dtype=np.float32)
    frame_observations = [observation.copy()]
    decision_rows = []
    saved_observation_max = 0.0
    saved_flat_max = 0.0
    for decision, (chunk, count, frame) in enumerate(zip(
        saved["action_chunks"], saved["executed_action_counts"], saved["frames"]
    )):
        actual_flat = _flat_state(env)
        saved_flat = saved["sim_states"][decision]
        saved_flat_max = max(saved_flat_max, _max_delta(actual_flat, saved_flat))
        saved_observation_max = max(
            saved_observation_max,
            _max_delta(observation, saved["observations"][decision]),
        )
        row = {
            "seed": int(seed),
            "decision": decision,
            "frame": int(frame),
            "saved_flat": saved_flat.copy(),
            "saved_observation": saved["observations"][decision].copy(),
            "chunk": chunk.copy(),
        }
        if snapshot_decisions is not None and decision in snapshot_decisions:
            row["runtime_snapshot"] = _snapshot_wrapper(env)
        decision_rows.append(row)
        n = int(count)
        for action in chunk[:n]:
            observation, _, terminated, truncated, _ = env.step(np.clip(action, -1.0, 1.0))
            observation = np.asarray(observation, dtype=np.float32)
            frame_observations.append(observation.copy())
            if terminated or truncated:
                break
    decision_frames = [row["frame"] for row in decision_rows]
    labels, settling_frame, first_move = v20t._phase_labels(frame_observations, decision_frames)
    for row, label in zip(decision_rows, labels):
        row["phase"] = label
    return {
        "seed": seed,
        "saved": saved,
        "decisions": decision_rows,
        "frame_observations": frame_observations,
        "settling_frame": settling_frame,
        "first_move_frame": first_move,
        "saved_flat_max_abs": saved_flat_max,
        "saved_observation_max_abs": saved_observation_max,
        "replayed_success": bool(env.get_episode_info()["return"] > 0),
        "replayed_length": int(env.get_episode_info()["length"]),
    }


def _pick_d0_rows(replayed: list[dict], mode: str) -> tuple[list[dict], dict]:
    rows = [row for episode in replayed for row in episode["decisions"]]
    pre = [row for row in rows if row["phase"] == "pre_move"]
    post = [row for row in rows if row["phase"] == "post_move"]
    if mode == "seed0":
        # The seed-0 episode is kept intact; when it has fewer than 15 states
        # in a phase, use every unique state in that phase and report the count.
        chosen_pre = pre[:15]
        chosen_post = post[:15]
    elif mode == "repeat_seed0":
        if not pre or not post:
            raise RuntimeError("cannot repeat phase samples when one phase has no seed-0 decision")
        chosen_pre = [pre[i % len(pre)] for i in range(15)]
        chosen_post = [post[i % len(post)] for i in range(15)]
    elif mode == "all_seeds":
        if len(pre) < 15 or len(post) < 15:
            raise RuntimeError("all R0 episodes do not contain 15 decisions in each phase")
        chosen_pre = [pre[i] for i in np.rint(np.linspace(0, len(pre) - 1, 15)).astype(int)]
        chosen_post = [post[i] for i in np.rint(np.linspace(0, len(post) - 1, 15)).astype(int)]
    else:
        raise ValueError(f"unsupported D0 sample mode: {mode}")
    return chosen_pre + chosen_post, {
        "requested_per_phase": 15,
        "available_pre_move": len(pre),
        "available_post_move": len(post),
        "selected_pre_move": len(chosen_pre),
        "selected_post_move": len(chosen_post),
        "mode": mode,
    }


def _candidate_errors(rows: list[dict], field: str) -> dict:
    values = np.asarray([row[field] for row in rows], dtype=np.float64)
    if not values.size:
        return {"n": 0, "p50": None, "p99": None, "max": None}
    return {"n": int(values.size), "p50": float(np.percentile(values, 50)),
            "p99": float(np.percentile(values, 99)), "max": float(np.max(values))}


def _decision_maxes(rows: list[dict], method: str, field: str) -> dict:
    by_decision: dict[str, list[float]] = {}
    for row in rows:
        by_decision.setdefault(row["decision_key"], []).append(float(row[field]))
    values = np.asarray([max(items) for items in by_decision.values()], dtype=np.float64)
    return {"n": int(values.size), "p50": float(np.percentile(values, 50)),
            "p99": float(np.percentile(values, 99)), "max": float(np.max(values)),
            "passed": bool(np.all(values < D0_TOLERANCES[method]))}


def _old_reset_to(branch_env, saved: dict, frame: int, chunk: np.ndarray) -> dict:
    payload = {"states": saved["saved_flat"].copy(), "model": saved["model"]}
    if saved.get("episode_meta"):
        payload["ep_meta"] = saved["episode_meta"]
    rng = v20t._copy_rng_state()
    try:
        branch_env.env.reset_to(payload)
        branch_env.t = int(frame)
        branch_env.episode_length = int(frame)
        branch_env.episode_return = 0.0
        return _execute_chunk(branch_env, chunk)
    finally:
        v20t._restore_rng_state(rng)


def run_d0(output: Path, sample_mode: str = "all_seeds") -> dict:
    actor, actor_view, actor_dataset, _, _ = v20t._restore_agent(v20t.P1_RUN, v20t.P1_TARGET)
    main_env = make_robomimic_env("square", seed=0)
    branch_env = make_robomimic_env("square", seed=0)
    try:
        scan_seeds = list(range(EPISODES)) if sample_mode == "all_seeds" else [0]
        scans = [_replay_r0_episode(main_env, seed) for seed in scan_seeds]
        selected, sample = _pick_d0_rows(scans, sample_mode)
        # Replaying to each selected state captures all hidden Python runtime
        # fields after exactly the R0 action prefix.
        selected_ids = {(row["seed"], row["decision"], row["phase"]) for row in selected}
        prepared_by_id = {}
        for seed in sorted({row["seed"] for row in selected}):
            selected_for_seed = {row["decision"] for row in selected if row["seed"] == seed}
            prepared = _replay_r0_episode(main_env, seed, snapshot_decisions=selected_for_seed)
            for row in prepared["decisions"]:
                if "runtime_snapshot" in row:
                    prepared_by_id[(row["seed"], row["decision"], row["phase"])] = row
        selected = [prepared_by_id[key] for key in sorted(selected_ids)]
        if len(selected) != len(selected_ids):
            raise RuntimeError("selected D0 row is missing from replayed R0 episode")

        old_a, old_b, fixed_a, fixed_b = [], [], [], []
        for row in selected:
            chunk = v20t._sample_chunks(actor, row["saved_observation"], row["seed"], row["decision"])
            source_snapshot = row["runtime_snapshot"]
            saved_episode = _read_r0_episode(row["seed"])
            state_desc = {
                "decision_key": f"seed{row['seed']}:{row['decision']}",
                "seed": int(row["seed"]),
                "decision": int(row["decision"]),
                "frame": int(row["frame"]),
                "phase": row["phase"],
            }
            # The original v2.0t reset_to branch is evaluated against a main-env
            # run restored to the same R0 replay state for every candidate.
            for candidate in range(N_CANDIDATES):
                old_branch = _old_reset_to(branch_env, {
                    "saved_flat": row["saved_flat"], "model": saved_episode["sim_model_xml"],
                    "episode_meta": saved_episode["episode_meta"],
                }, row["frame"], chunk[candidate])
                _restore_wrapper(source_snapshot, main_env)
                old_main = _execute_chunk(main_env, chunk[candidate])
                old_a.append({**state_desc, "qpos": _max_delta(old_branch["qpos"], old_main["qpos"]),
                              "qvel": _max_delta(old_branch["qvel"], old_main["qvel"])})
                _restore_wrapper(source_snapshot, main_env)
                old_repeat = _old_reset_to(branch_env, {
                    "saved_flat": row["saved_flat"], "model": saved_episode["sim_model_xml"],
                    "episode_meta": saved_episode["episode_meta"],
                }, row["frame"], chunk[candidate])
                old_b.append({**state_desc, "qpos": _max_delta(old_branch["qpos"], old_repeat["qpos"]),
                              "qvel": _max_delta(old_branch["qvel"], old_repeat["qvel"])})

            for candidate in range(N_CANDIDATES):
                _restore_wrapper(source_snapshot, branch_env)
                fixed_branch_1 = _execute_chunk(branch_env, chunk[candidate])
                _restore_wrapper(source_snapshot, branch_env)
                fixed_branch_2 = _execute_chunk(branch_env, chunk[candidate])
                fixed_b.append({**state_desc, "qpos": _max_delta(fixed_branch_1["qpos"], fixed_branch_2["qpos"]),
                                "qvel": _max_delta(fixed_branch_1["qvel"], fixed_branch_2["qvel"])})
                _restore_wrapper(source_snapshot, main_env)
                fixed_main = _execute_chunk(main_env, chunk[candidate])
                fixed_a.append({**state_desc, "qpos": _max_delta(fixed_branch_1["qpos"], fixed_main["qpos"]),
                                "qvel": _max_delta(fixed_branch_1["qvel"], fixed_main["qvel"])})
                _restore_wrapper(source_snapshot, main_env)

        stats = {}
        for name, rows in (("old_a", old_a), ("old_b", old_b), ("fixed_a", fixed_a), ("fixed_b", fixed_b)):
            stats[name] = {
                "candidate_level": {"qpos": _candidate_errors([{"qpos": x["qpos"]} for x in rows], "qpos"),
                                    "qvel": _candidate_errors([{"qvel": x["qvel"]} for x in rows], "qvel")},
                "per_decision_max": {"qpos": _decision_maxes(rows, "qpos", "qpos"),
                                     "qvel": _decision_maxes(rows, "qvel", "qvel")},
            }
        passed = all(
            stats[f"fixed_{kind}"]["per_decision_max"][axis]["passed"]
            for kind in ("a", "b") for axis in ("qpos", "qvel")
        )
        result = {
            "schema_version": "robomimic_v20u_d0_v1",
            "sample": sample,
            "sampled_decisions": [{k: row[k] for k in ("seed", "decision", "frame", "phase")} for row in selected],
            "r0_replay": {
                "episodes": [{
                    "seed": episode["seed"],
                    "decision_count": len(episode["decisions"]),
                    "first_move_frame": episode["first_move_frame"],
                    "settling_frame": episode["settling_frame"],
                    "saved_flat_max_abs": episode["saved_flat_max_abs"],
                    "saved_observation_max_abs": episode["saved_observation_max_abs"],
                    "success_saved": episode["saved"]["success"],
                    "success_replayed": episode["replayed_success"],
                    "length_saved": episode["saved"]["length"],
                    "length_replayed": episode["replayed_length"],
                } for episode in scans],
            },
            "integration_state": {
                "enum": "mjSTATE_INTEGRATION",
                "length": int(mujoco.mj_stateSize(main_env.env.env.sim.model._model, INTEGRATION_STATE)),
                "fields_present": _mujoco_integration_fields(main_env),
            },
            "comparisons": {
                "old_v20t_reset_to": stats["old_a"],
                "old_v20t_repeat_reset_to": stats["old_b"],
                "fixed_branch_vs_main": stats["fixed_a"],
                "fixed_branch_repeat": stats["fixed_b"],
            },
            "passed": passed,
            "field_paths": [label for label, _ in _runtime_objects(main_env)],
            "runtime_state_manifest": _runtime_state_manifest(main_env),
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "d0.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k not in {"sampled_decisions"}}, indent=2), flush=True)
        return result
    finally:
        v20t._close_env(branch_env)
        v20t._close_env(main_env)
        del actor, actor_view, actor_dataset


def _stats(values: list[float] | np.ndarray) -> dict:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(array):
        return {"n": 0, "p10": None, "p50": None, "p90": None}
    p10, p50, p90 = np.percentile(array, [10, 50, 90])
    return {"n": int(array.size), "p10": float(p10), "p50": float(p50), "p90": float(p90)}


def run_o1(output: Path) -> dict:
    d0 = json.loads((OUT / "d0" / "d0.json").read_text())
    if not d0.get("passed"):
        raise RuntimeError("D0 failed; v2.0u O1 is gated off")
    actor, actor_view, actor_dataset, _, _ = v20t._restore_agent(v20t.P1_RUN, v20t.P1_TARGET)
    critic, critic_view, critic_dataset, _, _ = v20t._restore_agent(v20t.P2_RUN, v20t.P2_TARGET)
    main_env = make_robomimic_env("square", seed=0)
    branch_env = make_robomimic_env("square", seed=0)
    episode_rows = []
    spread_by_phase = {"pre_move": [], "post_move": []}
    qpos_errors, qvel_errors = [], []
    try:
        for seed in range(EPISODES):
            observation, _ = main_env.reset(options={"seed": seed})
            observation = np.asarray(observation, dtype=np.float32)
            frame_observations = [observation.copy()]
            decision_frames, decision_states = [], []
            chunks_all, successor_obs_all, values_all, t_hat_all = [], [], [], []
            choice_all, candidate_success_all, branch_steps_all = [], [], []
            selected_qpos_delta, selected_qvel_delta = [], []
            length, decision, done, final_info = 0, 0, False, {}
            while not done:
                frame = length
                source_snapshot = _snapshot_wrapper(main_env)
                chunks = v20t._sample_chunks(actor, observation, seed, decision)
                branch_results = []
                for candidate in range(N_CANDIDATES):
                    _restore_wrapper(source_snapshot, branch_env)
                    branch_results.append(_execute_chunk(branch_env, chunks[candidate]))
                successor_obs = np.asarray([row["observation"] for row in branch_results], dtype=np.float32)
                values, _ = v20t._score_successors(actor, critic, successor_obs, seed, decision)
                t_hat = np.log(np.clip(values.astype(np.float64), 1e-6, 1.0 - 1e-6)) / np.log(GAMMA)
                chosen = int(np.argmax(values))
                chosen_branch = branch_results[chosen]
                _restore_wrapper(source_snapshot, main_env)
                actual = _execute_chunk(main_env, chunks[chosen])
                qpos_errors.append(_max_delta(actual["qpos"], chosen_branch["qpos"]))
                qvel_errors.append(_max_delta(actual["qvel"], chosen_branch["qvel"]))
                observation = actual["observation"]
                frame_observations.extend(actual["trace"])
                length += actual["used"]
                done = actual["done"]
                final_info = actual["info"] or final_info

                decision_frames.append(frame)
                decision_states.append(source_snapshot["state"].copy())
                chunks_all.append(chunks.copy())
                successor_obs_all.append(successor_obs)
                values_all.append(values.copy())
                t_hat_all.append(t_hat.astype(np.float32))
                choice_all.append(chosen)
                candidate_success_all.append([row["success"] for row in branch_results])
                branch_steps_all.append([row["used"] for row in branch_results])
                decision += 1
                if actual["used"] <= 0:
                    raise RuntimeError("O1 main environment did not execute a candidate action")

            labels, settling_frame, first_move = v20t._phase_labels(frame_observations, decision_frames)
            spreads = np.asarray([np.max(row) - np.min(row) for row in t_hat_all], dtype=np.float64)
            for phase in ("pre_move", "post_move"):
                spread_by_phase[phase].extend(spreads[np.asarray(labels) == phase].tolist())
            arrays = {
                "decision_frames": np.asarray(decision_frames, dtype=np.int32),
                "decision_sim_states": np.asarray(decision_states, dtype=np.float64),
                "candidate_chunks": np.asarray(chunks_all, dtype=np.float32),
                "successor_observations": np.asarray(successor_obs_all, dtype=np.float32),
                "candidate_vhat": np.asarray(values_all, dtype=np.float32),
                "candidate_t_hat": np.asarray(t_hat_all, dtype=np.float32),
                "selected_candidate": np.asarray(choice_all, dtype=np.int8),
                "branch_success": np.asarray(candidate_success_all, dtype=np.bool_),
                "branch_executed_steps": np.asarray(branch_steps_all, dtype=np.int8),
                "selected_qpos_max_abs_diff": np.asarray(qpos_errors[-decision:], dtype=np.float64),
                "selected_qvel_max_abs_diff": np.asarray(qvel_errors[-decision:], dtype=np.float64),
                "decision_phase": np.asarray(labels, dtype="U10"),
                "frame_observations": np.asarray(frame_observations, dtype=np.float32),
            }
            output.mkdir(parents=True, exist_ok=True)
            episode_path = output / f"episode_{seed:02d}.npz"
            np.savez_compressed(
                episode_path, **arrays,
                success=np.asarray(bool(final_info.get("success", 0)), dtype=np.bool_),
                success_frame=np.asarray(length if final_info.get("success", 0) else -1, dtype=np.int32),
                length=np.asarray(length, dtype=np.int32),
                settling_frame=np.asarray(-1 if settling_frame is None else settling_frame, dtype=np.int32),
                first_move_frame=np.asarray(-1 if first_move is None else first_move, dtype=np.int32),
            )
            episode_rows.append({
                "reset_seed": seed, "success": bool(final_info.get("success", 0)),
                "success_frame": int(length if final_info.get("success", 0) else -1),
                "length": int(length), "decision_count": decision,
                "first_move_frame": first_move, "rollout_npz": str(episode_path.relative_to(ROOT)),
            })
            print(f"O1 seed={seed:02d} success={int(episode_rows[-1]['success'])} length={length} decisions={decision}", flush=True)
            del arrays, frame_observations

        successes = [row["success"] for row in episode_rows]
        successful_lengths = [row["length"] for row in episode_rows if row["success"]]
        result = {
            "schema_version": "robomimic_v20u_oracle_lookahead_v1",
            "variant": "O1-full-runtime-restore", "task": "square-mh-low_dim",
            "actor_run": str(v20t.P1_RUN.relative_to(ROOT)), "actor_checkpoint_step": 300_000,
            "critic_run": str(v20t.P2_RUN.relative_to(ROOT)), "critic_checkpoint_step": 300_000,
            "episodes": EPISODES, "successes": int(sum(successes)),
            "success_rate": float(np.mean(successes)),
            "success_episode_length_p50": float(np.percentile(successful_lengths, 50)) if successful_lengths else None,
            "candidate_count": N_CANDIDATES,
            "candidate_noise": "v2.0t fixed PRNGKey folded with (reset_seed, decision), first four of 32",
            "value_definition": "mean of four fixed-noise actor sample q values; each q is mean(sigmoid(two action_critic heads))",
            "selection": "argmax successor Vhat after exact runtime state restore",
            "phase_definition": "v2.0g settling_movement_nodes(enabled=True)",
            "range_t_hat_frames": {
                "all": _stats(spread_by_phase["pre_move"] + spread_by_phase["post_move"]),
                "pre_move": _stats(spread_by_phase["pre_move"]),
                "post_move": _stats(spread_by_phase["post_move"]),
                "fraction_at_least_5_frames": float(np.mean(np.asarray(spread_by_phase["pre_move"] + spread_by_phase["post_move"]) >= 5.0)),
                "at_least_5_frames_by_phase": {phase: float(np.mean(np.asarray(values) >= 5.0)) if values else None
                                                 for phase, values in spread_by_phase.items()},
            },
            "determinism": {
                "qpos_selected_branch_vs_main_max_abs": {"n": len(qpos_errors), "p99": float(np.percentile(qpos_errors, 99)), "max": float(np.max(qpos_errors))},
                "qvel_selected_branch_vs_main_max_abs": {"n": len(qvel_errors), "p99": float(np.percentile(qvel_errors, 99)), "max": float(np.max(qvel_errors))},
            },
            "episode_results": episode_rows,
        }
        (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return result
    finally:
        v20t._close_env(branch_env)
        v20t._close_env(main_env)
        del actor, critic, actor_view, actor_dataset, critic_view, critic_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("d0", "o1"))
    parser.add_argument("--sample-mode", choices=("seed0", "all_seeds"), default="all_seeds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "d0":
        run_d0(args.output.resolve(), args.sample_mode)
    else:
        run_o1(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
