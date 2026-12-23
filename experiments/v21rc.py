#!/usr/bin/env python3
"""Offline Can / Square grasp-recovery evaluation for v2.1pm-cs full-E."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "third_party/dqc"),
                str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql")]
OUT = ROOT / "outputs/robomimic/v21rc"
TASKS = ("canwo", "canwb", "sqwo", "sqwb")
STEPS = (100_000, 150_000, 200_000, 250_000, 300_000)
SEEDSETS = {"s0": tuple(range(50)), "s1": tuple(range(1000, 1050))}
WORKERS = 6
HORIZON = 400
EPS_G = 0.002
WORKER_MARGIN_BYTES = 300_000_000
_MMAP_CACHE = {}


def _shared_mmap(path):
    """Share one read-only mapping per file within this evaluation process."""
    import numpy as np
    path = Path(path).resolve()
    value = _MMAP_CACHE.get(path)
    if value is None:
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        _MMAP_CACHE[path] = value
    return value


def _load_policy_context(task: str, step: int):
    import v21pm_cs as base
    import v21gf_data as gf_data
    import v21gf_learning as learning
    base.np_load = _shared_mmap
    gf_data.load = _shared_mmap
    data, learning, cfg, stats = base._configure(task)
    constants = base._read_json(base._full_e_constants_path(task))
    table = base._candidate_table(task, data, stats)
    data.Neighborhood = base._runtime_neighborhood(task, data, stats, constants, table)
    neighborhood = data.Neighborhood(0)
    flow_dir = base._full_e_dir(task) / "flow"
    flow = base._flow_predictor(flow_dir, int(step), condition_dim=46)
    inverse = learning.inverse_predictor(0, clip=True)
    previous_cache, phase_cache = {}, {}
    policy = base._online_choose(task, previous_cache, phase_cache, flow, inverse,
                                 stats, constants, table)
    return base, data, learning, cfg, stats, constants, table, neighborhood, flow_dir, flow, inverse, previous_cache, phase_cache, policy


def _policy_kwargs(neighborhood, inverse, flow, stats, task, observation, *, seed=0, decision=0, frame=0):
    return {"neighborhood": neighborhood, "_inverse": inverse, "_flow": flow,
        "mode": "1", "observation": observation, "previous": None, "stats_arg": stats,
        "seed": int(seed), "decision": int(decision), "frame": int(frame),
        "previous_action": None}


def _prepare_task_environment(task: str, cfg):
    os.environ["V21GF_CAN_DATA_PATH"] = str(cfg["subset"])
    os.environ["V21GF_CAN_DATASET"] = "wo20" if task == "canwo" else "wb20"
    os.environ["V21RC_TASK"] = task


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _jsonl_read(path: Path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _jsonl_append(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


class ProcessTreeMemoryWatch:
    """One-second process-tree PSS guard; kills workers before exiting on overflow."""
    def __init__(self, stage: str, cap: int):
        self.stage, self.cap = str(stage), int(cap)
        self.threshold = int(self.cap * 0.8)
        self.peak_pss = self.peak_rss = 0
        self.exceeded = False
        self.stop_event = threading.Event()
        self.thread = None

    def _write_abort(self, pss: int, rss: int):
        path = OUT / "logs" / f"{self.stage}.memory_abort.json"
        _write_json(path, {"stage": self.stage, "MemoryMax_bytes": self.cap,
            "threshold_bytes": self.threshold, "pss_bytes": pss, "rss_bytes": rss,
            "time_unix": time.time(), "action": "terminate-process-tree"})

    def _terminate(self):
        import psutil
        try:
            root = psutil.Process(os.getpid())
            children = root.children(recursive=True)
        except psutil.Error:
            children = []
        for proc in reversed(children):
            try:
                proc.kill()
            except psutil.Error:
                pass
        os._exit(137)

    def _sample(self):
        import psutil
        try:
            root = psutil.Process(os.getpid())
            procs = [root, *root.children(recursive=True)]
        except psutil.Error:
            procs = []
        pss = rss = 0
        for proc in procs:
            try:
                mem = proc.memory_full_info()
                pss += int(getattr(mem, "pss", mem.rss))
                rss += int(mem.rss)
            except psutil.Error:
                continue
        self.peak_pss = max(self.peak_pss, pss)
        self.peak_rss = max(self.peak_rss, rss)
        if pss > self.threshold and not self.exceeded:
            self.exceeded = True
            self._write_abort(pss, rss)
            self._terminate()

    def start(self):
        if self.cap <= 0:
            raise ValueError("V21RC_MEMORY_MAX must be positive")
        self._sample()
        def loop():
            while not self.stop_event.wait(1.0):
                self._sample()
        self.thread = threading.Thread(target=loop, name="v21rc-pss-watch", daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
            self._sample()
        return {"MemoryMax_bytes": self.cap, "threshold_bytes": self.threshold,
                "maximum_pss_bytes": self.peak_pss, "maximum_rss_bytes": self.peak_rss,
                "exceeded": self.exceeded}


def recovery_thresholds(task: str, source: Path):
    """Derive gripper bands from demo rows only, using v2.1b's 0.002 opening floor."""
    import numpy as np
    graph = source / "graph"
    states = np.load(graph / "states.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(graph / "actions.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.asarray(np.load(graph / "offsets.npy", mmap_mode="r", allow_pickle=False), dtype=np.int64)
    g = np.asarray(states[:, 7] - states[:, 8], dtype=np.float64)
    held_values, approach_values = [], []
    for start, stop in zip(offsets[:-1], offsets[1:]):
        start, stop = int(start), int(stop)
        local_actions = actions[start:stop]
        first_close = np.flatnonzero(np.asarray(local_actions[:, 6]) > 0.0)
        first = int(first_close[0]) if len(first_close) else len(local_actions)
        if first:
            approach_values.extend(g[start:start + first].tolist())
        for row in range(start + 5, stop):
            if (np.all(np.asarray(actions[row - 5:row + 1, 6]) > 0.0)
                    and abs(float(g[row] - g[row - 5])) <= EPS_G / 2.0):
                held_values.append(float(g[row]))
    if not held_values or not approach_values:
        raise RuntimeError(f"recovery threshold rows empty for {task}: held={len(held_values)} approach={len(approach_values)}")
    h = np.asarray(held_values, dtype=np.float64)
    a = np.asarray(approach_values, dtype=np.float64)
    return {"task": task, "epsilon_g": EPS_G, "held_rows": int(len(h)), "approach_rows": int(len(a)),
            "q_lo": float(np.percentile(h, 5) - EPS_G), "q_hi": float(np.max(h) + EPS_G),
            "open_ok": float(np.percentile(a, 50) - EPS_G)}


def _quat_rotation(quat_xyzw):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(quat_xyzw)


class RecoveryController:
    """Observation-only RUN/CLOSE/OPEN/BACK/OFF state machine, one decision per call."""
    def __init__(self, task: str, thresholds: dict, previous_cache: dict, phase_cache: dict):
        self.task = task
        self.thresholds = thresholds
        self.previous_cache = previous_cache
        self.phase_cache = phase_cache
        self.mode = "RUN"
        self.held = False
        self.q_s = None
        self.t_close = None
        self.open_start = None
        self.back_start = None
        self.back_target = None
        self.approach_support = None
        self.retries_used = 0
        self.last_g = None
        self.last_gripper = -1.0
        self.history = []
        self.counts = {"close_events": 0, "judgments": {"held": 0, "below_band": 0, "above_band": 0, "drop": 0},
                       "back_none": 0, "off_events": 0, "settle_timeouts": 0,
                       "retry_attempts": 0}

    def _override(self, grip: float):
        import numpy as np
        action = np.zeros((5, 7), dtype=np.float32)
        action[:, 6] = float(grip)
        if self.task == "canwb":
            tracker = self.phase_cache.get(self._seed)
            if tracker is not None:
                if tracker.get("pending") is not None:
                    tracker["commands"].extend(float(v) for v in tracker["pending"])
                tracker["pending"] = action[:, 6].astype(np.float64).tolist()
        self.last_gripper = float(grip)
        return action.reshape(35)

    def _resume_policy(self, seed: int, policy, policy_kwargs, override_actions=None):
        self.mode = "RUN"
        self.held = False
        self.previous_cache.pop(seed, None)
        if self.task == "canwb" and override_actions is not None:
            tracker = self.phase_cache.get(seed)
            if tracker is not None:
                if tracker.get("pending") is not None:
                    tracker["commands"].extend(float(v) for v in tracker["pending"])
                tracker["pending"] = [float(v) for v in override_actions]
        action, detail = policy(**policy_kwargs)
        return action, detail

    def _begin_back(self, frame: int, g: float):
        candidates = [r for r in self.history if frame - 80 <= r["frame"] <= frame - 20 and r["g"] >= self.thresholds["open_ok"]]
        supported = [r for r in candidates if r["eligible"] > 0]
        if supported:
            target = supported[-1]
            self.approach_support = True
        elif candidates:
            target = candidates[-1]
            self.approach_support = False
        else:
            target = None
        self.back_target = target
        self.back_start = int(frame)
        if target is None:
            self.counts["back_none"] += 1
            self.mode = "RUN"
            return False
        self.mode = "BACK"
        return True

    def _back_action(self, obs, frame):
        import numpy as np
        from scipy.spatial.transform import Rotation
        target = self.back_target
        p_now, p_target = np.asarray(obs[:3], np.float64), np.asarray(target["eef_pos"], np.float64)
        r_now = Rotation.from_quat(np.asarray(obs[3:7], np.float64))
        r_target = Rotation.from_quat(np.asarray(target["eef_quat"], np.float64))
        dp = p_target - p_now
        dr = (r_target * r_now.inv()).as_rotvec()
        dist_p, dist_r = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
        ended = ((dist_p <= 0.01 and dist_r <= 0.1) or int(frame) - int(self.back_start) >= 60)
        if ended:
            override_actions = [-1.0] * 5
            self.counts["retry_attempts"] += 1
            self.retries_used += 1
            self.mode = "RUN"
            self.held = False
            self.previous_cache.pop(self._seed, None)
            if self.task == "canwb":
                tracker = self.phase_cache.get(self._seed)
                if tracker is not None:
                    if tracker.get("pending") is not None:
                        tracker["commands"].extend(float(v) for v in tracker["pending"])
                    tracker["pending"] = override_actions
            return None, {"back_end": True, "back_distance_position": dist_p, "back_distance_rotation": dist_r}
        dp_step = dp / 5.0
        dr_step = dr / 5.0
        norm = float(np.linalg.norm(dp_step))
        if norm > 0.01:
            dp_step *= 0.01 / norm
        norm = float(np.linalg.norm(dr_step))
        if norm > 0.05:
            dr_step *= 0.05 / norm
        action = np.zeros((5, 7), dtype=np.float32)
        action[:, :3] = np.clip(dp_step / 0.05, -1.0, 1.0)
        action[:, 3:6] = np.clip(dr_step / 0.5, -1.0, 1.0)
        action[:, 6] = -1.0
        if self.task == "canwb":
            tracker = self.phase_cache.get(self._seed)
            if tracker is not None:
                if tracker.get("pending") is not None:
                    tracker["commands"].extend(float(v) for v in tracker["pending"])
                tracker["pending"] = action[:, 6].astype(np.float64).tolist()
        self.last_gripper = -1.0
        return action.reshape(35), {"back_target_frame": int(target["frame"]),
            "approach_support": bool(self.approach_support), "back_distance_position": dist_p,
            "back_distance_rotation": dist_r}

    def decide(self, seed: int, obs, frame: int, policy, policy_kwargs):
        import numpy as np
        self._seed = int(seed)
        g = float(obs[7] - obs[8])
        rc_state = self.mode
        extra = {}
        policy_action = None
        policy_detail = None
        if self.mode == "RUN":
            if self.held and self.last_gripper > 0.0 and g < float(self.q_s) - EPS_G:
                self.counts["judgments"]["drop"] += 1
                extra.update({"kind": "drop", "q_s": float(self.q_s), "held": False})
                self.held = False
                if self.retries_used < 2:
                    self.open_start = int(frame)
                    self.mode = "OPEN"
                    rc_state = "OPEN"
                    action = self._override(-1.0)
                    return action, {"rc_state": rc_state, "g": g, "rc_override": True, **extra}
                self.mode = "OFF"
                self.counts["off_events"] += 1
                rc_state = "OFF"
            policy_action, policy_detail = policy(**policy_kwargs)
            self.history.append({"frame": int(frame), "eef_pos": np.asarray(obs[:3], dtype=np.float64).tolist(),
                "eef_quat": np.asarray(obs[3:7], dtype=np.float64).tolist(), "g": g,
                "eligible": int(policy_detail.get("eligible", 0))})
            chunk = np.asarray(policy_action, dtype=np.float32).reshape(5, 7)
            if self.last_gripper <= 0.0 and np.any(chunk[:, 6] > 0.0):
                self.t_close = int(frame)
                self.counts["close_events"] += 1
                self.mode = "CLOSE"
                extra["close_started"] = True
            self.last_gripper = float(chunk[-1, 6])
            if self.last_gripper <= 0.0:
                self.held = False
            self.last_g = g
            return policy_action, {**policy_detail, "rc_state": rc_state, "g": g,
                "rc_override": False, **extra}
        if self.mode == "CLOSE":
            action = self._override(1.0)
            settled = self.last_g is not None and abs(g - float(self.last_g)) <= EPS_G / 2.0
            timeout = int(frame) - int(self.t_close) >= 40
            if settled or timeout:
                q_s = g
                self.q_s = q_s
                held = self.thresholds["q_lo"] <= q_s <= self.thresholds["q_hi"]
                kind = "held" if held else ("below_band" if q_s < self.thresholds["q_lo"] else "above_band")
                self.counts["judgments"][kind] += 1
                if timeout:
                    self.counts["settle_timeouts"] += 1
                extra.update({"q_s": q_s, "settle_timeout": bool(timeout and not settled),
                    "held": bool(held), "kind": kind})
                if held:
                    self.held = True
                    self.mode = "RUN"
                elif self.retries_used < 2:
                    self.open_start = int(frame)
                    self.mode = "OPEN"
                else:
                    self.mode = "OFF"
                    self.counts["off_events"] += 1
            self.last_g = g
            return action, {"rc_state": rc_state, "g": g, "rc_override": True, **extra}
        if self.mode == "OPEN":
            action = self._override(-1.0)
            if g >= self.thresholds["open_ok"]:
                if not self._begin_back(frame, g):
                    self.previous_cache.pop(self._seed, None)
                    policy_action, policy_detail = policy(**policy_kwargs)
                    self.last_gripper = float(np.asarray(policy_action).reshape(5, 7)[-1, 6])
                    self.last_g = g
                    return policy_action, {**policy_detail, "rc_state": "OPEN", "g": g,
                        "rc_override": False, "back": "none"}
            elif int(frame) - int(self.open_start) >= 30:
                self.mode = "OFF"
                self.counts["off_events"] += 1
            self.last_g = g
            return action, {"rc_state": rc_state, "g": g, "rc_override": True,
                **({"back_target_frame": int(self.back_target["frame"]),
                   "approach_support": bool(self.approach_support)} if self.mode == "BACK" and self.back_target else {})}
        if self.mode == "BACK":
            action, back_info = self._back_action(obs, frame)
            if action is None:
                policy_action, policy_detail = policy(**policy_kwargs)
                self.last_gripper = float(np.asarray(policy_action).reshape(5, 7)[-1, 6])
                self.last_g = g
                return policy_action, {**policy_detail, "rc_state": "BACK", "g": g,
                    "rc_override": False, **back_info}
            self.last_g = g
            return action, {"rc_state": rc_state, "g": g, "rc_override": True, **back_info}
        if self.mode == "OFF":
            action, detail = policy(**policy_kwargs)
            self.last_g = g
            self.last_gripper = float(np.asarray(action).reshape(5, 7)[-1, 6])
            return action, {**detail, "rc_state": "OFF", "g": g, "rc_override": False}
        raise RuntimeError(f"unknown recovery state {self.mode}")

    def episode_summary(self):
        return {**self.counts, "retries_used": int(self.retries_used), "off": self.mode == "OFF"}


def _target_object(raw_env, task: str):
    objects = getattr(raw_env, "objects", None) if task.startswith("can") else getattr(raw_env, "nuts", None)
    if objects is None:
        raise RuntimeError(f"no target objects found for {task}")
    token = "can" if task.startswith("can") else "square"
    matches = [obj for obj in objects if token in str(getattr(obj, "name", "")).lower()]
    if len(matches) != 1:
        raise RuntimeError(f"target object mapping for {task}: {[getattr(o, 'name', None) for o in objects]}")
    return matches[0]


def _rc_worker_main(worker_id, task_queue, messages, reply_queue):
    """Robosuite worker with per-decision sim truth; no torch/JAX imports."""
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    import numpy as np
    import v21oc_oracle_continuous_adv as oc
    env = None
    try:
        if os.environ.get("V21RC_IMAGE_INPUTS") == "1":
            import v21img_sim as image_eval
            env = image_eval._env("sqwo", offscreen=True)
        else:
            env = oc._make_light_env()
        target = _target_object(env.env, os.environ["V21RC_TASK"])
        raw = env.env
        messages.put(("ready", worker_id, {"horizon": int(env.max_episode_length),
            "action_dim": int(env.action_space.shape[0]), "observation_dim": int(oc._flatten_obs(env.get_observation()).size),
            "torch_loaded": "torch" in sys.modules, "jax_loaded": "jax" in sys.modules}))
        counter = 0
        while True:
            task = task_queue.get()
            if task is None:
                break
            try:
                if task["kind"] == "measure_reset":
                    seed = int(task.get("seed", 0))
                    observation, _ = env.reset(options={"seed": seed})
                    messages.put(("env_measure", worker_id, {
                        "seed": seed, "observation": np.asarray(observation, dtype=np.float64).tolist(),
                        "horizon": int(env.max_episode_length),
                        "action_dim": int(env.action_space.shape[0]),
                        "observation_dim": int(np.asarray(observation).size)}))
                    continue
                if task["kind"] != "eval":
                    raise ValueError(f"unsupported task {task['kind']}")
                seed = int(task["seed"])
                observation, _ = env.reset(options={"seed": seed})
                decisions, truth_records, frames, done, success, info = [], [], 0, False, False, {}
                last_action = None
                observations = [np.asarray(observation).copy()]
                executed_actions = []
                while not done and frames < int(task.get("max_frames", HORIZON)):
                    req = (worker_id, counter); counter += 1
                    flat = np.asarray(observation, dtype=np.float64).copy()
                    previous = observations[-2] if frames else None
                    request = ("action_request", worker_id, req, task["eval_id"], seed,
                        len(decisions), frames, flat, previous)
                    if task.get("include_policy_inputs"):
                        import v21img_sim as image_eval
                        request += (last_action, image_eval.render_pair(raw), image_eval.proprio(raw))
                    elif task.get("include_last_action"):
                        request += (last_action,)
                    messages.put(request)
                    reply = reply_queue.get(timeout=180.0)
                    if reply[0] != req or reply[1] != "ok":
                        raise RuntimeError(f"actor reply mismatch/error: {reply[1:]}")
                    actions = np.asarray(reply[2], dtype=np.float32).reshape(5, 7)
                    detail = dict(reply[3])
                    decisions.append(detail)
                    for action in np.clip(actions, -1.0, 1.0):
                        if done or frames >= int(task.get("max_frames", HORIZON)):
                            break
                        observation, reward, terminated, truncated, info = env.step(action)
                        last_action = np.asarray(action, dtype=np.float32).copy()
                        observations.append(np.asarray(observation).copy())
                        executed_actions.append(last_action.copy())
                        frames += 1
                        success = bool(success or float(reward) > 0.0 or float(info.get("success", 0.0)) > 0.0)
                        done = bool(terminated or truncated)
                    grasp_true = bool(raw._check_grasp(gripper=raw.robots[0].gripper, object_geoms=target))
                    body_id = raw.sim.model.body_name2id(target.root_body)
                    decisions[-1]["chunk_gripper_sign_changed"] = bool(np.any(
                        np.sign(np.asarray(actions[:, 6]))[1:] != np.sign(np.asarray(actions[:, 6]))[:-1]))
                    truth_records.append({"decision": len(decisions) - 1, "grasp_true": grasp_true,
                        "object_position": np.asarray(raw.sim.data.body_xpos[body_id], dtype=np.float64).tolist(),
                        "gripper_command": np.asarray(actions[:, 6], dtype=np.float32).tolist()})
                truth_path = Path(task["truth_path"])
                truth_path.parent.mkdir(parents=True, exist_ok=True)
                truth_tmp = truth_path.with_suffix(truth_path.suffix + ".tmp")
                truth_tmp.write_text(json.dumps({"seed": seed, "decisions": truth_records},
                    sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
                truth_tmp.replace(truth_path)
                result = {**task, "success": bool(success), "length": int(frames),
                    "decision_count": len(decisions), "last_info_success": float(info.get("success", 0.0)),
                    "decisions": decisions, "worker_id": int(worker_id)}
                messages.put(("task_done", worker_id, result))
            except BaseException as exc:
                messages.put(("task_error", worker_id, {"task": {k: v for k, v in task.items() if k != "sim_state"},
                    "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()}))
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
        messages.put(("stopped", worker_id, None))


def _expected_seed_ids(seed_name: str):
    if seed_name not in SEEDSETS:
        raise ValueError(seed_name)
    return SEEDSETS[seed_name]


def _stage_dir(task: str, variant: str, step: int, seed_name: str):
    return OUT / task / variant / f"off_{int(step)}_{seed_name}"


def _ready_summary(path: Path, task: str, variant: str, step: int, seed_name: str):
    if not path.is_file():
        return False
    try:
        d = json.loads(path.read_text())
        return (d.get("completed") is True and d.get("task") == task and d.get("variant") == variant
            and int(d.get("checkpoint", -1)) == int(step) and d.get("seed_name") == seed_name
            and d.get("seed_ids") == list(_expected_seed_ids(seed_name)) and int(d.get("episodes", 0)) == 50)
    except Exception:
        return False


def _aggregate_recovery(episodes):
    kinds = {k: 0 for k in ("held", "below_band", "above_band", "drop")}
    close_events = back_none = off_events = settle_timeouts = retries = 0
    retry_dist = {"0": 0, "1": 0, "2": 0}
    for ep in episodes:
        for d in ep.get("decisions", []):
            if d.get("close_started"):
                close_events += 1
            if d.get("kind") in kinds:
                kinds[d["kind"]] += 1
            if d.get("back") == "none":
                back_none += 1
            if d.get("settle_timeout"):
                settle_timeouts += 1
            if d.get("rc_state") == "OFF" and d.get("rc_override"):
                off_events += 1
        used = int(ep.get("recovery_summary", {}).get("retries_used", 0))
        retry_dist[str(min(max(used, 0), 2))] += 1
        retries += used
    return {"close_events": close_events, "judgments": kinds, "back_none": back_none,
        "off_events": off_events, "settle_timeouts": settle_timeouts, "retry_attempts": retries,
        "retry_episode_distribution": retry_dist}


def _eval_one(task: str, variant: str, step: int, seed_name: str):
    import numpy as np
    import v21oc_oracle_continuous_adv as oc
    if task not in TASKS or variant not in ("base", "rec"):
        raise ValueError((task, variant))
    out = _stage_dir(task, variant, step, seed_name)
    summary_path, episodes_path = out / "summary.json", out / "episodes.jsonl"
    if _ready_summary(summary_path, task, variant, step, seed_name):
        print(f"completed; skipped {summary_path}", flush=True)
        return json.loads(summary_path.read_text())
    started = time.perf_counter()
    np.random.seed(0)
    (base, data, learning, cfg, stats, constants, table, neighborhood, flow_dir, flow,
     inverse, prev_cache, phase_cache, policy) = _load_policy_context(task, int(step))
    thresholds = recovery_thresholds(task, cfg["source"]) if variant == "rec" else None
    out.mkdir(parents=True, exist_ok=True)
    expected = _expected_seed_ids(seed_name)
    existing = _jsonl_read(episodes_path)
    if any(int(e.get("seed", -1)) not in expected for e in existing):
        raise RuntimeError(f"unexpected episode seed in {episodes_path}")
    by_seed = {int(e["seed"]): e for e in existing}
    if len(by_seed) != len(existing):
        raise RuntimeError(f"duplicate episode rows in {episodes_path}")
    todo = [s for s in expected if s not in by_seed]
    _prepare_task_environment(task, cfg)
    worker_select_path = OUT / task / "w_select.json"
    worker_selection = json.loads(worker_select_path.read_text()) if worker_select_path.is_file() else {}
    workers = int(os.environ.get("V21RC_WORKERS_OVERRIDE", worker_selection.get("workers", WORKERS)))
    if not 1 <= workers <= WORKERS:
        raise ValueError(f"worker count must be 1..{WORKERS}, got {workers}")
    pool = oc.WorkerPool(workers, target=_rc_worker_main)
    worker_memory = []
    try:
        eval_id = out.relative_to(OUT).as_posix()
        for seed in todo:
            pool.tasks.put({"kind": "eval", "eval_id": eval_id, "seed": int(seed),
                "max_frames": HORIZON, "capture_trajectory": True, "raw_observation": True,
                "include_last_action": task == "canwo",
                "truth_path": str(out / "sim_truth" / f"seed_{seed}.json")})
        pending = len(todo)
        recovery = {}
        while pending:
            message = pool.messages.get(timeout=180.0)
            kind, wid, payload = message[:3]
            if kind == "action_request":
                _, _, request, _eval_id, seed, decision, frame, obs, previous = message[:9]
                previous_action = message[9] if len(message) > 9 else None
                kwargs = {"neighborhood": neighborhood, "_inverse": inverse, "_flow": flow,
                    "mode": "1", "observation": obs, "previous": previous, "stats_arg": stats,
                    "seed": seed, "decision": decision, "frame": frame,
                    "previous_action": previous_action}
                if variant == "base":
                    action, detail = policy(**kwargs)
                else:
                    controller = recovery.get(int(seed))
                    if controller is None:
                        controller = RecoveryController(task, thresholds, prev_cache, phase_cache)
                        recovery[int(seed)] = controller
                    action, detail = controller.decide(int(seed), np.asarray(obs), int(frame), policy, kwargs)
                action = np.asarray(action, dtype=np.float32).reshape(35)
                pool.replies[wid].put((request, "ok", action, detail))
            elif kind == "task_done":
                result = payload
                row = {k: result[k] for k in ("seed", "success", "length", "decision_count", "decisions")}
                row["success_frame"] = row["length"] if row["success"] else None
                row["truth_path"] = str(out / "sim_truth" / f"seed_{row['seed']}.json")
                if variant == "rec":
                    controller = recovery.get(int(result["seed"]))
                    row["recovery_summary"] = controller.episode_summary() if controller else {
                        "close_events": 0, "judgments": {}, "retries_used": 0, "off": False}
                _jsonl_append(episodes_path, row)
                by_seed[int(row["seed"])] = row
                pending -= 1
                print(f"{task}/{variant}/{step}/{seed_name} episode={len(by_seed)}/50 seed={row['seed']} success={int(row['success'])}", flush=True)
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
        worker_memory = pool.close()
        pool = None
    finally:
        if pool is not None:
            worker_memory = pool.close()
    episodes = [by_seed[s] for s in expected]
    if len(episodes) != 50:
        raise RuntimeError(f"episode count mismatch: {len(episodes)}")
    success_lengths = [int(e["length"]) for e in episodes if bool(e["success"])]
    result = {"task": task, "variant": variant, "checkpoint": int(step), "seed_name": seed_name,
        "seed_range": [expected[0], expected[-1]], "seed_ids": list(expected), "episodes": len(episodes),
        "new_episodes": len(todo), "successes": len(success_lengths), "success_rate": len(success_lengths) / 50,
        "success_length_p50": float(np.median(success_lengths)) if success_lengths else None,
        "success_length_mean": float(np.mean(success_lengths)) if success_lengths else None,
        "failed_episodes": 50 - len(success_lengths), "env_steps": sum(int(e["length"]) for e in episodes),
        "decisions": sum(int(e["decision_count"]) for e in episodes), "workers": workers,
        "worker_memory": worker_memory, "flow_path": str(flow_dir / f"ema_{int(step)}.msgpack"),
        "flow_sha256": _sha(flow_dir / f"ema_{int(step)}.msgpack"),
        "inverse_sha256": [_sha(cfg["source"] / f"inverse/seed_{i}.msgpack") for i in range(5)],
        "wall_time_seconds": time.perf_counter() - started, "episodes_per_second": len(todo) / max(time.perf_counter() - started, 1e-12),
        "worker_selection": worker_selection,
        "completed": True}
    if variant == "rec":
        result["recovery_thresholds"] = thresholds
        result["recovery"] = _aggregate_recovery(episodes)
    _write_json(summary_path, result)
    return result


def smoke(task: str):
    """One episode, seed 0, 100k base checkpoint, as required by the preflight."""
    return _eval_smoke_one(task)


def _measure_reset_worker(task: str, oc):
    """Measure one framework-free environment worker after a seeded reset."""
    import psutil
    _prepare_task_environment(task, __import__("v21pm_cs")._cfg(task))
    pool = oc.WorkerPool(1, target=_rc_worker_main)
    try:
        pool.tasks.put({"kind": "measure_reset", "seed": 0})
        while True:
            kind, worker_id, payload = pool.messages.get(timeout=180.0)
            if kind == "env_measure":
                proc = psutil.Process(pool.procs[int(worker_id)].pid)
                mem = proc.memory_full_info()
                return payload, {"pss_bytes": int(getattr(mem, "pss", mem.rss)),
                                 "rss_bytes": int(mem.rss)}
            if kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
    finally:
        pool.close()


def _eval_smoke_one(task: str):
    import numpy as np
    import v21pm_cs as base
    import v21oc_oracle_continuous_adv as oc
    import psutil
    if task not in TASKS:
        raise ValueError(task)
    smoke_path = OUT / "gates" / "smoke" / f"{task}.json"
    if smoke_path.is_file():
        prior = json.loads(smoke_path.read_text())
        if prior.get("completed") is True and prior.get("episodes") == 1 and prior.get("seed") == 0:
            print(f"completed; skipped {smoke_path}", flush=True)
            return prior
    started = time.perf_counter()
    np.random.seed(0)
    (base, data, learning, cfg, stats, constants, table, neighborhood, flow_dir, flow,
     inverse, prev_cache, phase_cache, policy) = _load_policy_context(task, 100_000)
    _prepare_task_environment(task, cfg)

    # Warm the main-process JAX flow and candidate-search path before measuring M0.
    graph_observations = _shared_mmap(cfg["source"] / "graph" / "states.npy")
    probe_observation = np.asarray(graph_observations[0, :23], dtype=np.float64)
    warm_action, _ = policy(**_policy_kwargs(neighborhood, inverse, flow, stats, task, probe_observation))
    if np.asarray(warm_action).shape != (35,):
        raise RuntimeError(f"B0 action shape mismatch: {np.asarray(warm_action).shape}")
    del warm_action, probe_observation, graph_observations
    prev_cache.clear(); phase_cache.clear(); gc.collect()
    main_mem = psutil.Process(os.getpid()).memory_full_info()
    m0 = int(getattr(main_mem, "pss", main_mem.rss))

    w_path = OUT / task / "w_select.json"
    if w_path.is_file():
        # A watchdog retry reuses the one-time task measurement and only lowers W.
        w_record = json.loads(w_path.read_text())
        formula_workers = int(w_record["workers"])
    else:
        # Measure one reset environment worker after M0, as specified for task-scoped W.
        env_measure, worker_mem = _measure_reset_worker(task, oc)
        if (env_measure["horizon"], env_measure["action_dim"], env_measure["observation_dim"]) != (400, 7, 23):
            raise RuntimeError(f"smoke environment schema mismatch: {env_measure}")
        cap = int(os.environ["V21RC_MEMORY_MAX"])
        threshold = int(cap * 0.8)
        mw = int(worker_mem["pss_bytes"])
        if mw <= 0:
            raise RuntimeError(f"invalid worker PSS measurement: {worker_mem}")
        formula_workers = max(1, min(WORKERS,
            math.floor((threshold - m0 - WORKER_MARGIN_BYTES) / mw)))
        w_record = {"task": task, "checkpoint": 100_000, "seed": 0,
            "MemoryMax_bytes": cap, "watchdog_threshold_bytes": threshold,
            "main_M0_pss_bytes": m0, "worker_Mw_pss_bytes": mw,
            "worker_Mw_rss_bytes": int(worker_mem["rss_bytes"]),
            "margin_bytes": WORKER_MARGIN_BYTES, "formula": "clamp(floor((0.8*MemoryMax-M0-0.3GB)/Mw),1,6)",
            "workers": int(formula_workers), "completed": False}
        _write_json(w_path, w_record)
    workers = int(os.environ.get("V21RC_WORKERS_OVERRIDE", formula_workers))
    if not 1 <= workers <= WORKERS:
        raise ValueError(f"worker count must be 1..{WORKERS}, got {workers}")

    eval_id = f"smoke/{task}/base_100000_s0"
    pool = oc.WorkerPool(workers, target=_rc_worker_main)
    pool.tasks.put({"kind":"eval", "eval_id":eval_id, "seed":0, "max_frames":HORIZON,
        "capture_trajectory":True, "raw_observation":True, "include_last_action":task=="canwo",
        "truth_path": str(OUT / "gates" / "smoke" / task / "sim_truth_seed_0.json")})
    result = None
    worker_memory = []
    action_shapes = []
    try:
        while result is None:
            msg = pool.messages.get(timeout=180.0)
            kind, wid, payload = msg[:3]
            if kind == "action_request":
                _, _, request, _eval_id, seed, decision, frame, obs, previous = msg[:9]
                previous_action = msg[9] if len(msg) > 9 else None
                action, detail = policy(neighborhood=neighborhood, _inverse=inverse, _flow=flow,
                    mode="1", observation=obs, previous=previous, stats_arg=stats, seed=seed,
                    decision=decision, frame=frame, previous_action=previous_action)
                action_shapes.append(list(np.asarray(action).shape))
                pool.replies[wid].put((request, "ok", action, detail))
            elif kind == "task_done":
                result = payload
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
        worker_memory = pool.close(); pool = None
    finally:
        if pool is not None:
            worker_memory = pool.close()
    if not action_shapes or any(x != [35] for x in action_shapes):
        raise RuntimeError(f"smoke action prefix shape mismatch: {action_shapes}")
    row = {"task": task, "variant": "base", "checkpoint": 100_000, "seed": 0,
        "episodes": 1, "success": bool(result["success"]), "length": int(result["length"]),
        "decisions": int(result["decision_count"]), "executed_action_shapes": action_shapes,
        "workers": workers, "worker_selection": w_record, "worker_memory": worker_memory,
        "wall_time_seconds": time.perf_counter() - started,
        "episodes_per_second": 1 / max(time.perf_counter() - started, 1e-12), "completed": True}
    _write_json(OUT / "gates" / "smoke" / f"{task}.json", row)
    w_record.update({"smoke_workers": workers, "smoke_completed": True, "completed": True})
    row["worker_selection"] = dict(w_record)
    _write_json(w_path, w_record)
    return row


def gate():
    import v21pm_cs as base
    import subprocess
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, check=True,
        capture_output=True, text=True).stdout.strip()
    if branch != "quasi_develop":
        raise RuntimeError(f"expected quasi_develop, got {branch}")
    for ref in ("origin/v2.1oc", "origin/quasi_develop"):
        check_ref = subprocess.run(["git", "merge-base", "--is-ancestor", ref, "HEAD"], cwd=ROOT)
        if check_ref.returncode != 0:
            raise RuntimeError(f"required ancestor missing: {ref}")
    dirty = {}
    for repo in (ROOT, ROOT / "third_party/qc", ROOT / "third_party/fql", ROOT / "third_party/dqc"):
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=repo, check=True, capture_output=True, text=True).stdout
        dirty[str(repo)] = status.splitlines()
    if any(dirty.values()):
        raise RuntimeError(f"dirty worktree at gate: {dirty}")
    manifest = ROOT / "outputs/robomimic/v21rc_inputs.sha256"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    # Manifest paths are relative to outputs/robomimic, as produced by §0-1.
    check = subprocess.run(["sha256sum", "-c", "v21rc_inputs.sha256"],
        cwd=ROOT / "outputs/robomimic", text=True, capture_output=True)
    if check.returncode:
        raise RuntimeError("input manifest failed:\n" + check.stdout + check.stderr)
    per_task = {}
    thresholds = {}
    for task in TASKS:
        full, source = base._full_e_dir(task), base._cfg(task)["source"]
        thresholds[task] = recovery_thresholds(task, source)
        inv = [_sha(source / f"inverse/seed_{i}.msgpack") for i in range(5)]
        rows = []
        for step in STEPS:
            flow = full / "flow" / f"ema_{step}.msgpack"
            for seed_name in ("s0", "s1"):
                summary = full / "eval" / f"off_{step}_{seed_name}" / "summary.json"
                d = json.loads(summary.read_text())
                if d.get("flow_sha256") != _sha(flow) or d.get("inverse_sha256") != inv:
                    raise RuntimeError(f"full-E summary/checkpoint hash mismatch: {summary}")
                rows.append({"step": step, "seed_name": seed_name, "flow_sha256": _sha(flow),
                             "inverse_sha256": inv, "summary": str(summary)})
        per_task[task] = rows
    result = {"branch": branch, "root_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
            check=True, capture_output=True, text=True).stdout.strip(),
        "clean_worktrees": list(dirty), "dirty_status": dirty,
        "manifest": str(manifest), "manifest_entries": len(manifest.read_text().splitlines()),
        "manifest_passed": True, "task_records": per_task, "recovery_thresholds": thresholds,
        "completed": True}
    _write_json(OUT / "gates" / "g0_inputs.json", result)
    return result


def list_stages():
    stages = []
    for task in TASKS:
        for variant in ("base", "rec"):
            for step in STEPS:
                for seed_name in ("s0", "s1"):
                    stages.append((task, variant, step, seed_name))
    return stages


def create_report():
    """Write requested numeric aggregates for the final Markdown report."""
    import numpy as np
    rows = []
    for task, variant, step, seed_name in list_stages():
        p = _stage_dir(task, variant, step, seed_name) / "summary.json"
        if not _ready_summary(p, task, variant, step, seed_name):
            raise FileNotFoundError(f"incomplete evaluation: {p}")
        rows.append(json.loads(p.read_text()))
    def read_eps(task, variant, step, seed_name):
        return _jsonl_read(_stage_dir(task, variant, step, seed_name) / "episodes.jsonl")
    table1, paired, failure_types, rec_judgments, notebook_refs = [], [], [], [], []
    for task in TASKS:
        task_rows = []
        for step in STEPS:
            per_variant = {}
            for variant in ("base", "rec"):
                episodes = [ep for seed_name in ("s0", "s1") for ep in read_eps(task, variant, step, seed_name)]
                successful = [int(ep["length"]) for ep in episodes if ep["success"]]
                per_variant[variant] = {"episodes": len(episodes), "successes": len(successful),
                    "success_rate": len(successful) / max(1, len(episodes)),
                    "success_length_p50": float(np.median(successful)) if successful else None,
                    "success_length_mean": float(np.mean(successful)) if successful else None,
                    "failed_episodes": len(episodes) - len(successful)}
            row = {"task": task, "checkpoint": step, "base": per_variant["base"], "rec": per_variant["rec"],
                "delta_success_rate": per_variant["rec"]["success_rate"] - per_variant["base"]["success_rate"]}
            table1.append(row); task_rows.append(row)
            if step == 100_000:
                pass
            for seed_name in ("s0", "s1"):
                b_eps = {int(ep["seed"]): ep for ep in read_eps(task, "base", step, seed_name)}
                r_eps = {int(ep["seed"]): ep for ep in read_eps(task, "rec", step, seed_name)}
                salvaged = ruined = salvaged_intervened = 0
                for seed in sorted(set(b_eps) & set(r_eps)):
                    b, r = b_eps[seed], r_eps[seed]
                    if not b["success"] and r["success"]:
                        salvaged += 1
                        salvaged_intervened += int(any(d.get("rc_override") for d in r.get("decisions", [])))
                    if b["success"] and not r["success"]:
                        ruined += 1
                paired.append({"task": task, "checkpoint": step, "seed_name": seed_name,
                    "episodes_paired": len(set(b_eps) & set(r_eps)), "base_fail_rec_success": salvaged,
                    "base_success_rec_fail": ruined, "salvaged_with_intervention": salvaged_intervened})
            # Notebook values are preserved as the two original 50-episode records.
            full = ROOT / "outputs/robomimic/v21pm_cs" / f"{task}_fullE"
            refs = {}
            for seed_name in ("s0", "s1"):
                p = full / "eval" / f"off_{step}_{seed_name}" / "summary.json"
                d = json.loads(p.read_text())
                refs[seed_name] = {"success_rate": d["success_rate"],
                    "success_length_p50": d.get("success_length_p50"), "episodes": d.get("episodes")}
            notebook_refs.append({"task": task, "checkpoint": step, "seed_results": refs})
        eval_rows = [r for r in task_rows if r["checkpoint"] >= 100_000]
        best = max(eval_rows, key=lambda r: (r["base"]["success_rate"], r["checkpoint"]))
        rec_best = max(eval_rows, key=lambda r: (r["rec"]["success_rate"], r["checkpoint"]))
        for variant, chosen in (("base", best), ("rec", rec_best)):
            values = [r[variant]["success_rate"] for r in eval_rows]
            table1.append({"task": task, "checkpoint": f"mean_100k_300k_{variant}",
                "mean_success_rate": float(np.mean(values)), "checkpoints": len(values),
                "best_step": int(chosen["checkpoint"]), "best_success_rate": chosen[variant]["success_rate"]})
        # Non-exclusive episode flags over base failures, using only worker-written sim truth files.
        n_failed = never_grasped = empty_close_episodes = empty_close_chunks = dropped = held_to_end = 0
        for step in STEPS:
            for seed_name in ("s0", "s1"):
                for ep in read_eps(task, "base", step, seed_name):
                    if ep["success"]:
                        continue
                    n_failed += 1
                    truth_path = Path(ep["truth_path"])
                    truth = json.loads(truth_path.read_text())["decisions"]
                    truths = [bool(t["grasp_true"]) for t in truth]
                    commands = [[float(v) for v in t["gripper_command"]] for t in truth]
                    if not any(truths):
                        never_grasped += 1
                    empty = [any(v > 0 for v in cmd) and not truth[i]["grasp_true"]
                             for i, cmd in enumerate(commands)]
                    if any(empty):
                        empty_close_episodes += 1
                        empty_close_chunks += sum(empty)
                    did_drop = any(truth[i - 1]["grasp_true"] and not truth[i]["grasp_true"]
                        and any(v > 0 for v in commands[i]) for i in range(1, len(truth)))
                    if did_drop:
                        dropped += 1
                    if truths and truths[-1]:
                        held_to_end += 1
        failure_types.append({"task": task, "base_failed_episodes": n_failed,
            "never_grasped": never_grasped, "empty_close_episodes": empty_close_episodes,
            "empty_close_chunks": empty_close_chunks, "grasped_then_dropped": dropped,
            "grasped_to_end_incomplete": held_to_end,
            "other_flags": n_failed - dropped - held_to_end})
        # Recovery judgment confusion matrix and state totals.
        matrix = {"predicted_held_actual_true": 0, "predicted_held_actual_false": 0,
            "predicted_not_held_actual_true": 0, "predicted_not_held_actual_false": 0}
        kind_counts = {k: 0 for k in ("held", "below_band", "above_band")}
        retry_distribution = {"0": 0, "1": 0, "2": 0}
        rec_episode_count = 0
        for step in STEPS:
            for seed_name in ("s0", "s1"):
                for ep in read_eps(task, "rec", step, seed_name):
                    rec_episode_count += 1
                    retry = min(2, max(0, int(ep.get("recovery_summary", {}).get("retries_used", 0))))
                    retry_distribution[str(retry)] += 1
                    truth = json.loads(Path(ep["truth_path"]).read_text())["decisions"]
                    for i, detail in enumerate(ep.get("decisions", [])):
                        kind = detail.get("kind")
                        if kind not in kind_counts:
                            continue
                        kind_counts[kind] += 1
                        if i >= len(truth):
                            raise RuntimeError(f"truth/decision alignment mismatch {task} {step} {ep['seed']}")
                        predicted = kind == "held"
                        actual = bool(truth[i]["grasp_true"])
                        key = ("predicted_held_" if predicted else "predicted_not_held_") + ("actual_true" if actual else "actual_false")
                        matrix[key] += 1
        rec_judgments.append({"task": task, "episodes": rec_episode_count, "confusion": matrix,
            "judgment_kinds": kind_counts, "retry_episode_distribution": retry_distribution})
    result = {"stages": rows, "stage_count": len(rows), "table1": table1, "paired_outcomes": paired,
        "base_failure_types": failure_types, "recovery_judgments": rec_judgments,
        "notebook_reference": notebook_refs, "completed": True}
    _write_json(OUT / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("gate", "smoke", "eval", "summary", "list-stages", "is-completed", "is-smoke-completed"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    if args.command == "list-stages":
        for stage in list_stages():
            print(" ".join(map(str, stage)))
        return
    if args.command == "is-completed":
        if len(args.args) != 4: parser.error("is-completed TASK VARIANT STEP SEEDSET")
        task, variant, step, seed_name = args.args
        raise SystemExit(0 if _ready_summary(_stage_dir(task, variant, int(step), seed_name) / "summary.json",
            task, variant, int(step), seed_name) else 1)
    if args.command == "is-smoke-completed":
        if len(args.args) != 1: parser.error("is-smoke-completed TASK")
        path = OUT / "gates" / "smoke" / f"{args.args[0]}.json"
        try:
            row = json.loads(path.read_text())
            done = row.get("completed") is True and row.get("episodes") == 1 and row.get("seed") == 0
        except Exception:
            done = False
        raise SystemExit(0 if done else 1)
    cap = int(os.environ["V21RC_MEMORY_MAX"])
    if args.command == "eval":
        if len(args.args) != 4: parser.error("eval TASK VARIANT STEP SEEDSET")
        task, variant, step, seed_name = args.args
        stage_name = f"{task}_{variant}_{int(step)}_{seed_name}"
    elif args.command == "smoke":
        if len(args.args) != 1: parser.error("smoke TASK")
        stage_name = f"smoke_{args.args[0]}"
    else:
        stage_name = args.command
    stage_name = os.environ.get("V21RC_STAGE_NAME", stage_name)
    watch = ProcessTreeMemoryWatch(stage_name, cap)
    watch.start()
    try:
        if args.command == "gate":
            result = gate()
        elif args.command == "smoke":
            result = smoke(args.args[0])
        elif args.command == "eval":
            result = _eval_one(task, variant, int(step), seed_name)
        elif args.command == "summary":
            result = create_report()
        else:
            raise ValueError(args.command)
    finally:
        resources = watch.close()
        if "result" in locals() and isinstance(result, dict):
            result["resources"] = resources
            if args.command == "gate":
                target = OUT / "gates/g0_inputs.json"
            elif args.command == "smoke":
                target = OUT / "gates/smoke" / f"{args.args[0]}.json"
            elif args.command == "eval":
                target = _stage_dir(task, variant, int(step), seed_name) / "summary.json"
            else:
                target = OUT / "summary.json"
            _write_json(target, result)
            if args.command == "smoke":
                w_path = OUT / args.args[0] / "w_select.json"
                if w_path.is_file():
                    w_record = json.loads(w_path.read_text())
                    w_record["smoke_maximum_pss_bytes"] = resources["maximum_pss_bytes"]
                    w_record["smoke_maximum_rss_bytes"] = resources["maximum_rss_bytes"]
                    _write_json(w_path, w_record)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
