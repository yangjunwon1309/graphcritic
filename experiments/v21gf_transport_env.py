"""Transport observation adapter shared by the probe and simulator workers."""
import json

import numpy as np

from v21oc_oracle_continuous_adv import _LightRobomimicWrapper


class TransportEnv(_LightRobomimicWrapper):
    obs_keys = ("robot0_eef_pos", "robot0_eef_quat_site", "robot0_gripper_qpos",
                "robot1_eef_pos", "robot1_eef_quat_site", "robot1_gripper_qpos", "object-state")

    def __init__(self, raw):
        super().__init__(raw)
        self.max_episode_length = 800


def make_env(path):
    import h5py
    import robosuite

    with h5py.File(path, "r") as dataset:
        metadata = json.loads(dataset["data"].attrs["env_args"])
    kwargs = dict(metadata["env_kwargs"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    return TransportEnv(robosuite.make(metadata["env_name"], **kwargs))


def worker(worker_id, tasks, messages, replies):
    """Run env simulation only; all policy and graph work lives in the parent."""
    import os
    import sys
    import traceback
    from pathlib import Path

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    env = None
    try:
        env = make_env(Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5")
        messages.put(("ready", worker_id, {"horizon": env.max_episode_length,
            "action_dim": env.action_space.shape[0], "observation_dim": len(env.get_observation()),
            "jax_loaded": "jax" in sys.modules, "torch_loaded": "torch" in sys.modules}))
        while (task := tasks.get()) is not None:
            try:
                run_episode(worker_id, env, task, messages, replies)
            except Exception as exc:
                messages.put(("task_error", worker_id, {"seed": task["seed"], "error": str(exc),
                                                        "traceback": traceback.format_exc()}))
    except Exception as exc:
        messages.put(("worker_error", worker_id, {"error": str(exc), "traceback": traceback.format_exc()}))
    finally:
        if env is not None:
            env.close()
        messages.put(("stopped", worker_id, {}))


def run_episode(worker_id, env, task, messages, replies):
    from v21gf_phase import phase_sequence

    seed = task["seed"]
    obs, _ = env.reset(options={"seed": seed})
    states, actions, decisions = [obs], [], []
    progress_first_frame = [None] * 5
    start_observation = np.asarray(obs, dtype=np.float64).copy()
    _update_progress(progress_first_frame, obs, start_observation, 0)
    graph_body = [body_quaternions(env)]
    ended = success = False
    while not ended and len(actions) < env.max_episode_length:
        frame = len(actions)
        number = len(decisions)
        request = seed, number
        previous = states[-2] if frame else None
        messages.put(("action_request", worker_id, (request, seed, number, frame, states[-1],
                                                     previous, tuple(actions[-5:]))))
        response, chunk, detail = replies.get(timeout=180.)
        if response != request:
            raise RuntimeError(f"Unexpected action response {response} for {request}")
        actual = []
        for command in np.clip(np.asarray(chunk, dtype=np.float32).reshape(5, 14), -1., 1.):
            obs, reward, done, timeout, info = env.step(command)
            states.append(obs)
            actions.append(command)
            _update_progress(progress_first_frame, obs, start_observation, len(actions))
            if task["collect"]:
                graph_body.append(body_quaternions(env))
            actual.append(command)
            ended = bool(done or timeout)
            success = bool(reward > 0 or info.get("success", 0))
            if ended:
                break
        signs = np.sign(np.asarray(actual)[:, [6, 13]])
        detail["sign_change"] = np.any(signs[1:] != signs[:-1], axis=0).tolist()
        decisions.append(detail)
    observations = np.asarray(states)
    executed = np.asarray(actions)
    phases = np.column_stack([phase_sequence(executed[:, index]) for index in (6, 13)])
    phase_checks = [np.count_nonzero(phases[np.asarray([d["frame"] for d in decisions]), arm] !=
                                    [d["phase"][arm] for d in decisions]) for arm in range(2)]
    lid_moved = np.any(np.linalg.norm(observations[:, 32:35] - observations[0, 32:35], axis=1) >= .05)
    payload_close = np.any(np.linalg.norm(observations[:, 18:21] - observations[:, 9:12], axis=1) <= .05)
    result = {"seed": seed, "decisions": decisions, "length": len(actions), "success": success,
              "success_frame": len(actions) if success else None, "phase_mismatches": [int(v) for v in phase_checks],
              "phase_transitions": np.count_nonzero(phases[1:] != phases[:-1], axis=0).tolist(),
              "chunk_sign_change_fraction": np.mean([d["sign_change"] for d in decisions], axis=0).tolist(),
              "progress_first_frame": progress_first_frame,
              "progress": [bool(lid_moved), bool(payload_close), bool(np.any(observations[:, 45])),
                           bool(np.any(observations[:, 46]))]}
    if task["collect"]:
        result["trajectory"] = (observations, executed, np.asarray(graph_body))
    messages.put(("task_done", worker_id, result))


def _update_progress(progress, observation, start, frame):
    obs = np.asarray(observation, dtype=np.float64)
    if progress[0] is None and np.linalg.norm(obs[32:35] - start[32:35]) >= .05:
        progress[0] = int(frame)
    if progress[1] is None and obs[20] - start[20] >= .05:
        progress[1] = int(frame)
    if progress[2] is None and np.linalg.norm(obs[9:12] - obs[18:21]) <= .05:
        progress[2] = int(frame)
    if progress[3] is None and obs[45] > 0:
        progress[3] = int(frame)
    if progress[4] is None and obs[46] > 0:
        progress[4] = int(frame)


def body_quaternions(env):
    """Read the legacy EE body rotations for the v2.1t graph components."""
    from robosuite.utils.transform_utils import convert_quat

    return np.stack([convert_quat(env.env.sim.data.get_body_xquat(robot.robot_model.eef_name[robot.arms[0]]),
                                  to="xyzw") for robot in env.env.robots])
