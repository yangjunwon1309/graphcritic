#!/usr/bin/env python3
"""Convert the pinned Minari Kitchen partial dataset into row memmaps."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

DATASET_ID = "D4RL/kitchen/partial-v2"
EXPECTED_SHA256 = "ac3ffba42a555753d0af81c6b7c3bfa5b32675a40b7939a800c3f93dd8f19174"
EXPECTED_EPISODES = 621
EXPECTED_STEPS = 156560
ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path.home() / ".minari/datasets/D4RL/kitchen/partial-v2/data/main_data.hdf5"
OUT = ROOT / "outputs/kitchen/v21k/partial/train_graph/raw"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    import gymnasium as gym
    import gymnasium_robotics
    import minari
    import numpy as np
    from gymnasium_robotics.envs.franka_kitchen.kitchen_env import BONUS_THRESH, OBS_ELEMENT_GOALS

    started = time.perf_counter()
    observed_hash = sha256(SOURCE)
    if observed_hash != EXPECTED_SHA256:
        raise RuntimeError(f"source dataset SHA256 mismatch: {observed_hash}")
    dataset = minari.load_dataset(DATASET_ID)
    if (dataset.total_episodes, dataset.total_steps) != (EXPECTED_EPISODES, EXPECTED_STEPS):
        raise RuntimeError(f"dataset size mismatch: {dataset.total_episodes}, {dataset.total_steps}")
    tasks = list(dataset.env_spec.kwargs["tasks_to_complete"])
    required = {"microwave", "kettle", "light switch", "slide cabinet"}
    if set(tasks) != required or len(tasks) != 4:
        raise RuntimeError(f"partial task list mismatch: {tasks}")
    n_states = EXPECTED_STEPS + EXPECTED_EPISODES
    OUT.mkdir(parents=True, exist_ok=True)
    obs_mm = np.lib.format.open_memmap(OUT / "observations.npy", mode="w+", dtype=np.float64,
                                       shape=(n_states, 59))
    actions_mm = np.lib.format.open_memmap(OUT / "actions.npy", mode="w+", dtype=np.float64,
                                           shape=(EXPECTED_STEPS, 9))
    done_mm = np.lib.format.open_memmap(OUT / "target_done.npy", mode="w+", dtype=np.bool_,
                                        shape=(n_states, 4))
    state_offsets = [0]
    step_offsets = [0]
    episode_ids = []
    cursor_s = cursor_a = 0
    goal_frames = []
    for episode_index, episode in enumerate(dataset.iterate_episodes()):
        length = len(episode.rewards)
        obs = np.asarray(episode.observations["observation"], dtype=np.float64)
        acts = np.asarray(episode.actions, dtype=np.float64)
        if obs.shape != (length + 1, 59) or acts.shape != (length, 9):
            raise RuntimeError(f"episode {episode_index} dimensions differ: {obs.shape}, {acts.shape}")
        obs_mm[cursor_s:cursor_s + length + 1] = obs
        actions_mm[cursor_a:cursor_a + length] = acts
        per_target = []
        for task in tasks:
            achieved = np.asarray(episode.observations["achieved_goal"][task], dtype=np.float64)
            goal = np.asarray(OBS_ELEMENT_GOALS[task], dtype=np.float64)
            if achieved.shape != (length + 1, len(goal)):
                raise RuntimeError(f"episode {episode_index} target shape mismatch for {task}: {achieved.shape}")
            per_target.append(np.linalg.norm(achieved - goal[None, :], axis=1) < float(BONUS_THRESH))
        all_done = np.stack(per_target, axis=1)
        done_mm[cursor_s:cursor_s + length + 1] = all_done
        hits = np.flatnonzero(np.all(all_done, axis=1))
        goal_frames.append(int(hits[0]) if len(hits) else -1)
        episode_ids.append(int(episode.id))
        cursor_s += length + 1
        cursor_a += length
        state_offsets.append(cursor_s)
        step_offsets.append(cursor_a)
    if (cursor_s, cursor_a, len(episode_ids)) != (n_states, EXPECTED_STEPS, EXPECTED_EPISODES):
        raise RuntimeError(f"stream totals differ: states={cursor_s}, actions={cursor_a}, episodes={len(episode_ids)}")
    for array in (obs_mm, actions_mm, done_mm):
        array.flush()
    np.save(OUT / "state_offsets.npy", np.asarray(state_offsets, dtype=np.int64), allow_pickle=False)
    np.save(OUT / "step_offsets.npy", np.asarray(step_offsets, dtype=np.int64), allow_pickle=False)
    np.save(OUT / "first_all_target_frames.npy", np.asarray(goal_frames, dtype=np.int32), allow_pickle=False)
    metadata = {
        "dataset_id": DATASET_ID, "source_path": str(SOURCE), "source_sha256": observed_hash,
        "episodes": EXPECTED_EPISODES, "source_steps": EXPECTED_STEPS, "source_state_rows": n_states,
        "observation_shape": [n_states, 59], "action_shape": [EXPECTED_STEPS, 9],
        "target_tasks": tasks, "bonus_threshold": float(BONUS_THRESH),
        "goal_episode_count": int(np.count_nonzero(np.asarray(goal_frames) >= 0)),
        "goal_frames": goal_frames, "files": {
            "observations": str(OUT / "observations.npy"), "actions": str(OUT / "actions.npy"),
            "target_done": str(OUT / "target_done.npy"), "state_offsets": str(OUT / "state_offsets.npy"),
            "step_offsets": str(OUT / "step_offsets.npy"),
            "first_all_target_frames": str(OUT / "first_all_target_frames.npy"),
        }, "elapsed_seconds": time.perf_counter() - started,
    }
    temp = OUT / "metadata.json.tmp"
    temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    temp.replace(OUT / "metadata.json")
    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
