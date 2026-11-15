from __future__ import annotations

import h5py
import numpy as np

from graphcritic.bridges.robomimic_events import (
    detect_demo_event,
    object_cell,
    quaternion_angle,
    stationary_nodes,
)
from graphcritic.bridges.single_object_graph import build_single_object_graph
from graphcritic.envs.robomimic import RobomimicMH, load_robomimic_mh
from graphcritic.io import load_targets
from graphcritic.types import TransitionSet


def _synthetic_observations(length: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs = np.zeros((length, 23), dtype=np.float32)
    obs[:, 3:7] = (0, 0, 0, 1)
    obs[:, 9:12] = (0.1, -0.12, 0.82)
    obs[:, 12:16] = (0, 0, 0, 1)
    opening = np.full(length, 0.08, dtype=np.float32)
    opening[10:17] = np.linspace(0.08, 0.04, 7, dtype=np.float32)
    opening[17:] = 0.04
    obs[:, 7] = opening / 2.0
    obs[:, 8] = -opening / 2.0
    obs[17:, 9] += np.linspace(0.0, 0.04, length - 17, dtype=np.float32)
    nxt = np.concatenate((obs[1:], obs[-1:]), axis=0)
    rewards = np.zeros(length, dtype=np.float32)
    rewards[-1] = 1.0
    return obs, nxt, rewards


def _write_h5(path, task="can"):
    obs, nxt, rewards = _synthetic_observations()
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        mask = f.create_group("mask")
        mask.create_dataset("better", data=np.asarray([b"demo_0"]))
        mask.create_dataset("okay", data=np.asarray([b"demo_1"]))
        mask.create_dataset("worse", data=np.asarray([b"demo_2"]))
        for i in range(3):
            group = data.create_group(f"demo_{i}")
            source_obs = obs.copy()
            source_next = nxt.copy()
            if i:
                source_obs[:, 9] += i * 0.1
                source_next[:, 9] += i * 0.1
            h5_obs = {
                "robot0_eef_pos": source_obs[:, :3],
                "robot0_eef_quat": source_obs[:, 3:7],
                "robot0_gripper_qpos": source_obs[:, 7:9],
                "object": source_obs[:, 9:23],
            }
            h5_next = {
                "robot0_eef_pos": source_next[:, :3],
                "robot0_eef_quat": source_next[:, 3:7],
                "robot0_gripper_qpos": source_next[:, 7:9],
                "object": source_next[:, 9:23],
            }
            og, ng = group.create_group("obs"), group.create_group("next_obs")
            for key, value in h5_obs.items():
                og.create_dataset(key, data=value)
                ng.create_dataset(key, data=h5_next[key])
            group.create_dataset("actions", data=np.zeros((len(obs), 7), dtype=np.float32))
            group.create_dataset("rewards", data=rewards)
            dones = np.zeros(len(obs), dtype=np.bool_)
            dones[-1] = True
            group.create_dataset("dones", data=dones)
            group.create_dataset("states", data=np.zeros((len(obs), 71), dtype=np.float32))


def test_quaternion_sign_and_can_yaw_cell_invariance():
    q = np.asarray([0.0, 0.0, np.sin(0.3), np.cos(0.3)])
    assert quaternion_angle(q, -q) == 0.0
    pose_a = np.r_[0.12, -0.04, 0.82, q]
    pose_b = np.r_[0.12, -0.04, 0.82, -q]
    assert object_cell(pose_a, "can") == object_cell(pose_b, "can")
    assert object_cell(pose_a, "square") == object_cell(pose_b, "square")
    q_90 = np.asarray([0.0, 0.0, np.sin(0.3 + np.pi / 4), np.cos(0.3 + np.pi / 4)])
    pose_c = np.r_[0.12, -0.04, 0.82, q_90]
    assert object_cell(pose_a, "can") == object_cell(pose_c, "can")
    assert object_cell(pose_a, "square") != object_cell(pose_c, "square")


def test_detect_grasp_and_stationary_window():
    obs, nxt, rewards = _synthetic_observations()
    # The synthetic one-demo dataset has exactly the fields needed by the event detector.
    trans = TransitionSet(
        feat=obs,
        next_feat=nxt,
        episode_id=np.zeros(len(obs), dtype=np.int64),
        t=np.arange(len(obs), dtype=np.int64),
        success=rewards > 0,
        terminal=np.r_[np.zeros(len(obs) - 1, dtype=bool), True],
        row_idx=np.arange(len(obs), dtype=np.int64),
        action=np.zeros((len(obs), 7), dtype=np.float32),
    )
    data = RobomimicMH(
        task="can", env_name="can-mh-low_dim", path=__import__("pathlib").Path("/tmp/synthetic.h5"),
        dataset_id="robomimic:can-mh-low_dim:" + "0" * 64,
        observations=obs, next_observations=obs.copy(), actions=np.zeros((len(obs), 7), np.float32),
        rewards=rewards, terminals=trans.terminal, transitions=trans,
        source_demo=np.zeros(len(obs), dtype=np.int32), worker_skill=np.zeros(len(obs), dtype=np.int8),
        demo_names=("demo_0",), demo_skill=np.asarray([0], dtype=np.int8),
        demo_offsets=np.asarray([0, len(obs)], dtype=np.int64), demo_lengths=np.asarray([len(obs)], dtype=np.int64),
    )
    event = detect_demo_event(data, 0)
    assert event.detected
    assert event.close_start is not None and event.close_start < 17
    assert event.pre_end == event.close_start - 5
    stationary = stationary_nodes(obs, event)
    assert stationary[event.pre_end]
    assert not stationary[event.close_start]


def test_qc_flat_row_alignment_and_worker_masks(tmp_path):
    path = tmp_path / "mh.hdf5"
    _write_h5(path)
    data = load_robomimic_mh("can", path)
    assert len(data.demo_names) == 3
    assert data.demo_skill.tolist() == [0, 1, 2]
    assert data.source_demo[:30].tolist() == [0] * 30
    assert data.source_demo[30:60].tolist() == [1] * 30
    assert data.transitions.n_rows == 90
    assert np.array_equal(data.transitions.feat, data.observations)
    assert np.array_equal(data.transitions.action, data.actions)
    assert np.array_equal(data.transitions.success, data.rewards > 0)


def test_phi_uses_pregrasp_manipulation_and_penalty(tmp_path):
    path = tmp_path / "mh.hdf5"
    _write_h5(path)
    data = load_robomimic_mh("can", path)
    events = tuple(detect_demo_event(data, i) for i in range(3))
    graph = build_single_object_graph(data, events, excluded_demos=np.asarray([], dtype=np.int64))
    event = events[0]
    row = int(data.demo_offsets[0] + event.pre_end)
    assert np.isfinite(graph.phi_steps[row])
    assert graph.phi_steps[row] == event.manip_frames + 10.5
    assert graph.self_cost_steps[row] == event.manip_frames
    # Staying on the demonstrated suffix wins when it is cheaper than paying
    # the switch penalty; the graph then equals the no-switch trajectory cost.
    assert graph.cost_steps[row] == graph.self_cost_steps[row]

    from graphcritic.bridges.single_object_graph import make_discounted_targets, save_v20_targets

    target = make_discounted_targets(data, graph, 0.995, h=5)
    target_path = tmp_path / "targets.npz"
    save_v20_targets(target, target_path, graph_metadata=graph.metadata)
    loaded = load_targets(target_path, expected_dataset_id=data.dataset_id, require_loss_mask=True)
    assert loaded.graph_hash == graph.graph_hash
    assert loaded.h == 5 and loaded.kind == "discounted"
    assert np.array_equal(loaded.valid, target.valid)
    assert np.array_equal(loaded.loss_mask, target.loss_mask)
