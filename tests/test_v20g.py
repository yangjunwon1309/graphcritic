from __future__ import annotations

import numpy as np

from experiments.v20g_adv_weights import compute_advantages, qc_chunk_valid
from experiments.v20g_diagnostics import _save_target_values
from graphcritic.bridges.robomimic_events import settling_movement_nodes


def _obs_with_object_pose(position: np.ndarray) -> np.ndarray:
    obs = np.zeros((len(position), 23), dtype=np.float32)
    obs[:, 3:7] = (0.0, 0.0, 0.0, 1.0)
    obs[:, 16:19] = position
    obs[:, 19:23] = (0.0, 0.0, 0.0, 1.0)
    return obs


def test_g0_advantage_is_zero_and_success_cost_uses_row_offset():
    rewards = np.zeros(12, dtype=np.float32)
    rewards[8] = 1.0
    terminals = np.zeros(12, dtype=bool)
    terminals[-1] = True
    offsets = np.asarray([0, 12])
    valid = qc_chunk_valid(terminals, offsets)
    g0_cost = np.r_[np.arange(8, -1, -1), np.zeros(3)].astype(np.float64)
    advantage, chunk_cost = compute_advantages(g0_cost, rewards, valid, offsets)
    np.testing.assert_array_equal(advantage[valid], np.zeros(np.count_nonzero(valid)))
    assert chunk_cost[4] == 4.0
    assert np.isnan(advantage[7])


def test_v1_advantage_respects_shortest_path_and_is_nonpositive():
    rewards = np.zeros(12, dtype=np.float32)
    rewards[8] = 1.0
    terminals = np.zeros(12, dtype=bool)
    terminals[-1] = True
    offsets = np.asarray([0, 12])
    valid = qc_chunk_valid(terminals, offsets)
    own = np.r_[np.arange(8, -1, -1), np.zeros(3)].astype(np.float64)
    cost = own.copy()
    # A valid switch at row 2 reduces the remaining distance to the goal.
    cost[2] = 3.0
    cost[1] = min(1 + cost[2], own[1])
    cost[0] = min(1 + cost[1], own[0])
    advantage, _ = compute_advantages(cost, rewards, valid, offsets)
    assert np.all(advantage[valid] <= 0.0)
    assert advantage[2] < 0.0


def test_square_settling_then_movement_and_pre_move_nodes():
    pos = np.zeros((40, 3), dtype=np.float32)
    pos[0, 0] = 0.9  # excluded initialization pose
    pos[1:8, 0] = np.linspace(0.03, 0.0, 7)
    pos[25:31, 0] = np.linspace(0.0, 0.01, 6)
    obs = _obs_with_object_pose(pos)
    settled, first_move, nodes = settling_movement_nodes(obs, enabled=True)
    assert settled == 7
    assert first_move == 28
    assert nodes == [15, 20, 25]


def test_can_movement_scan_remains_frame_zero_excluded_without_settling():
    pos = np.zeros((20, 3), dtype=np.float32)
    pos[0, 0] = 0.91
    pos[7:, 0] = 0.01
    obs = _obs_with_object_pose(pos)
    settled, first_move, _ = settling_movement_nodes(obs, enabled=False)
    assert settled is None
    assert first_move == 7


def test_target_values_are_float32_memmap_with_provenance(tmp_path):
    path = tmp_path / "target_values.npy"
    values = np.asarray([0.0, 1.25, 2.5], dtype=np.float32)
    metadata = _save_target_values(
        values, path, dataset_id="dataset:test", graph_hash="graph:test",
        target_content_hash="target:test",
    )
    loaded = np.load(path, mmap_mode="r", allow_pickle=False)
    assert isinstance(loaded, np.memmap)
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, values)
    assert metadata["row_count"] == len(values)
    assert metadata["graph_hash"] == "graph:test"
