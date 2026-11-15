from __future__ import annotations

import numpy as np

from experiments.v20b_diagnostics import _event_rows
from graphcritic.bridges.robomimic_events import (
    _opening,
    detect_demo_event,
)
from graphcritic.envs.robomimic import RobomimicMH
from graphcritic.types import TransitionSet


def _synthetic_data():
    n = 40
    obs = np.zeros((n, 23), dtype=np.float32)
    obs[:, 3:7] = (0, 0, 0, 1)
    obs[:, 9:12] = (0.1, -0.12, 0.82)
    obs[:, 12:16] = (0, 0, 0, 1)
    opening = np.full(n, 0.08, dtype=np.float32)
    opening[10:17] = np.linspace(0.08, 0.04, 7, dtype=np.float32)
    opening[17:] = 0.04
    obs[:, 7] = opening / 2
    obs[:, 8] = -opening / 2
    obs[17:, 9] += np.linspace(0, 0.04, n - 17, dtype=np.float32)
    rewards = np.zeros(n, dtype=np.float32)
    rewards[-1] = 1
    terminal = np.zeros(n, dtype=bool)
    terminal[-1] = True
    trans = TransitionSet(
        feat=obs, next_feat=obs.copy(), episode_id=np.zeros(n, dtype=np.int64),
        t=np.arange(n), success=rewards > 0, terminal=terminal, row_idx=np.arange(n),
        action=np.zeros((n, 7), dtype=np.float32),
    )
    data = RobomimicMH(
        task="can", env_name="can-mh-low_dim", path=__import__("pathlib").Path("/tmp/x.hdf5"),
        dataset_id="robomimic:can-mh-low_dim:" + "0" * 64,
        observations=obs, next_observations=obs.copy(), actions=np.zeros((n, 7), np.float32),
        rewards=rewards, terminals=terminal, transitions=trans,
        source_demo=np.zeros(n, dtype=np.int32), worker_skill=np.zeros(n, dtype=np.int8),
        demo_names=("demo_0",), demo_skill=np.asarray([0], dtype=np.int8),
        demo_offsets=np.asarray([0, n]), demo_lengths=np.asarray([n]),
    )
    return data


def test_opening_uses_q0_minus_q1():
    assert _opening(np.asarray([[0.04, -0.04], [0.02, -0.02]])).tolist() == [0.08, 0.04]


def test_definition_b_requires_motion_and_stable_grasp_distance():
    data = _synthetic_data()
    event = detect_demo_event(data, 0, definition="B")
    assert event.detected
    assert event.grasp_row is not None and event.first_move is not None
    assert event.grasp_row >= event.first_move
    assert event.close_start is not None and event.close_start < event.grasp_row
    assert event.pre_end == event.close_start - 5
    _, displacement, first_move, close_starts = _event_rows(data, 0)
    assert first_move == event.first_move
    assert np.nanmax(displacement) > 0.005
    assert close_starts[0] == event.close_start
