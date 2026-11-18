from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party" / "qc"
if str(QC) not in sys.path:
    sys.path.insert(0, str(QC))

from envs.v20m_utils import (
    array_content_sha256,
    canonicalize_relative_quaternion,
    canonicalize_relative_quaternion_fields,
    canonicalize_relative_pose,
    load_observation_override,
    load_action_override,
)
from utils.datasets import Dataset

_CONVERTER_SPEC = importlib.util.spec_from_file_location(
    "v20m_convert_actions", ROOT / "experiments" / "v20m_convert_actions.py"
)
_CONVERTER = importlib.util.module_from_spec(_CONVERTER_SPEC)
_CONVERTER_SPEC.loader.exec_module(_CONVERTER)


def _dataset():
    observations = np.arange(30, dtype=np.float32).reshape(6, 5)
    next_observations = observations + 100
    terminals = np.array([0, 0, 1, 0, 0, 1], dtype=np.float32)
    return Dataset.create(
        observations=observations,
        next_observations=next_observations,
        actions=np.zeros((6, 2), dtype=np.float32),
        rewards=np.zeros(6, dtype=np.float32),
        terminals=terminals,
        masks=1.0 - terminals,
    )


def test_v20m_absolute_action_normalization_roundtrip():
    raw = np.array([
        [-0.4, 0.2, 0.6, -0.5],
        [0.3, 0.8, -0.1, 0.7],
        [0.0, 0.5, 0.2, -0.2],
    ], dtype=np.float32)
    low = raw.min(axis=0)
    high = raw.max(axis=0)
    normalized = _CONVERTER.normalize_actions(raw, low, high)
    restored = _CONVERTER.unnormalize_actions(normalized, low, high)
    np.testing.assert_allclose(restored, raw, atol=1e-7)


def test_v20m_rotation_6d_axis_angle_roundtrip():
    rng = np.random.default_rng(20)
    rotations = Rotation.random(100, random_state=rng)
    for matrix in rotations.as_matrix():
        rot6d = _CONVERTER.matrix_to_rot6d(matrix)
        restored = _CONVERTER.rot6d_to_matrix(rot6d)
        np.testing.assert_allclose(restored, matrix, atol=1e-6)
        np.testing.assert_allclose(
            Rotation.from_matrix(restored).as_rotvec(),
            Rotation.from_matrix(matrix).as_rotvec(),
            atol=1e-6,
        )


def test_v20m_history_disabled_preserves_existing_sequence_values():
    dataset = _dataset()
    dataset.two_frame_history = False
    batch = dataset.sample_sequence(batch_size=2, sequence_length=2, discount=0.99)
    assert batch["observations"].shape == (2, 5)
    assert batch["full_observations"].shape == (2, 2, 5)
    assert batch["next_observations"].shape == (2, 2, 5)
    np.testing.assert_array_equal(batch["observations"], batch["full_observations"][:, 0])


def test_v20m_history_gathers_previous_rows_and_repeats_demo_start():
    dataset = _dataset()
    dataset.two_frame_history = True
    history = dataset._history_at(np.array([0, 2, 3, 5]))
    expected = np.concatenate((
        dataset["observations"][[0, 1, 3, 4]],
        dataset["observations"][[0, 2, 3, 5]],
    ), axis=-1)
    np.testing.assert_array_equal(history, expected)


def test_v20m_action_override_checks_row_order_hash(tmp_path):
    observations = np.arange(15, dtype=np.float32).reshape(3, 5)
    actions = np.zeros((3, 10), dtype=np.float32)
    action_path = tmp_path / "actions.npy"
    np.save(action_path, actions)
    metadata = {
        "action_dim": 10,
        "row_count": 3,
        "dataset_id": "test-dataset",
        "actions_normalized_sha256": array_content_sha256(actions),
        "qc_observation_content_sha256": array_content_sha256(observations),
    }
    metadata_path = tmp_path / "actions.json"
    import json

    metadata_path.write_text(json.dumps(metadata))
    loaded, _ = load_action_override(action_path, metadata_path, observations, "test-dataset")
    assert isinstance(loaded, np.memmap)
    np.testing.assert_array_equal(loaded, actions)
    with np.testing.assert_raises(ValueError):
        load_action_override(action_path, metadata_path, observations[::-1], "test-dataset")


def test_v20m_relative_quaternion_hemisphere_is_consistent_and_idempotent():
    observations = np.zeros((3, 23), dtype=np.float32)
    observations[:, 12:16] = np.array([
        [0.1, -0.2, 0.3, 0.9],
        [-0.1, 0.2, -0.3, -0.9],
        [1.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    canonical = canonicalize_relative_quaternion(observations)
    assert np.all(canonical[:, 15] >= 0)
    np.testing.assert_allclose(canonical[0, 12:16], canonical[1, 12:16])
    np.testing.assert_array_equal(canonicalize_relative_quaternion(canonical), canonical)
    fields = canonicalize_relative_quaternion_fields({
        "observations": observations,
        "next_observations": -observations,
        "actions": np.zeros((3, 2), dtype=np.float32),
    })
    np.testing.assert_array_equal(fields["observations"], canonical)
    assert np.all(fields["next_observations"][:, 15] >= 0)
    np.testing.assert_array_equal(fields["actions"], np.zeros((3, 2), dtype=np.float32))


def test_v20m_relative_pose_reconstruction_uses_world_fields_and_fixed_quaternion_sign():
    observations = np.zeros((2, 23), dtype=np.float32)
    eef_rotations = Rotation.from_euler("z", [90.0, -45.0], degrees=True)
    relative_rotations = Rotation.from_euler("x", [30.0, -20.0], degrees=True)
    eef_positions = np.array([[0.2, -0.1, 0.7], [-0.3, 0.4, 0.8]], dtype=np.float32)
    relative_positions = np.array([[0.03, -0.02, 0.08], [-0.01, 0.04, 0.06]], dtype=np.float32)
    object_positions = eef_positions + eef_rotations.apply(relative_positions)
    object_rotations = eef_rotations * relative_rotations
    observations[:, 0:3] = eef_positions
    observations[:, 3:7] = eef_rotations.as_quat()
    observations[:, 16:19] = object_positions
    observations[:, 19:23] = object_rotations.as_quat()
    # Give one row an equivalent quaternion with the opposite sign.
    observations[1, 19:23] *= -1
    reconstructed = canonicalize_relative_pose(observations)
    np.testing.assert_allclose(reconstructed[:, 9:12], relative_positions, atol=2e-7)
    assert np.all(reconstructed[:, 15] >= 0)
    for row in range(2):
        actual = Rotation.from_quat(reconstructed[row, 12:16])
        np.testing.assert_allclose(actual.as_matrix(), relative_rotations[row].as_matrix(), atol=1e-6)


def test_v20m_observation_override_mmap_checks_source_order_and_hashes(tmp_path):
    source = np.zeros((4, 23), dtype=np.float32)
    source[:, 3] = 1.0
    source[:, 19] = 1.0
    source[:, 0] = np.arange(4, dtype=np.float32)
    following = source.copy()
    following[:, 0] = np.arange(4, dtype=np.float32)
    fixed = canonicalize_relative_pose(source)
    fixed_next = canonicalize_relative_pose(following)
    obs_path = tmp_path / "obs.npy"
    next_path = tmp_path / "next.npy"
    metadata_path = tmp_path / "obs.json"
    np.save(obs_path, fixed)
    np.save(next_path, fixed_next)
    import json
    metadata_path.write_text(json.dumps({
        "schema_version": "robomimic_v20m_relative_pose_v1",
        "dataset_id": "test-dataset",
        "row_count": 4,
        "input_observations_sha256": array_content_sha256(source),
        "input_next_observations_sha256": array_content_sha256(following),
        "observations_sha256": array_content_sha256(fixed),
        "next_observations_sha256": array_content_sha256(fixed_next),
    }))
    loaded, loaded_next, _ = load_observation_override(
        obs_path, next_path, metadata_path, source, following, "test-dataset"
    )
    assert isinstance(loaded, np.memmap)
    assert isinstance(loaded_next, np.memmap)
    np.testing.assert_array_equal(loaded, fixed)
    np.testing.assert_array_equal(loaded_next, fixed_next)
    with np.testing.assert_raises(ValueError):
        load_observation_override(obs_path, next_path, metadata_path, source[::-1], following, "test-dataset")
