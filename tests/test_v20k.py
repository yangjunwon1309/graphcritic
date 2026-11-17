from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.v20k_contrast_pairs import _pair_digest, _sha256_array, _write_pair_arrays, contrast_target

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party/qc"
if str(QC) not in sys.path:
    sys.path.insert(0, str(QC))
from agents.acfql import _combine_contrast_pair_loss  # noqa: E402
from main import _load_contrast_pairs  # noqa: E402


def _toy_pair_files(tmp_path, x_rows=(1,), y_rows=(11,)):
    observations = np.arange(20 * 23, dtype=np.float32).reshape(20, 23)
    x = np.asarray(x_rows, dtype=np.int32)
    y = np.asarray(y_rows, dtype=np.int32)
    targets = np.asarray([8.5] * len(x), dtype=np.float32)
    metadata = _write_pair_arrays(tmp_path, list(zip(x.tolist(), y.tolist(), targets.tolist())), {
        "dataset_id": "dataset:test",
        "dataset_row_count": len(observations),
        "graph_hash": "graph:test",
        "qc_observations_content_sha256": _sha256_array(observations),
    })
    terminals = np.zeros(20, dtype=np.float32)
    terminals[[9, 19]] = 1.0
    dataset = {"observations": observations, "terminals": terminals}
    loss_mask = np.ones(20, dtype=np.bool_)
    return tmp_path / "contrast_pairs.json", metadata, dataset, loss_mask


def test_contrast_pair_rows_are_memmap_aligned_and_hash_checked(tmp_path):
    manifest, metadata, dataset, loss_mask = _toy_pair_files(tmp_path)
    loaded = _load_contrast_pairs(manifest, metadata["pairs_content_sha256"], "dataset:test", "graph:test",
                                  dataset, loss_mask, 5)
    assert isinstance(loaded["x_row"], np.memmap)
    np.testing.assert_array_equal(loaded["x_row"], [1])
    np.testing.assert_array_equal(loaded["y_row"], [11])
    assert loaded["metadata"]["pairs_content_sha256"] == _pair_digest(
        loaded["x_row"], loaded["y_row"], loaded["target"]
    )
    with pytest.raises(ValueError, match="aggregate content hash"):
        _load_contrast_pairs(manifest, "0" * 64, "dataset:test", "graph:test", dataset, loss_mask, 5)


def test_contrast_loader_rejects_same_demo_neighbors(tmp_path):
    manifest, metadata, dataset, loss_mask = _toy_pair_files(tmp_path, x_rows=(1,), y_rows=(2,))
    with pytest.raises(ValueError, match="different demonstration"):
        _load_contrast_pairs(manifest, metadata["pairs_content_sha256"], "dataset:test", "graph:test",
                             dataset, loss_mask, 5)


def test_disabled_contrast_path_is_exactly_the_data_loss():
    data_loss = jnp.asarray(3.125, dtype=jnp.float32)
    contrast_loss = jnp.asarray(100.0, dtype=jnp.float32)
    disabled = _combine_contrast_pair_loss(data_loss)
    np.testing.assert_array_equal(np.asarray(disabled), np.asarray(data_loss))
    enabled = _combine_contrast_pair_loss(data_loss, contrast_loss)
    assert float(enabled) == float(data_loss + contrast_loss)


def test_synthetic_contrast_target_adds_horizon_tau_and_lambda():
    assert contrast_target(12.0, 7.5, horizon=5, lambda_c=2.5) == 27.0
