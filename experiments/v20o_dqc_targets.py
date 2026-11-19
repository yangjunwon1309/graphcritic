#!/usr/bin/env python3
"""Convert existing robomimic QC discounted-sum targets to DQC gamma powers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.v20g_adv_weights import array_content_sha256
from graphcritic.envs.robomimic import load_robomimic_mh


TASK_INPUTS = {
    "can": {
        "version": "v20f",
        "weight_version": "v20g",
        "dataset_sha256": "c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7",
    },
    "square": {
        "version": "v20g",
        "weight_version": "v20l",
        "dataset_sha256": "da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d",
    },
}
GAMMA = 0.995
HORIZON = 5


def discounted_sum_to_gamma_power(target_y, gamma: float, valid, loss_mask):
    """Invert the discounted unit-success return into gamma**time labels."""
    target_y = np.asarray(target_y, dtype=np.float32)
    valid = np.asarray(valid, dtype=np.bool_)
    loss_mask = np.asarray(loss_mask, dtype=np.bool_)
    if target_y.ndim != 1 or valid.shape != target_y.shape or loss_mask.shape != target_y.shape:
        raise ValueError("target and masks must be aligned one-dimensional arrays")
    if not 0.0 < gamma < 1.0 or np.any(loss_mask & ~valid):
        raise ValueError("invalid discount or target loss mask")
    if not np.all(np.isfinite(target_y)):
        raise ValueError("QC target must be finite")
    gamma_power = np.clip(1.0 - (1.0 - float(gamma)) * target_y.astype(np.float64), 0.0, 1.0)
    gamma_power[~valid] = 0.0
    return gamma_power.astype(np.float32), valid, loss_mask


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(task: str, output: Path) -> dict:
    paths = TASK_INPUTS[task]
    data = load_robomimic_mh(task)
    expected_dataset_id = f"robomimic:{task}-mh-low_dim:{paths['dataset_sha256']}"
    if data.dataset_id != expected_dataset_id:
        raise ValueError(f"{task} dataset ID mismatch: {data.dataset_id}")

    graph_dir = ROOT / f"outputs/robomimic/{task}_mh/{paths['version']}/graphs/v1"
    weight_path = ROOT / f"outputs/robomimic/{task}_mh/{paths['weight_version']}/weights/graph_adv.npy"
    target_path = graph_dir / "targets.npz"
    target_meta_path = graph_dir / "targets.json"
    weight_meta_path = weight_path.with_suffix(".json")
    target_meta = json.loads(target_meta_path.read_text())
    weight_meta = json.loads(weight_meta_path.read_text())
    if target_meta["config"]["dataset_id"] != data.dataset_id:
        raise ValueError("QC target uses a different dataset ID")
    if int(target_meta["config"]["h"]) != HORIZON or not np.isclose(target_meta["config"]["gamma"], GAMMA):
        raise ValueError("QC target horizon/gamma do not match the v2.0o specification")
    if weight_meta["dataset_id"] != data.dataset_id or int(weight_meta["row_count"]) != len(data.observations):
        raise ValueError("AWR weights use a different dataset or row count")
    if weight_meta["qc_observations_content_sha256"] != array_content_sha256(data.observations):
        raise ValueError("AWR weights are not aligned with the QC observation rows")

    with np.load(target_path, allow_pickle=False) as targets:
        target_y = np.asarray(targets["y"], dtype=np.float32)
        valid = np.asarray(targets["valid"], dtype=np.bool_)
        loss_mask = np.asarray(targets["loss_mask"], dtype=np.bool_)
    if target_y.shape != (len(data.observations),):
        raise ValueError("QC target row count does not match robomimic transitions")
    gamma_power, valid, loss_mask = discounted_sum_to_gamma_power(target_y, GAMMA, valid, loss_mask)

    weights = np.load(weight_path, mmap_mode="r", allow_pickle=False)
    if weights.shape != (len(data.observations),) or weights.dtype != np.float32:
        raise ValueError("AWR weights are not row-aligned float32")
    if weight_meta["weights_content_sha256"] != array_content_sha256(weights):
        raise ValueError("AWR weight content hash mismatch")

    output.mkdir(parents=True, exist_ok=True)
    npz_path = output / "graph_targets.npz"
    np.savez_compressed(npz_path, y=gamma_power, valid=valid, loss_mask=loss_mask)
    array_meta = {
        key: {"dtype": value.dtype.str, "shape": list(value.shape), "content_sha256": array_content_sha256(value)}
        for key, value in (("y", gamma_power), ("valid", valid), ("loss_mask", loss_mask))
    }
    metadata = {
        "schema_version": "robomimic_v20o_dqc_gamma_pow_v1",
        "dataset_id": data.dataset_id,
        "row_count": len(gamma_power),
        "h": HORIZON,
        "gamma": GAMMA,
        "graph_hash": target_meta["config"]["graph_hash"],
        "source_qc_target_content_hash": target_meta["content_hash"],
        "source_qc_target_file_sha256": _file_sha256(target_path),
        "source_graph_target_path": str(target_path.relative_to(ROOT)),
        "source_graph_arrays_path": str((graph_dir / "d1_full_graph_arrays.npz").relative_to(ROOT)),
        "source_awr_weights_path": str(weight_path.relative_to(ROOT)),
        "source_awr_weights_content_sha256": weight_meta["weights_content_sha256"],
        "observations_content_sha256": array_content_sha256(data.observations),
        "actions_content_sha256": array_content_sha256(data.actions),
        "arrays": array_meta,
        "gamma_power_definition": "clip(1 - (1-gamma) * QC discounted unit-success return, 0, 1); invalid rows are zero",
    }
    for key, values in (("y", gamma_power), ("valid", valid), ("loss_mask", loss_mask)):
        metadata[f"{key}_content_sha256"] = array_content_sha256(values)
    metadata_path = npz_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    result = {
        "task": task,
        "dataset_id": data.dataset_id,
        "rows": len(gamma_power),
        "valid_rows": int(np.count_nonzero(valid)),
        "loss_mask_rows": int(np.count_nonzero(loss_mask)),
        "gamma_power_p10_p50_p90": [float(x) for x in np.quantile(gamma_power[loss_mask], [0.1, 0.5, 0.9])],
        "graph_hash": metadata["graph_hash"],
        "target_path": str(npz_path.relative_to(ROOT)),
        "target_metadata_path": str(metadata_path.relative_to(ROOT)),
        "awr_weights_content_sha256": weight_meta["weights_content_sha256"],
        "observations_content_sha256": metadata["observations_content_sha256"],
        "actions_content_sha256": metadata["actions_content_sha256"],
    }
    (output / "prepare.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASK_INPUTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    result = prepare(args.task, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
