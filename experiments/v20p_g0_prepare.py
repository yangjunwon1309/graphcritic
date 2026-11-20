#!/usr/bin/env python3
"""Prepare and gate the Square v2.0p G0 DQC targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.v20g_adv_weights import array_content_sha256, compute_advantages
from experiments.v20g_diagnostics import _discounted_targets
from experiments.v20o_dqc_targets import GAMMA, HORIZON, discounted_sum_to_gamma_power
from graphcritic.envs.robomimic import load_robomimic_mh
from graphcritic.io import load_targets


ROOT = Path(__file__).resolve().parents[1]
V20G = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1"
V20O = ROOT / "outputs/robomimic/square_mh/v20o/dqc"
V20O_RUN = ROOT / (
    "outputs/robomimic/square_mh/v20o/runs/DQC_graph/seed0/dqc/"
    "v20o-square-dqc-graph-s0/sd00020261119_225935"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_config_comparison(output: Path, data_id: str) -> dict:
    flags_path = V20O_RUN / "flags.json"
    flags = json.loads(flags_path.read_text())
    if flags["task_mode"] != "robomimic" or flags["env_name"] != "square-mh-low_dim":
        raise ValueError("v2.0o reference flags are not the Square robomimic run")
    if flags["critic_mode"] != "graph" or flags["agent"].get("bc_weight_mode") != "graph_adv":
        raise ValueError("v2.0o reference is not graph+AWR")
    if flags["graph_dataset_id"] != data_id:
        raise ValueError("v2.0o reference uses a different Square dataset")

    common_agent = dict(flags["agent"])
    p1_agent = dict(common_agent, bc_weight_mode="none")
    p2_agent = dict(common_agent, bc_weight_mode="none")
    base_target = str(V20O / "graph_targets.npz")
    g0_target = str(output / "g0" / "graph_targets.npz")
    differences = {
        "P1_G0_BC": {
            "changed_fields": {
                "run_group": [flags["run_group"], "v20p-square-p1-g0-bc-s0"],
                "save_dir": [flags["save_dir"], str(output / "runs/P1")],
                "graph_targets": [base_target, g0_target],
                "bc_weights": [flags["bc_weights"], None],
                "agent.bc_weight_mode": ["graph_adv", "none"],
                "best_of_n_eval_values": ["4", "1,4"],
            },
            "agent_config": p1_agent,
        },
        "P2_graph_no_AWR": {
            "changed_fields": {
                "run_group": [flags["run_group"], "v20p-square-p2-graph-no-awr-s0"],
                "save_dir": [flags["save_dir"], str(output / "runs/P2")],
                "bc_weights": [flags["bc_weights"], None],
                "agent.bc_weight_mode": ["graph_adv", "none"],
            },
            "agent_config": p2_agent,
        },
    }
    payload = {
        "reference_run_dir": str(V20O_RUN.relative_to(ROOT)),
        "reference_flags_sha256": file_sha256(flags_path),
        "reference_flags": flags,
        "shared_settings": {
            "task_mode": "robomimic", "env_name": "square-mh-low_dim", "seed": 0,
            "offline_steps": 300000, "eval_interval": 50000, "eval_episodes": 50,
            "batch_size": 256, "lr": 0.0003, "discount": 0.995,
            "policy_chunk_size": 5, "backup_horizon": 5,
            "actor_hidden_dims": [1024, 1024, 1024, 1024],
            "value_hidden_dims": [1024, 1024, 1024, 1024],
            "kappa_d": 0.5, "kappa_b": 0.9,
        },
        "p1_p2_differences": differences,
        "note": "P2 reuses the existing DQC bc_weight_mode=none default; no DQC source flag change is needed.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "config_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    return payload


def prepare(output: Path) -> dict:
    data = load_robomimic_mh("square")
    g0_path = V20G / "g0_arrays.npz"
    graph_path = V20G / "d1_full_graph_arrays.npz"
    g0_qc_path = V20G / "g0_targets.npz"
    graph_qc_path = V20G / "targets.npz"
    v20o_target_path = V20O / "graph_targets.npz"

    with np.load(g0_path, allow_pickle=False) as archive:
        c0 = np.asarray(archive["cost_steps"], dtype=np.float64)
    with np.load(graph_path, allow_pickle=False) as archive:
        c_graph = np.asarray(archive["cost_steps"], dtype=np.float64)
    g0_target = load_targets(g0_qc_path, expected_dataset_id=data.dataset_id, require_loss_mask=True)
    graph_target = load_targets(graph_qc_path, expected_dataset_id=data.dataset_id, require_loss_mask=True)
    with np.load(v20o_target_path, allow_pickle=False) as archive:
        v20o_valid = np.asarray(archive["valid"])
        v20o_loss_mask = np.asarray(archive["loss_mask"])
    if c0.shape != (len(data.observations),) or c_graph.shape != c0.shape:
        raise ValueError("G0/V1 C arrays are not aligned to the Square transition rows")
    if not np.all(np.isfinite(c0)) or not np.all(np.isfinite(c_graph)):
        raise ValueError("P0 requires finite G0 and graph costs for all transition rows")
    if not np.array_equal(g0_target.valid, graph_target.valid):
        raise ValueError("G0 and graph targets have different valid masks")
    if not np.array_equal(graph_target.loss_mask, v20o_loss_mask):
        raise ValueError("graph target loss mask differs from the v2.0o DQC mask")
    if not np.array_equal(graph_target.valid, v20o_valid):
        raise ValueError("G0 target valid mask differs from the v2.0o DQC mask")
    if g0_target.h != HORIZON or not np.isclose(g0_target.discount_gamma, GAMMA):
        raise ValueError("G0 QC target does not use the requested h/gamma")
    if g0_target.y.shape != graph_target.y.shape:
        raise ValueError("G0 and graph QC targets differ in row count")

    valid = np.asarray(g0_target.valid, dtype=np.bool_)
    advantage, _chunk_cost = compute_advantages(c0, data.rewards, valid, data.demo_offsets, HORIZON)
    max_abs_advantage = float(np.max(np.abs(advantage[valid])))
    graph_violation = c_graph - c0
    max_graph_over_g0 = float(np.max(graph_violation))
    if np.any(graph_violation > 1e-6):
        raise ValueError(f"v2.0g graph C exceeds G0 C by {max_graph_over_g0} frames")
    shorter = c_graph < c0 - 1e-8
    reduction = c0[shorter] - c_graph[shorter]

    # Rebuild the G0 return with V1's exact valid/loss mask. The legacy G0
    # artifact has an all-valid loss mask and is not the v2.0o training mask.
    g0_matched_target = _discounted_targets(
        data, c0, np.asarray(graph_target.loss_mask, dtype=np.bool_),
        g0_target.graph_hash, GAMMA,
    )
    if not np.array_equal(g0_matched_target.valid, graph_target.valid):
        raise ValueError("rebuilt G0 valid mask differs from the V1 graph target")
    if not np.array_equal(g0_matched_target.loss_mask, graph_target.loss_mask):
        raise ValueError("rebuilt G0 loss mask differs from the V1 graph target")
    # Preserve the matched G0 QC return and masks; convert to DQC gamma powers.
    y, target_valid, loss_mask = discounted_sum_to_gamma_power(
        g0_matched_target.y, GAMMA, g0_matched_target.valid, g0_matched_target.loss_mask
    )
    if max_abs_advantage != 0.0:
        raise ValueError(f"P0 requires A=0 on every valid row; observed max |A|={max_abs_advantage}")
    if not np.array_equal(target_valid, g0_matched_target.valid) or not np.array_equal(loss_mask, g0_matched_target.loss_mask):
        raise ValueError("G0 gamma-power conversion changed target masks")

    output.mkdir(parents=True, exist_ok=True)
    g0_dir = output / "g0"
    g0_dir.mkdir(parents=True, exist_ok=True)
    target_file = g0_dir / "graph_targets.npz"
    np.savez_compressed(target_file, y=y, valid=target_valid, loss_mask=loss_mask)
    hashes = {
        key: {
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
            "content_sha256": array_content_sha256(arr),
        }
        for key, arr in (("y", y), ("valid", target_valid), ("loss_mask", loss_mask))
    }
    target_meta = {
        "schema_version": "robomimic_v20o_dqc_gamma_pow_v1",
        "dataset_id": data.dataset_id,
        "row_count": int(len(y)),
        "h": HORIZON,
        "gamma": GAMMA,
        "graph_hash": g0_target.graph_hash,
        "gamma_power_definition": "converted v2.0g G0 QC discounted unit-success return; invalid rows are zero",
        "source_qc_g0_target_path": "rebuilt from v2.0g G0 C with V1 valid/loss mask",
        "source_qc_g0_reference_target_content_hash": json.loads(g0_qc_path.with_suffix(".json").read_text())["content_hash"],
        "source_qc_graph_loss_mask_content_sha256": array_content_sha256(graph_target.loss_mask),
        "source_v20o_graph_target_path": str(v20o_target_path.relative_to(ROOT)),
        "source_v20o_graph_target_sha256": file_sha256(v20o_target_path),
        "observations_content_sha256": array_content_sha256(data.observations),
        "actions_content_sha256": array_content_sha256(data.actions),
        "arrays": hashes,
    }
    for key, arr in (("y", y), ("valid", target_valid), ("loss_mask", loss_mask)):
        target_meta[f"{key}_content_sha256"] = hashes[key]["content_sha256"]
    target_file.with_suffix(".json").write_text(json.dumps(target_meta, indent=2, sort_keys=True) + "\n")

    ones = np.zeros(len(y), dtype=np.float32)
    ones[valid] = 1.0
    weights_file = g0_dir / "awr_weights_unit.npy"
    np.save(weights_file, ones, allow_pickle=False)
    config = _write_config_comparison(output, data.dataset_id)

    result = {
        "status": "pass",
        "task": "square",
        "dataset_id": data.dataset_id,
        "rows": int(len(y)),
        "valid_rows": int(np.count_nonzero(valid)),
        "loss_mask_rows": int(np.count_nonzero(loss_mask)),
        "h": HORIZON,
        "gamma": GAMMA,
        "G0_max_abs_advantage_valid_rows": max_abs_advantage,
        "AWR_weight_valid_min_max": [float(ones[valid].min()), float(ones[valid].max())],
        "C_graph_le_C0_all_rows": bool(np.all(graph_violation <= 1e-6)),
        "max_C_graph_minus_C0_frames": max_graph_over_g0,
        "C_graph_less_C0_rows": int(np.count_nonzero(shorter)),
        "C_graph_less_C0_fraction": float(np.mean(shorter)),
        "shortening_p50_p90_frames": [float(x) for x in np.percentile(reduction, [50, 90])],
        "reference_v20g_v1_fraction": 0.13880665419727242,
        "reference_v20g_v1_shortening_p50_p90": [71.44324684143066, 238.1608691215515],
        "target_path": str(target_file.relative_to(ROOT)),
        "target_metadata_path": str(target_file.with_suffix(".json").relative_to(ROOT)),
        "unit_awr_weights_path": str(weights_file.relative_to(ROOT)),
        "target_y_sha256": hashes["y"]["content_sha256"],
        "unit_weight_sha256": array_content_sha256(ones),
        "config_comparison_path": str((output / "config_comparison.json").relative_to(ROOT)),
        "v20o_flags_sha256": config["reference_flags_sha256"],
    }
    (output / "p0.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
