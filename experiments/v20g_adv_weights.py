#!/usr/bin/env python3
"""Build v2.0g graph-advantage BC weights and the matched G0 target."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v19_memory import RSSWatch
from experiments.v20g_diagnostics import _discounted_targets, _json_safe, _save_target_values
from graphcritic.envs.robomimic import load_robomimic_mh
from graphcritic.io import load_targets, save_targets


HORIZON = 5
BETA = 0.2


def array_content_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def qc_chunk_valid(terminals: np.ndarray, offsets: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    terminal = np.asarray(terminals, dtype=np.bool_)
    valid = np.zeros(len(terminal), dtype=np.bool_)
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo), int(hi)
        for row in range(lo, max(lo, hi - horizon)):
            end = row + horizon
            if end < hi and not np.any(terminal[row:end - 1]):
                valid[row] = True
    return valid


def compute_advantages(cost: np.ndarray, rewards: np.ndarray, valid: np.ndarray,
                       offsets: np.ndarray, horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray]:
    """Use graph edge costs; success is the zero-cost success row index."""
    values = np.asarray(cost, dtype=np.float64)
    reward = np.asarray(rewards, dtype=np.float64)
    valid = np.asarray(valid, dtype=np.bool_)
    advantages = np.full(len(values), np.nan, dtype=np.float64)
    chunk_costs = np.full(len(values), np.nan, dtype=np.float64)
    for lo_raw, hi_raw in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        for row in np.flatnonzero(valid[lo:hi]) + lo:
            end = int(row) + horizon
            success = np.flatnonzero(reward[int(row):end] > 0.0)
            # C assigns zero to the first-success state. The matching shortest
            # path cost is its row offset, including the zero-cost terminal row.
            cost_t = int(success[0]) if len(success) else horizon
            chunk_costs[int(row)] = cost_t
            advantages[int(row)] = values[int(row)] - (cost_t + values[end])
    return advantages, chunk_costs


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(task: str, watch: RSSWatch) -> dict:
    if task != "can":
        raise ValueError("P0 advantage weights are defined from the v2.0f Can V1 graph")
    data = load_robomimic_mh(task)
    source = ROOT / "outputs/robomimic/can_mh/v20f/graphs/v1"
    with np.load(source / "d1_full_graph_arrays.npz") as graph_file:
        graph_cost = graph_file["cost_steps"].astype(np.float64)
    with np.load(source / "g0_arrays.npz") as g0_file:
        g0_cost = g0_file["cost_steps"].astype(np.float64)
    v1_targets = load_targets(source / "targets.npz", expected_dataset_id=data.dataset_id, require_loss_mask=True)
    g0_reference = load_targets(source / "g0_targets.npz", expected_dataset_id=data.dataset_id, require_loss_mask=True)
    if len(graph_cost) != len(data.observations) or len(g0_cost) != len(data.observations):
        raise ValueError("v2.0f graph arrays are not aligned with the complete QC dataset")
    valid = qc_chunk_valid(data.terminals, data.demo_offsets)
    if not np.array_equal(valid, v1_targets.valid):
        raise ValueError("v2.0f V1 valid mask is not aligned with QC chunk validity")
    if not np.array_equal(v1_targets.loss_mask, v1_targets.valid & np.load(source / "graph_arrays.npz", allow_pickle=False)["included_rows"]):
        # Full arrays and target inclusion are separately checked; this guard
        # avoids silently changing the V1 holdout mask used by G0.
        raise ValueError("V1 target loss mask does not match its stored included rows")
    v1_value_path = ROOT / "outputs/robomimic/can_mh/v20g/targets/can_v1_values.npy"
    v1_value_path.parent.mkdir(parents=True, exist_ok=True)
    _save_target_values(v1_targets.y, v1_value_path, dataset_id=data.dataset_id,
                        graph_hash=v1_targets.graph_hash,
                        target_content_hash=json.loads((source / "targets.json").read_text())["content_hash"])

    advantages, chunk_cost = compute_advantages(graph_cost, data.rewards, valid, data.demo_offsets)
    finite = valid & np.isfinite(advantages)
    if not np.all(finite[valid]):
        raise ValueError("finite graph C is required for every valid QC chunk")
    positive = advantages[finite] > 1e-4
    if np.any(positive):
        raise ValueError(f"graph Bellman inequality violated by {int(np.count_nonzero(positive))} rows")
    # Clamp only float32 artifact round-off around zero; meaningful positive
    # advantages are rejected above.
    positive_roundoff = finite & (advantages > 0.0)
    advantages[finite & (advantages > 0.0)] = 0.0
    weights = np.zeros(len(data.observations), dtype=np.float32)
    weights[finite] = np.exp(BETA * advantages[finite]).astype(np.float32)
    if np.any(weights[finite] > 1.0):
        raise ValueError("graph-advantage weights must not exceed one")

    out = ROOT / "outputs/robomimic/can_mh/v20g/weights"
    out.mkdir(parents=True, exist_ok=True)
    weight_path = out / "graph_adv.npy"
    np.save(weight_path, weights, allow_pickle=False)
    weight_hash = array_content_sha256(weights)
    obs_hash = array_content_sha256(data.observations)
    metadata = {
        "schema_version": "robomimic_v20g_graph_adv_weights_v1",
        "dataset_id": data.dataset_id,
        "row_count": int(len(weights)),
        "h": HORIZON,
        "beta": BETA,
        "graph_source": str((source / "d1_full_graph_arrays.npz").relative_to(ROOT)),
        "graph_hash": json.loads((source / "d1.json").read_text())["graph_hash_full"],
        "gamma_for_graph_target": 0.995,
        "valid_chunk_count": int(np.count_nonzero(valid)),
        "weights_content_sha256": weight_hash,
        "weights_file_sha256": _hash_file(weight_path),
        "qc_observations_content_sha256": obs_hash,
        "advantage_definition": "C(t) - (c_t + C(t+h)); c_t is h unless first success row occurs in the chunk, then its row offset",
        "weight_definition": "exp(beta * A), no normalization; invalid rows are zero",
    }
    (out / "graph_adv.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    skill_ids = np.asarray(data.source_demo, dtype=np.int64)
    row_skill = data.demo_skill[skill_ids]
    total_valid = int(np.count_nonzero(valid))
    total_weight = float(np.sum(weights[valid], dtype=np.float64))
    d2 = {}
    for skill_id, skill in enumerate(("better", "okay", "worse")):
        selected = valid & (row_skill == skill_id)
        n = int(np.count_nonzero(selected))
        sum_w = float(np.sum(weights[selected], dtype=np.float64))
        d2[skill] = {
            "valid_rows": n,
            "row_share": n / max(1, total_valid),
            "negative_advantage_fraction": float(np.mean(advantages[selected] < 0.0)) if n else None,
            "advantage_p10_p50": [float(x) for x in np.quantile(advantages[selected], [0.1, 0.5])] if n else None,
            "mean_weight": sum_w / n if n else None,
            "weight_sum": sum_w,
            "weight_sum_share": sum_w / total_weight if total_weight else None,
        }

    # G0 uses the V1 row-valid/loss-mask contract, but its self-demo costs and
    # the fixed gamma selected for the v2.0f Can V1 run.
    g0_included = np.asarray(v1_targets.loss_mask, dtype=np.bool_)
    g0_target = _discounted_targets(data, g0_cost, g0_included, g0_reference.graph_hash, 0.995)
    g0_dir = ROOT / "outputs/robomimic/can_mh/v20g/graphs/g0"
    g0_dir.mkdir(parents=True, exist_ok=True)
    g0_path = g0_dir / "targets.npz"
    target_hash = save_targets(
        g0_target, g0_path,
        target_provenance={"kind": "learned", "source": "v2.0g G0 self-demo baseline", "graph_hash": g0_reference.graph_hash},
    )
    checked = load_targets(g0_path, expected_dataset_id=data.dataset_id, require_loss_mask=True)
    if checked.graph_hash != g0_reference.graph_hash or checked.h != HORIZON or checked.discount_gamma != 0.995:
        raise ValueError("G0 target reload validation failed")
    g0_values_path = g0_dir / "target_values.npy"
    _save_target_values(checked.y, g0_values_path, dataset_id=data.dataset_id,
                        graph_hash=checked.graph_hash,
                        target_content_hash=json.loads(g0_path.with_suffix(".json").read_text())["content_hash"])

    # G0's self-demo C is exactly additive under the row-offset convention.
    g0_adv, _ = compute_advantages(g0_cost, data.rewards, valid, data.demo_offsets)
    if np.any(np.abs(g0_adv[valid]) > 1e-9):
        raise ValueError("G0 graph advantage must be exactly zero on every valid chunk")
    result = {
        "task": task,
        "dataset_id": data.dataset_id,
        "row_count": len(weights),
        "valid_rows": total_valid,
        "advantage_p10_p50": [float(x) for x in np.quantile(advantages[valid], [0.1, 0.5])],
        "advantage_positive_roundoff_clamped": int(np.count_nonzero(positive_roundoff)),
        "weight_min_max": [float(np.min(weights[valid])), float(np.max(weights[valid]))],
        "weight_content_sha256": weight_hash,
        "qc_observations_content_sha256": obs_hash,
        "d2_by_skill": d2,
        "g0_advantage_max_abs": float(np.max(np.abs(g0_adv[valid]))),
        "g0_target": {"path": str(g0_path.relative_to(ROOT)), "content_hash": target_hash, "gamma": 0.995,
                      "loss_mask_rows": int(np.count_nonzero(checked.loss_mask))},
        "v1_target_values_path": str(v1_value_path.relative_to(ROOT)),
        "g0_target_values_path": str(g0_values_path.relative_to(ROOT)),
    }
    (out / "d2.json").write_text(json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n")
    watch.set_counts(state_count=len(weights), queue_size=0)
    watch.check()
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("can",), default="can")
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    args = parser.parse_args()
    with RSSWatch("v20g-p0-adv-weights", args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
        result = run(args.task, watch)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
