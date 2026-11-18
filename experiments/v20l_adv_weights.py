#!/usr/bin/env python3
"""Build Square v2.0l graph-advantage actor weights from v2.0g V1 costs."""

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

from experiments.v19_memory import RSSWatch
from experiments.v20g_adv_weights import array_content_sha256, compute_advantages, qc_chunk_valid
from experiments.v20i_data_analysis import _phase_at
from graphcritic.envs.robomimic import load_robomimic_mh


TASK = "square"
HORIZON = 5
BETA = 0.2
SKILLS = ("better", "okay", "worse")
PHASES = ("approach", "grasp", "transport", "insertion")
GRAPH_DIR = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1"
PHASES_PATH = ROOT / "outputs/robomimic/square_mh/v20i/data_analysis.json"
OUT = ROOT / "outputs/robomimic/square_mh/v20l/weights"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantiles(values: np.ndarray) -> list[float] | None:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return None
    return [float(x) for x in np.quantile(array, [0.1, 0.5])]


def run(watch: RSSWatch) -> dict:
    data = load_robomimic_mh(TASK)
    graph_path = GRAPH_DIR / "d1_full_graph_arrays.npz"
    with np.load(graph_path, allow_pickle=False) as graph:
        costs = np.asarray(graph["cost_steps"], dtype=np.float64)
    with np.load(GRAPH_DIR / "targets.npz", allow_pickle=False) as target:
        target_valid = np.asarray(target["valid"], dtype=np.bool_)
        loss_mask = np.asarray(target["loss_mask"], dtype=np.bool_)
    target_meta = json.loads((GRAPH_DIR / "targets.json").read_text())
    graph_meta = json.loads((GRAPH_DIR / "d1.json").read_text())
    phase_meta = json.loads(PHASES_PATH.read_text())
    if target_meta["config"]["dataset_id"] != data.dataset_id or phase_meta["dataset_id"] != data.dataset_id:
        raise ValueError("Square dataset identifiers differ across data, v2.0g, and v2.0i")
    if len(costs) != len(data.observations) or len(target_valid) != len(costs):
        raise ValueError("Square graph costs and target masks do not align to QC rows")
    valid = qc_chunk_valid(data.terminals, data.demo_offsets, HORIZON)
    if not np.array_equal(valid, target_valid):
        raise ValueError("v2.0g V1 valid mask differs from QC chunk validity")

    advantages, chunk_cost = compute_advantages(costs, data.rewards, valid, data.demo_offsets, HORIZON)
    finite = valid & np.isfinite(advantages)
    if not np.all(finite[valid]):
        raise ValueError(f"non-finite graph advantage on {int(np.count_nonzero(valid & ~finite))} valid rows")
    if np.any(advantages[finite] > 1e-4):
        raise ValueError("graph Bellman inequality violated by a positive advantage")
    tiny_positive = finite & (advantages > 0.0)
    advantages[tiny_positive] = 0.0
    weights = np.zeros(len(costs), dtype=np.float32)
    weights[finite] = np.exp(BETA * advantages[finite]).astype(np.float32)
    if not np.all(np.isfinite(weights)) or np.any(weights[finite] > 1.0):
        raise ValueError("computed graph-advantage weights are invalid")

    OUT.mkdir(parents=True, exist_ok=True)
    weights_path = OUT / "graph_adv.npy"
    np.save(weights_path, weights, allow_pickle=False)
    weight_hash = array_content_sha256(weights)
    observations_hash = array_content_sha256(data.observations)
    weight_sum = float(np.sum(weights[finite], dtype=np.float64))
    row_skill = data.demo_skill[data.source_demo]

    by_skill = {}
    for skill_id, skill in enumerate(SKILLS):
        select = finite & (row_skill == skill_id)
        n = int(np.count_nonzero(select))
        sum_w = float(np.sum(weights[select], dtype=np.float64))
        by_skill[skill] = {
            "valid_rows": n,
            "row_share": n / int(np.count_nonzero(finite)),
            "negative_advantage_fraction": float(np.mean(advantages[select] < 0.0)) if n else None,
            "advantage_p10_p50": _quantiles(advantages[select]),
            "mean_weight": sum_w / n if n else None,
            "weight_sum": sum_w,
            "weight_sum_share": sum_w / weight_sum if weight_sum else None,
        }

    by_phase = {phase: {"rows": 0, "negative_advantage_fraction": None} for phase in PHASES}
    per_demo = phase_meta["per_demo"]
    if len(per_demo) != len(data.demo_names):
        raise ValueError("v2.0i per-demo phase metadata does not match Square data")
    for demo_id, demo in enumerate(per_demo):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        start = int(demo["valid_start_frame"])
        boundaries = demo["boundaries"]
        for local_frame in range(max(HORIZON, start), hi - lo - HORIZON):
            row = lo + local_frame
            if not finite[row] or not finite[row + HORIZON]:
                continue
            phase = _phase_at(local_frame, boundaries)
            if phase in by_phase:
                by_phase[phase].setdefault("_negative", []).append(bool(advantages[row] < 0.0))
    for phase, record in by_phase.items():
        negative = record.pop("_negative", [])
        record["rows"] = len(negative)
        record["negative_advantage_fraction"] = float(np.mean(negative)) if negative else None

    graph_hash = graph_meta["d1"].get("graph_hash_full")
    if graph_hash is None:
        graph_hash = graph_meta.get("graph_hash_full")
    metadata = {
        "schema_version": "robomimic_v20l_graph_adv_weights_v1",
        "dataset_id": data.dataset_id,
        "row_count": int(len(weights)),
        "h": HORIZON,
        "beta": BETA,
        "graph_source": str(graph_path.relative_to(ROOT)),
        "graph_hash": graph_hash,
        "gamma_for_graph_target": 0.995,
        "valid_chunk_rows": int(np.count_nonzero(finite)),
        "weights_content_sha256": weight_hash,
        "weights_file_sha256": _file_sha256(weights_path),
        "qc_observations_content_sha256": observations_hash,
        "advantage_definition": "C(s_t) - (c_t + C(s_{t+5})); c_t is h unless first success row occurs in chunk, then its row offset",
        "weight_definition": "exp(0.2 * A), no normalization; invalid rows are zero",
    }
    weights_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    result = {
        "task": TASK,
        "dataset_id": data.dataset_id,
        "row_count": len(weights),
        "valid_rows": int(np.count_nonzero(finite)),
        "advantage_p10_p50": _quantiles(advantages[finite]),
        "advantage_negative_fraction": float(np.mean(advantages[finite] < 0.0)),
        "positive_roundoff_clamped": int(np.count_nonzero(tiny_positive)),
        "weight_min_max": [float(np.min(weights[finite])), float(np.max(weights[finite]))],
        "weight_content_sha256": weight_hash,
        "weights_file_sha256": metadata["weights_file_sha256"],
        "qc_observations_content_sha256": observations_hash,
        "d2_by_skill": by_skill,
        "d2_by_phase": by_phase,
        "phase_labels_source": str(PHASES_PATH.relative_to(ROOT)),
        "weights_path": str(weights_path.relative_to(ROOT)),
        "metadata_path": str(weights_path.with_suffix(".json").relative_to(ROOT)),
        "graph_hash": graph_hash,
        "loss_mask_rows": int(np.count_nonzero(loss_mask)),
        "unweighted_row_count": int(np.count_nonzero(finite)),
    }
    (OUT / "d2.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    watch.set_counts(state_count=len(weights), queue_size=0)
    watch.check()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    args = parser.parse_args()
    with RSSWatch("v20l-square-adv-weights", args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
        result = run(watch)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
