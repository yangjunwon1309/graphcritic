#!/usr/bin/env python3
"""Validate v1.9d graph hashes and row-aligned target artifacts."""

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
from graphcritic.bridges.cube_graph import _graph_hash
from graphcritic.io import load_targets
from v19_memory import RSSWatch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    with RSSWatch("S4-target-and-graph-validation", args.memory_cap_bytes,
                  args.out.with_name("memory_abort_validation.json"), interval_s=1.0) as watch:
        for task in (1, 2):
            watch.set_counts(state_count=task, queue_size=0)
            watch.check()
            graph_dir = args.graph_root / f"task{task}"
            meta = json.loads((graph_dir / "graph.json").read_text())
            with np.load(graph_dir / "graph.npz", allow_pickle=False) as archive:
                arrays = {key: np.asarray(archive[key]) for key in archive.files}
            actual = _graph_hash({key: value for key, value in meta.items() if key != "graph_hash"}, arrays)
            if actual != meta.get("graph_hash"):
                raise ValueError(f"task {task}: graph content hash mismatch")
            targets = load_targets(graph_dir / "targets.npz", expected_dataset_id=meta["dataset_id"],
                                   require_loss_mask=True)
            if targets.graph_hash != actual:
                raise ValueError(f"task {task}: target graph hash mismatch")
            target_meta = json.loads((graph_dir / "targets.json").read_text())
            target_rows = next(item["shape"][0] for item in target_meta["arrays"] if item["name"] == "y")
            if len(targets.y) != int(target_rows):
                raise ValueError(f"task {task}: target row count mismatch")
            results[str(task)] = {
                "graph_hash": actual, "dataset_id": targets.dataset_id,
                "target_kind": targets.kind, "target_h": targets.h,
                "target_gamma": targets.discount_gamma, "target_rows": len(targets.y),
                "target_valid_fraction": float(np.mean(targets.valid)),
                "target_loss_mask_fraction": float(np.mean(targets.loss_mask)),
                "target_sha256": _sha256(graph_dir / "targets.npz"),
            }
    output = {"spec_version": "v1.9d", "tasks": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
