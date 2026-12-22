#!/usr/bin/env python3
"""Read (or, only if absent, compute) v2.1img PCA explained variance sums."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/v21img/graph_check/g1"


def pca_values(task: str) -> dict:
    import numpy as np
    from sklearn.decomposition import PCA
    root = ROOT / "outputs/robomimic/v21img" / task
    graph = root / "graph"
    result = {"task": task, "cameras": {}}
    for label, pool_name in (("agentview", "pooled_agent.npy"), ("wrist", "pooled_wrist.npy")):
        path = graph / f"pca_{label}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                value = float(np.asarray(saved["explained_variance_ratio"], dtype=np.float64).sum())
            result["cameras"][label] = {"explained_variance_ratio_sum": value, "source": "saved PCA"}
            continue
        pooled_path = root / pool_name
        nodes_path = graph / "nodes.npz"
        offsets_path = ROOT / "outputs/robomimic/square_mh" / ("v21gf_o" if task == "sqwo" else "v21gf_wb") / "graph/offsets.npy"
        for required in (pooled_path, nodes_path, offsets_path):
            if not required.is_file():
                raise FileNotFoundError(str(required))
        with np.load(nodes_path, allow_pickle=False) as saved:
            trial, row = saved["trial"].astype(np.int64), saved["row"].astype(np.int64)
        offsets = np.asarray(np.load(offsets_path, allow_pickle=False), dtype=np.int64)
        indices = offsets[trial] + row
        pooled = np.load(pooled_path, mmap_mode="r", allow_pickle=False)
        train = np.asarray(pooled[indices], dtype=np.float32)
        mean = train.mean(axis=0, dtype=np.float64)
        std = train.std(axis=0, dtype=np.float64)
        std[std < 1e-8] = 1.0
        model = PCA(n_components=64, svd_solver="randomized", random_state=0)
        model.fit((train - mean) / std)
        result["cameras"][label] = {"explained_variance_ratio_sum": float(model.explained_variance_ratio_.sum()),
                                    "source": "computed from saved pooled features; not written over existing PCA"}
    output = OUT / task / "pca.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(output)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("sqwo", "sqwb"))
    args = parser.parse_args()
    print(json.dumps(pca_values(args.task), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
