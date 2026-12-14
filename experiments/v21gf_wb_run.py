#!/usr/bin/env python3
"""v2.1gf-wb stages, reusing the committed v2.1gf-o implementation."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

import v21gf_data as data
import v21iq_inverse as iq

OUT = ROOT / "outputs/robomimic/square_mh/v21gf_wb"
DATA = ROOT / "outputs/robomimic/square_mh/v21wb/data/wb_subset.hdf5"
GRAPH = ROOT / "outputs/robomimic/square_mh/v21wb/graph"
MEMMAP = ROOT / "outputs/robomimic/v21wb/subset_memmap/square"
EXPECTED_SUBSET_SHA = "0698b340e057f8df6f1fbd5fc87486f9da44bc9ba86bfa0347055a9806f5065b"
EXPECTED_ROWS = 44_676

# The shared v2.1gf modules resolve all dataset/output paths through these modules.
data.OUT = OUT
data.ROWS = EXPECTED_ROWS
data.SPLIT = OUT / "split.json"
iq.DATA = DATA
iq.GRAPH = GRAPH
iq.META_PATH = MEMMAP / "metadata.json"

import v21gf_o_run as shared

shared.OUT = OUT
shared.PREVIOUS = OUT


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def input_gate() -> dict:
    import h5py

    required = [DATA, GRAPH / "cost_steps.npy", GRAPH / "node_rows.npy", GRAPH / "node_demos.npy",
                GRAPH / "local_radii.npy", GRAPH / "component_edges_upper.npy", GRAPH / "gates.json",
                MEMMAP / "metadata.json", MEMMAP / "observations.npy", MEMMAP / "actions.npy",
                MEMMAP / "action_chunks.npy", ROOT / "docs/reports/v2.1wb.md"]
    missing = [str(path) for path in required if not path.is_file()]
    hashes = {}
    errors = [f"missing: {path}" for path in missing]
    for key, path in (("subset_hdf5", DATA), ("graph_cost_steps", GRAPH / "cost_steps.npy"),
                      ("graph_node_rows", GRAPH / "node_rows.npy"),
                      ("graph_edges", GRAPH / "component_edges_upper.npy"),
                      ("memmap_metadata", MEMMAP / "metadata.json"),
                      ("memmap_observations", MEMMAP / "observations.npy"),
                      ("memmap_actions", MEMMAP / "actions.npy"),
                      ("memmap_action_chunks", MEMMAP / "action_chunks.npy")):
        if path.is_file():
            hashes[key] = _sha(path)
    subset_sha = hashes.get("subset_hdf5")
    if subset_sha and subset_sha != EXPECTED_SUBSET_SHA:
        errors.append(f"subset SHA256 {subset_sha} != {EXPECTED_SUBSET_SHA}")
    if not missing:
        meta = data.read_json(MEMMAP / "metadata.json")
        gates = data.read_json(GRAPH / "gates.json")
        with h5py.File(DATA, "r") as h5:
            demos = sorted(h5["data"], key=lambda name: int(name.removeprefix("demo_")))
            lengths = [int(h5[f"data/{name}"].attrs["num_samples"]) for name in demos]
        row_count = int(sum(lengths))
        if meta.get("source_sha256") != EXPECTED_SUBSET_SHA:
            errors.append(f"memmap source SHA256 {meta.get('source_sha256')} != {EXPECTED_SUBSET_SHA}")
        if int(meta.get("rows", -1)) != EXPECTED_ROWS or row_count != EXPECTED_ROWS:
            errors.append(f"row count metadata/HDF5 {meta.get('rows')}/{row_count} != {EXPECTED_ROWS}")
        if len(demos) != 150 or list(meta.get("demo_order", [])) != demos:
            errors.append("WB50 demo count/order differs between HDF5 and memmap metadata")
        if int(gates.get("G0", {}).get("row_count", -1)) != EXPECTED_ROWS:
            errors.append("WB50 graph G0 row count mismatch")
        composition = gates.get("G0", {}).get("composition", {})
        if composition != {"worse": 100, "okay": 0, "better": 50}:
            errors.append(f"WB50 quality composition mismatch: {composition}")
        for key, filename, expected_shape in (
                ("graph_cost_steps", "cost_steps.npy", (EXPECTED_ROWS,)),
                ("graph_node_rows", "node_rows.npy", None)):
            shape = list(data.load(GRAPH / filename).shape)
            if key == "graph_cost_steps" and shape != list(expected_shape):
                errors.append(f"graph {filename} shape {shape} != {list(expected_shape)}")
        for filename, shape in (("observations.npy", (EXPECTED_ROWS, 23)),
                                ("actions.npy", (EXPECTED_ROWS, 7)),
                                ("action_chunks.npy", (EXPECTED_ROWS, 35))):
            actual = list(data.load(MEMMAP / filename).shape)
            if actual != list(shape):
                errors.append(f"memmap {filename} shape {actual} != {list(shape)}")
    result = {"passed": not errors, "errors": errors, "subset_sha256_expected": EXPECTED_SUBSET_SHA,
              "hashes": hashes, "rows": EXPECTED_ROWS, "demos": 150,
              "quality_demo_counts": {"worse": 100, "okay": 0, "better": 50},
              "source_report": str(ROOT / "docs/reports/v2.1wb.md"),
              "root_commit": data.git("rev-parse", "HEAD"),
              "submodules": data.git("submodule", "status").splitlines()}
    data.write_json(OUT / "gates/input.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if errors:
        raise SystemExit(2)
    return result


def setup() -> dict:
    graph = data.graph_dir(0)
    graph.mkdir(parents=True, exist_ok=True)
    copies = {
        OUT / "normalized37.npy": graph / "normalized.npy",
        GRAPH / "cost_steps.npy": graph / "cost_steps_v.npy",
        GRAPH / "node_rows.npy": graph / "node_rows.npy",
        GRAPH / "node_demos.npy": graph / "node_demos.npy",
        GRAPH / "local_radii.npy": graph / "local_radii.npy",
        GRAPH / "component_edges_upper.npy": graph / "component_edges_upper.npy",
        GRAPH / "gates.json": graph / "source_gates.json",
    }
    for source, target in copies.items():
        if source.resolve() == target.resolve():
            continue
        if not target.exists():
            shutil.copyfile(source, target)
        elif _sha(source) != _sha(target):
            raise RuntimeError(f"existing WB50 output differs from source input: {target}")
    states = data.array(graph, "states")
    costs = data.array(graph, "cost_steps_v")
    offsets = data.array(graph, "offsets")
    if len(states) != EXPECTED_ROWS or len(costs) != EXPECTED_ROWS or int(offsets[-1]) != EXPECTED_ROWS:
        raise RuntimeError(f"WB50 state/cost/offset rows differ: {len(states)}/{len(costs)}/{offsets[-1]}")
    result = {"rows": len(states), "demos": len(offsets)-1, "source_cost_sha256": _sha(GRAPH / "cost_steps.npy"),
              "cost_dtype": str(costs.dtype), "finite_cost_rows": int(__import__("numpy").isfinite(costs).sum()),
              "nodes": int(len(data.array(graph, "node_rows"))),
              "augmentation_edges": int(len(data.array(graph, "component_edges_upper")))}
    data.write_json(OUT / "setup.json", result)
    return result


def main() -> None:
    import argparse
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    stage = parser.parse_args().stage
    started = time.perf_counter()
    if stage == "input_gate":
        result = input_gate()
    elif stage == "prepare":
        from v21gf_wb_prepare import prepare
        result = prepare()
    elif stage == "setup":
        result = setup()
    elif stage == "inverse_0":
        # WB50 starts a fresh five-seed inverse ensemble; v2.1gf-o's run-stage
        # helper is for online rounds and therefore restores the prior round.
        import v21gf_learning as learning
        result = learning.train_inverse(0)
    elif stage == "report":
        from v21gf_wb_report import report
        result = report()
    else:
        # All remaining stages are the same committed v2.1gf-o functions/protocol.
        shared.setup = setup
        sys.argv = [str(ROOT / "experiments/v21gf_o_run.py"), stage]
        shared.main()
        return
    result["stage_seconds"] = time.perf_counter() - started
    data.stage_result(stage, **result)


if __name__ == "__main__":
    main()
