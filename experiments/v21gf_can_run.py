#!/usr/bin/env python3
"""Can WO20/WB20 execution of the committed v2.1gf-wb pipeline."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

import v21gf_data as data
import v21iq_inverse as iq
import v21oc_oracle_continuous_adv as oc
from v21gf_can_probe import input_gate, coordinate_probe

BASE = ROOT / "outputs/robomimic/can_mh"
SETTINGS = {
    "wo20": {"out": BASE / "v21gf_can/wo20", "data": BASE / "v21/data/gsr_subset.hdf5",
             "graph": BASE / "v21b/graph", "memmap": ROOT / "outputs/robomimic/v21e/selection_ood_diag/subset_memmap/can",
             "rows": 34402, "sha": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8"},
    "wb20": {"out": BASE / "v21gf_can/wb20", "data": BASE / "v21wb/data/wb_subset.hdf5",
             "graph": BASE / "v21wb/graph", "memmap": ROOT / "outputs/robomimic/v21wb/subset_memmap/can",
             "rows": 33203, "sha": "a0ec63d1340d1f3ce26d93c64e290b1b04e30058ec7569c94fa74e6085e9d6cd"},
}
CFG = None


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure(dataset):
    global CFG
    if dataset not in SETTINGS:
        raise SystemExit("dataset must be wo20 or wb20")
    CFG = {**SETTINGS[dataset], "name": dataset}
    data.OUT = CFG["out"]
    data.ROWS = CFG["rows"]
    data.SPLIT = data.OUT / "split.json"
    data.TASK = "can"
    os.environ["V21GF_CAN_DATASET"] = dataset
    os.environ["V21GF_CAN_DATA_PATH"] = str(CFG["data"])
    iq.DATA, iq.GRAPH = CFG["data"], CFG["graph"]
    iq.META_PATH = CFG["memmap"] / "metadata.json"
    iq.OUT = data.OUT / "inverse"
    oc.DATA = CFG["data"]
    oc.HORIZON = 400


def setup():
    graph = data.graph_dir(0)
    graph.mkdir(parents=True, exist_ok=True)
    copies = {
        CFG["graph"] / "cost_steps.npy": graph / "cost_steps_v.npy",
        CFG["graph"] / "node_rows.npy": graph / "node_rows.npy",
        CFG["graph"] / "node_demos.npy": graph / "node_demos.npy",
        CFG["graph"] / "local_radii.npy": graph / "local_radii.npy",
        CFG["graph"] / "component_edges_upper.npy": graph / "component_edges_upper.npy",
        CFG["graph"] / "gates.json": graph / "source_gates.json",
    }
    for source, target in copies.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        if source.resolve() == target.resolve():
            continue
        if not target.exists():
            shutil.copyfile(source, target)
        elif sha(source) != sha(target):
            raise RuntimeError(f"existing Can artifact differs from source: {target}")
    states = data.array(graph, "states")
    costs = data.array(graph, "cost_steps_v")
    offsets = data.array(graph, "offsets")
    nodes = data.array(graph, "node_rows")
    if len(states) != CFG["rows"] or len(costs) != CFG["rows"] or int(offsets[-1]) != CFG["rows"]:
        raise RuntimeError("prepared Can rows, costs, or demo offsets disagree")
    result = {"dataset": CFG["name"], "rows": len(states), "demos": len(offsets)-1,
              "nodes": len(nodes), "finite_cost_rows": int(__import__("numpy").isfinite(costs).sum()),
              "augmentation_edges": int(len(data.array(graph, "component_edges_upper"))),
              "source_cost_sha256": sha(CFG["graph"] / "cost_steps.npy")}
    data.write_json(data.OUT / "setup.json", result)
    return result


def main():
    import argparse
    import v21gf_learning as learning
    import v21gf_o_run as shared
    import v21gf_online as online
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(SETTINGS))
    parser.add_argument("stage")
    args = parser.parse_args()
    configure(args.dataset)
    started = time.perf_counter()
    stage = args.stage
    if stage == "input_gate":
        result = input_gate()
    elif stage == "coordinate_probe":
        result = coordinate_probe()
    elif stage == "prepare":
        from v21gf_can_prepare import prepare
        result = prepare(args.dataset, out=CFG["out"], data_path=CFG["data"], memmap_path=CFG["memmap"])
    elif stage == "setup":
        result = setup()
    elif stage == "inverse_0":
        result = learning.train_inverse(0)
    elif stage == "report":
        from v21gf_can_report import report
        result = report()
        return
    else:
        # Keep the v2.1gf-wb stage protocol and defaults; redirect all paths
        # through the Can configuration and install the Can-aware geometry.
        shared.OUT = data.OUT
        shared.PREVIOUS = data.OUT
        shared.setup = setup
        online.WORKERS = 10
        try:
            constants = data.read_json(data.OUT / "constants.json")
            shared.TAU = float(constants["tau_s"])
            shared.KAPPA = float(constants["kappa"])
        except FileNotFoundError:
            pass
        sys.argv = [str(ROOT / "experiments/v21gf_o_run.py"), stage]
        shared.main()
        return
    result["stage_seconds"] = time.perf_counter() - started
    data.stage_result(stage, **result)


if __name__ == "__main__":
    main()
