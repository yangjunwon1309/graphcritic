#!/usr/bin/env python3
"""Transport MH F1-flow online rounds; all experiment artifacts stay in v21gf_tro."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
W_OUT = ROOT / "outputs/robomimic/v21gf_tro/transport_mh300"
OUT = ROOT / "outputs/robomimic/v21gf_tro"
TRF = ROOT / "outputs/robomimic/v21gf_trf/transport_mh300"
TRK = ROOT / "outputs/robomimic/v21gf_trk/transport_mh300"
TR2 = ROOT / "outputs/robomimic/transport_mh/v21gf_tr2/mh300"
TRG = ROOT / "outputs/robomimic/transport_mh/v21gf_tr/mh300/graph"
TRF_REPORT = ROOT / "docs/reports/v2.1gf_tr2_transport_online.md"
REPORT = ROOT / "docs/reports/v2.1gf_tro_online.md"
LOGS = OUT / "logs"

# OUT must be fixed before importing any v21gf transport module.
os.environ["V21GF_TRANSPORT_OUT"] = str(W_OUT)
os.environ.setdefault("V21GF_WORKERS", "1")
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

import numpy as np

OFFLINE_ROWS = 195800
D_LAB = 5.0
KAPPA_EXPECTED = 6.112545794746638
PERTURB_EXPECTED = 0.06353098020563494
STEPS = (25000, 50000, 75000, 100000)
ROUND_STEPS = {r: 100000 + 20000 * r for r in range(5)}
EXPECTED_F1_FLOW = {
    25000: "b5d7c57e8b9f49ddd0d2f6c7c91a40a0ca2b87925bd55a9489d91034e7300d91",
    50000: "14e9bb47f2fd6f81bab181c737ccad0be91572f83d3391321ccd692f6720f625",
    75000: "5823f640ecf17bff0201a60625d161fa654855be56dcfba89cf6755df44df64b",
    100000: "13389d222c0fc52cbb54301c21b2aa2156eea68cbf1239dc55edd64a0a68c71d",
}
EXPECTED_LABELS = {
    "goals.npy": "785b055dd28312b907dc8ee43d8011a94e43297ce81e1f35ccda89e7f3098e19",
    "indices.npy": "9fd686a0ee66bb32077eaab0afc5930a8b69917d4eb84e1788818064ef9a56be",
    "source_ids.npy": "6ce7800b7c87173ae97f84e7e5825d5b4841685f7b48801a56b4a2e512283fd9",
    "states.npy": "98d00dedf4ca1b396664613e795b4a40f3ca1ff275dfa5c632b865b982a1a3fd",
    "weights.npy": "9c4e96dcbcb0c2bdddafdd36449676720404d7919e60f5cd189e114bb2533823",
}
EXPECTED_INVERSE = [
    "751400bfd84e8f3017e8d3c7372addcf37c4686658acee1d499c9094bd29a43d",
    "6898bbd3ce81cc6a67d2dd6a0e117f1856f2e1b4ec79d927bd1e4650538edb8b",
    "75cb2defb5b6f08d15fde6e1819032e05b73678b5111bd59ba357280f5a3d12f",
    "760ab40e08a609e4d0d7df014b002bb6dc7c4cb282ad6108dbd30c7e0b305cfd",
    "5660b4afde8b30514a66a1d6735de759d72e9d925cb36988cb3c18afdf3102e2",
]
EXPECTED_CONSTANTS = "c71389d41ecc03172cdce6202763fe98aad662cbf548a03006b765d4f2a6f0ca"
EXPECTED_RANGES = "17f27245b916eb8a6f0aed137b8b707075af36a0d5a3d960c38de9f5d6ed4fa6"
EXPECTED_GRAPH = {
    "cost_steps.npy": "53d823d7fa780283bcb84a86de1b06987c2a46e4af35febc7a39daa884ff5cde",
    "observations.npy": "7a50c44c53a754425c1dc5ae0ff424d834a212e84ccc22b34daede0a26481bf6",
    "offsets.npy": "02c9f743e582b15d30e0e8095110493169e97be989a6034983a9c9b2fc682380",
    "phase.npy": "a4f77b846b3a93c77fa57313226b5a494a455515c47044ee5bb21105839766d5",
    "val_demo.npy": "3db3705bb53c651b4f0e6248cf3bee614b0b9758afd528fe49df75da233c809b",
    "raw_s.npy": "e5207f2385553ee0d3552137b0f24aa0f09f1e163823a8e3764b4c57b505cd67",
    "normalized.npy": "42b1f8f8bf13befa37eca59b83d70f19b1d97d73a17abf79546cc13395384b99",
    "neighbor_normalized.npy": "b4ba329afaa217c88167f6ea9c2fcd024f18bdc7f3227bce97ec699cd7f37ee0",
    "candidates/cand_C_self.npy": "9898f0e53b0ec9f4f8f3d79e78b6290babc84e8ddf1165909bfe71c02a5b5f6b",
    "candidates/cand_C_succ.npy": "1eaa0d953f3468d2d1927dcd8253d18980c807c2db147c339dd7c719674f169e",
    "candidates/cand_index.npy": "030dc9d24d4f4c71db1b4243cc040585143ecaae00d31c2585e014cc2f495c66",
    "candidates/cand_is_online.npy": "c57343101cfa65a2d82f7ee36900f5b0b0dddde8edba3405885374c479a79e86",
    "candidates/cand_onew.npy": "209bd269eee690566ed5b5945ae043261a770ebea115b35fbe39b8b06b1a256d",
    "candidates/cand_succ_index.npy": "608b9f006e3e62c482f607574761de2e96a9f2c63518ffcf5f348fb1b001b9e2",
}
EXTRA_GRAPH_FILES = (
    "graph_observations.npy", "actions.npy", "skill.npy", "goals.npy", "success.npy",
    "local_radii.npy", "node_rows.npy", "node_cost.npy", "component_edges_upper.npy",
    "radius_cap.npy",
)
LABEL_ARRAYS = ("states.npy", "indices.npy", "weights.npy", "goals.npy", "source_ids.npy")

STAGES = ["S0", "LR0", "E0"]
DEPENDS = {
    "S0": (),
    "LR0": ("S0",),
    "E0": ("S0",),
}
GPU_STAGES = {"LR0", "E0"}
for _round in range(1, 5):
    _prefix = [
        f"collect_{_round}", f"graph_{_round}", f"table_{_round}", f"label_{_round}",
        f"flow_train_{_round}", f"inverse_{_round}", f"E{_round}", f"compare_{_round}",
    ]
    STAGES.extend(_prefix)
    _prev = _round - 1
    DEPENDS[f"collect_{_round}"] = (("S0", "LR0") if _round == 1 else
                                     (f"flow_train_{_prev}", f"inverse_{_prev}"))
    DEPENDS[f"graph_{_round}"] = ((f"collect_{_round}",) if _round == 1 else
                                   (f"collect_{_round}", f"graph_{_prev}"))
    DEPENDS[f"table_{_round}"] = (f"graph_{_round}",)
    DEPENDS[f"label_{_round}"] = ((f"table_{_round}", "LR0") if _round == 1 else
                                   (f"table_{_round}",))
    DEPENDS[f"flow_train_{_round}"] = ((f"label_{_round}",) if _round == 1 else
                                        (f"label_{_round}", f"flow_train_{_prev}"))
    DEPENDS[f"inverse_{_round}"] = ((f"graph_{_round}",) if _round == 1 else
                                     (f"graph_{_round}", f"inverse_{_prev}"))
    DEPENDS[f"E{_round}"] = (f"flow_train_{_round}", f"inverse_{_round}")
    DEPENDS[f"compare_{_round}"] = (("label_1",) if _round == 1 else
                                     (f"label_{_prev}", f"label_{_round}"))
    GPU_STAGES.update({f"collect_{_round}", f"table_{_round}", f"label_{_round}",
                       f"flow_train_{_round}", f"inverse_{_round}", f"E{_round}"})
STAGES.append("report")
DEPENDS["report"] = ("S0",)
PROTECTED_MTIME_ROOTS = (TRG, TRF / "labels_short")

def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def input_paths():
    paths = {f"f1_flow_{step}": TRF / "flow_short" / f"ema_{step}.msgpack" for step in STEPS}
    paths["f1_training_state"] = TRF / "flow_short/training_state.msgpack"
    paths["f1_training_manifest"] = TRF / "gates/flow_short_training.json"
    paths["label_summary"] = TRF / "labels_short/summary.json"
    paths.update({f"label_{name.removesuffix('.npy')}": TRF / "labels_short" / name
                  for name in LABEL_ARRAYS})
    paths.update({f"inverse_seed_{i}": TR2 / f"inverse/seed_{i}.msgpack" for i in range(5)})
    paths["constants"] = TRK / "constants.json"
    paths["z_ranges"] = TRK / "gates/z_ranges.json"
    paths.update({f"graph_{name.removesuffix('.npy').replace('/', '_')}": TRG / name
                  for name in EXPECTED_GRAPH})
    paths.update({f"graph_extra_{name.removesuffix('.npy')}": TRG / name for name in EXTRA_GRAPH_FILES})
    paths["f1_eval_100000"] = TRF / "eval/F1_100000/episodes.jsonl"
    paths["reference_report"] = TRF_REPORT
    return paths


def dependency_paths(stage):
    if stage in ("S0", "report"):
        return {}
    if stage == "LR0":
        return {"constants": W_OUT / "constants.json",
                **{f"candidate_{name}": TRG / "candidates" / name
                   for name in ("cand_C_self.npy", "cand_C_succ.npy", "cand_index.npy",
                                "cand_is_online.npy", "cand_onew.npy", "cand_succ_index.npy")}}
    if stage == "E0":
        return {"flow": W_OUT / "flow/ema_100000.msgpack",
                **{f"inverse_{i}": W_OUT / f"inverse/seed_{i}.msgpack" for i in range(5)}}
    match = re.fullmatch(r"collect_([1-4])", stage)
    if match:
        r = int(match.group(1))
        prev_step = ROUND_STEPS[r - 1]
        prev_flow = (W_OUT / "flow" / f"ema_{prev_step}.msgpack" if r == 1 else
                     W_OUT / f"round_{r-1}/flow/ema_{prev_step}.msgpack")
        prev_inverse = W_OUT / "inverse" if r == 1 else W_OUT / f"round_{r-1}/inverse"
        return {"flow": prev_flow,
                **{f"inverse_{i}": prev_inverse / f"seed_{i}.msgpack" for i in range(5)}}
    match = re.fullmatch(r"graph_([1-4])", stage)
    if match:
        r = int(match.group(1))
        paths = {}
        for i in range(1, r + 1):
            collection = W_OUT / f"round_{i}/collection"
            paths[f"collection_{i}_episodes"] = collection / "episodes.jsonl"
            paths[f"collection_{i}_meta_post"] = collection / "meta_post.json"
        if r >= 2:
            paths[f"previous_node_cost"] = W_OUT / f"round_{r-1}/graph/node_cost.npy"
        return paths
    match = re.fullmatch(r"table_([1-4])", stage)
    if match:
        folder = W_OUT / f"round_{int(match.group(1))}/graph"
        return {"cost_steps": folder / "cost_steps.npy",
                "neighbor_normalized": folder / "neighbor_normalized.npy"}
    match = re.fullmatch(r"label_([1-4])", stage)
    if match:
        r = int(match.group(1))
        folder = W_OUT / f"round_{r}/graph/candidates"
        return {"constants": W_OUT / "constants.json",
                **{f"candidate_{name}": folder / name for name in
                   ("cand_C_self.npy", "cand_C_succ.npy", "cand_index.npy",
                    "cand_is_online.npy", "cand_onew.npy", "cand_succ_index.npy")}}
    match = re.fullmatch(r"flow_train_([1-4])", stage)
    if match:
        r = int(match.group(1))
        prev_flow = W_OUT / "flow" if r == 1 else W_OUT / f"round_{r-1}/flow"
        prev_step = ROUND_STEPS[r - 1]
        return {"labels_summary": W_OUT / f"round_{r}/labels/summary.json",
                "previous_training_state": prev_flow / "training_state.msgpack"}
    match = re.fullmatch(r"inverse_([1-4])", stage)
    if match:
        r = int(match.group(1))
        prev_inverse = W_OUT / "inverse" if r == 1 else W_OUT / f"round_{r-1}/inverse"
        graph = W_OUT / f"round_{r}/graph"
        return {"observations": graph / "observations.npy", "actions": graph / "actions.npy",
                **{f"previous_inverse_{i}": prev_inverse / f"seed_{i}.msgpack" for i in range(5)}}
    match = re.fullmatch(r"E([1-4])", stage)
    if match:
        r = int(match.group(1))
        return {"flow": W_OUT / f"round_{r}/flow/ema_{ROUND_STEPS[r]}.msgpack",
                **{f"inverse_{i}": W_OUT / f"round_{r}/inverse/seed_{i}.msgpack" for i in range(5)}}
    match = re.fullmatch(r"compare_([1-4])", stage)
    if match:
        r = int(match.group(1))
        before = W_OUT / "labels" if r == 1 else W_OUT / f"round_{r-1}/labels"
        after = W_OUT / f"round_{r}/labels"
        return {"before_summary": before / "summary.json", "after_summary": after / "summary.json"}
    raise ValueError(f"unknown stage {stage}")


def dependency_sha256(stage):
    return {key: (sha(path) if Path(path).is_file() else None)
            for key, path in sorted(dependency_paths(stage).items())}


def stage_output(stage):
    if stage == "S0":
        return str(W_OUT)
    if stage == "LR0":
        return str(W_OUT / "checks/label_round0")
    if stage == "E0" or re.fullmatch(r"E[1-4]", stage):
        return str(W_OUT / "eval" / stage)
    for prefix, suffix in (("collect_", "collection"), ("graph_", "graph"), ("table_", "graph/candidates"),
                           ("label_", "labels"), ("flow_train_", "flow"), ("inverse_", "inverse")):
        if stage.startswith(prefix):
            return str(W_OUT / f"round_{int(stage.removeprefix(prefix))}" / suffix)
    if stage == "report":
        return str(REPORT)
    if stage.startswith("compare_"):
        return str(LOGS / f"{stage}.result.json")
    return "result.json"


def dry_run():
    print("stages:")
    for stage in STAGES:
        print(f"  {stage}: prerequisites={','.join(DEPENDS.get(stage, ())) or 'none'}; "
              f"output={stage_output(stage)}")
    print("inputs:")
    for key, path in sorted(input_paths().items()):
        print(f"  {'있음' if path.is_file() else '없음'} {key}: {path}")
    print("outputs:")
    print(f"  {W_OUT}")
    print(f"  {LOGS}")
    print(f"  {REPORT}")


def _assert_workspace():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as inverse_learning
    import v21gf_transport_online as online

    for name, module in (("v21gf_transport.OUT", transport), ("v21gf_transport_data.OUT", data),
                         ("v21gf_transport_online.OUT", online),
                         ("v21gf_transport_learning.OUT", inverse_learning)):
        if Path(module.OUT).resolve() != W_OUT.resolve():
            raise AssertionError(f"{name}={module.OUT} != {W_OUT}")
    data.GOAL_DIM = 16
    import v21gf_learning as learning
    learning.data = data
    return transport, data, online, inverse_learning, learning


def _copy_or_verify(source: Path, destination: Path):
    source, destination = Path(source), Path(destination)
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or sha(destination) != sha(source):
            raise RuntimeError(f"existing copied file differs: {destination}")
    else:
        shutil.copyfile(source, destination)
        if sha(source) != sha(destination):
            raise RuntimeError(f"copy sha256 differs: {source} -> {destination}")
    return sha(destination)


def _link_or_verify(source: Path, destination: Path):
    source, destination = Path(source).resolve(), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() != source:
            raise RuntimeError(f"existing symlink target differs: {destination} -> {destination.resolve()}")
    elif destination.exists():
        raise RuntimeError(f"refusing to replace non-symlink path: {destination}")
    else:
        destination.symlink_to(os.path.relpath(source, destination.parent), target_is_directory=True)
    return {"path": str(destination), "target": str(destination.resolve())}


def _mtime_manifest(roots):
    result = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                stat = path.stat()
                result[str(path.resolve())] = {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size}
    return result


def input_gate():
    missing, mismatches, files = [], {}, {}
    paths = input_paths()
    expected = {f"f1_flow_{step}": digest for step, digest in EXPECTED_F1_FLOW.items()}
    expected.update({f"label_{name.removesuffix('.npy')}": digest
                     for name, digest in EXPECTED_LABELS.items()})
    expected.update({f"inverse_seed_{i}": digest for i, digest in enumerate(EXPECTED_INVERSE)})
    expected["constants"] = EXPECTED_CONSTANTS
    expected["z_ranges"] = EXPECTED_RANGES
    expected.update({f"graph_{name.removesuffix('.npy').replace('/', '_')}": digest
                     for name, digest in EXPECTED_GRAPH.items()})
    for key, path in sorted(paths.items()):
        if not path.is_file():
            missing.append({"key": key, "path": str(path)})
            continue
        digest = sha(path)
        files[key] = {"path": str(path), "resolved_path": str(path.resolve()), "sha256": digest}
        if key in expected and digest != expected[key]:
            mismatches[key] = {"path": str(path), "expected": expected[key], "actual": digest}

    training_manifest = read_json(paths["f1_training_manifest"]) if paths["f1_training_manifest"].is_file() else {}
    training_state_sha = training_manifest.get("training_state_sha256")
    if paths["f1_training_state"].is_file() and training_state_sha != files.get("f1_training_state", {}).get("sha256"):
        mismatches["training_state_sha256"] = {
            "expected": training_state_sha, "actual": files.get("f1_training_state", {}).get("sha256")}

    label_summary = read_json(paths["label_summary"]) if paths["label_summary"].is_file() else {}
    if label_summary.get("rows") != 587136:
        mismatches["label_rows"] = {"expected": 587136, "actual": label_summary.get("rows")}
    for name, expected_hash in EXPECTED_LABELS.items():
        summary_hash = label_summary.get("sha256", {}).get(name)
        actual_hash = files.get(f"label_{name.removesuffix('.npy')}", {}).get("sha256")
        if summary_hash != expected_hash or actual_hash != expected_hash or summary_hash != actual_hash:
            mismatches[f"label_summary_{name}"] = {
                "expected": expected_hash, "summary": summary_hash, "actual": actual_hash}

    constants = read_json(paths["constants"]) if paths["constants"].is_file() else {}
    if constants:
        if constants.get("perturb_scale") != PERTURB_EXPECTED:
            mismatches["perturb_scale"] = {"expected": PERTURB_EXPECTED,
                                           "actual": constants.get("perturb_scale")}
        actual_kappa = float(constants.get("kappa_T", float("nan")))
        if round(actual_kappa, 10) != round(KAPPA_EXPECTED, 10):
            mismatches["kappa_T"] = {"expected_10dp": round(KAPPA_EXPECTED, 10),
                                     "actual": actual_kappa}

    ranges = read_json(paths["z_ranges"]) if paths["z_ranges"].is_file() else {}
    if not {"old", "new"}.issubset(ranges):
        mismatches["z_ranges_keys"] = {"expected": ["old", "new"], "actual": sorted(ranges)}
    comparison = []
    comparison_path = paths["f1_eval_100000"]
    if comparison_path.is_file():
        rows = [json.loads(line) for line in comparison_path.read_text().splitlines() if line.strip()]
        seeds = [int(row["seed"]) for row in rows]
        comparison = {"episodes": len(rows), "seeds": len(seeds), "unique_seeds": len(set(seeds)),
                      "seed_range": [min(seeds), max(seeds)] if seeds else []}
        if len(rows) != 50 or set(seeds) != set(range(1000, 1050)) or len(set(seeds)) != 50:
            mismatches["f1_eval_100000_episodes"] = comparison

    W_OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    graph_dest, labels_dest = W_OUT / "graph", W_OUT / "labels"
    output_integrity = {
        "graph_source": str(TRG.resolve()),
        "graph_existing_target": str(graph_dest.resolve()) if graph_dest.exists() else None,
        "labels_source": str((TRF / "labels_short").resolve()),
        "labels_existing_target": str(labels_dest.resolve()) if labels_dest.exists() else None,
        "constants_source_sha256": files.get("constants", {}).get("sha256"),
        "constants_existing_sha256": sha(W_OUT / "constants.json") if (W_OUT / "constants.json").is_file() else None,
        "z_ranges_source_sha256": files.get("z_ranges", {}).get("sha256"),
        "z_ranges_existing_sha256": sha(W_OUT / "gates/z_ranges.json")
        if (W_OUT / "gates/z_ranges.json").is_file() else None,
    }
    for dest, source, key in ((graph_dest, TRG, "output_graph_link"),
                              (labels_dest, TRF / "labels_short", "output_labels_link")):
        if dest.is_symlink() and dest.resolve() != source.resolve():
            mismatches[key] = output_integrity
        elif dest.exists() and not dest.is_symlink():
            mismatches[key] = output_integrity
    for dest, source, key in ((W_OUT / "constants.json", paths["constants"], "output_constants"),
                              (W_OUT / "gates/z_ranges.json", paths["z_ranges"], "output_z_ranges")):
        if dest.exists() and (not dest.is_file() or sha(dest) != sha(source)):
            mismatches[key] = output_integrity
    for step in STEPS:
        dest, source = W_OUT / f"flow/ema_{step}.msgpack", TRF / f"flow_short/ema_{step}.msgpack"
        if dest.exists() and sha(dest) != sha(source):
            mismatches[f"output_flow_{step}"] = {"source": sha(source), "existing": sha(dest)}
    training_dest = W_OUT / "flow/training_state.msgpack"
    if training_dest.exists() and sha(training_dest) != sha(paths["f1_training_state"]):
        mismatches["output_training_state"] = {
            "source": sha(paths["f1_training_state"]), "existing": sha(training_dest)}
    for seed in range(5):
        dest, source = W_OUT / f"inverse/seed_{seed}.msgpack", TR2 / f"inverse/seed_{seed}.msgpack"
        if dest.exists() and sha(dest) != sha(source):
            mismatches[f"output_inverse_{seed}"] = {"source": sha(source), "existing": sha(dest)}

    git_branch = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
    git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    result = {"stage": "S0", "branch": git_branch, "head": git_head,
              "required_ancestor": "45e63bb2dc8ac5d4b7463ceca6ec588be31dc103",
              "inputs": files, "missing": missing, "mismatches": mismatches,
              "f1_training_state_expected_sha256": training_state_sha,
              "label_rows": label_summary.get("rows"), "f1_eval_100000": comparison,
              "constants": {"perturb_scale": constants.get("perturb_scale"),
                            "kappa_T": constants.get("kappa_T")},
              "z_ranges_keys": sorted(ranges), "output_integrity_before_setup": output_integrity,
              "passed": not missing and not mismatches}
    if git_branch != "v2.1oc":
        result["passed"] = False
        result["mismatches"]["branch"] = {"expected": "v2.1oc", "actual": git_branch}
    try:
        subprocess.check_call(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                               "45e63bb2dc8ac5d4b7463ceca6ec588be31dc103", "HEAD"])
    except subprocess.CalledProcessError:
        result["passed"] = False
        result["mismatches"]["ancestor"] = "45e63bb2dc8ac5d4b7463ceca6ec588be31dc103"
    write_json(LOGS / "S0_gate.json", result)
    if not result["passed"]:
        raise RuntimeError(f"S0 input gate failed: missing={missing}, mismatches={result['mismatches']}")

    _link_or_verify(TRG, graph_dest)
    _link_or_verify(TRF / "labels_short", labels_dest)
    constants_sha = _copy_or_verify(paths["constants"], W_OUT / "constants.json")
    z_ranges_sha = _copy_or_verify(paths["z_ranges"], W_OUT / "gates/z_ranges.json")
    copied = {"constants.json": constants_sha, "gates/z_ranges.json": z_ranges_sha,
              "flow": {}, "inverse": {}}
    for step in STEPS:
        copied["flow"][str(step)] = _copy_or_verify(
            TRF / f"flow_short/ema_{step}.msgpack", W_OUT / f"flow/ema_{step}.msgpack")
    copied["flow"]["training_state"] = _copy_or_verify(
        TRF / "flow_short/training_state.msgpack", W_OUT / "flow/training_state.msgpack")
    for seed in range(5):
        copied["inverse"][str(seed)] = _copy_or_verify(
            TR2 / f"inverse/seed_{seed}.msgpack", W_OUT / f"inverse/seed_{seed}.msgpack")
    mtime_start = _mtime_manifest(PROTECTED_MTIME_ROOTS)
    write_json(LOGS / "source_hashes_start.json", {
        "files": files, "protected_mtime": mtime_start, "copied_sha256": copied,
        "input_paths": {key: str(path) for key, path in paths.items()},
    })
    result["output_setup"] = {
        "graph": str(graph_dest.resolve()), "labels": str(labels_dest.resolve()),
        "constants_sha256": constants_sha, "z_ranges_sha256": z_ranges_sha, "copies": copied,
    }
    write_json(LOGS / "S0_gate.json", result)
    return result


def weighted_quantiles(values, weights, quantiles=(10, 50, 90)):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(keep):
        return [None] * len(quantiles)
    values, weights = values[keep], weights[keep]
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights, dtype=np.float64)
    targets = np.asarray(quantiles, dtype=np.float64) / 100.0 * cumulative[-1]
    indices = np.minimum(np.searchsorted(cumulative, targets, side="left"), len(values) - 1)
    return values[indices].tolist()


def relabel_short_round(round_id, dest=None):
    import v21gf_learning as learning
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, goal, raw_state

    transport, data, _, _, learning = _assert_workspace()
    if int(round_id) == 0 and dest is None:
        raise ValueError("round 0 labels may only be written to an explicit reproduction directory")
    folder = data.graph_dir(int(round_id))
    destination = Path(dest) if dest is not None else W_OUT / f"round_{int(round_id)}/labels"
    destination.mkdir(parents=True, exist_ok=True)
    constants = read_json(W_OUT / "constants.json")
    kappa = float(constants["kappa_T"])
    perturb_scale = float(constants["perturb_scale"])
    if round(kappa, 10) != round(KAPPA_EXPECTED, 10) or perturb_scale != PERTURB_EXPECTED:
        raise ValueError(f"unexpected label constants: kappa={kappa}, perturb_scale={perturb_scale}")
    observations, raw_s, normalized, phases = [
        data.array(folder, key) for key in ("observations", "raw_s", "normalized", "phase")]
    offsets = data.array(folder, "offsets")
    n = len(observations)
    n0 = len(data.array(data.graph_dir(0), "observations"))
    table = transport.table_for(int(round_id))
    capacity = 3 * n
    arrays = {
        "states": data.allocate(destination, "states", (capacity, data.STATE_DIM)),
        "indices": data.allocate(destination, "indices", (capacity, 16), "int32"),
        "weights": data.allocate(destination, "weights", (capacity, 16)),
        "goals": data.allocate(destination, "goals", (capacity, 16, data.GOAL_DIM)),
        "source_ids": data.allocate(destination, "source_ids", (capacity, 2), "int32"),
    }
    mu_p = np.asarray(constants["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(constants["sigma_p_dim"], dtype=np.float64)
    z_ranges = read_json(W_OUT / "gates/z_ranges.json")["old"]
    z_low = np.asarray(z_ranges["low"], dtype=np.float64)
    z_high = np.asarray(z_ranges["high"], dtype=np.float64)
    mu_z = np.asarray(constants["mu_z"], dtype=np.float64)
    sigma_z = np.asarray(constants["sigma_z"], dtype=np.float64)
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    rngs[2].normal(0.0, perturb_scale, size=(n0, 39))
    written, counts = 0, []
    fallback_counts, fallback_denoms = [], []
    k_after, k_before = [([], []) for _ in range(3)], [([], []) for _ in range(3)]
    weight_origin_mass = np.zeros(4, dtype=np.float64)
    weight_origin_queries = 0
    outside_after = [{"outside": 0, "total": 0} for _ in range(3)]
    outside_before = [{"outside": 0, "total": 0} for _ in range(3)]
    goal_path_max = 0.0

    for variant, rng in enumerate(rngs):
        previous_written = written
        none_total = valid_total = 0
        for lo in range(0, n, 4096):
            hi = min(lo + 4096, n)
            source = np.asarray(observations[lo:hi]).copy()
            if rng is None:
                raw = np.asarray(raw_s[lo:hi, :85])
                state = np.asarray(normalized[lo:hi])
            else:
                p = (source[:, :39] - mu_p) / sigma_p
                p += rng.normal(0.0, perturb_scale, size=p.shape)
                source[:, :39] = p * sigma_p + mu_p
                raw = raw_state(TRANSPORT, source).astype(np.float32)
                state = data.normalize(
                    np.column_stack((raw, raw_s[lo:hi, 85:])), constants, "s")
            query = data.normalize(raw, constants, "T")
            candidates = query_candidates(query, table, constants["tau_T"], kappa)
            keep = candidates.E_size > 0
            if not np.any(keep):
                continue
            valid = candidates.in_E[keep]
            distance = np.asarray(candidates.dist16[keep], dtype=np.float64)
            d_step = kappa * distance
            short = valid & (d_step <= D_LAB)
            none = ~short.any(axis=1)
            if np.any(none & ~valid[:, 0]):
                raise AssertionError("nearest candidate is not in E for a nonempty E row")
            none_total += int(none.sum())
            valid_total += len(none)
            short[none, 0] = True

            energy_before = np.asarray(candidates.energy16[keep], dtype=np.float64)
            mass_before = np.exp(-(energy_before - np.min(energy_before, axis=1, keepdims=True)))
            mass_before[~valid] = 0.0
            mass_before /= mass_before.sum(axis=1, keepdims=True)
            energy = np.where(short, energy_before, np.inf)
            mass = np.exp(-(energy - np.min(energy, axis=1, keepdims=True)))
            mass[~short] = 0.0
            mass /= mass.sum(axis=1, keepdims=True)
            for target, values, weights in ((k_before[variant], 5.0 + d_step, mass_before),
                                            (k_after[variant], 5.0 + d_step, mass)):
                target[0].append(np.asarray(values, dtype=np.float64).reshape(-1))
                target[1].append(np.asarray(weights, dtype=np.float64).reshape(-1))

            positions = candidates.idx16[keep]
            candidate_rows = table.cand_index[positions]
            successor_rows = table.cand_succ_index[positions]
            valid_flat = valid.reshape(-1)
            source_u, source_v = np.nonzero(valid)
            source_u = source_u.astype(np.int64)
            target_rows = successor_rows[source_u, source_v]
            source_phase = phases[lo:hi][keep][source_u]
            z_raw = goal(TRANSPORT, source[keep][source_u], observations[target_rows],
                         source_phase, reference_distance=0.10)[0]
            z_all = data.normalize(z_raw, constants, "z")
            if len(z_all):
                goal_path_max = max(goal_path_max, learning.roundtrip(z_all, mu_z, sigma_z))
            outside_all = np.any((z_all < z_low) | (z_all > z_high), axis=1)
            before_weights = mass_before.reshape(-1)[valid_flat]
            before_selected = before_weights > 0.01
            outside_before[variant]["outside"] += int(outside_all[before_selected].sum())
            outside_before[variant]["total"] += int(before_selected.sum())
            flat_valid_positions = np.flatnonzero(valid_flat)
            short_flat = short.reshape(-1)
            z_short = np.zeros((int(keep.sum()) * 16, data.GOAL_DIM), dtype=np.float32)
            z_short[flat_valid_positions] = z_all
            z_block = z_short.reshape(int(keep.sum()), 16, data.GOAL_DIM)
            after_weights = mass.reshape(-1)[short_flat]
            z_after = z_short[short_flat]
            after_selected = after_weights > 0.01
            outside_short = np.any((z_after < z_low) | (z_after > z_high), axis=1)
            outside_after[variant]["outside"] += int(outside_short[after_selected].sum())
            outside_after[variant]["total"] += int(after_selected.sum())

            if variant == 0:
                query_rows = np.arange(lo, hi, dtype=np.int64)[keep]
                query_offline = query_rows < OFFLINE_ROWS
                if np.any(query_offline):
                    query_rows = query_rows[query_offline]
                    query_demo = np.searchsorted(offsets, query_rows, side="right") - 1
                    row_subset = candidate_rows[query_offline]
                    short_subset = short[query_offline]
                    mass_subset = mass[query_offline]
                    candidate_demo = np.searchsorted(
                        offsets, np.maximum(row_subset, 0), side="right") - 1
                    is_self = row_subset == query_rows[:, None]
                    is_online = row_subset >= OFFLINE_ROWS
                    is_valid_row = row_subset >= 0
                    same_demo_other = ((candidate_demo == query_demo[:, None]) & ~is_self &
                                       ~is_online & is_valid_row)
                    other_demo = ((candidate_demo != query_demo[:, None]) & ~is_online &
                                  is_valid_row)
                    weight_origin_mass += np.asarray([
                        np.sum(np.where(is_self & short_subset, mass_subset, 0.0)),
                        np.sum(np.where(same_demo_other & short_subset, mass_subset, 0.0)),
                        np.sum(np.where(other_demo & short_subset, mass_subset, 0.0)),
                        np.sum(np.where(is_online & short_subset, mass_subset, 0.0)),
                    ], dtype=np.float64)
                    weight_origin_queries += len(query_rows)

            count = int(keep.sum())
            end = written + count
            arrays["states"][written:end] = state[keep]
            arrays["indices"][written:end] = np.where(short, candidate_rows, -1).astype(np.int32)
            arrays["weights"][written:end] = mass
            arrays["goals"][written:end] = z_block
            arrays["source_ids"][written:end, 0] = variant
            arrays["source_ids"][written:end, 1] = np.arange(lo, hi, dtype=np.int32)[keep]
            written = end
        counts.append(written - previous_written)
        fallback_counts.append(none_total)
        fallback_denoms.append(valid_total)
        print(f"relabel_short_round round={round_id} pass={variant} rows={counts[-1]} "
              f"nearest_only={none_total}/{valid_total}", flush=True)

    array_hashes = {}
    for name, array in arrays.items():
        array.flush()
        array_hashes[f"{name}.npy"] = sha(destination / f"{name}.npy")
    del arrays
    after_quantiles = {
        str(i): weighted_quantiles(np.concatenate(k_after[i][0]), np.concatenate(k_after[i][1]))
        for i in range(3)}
    before_quantiles = {
        str(i): weighted_quantiles(np.concatenate(k_before[i][0]), np.concatenate(k_before[i][1]))
        for i in range(3)}
    result = {
        "rows": int(written), "counts": counts, "D_LAB": D_LAB, "KAPPA": kappa,
        "perturb_scale": perturb_scale, "N0": int(n0), "OFFLINE_ROWS": int(OFFLINE_ROWS),
        "round": int(round_id), "goal_path_max": float(goal_path_max),
        "fallback_nearest_only_fraction": [
            n / d if d else None for n, d in zip(fallback_counts, fallback_denoms)],
        "fallback_nearest_only_rows": fallback_counts,
        "fallback_denominator_rows": fallback_denoms,
        "label_k_hat": after_quantiles, "label_k_hat_before": before_quantiles,
        "z_outside_old_range": {
            "after": [x["outside"] / x["total"] if x["total"] else None for x in outside_after],
            "before": [x["outside"] / x["total"] if x["total"] else None for x in outside_before],
            "after_candidates": [x["total"] for x in outside_after],
            "before_candidates": [x["total"] for x in outside_before],
        },
        "weight_origin": {
            "groups": ["self row", "same demo other row", "other demo", "online candidate"],
            "query_count": int(weight_origin_queries),
            "mean_mass": (weight_origin_mass / weight_origin_queries).tolist()
            if weight_origin_queries else None,
        },
        "online_row_count": int(n - n0), "sha256": array_hashes,
    }
    write_json(destination / "summary.json", result)
    return result


def _gpu_devices():
    try:
        import jax
        return [str(device) for device in jax.devices()]
    except Exception:
        return []


def _eval_round(round_id):
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as inverse_learning
    import v21gf_transport_online as online
    import v21gf_horizon as horizon
    import v21oc_oracle_continuous_adv as oracle

    transport, data, online, inverse_learning, learning = _assert_workspace()
    workers = max(1, int(os.environ.get("V21GF_WORKERS", "1")))
    transport.WORKERS = online.WORKERS = workers
    step = ROUND_STEPS[int(round_id)]
    flow_path = (W_OUT / "flow" / f"ema_{step}.msgpack" if round_id == 0 else
                 W_OUT / f"round_{round_id}/flow/ema_{step}.msgpack")
    flow_hash = sha(flow_path)
    if round_id == 0:
        expected_flow = EXPECTED_F1_FLOW[100000]
        expected_inverse = {str(i): EXPECTED_INVERSE[i] for i in range(5)}
    else:
        prior_flow = read_json(LOGS / f"flow_train_{round_id}.result.json").get("result", {})
        expected_flow = prior_flow.get("checkpoints", {}).get(str(step))
        prior_inverse = read_json(LOGS / f"inverse_{round_id}.result.json").get("result", {})
        expected_inverse = {str(model["seed"]): model.get("sha256")
                            for model in prior_inverse.get("models", [])}
    failed_checks = []
    if flow_hash != expected_flow:
        failed_checks.append("flow_sha256")

    inverse_dir = W_OUT / "inverse" if round_id == 0 else W_OUT / f"round_{round_id}/inverse"
    inverse_hashes = {str(i): sha(inverse_dir / f"seed_{i}.msgpack") for i in range(5)}
    if inverse_hashes != expected_inverse:
        failed_checks.append("inverse_sha256")

    predict_raw = inverse_learning.inverse_predictor(round_id, clip=False)
    predict_clip = inverse_learning.inverse_predictor(round_id, clip=True)
    probe = np.zeros((1, 135), dtype=np.float32)
    clip_probe = float(np.max(np.abs(np.clip(predict_raw(probe), -1.0, 1.0) - predict_clip(probe))))
    if clip_probe > 1e-6:
        failed_checks.append("inverse_clip_path")

    flow_base = learning.flow_predictor(round_id, step, 1)
    ranges = read_json(W_OUT / "gates/z_ranges.json")
    diagnostics, previous_z, latest = {}, {}, {"key": None}

    def flow_predictor(state, seed, decision):
        output = flow_base(state, seed, decision)
        zbar = np.asarray(output, dtype=np.float64).reshape(-1, 16)[0]
        key = (int(seed), int(decision))
        latest["key"] = key
        low = np.asarray(ranges["old"]["low"], dtype=np.float64)
        high = np.asarray(ranges["old"]["high"], dtype=np.float64)
        outside = (zbar < low) | (zbar > high)
        prior = previous_z.get(int(seed))
        delta = ([None, None] if prior is None else [
            float(np.linalg.norm(zbar[:8] - prior[:8])),
            float(np.linalg.norm(zbar[8:] - prior[8:])),
        ])
        previous_z[int(seed)] = zbar.copy()
        diagnostics[key] = {
            "zbar_outside_old": bool(np.any(outside)),
            "zbar_outside_old_by_arm": [bool(np.any(outside[:8])), bool(np.any(outside[8:]))],
            "zbar_delta_norm_by_arm": delta,
        }
        return output

    def inverse_predictor(inputs):
        raw = np.asarray(predict_raw(inputs), dtype=np.float64)
        key = latest["key"]
        if key is None or key not in diagnostics:
            raise RuntimeError(f"inverse prediction without flow diagnostic key: {key}")
        shaped = raw.reshape(-1, 5, 14)
        diagnostics[key]["g_theta_clip_saturation_by_arm"] = [
            float(np.mean(np.abs(shaped[..., :7]) > 1.0)),
            float(np.mean(np.abs(shaped[..., 7:]) > 1.0)),
        ]
        return np.clip(raw, -1.0, 1.0)

    output_dir = W_OUT / "eval" / f"E{round_id}"
    episodes_path = output_dir / "episodes.jsonl"
    original_append = oracle._jsonl_append

    def append_with_diagnostics(path, payload):
        if Path(path) == episodes_path:
            for decision in payload.get("decisions", []):
                key = (int(payload["seed"]), int(decision["decision"]))
                if key not in diagnostics:
                    raise RuntimeError(f"missing decision diagnostics for {key}")
                decision.update(diagnostics.pop(key))
                decision["gripper_sign_changed_by_arm"] = decision.get(
                    "previous_decision_gripper_sign_changed_by_arm", [None, None])
        return original_append(path, payload)

    oracle._jsonl_append = append_with_diagnostics
    try:
        result = online.eval_policy(
            int(round_id), "flow", step, output_dir=output_dir,
            inverse_predictor_override=inverse_predictor,
            flow_predictor_override=flow_predictor,
            inverse_z_ranges=ranges,
            inverse_input_builder=horizon._legacy_input_builder,
            flow_output_parser=None,
        )
    finally:
        oracle._jsonl_append = original_append

    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]
    seeds = [int(episode["seed"]) for episode in episodes]
    if len(episodes) != 50:
        failed_checks.append("episode_count")
    if set(seeds) != set(range(1000, 1050)) or len(set(seeds)) != 50:
        failed_checks.append("seed_set")
    required = ("zbar_outside_old", "zbar_outside_old_by_arm", "g_theta_clip_saturation_by_arm",
                "gripper_sign_changed_by_arm", "zbar_delta_norm_by_arm")
    missing = [[int(ep["seed"]), i] for ep in episodes for i, decision in enumerate(ep["decisions"])
               if any(key not in decision for key in required)]
    if missing:
        failed_checks.append("decision_diagnostics")
    result.update({"stage": f"E{round_id}", "checkpoint_step": step,
                   "flow_sha256": flow_hash, "flow_expected_sha256": expected_flow,
                   "inverse_sha256": inverse_hashes, "inverse_expected_sha256": expected_inverse,
                   "inverse_clip_probe_max_abs_difference": clip_probe,
                   "failed_checks": failed_checks, "devices": _gpu_devices(),
                   "output_dir": str(output_dir)})
    if round_id == 0:
        reference_path = TRF / "eval/F1_100000/episodes.jsonl"
        reference = {int(row["seed"]): row for row in
                     (json.loads(line) for line in reference_path.read_text().splitlines() if line.strip())}
        current = {int(row["seed"]): row for row in episodes}
        common = sorted(set(reference) & set(current))
        disagreements = [seed for seed in common if
                         (bool(reference[seed]["success"]) != bool(current[seed]["success"]) or
                          int(reference[seed]["length"]) != int(current[seed]["length"]))]
        result["e0_vs_trf"] = {
            "matching_seed_count": len(common) - len(disagreements),
            "common_seed_count": len(common),
            "success_count_E0": sum(bool(current[s]["success"]) for s in common),
            "success_count_trf": sum(bool(reference[s]["success"]) for s in common),
            "disagreement_seeds": disagreements,
        }
    return result


def _stage_dispatch(stage):
    if stage == "S0":
        return input_gate()
    if stage == "LR0":
        result = relabel_short_round(0, dest=W_OUT / "checks/label_round0")
        if result["rows"] != 587136 or result["sha256"] != EXPECTED_LABELS:
            raise RuntimeError(f"round-0 label reproduction mismatch: {result}")
        result["reproduced"] = True
        return result
    if stage == "E0" or re.fullmatch(r"E[1-4]", stage):
        return _eval_round(0 if stage == "E0" else int(stage[1:]))
    match = re.fullmatch(r"collect_([1-4])", stage)
    if match:
        r = int(match.group(1))
        _, _, online, _, _ = _assert_workspace()
        result = online.collect_atomic(r)
        folder = W_OUT / f"round_{r}/collection"
        episodes = _read_episodes(folder / "episodes.jsonl")
        result["meta_post"] = read_json(folder / "meta_post.json")
        result["success_count"] = sum(bool(ep["success"]) for ep in episodes)
        result["env_step_sum"] = sum(int(ep["length"]) for ep in episodes)
        result["progress"] = {
            name: sum(len(ep.get("progress_first_frame", [])) > i and
                      ep["progress_first_frame"][i] is not None for ep in episodes)
            for i, name in enumerate(("lid", "lift", "deliver", "payload_bin", "trash_bin"))}
        return result
    match = re.fullmatch(r"graph_([1-4])", stage)
    if match:
        import v21gf_o_run as graph_run
        import v21gf_transport_data as data
        from v21gf_transport_graph import COMPONENT_SPEC
        from v21gf_task import TRANSPORT
        r = int(match.group(1))
        return graph_run.augment_graph(r, COMPONENT_SPEC,
                                       data.array(data.graph_dir(0), "radius_cap"),
                                       task_spec=TRANSPORT)
    match = re.fullmatch(r"table_([1-4])", stage)
    if match:
        transport, *_ = _assert_workspace()
        return transport.build_table(int(match.group(1)))
    match = re.fullmatch(r"label_([1-4])", stage)
    if match:
        return relabel_short_round(int(match.group(1)))
    match = re.fullmatch(r"flow_train_([1-4])", stage)
    if match:
        r = int(match.group(1))
        _, _, _, _, learning = _assert_workspace()
        source = W_OUT / ("flow" if r == 1 else f"round_{r-1}/flow") / "training_state.msgpack"
        source_hash = sha(source)
        output = learning.train_flow(r)
        checkpoint = W_OUT / f"round_{r}/flow/ema_{ROUND_STEPS[r]}.msgpack"
        return {**output, "checkpoint_step": ROUND_STEPS[r], "checkpoint_sha256": sha(checkpoint),
                "training_state_input_sha256": source_hash}
    match = re.fullmatch(r"inverse_([1-4])", stage)
    if match:
        _, _, _, inverse_learning, _ = _assert_workspace()
        return inverse_learning.train_inverse(int(match.group(1)))
    match = re.fullmatch(r"compare_([1-4])", stage)
    if match:
        _, _, _, inverse_learning, _ = _assert_workspace()
        return inverse_learning.compare(int(match.group(1)))
    if stage == "report":
        return {"report": str(REPORT), "generated": False}
    raise ValueError(f"unknown stage {stage}")


class _TreeMemoryWatch:
    def __init__(self, stage, memory_max):
        self.stage = stage
        self.memory_max = int(memory_max)
        self.threshold = int(self.memory_max * 0.8)
        self.peak_pss = self.peak_rss = 0
        self.stop = threading.Event()
        self.thread = None
        self.exceeded = False
        self.abort_path = LOGS / f"{stage}.memory_abort.json"

    def _sample(self):
        import psutil
        try:
            root = psutil.Process(os.getpid())
            processes = [root, *root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            processes = []
        pss = rss = 0
        for process in processes:
            try:
                mem = process.memory_full_info()
                pss += int(getattr(mem, "pss", mem.rss))
                rss += int(mem.rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        self.peak_pss, self.peak_rss = max(self.peak_pss, pss), max(self.peak_rss, rss)
        if pss > self.threshold and not self.exceeded:
            self.exceeded = True
            write_json(self.abort_path, {"stage": self.stage, "MemoryMax_bytes": self.memory_max,
                                         "threshold_bytes": self.threshold, "pss_bytes": pss,
                                         "rss_bytes": rss, "time_unix": time.time(),
                                         "action": "SIGUSR1"})
            os.kill(os.getpid(), signal.SIGUSR1)

    def start(self):
        if self.memory_max <= 0:
            return
        def sample_loop():
            while not self.stop.is_set():
                self._sample()
                self.stop.wait(1.0)
            self._sample()
        self.thread = threading.Thread(target=sample_loop, name="v21gf-tro-pss-watch", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
        return self.peak_pss, self.peak_rss, self.exceeded


def _artifact_hashes(stage):
    if stage in ("S0", "report"):
        return {}
    target = Path(stage_output(stage))
    if not target.exists() or target.is_symlink():
        return {}
    if target.is_file():
        return {str(target): sha(target)}
    return {str(path): sha(path) for path in sorted(target.rglob("*"))
            if path.is_file() and not path.is_symlink()}


def run_stage(stage):
    memory_max = int(os.environ.get("V21GF_TRO_MEMORY_MAX", "0"))
    workers = max(1, int(os.environ.get("V21GF_WORKERS", "1")))
    dependency = dependency_sha256(stage)
    gpu_requested = stage in GPU_STAGES
    watcher = _TreeMemoryWatch(stage, memory_max)
    signal.signal(signal.SIGUSR1, lambda _sig, _frame: (_ for _ in ()).throw(
        MemoryError(f"process-tree PSS exceeded {watcher.threshold} bytes")))
    watcher.start()
    started = time.perf_counter()
    payload, error, exit_code = {}, None, 0
    try:
        payload = _stage_dispatch(stage)
    except BaseException as exc:
        exit_code = 1
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        print(json.dumps({"stage": stage, "failed": error}, sort_keys=True), flush=True)
    wall = time.perf_counter() - started
    pss, rss, exceeded = watcher.close()
    if exceeded:
        exit_code = 1
        error = error or {"type": "MemoryLimitExceeded", "message": "process-tree PSS threshold exceeded"}
    failed_checks = payload.get("failed_checks", []) if isinstance(payload, dict) else []
    if error and stage == "S0":
        failed_checks = [*failed_checks, "input_gate"]
    throughput, throughput_unit = None, None
    if stage.startswith("collect_") or re.fullmatch(r"E[0-4]", stage):
        r = (int(stage.split("_")[-1]) if stage.startswith("collect_") else
             0 if stage == "E0" else int(stage[1:]))
        episode_path = (W_OUT / f"round_{r}/collection/episodes.jsonl" if stage.startswith("collect_") else
                        W_OUT / "eval" / stage / "episodes.jsonl")
        count = sum(bool(line.strip()) for line in episode_path.read_text().splitlines()) if episode_path.is_file() else 0
        throughput, throughput_unit = (count / wall if wall else None), "episodes"
    elif stage.startswith("flow_train_") or stage.startswith("inverse_"):
        count = int(payload.get("steps", 0)) if isinstance(payload, dict) else 0
        throughput, throughput_unit = (count / wall if wall else None), "steps"
    elif stage.startswith("label_") or stage == "LR0":
        count = int(payload.get("rows", 0)) if isinstance(payload, dict) else 0
        throughput, throughput_unit = (count / wall if wall else None), "rows"
    elif stage.startswith("graph_"):
        count = int(payload.get("nodes", 0)) if isinstance(payload, dict) else 0
        throughput, throughput_unit = (count / wall if wall else None), "nodes"
    devices = _gpu_devices() if gpu_requested else []
    nvidia_path, rc_path = LOGS / f"{stage}.nvidia-smi.txt", LOGS / f"{stage}.nvidia-smi.rc"
    try:
        nvidia_rc = int(rc_path.read_text().strip()) if rc_path.is_file() else None
    except ValueError:
        nvidia_rc = None
    result = {
        "stage": stage, "exit_code": int(exit_code), "status": "completed" if exit_code == 0 else "failed",
        "dependency_sha256": dependency, "MemoryMax": memory_max, "MemoryMax_bytes": memory_max,
        "W": workers, "wall_time_seconds": float(wall), "wall_seconds": float(wall),
        "throughput": throughput, "throughput_unit": throughput_unit,
        "max_process_tree_PSS_bytes": int(pss), "max_process_tree_RSS_bytes": int(rss),
        "GPU_requested": gpu_requested, "GPU_used": devices,
        "GPU": any("gpu" in device.lower() for device in devices),
        "nvidia_smi_path": str(nvidia_path) if gpu_requested else None,
        "nvidia_smi_exit_code": nvidia_rc, "failed_checks": failed_checks,
        "output_paths": [stage_output(stage)], "output_sha256": _artifact_hashes(stage),
    }
    if error:
        result["error"] = error
    if exceeded:
        result["memory_abort_record"] = str(watcher.abort_path)
    if isinstance(payload, dict):
        result["result"] = payload
    write_json(LOGS / f"{stage}.result.json", result)
    if stage == "report" and exit_code == 0:
        try:
            result["result"] = render_report()
            result["output_sha256"] = {str(REPORT): sha(REPORT)} if REPORT.is_file() else {}
            write_json(LOGS / f"{stage}.result.json", result)
        except BaseException as exc:
            result["exit_code"], result["status"] = 1, "failed"
            result["error"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
            write_json(LOGS / f"{stage}.result.json", result)
            return 1
    print(json.dumps({"stage": stage, "status": result["status"], "exit_code": exit_code,
                      "failed_checks": failed_checks, "wall_time_seconds": wall,
                      "MemoryMax": memory_max, "W": workers}, sort_keys=True), flush=True)
    return int(exit_code)


def _is_complete(stage):
    path = LOGS / f"{stage}.result.json"
    if stage == "report" or not path.is_file():
        return False
    result = read_json(path)
    return (result.get("exit_code") == 0 and result.get("status") == "completed" and
            result.get("dependency_sha256") == dependency_sha256(stage))


def _dependents(stage):
    found, frontier = set(), [stage]
    while frontier:
        parent = frontier.pop()
        for child, required in DEPENDS.items():
            if parent in required and child not in found:
                found.add(child)
                frontier.append(child)
    return sorted(found, key=lambda name: STAGES.index(name))


def prepare_stage(stage):
    if stage not in DEPENDS:
        raise ValueError(f"unknown stage {stage}")
    if _is_complete(stage):
        return {"action": "skip_complete", "stage": stage}
    if stage != "report":
        stamp = time.strftime("%Y%m%d%H%M%S")
        old_result = LOGS / f"{stage}.result.json"
        if old_result.exists():
            old_result.rename(LOGS / f"{stage}.result.stale.{stamp}.json")
        output = Path(stage_output(stage))
        if stage != "S0" and output.exists() and not output.is_symlink():
            output.rename(output.with_name(output.name + f".stale.{stamp}"))
        for dependent in _dependents(stage):
            result_path = LOGS / f"{dependent}.result.json"
            if result_path.exists():
                result_path.rename(LOGS / f"{dependent}.result.stale.{stamp}.json")
    return {"action": "run", "stage": stage, "dependency_sha256": dependency_sha256(stage)}


def prerequisite_failures(stage):
    failures = []
    for prerequisite in DEPENDS[stage]:
        path = LOGS / f"{prerequisite}.result.json"
        if not path.is_file():
            failures.append(prerequisite)
            continue
        if read_json(path).get("exit_code") != 0:
            failures.append(prerequisite)
    return failures


def record_skipped(stage):
    missing = prerequisite_failures(stage)
    write_json(LOGS / f"{stage}.result.json", {
        "stage": stage, "exit_code": 3, "status": "skipped_prerequisite", "missing": missing,
        "dependency_sha256": dependency_sha256(stage), "MemoryMax": 0, "MemoryMax_bytes": 0, "W": 0,
        "wall_time_seconds": 0.0, "wall_seconds": 0.0, "throughput": None,
        "throughput_unit": None, "max_process_tree_PSS_bytes": 0, "max_process_tree_RSS_bytes": 0,
        "GPU_requested": stage in GPU_STAGES, "GPU_used": [], "GPU": False,
        "failed_checks": ["skipped_prerequisite"], "output_paths": [stage_output(stage)],
    })
    return missing


def record_launch_failure(stage, exit_code, memory_max, workers, console_path):
    write_json(LOGS / f"{stage}.result.json", {
        "stage": stage, "exit_code": int(exit_code), "status": "failed",
        "dependency_sha256": dependency_sha256(stage), "MemoryMax": int(memory_max),
        "MemoryMax_bytes": int(memory_max), "W": int(workers), "wall_time_seconds": None,
        "wall_seconds": None, "throughput": None, "throughput_unit": None,
        "max_process_tree_PSS_bytes": None, "max_process_tree_RSS_bytes": None,
        "GPU_requested": stage in GPU_STAGES, "GPU_used": [], "GPU": None,
        "failed_checks": ["systemd_stage_launch"], "output_paths": [stage_output(stage)],
        "console_log": str(console_path), "error": {"exit_code": int(exit_code)},
    })


def _input_end_manifest():
    files, missing = {}, []
    for key, path in input_paths().items():
        if path.is_file():
            files[key] = {"path": str(path), "resolved_path": str(path.resolve()), "sha256": sha(path)}
        else:
            missing.append(key)
    return files, missing


def _pct(numerator, denominator):
    return None if not denominator else float(numerator) / float(denominator)


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.8g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=isinstance(value, dict))
    return str(value)


def _md_table(lines, headings, rows):
    lines.append("| " + " | ".join(map(str, headings)) + " |")
    lines.append("|" + "|".join("---" for _ in headings) + "|")
    for row in rows:
        lines.append("| " + " | ".join(_fmt(item).replace("|", "\\|") for item in row) + " |")


def _get_result(stage):
    path = LOGS / f"{stage}.result.json"
    return read_json(path) if path.is_file() else None


def _read_episodes(path):
    if not Path(path).is_file():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _decision_diagnostic_rows(stage):
    episodes = _read_episodes(W_OUT / "eval" / stage / "episodes.jsonl")
    rows = []
    frame_bins = (("all", 0, 10**12), ("0–199", 0, 200), ("200–399", 200, 400),
                  ("400–599", 400, 600), ("600+", 600, 10**12))
    for outcome in ("all", "success", "failure"):
        selected = episodes if outcome == "all" else [ep for ep in episodes
                   if bool(ep.get("success")) == (outcome == "success")]
        for label, low, high in frame_bins:
            decisions = [d for ep in selected for d in ep.get("decisions", [])
                         if low <= int(d.get("frame", 0)) < high]
            if not decisions:
                rows.append((stage, outcome, label, 0, None, None, None, None, None, None, None,
                             None, None))
                continue
            outside = [bool(d["zbar_outside_old"]) for d in decisions if "zbar_outside_old" in d]
            outside_arm = [[bool(d["zbar_outside_old_by_arm"][a]) for d in decisions
                            if "zbar_outside_old_by_arm" in d] for a in range(2)]
            saturation = [[float(d["g_theta_clip_saturation_by_arm"][a]) for d in decisions
                           if "g_theta_clip_saturation_by_arm" in d] for a in range(2)]
            sign = [[bool(d["gripper_sign_changed_by_arm"][a]) for d in decisions
                     if "gripper_sign_changed_by_arm" in d and d["gripper_sign_changed_by_arm"][a] is not None]
                    for a in range(2)]
            delta = [[float(d["zbar_delta_norm_by_arm"][a]) for d in decisions
                      if "zbar_delta_norm_by_arm" in d and d["zbar_delta_norm_by_arm"][a] is not None]
                     for a in range(2)]
            delta_q = [np.percentile(values, [50, 90]).tolist() if values else [None, None]
                       for values in delta]
            rows.append((stage, outcome, label, len(decisions), _pct(sum(outside), len(outside)),
                         _pct(sum(outside_arm[0]), len(outside_arm[0])),
                         _pct(sum(outside_arm[1]), len(outside_arm[1])),
                         float(np.mean(saturation[0])) if saturation[0] else None,
                         float(np.mean(saturation[1])) if saturation[1] else None,
                         _pct(sum(sign[0]), len(sign[0])), _pct(sum(sign[1]), len(sign[1])),
                         delta_q[0], delta_q[1]))
    return rows


def render_report():
    start_manifest_path = LOGS / "source_hashes_start.json"
    start_manifest = read_json(start_manifest_path) if start_manifest_path.is_file() else {}
    start_files = start_manifest.get("files", {})
    end_files, missing_end = _input_end_manifest()
    changes = {key: {"start": start_files.get(key, {}).get("sha256"),
                     "end": end_files.get(key, {}).get("sha256")}
               for key in sorted(set(start_files) | set(end_files))
               if start_files.get(key, {}).get("sha256") != end_files.get(key, {}).get("sha256")}
    write_json(LOGS / "source_hashes_end.json", {"files": end_files, "missing": missing_end})
    write_json(LOGS / "input_changes.json", {"changed": bool(changes), "entries": changes})
    mtime_start = start_manifest.get("protected_mtime", {})
    mtime_end = _mtime_manifest(PROTECTED_MTIME_ROOTS)
    mtime_changes = {path: {"start": mtime_start.get(path), "end": mtime_end.get(path)}
                     for path in sorted(set(mtime_start) | set(mtime_end))
                     if mtime_start.get(path) != mtime_end.get(path)}
    write_json(LOGS / "protected_mtime_end.json", {"changed": mtime_changes})
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
                                       "45e63bb2dc8ac5d4b7463ceca6ec588be31dc103..HEAD"],
                                      text=True).splitlines()
    smi_files = sorted(str(path.relative_to(LOGS)) for path in LOGS.glob("*.nvidia-smi.txt"))
    lines = ["# Graph Critic v2.1gf-tro — Transport MH 300 F1 flow offline → online", "",
             f"생성 시각: `{time.strftime('%Y-%m-%dT%H:%M:%S%z')}`", "", "## 1. 동기화와 입력 해시", ""]
    if changes or missing_end:
        lines.append("입력 변경됨")
    lines.extend((f"- branch `{branch}`; HEAD `{head}`; 기준 ancestor `45e63bb2dc8ac5d4b7463ceca6ec588be31dc103`.",
                  "- 절전 억제: `systemd-inhibit --what=sleep:idle --who=graphcritic --why=v2.1gf-tro --mode=block`.",
                  f"- 입력 변경 `{bool(changes)}`; 변경 항목 `{changes}`; 누락 `{missing_end}`; protected mtime 변경 `{mtime_changes}`.",
                  f"- nvidia-smi 파일 `{smi_files}`.", "", "| 입력 | 경로 | 시작 SHA256 | 보고 시 SHA256 |", "|---|---|---|---|"))
    for key in sorted(set(start_files) | set(end_files)):
        path = start_files.get(key, {}).get("path", end_files.get(key, {}).get("path", "—"))
        lines.append(f"| {key} | {path} | {start_files.get(key, {}).get('sha256', '—')} | "
                     f"{end_files.get(key, {}).get('sha256', '—')} |")

    lines.extend(("", "## 2. 라운드 결과", ""))
    round_rows = []
    accumulated_env_steps = 0
    for r in range(5):
        evaluation = _get_result(f"E{r}")
        eval_data = (evaluation or {}).get("result", {})
        if evaluation and evaluation.get("status") == "completed":
            eval_summary = f"{100*eval_data.get('success_rate', 0):.8g}% ({_fmt(eval_data.get('success_length_p50'))})"
        else:
            eval_summary = "미실행" if evaluation is None else evaluation.get("status")
        if r == 0:
            round_rows.append((0, "—", eval_summary, "—", "—", "—", "—", "—", "—", "—", "—"))
            continue
        collection = _get_result(f"collect_{r}")
        col_data = (collection or {}).get("result", {})
        graph = (_get_result(f"graph_{r}") or {}).get("result", {})
        label = (_get_result(f"label_{r}") or {}).get("result", {})
        compare = (_get_result(f"compare_{r}") or {}).get("result", {})
        col_summary = (f"{100*col_data.get('success_rate', 0):.8g}% ({col_data.get('success_count', '—')}/50)"
                       if collection and collection.get("status") == "completed" else "미실행")
        if collection and collection.get("status") == "completed":
            accumulated_env_steps += int(col_data.get("env_step_sum", 0))
        bridges = graph.get("bridges", {})
        round_rows.append((r, col_summary, eval_summary, accumulated_env_steps, graph.get("nodes"),
                           bridges.get("online_offline"), bridges.get("online_same_episode"),
                           bridges.get("online_cross_episode"), label.get("rows"),
                           compare.get("top_changed_fraction"), compare.get("mean_total_variation")))
    _md_table(lines, ("round", "수집 성공률", "flow 평가 성공률 (성공 길이 p50)", "누적 수집 env step", "노드 수",
                      "bridge 온-오프", "온-동일 에피소드", "온-다른 에피소드", "라벨 rows", "top 변경 비율", "평균 TV"),
              round_rows)
    lines.extend(("", "### 참조", "", "| 항목 | 값 |", "|---|---|",
                  "| v2.1gf-trf F1 25k / 50k / 75k / 100k | 12 (516.5) / 42 (505) / 36 (455) / 40 (449) |",
                  "| v2.1gf-tr2 기존 라벨 flow r0–r4 | 12 (396) / 16 (388.5) / 12 (411.5) / 10 (333) / 10 (473) |",
                  "| v2.1gf-tr2 수집 성공 수 r1–r4 | 6 / 14 / 12 / 16 |",
                  "| BC / GSR / 그래프 선택 N=32 | 43.6 (594.9) / 42.0 (463.2) / 40.0 (397.6) |"))

    lines.extend(("", "## 3. E0와 v2.1gf-trf F1_100000", ""))
    e0 = (_get_result("E0") or {}).get("result", {}).get("e0_vs_trf", {})
    _md_table(lines, ("일치 seed 수", "공통 seed 수", "E0 성공 수", "trf 성공 수", "불일치 seed"),
              [(e0.get("matching_seed_count"), e0.get("common_seed_count"),
                e0.get("success_count_E0"), e0.get("success_count_trf"), e0.get("disagreement_seeds"))])

    lines.extend(("", "## 4. 라벨 결과", ""))
    label_rows = []
    label_sources = [("LR0", W_OUT / "checks/label_round0/summary.json")] + [
        (f"round {r}", W_OUT / f"round_{r}/labels/summary.json") for r in range(1, 5)]
    for label_name, path in label_sources:
        value = read_json(path) if path.is_file() else {}
        for pass_id in range(3):
            label_rows.append((label_name, value.get("rows"), value.get("counts"),
                               value.get("online_row_count"), pass_id,
                               (value.get("fallback_nearest_only_fraction") or [None]*3)[pass_id],
                               (value.get("label_k_hat") or {}).get(str(pass_id)),
                               (value.get("label_k_hat_before") or {}).get(str(pass_id)),
                               (value.get("z_outside_old_range", {}).get("after") or [None]*3)[pass_id],
                               (value.get("z_outside_old_range", {}).get("before") or [None]*3)[pass_id],
                               value.get("weight_origin", {}).get("mean_mass")))
    _md_table(lines, ("라벨", "rows", "counts", "online rows", "pass", "fallback fraction",
                      "k_hat p10/p50/p90 후", "전", "z outside old 후", "전", "weight origin mean mass"),
              label_rows)
    lr0 = read_json(W_OUT / "checks/label_round0/summary.json") if (W_OUT / "checks/label_round0/summary.json").is_file() else {}
    _md_table(lines, ("array", "LR0 SHA256", "F1 SHA256", "일치"),
              [(name, lr0.get("sha256", {}).get(name), EXPECTED_LABELS.get(name),
                lr0.get("sha256", {}).get(name) == EXPECTED_LABELS.get(name)) for name in EXPECTED_LABELS])

    lines.extend(("", "## 5. Flow 학습", ""))
    flow_rows = []
    for r in range(1, 5):
        payload = (_get_result(f"flow_train_{r}") or {}).get("result", {})
        flow_rows.append((r, ROUND_STEPS[r], payload.get("checkpoint_sha256"), payload.get("seconds"),
                          payload.get("training_state_input_sha256"), payload.get("steps")))
    _md_table(lines, ("round", "checkpoint", "SHA256", "학습 초", "시작 training_state SHA256", "steps"), flow_rows)

    lines.extend(("", "## 6. gθ 학습", ""))
    inverse_rows, val_rows = [], []
    for r in range(1, 5):
        payload = (_get_result(f"inverse_{r}") or {}).get("result", {})
        for model in payload.get("models", []):
            inverse_rows.append((r, model.get("seed"), model.get("best_step"), model.get("val_mse"), model.get("sha256")))
        for arm, value in payload.get("val_error", {}).items():
            val_rows.append((r, arm, value))
    _md_table(lines, ("round", "seed", "best_step", "val_mse", "SHA256"), inverse_rows)
    _md_table(lines, ("round", "arm", "val_error"), val_rows)

    lines.extend(("", "## 7. 그래프 증강", ""))
    graph_rows = []
    for r in range(1, 5):
        payload = (_get_result(f"graph_{r}") or {}).get("result", {})
        graph_rows.append((r, payload.get("nodes"), payload.get("reachable_node_fraction"),
                           payload.get("online_radius_cap"), payload.get("bridges"),
                           payload.get("monotonic_violations")))
    _md_table(lines, ("round", "nodes", "reachable_node_fraction", "online_radius_cap", "bridges", "monotonic_violations"), graph_rows)

    lines.extend(("", "## 8. 결정 진단", ""))
    decision_rows = [row for r in range(5) for row in _decision_diagnostic_rows(f"E{r}")]
    _md_table(lines, ("stage", "outcome", "frame", "decisions", "z outside old", "arm0", "arm1",
                      "gθ saturation arm0", "arm1", "gripper sign change arm0", "arm1",
                      "‖Δz‖ p50/p90 arm0", "arm1"), decision_rows)

    lines.extend(("", "## 9. 진행 단계 도달 비율", ""))
    progress_rows, progress_names = [], ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    episode_sources = [(f"E{r}", W_OUT / "eval" / f"E{r}/episodes.jsonl") for r in range(5)] + [
        (f"collect_{r}", W_OUT / f"round_{r}/collection/episodes.jsonl") for r in range(1, 5)]
    for stage, path in episode_sources:
        episodes = _read_episodes(path)
        for outcome in ("success", "failure"):
            selected = [ep for ep in episodes if bool(ep.get("success")) == (outcome == "success")]
            reached = [sum(len(ep.get("progress_first_frame", [])) > i and
                           ep["progress_first_frame"][i] is not None for ep in selected)
                       for i in range(5)]
            progress_rows.append((stage, outcome, len(selected), *[_pct(value, len(selected)) for value in reached]))
    _md_table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 10. 확인 결과, 자원, 실패·건너뜀·stale", ""))
    resource_rows, check_rows = [], []
    for stage in STAGES:
        record = _get_result(stage)
        if record is None:
            resource_rows.append((stage, "미실행", None, None, None, None, None, None, None, None, None, None))
            continue
        resource_rows.append((stage, record.get("status"), record.get("exit_code"),
                              record.get("MemoryMax"), record.get("W"), record.get("wall_time_seconds"),
                              record.get("throughput"), record.get("throughput_unit"),
                              record.get("max_process_tree_PSS_bytes"),
                              record.get("max_process_tree_RSS_bytes"), record.get("GPU"),
                              record.get("nvidia_smi_exit_code")))
        if record.get("failed_checks"):
            check_rows.append((stage, record.get("failed_checks")))
    _md_table(lines, ("stage", "status", "exit", "MemoryMax", "W", "wall seconds", "throughput",
                      "unit", "max PSS bytes", "max RSS bytes", "GPU", "nvidia-smi rc"), resource_rows)
    lines.extend(("", "### failed_checks", ""))
    _md_table(lines, ("stage", "failed_checks"), check_rows)
    stale_outputs = sorted(str(path.relative_to(OUT)) for path in OUT.rglob("*.stale.*") if path.is_dir())
    stale_results = sorted(str(path.relative_to(LOGS)) for path in LOGS.glob("*.result.stale.*.json"))
    attempts = sorted(str(path.relative_to(LOGS)) for path in LOGS.glob("*.attempt.*"))
    retry_path = LOGS / "collection_retries.jsonl"
    retries = _read_episodes(retry_path)
    smi_rc = {path.stem: ((LOGS / f"{path.stem}.rc").read_text().strip()
                          if (LOGS / f"{path.stem}.rc").is_file() else None)
              for path in sorted(LOGS.glob("*.nvidia-smi.txt"))}
    lines.extend(("", f"- stale outputs `{stale_outputs}`; stale results `{stale_results}`; attempts `{attempts}`.",
                  f"- collection retries `{retries}`; nvidia-smi rc `{smi_rc}`.",
                  f"- protected mtime changed `{mtime_changes}`; input changed `{changes}`; missing `{missing_end}`."))
    fixes = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline", "--grep=^Fix v2.1gf-tro",
                                     "45e63bb2dc8ac5d4b7463ceca6ec588be31dc103..HEAD"], text=True).splitlines()
    runlog = LOGS / "run_all.console.log"
    reruns = re.findall(r"\[([^]]+)\] MemoryMax=", runlog.read_text(errors="replace")) if runlog.is_file() else []
    lines.extend(("", "## 11. R4 수정과 재실행", ""))
    if fixes:
        lines.append("- 수정 커밋: " + "; ".join(f"`{item}`" for item in fixes) + ".")
        lines.append("- 다시 실행한 단계: " + ", ".join(reruns) + ".")
    else:
        lines.append("없음.")
    lines.extend(("", "## 12. 산출물, 커밋, push 명령", "",
                  f"- 산출물 `{W_OUT}`; 보고서 `{REPORT}`.",
                  "- QC: 변경 없음; FQL: 변경 없음; DQC: 변경 없음.",
                  *[f"- `{item}`" for item in commits], "", "### push 명령", "", "```bash",
                  "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/v2.1oc..HEAD && git push -u origin v2.1oc",
                  "```"))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(REPORT), "sha256": sha(REPORT), "input_changed": bool(changes),
            "mtime_changed": bool(mtime_changes), "missing_inputs_at_report": missing_end,
            "stage_count": len(STAGES)}


def dry_run():
    print("stages:")
    for stage in STAGES:
        print(f"  {stage}: prerequisites={','.join(DEPENDS[stage]) or 'none'}; "
              f"inputs={','.join(str(path) for path in dependency_paths(stage).values()) or '—'}; "
              f"output={stage_output(stage)}")
    print("inputs:")
    for key, path in sorted(input_paths().items()):
        print(f"  {'있음' if path.is_file() else '없음'} {key}: {path}")


def _cli():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("stage", nargs="?")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage", dest="stage_option")
    parser.add_argument("--prepare")
    parser.add_argument("--prerequisites")
    parser.add_argument("--record-skipped")
    parser.add_argument("--record-launch-failure", nargs=5)
    parser.add_argument("-h", "--help", action="store_true")
    args = parser.parse_args()
    if args.help:
        print("usage: v21gf_tro.py STAGE | --dry-run | --stage NAME | --prepare NAME | --prerequisites NAME")
        return 0
    if args.dry_run:
        if args.stage or args.stage_option or args.prepare or args.prerequisites:
            print("usage: v21gf_tro.py --dry-run", file=sys.stderr)
            return 2
        dry_run()
        return 0
    if args.prepare:
        print(json.dumps(prepare_stage(args.prepare), ensure_ascii=False))
        return 0
    if args.prerequisites:
        print(json.dumps(prerequisite_failures(args.prerequisites), ensure_ascii=False))
        return 0
    if args.record_skipped:
        print(json.dumps({"missing": record_skipped(args.record_skipped)}, ensure_ascii=False))
        return 0
    if args.record_launch_failure:
        stage, exit_code, memory_max, workers, console = args.record_launch_failure
        record_launch_failure(stage, int(exit_code), int(memory_max), int(workers), console)
        return 0
    stage = args.stage_option or args.stage
    if not stage or stage not in DEPENDS:
        parser.print_usage(sys.stderr)
        return 2
    missing = prerequisite_failures(stage)
    if missing:
        record_skipped(stage)
        return 3
    prepared = prepare_stage(stage)
    if prepared["action"] == "skip_complete":
        print(json.dumps(prepared, ensure_ascii=False), flush=True)
        return 0
    return run_stage(stage)


if __name__ == "__main__":
    raise SystemExit(_cli())
