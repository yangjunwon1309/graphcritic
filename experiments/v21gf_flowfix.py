#!/usr/bin/env python3
"""v2.1gf-trf: short-distance flow labels and episode-fixed flow noise."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

import numpy as np

TRK = ROOT / "outputs/robomimic/v21gf_trk/transport_mh300"
TR2 = ROOT / "outputs/robomimic/transport_mh/v21gf_tr2/mh300"
TRH = ROOT / "outputs/robomimic/v21gf_trh/transport_mh300"
OUT = ROOT / "outputs/robomimic/v21gf_trf"
TASK_OUT = OUT / "transport_mh300"
GRAPH_SOURCE = (TRK / "graph").resolve()
CONSTANTS_SOURCE = TRK / "constants.json"
RANGES_SOURCE = TRK / "gates/z_ranges.json"
LABELS = TASK_OUT / "labels_short"
FLOW_SHORT = TASK_OUT / "flow_short"
LOGS = OUT / "logs"
REPORT = ROOT / "docs/reports/v2.1gf_trf_flow_stabilization.md"
D_LAB = 5.0
PERTURB_SCALE = 0.06353098020563494
KAPPA = 6.112545794746638
STEPS = (25000, 50000, 75000, 100000)
ROLLOUT_STAGES = ([f"F2_{s}" for s in STEPS] + [f"F1_{s}" for s in STEPS] +
                  [f"F12_{s}" for s in STEPS])
STAGES = ["S0", *[f"F2_{s}" for s in STEPS], "S1", "S2",
          *[f"F1_{s}" for s in STEPS], *[f"F12_{s}" for s in STEPS], "report"]
PREDECESSORS = {stage: ("S0",) for stage in [*[f"F2_{s}" for s in STEPS], "S1", "report"]}
PREDECESSORS["S2"] = ("S1",)
PREDECESSORS.update({stage: ("S2",) for stage in
                     [*[f"F1_{s}" for s in STEPS], *[f"F12_{s}" for s in STEPS]]})

EXPECTED_INVERSE = [
    "751400bfd84e8f3017e8d3c7372addcf37c4686658acee1d499c9094bd29a43d",
    "6898bbd3ce81cc6a67d2dd6a0e117f1856f2e1b4ec79d927bd1e4650538edb8b",
    "75cb2defb5b6f08d15fde6e1819032e05b73678b5111bd59ba357280f5a3d12f",
    "760ab40e08a609e4d0d7df014b002bb6dc7c4cb282ad6108dbd30c7e0b305cfd",
    "5660b4afde8b30514a66a1d6735de759d72e9d925cb36988cb3c18afdf3102e2",
]
EXPECTED_AF_FLOW = {
    25000: "5be4bb4f9f683af152cecb18b7e747d5fc30cba2f0a23f45bd9d2238a9a99762",
    50000: "cac2050f96563997f455a6e83aa611071bc00c2b3f60539504de54e4e6bdbb74",
    75000: "1c8579e90718a32f901ea517b8edaa1eeac1823870da8250262c47fc96ce77e9",
    100000: "d76b40d0e8549cdfdd53af4f39b2ba84249499fdbea1e04979d5079d5b5de292",
}
EXPECTED_GRAPH = {
    "cost_steps.npy": "53d823d7fa780283bcb84a86de1b06987c2a46e4af35febc7a39daa884ff5cde",
    "observations.npy": "7a50c44c53a754425c1dc5ae0ff424d834a212e84ccc22b34daede0a26481bf6",
    "offsets.npy": "02c9f743e582b15d30e0e8095110493169e97be989a6034983a9c9b2fc682380",
    "phase.npy": "a4f77b846b3a93c77fa57313226b5a494a455515c47044ee5bb21105839766d5",
    "val_demo.npy": "3db3705bb53c651b4f0e6248cf3bee614b0b9758afd528fe49df75da233c809b",
    "raw_s.npy": "e5207f2385553ee0d3552137b0f24aa0f09f1e163823a8e3764b4c57b505cd67",
    "normalized.npy": "42b1f8f8bf13befa37eca59b83d70f19b1d97d73a17abf79546cc13395384b99",
    "neighbor_normalized.npy": "b4ba329afaa217c88167f6ea9c2fcd024f18bdc7f3227bce97ec699cd7f37ee0",
}
EXPECTED_CANDIDATES = {
    "cand_C_self.npy": "9898f0e53b0ec9f4f8f3d79e78b6290babc84e8ddf1165909bfe71c02a5b5f6b",
    "cand_C_succ.npy": "1eaa0d953f3468d2d1927dcd8253d18980c807c2db147c339dd7c719674f169e",
    "cand_index.npy": "030dc9d24d4f4c71db1b4243cc040585143ecaae00d31c2585e014cc2f495c66",
    "cand_is_online.npy": "c57343101cfa65a2d82f7ee36900f5b0b0dddde8edba3405885374c479a79e86",
    "cand_onew.npy": "209bd269eee690566ed5b5945ae043261a770ebea115b35fbe39b8b06b1a256d",
    "cand_succ_index.npy": "608b9f006e3e62c482f607574761de2e96a9f2c63518ffcf5f348fb1b001b9e2",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def input_paths():
    paths = {f"inverse_seed_{i}": TR2 / f"inverse/seed_{i}.msgpack" for i in range(5)}
    paths.update({f"af_flow_{step}": TRK / f"flow/ema_{step}.msgpack" for step in STEPS})
    paths["constants"] = CONSTANTS_SOURCE
    paths.update({f"graph_{name.removesuffix('.npy')}": GRAPH_SOURCE / name
                  for name in EXPECTED_GRAPH})
    paths.update({f"candidate_{name.removesuffix('.npy')}": GRAPH_SOURCE / "candidates" / name
                  for name in EXPECTED_CANDIDATES})
    paths["z_ranges"] = RANGES_SOURCE
    paths.update({f"comparison_A_{step}": TRH / f"eval/A_{step}/episodes.jsonl" for step in STEPS})
    return paths


def dependency_paths(stage):
    if stage == "S0":
        return {}
    if stage == "S1":
        paths = {"constants": CONSTANTS_SOURCE}
        paths.update({f"candidate_{name.removesuffix('.npy')}": GRAPH_SOURCE / "candidates" / name
                      for name in EXPECTED_CANDIDATES})
        return paths
    if stage == "S2":
        return {"labels_short_summary": LABELS / "summary.json"}
    if stage.startswith(("F2_", "F1_", "F12_")):
        step = int(stage.split("_")[1])
        source = TRK / f"flow/ema_{step}.msgpack" if stage.startswith("F2_") else FLOW_SHORT / f"ema_{step}.msgpack"
        paths = {"flow": source}
        paths.update({f"inverse_seed_{i}": TR2 / f"inverse/seed_{i}.msgpack" for i in range(5)})
        return paths
    if stage == "report":
        return {}
    raise ValueError(f"unknown stage {stage}")


def dependency_sha256(stage):
    return {key: (sha(path) if path.is_file() else None)
            for key, path in sorted(dependency_paths(stage).items())}


def dry_run():
    print("stages:")
    for stage in STAGES:
        print(f"  {stage}: prerequisites={','.join(PREDECESSORS.get(stage, ())) or 'none'}; "
              f"output={stage_output(stage)}")
    print("inputs:")
    for key, path in sorted(input_paths().items()):
        print(f"  {'있음' if path.is_file() else '없음'} {key}: {path}")
    print("outputs:")
    for path in (LABELS, FLOW_SHORT, *(TASK_OUT / "eval" / s for s in ROLLOUT_STAGES),
                 TASK_OUT / "graph", TASK_OUT / "constants.json", LOGS, REPORT):
        print(f"  {path}")


def stage_output(stage):
    if stage == "S0":
        return str(TASK_OUT)
    if stage == "S1":
        return str(LABELS)
    if stage == "S2":
        return str(FLOW_SHORT)
    if stage in ROLLOUT_STAGES:
        return str(TASK_OUT / "eval" / stage)
    if stage == "report":
        return str(REPORT)
    return "unknown"


def _input_gate():
    missing, mismatches, files = [], {}, {}
    expected = {}
    expected.update({f"inverse_seed_{i}": digest for i, digest in enumerate(EXPECTED_INVERSE)})
    expected.update({f"af_flow_{step}": digest for step, digest in EXPECTED_AF_FLOW.items()})
    expected.update({f"graph_{name.removesuffix('.npy')}": digest
                     for name, digest in EXPECTED_GRAPH.items()})
    expected.update({f"candidate_{name.removesuffix('.npy')}": digest
                     for name, digest in EXPECTED_CANDIDATES.items()})
    for key, path in sorted(input_paths().items()):
        if not path.is_file():
            missing.append({"key": key, "path": str(path)})
            continue
        digest = sha(path)
        files[key] = {"path": str(path), "resolved_path": str(path.resolve()), "sha256": digest}
        if key in expected and digest != expected[key]:
            mismatches[key] = {"path": str(path), "expected": expected[key], "actual": digest}
    constants = read_json(CONSTANTS_SOURCE) if CONSTANTS_SOURCE.is_file() else {}
    if constants:
        if float(constants.get("perturb_scale", float("nan"))) != PERTURB_SCALE:
            mismatches["perturb_scale"] = {"expected": PERTURB_SCALE,
                                           "actual": constants.get("perturb_scale")}
        actual_kappa = float(constants.get("kappa_T", float("nan")))
        if round(actual_kappa, 10) != round(KAPPA, 10):
            mismatches["kappa_T"] = {"expected_10dp": round(KAPPA, 10), "actual": actual_kappa}
    ranges = read_json(RANGES_SOURCE) if RANGES_SOURCE.is_file() else {}
    if not {"old", "new"}.issubset(ranges):
        mismatches["z_ranges_keys"] = {"expected": ["old", "new"], "actual": sorted(ranges)}

    comparison_counts = {}
    for step in STEPS:
        key = f"comparison_A_{step}"
        path = input_paths()[key]
        if not path.is_file():
            continue
        try:
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            seeds = [int(row["seed"]) for row in records]
            comparison_counts[str(step)] = {"episodes": len(records), "seeds": len(seeds),
                                             "unique_seeds": len(set(seeds)),
                                             "seed_range": [min(seeds), max(seeds)] if seeds else []}
            if len(records) != 50 or set(seeds) != set(range(1000, 1050)) or len(set(seeds)) != 50:
                mismatches[f"comparison_A_{step}_episodes"] = comparison_counts[str(step)]
        except Exception as exc:
            mismatches[f"comparison_A_{step}_episodes"] = {"error": repr(exc)}

    graph_link = TASK_OUT / "graph"
    graph_target = str(GRAPH_SOURCE)
    constants_dest = TASK_OUT / "constants.json"
    output_integrity = {"graph_target": graph_target,
                        "graph_existing_target": str(graph_link.resolve()) if graph_link.exists() else None,
                        "constants_source_sha256": files.get("constants", {}).get("sha256"),
                        "constants_existing_sha256": sha(constants_dest) if constants_dest.is_file() else None}
    if graph_link.exists() and graph_link.resolve() != GRAPH_SOURCE:
        mismatches["output_graph_link"] = output_integrity
    if constants_dest.is_file() and sha(constants_dest) != files.get("constants", {}).get("sha256"):
        mismatches["output_constants"] = output_integrity

    result = {"stage": "S0", "branch": subprocess.check_output(
                  ["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip(),
              "head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              "corrected_ancestor": "cfa1e8839c484ca3f19593f25608cec60ef793be",
              "origin": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "origin/v2.1oc"], text=True).strip(),
              "inputs": files, "missing": missing, "mismatches": mismatches,
              "constants": {"perturb_scale": constants.get("perturb_scale"),
                            "kappa_T": constants.get("kappa_T")},
              "z_ranges_keys": sorted(ranges), "comparison_A_episode_counts": comparison_counts,
              "output_integrity_before_setup": output_integrity,
              "passed": not missing and not mismatches}
    write_json(LOGS / "S0_gate.json", result)
    write_json(LOGS / "source_hashes_start.json", {"files": files, "missing": missing,
                                                    "mismatches": mismatches})
    if not result["passed"]:
        raise RuntimeError(f"S0 input gate failed: missing={missing}, mismatches={mismatches}")

    TASK_OUT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    link = TASK_OUT / "graph"
    if link.is_symlink():
        if link.resolve() != GRAPH_SOURCE:
            raise RuntimeError(f"graph symlink target mismatch: {link.resolve()} != {GRAPH_SOURCE}")
    elif link.exists():
        if link.resolve() != GRAPH_SOURCE:
            raise RuntimeError(f"refusing to replace graph path {link}")
    else:
        link.symlink_to(os.path.relpath(GRAPH_SOURCE, TASK_OUT), target_is_directory=True)
    constants_dest.parent.mkdir(parents=True, exist_ok=True)
    if constants_dest.exists():
        if sha(constants_dest) != sha(CONSTANTS_SOURCE):
            raise RuntimeError(f"existing constants differ: {constants_dest}")
    else:
        import shutil
        shutil.copyfile(CONSTANTS_SOURCE, constants_dest)
    result["output_setup"] = {"graph_link": str(link), "graph_resolved": str(link.resolve()),
                              "constants": str(constants_dest), "constants_sha256": sha(constants_dest)}
    write_json(LOGS / "S0_gate.json", result)
    return result


def _weighted_quantiles(values, weights, quantiles=(10, 50, 90)):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return [None] * len(quantiles)
    values, weights = values[valid], weights[valid]
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights, dtype=np.float64)
    targets = np.asarray(quantiles, dtype=np.float64) / 100.0 * cumulative[-1]
    return values[np.minimum(np.searchsorted(cumulative, targets, side="left"), len(values)-1)].tolist()


def _append_stat(bucket, values, weights):
    bucket[0].append(np.asarray(values, dtype=np.float64).reshape(-1))
    bucket[1].append(np.asarray(weights, dtype=np.float64).reshape(-1))


def relabel_short():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, goal, raw_state

    OUT.mkdir(parents=True, exist_ok=True)
    transport.OUT = TASK_OUT
    data.OUT = TASK_OUT
    constants = read_json(TASK_OUT / "constants.json")
    kappa = float(constants["kappa_T"])
    perturb_scale = float(constants["perturb_scale"])
    if kappa != KAPPA or perturb_scale != PERTURB_SCALE:
        raise ValueError(f"unexpected short-label constants: kappa={kappa}, perturb_scale={perturb_scale}")
    graph = GRAPH_SOURCE
    observations = data.array(graph, "observations")
    raw_s = data.array(graph, "raw_s")
    normalized = data.array(graph, "normalized")
    phases = data.array(graph, "phase")
    offsets = data.array(graph, "offsets")
    table = transport.table_for(0)
    capacity = 3 * len(observations)
    arrays = {
        "states": data.allocate(LABELS, "states", (capacity, data.STATE_DIM)),
        "indices": data.allocate(LABELS, "indices", (capacity, 16), "int32"),
        "weights": data.allocate(LABELS, "weights", (capacity, 16)),
        "goals": data.allocate(LABELS, "goals", (capacity, 16, data.GOAL_DIM)),
        "source_ids": data.allocate(LABELS, "source_ids", (capacity, 2), "int32"),
    }
    mu_p = np.asarray(constants["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(constants["sigma_p_dim"], dtype=np.float64)
    z_ranges = read_json(RANGES_SOURCE)["old"]
    z_low, z_high = np.asarray(z_ranges["low"], dtype=np.float64), np.asarray(z_ranges["high"], dtype=np.float64)
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    rngs[2].normal(0., perturb_scale, size=(len(observations), 39))
    written, counts = 0, []
    fallback_counts, fallback_denoms = [], []
    k_after, k_before = [([], []) for _ in range(3)], [([], []) for _ in range(3)]
    weight_origin_mass = np.zeros(3, dtype=np.float64)
    weight_origin_queries = 0
    outside_after = [{"outside": 0, "total": 0} for _ in range(3)]
    outside_before = [{"outside": 0, "total": 0} for _ in range(3)]
    for variant, rng in enumerate(rngs):
        previous_written = written
        none_total = valid_total = 0
        for lo in range(0, len(observations), 4096):
            hi = min(lo + 4096, len(observations))
            source = np.asarray(observations[lo:hi]).copy()
            if rng is None:
                raw = np.asarray(raw_s[lo:hi, :85])
                sx = np.asarray(normalized[lo:hi])
            else:
                p = (source[:, :39] - mu_p) / sigma_p
                p += rng.normal(0., perturb_scale, size=p.shape)
                source[:, :39] = p * sigma_p + mu_p
                raw = raw_state(TRANSPORT, source).astype(np.float32)
                sx = data.normalize(np.column_stack((raw, raw_s[lo:hi, 85:])), constants, "s")
            query = data.normalize(raw, constants, "T")
            candidates = query_candidates(query, table, constants["tau_T"], kappa)
            keep = candidates.E_size > 0
            if not np.any(keep):
                continue
            valid = candidates.in_E[keep]
            dist = np.asarray(candidates.dist16[keep], dtype=np.float64)
            d_step = kappa * dist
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
            _append_stat(k_before[variant], 5.0 + d_step, mass_before)
            _append_stat(k_after[variant], 5.0 + d_step, mass)

            positions = candidates.idx16[keep]
            candidate_rows = table.cand_index[positions]
            successor_rows = table.cand_succ_index[positions]
            valid_flat = valid.reshape(-1)
            all_u, all_v = np.nonzero(valid)
            source_u = np.repeat(np.arange(int(keep.sum())), 16)[valid_flat]
            source_phase = phases[lo:hi][keep][source_u]
            target_rows = successor_rows.reshape(-1)[valid_flat]
            z_raw = goal(TRANSPORT, source[keep][source_u], observations[target_rows], source_phase,
                         reference_distance=0.10)[0]
            z_all = data.normalize(z_raw, constants, "z")
            z_outside_all = np.any((z_all < z_low) | (z_all > z_high), axis=1)
            before_weights = mass_before.reshape(-1)[valid_flat]
            before_selected = before_weights > 0.01
            outside_before[variant]["outside"] += int(z_outside_all[before_selected].sum())
            outside_before[variant]["total"] += int(before_selected.sum())

            short_flat = short.reshape(-1)
            valid_positions = np.flatnonzero(valid_flat)
            short_in_valid = short_flat[valid_positions]
            z_short = np.zeros((int(keep.sum()) * 16, data.GOAL_DIM), dtype=np.float32)
            z_short[valid_positions] = z_all
            z_block = z_short.reshape(int(keep.sum()), 16, data.GOAL_DIM)
            after_weights = mass.reshape(-1)[short_flat]
            z_after = z_short[short_flat]
            after_selected = after_weights > 0.01
            z_outside_short = np.any((z_after < z_low) | (z_after > z_high), axis=1)
            outside_after[variant]["outside"] += int(z_outside_short[after_selected].sum())
            outside_after[variant]["total"] += int(after_selected.sum())

            if variant == 0:
                query_rows = np.arange(lo, hi, dtype=np.int64)[keep]
                ids = np.where(short, candidate_rows, -1)
                q_demo = np.searchsorted(offsets, query_rows, side="right") - 1
                c_demo = np.searchsorted(offsets, np.maximum(candidate_rows, 0), side="right") - 1
                self_row = candidate_rows == query_rows[:, None]
                same_demo_other = (c_demo == q_demo[:, None]) & ~self_row
                different_demo = c_demo != q_demo[:, None]
                weight_origin_mass += np.asarray([
                    np.sum(np.where(self_row & short, mass, 0.0)),
                    np.sum(np.where(same_demo_other & short, mass, 0.0)),
                    np.sum(np.where(different_demo & short, mass, 0.0)),
                ], dtype=np.float64)
                weight_origin_queries += len(query_rows)

            nrows = int(keep.sum())
            end = written + nrows
            arrays["states"][written:end] = sx[keep]
            arrays["indices"][written:end] = np.where(short, candidate_rows, -1).astype(np.int32)
            arrays["weights"][written:end] = mass
            arrays["goals"][written:end] = z_block
            arrays["source_ids"][written:end, 0] = variant
            arrays["source_ids"][written:end, 1] = np.arange(lo, hi, dtype=np.int32)[keep]
            written = end
        counts.append(written - previous_written)
        fallback_counts.append(none_total)
        fallback_denoms.append(valid_total)
        print(f"relabel_short pass={variant} rows={counts[-1]} nearest_only={none_total}/{valid_total}", flush=True)

    array_hashes = {}
    for name, array in arrays.items():
        array.flush()
        path = LABELS / f"{name}.npy"
        array_hashes[path.name] = sha(path)
    del arrays
    k_after_q = {str(i): _weighted_quantiles(np.concatenate(k_after[i][0]), np.concatenate(k_after[i][1]))
                 for i in range(3)}
    k_before_q = {str(i): _weighted_quantiles(np.concatenate(k_before[i][0]), np.concatenate(k_before[i][1]))
                  for i in range(3)}
    result = {
        "rows": int(written), "counts": counts, "D_LAB": D_LAB, "KAPPA": kappa,
        "perturb_scale": perturb_scale,
        "fallback_nearest_only_fraction": [n / d if d else None for n, d in zip(fallback_counts, fallback_denoms)],
        "fallback_nearest_only_rows": fallback_counts,
        "fallback_denominator_rows": fallback_denoms,
        "label_k_hat": k_after_q, "label_k_hat_before": k_before_q,
        "weight_origin": {"groups": ["self row", "same demo other row", "other demo"],
                          "query_rows": int(weight_origin_queries),
                          "mean_mass": (weight_origin_mass / weight_origin_queries).tolist()
                          if weight_origin_queries else None},
        "z_outside_old_range": {
            "after": [x["outside"] / x["total"] if x["total"] else None for x in outside_after],
            "before": [x["outside"] / x["total"] if x["total"] else None for x in outside_before],
            "after_candidates": [x["total"] for x in outside_after],
            "before_candidates": [x["total"] for x in outside_before],
        },
        "sha256": array_hashes,
    }
    write_json(LABELS / "summary.json", result)
    return result


def train_flow_short():
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr
    import v21gf_learning as learning
    import v21gf_transport_data as data

    data.GOAL_DIM = 16
    learning.data = data
    label_info = read_json(LABELS / "summary.json")
    rows = int(label_info["rows"])
    states = data.array(LABELS, "states")[:rows]
    weights = data.array(LABELS, "weights")[:rows]
    goals = data.array(LABELS, "goals")[:rows]
    if goals.shape != (rows, 16, 16):
        raise ValueError(f"expected goals shape {(rows, 16, 16)}, got {goals.shape}")
    if states.shape != (rows, data.STATE_DIM) or weights.shape != (rows, 16):
        raise ValueError(f"label shapes differ: states={states.shape}, weights={weights.shape}")

    model, params = learning.flow_model()
    optimizer = optax.scale_by_adam()
    ema = params
    opt_state = optimizer.init(params)
    key = jax.random.PRNGKey(0)

    @jax.jit
    def update(params, ema, opt_state, key, step, x, z):
        key, kt, ke = jax.random.split(key, 3)
        t = DQCAgent.sample_adaln_flow_times(kt, learning.FLOW_BATCH)
        noise = jax.random.normal(ke, z.shape)
        mixed = (1.0 - t) * noise + t * z

        def objective(p):
            prediction = model.apply({"params": p}, x, actions=mixed, times=t)
            return jnp.mean((prediction - (z - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(step, total_steps=100_000)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    FLOW_SHORT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    losses, checkpoints = [], {}
    started = time.perf_counter()
    for step in range(100_000):
        idx = rng.integers(0, rows, learning.FLOW_BATCH)
        cdf = np.cumsum(weights[idx], axis=1, dtype=np.float64)
        u = rng.random(learning.FLOW_BATCH)[:, None] * cdf[:, -1:]
        chosen = np.count_nonzero(cdf <= u, axis=1)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(step), states[idx], goals[idx, chosen])
        completed = step + 1
        if completed % 5000 == 0:
            value = float(loss)
            losses.append({"step": completed, "train_mse": value})
            print(f"flow_short step={completed}/100000 mse={value:.8g}", flush=True)
        if completed % 25_000 == 0:
            path = FLOW_SHORT / f"ema_{completed}.msgpack"
            checkpoints[str(completed)] = learning.save_params(path, ema)
    training_state_sha = learning.save_params(FLOW_SHORT / "training_state.msgpack",
                                               (params, ema, opt_state, key))
    elapsed = time.perf_counter() - started
    result = {"steps": 100000, "rows": rows, "output_dim": 16, "batch": learning.FLOW_BATCH,
              "elapsed_seconds": elapsed, "losses_every_5000": losses,
              "checkpoints": checkpoints,
              "checkpoint_sha256": {str(step): sha(FLOW_SHORT / f"ema_{step}.msgpack") for step in STEPS},
              "training_state_sha256": training_state_sha,
              "devices": [str(device) for device in jax.devices()]}
    write_json(TASK_OUT / "gates/flow_short_training.json", result)
    return result


def _build_flow_predictor(flow_path, step):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import v21gf_learning as learning
    import v21gf_transport_data as data

    data.GOAL_DIM = 16
    learning.data = data
    model, template = learning.flow_model()
    params = serial.from_bytes(template, Path(flow_path).read_bytes())

    @jax.jit
    def sample(state, key):
        count = 1
        keys = jax.random.split(key, count)
        initial = jax.vmap(lambda one: jax.random.normal(one, (data.GOAL_DIM,)))(keys)
        observations = jnp.broadcast_to(state, (count, data.STATE_DIM))

        def integrate(index, z):
            t = jnp.full((count, 1), index / learning.FLOW_STEPS, dtype=jnp.float32)
            return z + model.apply({"params": params}, observations, actions=z, times=t) / learning.FLOW_STEPS

        return jax.lax.fori_loop(0, learning.FLOW_STEPS, integrate, initial)

    def predict(state, seed, decision):
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
        return np.asarray(sample(np.asarray(state, dtype=np.float32), key))

    predict.loaded_sha256 = sha(flow_path)
    predict.step = int(step)
    return predict


def _gpu_devices():
    try:
        import jax
        return [str(device) for device in jax.devices()]
    except Exception:
        return []


def eval_flow(stage, flow_dir, step, fixed_noise):
    import v21gf_learning as learning
    import v21gf_multihorizon as trk
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as inverse_learning
    import v21gf_transport_online as online
    import v21oc_oracle_continuous_adv as oracle

    flow_path = Path(flow_dir) / f"ema_{step}.msgpack"
    loaded_flow_sha = sha(flow_path)
    expected_flow_sha = (EXPECTED_AF_FLOW[int(step)] if str(flow_dir) == str(TRK / "flow")
                         else read_json(TASK_OUT / "gates/flow_short_training.json")["checkpoint_sha256"][str(step)])
    digest_by_seed = {str(i): sha(TR2 / f"inverse/seed_{i}.msgpack") for i in range(5)}
    expected_by_seed = {str(i): EXPECTED_INVERSE[i] for i in range(5)}
    failed_checks = []
    if loaded_flow_sha != expected_flow_sha:
        failed_checks.append("flow_sha256")
    if digest_by_seed != expected_by_seed:
        failed_checks.append("inverse_sha256")

    # The prescribed multihorizon loader points to the legacy tr2 ensemble.
    transport.OUT = TR2
    data.OUT = TR2
    inverse_learning.OUT = TR2
    clipped_predictor = trk._old_predictor("transport_mh300")
    raw_predictor = inverse_learning.inverse_predictor(0, clip=False)
    probe = np.zeros((1, 135), dtype=np.float32)
    predictor_probe_difference = float(np.max(np.abs(np.clip(raw_predictor(probe), -1., 1.) -
                                                        clipped_predictor(probe))))
    if predictor_probe_difference > 1e-6:
        failed_checks.append("inverse_clip_path")
    # Use the same ensemble un-clipped to count pre-clip saturation, then clip
    # before returning exactly as _old_predictor does.
    transport.OUT = TASK_OUT
    data.OUT = TASK_OUT
    inverse_learning.OUT = TASK_OUT
    online.OUT = TASK_OUT
    online.WORKERS = int(os.environ.get("V21GF_TRF_W", "1"))
    transport.WORKERS = online.WORKERS
    data.GOAL_DIM = 16
    learning.data = data

    ranges = read_json(RANGES_SOURCE)
    current_flow_path = learning.flow_path
    data.OUT = TRK if str(flow_dir) == str(TRK / "flow") else TASK_OUT
    if str(flow_dir) != str(TRK / "flow"):
        learning.flow_path = lambda _round_id, selected_step: Path(flow_dir) / f"ema_{selected_step}.msgpack"
    try:
        standard_base = learning.flow_predictor(0, int(step), 1)
    finally:
        learning.flow_path = current_flow_path
        data.OUT = TASK_OUT

    output_dir = TASK_OUT / "eval" / stage
    diagnostics = {}
    prior_z = {}
    latest = {"key": None}

    def flow_predictor(state, seed, decision):
        noise_decision_index = 0 if fixed_noise else int(decision)
        output = standard_base(state, seed, noise_decision_index)
        zbar = np.asarray(output, dtype=np.float64).reshape(-1, 16)[0]
        key = (int(seed), int(decision))
        latest["key"] = key
        low = np.asarray(ranges["old"]["low"], dtype=np.float64)
        high = np.asarray(ranges["old"]["high"], dtype=np.float64)
        outside = (zbar < low) | (zbar > high)
        previous = prior_z.get(int(seed))
        dz = ([None, None] if previous is None else [
            float(np.linalg.norm(zbar[:8] - previous[:8])),
            float(np.linalg.norm(zbar[8:] - previous[8:])),
        ])
        prior_z[int(seed)] = zbar.copy()
        diagnostics[key] = {
            "zbar_outside_old": bool(np.any(outside)),
            "zbar_outside_old_by_arm": [bool(np.any(outside[:8])), bool(np.any(outside[8:]))],
            "zbar_delta_norm_by_arm": dz,
        }
        if fixed_noise:
            diagnostics[key]["noise_decision_index"] = 0
        return output

    def inverse_predictor(inputs):
        raw = np.asarray(raw_predictor(inputs), dtype=np.float64)
        key = latest["key"]
        if key is None:
            raise RuntimeError("inverse prediction occurred before flow prediction")
        shaped = raw.reshape(-1, 5, 14)
        diagnostics[key]["g_theta_clip_saturation_by_arm"] = [
            float(np.mean(np.abs(shaped[..., :7]) > 1.0)),
            float(np.mean(np.abs(shaped[..., 7:]) > 1.0)),
        ]
        return np.clip(raw, -1.0, 1.0)

    original_append = oracle._jsonl_append
    episodes_path = output_dir / "episodes.jsonl"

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
            0, "flow", int(step), output_dir=output_dir,
            inverse_predictor_override=inverse_predictor,
            flow_predictor_override=flow_predictor,
            inverse_z_ranges=ranges,
            inverse_input_builder=__import__("v21gf_horizon")._legacy_input_builder,
            flow_output_parser=None)
    finally:
        oracle._jsonl_append = original_append

    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]
    seeds = [int(episode["seed"]) for episode in episodes]
    if len(episodes) != 50:
        failed_checks.append("episode_count")
    if len(set(seeds)) != 50 or set(seeds) != set(range(1000, 1050)):
        failed_checks.append("seed_set")
    missing_detail = []
    for episode in episodes:
        for index, decision in enumerate(episode["decisions"]):
            needed = ("zbar_outside_old", "zbar_outside_old_by_arm", "g_theta_clip_saturation_by_arm",
                      "gripper_sign_changed_by_arm", "zbar_delta_norm_by_arm")
            if any(key not in decision for key in needed) or (fixed_noise and decision.get("noise_decision_index") != 0):
                missing_detail.append([int(episode["seed"]), index])
    if missing_detail:
        failed_checks.append("decision_diagnostics")
    result.update({"stage": stage, "checkpoint_step": int(step),
                   "flow_sha256": loaded_flow_sha, "flow_expected_sha256": expected_flow_sha,
                   "inverse_sha256": digest_by_seed, "inverse_expected_sha256": expected_by_seed,
                   "inverse_clip_probe_max_abs_difference": predictor_probe_difference,
                   "fixed_noise": bool(fixed_noise), "noise_decision_index": 0 if fixed_noise else None,
                   "failed_checks": failed_checks, "devices": _gpu_devices(),
                   "output_dir": str(output_dir)})
    return result


def _active_devices():
    return _gpu_devices()


def _stage_dispatch(stage):
    if stage == "S0":
        return _input_gate()
    if stage == "S1":
        return relabel_short()
    if stage == "S2":
        return train_flow_short()
    if stage in ROLLOUT_STAGES:
        kind, step = stage.split("_")
        flow_dir = TRK / "flow" if kind == "F2" else FLOW_SHORT
        return eval_flow(stage, flow_dir, int(step), fixed_noise=(kind in ("F2", "F12")))
    if stage == "report":
        return {"report": str(REPORT), "generated": False}
    raise ValueError(f"unknown stage {stage}")


class _TreeMemoryWatch:
    def __init__(self, stage, memory_max):
        self.stage = stage
        self.memory_max = int(memory_max)
        self.threshold = int(self.memory_max * 0.8)
        self.peak_pss = 0
        self.peak_rss = 0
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
        self.peak_pss = max(self.peak_pss, pss)
        self.peak_rss = max(self.peak_rss, rss)
        if pss > self.threshold and not self.exceeded:
            self.exceeded = True
            write_json(self.abort_path, {"stage": self.stage, "threshold_bytes": self.threshold,
                                         "observed_process_tree_PSS_bytes": pss,
                                         "observed_process_tree_RSS_bytes": rss,
                                         "time_unix": time.time(), "action": "SIGUSR1"})
            os.kill(os.getpid(), signal.SIGUSR1)

    def start(self):
        if not self.memory_max:
            return
        def loop():
            while not self.stop.is_set():
                self._sample()
                self.stop.wait(1.0)
            self._sample()
        self.thread = threading.Thread(target=loop, name="v21gf-trf-pss-watch", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        return self.peak_pss, self.peak_rss, self.exceeded


def run_stage(stage):
    memory_max = int(os.environ.get("V21GF_TRF_MEMORY_MAX", "0"))
    workers = int(os.environ.get("V21GF_TRF_W", "1"))
    gpu_requested = stage in {"S1", "S2", *ROLLOUT_STAGES}
    dependency = dependency_sha256(stage)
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
    if stage in ROLLOUT_STAGES:
        episodes_path = TASK_OUT / "eval" / stage / "episodes.jsonl"
        count = 0
        if episodes_path.is_file():
            count = sum(bool(line.strip()) for line in episodes_path.read_text().splitlines())
        throughput = count / wall if wall > 0 else None
        unit = "episodes"
    else:
        throughput, unit = None, None
    smi_path = LOGS / f"{stage}.nvidia-smi.txt"
    smi_rc = None
    rc_path = LOGS / f"{stage}.nvidia-smi.rc"
    if rc_path.is_file():
        try:
            smi_rc = int(rc_path.read_text().strip())
        except ValueError:
            pass
    result = {
        "stage": stage, "exit_code": int(exit_code),
        "status": "completed" if exit_code == 0 else "failed",
        "dependency_sha256": dependency,
        "MemoryMax": int(memory_max), "MemoryMax_bytes": int(memory_max), "W": int(workers),
        "wall_time_seconds": float(wall), "wall_seconds": float(wall),
        "throughput": throughput, "throughput_unit": unit,
        "max_process_tree_PSS_bytes": int(pss), "max_process_tree_RSS_bytes": int(rss),
        "GPU_requested": bool(gpu_requested), "GPU_used": _active_devices() if gpu_requested else [],
        "GPU": bool(_active_devices()) if gpu_requested else False,
        "nvidia_smi_path": str(smi_path) if gpu_requested else None, "nvidia_smi_exit_code": smi_rc,
        "failed_checks": payload.get("failed_checks", []) if isinstance(payload, dict) else [],
        "output_paths": [stage_output(stage)],
    }
    if stage in ROLLOUT_STAGES:
        result["episodes_per_second"] = throughput
    if error:
        result["error"] = error
    if exceeded:
        result["memory_abort_record"] = str(watcher.abort_path)
    if isinstance(payload, dict):
        result["result"] = payload
    write_json(LOGS / f"{stage}.result.json", result)
    if stage == "report" and exit_code == 0:
        try:
            report_result = render_report()
            result["result"] = report_result
            write_json(LOGS / f"{stage}.result.json", result)
        except BaseException as exc:
            result["exit_code"] = 1
            result["status"] = "failed"
            result["error"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
            write_json(LOGS / f"{stage}.result.json", result)
            return 1
    print(json.dumps({"stage": stage, "status": result["status"], "exit_code": result["exit_code"],
                      "failed_checks": result["failed_checks"], "wall_time_seconds": wall,
                      "MemoryMax": memory_max, "W": workers}, sort_keys=True), flush=True)
    return int(result["exit_code"])


def record_skipped(stage):
    dependency = dependency_sha256(stage)
    write_json(LOGS / f"{stage}.result.json", {
        "stage": stage, "exit_code": 3, "status": "skipped_prerequisite",
        "dependency_sha256": dependency, "MemoryMax": 0, "MemoryMax_bytes": 0,
        "W": 0, "wall_time_seconds": 0.0, "wall_seconds": 0.0,
        "throughput": None, "throughput_unit": None, "max_process_tree_PSS_bytes": 0,
        "max_process_tree_RSS_bytes": 0, "GPU_requested": False, "GPU_used": [], "GPU": False,
        "failed_checks": ["skipped_prerequisite"], "output_paths": [stage_output(stage)]})


def record_launch_failure(stage, exit_code, memory_max, workers, console_path):
    write_json(LOGS / f"{stage}.result.json", {
        "stage": stage, "exit_code": int(exit_code), "status": "failed",
        "dependency_sha256": dependency_sha256(stage),
        "MemoryMax": int(memory_max), "MemoryMax_bytes": int(memory_max), "W": int(workers),
        "wall_time_seconds": None, "wall_seconds": None, "throughput": None,
        "throughput_unit": None, "max_process_tree_PSS_bytes": None,
        "max_process_tree_RSS_bytes": None, "GPU_requested": stage in {"S1", "S2", *ROLLOUT_STAGES},
        "GPU_used": [], "GPU": None, "failed_checks": ["systemd_stage_launch"],
        "output_paths": [stage_output(stage)], "console_log": str(console_path),
        "error": {"exit_code": int(exit_code)}})


def _pct(numerator, denominator):
    return None if denominator == 0 else float(numerator) / float(denominator)


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.8g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (list, tuple)):
        return " / ".join(_fmt(one) for one in value)
    return str(value)


def _table(lines, headings, rows):
    lines.append("| " + " | ".join(str(item).replace("|", "\\|") for item in headings) + " |")
    lines.append("|" + "|".join("---" for _ in headings) + "|")
    for row in rows:
        lines.append("| " + " | ".join(_fmt(item).replace("|", "\\|") for item in row) + " |")


def _result(stage):
    path = LOGS / f"{stage}.result.json"
    return read_json(path) if path.is_file() else None


def _episodes(stage):
    path = TASK_OUT / "eval" / stage / "episodes.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _decision_rows(stage):
    episodes = _episodes(stage)
    rows = []
    bins = (("0–199", 0, 200), ("200–399", 200, 400), ("400–599", 400, 600), ("600+", 600, 10**12))
    for outcome in ("all", "success", "failure"):
        chosen = episodes if outcome == "all" else [e for e in episodes if bool(e["success"]) == (outcome == "success")]
        for bin_name, lo, hi in (("all", 0, 10**12), *bins):
            decisions = [d for episode in chosen for d in episode.get("decisions", [])
                         if lo <= int(d.get("frame", 0)) < hi]
            if not decisions:
                continue
            outside = [bool(d.get("zbar_outside_old")) for d in decisions if "zbar_outside_old" in d]
            outside_arm = [[bool(d["zbar_outside_old_by_arm"][a]) for d in decisions
                            if "zbar_outside_old_by_arm" in d] for a in range(2)]
            saturation = [[float(d["g_theta_clip_saturation_by_arm"][a]) for d in decisions
                           if "g_theta_clip_saturation_by_arm" in d] for a in range(2)]
            sign = [[bool(d["gripper_sign_changed_by_arm"][a]) for d in decisions
                     if "gripper_sign_changed_by_arm" in d and d["gripper_sign_changed_by_arm"][a] is not None]
                    for a in range(2)]
            dz = [[float(d["zbar_delta_norm_by_arm"][a]) for d in decisions
                   if "zbar_delta_norm_by_arm" in d and d["zbar_delta_norm_by_arm"][a] is not None]
                  for a in range(2)]
            dz_quantiles = [np.percentile(values, [50, 90]).tolist() if values else [None, None] for values in dz]
            rows.append((stage, outcome, bin_name, len(decisions), _pct(sum(outside), len(outside)),
                         _pct(sum(outside_arm[0]), len(outside_arm[0])), _pct(sum(outside_arm[1]), len(outside_arm[1])),
                         float(np.mean(saturation[0])) if saturation[0] else None,
                         float(np.mean(saturation[1])) if saturation[1] else None,
                         _pct(sum(sign[0]), len(sign[0])), _pct(sum(sign[1]), len(sign[1])),
                         dz_quantiles[0], dz_quantiles[1]))
    return rows


def render_report():
    start_manifest_path = LOGS / "source_hashes_start.json"
    start_manifest = read_json(start_manifest_path) if start_manifest_path.is_file() else {"files": {}}
    start_files = start_manifest.get("files", {})
    end_files = {}
    missing_end = []
    for key, path in input_paths().items():
        if path.is_file():
            end_files[key] = {"path": str(path), "resolved_path": str(path.resolve()), "sha256": sha(path)}
        else:
            missing_end.append(key)
    changes = {key: {"start": start_files.get(key, {}).get("sha256"),
                      "end": end_files.get(key, {}).get("sha256")}
               for key in sorted(set(start_files) | set(end_files))
               if start_files.get(key, {}).get("sha256") != end_files.get(key, {}).get("sha256")}
    write_json(LOGS / "source_hashes_end.json", {"files": end_files, "missing": missing_end})
    write_json(LOGS / "input_changes.json", {"changed": bool(changes), "entries": changes})

    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
                                       "cfa1e8839c484ca3f19593f25608cec60ef793be..HEAD"], text=True).splitlines()
    smi_files = sorted(str(p.relative_to(LOGS)) for p in LOGS.glob("*.nvidia-smi.txt"))
    lines = ["# Graph Critic v2.1gf-trf — offline flow stabilization", "",
             f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}", "", "## 1. 동기화와 입력 해시", "",
             f"- Branch `{branch}`; HEAD `{head}`; corrected ancestor `cfa1e8839c484ca3f19593f25608cec60ef793be`.",
             "- Sleep inhibition: `systemd-inhibit --what=sleep:idle --who=graphcritic --why=v2.1gf-trf --mode=block`.",
             f"- Input changed: `{bool(changes)}`; changed entries `{len(changes)}`; missing at report `{len(missing_end)}`.",
             f"- nvidia-smi records: `{smi_files}`.", "", "### Inputs: start / report", ""]
    input_rows = []
    for key in sorted(set(start_files) | set(end_files)):
        start = start_files.get(key, {})
        end = end_files.get(key, {})
        input_rows.append((key, start.get("path", "—"), start.get("sha256", "—"),
                           end.get("path", "—"), end.get("sha256", "—")))
    _table(lines, ("Input", "Start path", "Start SHA256", "Report path", "Report SHA256"), input_rows)

    lines.extend(("", "## 2. Rollout success rate and success length p50", ""))
    table_rows = []
    for group in ("F2", "F1", "F12"):
        row = [group]
        for step in STEPS:
            stage = f"{group}_{step}"
            record = _result(stage)
            payload = (record or {}).get("result", {})
            if record is None or record.get("status") != "completed":
                row.append("미실행" if record is None else record.get("status"))
            else:
                row.append(f"{100*payload.get('success_rate', 0):.8g}% ({_fmt(payload.get('success_length_p50'))})")
        table_rows.append(tuple(row))
    table_rows.extend((
        ("A-F ref", "12% (443.5)", "26% (422)", "40% (377)", "26% (453)"),
        ("tr2 flow 100k + gθ", "—", "—", "—", "12% (396)"),
        ("BC", "43.6% (594.9)", "—", "—", "—"),
        ("GSR", "42.0% (463.2)", "—", "—", "—"),
        ("Graph selection N=32", "40.0% (397.6)", "—", "—", "—"),
    ))
    _table(lines, ("Condition", "25k", "50k", "75k", "100k"), table_rows)

    lines.extend(("", "## 3. F1 short-label summary", ""))
    label_path = LABELS / "summary.json"
    label_summary = read_json(label_path) if label_path.is_file() else {}
    lines.append(f"- rows `{label_summary.get('rows', '미실행')}`; counts `{label_summary.get('counts', '미실행')}`; "
                 f"D_LAB `{label_summary.get('D_LAB', D_LAB)}`; KAPPA `{label_summary.get('KAPPA', KAPPA)}`; "
                 f"perturb_scale `{label_summary.get('perturb_scale', PERTURB_SCALE)}`.")
    _table(lines, ("Pass", "nearest-only fraction", "k_hat p10/p50/p90 after", "before",
                   "z outside old after", "before", "outside candidates after/before"),
           ((i, (label_summary.get("fallback_nearest_only_fraction") or [None]*3)[i],
             (label_summary.get("label_k_hat") or {}).get(str(i)),
             (label_summary.get("label_k_hat_before") or {}).get(str(i)),
             (label_summary.get("z_outside_old_range", {}).get("after") or [None]*3)[i],
             (label_summary.get("z_outside_old_range", {}).get("before") or [None]*3)[i],
             [(label_summary.get("z_outside_old_range", {}).get("after_candidates") or [None]*3)[i],
              (label_summary.get("z_outside_old_range", {}).get("before_candidates") or [None]*3)[i]])
            for i in range(3)))
    origin = label_summary.get("weight_origin", {})
    lines.append(f"- weight_origin groups `{origin.get('groups')}`; query rows `{origin.get('query_rows')}`; "
                 f"mean mass `{origin.get('mean_mass')}`.")
    lines.append(f"- array SHA256 `{label_summary.get('sha256', {})}`.")

    lines.extend(("", "## 4. F1 flow training", ""))
    training_path = TASK_OUT / "gates/flow_short_training.json"
    training = read_json(training_path) if training_path.is_file() else {}
    lines.append(f"- rows `{training.get('rows', '미실행')}`; steps `{training.get('steps', '미실행')}`; "
                 f"wall seconds `{training.get('elapsed_seconds', '미실행')}`; devices `{training.get('devices', [])}`.")
    _table(lines, ("Checkpoint", "SHA256"),
           ((step, training.get("checkpoint_sha256", {}).get(str(step))) for step in STEPS))
    lines.append("")
    _table(lines, ("Step", "Train MSE"),
           ((loss.get("step"), loss.get("train_mse")) for loss in training.get("losses_every_5000", [])))

    lines.extend(("", "## 5. Decision diagnostics", ""))
    decision_rows = []
    for stage in ROLLOUT_STAGES:
        decision_rows.extend(_decision_rows(stage))
    _table(lines, ("Stage", "Outcome", "Frame", "Decisions", "z outside old", "arm0", "arm1",
                   "gθ saturation arm0", "arm1", "gripper sign change arm0", "arm1",
                   "‖Δz‖ p50/p90 arm0", "arm1"), decision_rows)

    lines.extend(("", "## 6. Progress phase reach rate", ""))
    progress_rows = []
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    for stage in ROLLOUT_STAGES:
        episodes = _episodes(stage)
        for outcome in ("success", "failure"):
            selected = [e for e in episodes if bool(e.get("success")) == (outcome == "success")]
            values = []
            for index, name in enumerate(progress_names):
                count = sum(len(e.get("progress_first_frame", [])) > index and
                            e["progress_first_frame"][index] is not None for e in selected)
                values.append(_pct(count, len(selected)))
            progress_rows.append((stage, outcome, len(selected), *values))
    _table(lines, ("Stage", "Outcome", "Episodes", *progress_names), progress_rows)

    lines.extend(("", "## 7. Checks, resources, failures and stale records", ""))
    stage_rows = []
    for stage in STAGES:
        record = _result(stage)
        if record is None:
            stage_rows.append((stage, "미실행", None, None, None, None, None, None, None, None))
            continue
        stage_rows.append((stage, record.get("status"), record.get("exit_code"),
                           record.get("failed_checks"), record.get("MemoryMax"), record.get("W"),
                           record.get("wall_time_seconds"), record.get("throughput"),
                           record.get("max_process_tree_PSS_bytes"),
                           record.get("max_process_tree_RSS_bytes"), record.get("GPU")))
    _table(lines, ("Stage", "Status", "Exit", "Failed checks", "MemoryMax", "W", "Wall s",
                   "Episodes/s", "Peak PSS", "Peak RSS", "GPU"), stage_rows)
    stale_files = sorted(str(path.relative_to(LOGS)) for path in LOGS.glob("*.stale.*"))
    stale_results = sorted(str(path.relative_to(LOGS)) for path in LOGS.glob("*.result.stale.*.json"))
    failed_attempts = sorted(str(path.relative_to(LOGS)) for path in LOGS.glob("*.attempt.*"))
    lines.extend(("", f"- stale outputs/results `{stale_files}` / `{stale_results}`.",
                  f"- retained failed attempts `{failed_attempts}`.",
                  f"- input changes `{changes}`; missing report inputs `{missing_end}`.",
                  f"- rollout checks: `episodes=50`, `seeds=1000–1049`, unique seed, loaded SHA256, "
                  f"decision diagnostic fields are recorded in each stage result.",
                  "- GPU stage nvidia-smi results: " + str({p.name: p.read_text(errors="replace")[-500:]
                                                            for p in sorted(LOGS.glob("*.nvidia-smi.txt"))})))

    r4_fixes = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
                                        "--grep=^Fix v2.1gf-trf", "cfa1e8839c484ca3f19593f25608cec60ef793be..HEAD"],
                                       text=True).splitlines()
    run_log = LOGS / "run_all.console.log"
    run_text = run_log.read_text(errors="replace") if run_log.is_file() else ""
    last_run = run_text.rsplit("[RUN_BEGIN] ", 1)[-1]
    rerun_stages = []
    for line in last_run.splitlines():
        match = re.match(r"\[([^]]+)\] MemoryMax=", line)
        if match:
            rerun_stages.append(match.group(1))
    lines.extend(("", "## 8. Outputs, commits and push command", "",
                  f"- Outputs `{OUT}`.", f"- Report `{REPORT}`.",
                  *[f"- `{item}`" for item in commits],
                  "- QC: 변경 없음; FQL: 변경 없음; DQC: 변경 없음.", "", "### push 명령", "", "```bash",
                  "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/v2.1oc..HEAD && git push -u origin v2.1oc",
                  "```", "", "## 9. R4 code fixes and rerun stages", ""))
    if r4_fixes:
        lines.append("- Fix commits: " + "; ".join(f"`{item}`" for item in r4_fixes) + ".")
        fix_subjects = " ".join(r4_fixes)
        if "S0" in fix_subjects:
            lines.append("- S0 failure: constants SHA was checked against a fixed digest although the specification requires recording it only.")
        if "S1" in fix_subjects:
            lines.append("- S1 failure: label generation pointed transport/data workspace at the output root instead of the task output containing the graph symlink; runner error mode also stopped after a non-S0 failure.")
        lines.append("- Rerun: full `experiments/v21gf_trf_run_all.sh`; launched stages: " +
                     (", ".join(rerun_stages) if rerun_stages else "none recorded") + ".")
    else:
        lines.append("없음.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    return {"report": str(REPORT), "sha256": sha(REPORT), "input_changed": bool(changes),
            "missing_inputs_at_report": missing_end, "stage_count": len(STAGES)}


def _is_complete(stage):
    path = LOGS / f"{stage}.result.json"
    if not path.is_file():
        return False
    result = read_json(path)
    return (result.get("exit_code") == 0 and result.get("status") == "completed" and
            result.get("dependency_sha256") == dependency_sha256(stage))


def _record_resource_failure(stage, exit_code, memory_max, workers, console_log):
    record_launch_failure(stage, exit_code, memory_max, workers, console_log)


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("stage", nargs="?")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dependencies")
    parser.add_argument("--is-complete")
    parser.add_argument("--record-skipped")
    parser.add_argument("--record-launch-failure", nargs=5)
    parser.add_argument("-h", "--help", action="store_true")
    args = parser.parse_args(argv)
    if args.help:
        print("usage: v21gf_flowfix.py STAGE | --dry-run | --dependencies NAME | --is-complete NAME")
        return 0
    if args.dry_run:
        if args.stage or args.dependencies or args.is_complete or args.record_skipped or args.record_launch_failure:
            print("usage: v21gf_flowfix.py --dry-run", file=sys.stderr)
            return 2
        dry_run()
        return 0
    if args.dependencies:
        print(json.dumps(dependency_sha256(args.dependencies), sort_keys=True))
        return 0
    if args.is_complete:
        return 0 if _is_complete(args.is_complete) else 1
    if args.record_skipped:
        record_skipped(args.record_skipped)
        return 0
    if args.record_launch_failure:
        stage, code, memory_max, workers, console_log = args.record_launch_failure
        _record_resource_failure(stage, int(code), int(memory_max), int(workers), console_log)
        return 0
    if args.stage not in STAGES:
        print("usage: v21gf_flowfix.py STAGE | --dry-run", file=sys.stderr)
        return 2
    return run_stage(args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
