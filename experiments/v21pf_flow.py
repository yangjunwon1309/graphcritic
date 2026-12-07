#!/usr/bin/env python3
"""P_lambda posterior-conditioned flow experiment for Transport MH 300."""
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
W_OUT = ROOT / "outputs/robomimic/v21pf/transport_mh300"
OUT = ROOT / "outputs/robomimic/v21pf"
TRK = ROOT / "outputs/robomimic/v21gf_trk/transport_mh300"
TR2 = ROOT / "outputs/robomimic/transport_mh/v21gf_tr2/mh300"
TRG = ROOT / "outputs/robomimic/transport_mh/v21gf_tr/mh300/graph"
REPORT = ROOT / "docs/reports/v2.1pf_plambda_flow.md"
LOGS = OUT / "logs"

# Set this before any v21gf module is imported; all shared path-aware modules
# must resolve the v2.1pf workspace, never the v2.1gf outputs.
os.environ["V21GF_TRANSPORT_OUT"] = str(W_OUT)
os.environ.setdefault("V21GF_WORKERS", "1")
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

import numpy as np

OFFLINE_ROWS = 195800
STATE_DIM = 119
OBS_DIM = 59
GOAL_DIM = 16
FLOW_COND_DIM = 138
FLOW_ACTION_DIM = 32
FLOW_BATCH = 256
FLOW_STEPS = 10
PEAK_LR = 3e-4
T_STEPS = 2000
EPS = 1e-3
RHO = 0.01
BETA = 1.0
M_SAMPLES = 3
CONDITIONS = ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0),
              (0.0, 1.0), (0.5, 1.0), (1.0, 1.0))
FLOW_STEPS_BY_ROUND = {r: 100000 + 20000 * r for r in range(5)}
E0_STEPS = (25000, 50000, 75000, 100000)
LABEL_BLOCK = 4096
SOLVE_BATCH = LABEL_BLOCK * len(CONDITIONS) * 4
EXPECTED_ANCESTOR = "a487f1b"
EXPECTED_CONSTANTS = "c71389d41ecc03172cdce6202763fe98aad662cbf548a03006b765d4f2a6f0ca"
EXPECTED_RANGES = "17f27245b916eb8a6f0aed137b8b707075af36a0d5a3d960c38de9f5d6ed4fa6"
EXPECTED_INVERSE = (
    "751400bfd84e8f3017e8d3c7372addcf37c4686658acee1d499c9094bd29a43d",
    "6898bbd3ce81cc6a67d2dd6a0e117f1856f2e1b4ec79d927bd1e4650538edb8b",
    "75cb2defb5b6f08d15fde6e1819032e05b73678b5111bd59ba357280f5a3d12f",
    "760ab40e08a609e4d0d7df014b002bb6dc7c4cb282ad6108dbd30c7e0b305cfd",
    "5660b4afde8b30514a66a1d6735de759d72e9d925cb36988cb3c18afdf3102e2",
)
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
EXTRA_GRAPH_FILES = ("graph_observations.npy", "actions.npy", "skill.npy", "goals.npy",
                     "success.npy", "local_radii.npy", "node_rows.npy", "node_cost.npy",
                     "component_edges_upper.npy", "radius_cap.npy")
PROTECTED_ROOTS = (TRG, TRK, TR2 / "inverse")

STAGES = ["S0", "U", "L0", "F0", *[f"E0_{step}" for step in E0_STEPS]]
DEPENDS = {"S0": (), "U": ("S0",), "L0": ("U",), "F0": ("L0",)}
for _step in E0_STEPS:
    DEPENDS[f"E0_{_step}"]=("F0",)
GPU_STAGES = {"U", "L0", "F0", *[f"E0_{step}" for step in E0_STEPS]}
for _r in range(1, 5):
    _stages = [f"collect_{_r}", f"graph_{_r}", f"table_{_r}", f"L{_r}", f"F{_r}", f"E{_r}"]
    STAGES.extend(_stages)
    DEPENDS[f"collect_{_r}"] = ("F0",) if _r == 1 else (f"F{_r-1}",)
    DEPENDS[f"graph_{_r}"] = (f"collect_{_r}",) if _r == 1 else (f"collect_{_r}", f"graph_{_r-1}")
    DEPENDS[f"table_{_r}"] = (f"graph_{_r}",)
    DEPENDS[f"L{_r}"] = (f"table_{_r}",)
    DEPENDS[f"F{_r}"] = (f"L{_r}", "F0") if _r == 1 else (f"L{_r}", f"F{_r-1}")
    DEPENDS[f"E{_r}"] = (f"F{_r}",)
    GPU_STAGES.update({f"collect_{_r}", f"table_{_r}", f"L{_r}", f"F{_r}", f"E{_r}"})
STAGES.append("report")
DEPENDS["report"] = ("S0",)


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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _assert_workspace():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_online as online
    import v21gf_transport_learning as inverse_learning
    for name, module in (("v21gf_transport.OUT", transport), ("v21gf_transport_data.OUT", data),
                         ("v21gf_transport_online.OUT", online),
                         ("v21gf_transport_learning.OUT", inverse_learning)):
        if Path(module.OUT).resolve() != W_OUT.resolve():
            raise AssertionError(f"{name}={module.OUT} != {W_OUT}")
    return transport, data, online, inverse_learning


def input_paths():
    paths = {"constants": TRK / "constants.json", "z_ranges": TRK / "gates/z_ranges.json"}
    paths.update({f"inverse_seed_{i}": TR2 / "inverse" / f"seed_{i}.msgpack" for i in range(5)})
    paths.update({f"graph_{name.removesuffix('.npy').replace('/', '_')}": TRG / name
                  for name in EXPECTED_GRAPH})
    paths.update({f"graph_extra_{name.removesuffix('.npy')}": TRG / name for name in EXTRA_GRAPH_FILES})
    return paths


def dependency_paths(stage):
    if stage in ("S0", "report"):
        return {}
    if stage == "U":
        return {"constants":W_OUT/"constants.json","pf_constants":W_OUT/"pf_constants.json",
                "graph_cost":W_OUT/"graph/cost_steps.npy",
                **{f"graph_{name}":W_OUT/"graph"/f"{name}.npy" for name in
                   ("observations","raw_s","phase","offsets","neighbor_normalized")},
                **{f"candidate_{name}":W_OUT/"graph"/"candidates"/name for name in
                   ("cand_C_succ.npy","cand_index.npy","cand_onew.npy","cand_succ_index.npy")}}
    if stage == "L0":
        return {"constants":W_OUT/"constants.json","pf_constants": W_OUT / "pf_constants.json",
                **{f"graph_{name}":W_OUT/"graph"/f"{name}.npy" for name in
                   ("observations","raw_s","normalized","phase","offsets")},
                **{f"candidate_{n}": W_OUT / "graph/candidates" / n for n in
                   ("cand_C_succ.npy", "cand_index.npy", "cand_onew.npy", "cand_succ_index.npy")}}
    if stage == "F0":
        return {"labels_summary": W_OUT / "labels/summary.json"}
    if stage.startswith("E0_"):
        step = int(stage.split("_")[1])
        return {"flow": W_OUT / "flow" / f"ema_{step}.msgpack",
                **{f"inverse_{i}": W_OUT / "inverse" / f"seed_{i}.msgpack" for i in range(5)}}
    if stage.startswith("collect_"):
        r = int(stage.split("_")[1])
        flow = W_OUT / ("flow" if r == 1 else f"round_{r-1}/flow") / f"ema_{FLOW_STEPS_BY_ROUND[r-1]}.msgpack"
        return {"flow":flow,"constants":W_OUT/"constants.json","z_ranges":W_OUT/"gates/z_ranges.json",
                **{f"inverse_{i}":W_OUT/"inverse"/f"seed_{i}.msgpack" for i in range(5)}}
    if stage.startswith("graph_"):
        r = int(stage.split("_")[1])
        paths = {}
        for i in range(1, r + 1):
            paths[f"collection_{i}_episodes"] = W_OUT / f"round_{i}/collection/episodes.jsonl"
            paths[f"collection_{i}_meta_post"] = W_OUT / f"round_{i}/collection/meta_post.json"
        if r > 1:
            paths["previous_node_cost"] = W_OUT / f"round_{r-1}/graph/node_cost.npy"
        return paths
    if stage.startswith("table_"):
        folder = W_OUT / f"round_{int(stage.split('_')[1])}/graph"
        return {"cost_steps": folder / "cost_steps.npy", "neighbor_normalized": folder / "neighbor_normalized.npy"}
    if stage == "L0":
        return {"constants": W_OUT / "constants.json", "pf_constants": W_OUT / "pf_constants.json",
                **{f"candidate_{n}": W_OUT / "graph/candidates" / n
                for n in ("cand_C_succ.npy", "cand_index.npy", "cand_onew.npy", "cand_succ_index.npy")}}
    if stage.startswith("L") and stage[1:].isdigit():
        r = int(stage[1:]); folder = W_OUT / f"round_{r}/graph/candidates"
        return {"constants": W_OUT / "constants.json", "pf_constants": W_OUT / "pf_constants.json",
                **{f"graph_{name}":W_OUT/f"round_{r}/graph/{name}.npy" for name in
                   ("observations","raw_s","normalized","phase","offsets")},
                **{f"candidate_{n}": folder / n for n in
                ("cand_C_succ.npy", "cand_index.npy", "cand_onew.npy", "cand_succ_index.npy")}}
    if stage.startswith("F") and stage[1:].isdigit():
        r = int(stage[1:]); label = W_OUT / ("labels" if r == 0 else f"round_{r}/labels")
        paths = {"labels_summary": label / "summary.json"}
        if r:
            previous = W_OUT / ("flow" if r == 1 else f"round_{r-1}/flow") / "training_state.msgpack"
            paths["previous_training_state"] = previous
        return paths
    if stage.startswith("E") and stage[1:].isdigit():
        r = int(stage[1:]); step = FLOW_STEPS_BY_ROUND[r]
        flow = W_OUT / ("flow" if r == 0 else f"round_{r}/flow") / f"ema_{step}.msgpack"
        return {"flow": flow, **{f"inverse_{i}": W_OUT / "inverse" / f"seed_{i}.msgpack" for i in range(5)}}
    raise ValueError(f"unknown stage {stage}")


def dependency_sha256(stage):
    return {key: (sha(path) if Path(path).is_file() else None)
            for key, path in sorted(dependency_paths(stage).items())}


def stage_output(stage):
    if stage == "S0": return str(W_OUT)
    if stage == "U": return str(W_OUT / "checks")
    if stage == "L0": return str(W_OUT / "labels")
    if stage == "F0": return str(W_OUT / "flow")
    if stage.startswith("E0_"): return str(W_OUT / "eval" / stage)
    if stage == "report": return str(REPORT)
    if stage.startswith("collect_"): return str(W_OUT / f"round_{int(stage.split('_')[1])}/collection")
    if stage.startswith("graph_"): return str(W_OUT / f"round_{int(stage.split('_')[1])}/graph")
    if stage.startswith("table_"): return str(W_OUT / f"round_{int(stage.split('_')[1])}/graph/candidates")
    if stage.startswith("L") and stage[1:].isdigit(): return str(W_OUT / f"round_{int(stage[1:])}/labels")
    if stage.startswith("F") and stage[1:].isdigit(): return str(W_OUT / ("flow" if stage == "F0" else f"round_{int(stage[1:])}/flow"))
    if stage.startswith("E") and stage[1:].isdigit(): return str(W_OUT / "eval" / stage)
    return str(LOGS / f"{stage}.result.json")


def _copy_or_verify(source: Path, destination: Path):
    source, destination = Path(source), Path(destination)
    if not source.is_file(): raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or sha(destination) != sha(source):
            raise RuntimeError(f"existing copied file differs: {destination}")
    else:
        shutil.copyfile(source, destination)
    if sha(source) != sha(destination): raise RuntimeError(f"copy sha256 differs: {source} -> {destination}")
    return sha(destination)


def _link_or_verify(source: Path, destination: Path):
    source, destination = Path(source).resolve(), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() != source: raise RuntimeError(f"wrong symlink target: {destination}")
    elif destination.exists():
        raise RuntimeError(f"refusing to replace existing path: {destination}")
    else:
        destination.symlink_to(os.path.relpath(source, destination.parent), target_is_directory=True)
    return {"path": str(destination), "target": str(destination.resolve())}


def _mtime_manifest(roots):
    result = {}
    for root in roots:
        root = Path(root)
        if not root.exists(): continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.is_symlink():
                st = path.stat(); result[str(path.resolve())] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size}
    return result


def _kappa_z(stats):
    import v21gf_transport_data as data
    from v21gf_task import TRANSPORT, goal
    folder = data.graph_dir(0)
    observations = data.array(folder, "observations")
    offsets = data.array(folder, "offsets")
    phase = data.array(folder, "phase")
    rows = data.pair_rows(offsets)
    sigma = np.asarray(stats["sigma_z"], dtype=np.float64)
    values = np.empty(len(rows), dtype=np.float64)
    for lo in range(0, len(rows), 8192):
        rr = rows[lo:lo+8192]
        z_next = goal(TRANSPORT, observations[rr], observations[rr+5], phase[rr],
                      reference_distance=0.10)[0]
        z_same = goal(TRANSPORT, observations[rr], observations[rr], phase[rr],
                      reference_distance=0.10)[0]
        distance = np.linalg.norm((z_next-z_same)/sigma, axis=1)
        good = distance > 1e-8
        values[lo:lo+len(rr)] = np.where(good, 5.0/np.maximum(distance, 1e-300), np.nan)
    excluded = int(np.count_nonzero(~np.isfinite(values)))
    return float(np.nanmedian(values)), excluded, len(rows)


def input_gate():
    paths = input_paths()
    expected = {"constants": EXPECTED_CONSTANTS, "z_ranges": EXPECTED_RANGES}
    expected.update({f"inverse_seed_{i}": digest for i, digest in enumerate(EXPECTED_INVERSE)})
    expected.update({f"graph_{name.removesuffix('.npy').replace('/', '_')}": digest
                     for name, digest in EXPECTED_GRAPH.items()})
    files, missing, mismatches = {}, [], {}
    for key, path in sorted(paths.items()):
        if not path.is_file(): missing.append({"key": key, "path": str(path)}); continue
        digest = sha(path); files[key] = {"path": str(path), "sha256": digest}
        if key in expected and digest != expected[key]: mismatches[key] = {"expected": expected[key], "actual": digest}
    extras = {key: value["sha256"] for key, value in files.items() if key.startswith("graph_extra_")}
    constants = read_json(TRK / "constants.json") if (TRK / "constants.json").is_file() else {}
    if constants and (round(float(constants.get("kappa_T", float("nan"))), 10) != round(6.112545794746638, 10)
                      or round(float(constants.get("perturb_scale", float("nan"))), 10) != round(0.06353098020563494, 10)):
        mismatches["constants_values"] = {"kappa_T": constants.get("kappa_T"), "perturb_scale": constants.get("perturb_scale")}
    branch = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    submodules = subprocess.check_output(["git", "-C", str(ROOT), "submodule", "status"], text=True).splitlines()
    if branch != "v2.1oc": mismatches["branch"] = {"expected": "v2.1oc", "actual": branch}
    try: subprocess.check_call(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", EXPECTED_ANCESTOR, "HEAD"])
    except subprocess.CalledProcessError: mismatches["ancestor"] = EXPECTED_ANCESTOR
    if any(line[:1] in ("+", "-") for line in submodules): mismatches["submodule_pointers"] = submodules
    W_OUT.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    setup = {"graph": _link_or_verify(TRG, W_OUT / "graph"),
             "constants_sha256": _copy_or_verify(TRK / "constants.json", W_OUT / "constants.json"),
             "z_ranges_sha256": _copy_or_verify(TRK / "gates/z_ranges.json", W_OUT / "gates/z_ranges.json"),
             "inverse_sha256": {str(i): _copy_or_verify(TR2 / "inverse" / f"seed_{i}.msgpack",
                                  W_OUT / "inverse" / f"seed_{i}.msgpack") for i in range(5)}}
    if not missing and not mismatches:
        stats = read_json(W_OUT / "constants.json")
        kz, excluded, pair_count = _kappa_z(stats)
        pf = {"kappa_T": float(stats["kappa_T"]), "tau_T": float(stats["tau_T"]),
              "kappa_z": kz, "kappa_z_excluded_d_le_1e-8": excluded, "pair_count": pair_count,
              "epsilon": EPS, "rho": RHO, "inverse_beta": 1.0/BETA, "M": M_SAMPLES,
              "conditions": [list(x) for x in CONDITIONS], "T": T_STEPS, "solver_T": T_STEPS}
        write_json(W_OUT / "pf_constants.json", pf)
    try:
        import jax
        devices=[str(d) for d in jax.devices()]
    except Exception as exc:
        devices=[f"error:{type(exc).__name__}:{exc}"]
    if not any("cuda" in d.lower() or "gpu" in d.lower() for d in devices):
        mismatches["jax_cuda_devices"]={"actual":devices}
    result = {"stage": "S0", "branch": branch, "head": head, "required_ancestor": EXPECTED_ANCESTOR,
              "inputs": files, "extra_graph_sha256": extras, "missing": missing, "mismatches": mismatches,
              "submodules": submodules, "setup": setup, "jax_devices":devices,
              "passed": not missing and not mismatches,
              "protected_mtime": _mtime_manifest(PROTECTED_ROOTS)}
    write_json(LOGS / "S0_gate.json", result)
    if not result["passed"]: raise RuntimeError(f"S0 failed: missing={missing}; mismatches={mismatches}")
    write_json(LOGS / "source_hashes_start.json", {"files": files, "protected_mtime": result["protected_mtime"]})
    return result


_SOLVERS = {}


def _solver_for(iterations):
    iterations = int(iterations)
    if iterations in _SOLVERS: return _SOLVERS[iterations]
    import jax
    import jax.numpy as jnp

    def objective(lam, ga, gz, lin, wz, kt, kz, rho, eps):
        qa = jnp.maximum(jnp.einsum("bi,bij,bj->b", lam, ga, lam), 0.0)
        qz = jnp.maximum(jnp.einsum("bi,bij,bj->b", lam, gz, lam), 0.0)
        return (jnp.sum(lam * lin, axis=1) + kt*jnp.sqrt(qa + eps*eps)
                + wz*kz*jnp.sqrt(qz + eps*eps) + 0.5*rho*jnp.sum(lam*lam, axis=1))

    def project(v, mask):
        active = jnp.sum(mask.astype(jnp.int32), axis=1)
        ordered = jnp.sort(jnp.where(mask, v, -1e9), axis=1)[:, ::-1]
        cumulative = jnp.cumsum(ordered, axis=1)
        ranks = jnp.arange(1, 17, dtype=v.dtype)[None, :]
        condition = (ordered - (cumulative - 1.0)/ranks > 0.0) & (active[:, None] >= ranks.astype(jnp.int32))
        rho_idx = jnp.maximum(jnp.max(jnp.where(condition, jnp.broadcast_to(ranks, condition.shape), 0.0), axis=1), 1).astype(jnp.int32)
        theta = (jnp.take_along_axis(cumulative, (rho_idx-1)[:, None], axis=1)[:, 0]-1.0)/rho_idx
        return jnp.where(mask, jnp.maximum(v-theta[:, None], 0.0), 0.0)

    @jax.jit
    def solve(ga, gz, lin, wz, mask, kt, kz, rho, eps):
        diag_a = jnp.diagonal(ga, axis1=1, axis2=2)
        diag_z = jnp.diagonal(gz, axis1=1, axis2=2)
        vertex_values = (lin + kt*jnp.sqrt(jnp.maximum(diag_a, 0.0)+eps*eps)
                         + wz[:, None]*kz*jnp.sqrt(jnp.maximum(diag_z, 0.0)+eps*eps) + 0.5*rho)
        vertex_values = jnp.where(mask, vertex_values, jnp.inf)
        chosen = jnp.argmin(vertex_values, axis=1)
        x0 = jax.nn.one_hot(chosen, 16, dtype=ga.dtype)
        start_value = objective(x0, ga, gz, lin, wz, kt, kz, rho, eps)
        initial = (x0, x0, jnp.ones_like(wz), jnp.ones_like(wz), x0, start_value,
                   jnp.zeros_like(chosen, dtype=jnp.int32))

        def body(step, carry):
            x, y, t, lipschitz, best, best_value, best_step = carry
            ya = jnp.einsum("bij,bj->bi", ga, y)
            yz = jnp.einsum("bij,bj->bi", gz, y)
            qa = jnp.maximum(jnp.sum(y*ya, axis=1), 0.0)
            qz = jnp.maximum(jnp.sum(y*yz, axis=1), 0.0)
            grad = (lin + kt*ya/jnp.sqrt(qa[:, None]+eps*eps)
                    + (wz*kz)[:, None]*yz/jnp.sqrt(qz[:, None]+eps*eps) + rho*y)
            candidate = project(y-grad/lipschitz[:, None], mask)
            jy = objective(y, ga, gz, lin, wz, kt, kz, rho, eps)
            jc = objective(candidate, ga, gz, lin, wz, kt, kz, rho, eps)
            delta = candidate-y
            rhs = jy + jnp.sum(grad*delta, axis=1) + 0.5*lipschitz*jnp.sum(delta*delta, axis=1) + 1e-7
            accepted = jc <= rhs
            jx = objective(x, ga, gz, lin, wz, kt, kz, rho, eps)
            restart = accepted & (jc > jx)
            next_t_raw = 0.5*(1.0+jnp.sqrt(1.0+4.0*t*t))
            momentum = (t-1.0)/next_t_raw
            extrapolated = candidate + momentum[:, None]*(candidate-x)
            x_next = jnp.where(accepted[:, None], candidate, x)
            y_candidate = jnp.where(restart[:, None], candidate, extrapolated)
            y_next = jnp.where(accepted[:, None], y_candidate, y)
            t_next = jnp.where(accepted, jnp.where(restart, 1.0, next_t_raw), t)
            l_next = jnp.where(accepted, jnp.maximum(0.9*lipschitz, 1e-3), 2.0*lipschitz)
            improve = accepted & (jc < best_value)
            best_next = jnp.where(improve[:, None], candidate, best)
            best_value_next = jnp.where(improve, jc, best_value)
            best_step_next = jnp.where(improve, step+1, best_step)
            return x_next, y_next, t_next, l_next, best_next, best_value_next, best_step_next

        _, _, _, last_l, best, best_value, best_step = jax.lax.fori_loop(0, iterations, body, initial)
        return best, best_value, last_l, best_step, start_value

    _SOLVERS[iterations] = solve
    return solve


def solve_batch(ga, gz, lin, wz, mask, *, kappa_t, kappa_z, rho=RHO, eps=EPS, iterations=None):
    import jax.numpy as jnp
    count = T_STEPS if iterations is None else int(iterations)
    arrays = [np.asarray(ga, dtype=np.float32), np.asarray(gz, dtype=np.float32),
              np.asarray(lin, dtype=np.float32), np.asarray(wz, dtype=np.float32),
              np.asarray(mask, dtype=bool)]
    if arrays[0].ndim != 3 or arrays[0].shape[1:] != (16, 16):
        raise ValueError(f"G_A must be [B,16,16], got {arrays[0].shape}")
    if arrays[1].shape != arrays[0].shape or arrays[2].shape != arrays[0].shape[:1]+(16,) or arrays[3].shape != arrays[0].shape[:1] or arrays[4].shape != arrays[2].shape:
        raise ValueError("solve_batch input shapes disagree")
    if np.any(arrays[4].sum(axis=1) == 0): raise ValueError("simplex mask has an empty row")
    result = _solver_for(count)(*(jnp.asarray(a) for a in arrays), np.float32(kappa_t), np.float32(kappa_z),
                                np.float32(rho), np.float32(eps))
    return tuple(np.asarray(x) for x in result)


def _np_objective(lam, ga, gz, lin, wz, kt, kz, rho, eps):
    qa = max(float(lam @ ga @ lam), 0.0); qz = max(float(lam @ gz @ lam), 0.0)
    return float(lin @ lam + kt*math.sqrt(qa+eps*eps)+wz*kz*math.sqrt(qz+eps*eps)+0.5*rho*(lam@lam))


def _np_gradient(lam, ga, gz, lin, wz, kt, kz, rho, eps):
    qa = max(float(lam @ ga @ lam), 0.0); qz = max(float(lam @ gz @ lam), 0.0)
    return (lin + kt*(ga@lam)/math.sqrt(qa+eps*eps)
            + wz*kz*(gz@lam)/math.sqrt(qz+eps*eps) + rho*lam)


def _episode_ids(offsets, rows):
    return np.searchsorted(np.asarray(offsets), np.asarray(rows), side="right") - 1


def _batched_goals(observation, rows1, rows2, closed, all_observations, stats):
    import v21gf_transport_data as data
    from v21gf_task import TRANSPORT, goal
    count, width = rows1.shape
    obs = np.broadcast_to(np.asarray(observation)[:, None, :], (count, width, OBS_DIM)).reshape(-1, OBS_DIM)
    phase = np.broadcast_to(np.asarray(closed)[:, None, :], (count, width, 2)).reshape(-1, 2)
    z1 = goal(TRANSPORT, obs, all_observations[np.asarray(rows1).reshape(-1)], phase,
              reference_distance=0.10)[0]
    z2 = goal(TRANSPORT, obs, all_observations[np.asarray(rows2).reshape(-1)], phase,
              reference_distance=0.10)[0]
    return (np.asarray(z1, dtype=np.float32).reshape(count, width, GOAL_DIM),
            np.asarray(z2, dtype=np.float32).reshape(count, width, GOAL_DIM),
            np.asarray(data.normalize(z1, stats, "z"), dtype=np.float32).reshape(count, width, GOAL_DIM),
            np.asarray(data.normalize(z2, stats, "z"), dtype=np.float32).reshape(count, width, GOAL_DIM))


def _gram_rows(values, mask):
    value = np.asarray(values, dtype=np.float32)
    gram = np.einsum("bpd,bqd->bpq", value, value, optimize=True, dtype=np.float32)
    return np.where(mask[:, :, None] & mask[:, None, :], gram, 0.0).astype(np.float32)


def make_labels(round_id):
    """Create P_lambda posterior MAP and perturb-and-MAP labels."""
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state
    transport, data, _, _ = _assert_workspace()
    r = int(round_id)
    folder = data.graph_dir(r)
    destination = W_OUT / ("labels" if r == 0 else f"round_{r}/labels")
    tmp = destination / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    constants = read_json(W_OUT / "constants.json")
    pf = read_json(W_OUT / "pf_constants.json")
    observations, raw_s, normalized, phase, offsets = [
        data.array(folder, name) for name in ("observations", "raw_s", "normalized", "phase", "offsets")]
    n = len(observations)
    n0 = len(data.array(data.graph_dir(0), "observations"))
    table = transport.table_for(r)
    mu_p, sigma_p = np.asarray(constants["mu_p"], np.float64), np.asarray(constants["sigma_p_dim"], np.float64)
    perturb_scale = float(constants["perturb_scale"])
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    rngs[2].normal(0.0, perturb_scale, size=(n0, 39))
    capacity = 3*n
    output = {
        "states": data.allocate(destination, "states", (capacity, STATE_DIM)),
        "source_ids": data.allocate(destination, "source_ids", (capacity, 2), "int32"),
        "valid": data.allocate(destination, "valid", (capacity,), "bool"),
        "mprev": data.allocate(destination, "mprev", (capacity,), "uint8"),
        "zprev": data.allocate(destination, "zprev", (capacity, 6, GOAL_DIM)),
        "targets": data.allocate(destination, "targets", (capacity, 6, 4, 2*GOAL_DIM)),
        "lambda_stats": data.allocate(destination, "lambda_stats", (capacity, 6, 4, 3)),
    }
    specs = {"idx": ((n,16),"int32"), "mask": ((n,16),"bool"), "cost": ((n,16),"float32"),
        "z1": ((n,16,16),"float32"), "z2": ((n,16,16),"float32"), "ga": ((n,16,16),"float32"),
        "obs": ((n,OBS_DIM),"float32"), "state": ((n,STATE_DIM),"float32"), "valid": ((n,),"bool"),
        "nearest": ((n,),"float32"), "other": ((n,16),"bool"), "lam": ((n,6,16),"float32"),
        "map_abs": ((n,6,28),"float64")}
    temps = [{key: np.lib.format.open_memmap(tmp/f"v{v}_{key}.npy", mode="w+", dtype=dtype, shape=shape)
              for key,(shape,dtype) in specs.items()} for v in range(3)]
    started = time.perf_counter()
    for v, rng in enumerate(rngs):
        a = temps[v]
        for lo in range(0,n,4096):
            hi = min(n,lo+4096)
            o = np.asarray(observations[lo:hi], dtype=np.float64).copy()
            if rng is None:
                raw = np.asarray(raw_s[lo:hi,:85], dtype=np.float32)
                state = np.asarray(normalized[lo:hi], dtype=np.float32)
            else:
                p = (o[:,:39]-mu_p)/sigma_p
                p += rng.normal(0.0, perturb_scale, size=p.shape)
                o[:,:39] = p*sigma_p+mu_p
                raw = raw_state(TRANSPORT,o).astype(np.float32)
                state = data.normalize(np.column_stack((raw,raw_s[lo:hi,85:])),constants,"s")
            q = data.normalize(raw,constants,"T")
            result = query_candidates(q,table,constants["tau_T"],constants["kappa_T"])
            pos = np.asarray(result.idx16,dtype=np.int64)
            mask = np.asarray(result.in_E,dtype=bool)
            cand = np.asarray(table.cand_index[pos],dtype=np.int64)
            succ = np.asarray(table.cand_succ_index[pos],dtype=np.int64)
            eps = _episode_ids(offsets,cand)
            future = np.minimum(cand+10,np.asarray(offsets)[eps+1]-1)
            flat = np.flatnonzero(mask.reshape(-1))
            zn1=np.zeros((len(mask)*16,16),np.float32); zn2=np.zeros_like(zn1)
            if len(flat):
                rr,pp=np.divmod(flat,16)
                _,_,z1n,z2n=_batched_goals(o[rr],succ[rr,pp][:,None],future[rr,pp][:,None],
                                           np.asarray(phase[lo:hi])[rr],observations,constants)
                zn1[flat]=z1n[:,0]; zn2[flat]=z2n[:,0]
            zn1=zn1.reshape(-1,16,16); zn2=zn2.reshape(-1,16,16)
            actions=np.asarray(table.cand_onew[pos],dtype=np.float32)
            delta=actions-np.asarray(q,dtype=np.float32)[:,None,:]
            ga=np.einsum("bpd,bqd->bpq",delta,delta,optimize=True,dtype=np.float32)
            ga=np.where(mask[:,:,None]&mask[:,None,:],ga,0.0)
            a["idx"][lo:hi]=pos.astype(np.int32); a["mask"][lo:hi]=mask
            a["cost"][lo:hi]=np.where(mask,5.0+table.cand_C_succ[pos],0.0).astype(np.float32)
            a["z1"][lo:hi]=zn1; a["z2"][lo:hi]=zn2; a["ga"][lo:hi]=ga
            a["obs"][lo:hi]=o.astype(np.float32); a["state"][lo:hi]=state
            a["valid"][lo:hi]=np.asarray(result.E_size)>0
            a["nearest"][lo:hi]=np.asarray(result.nearest_dist,dtype=np.float32)
            a["other"][lo:hi]=(_episode_ids(offsets,cand)!=_episode_ids(offsets,cand[:,0])[:,None])&mask
        for value in a.values(): value.flush()
        print(f"labels round={r} queried variant={v} rows={n} elapsed={time.perf_counter()-started:.1f}s",flush=True)

    base_valid=np.asarray(temps[0]["valid"])
    row=np.arange(n,dtype=np.int64)
    ep=_episode_ids(offsets,row); starts=np.asarray(offsets)[ep]
    prev=row-5; safe_prev=np.maximum(prev,0)
    mprev=(row-starts>=5)&base_valid[safe_prev]
    solver_jdiff,solver_l=[],[]
    for k,(alpha,eta) in enumerate(CONDITIONS):
        base=temps[0]; store=base["map_abs"][:,k,:]; store[:]=0.0
        if eta==0:
            groups=[np.flatnonzero(base_valid)]
        else:
            bucket=(row-starts)//5
            groups=[np.flatnonzero(base_valid&(bucket==b)) for b in range(int(bucket.max())+1)]
        for group in groups:
            for offset in range(0,len(group),LABEL_BLOCK):
                ids=group[offset:offset+LABEL_BLOCK]
                if not len(ids): continue
                mp=mprev[ids]
                zp=np.zeros((len(ids),16),np.float32)
                if eta and np.any(mp):
                    prior=store[prev[ids[mp]]]
                    zp[mp]=_from_abs(base["obs"][ids[mp]],prior,constants).astype(np.float32)
                z1=np.asarray(base["z1"][ids]); mask=np.asarray(base["mask"][ids])
                gz=_gram_rows(z1-zp[:,None,:],mask) if eta else np.zeros((len(ids),16,16),np.float32)
                lam,jv,last_l,best_step,start_j=solve_batch(base["ga"][ids],gz,alpha*base["cost"][ids],
                    eta*mp.astype(np.float32),mask,kappa_t=pf["kappa_T"],kappa_z=pf["kappa_z"],
                    rho=pf["rho"],eps=pf["epsilon"])
                solver_jdiff.append(np.asarray(jv-start_j,np.float32)); solver_l.append(np.asarray(last_l,np.float32))
                z2bar=np.einsum("bp,bpd->bd",lam,base["z2"][ids],optimize=True)
                z2raw=z2bar*np.asarray(constants["sigma_z"])+np.asarray(constants["mu_z"])
                store[ids]=_to_abs(base["obs"][ids],z2raw)
                base["lam"][ids,k]=lam
        store.flush()
        print(f"labels round={r} MAP condition={k}",flush=True)

    diagnostic_batches = {}
    for v in range(3):
        a=temps[v]; sl=slice(v*n,(v+1)*n)
        output["states"][sl]=a["state"]
        output["source_ids"][sl,0]=row.astype(np.int32)
        output["source_ids"][sl,1]=v
        output["valid"][sl]=a["valid"]
        output["mprev"][sl]=mprev.astype(np.uint8)
        for k,(_,eta) in enumerate(CONDITIONS):
            zprev=np.zeros((n,16),np.float32)
            if np.any(mprev):
                prior=temps[0]["map_abs"][prev[mprev],k]
                zprev[mprev]=_from_abs(a["obs"][mprev],prior,constants).astype(np.float32)
            output["zprev"][sl,k]=zprev
        streams={(k,m):np.random.default_rng([r,v,k,m]) for k in range(6) for m in range(1,4)}
        for lo in range(0,n,LABEL_BLOCK):
            hi=min(n,lo+LABEL_BLOCK)
            valid_block=np.asarray(a["valid"][lo:hi],bool)
            ids=np.flatnonzero(valid_block)+lo
            if not len(ids):
                for k in range(6):
                    for m in range(1,4):
                        streams[(k,m)].uniform(1e-12,1.0,size=(hi-lo,16))
                continue
            b=len(ids); mask=np.asarray(a["mask"][ids],bool); ga=np.asarray(a["ga"][ids],np.float32)
            z1=np.asarray(a["z1"][ids],np.float32); z2=np.asarray(a["z2"][ids],np.float32)
            cost=np.asarray(a["cost"][ids],np.float32); o=np.asarray(a["obs"][ids],np.float64)
            mp=mprev[ids].astype(np.float32)
            gz_by_k=[]; zprev_by_k=[]
            for k,(alpha,eta) in enumerate(CONDITIONS):
                zp=np.zeros((b,16),np.float32)
                if eta and np.any(mp):
                    prior=temps[0]["map_abs"][prev[ids],k]
                    use=mp.astype(bool)
                    zp[use]=_from_abs(o[use],prior[use],constants).astype(np.float32)
                zprev_by_k.append(zp)
                gz_by_k.append(_gram_rows(z1-zp[:,None,:],mask) if eta else
                               np.zeros((b,16,16),np.float32))
            gz=np.repeat(np.stack(gz_by_k,axis=1)[:,:,None,:,:],4,axis=2).reshape(b*24,16,16)
            noise=np.zeros((b,6,4,16),np.float32)
            for k in range(6):
                for m in range(1,4):
                    u=streams[(k,m)].uniform(1e-12,1.0,size=(hi-lo,16))
                    g=-np.log(-np.log(u)).astype(np.float32)
                    g[~np.asarray(a["mask"][lo:hi],bool)]=0.0
                    g=g[valid_block]
                    noise[:,k,m]=g
            alpha=np.asarray([item[0] for item in CONDITIONS],np.float32)
            eta=np.asarray([item[1] for item in CONDITIONS],np.float32)
            linear=alpha[None,:,None,None]*cost[:,None,None,:]+noise
            wz=eta[None,:,None]*mp[:,None,None]
            lam,jval,last_l,best_step,start_j=solve_batch(
                np.broadcast_to(ga[:,None,None,:,:],(b,6,4,16,16)).reshape(-1,16,16),
                gz,linear.reshape(-1,16),np.broadcast_to(wz,(b,6,4)).reshape(-1),
                np.broadcast_to(mask[:,None,None,:],(b,6,4,16)).reshape(-1,16),
                kappa_t=pf["kappa_T"],kappa_z=pf["kappa_z"],rho=pf["rho"],eps=pf["epsilon"])
            lam=lam.reshape(b,6,4,16)
            y1=np.einsum("bkmp,bpd->bkmd",lam,z1,optimize=True)
            y2=np.einsum("bkmp,bpd->bkmd",lam,z2,optimize=True)
            targets=np.concatenate((y1,y2),axis=-1).astype(np.float32)
            rows_out=v*n+ids
            output["targets"][rows_out]=targets
            solver_jdiff.append(np.asarray(jval-start_j,np.float32))
            solver_l.append(np.asarray(last_l,np.float32))
            other=np.asarray(a["other"][ids],bool)
            src_num=np.sqrt(np.maximum(np.einsum("bi,bij,bj->b",lam[:,0,0],ga,lam[:,0,0]),0.0))
            nearest=np.asarray(a["nearest"][ids],np.float32)
            y_norm=np.linalg.norm(y1[:,0,0],axis=1)
            for k in range(6):
                for m in range(4):
                    lm=lam[:,k,m]
                    other_mass=np.sum(lm*other,axis=1)
                    output["lambda_stats"][rows_out,k,m,:]=np.column_stack(
                        (np.max(lm,axis=1),np.sum(lm>=1e-3,axis=1),other_mass))
                l0=lam[:,k,0]
                diagnostic_batches.setdefault((v,k),[]).append({
                    "ids":ids.copy(),"lambda":l0.copy(),
                    "other":np.sum(l0*other,axis=1),
                    "source":np.sqrt(np.maximum(np.einsum("bi,bij,bj->b",l0,ga,l0),0.0)),
                    "nearest":nearest.copy(),
                    "y_norm":np.linalg.norm(y1[:,k,0],axis=1),"mprev":mp.copy()})
        print(f"labels round={r} solved variant={v} valid={int(np.count_nonzero(a['valid']))}",flush=True)

    diagnostics={}
    for (v,k),batches in diagnostic_batches.items():
        all_values={name:np.concatenate([b[name] for b in batches],axis=0)
                    for name in ("ids","lambda","other","source","nearest","y_norm","mprev")}
        for split,select in (("offline",all_values["ids"]<n0),("online",all_values["ids"]>=n0)):
            if not np.any(select): continue
            lm=all_values["lambda"][select]; other=all_values["other"][select]
            src=all_values["source"][select]; nearest=all_values["nearest"][select]
            yn=all_values["y_norm"][select]; mp=all_values["mprev"][select]
            diagnostics[f"variant_{v}_{split}_k{k}"]={
                "valid_rows":int(len(lm)),"is_vertex_fraction":float(np.mean(np.max(lm,axis=1)>=0.999)),
                "support_p50_p90":np.percentile(np.sum(lm>=1e-3,axis=1),[50,90]).tolist(),
                "other_demo_mass_mean":float(np.mean(other)),
                "source_ratio_p50":float(np.median(src/np.maximum(nearest,1e-12))),
                "ybar1_norm_p50_p90":np.percentile(yn,[50,90]).tolist(),
                "mprev_fraction":float(np.mean(mp))}
    import v21gf_learning as learning
    target_head=np.asarray(output["targets"][:min(256,capacity)],dtype=np.float32)
    goal_path_max=learning.roundtrip(target_head.reshape(-1,16),constants["mu_z"],constants["sigma_z"])
    if goal_path_max>1e-5: raise RuntimeError(f"goal path roundtrip={goal_path_max}")
    for value in output.values(): value.flush()
    hashes={f"{key}.npy":sha(destination/f"{key}.npy") for key in output}
    jdiff=np.concatenate(solver_jdiff) if solver_jdiff else np.asarray([0.0])
    last_l=np.concatenate(solver_l) if solver_l else np.asarray([0.0])
    summary={"round":r,"rows":capacity,"source_rows":n,"offline_rows":n0,
        "online_row_count":max(0,n-n0),
        "valid_by_variant":[int(np.count_nonzero(temps[v]["valid"])) for v in range(3)],
        "diagnostics":diagnostics,
        "solver":{"J_minus_start_p50":float(np.percentile(jdiff,50)),
                  "J_minus_start_max":float(np.max(jdiff)),
                  "last_L_p50_p99":np.percentile(last_l,[50,99]).tolist(),
                  "problems":int(len(jdiff))},
        "goal_path_max":float(goal_path_max),"array_sha256":hashes,
        "seconds":float(time.perf_counter()-started),"solver_T":T_STEPS}
    write_json(destination/"summary.json",summary)
    del temps
    shutil.rmtree(tmp,ignore_errors=True)
    print(f"labels round={r} complete seconds={summary['seconds']:.1f}",flush=True)
    return summary


def _episode_ids(offsets, rows):
    return np.searchsorted(np.asarray(offsets), np.asarray(rows), side="right") - 1


def _batched_goals(observation, rows1, rows2, closed, all_observations, stats):
    """Vectorized raw goals and their frozen normalized coordinates."""
    import v21gf_transport_data as data
    from v21gf_task import TRANSPORT, goal
    count, width = rows1.shape
    obs = np.broadcast_to(np.asarray(observation)[:, None, :], (count, width, OBS_DIM)).reshape(-1, OBS_DIM)
    phase = np.broadcast_to(np.asarray(closed)[:, None, :], (count, width, 2)).reshape(-1, 2)
    z1 = goal(TRANSPORT, obs, all_observations[np.asarray(rows1).reshape(-1)], phase,
              reference_distance=0.10)[0]
    z2 = goal(TRANSPORT, obs, all_observations[np.asarray(rows2).reshape(-1)], phase,
              reference_distance=0.10)[0]
    return (np.asarray(z1, dtype=np.float32).reshape(count, width, GOAL_DIM),
            np.asarray(z2, dtype=np.float32).reshape(count, width, GOAL_DIM),
            np.asarray(data.normalize(z1, stats, "z"), dtype=np.float32).reshape(count, width, GOAL_DIM),
            np.asarray(data.normalize(z2, stats, "z"), dtype=np.float32).reshape(count, width, GOAL_DIM))


def _gram_rows(values, mask):
    v = np.asarray(values, dtype=np.float32)
    gram = np.einsum("bpd,bqd->bpq", v, v, optimize=True, dtype=np.float32)
    return np.where(mask[:, :, None] & mask[:, None, :], gram, 0.0).astype(np.float32)


def _absolute_targets(observation, zbar, stats):
    raw = np.asarray(zbar, dtype=np.float64) * np.asarray(stats["sigma_z"], dtype=np.float64) + np.asarray(stats["mu_z"], dtype=np.float64)
    return _to_abs(observation, raw)


def make_labels(round_id):
    """Build posterior-MAP and perturb-and-MAP labels into float32 memmaps."""
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state

    transport, data, _, _ = _assert_workspace()
    r = int(round_id)
    folder = data.graph_dir(r)
    destination = W_OUT / ("labels" if r == 0 else f"round_{r}/labels")
    tmp = destination / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    constants = read_json(W_OUT / "constants.json")
    pf = read_json(W_OUT / "pf_constants.json")
    stats = constants
    observations, raw_s, normalized, phase, offsets = [data.array(folder, name) for name in
        ("observations", "raw_s", "normalized", "phase", "offsets")]
    n = len(observations)
    n0 = len(data.array(data.graph_dir(0), "observations"))
    table = transport.table_for(r)
    if len(table) == 0:
        raise RuntimeError(f"round {r} candidate table is empty")
    # Fixed perturbation streams exactly match v21gf_tro.relabel_short_round.
    mu_p = np.asarray(constants["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(constants["sigma_p_dim"], dtype=np.float64)
    perturb_scale = float(constants["perturb_scale"])
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    rngs[2].normal(0.0, perturb_scale, size=(n0, 39))
    capacity = 3 * n
    output = {
        "states": data.allocate(destination, "states", (capacity, STATE_DIM)),
        "source_ids": data.allocate(destination, "source_ids", (capacity, 2), "int32"),
        "valid": data.allocate(destination, "valid", (capacity,), "bool"),
        "mprev": data.allocate(destination, "mprev", (capacity,), "uint8"),
        "zprev": data.allocate(destination, "zprev", (capacity, 6, GOAL_DIM)),
        "targets": data.allocate(destination, "targets", (capacity, 6, 4, 2*GOAL_DIM)),
        "lambda_stats": data.allocate(destination, "lambda_stats", (capacity, 6, 4, 3)),
    }
    # Candidate-query intermediates are disk backed; no 3N candidate tensor is resident.
    tmp_arrays = {}
    for variant in range(3):
        specs = {"idx": ((n, 16), "int32"), "mask": ((n, 16), "bool"),
                 "cost": ((n, 16), "float32"), "z1": ((n, 16, 16), "float32"),
                 "z2": ((n, 16, 16), "float32"), "ga": ((n, 16, 16), "float32"),
                 "obs": ((n, OBS_DIM), "float32"), "state": ((n, STATE_DIM), "float32"),
                 "valid": ((n,), "bool"), "nearest": ((n,), "float32"),
                 "other": ((n, 16), "bool"), "lam": ((n, 6, 16), "float32"),
                 "map_target": ((n, 6, 32), "float32"), "map_abs": ((n, 6, 28), "float64")}
        tmp_arrays[variant] = {key: np.lib.format.open_memmap(tmp / f"v{variant}_{key}.npy", mode="w+",
                          dtype=dtype, shape=shape) for key, (shape, dtype) in specs.items()}

    started = time.perf_counter()
    for variant, rng in enumerate(rngs):
        a = tmp_arrays[variant]
        for lo in range(0, n, 4096):
            hi = min(lo + 4096, n)
            obs_block = np.asarray(observations[lo:hi], dtype=np.float64).copy()
            if rng is not None:
                p = (obs_block[:, :39] - mu_p) / sigma_p
                p += rng.normal(0.0, perturb_scale, size=p.shape)
                obs_block[:, :39] = p * sigma_p + mu_p
                raw = raw_state(TRANSPORT, obs_block).astype(np.float32)
                state = data.normalize(np.column_stack((raw, raw_s[lo:hi, 85:])), stats, "s")
            else:
                raw = np.asarray(raw_s[lo:hi, :85], dtype=np.float32)
                state = np.asarray(normalized[lo:hi], dtype=np.float32)
            query = data.normalize(raw, stats, "T")
            result = query_candidates(query, table, stats["tau_T"], stats["kappa_T"])
            positions = np.asarray(result.idx16, dtype=np.int64)
            mask = np.asarray(result.in_E, dtype=bool)
            candidate_rows = np.asarray(table.cand_index[positions], dtype=np.int64)
            successor_rows = np.asarray(table.cand_succ_index[positions], dtype=np.int64)
            future_rows = np.minimum(candidate_rows + 10,
                np.asarray(offsets)[_episode_ids(offsets, candidate_rows)+1] - 1)
            # Compute goals for valid candidates only, then scatter into zeroed blocks.
            flat_mask = mask.reshape(-1)
            valid_flat = np.flatnonzero(flat_mask)
            z1n = np.zeros((len(flat_mask), GOAL_DIM), dtype=np.float32)
            z2n = np.zeros_like(z1n)
            if len(valid_flat):
                qrow, pos = np.divmod(valid_flat, 16)
                closed = np.asarray(phase[lo:hi])[qrow]
                _, _, zn1, zn2 = _batched_goals(obs_block[qrow], successor_rows[qrow, pos][:, None],
                    future_rows[qrow, pos][:, None], closed, observations, stats)
                z1n[valid_flat] = zn1[:, 0]
                z2n[valid_flat] = zn2[:, 0]
            z1n = z1n.reshape(-1, 16, 16); z2n = z2n.reshape(-1, 16, 16)
            actions = np.asarray(table.cand_onew[positions], dtype=np.float32)
            d_action = actions - np.asarray(query, dtype=np.float32)[:, None, :]
            ga = np.einsum("bpd,bqd->bpq", d_action, d_action, optimize=True, dtype=np.float32)
            ga = np.where(mask[:, :, None] & mask[:, None, :], ga, 0.0)
            nearest_demo = _episode_ids(offsets, candidate_rows[:, 0])
            other = _episode_ids(offsets, candidate_rows) != nearest_demo[:, None]
            a["idx"][lo:hi] = positions.astype(np.int32)
            a["mask"][lo:hi] = mask
            a["cost"][lo:hi] = np.where(mask, 5.0 + table.cand_C_succ[positions], 0.0).astype(np.float32)
            a["z1"][lo:hi] = z1n; a["z2"][lo:hi] = z2n
            a["ga"][lo:hi] = ga.astype(np.float32)
            a["obs"][lo:hi] = obs_block.astype(np.float32)
            a["state"][lo:hi] = state
            a["valid"][lo:hi] = np.asarray(result.E_size) > 0
            a["nearest"][lo:hi] = np.asarray(result.nearest_dist, dtype=np.float32)
            a["other"][lo:hi] = other & mask
        for value in a.values(): value.flush()
        print(f"labels round={r} variant={variant} query_rows={n} elapsed={time.perf_counter()-started:.1f}s", flush=True)

    base_valid = np.asarray(tmp_arrays[0]["valid"])
    row_ids = np.arange(n, dtype=np.int64)
    ep_ids = _episode_ids(offsets, row_ids)
    episode_starts = np.asarray(offsets)[ep_ids]
    prev_ids = row_ids - 5
    has_prev = row_ids - episode_starts >= 5
    safe_prev = np.maximum(prev_ids, 0)
    mprev_base = has_prev & base_valid[safe_prev]
    # Build the deterministic MAP absolute-goal chain for all six conditions.
    for k, (alpha, eta) in enumerate(CONDITIONS):
        a = tmp_arrays[0]
        tstore = a["map_abs"][:, k, :]
        tstore[:] = 0.0
        if eta == 0.0:
            groups = [np.flatnonzero(base_valid)]
        else:
            buckets = (row_ids - episode_starts) // 5
            groups = [np.flatnonzero(base_valid & (buckets == b)) for b in range(int(buckets.max()) + 1)]
        for group in groups:
            for lo in range(0, len(group), LABEL_BLOCK):
                ids = group[lo:lo+LABEL_BLOCK]
                if not len(ids): continue
                mm = mprev_base[ids]
                if eta and np.any(mm):
                    prev_abs = a["map_abs"][safe_prev[ids], k]
                    zp = np.zeros((len(ids), GOAL_DIM), dtype=np.float32)
                    zp[mm] = _from_abs(a["obs"][ids[mm]], prev_abs[mm], stats).astype(np.float32)
                else:
                    zp = np.zeros((len(ids), GOAL_DIM), dtype=np.float32)
                z1 = np.asarray(a["z1"][ids]); mask = np.asarray(a["mask"][ids])
                diff = z1 - zp[:, None, :]
                gz = _gram_rows(diff, mask) if eta else np.zeros((len(ids), 16, 16), dtype=np.float32)
                lam, jval, last_l, best_step, start_j = solve_batch(
                    a["ga"][ids], gz, alpha*a["cost"][ids], eta*mm.astype(np.float32), mask,
                    kappa_t=pf["kappa_T"], kappa_z=pf["kappa_z"], rho=pf["rho"], eps=pf["epsilon"])
                z2bar = np.einsum("bp,bpd->bd", lam, a["z2"][ids], optimize=True)
                tstore[ids] = _to_abs(a["obs"][ids], z2bar*np.asarray(stats["sigma_z"])+np.asarray(stats["mu_z"]))
                a["lam"][ids, k] = lam
                a["map_target"][ids, k] = np.concatenate((
                    np.einsum("bp,bpd->bd", lam, a["z1"][ids], optimize=True), z2bar), axis=1)
        tstore.flush()
        print(f"labels round={r} MAP k={k} eta={eta:g}", flush=True)


def _to_abs(observation, z):
    from scipy.spatial.transform import Rotation
    from v21gf_task import TRANSPORT, quat_to_mat
    o = np.asarray(observation, dtype=np.float64).reshape(-1, OBS_DIM)
    value = np.asarray(z, dtype=np.float64).reshape(-1, GOAL_DIM)
    if len(o) == 1 and len(value) > 1: o = np.broadcast_to(o, (len(value), OBS_DIM))
    if len(value) == 1 and len(o) > 1: value = np.broadcast_to(value, (len(o), GOAL_DIM))
    out = np.empty((len(value), 28), dtype=np.float64)
    for a, arm in enumerate(TRANSPORT.arms):
        off = 8*a; to = 14*a
        out[:, to:to+3] = o[:, arm.position] + value[:, off:off+3]
        current = quat_to_mat(o[:, arm.quaternion], arm.order)
        delta = Rotation.from_rotvec(value[:, off+3:off+6]).as_matrix()
        out[:, to+3:to+12] = (delta @ current).reshape(-1, 9)
        out[:, to+12:to+14] = value[:, off+6:off+8]
    return out[0] if len(out) == 1 else out


def _from_abs(observation, absolute, stats, *, normalize=True):
    from scipy.spatial.transform import Rotation
    from v21gf_task import TRANSPORT, quat_to_mat
    o = np.asarray(observation, dtype=np.float64).reshape(-1, OBS_DIM)
    target = np.asarray(absolute, dtype=np.float64).reshape(-1, 28)
    if len(o) == 1 and len(target) > 1: o = np.broadcast_to(o, (len(target), OBS_DIM))
    if len(target) == 1 and len(o) > 1: target = np.broadcast_to(target, (len(o), 28))
    raw = np.empty((len(target), GOAL_DIM), dtype=np.float64)
    for a, arm in enumerate(TRANSPORT.arms):
        off = 8*a; to = 14*a
        raw[:, off:off+3] = target[:, to:to+3] - o[:, arm.position]
        re = quat_to_mat(o[:, arm.quaternion], arm.order)
        rw = target[:, to+3:to+12].reshape(-1, 3, 3)
        raw[:, off+3:off+6] = Rotation.from_matrix(rw @ re.transpose(0, 2, 1)).as_rotvec()
        raw[:, off+6:off+8] = target[:, to+12:to+14]
    value = ((raw-np.asarray(stats["mu_z"], dtype=np.float64))/np.asarray(stats["sigma_z"], dtype=np.float64)
             if normalize else raw)
    return value[0] if len(value) == 1 else value


def unit_tests():
    failures, metrics = [], {}
    zero = np.zeros((1,16,16), dtype=np.float32)
    mask = np.zeros((1,16), dtype=bool); mask[0,:3] = True
    ga = zero.copy(); gz = zero.copy()
    c = np.zeros((1,16), dtype=np.float32); c[0,:3] = [3,1,2]
    lam, *_ = solve_batch(ga,gz,c,np.zeros(1),mask,kappa_t=0,kappa_z=0,rho=0)
    metrics["U1"] = {"lambda": lam[0,:3].tolist(), "max_error": float(np.max(np.abs(lam[0,:3]-[0,1,0])))}
    if metrics["U1"]["max_error"] > 1e-4: failures.append("U1")

    rng = np.random.default_rng(0)
    A = rng.normal(size=(3,5)); q = 0.3*A[0]+0.7*A[1]; D = A-q
    ga2 = np.zeros((1,16,16), dtype=np.float32); ga2[0,:3,:3] = D@D.T
    c2 = np.zeros((1,16), dtype=np.float32); m2 = np.zeros((1,16), dtype=bool); m2[0,:3] = True
    l2, *_ = solve_batch(ga2,zero,c2,np.zeros(1),m2,kappa_t=1,kappa_z=0,rho=0)
    metrics["U2"] = {"lambda": l2[0,:3].tolist(), "max_error": float(np.max(np.abs(l2[0,:2]-[.3,.7]))),
                      "third": float(l2[0,2])}
    if metrics["U2"]["max_error"] > 1e-2 or l2[0,2] > 1e-2: failures.append("U2")

    c3=rng.normal(size=(10000,16)).astype(np.float32)
    g3=rng.gumbel(size=(10000,16)).astype(np.float32)
    mask3=np.ones((10000,16),dtype=bool); lg_parts=[]
    for lo in range(0,10000,256):
        hi=min(lo+256,10000)
        cp=c3[lo:hi]; gp=g3[lo:hi]
        if len(cp)<256:
            pad=256-len(cp)
            cp=np.concatenate((cp,np.zeros((pad,16),np.float32)))
            gp=np.concatenate((gp,np.zeros((pad,16),np.float32)))
        value,*_=solve_batch(np.zeros((256,16,16),np.float32),np.zeros((256,16,16),np.float32),
            cp+gp,np.zeros(256,np.float32),np.ones((256,16),bool),kappa_t=0,kappa_z=0,rho=0)
        lg_parts.append(value[:hi-lo])
    lg=np.concatenate(lg_parts,axis=0)
    chosen=np.argmax(lg,axis=1); expected=np.argmin(c3+g3,axis=1)
    agreement=float(np.mean(chosen==expected)); vertex=float(np.mean(np.max(lg,axis=1)>.999))
    metrics["U3"] = {"agreement": agreement, "vertex_fraction": vertex}
    if agreement < .999 or vertex < .999: failures.append("U3")

    b=1000; d1=rng.normal(size=(b,16,8)).astype(np.float32); d2=rng.normal(size=(b,16,8)).astype(np.float32)
    ga4=np.einsum("bik,bjk->bij",d1,d1); gz4=np.einsum("bik,bjk->bij",d2,d2)
    lin4=rng.normal(size=(b,16)).astype(np.float32); wz4=rng.random(b).astype(np.float32)
    m4=rng.random((b,16))>.25
    empty=np.flatnonzero(m4.sum(axis=1)==0); m4[empty,0]=True
    l4,j4,_,_,start4=solve_batch(ga4,gz4,lin4,wz4,m4,kappa_t=1.3,kappa_z=.8,rho=RHO)
    sums=np.abs(l4.sum(axis=1)-1); minlam=float(l4.min()); offmax=float(np.max(np.where(m4,0,l4)))
    optimal=float(np.max(j4-start4)); metrics["U4"]={"sum_error_max":float(sums.max()),"lambda_min":minlam,
        "mask_out_max":offmax,"J_minus_start_max":optimal}
    if sums.max()>1e-5 or minlam < -1e-7 or offmax != 0 or optimal>1e-6: failures.append("U4")

    _assert_workspace()
    constants_path=W_OUT/"constants.json" if (W_OUT/"constants.json").is_file() else TRK/"constants.json"
    graph_path=W_OUT/"graph" if (W_OUT/"graph").exists() else TRG
    stats=read_json(constants_path); obs=np.load(graph_path/"observations.npy",mmap_mode="r",allow_pickle=False)
    ids=np.sort(rng.choice(len(obs),100,replace=False))
    # Rotvec targets are sampled inside the principal logarithm chart so the
    # absolute-pose roundtrip has a unique raw representation.
    z=rng.normal(0.0,0.1,size=(100,16)); absolute=_to_abs(obs[ids],z)
    back=_from_abs(obs[ids],absolute,stats,normalize=False)
    max_roundtrip=float(np.max(np.abs(back-z)))
    metrics["U5"]={"max_abs":max_roundtrip}
    if max_roundtrip>1e-9: failures.append("U5")

    grad_errors=[]
    for _ in range(10):
        da=rng.normal(size=(16,7)); dz=rng.normal(size=(16,5)); ga5=da@da.T; gz5=dz@dz.T
        ll=rng.dirichlet(np.ones(16)); linear=rng.normal(size=16); wzv=float(rng.random())
        analytic=_np_gradient(ll,ga5,gz5,linear,wzv,1.2,.9,RHO,EPS)
        numeric=np.empty(16); h=1e-6
        for j in range(16):
            plus=ll.copy(); minus=ll.copy(); plus[j]+=h; minus[j]-=h
            numeric[j]=(_np_objective(plus,ga5,gz5,linear,wzv,1.2,.9,RHO,EPS)-
                        _np_objective(minus,ga5,gz5,linear,wzv,1.2,.9,RHO,EPS))/(2*h)
        grad_errors.append(float(np.linalg.norm(analytic-numeric)/max(np.linalg.norm(numeric),1e-12)))
    grad_max=max(grad_errors); metrics["U6"]={"relative_error_max":grad_max,"values":grad_errors}
    if grad_max>1e-4: failures.append("U6")
    result={"unit":metrics,"failed_checks":failures}
    if failures: raise RuntimeError(f"unit checks failed: {failures}; {metrics}")
    return result


def _flow_model():
    import jax
    import jax.numpy as jnp
    from utils.networks import ActorAdaLNZeroVectorField
    model=ActorAdaLNZeroVectorField(hidden_dim=512,action_dim=FLOW_ACTION_DIM)
    template=model.init(jax.random.PRNGKey(0),jnp.zeros((1,FLOW_COND_DIM),jnp.float32),
        actions=jnp.zeros((1,FLOW_ACTION_DIM),jnp.float32),times=jnp.zeros((1,1),jnp.float32))["params"]
    return model,template


def _save_pytree(path,value):
    import flax.serialization as serial
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_bytes(serial.to_bytes(value)); temp.replace(path)
    return sha(path)


def train_pf(round_id):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr
    import v21gf_transport_data as data
    import v21gf_learning as learning
    r=int(round_id); started=time.perf_counter()
    label=W_OUT/("labels" if r==0 else f"round_{r}/labels")
    states=data.array(label,"states"); targets=data.array(label,"targets")
    valid=data.array(label,"valid"); mprev=data.array(label,"mprev"); zprev=data.array(label,"zprev")
    rows=np.flatnonzero(valid)
    if not len(rows): raise RuntimeError("no valid posterior labels")
    n_steps=100000 if r==0 else 20000
    previous_count=0 if r==0 else FLOW_STEPS_BY_ROUND[r-1]
    model,template=_flow_model(); optimizer=optax.scale_by_adam()
    params,ema=template,template; opt_state=optimizer.init(params); key=jax.random.PRNGKey(0)
    state_path=(W_OUT/"flow/training_state.msgpack" if r==0 else
                W_OUT/f"round_{r-1}/flow/training_state.msgpack")
    input_sha=sha(state_path) if state_path.is_file() else None
    if r: params,ema,opt_state,key=serial.from_bytes((params,ema,opt_state,key),state_path.read_bytes())
    @jax.jit
    def update(p,e,os,key,step,cvec,target):
        key,kt,kn=jax.random.split(key,3)
        times=DQCAgent.sample_adaln_flow_times(kt,FLOW_BATCH)
        noise=jax.random.normal(kn,target.shape)
        mixed=(1.0-times)*noise+times*target
        def loss_fn(pp):
            pred=model.apply({"params":pp},cvec,actions=mixed,times=times)
            return jnp.mean((pred-(target-noise))**2)
        loss,grad=jax.value_and_grad(loss_fn)(p)
        delta,os=optimizer.update(grad,os,p)
        lr=actor_warmup_cosine_lr(step,total_steps=100000) if r==0 else PEAK_LR*0.1
        p=optax.apply_updates(p,jax.tree.map(lambda x:-lr*x,delta))
        decay=DQCAgent.ema_decay(step+previous_count)
        e=jax.tree.map(lambda old,new:decay*old+(1.0-decay)*new,e,p)
        return p,e,os,key,loss
    rng=np.random.default_rng(r); history=[]; checkpoints={}
    out=W_OUT/("flow" if r==0 else f"round_{r}/flow"); out.mkdir(parents=True,exist_ok=True)
    for step in range(n_steps):
        pick=rows[rng.integers(0,len(rows),FLOW_BATCH)]
        kval=rng.integers(0,6,FLOW_BATCH); mval=rng.integers(0,4,FLOW_BATCH)
        drop=rng.random(FLOW_BATCH)<0.2
        klab=kval.copy(); klab[drop&(klab>=3)]-=3
        mp=np.asarray(mprev[pick],np.float32)*(~drop).astype(np.float32)
        zp=np.asarray(zprev[pick,klab],np.float32)*mp[:,None]
        cond=np.concatenate((np.asarray(states[pick],np.float32),zp,mp[:,None],
            np.asarray([CONDITIONS[int(k)][0] for k in klab],np.float32)[:,None],
            np.asarray([CONDITIONS[int(k)][1] for k in klab],np.float32)[:,None]),axis=1)
        target=np.asarray(targets[pick,klab,mval],np.float32)
        params,ema,opt_state,key,loss=update(params,ema,opt_state,key,np.int32(step),cond,target)
        completed=step+1
        if completed%5000==0:
            history.append({"step":previous_count+completed,"mse":float(loss)})
            print(f"pf flow round={r} step={previous_count+completed} mse={float(loss):.8g}",flush=True)
        if (r==0 and completed in E0_STEPS) or (r>0 and completed==n_steps):
            total=previous_count+completed
            checkpoints[str(total)]=_save_pytree(out/f"ema_{total}.msgpack",ema)
    _save_pytree(out/"training_state.msgpack",(params,ema,opt_state,key))
    constants=read_json(W_OUT/"constants.json")
    state_max=learning.roundtrip(np.asarray(states[:256]),constants["mu_s"],constants["sigma_s"])
    target_max=learning.roundtrip(np.asarray(targets[:256]).reshape(-1,16),
                                  constants["mu_z"],constants["sigma_z"])
    label_info=read_json(label/"summary.json")
    path_max=max(float(state_max),float(target_max),float(label_info["goal_path_max"]))
    if path_max>1e-5: raise RuntimeError(f"flow path roundtrip {path_max}")
    final=previous_count+n_steps
    checkpoints.setdefault(str(final),sha(out/f"ema_{final}.msgpack"))
    return {"round":r,"steps":n_steps,"cumulative_steps":final,"seconds":time.perf_counter()-started,
        "rows":int(len(rows)),"mse_5k":history,"checkpoints":checkpoints,"path_max":path_max,
        "training_state_input_sha256":input_sha,"training_state_sha256":sha(out/"training_state.msgpack"),
        "devices":[str(d) for d in jax.devices()]}


def pf_predictor(path):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    model,template=_flow_model()
    params=serial.from_bytes(template,Path(path).read_bytes())
    @jax.jit
    def sample(cvec,key):
        initial=jax.random.normal(key,(FLOW_ACTION_DIM,),dtype=jnp.float32)
        def body(i,z):
            times=jnp.full((1,1),i/FLOW_STEPS,dtype=jnp.float32)
            velocity=model.apply({"params":params},cvec[None,:],actions=z[None,:],times=times)[0]
            return z+velocity/FLOW_STEPS
        return jax.lax.fori_loop(0,FLOW_STEPS,body,initial)
    def predict(cvec,seed,decision):
        key=jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0),int(seed)),int(decision))
        return np.asarray(sample(jnp.asarray(cvec,dtype=jnp.float32),key))[None,:]
    return predict


def _reference_solver(ga,gz,lin,wz,mask,kappa_t,kappa_z,rho,eps):
    from scipy.optimize import minimize
    active=np.flatnonzero(mask)
    diagonal=np.diag(ga); diagonal_z=np.diag(gz)
    vertex=lin+kappa_t*np.sqrt(np.maximum(diagonal,0)+eps*eps)+wz*kappa_z*np.sqrt(np.maximum(diagonal_z,0)+eps*eps)+0.5*rho
    p=int(active[np.argmin(vertex[active])])
    start=np.zeros(16,np.float64); start[p]=1.0
    if len(active)==1: return start, _np_objective(start,ga,gz,lin,wz,kappa_t,kappa_z,rho,eps), True
    idx=active
    def fn(x):
        full=np.zeros(16,np.float64); full[idx]=x
        return _np_objective(full,ga,gz,lin,wz,kappa_t,kappa_z,rho,eps)
    def jac(x):
        full=np.zeros(16,np.float64); full[idx]=x
        return _np_gradient(full,ga,gz,lin,wz,kappa_t,kappa_z,rho,eps)[idx]
    result=minimize(fn,start[idx],jac=jac,method="SLSQP",
        bounds=[(0.0,1.0)]*len(idx),
        constraints=({"type":"eq","fun":lambda x:float(np.sum(x)-1.0),
                     "jac":lambda x:np.ones_like(x)},),
        options={"maxiter":500,"ftol":1e-12,"disp":False})
    full=np.zeros(16,np.float64); full[idx]=np.clip(result.x,0.0,1.0)
    total=full.sum()
    if total>0: full/=total
    return full,fn(full[idx]),bool(result.success)


def _solver_data_check():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT
    _,data,_,_= _assert_workspace()
    folder=data.graph_dir(0); obs=data.array(folder,"observations"); phase=data.array(folder,"phase")
    raw=data.array(folder,"raw_s"); offsets=data.array(folder,"offsets")
    constants=read_json(W_OUT/"constants.json"); pf=read_json(W_OUT/"pf_constants.json")
    table=transport.table_for(0); rng=np.random.default_rng(0); n=len(obs)
    perm=rng.permutation(n); selected=[]; payload=[]
    cursor=0; started=time.perf_counter()
    while len(selected)<2000 and cursor<n:
        ids=perm[cursor:cursor+4096]; cursor+=len(ids)
        q=data.normalize(raw[ids,:85],constants,"T")
        res=query_candidates(q,table,constants["tau_T"],constants["kappa_T"])
        keep=np.asarray(res.E_size)>0
        if not np.any(keep): continue
        use=ids[keep]; rr=res.idx16[keep]; mm=res.in_E[keep]
        candidates=table.cand_index[rr]; successors=table.cand_succ_index[rr]
        flat=np.flatnonzero(mm.reshape(-1)); z=np.zeros((len(use)*16,16),np.float32)
        if len(flat):
            row,pos=np.divmod(flat,16)
            _,_,zn,_=_batched_goals(obs[use[row]],successors[row,pos][:,None],
                successors[row,pos][:,None],phase[use[row]],obs,constants)
            z[flat]=zn[:,0]
        z=z.reshape(-1,16,16)
        actions=np.asarray(table.cand_onew[rr],np.float32)-np.asarray(q[keep],np.float32)[:,None,:]
        ga=np.einsum("bpd,bqd->bpq",actions,actions,optimize=True,dtype=np.float32)
        ga=np.where(mm[:,:,None]&mm[:,None,:],ga,0.0)
        c=np.where(mm,5.0+table.cand_C_succ[rr],0.0).astype(np.float32)
        for j in range(len(use)):
            selected.append(int(use[j]))
            payload.append((ga[j].copy(),z[j].copy(),c[j].copy(),mm[j].copy()))
            if len(selected)>=2000: break
    if len(selected)<2000: raise RuntimeError(f"only {len(selected)} valid solver rows found")
    # Each row contributes the specified six conditions, with MAP and one Gumbel draw.
    problems=[]; keys=[]
    gumbel_streams={k:np.random.default_rng([0,0,k,1]) for k in range(6)}
    for i,(ga,z,c,mask) in enumerate(payload):
        for k,(alpha,eta) in enumerate(CONDITIONS):
            for m in (0,1):
                if m==0: g=np.zeros(16,np.float32)
                else:
                    u=gumbel_streams[k].uniform(1e-12,1.0,size=16)
                    g=-np.log(-np.log(u)).astype(np.float32); g[~mask]=0
                if eta:
                    active=np.flatnonzero(mask)
                    p=int(rng.choice(active))
                    zp=z[p].astype(np.float64)+rng.normal(0,0.1,16)
                    diff=z-zp[None,:]
                    gz=diff@diff.T
                    gz=np.where(mask[:,None]&mask[None,:],gz,0.0).astype(np.float32)
                    wz=1.0
                else:
                    gz=np.zeros((16,16),np.float32); wz=0.0
                problems.append((ga,gz,alpha*c+g,wz,mask.astype(bool)))
                keys.append((i,k,m))
    records=[]; passed_counts={}; deficits=[]; lambdadiff=[]; slsqp_fail=0
    # Fixed padding to keep one compiled shape.
    for lo in range(0,len(problems),256):
        chunk=problems[lo:lo+256]; size=len(chunk)
        ga=np.zeros((256,16,16),np.float32); gz=np.zeros_like(ga); lin=np.zeros((256,16),np.float32)
        wz=np.zeros(256,np.float32); mask=np.zeros((256,16),bool); mask[:,0]=True
        for j,(aa,zz,ll,ww,mm) in enumerate(chunk):
            ga[j]=aa; gz[j]=zz; lin[j]=ll; wz[j]=ww; mask[j]=mm
        lam,jv,_,_,_=solve_batch(ga,gz,lin,wz,mask,kappa_t=pf["kappa_T"],kappa_z=pf["kappa_z"],
                                 rho=pf["rho"],eps=pf["epsilon"])
        for j,(aa,zz,ll,ww,mm) in enumerate(chunk):
            ref,refj,success=_reference_solver(aa.astype(np.float64),zz.astype(np.float64),
                ll.astype(np.float64),float(ww),mm,pf["kappa_T"],pf["kappa_z"],pf["rho"],pf["epsilon"])
            if not success: slsqp_fail+=1
            deficits.append(float(jv[j]-refj))
            lambdadiff.append(float(np.max(np.abs(lam[j]-ref))))
    d=np.asarray(deficits); ld=np.asarray(lambdadiff)
    fraction=float(np.mean(d<=1e-3))
    return {"rows":len(selected),"problems":len(problems),"J_batch_minus_ref_le_1e-3_fraction":fraction,
        "J_batch_minus_ref_max":float(np.max(d)),"J_batch_minus_ref_p50_p90":np.percentile(d,[50,90]).tolist(),
        "lambda_abs_diff_p99":float(np.percentile(ld,99)),"slsqp_failed":slsqp_fail,
        "seconds":float(time.perf_counter()-started),"T":T_STEPS}


def run_unit_stage():
    global T_STEPS
    checks=W_OUT/"checks"; checks.mkdir(parents=True,exist_ok=True)
    unit=unit_tests()
    comparison=_solver_data_check()
    result={"unit":unit["unit"],"solver_comparison":comparison,"failed_checks":[]}
    if (comparison["J_batch_minus_ref_le_1e-3_fraction"]<0.99 or
        comparison["J_batch_minus_ref_max"]>1e-2 or comparison["lambda_abs_diff_p99"]>0.05):
        if T_STEPS==2000:
            T_STEPS=4000
            pf=read_json(W_OUT/"pf_constants.json"); pf["solver_T"]=T_STEPS; write_json(W_OUT/"pf_constants.json",pf)
            comparison=_solver_data_check(); result["solver_comparison_retry_T4000"]=comparison
        if (comparison["J_batch_minus_ref_le_1e-3_fraction"]<0.99 or
            comparison["J_batch_minus_ref_max"]>1e-2 or comparison["lambda_abs_diff_p99"]>0.05):
            result["failed_checks"].append("solver_reference_comparison")
    result["solver_comparison"]=comparison
    write_json(checks/"unit.json",result)
    if result["failed_checks"]: raise RuntimeError(f"U solver check failed: {comparison}")
    pf=read_json(W_OUT/"pf_constants.json"); pf["solver_T"]=T_STEPS; write_json(W_OUT/"pf_constants.json",pf)
    return result


def run_pf(round_id,flow_path,output_dir,collect_round=None):
    import v21gf_transport_data as data
    import v21gf_transport_online as online
    import v21gf_transport_learning as inverse_learning
    from v21gf_phase import phase_sequence
    from v21gf_transport_env import worker
    from v21oc_oracle_continuous_adv import WorkerPool, _jsonl_append, _jsonl_read
    _,data,online,inverse_learning=_assert_workspace()
    collection=collect_round is not None
    name="collect" if collection else Path(output_dir).name
    directory=Path(output_dir); directory.mkdir(parents=True,exist_ok=True)
    episode_path=directory/"episodes.jsonl"
    episodes=_jsonl_read(episode_path)
    start=2000+50*(int(collect_round)-1) if collection else 1000
    seeds=list(range(start,start+50))
    if any(int(ep.get("seed",-1)) not in seeds for ep in episodes):
        raise RuntimeError(f"unexpected seed in {episode_path}")
    remaining=sorted(set(seeds)-{int(ep["seed"]) for ep in episodes})
    stats=read_json(W_OUT/"constants.json")
    flow_file=Path(flow_path); flow_hash=sha(flow_file)
    inverse_hashes=[sha(W_OUT/"inverse"/f"seed_{i}.msgpack") for i in range(5)]
    predict_raw=inverse_learning.inverse_predictor(0,clip=False)
    predict_clip=inverse_learning.inverse_predictor(0,clip=True)
    zero=np.zeros((1,135),np.float32)
    clip_probe=float(np.max(np.abs(predict_raw(zero)-predict_clip(zero))))
    if clip_probe>1e-6: raise RuntimeError(f"inverse clip probe mismatch: {clip_probe}")
    flow=pf_predictor(flow_file)
    ranges=read_json(W_OUT/"gates/z_ranges.json")["old"]
    zlow=np.asarray(ranges["low"],np.float64); zhigh=np.asarray(ranges["high"],np.float64)
    histories={seed:(np.empty((0,14),np.float64),[False,False]) for seed in remaining}
    plans={seed:None for seed in remaining}
    last_z1={seed:None for seed in remaining}
    pool=(WorkerPool(int(os.environ.get("V21GF_WORKERS","1")),target=worker,
        schema=(800,14,59)) if remaining else None)
    worker_memory=[]
    try:
        for seed in remaining: pool.tasks.put({"seed":seed,"collect":collection})
        while pool is not None and len(episodes)<len(seeds):
            kind,wid,payload=pool.messages.get(timeout=180.0)
            if kind=="action_request":
                req,seed,decision,frame,observation,previous,commands=payload
                seed=int(seed); tail,closed=histories[seed]
                if commands:
                    last=np.asarray(commands,dtype=np.float64)
                    closed=[bool(phase_sequence(np.r_[last[:,i],0.],preceding=tail[:,i],
                        initial=closed[a])[-1]) for a,i in enumerate((6,13))]
                    histories[seed]=(last[-4:],closed)
                o=np.asarray(observation,dtype=np.float64)
                ns=online.choose_inputs(o,previous,stats)
                m_prev=int(plans[seed] is not None)
                zprev=(_from_abs(o,plans[seed],stats).astype(np.float32) if m_prev else np.zeros(16,np.float32))
                cvec=np.concatenate((np.asarray(ns,np.float32),m_prev*zprev,
                    np.asarray([m_prev,1.0,1.0],np.float32)))
                output=np.asarray(flow(cvec,seed,decision)[0],np.float32)
                zbar1=output[:16]; z2bar=output[16:]
                z2raw=z2bar.astype(np.float64)*np.asarray(stats["sigma_z"])+np.asarray(stats["mu_z"])
                actions_in=np.concatenate((np.asarray(ns,np.float32),zbar1)).astype(np.float32)[None,:]
                raw_action=np.asarray(predict_raw(actions_in)[0],np.float64)
                clipped=np.clip(raw_action,-1.0,1.0)
                chunk=clipped.reshape(5,14)
                abs_plan=_to_abs(o,z2raw)
                outside=(zbar1<zlow)|(zbar1>zhigh)
                sat=raw_action.reshape(5,14)
                sat_by_arm=[float(np.mean(np.abs(sat[:,:7])>1.0)),
                            float(np.mean(np.abs(sat[:,7:14])>1.0))]
                prev1=last_z1[seed]
                delta=None if prev1 is None else float(np.linalg.norm(zbar1-prev1))
                coherence=float(np.linalg.norm(zbar1-zprev)) if m_prev else None
                if commands:
                    prior=np.asarray(commands[-1],np.float64)[[6,13]]
                    now=chunk[0,[6,13]]
                    sign_change=(np.sign(prior)!=np.sign(now)).tolist()
                else:
                    sign_change=[None,None]
                detail={"mode":"inverse_flow","phase":closed,"frame":int(frame),"decision":int(decision),
                    "m_prev":m_prev,"zbar1":zbar1.astype(float).tolist(),"zbar1_outside_old":bool(np.any(outside)),
                    "zbar1_outside_old_by_arm":[bool(np.any(outside[:8])),bool(np.any(outside[8:]))],
                    "g_theta_clip_saturation_by_arm":sat_by_arm,
                    "gripper_sign_changed_by_arm":sign_change,"zbar_delta_norm":delta,"coherence":coherence,
                    "flow_sha256":flow_hash}
                plans[seed]=abs_plan; last_z1[seed]=zbar1.astype(np.float64).copy()
                pool.replies[wid].put((req,chunk,detail))
            elif kind=="task_done":
                if collection:
                    obs,acts,body=payload.pop("trajectory")
                    dest=directory/f"{payload['seed']}.npz"
                    with dest.with_suffix(".tmp").open("wb") as stream:
                        np.savez(stream,observations=obs,executed_actions=acts,body_quaternions=body)
                    dest.with_suffix(".tmp").replace(dest)
                _jsonl_append(episode_path,payload); episodes.append(payload)
                print(f"{name} episode {len(episodes)}/50 seed={payload['seed']} success={int(payload['success'])}",flush=True)
            elif kind in ("task_error","worker_error"):
                raise RuntimeError(json.dumps(payload,ensure_ascii=False))
    finally:
        if pool is not None: worker_memory=pool.close()
    episodes=sorted(episodes,key=lambda ep:int(ep["seed"]))
    if len(episodes)!=50 or [int(ep["seed"]) for ep in episodes]!=seeds:
        raise RuntimeError(f"episode/seed verification failed: {len(episodes)} {episode_path}")
    result=online.summarize(episodes,"flow")
    phase_check=np.sum([ep.get("phase_mismatches",[0,0]) for ep in episodes if int(ep["seed"])<start+5],axis=0)
    required=("mode","m_prev","zbar1","zbar1_outside_old","zbar1_outside_old_by_arm",
              "g_theta_clip_saturation_by_arm","gripper_sign_changed_by_arm","zbar_delta_norm","coherence")
    missing=[[ep["seed"],j] for ep in episodes for j,d in enumerate(ep.get("decisions",[]))
             if any(key not in d for key in required)]
    failed=[]
    if np.any(phase_check): failed.append("phase_execution_check")
    if missing: failed.append("decision_diagnostics")
    result.update({"stage":name,"flow_path":str(flow_file),"flow_sha256":flow_hash,
        "inverse_sha256":inverse_hashes,"inverse_clip_probe_max_abs_difference":clip_probe,
        "phase_execution_check":phase_check.tolist(),"missing_decision_diagnostics":missing[:20],
        "failed_checks":failed,"worker_memory":worker_memory,"workers":int(os.environ.get("V21GF_WORKERS","1")),
        "collection":collection})
    write_json(directory/"summary.json",result)
    if failed: raise RuntimeError(f"run_pf failed checks: {failed}")
    return result


def collect_atomic_pf(round_id):
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21oc_oracle_continuous_adv import _jsonl_append
    r=int(round_id); folder=W_OUT/f"round_{r}/collection"
    step=FLOW_STEPS_BY_ROUND[r-1]
    flow_path=W_OUT/("flow" if r==1 else f"round_{r-1}/flow")/f"ema_{step}.msgpack"
    pre={"seed_list":list(range(2000+50*(r-1),2050+50*(r-1))),
         "flow_sha256":sha(flow_path),"flow_step":step}
    if (folder/"meta_post.json").is_file() and read_json(folder/"meta_pre.json")==pre:
        return {**read_json(folder/"summary.json"),"meta_pre":pre,"meta_post":read_json(folder/"meta_post.json")}
    for attempt in range(1,4):
        shutil.rmtree(folder,ignore_errors=True); folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/"meta_pre.json",pre)
        try:
            result=run_pf(r-1,flow_path,folder,collect_round=r)
            episodes=_read_episodes(folder/"episodes.jsonl")
            post={"episodes":len(episodes),"success_count":sum(bool(ep["success"]) for ep in episodes),
                "env_step_sum":sum(int(ep["length"]) for ep in episodes),"retries":attempt-1}
            write_json(folder/"meta_post.json",post); result.update(meta_pre=pre,meta_post=post)
            write_json(folder/"summary.json",result)
            return result
        except Exception as exc:
            _jsonl_append(LOGS/"collection_retries.jsonl",{"round":r,"attempt":attempt,
                "error":repr(exc),"timestamp":time.time()})
            if attempt==3: raise
    raise RuntimeError("unreachable collection retry state")


def _read_episodes(path):
    path=Path(path)
    if not path.is_file(): return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _stage_dispatch(stage):
    if stage=="S0": return input_gate()
    if stage=="U": return run_unit_stage()
    if stage=="L0": return make_labels(0)
    if stage=="F0": return train_pf(0)
    match=re.fullmatch(r"E0_(\d+)",stage)
    if match:
        step=int(match.group(1)); flow=W_OUT/f"flow/ema_{step}.msgpack"
        return run_pf(0,flow,W_OUT/"eval"/stage)
    match=re.fullmatch(r"collect_([1-4])",stage)
    if match: return collect_atomic_pf(int(match.group(1)))
    match=re.fullmatch(r"graph_([1-4])",stage)
    if match:
        import v21gf_o_run as graph_run
        import v21gf_transport_data as data
        from v21gf_transport_graph import COMPONENT_SPEC
        from v21gf_task import TRANSPORT
        r=int(match.group(1))
        return graph_run.augment_graph(r,COMPONENT_SPEC,data.array(data.graph_dir(0),"radius_cap"),
                                       task_spec=TRANSPORT)
    match=re.fullmatch(r"table_([1-4])",stage)
    if match:
        transport,*_=_assert_workspace()
        return transport.build_table(int(match.group(1)))
    match=re.fullmatch(r"L([1-4])",stage)
    if match: return make_labels(int(match.group(1)))
    match=re.fullmatch(r"F([1-4])",stage)
    if match:
        r=int(match.group(1)); prev=W_OUT/("flow" if r==1 else f"round_{r-1}/flow")/"training_state.msgpack"
        before=sha(prev); result=train_pf(r)
        result["training_state_input_sha256"]=before
        return result
    match=re.fullmatch(r"E([1-4])",stage)
    if match:
        r=int(match.group(1)); step=FLOW_STEPS_BY_ROUND[r]
        flow=W_OUT/f"round_{r}/flow/ema_{step}.msgpack"
        return run_pf(r,flow,W_OUT/"eval"/stage)
    if stage=="report": return {"report":str(REPORT),"generated":False}
    raise ValueError(f"unknown stage {stage}")


def _gpu_devices():
    try:
        import jax
        return [str(d) for d in jax.devices()]
    except Exception as exc:
        return [f"error:{type(exc).__name__}:{exc}"]


class _TreeMemoryWatch:
    def __init__(self,stage,memory_max):
        self.stage=stage; self.memory_max=int(memory_max); self.threshold=int(self.memory_max*0.8)
        self.peak_pss=self.peak_rss=0; self.stop=threading.Event(); self.thread=None; self.exceeded=False
        self.abort_path=LOGS/f"{stage}.memory_abort.json"
    def _sample(self):
        import psutil
        try:
            root=psutil.Process(os.getpid()); procs=[root,*root.children(recursive=True)]
        except (psutil.NoSuchProcess,psutil.AccessDenied): procs=[]
        pss=rss=0
        for proc in procs:
            try:
                mem=proc.memory_full_info(); pss+=int(getattr(mem,"pss",mem.rss)); rss+=int(mem.rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied,psutil.ZombieProcess): continue
        self.peak_pss=max(self.peak_pss,pss); self.peak_rss=max(self.peak_rss,rss)
        if pss>self.threshold and not self.exceeded:
            self.exceeded=True
            write_json(self.abort_path,{"stage":self.stage,"MemoryMax_bytes":self.memory_max,
                "threshold_bytes":self.threshold,"pss_bytes":pss,"rss_bytes":rss,"time_unix":time.time(),
                "action":"SIGUSR1"})
            os.kill(os.getpid(),signal.SIGUSR1)
    def start(self):
        if self.memory_max<=0: return
        def loop():
            while not self.stop.is_set(): self._sample(); self.stop.wait(1.0)
            self._sample()
        self.thread=threading.Thread(target=loop,name="v21pf-pss-watch",daemon=True); self.thread.start()
    def close(self):
        self.stop.set()
        if self.thread is not None: self.thread.join(timeout=3)
        return self.peak_pss,self.peak_rss,self.exceeded


def _artifact_hashes(stage):
    if stage in ("S0","report"): return {}
    target=Path(stage_output(stage))
    if not target.exists() or target.is_symlink(): return {}
    if target.is_file(): return {str(target):sha(target)}
    return {str(path):sha(path) for path in sorted(target.rglob("*")) if path.is_file() and not path.is_symlink()}


def run_stage(stage):
    global T_STEPS
    if (W_OUT/"pf_constants.json").is_file():
        T_STEPS=int(read_json(W_OUT/"pf_constants.json").get("solver_T",T_STEPS))
    memory_max=int(os.environ.get("V21PF_MEMORY_MAX","0"))
    workers=max(1,int(os.environ.get("V21GF_WORKERS","1")))
    dependency=dependency_sha256(stage); gpu_requested=stage in GPU_STAGES
    watcher=_TreeMemoryWatch(stage,memory_max)
    signal.signal(signal.SIGUSR1,lambda _sig,_frame:(_ for _ in ()).throw(
        MemoryError(f"process-tree PSS exceeded {watcher.threshold} bytes")))
    watcher.start(); started=time.perf_counter(); payload={}; error=None; exit_code=0
    try:
        payload=_stage_dispatch(stage)
        if isinstance(payload,dict) and payload.get("failed_checks"):
            exit_code=1
    except BaseException as exc:
        exit_code=1; error={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
        print(json.dumps({"stage":stage,"failed":error},sort_keys=True),flush=True)
    wall=time.perf_counter()-started
    pss,rss,exceeded=watcher.close()
    if exceeded:
        exit_code=1; error=error or {"type":"MemoryLimitExceeded","message":"process-tree PSS exceeded threshold"}
    # A successful U may promote T from 2,000 to 4,000; record the final frozen constant hash.
    if stage=="U" and exit_code==0: dependency=dependency_sha256(stage)
    failed=payload.get("failed_checks",[]) if isinstance(payload,dict) else []
    if error and stage=="S0": failed=[*failed,"input_gate"]
    throughput=unit=None
    if stage.startswith("E0_") or re.fullmatch(r"E[1-4]",stage) or stage.startswith("collect_"):
        episode_file=(W_OUT/f"round_{int(stage.split('_')[1])}/collection/episodes.jsonl" if stage.startswith("collect_")
                      else W_OUT/"eval"/stage/"episodes.jsonl")
        count=len(_read_episodes(episode_file))
        throughput=count/wall if wall else None; unit="episodes"
    elif stage.startswith("L") and stage[1:].isdigit():
        count=int(payload.get("rows",0)) if isinstance(payload,dict) else 0
        throughput=count/wall if wall else None; unit="rows"
    elif stage.startswith("F") and stage[1:].isdigit():
        count=int(payload.get("steps",0)) if isinstance(payload,dict) else 0
        throughput=count/wall if wall else None; unit="steps"
    elif stage.startswith("graph_"):
        count=int(payload.get("nodes",0)) if isinstance(payload,dict) else 0
        throughput=count/wall if wall else None; unit="nodes"
    elif stage=="U":
        count=int(payload.get("solver_comparison",{}).get("problems",0)) if isinstance(payload,dict) else 0
        throughput=count/wall if wall else None; unit="problems"
    devices=_gpu_devices() if gpu_requested else []
    nvidia_path=LOGS/f"{stage}.nvidia-smi.txt"; rc_path=LOGS/f"{stage}.nvidia-smi.rc"
    try: nvidia_rc=int(rc_path.read_text().strip()) if rc_path.is_file() else None
    except ValueError: nvidia_rc=None
    result={"stage":stage,"exit_code":int(exit_code),"status":"completed" if exit_code==0 else "failed",
        "dependency_sha256":dependency,"MemoryMax":memory_max,"MemoryMax_bytes":memory_max,"W":workers,
        "wall_time_seconds":float(wall),"wall_seconds":float(wall),"throughput":throughput,
        "throughput_unit":unit,"max_process_tree_PSS_bytes":int(pss),"max_process_tree_RSS_bytes":int(rss),
        "GPU_requested":gpu_requested,"GPU_used":devices,"GPU":any("gpu" in x.lower() or "cuda" in x.lower() for x in devices),
        "nvidia_smi_path":str(nvidia_path) if gpu_requested else None,"nvidia_smi_exit_code":nvidia_rc,
        "failed_checks":failed,"output_paths":[stage_output(stage)],"output_sha256":_artifact_hashes(stage)}
    if error: result["error"]=error
    if exceeded: result["memory_abort_record"]=str(watcher.abort_path)
    if isinstance(payload,dict): result["result"]=payload
    write_json(LOGS/f"{stage}.result.json",result)
    if stage=="report" and exit_code==0:
        try:
            result["result"]=render_report()
            result["output_sha256"]={str(REPORT):sha(REPORT)} if REPORT.is_file() else {}
            write_json(LOGS/f"{stage}.result.json",result)
        except BaseException as exc:
            result["exit_code"]=1; result["status"]="failed"
            result["error"]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
            write_json(LOGS/f"{stage}.result.json",result)
            return 1
    if stage=="report" and exit_code==0:
        try:
            result["result"]=render_report()
            result["output_sha256"]={str(REPORT):sha(REPORT)} if REPORT.is_file() else {}
            write_json(LOGS/f"{stage}.result.json",result)
        except BaseException as exc:
            result["exit_code"]=1; result["status"]="failed"
            result["error"]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
            write_json(LOGS/f"{stage}.result.json",result); return 1
    print(json.dumps({"stage":stage,"status":result["status"],"exit_code":exit_code,
        "failed_checks":failed,"wall_time_seconds":wall,"MemoryMax":memory_max,"W":workers},sort_keys=True),flush=True)
    return int(exit_code)


def _get_result(stage):
    path=LOGS/f"{stage}.result.json"
    return read_json(path) if path.is_file() else None


def _pct(n,d):
    return None if not d else float(n)/float(d)


def _fmt(value):
    if value is None: return "—"
    if isinstance(value,bool): return str(value).lower()
    if isinstance(value,(float,np.floating)): return f"{float(value):.8g}"
    if isinstance(value,(int,np.integer)): return str(int(value))
    if isinstance(value,(dict,list,tuple)): return json.dumps(value,ensure_ascii=False,sort_keys=isinstance(value,dict))
    return str(value)


def _md_table(lines,headings,rows):
    lines.append("| "+" | ".join(map(str,headings))+" |")
    lines.append("|"+"|".join("---" for _ in headings)+"|")
    for row in rows: lines.append("| "+" | ".join(_fmt(v).replace("|","\\|") for v in row)+" |")


def _input_end_manifest():
    files={}; missing=[]
    for key,path in input_paths().items():
        if path.is_file(): files[key]={"path":str(path),"sha256":sha(path)}
        else: missing.append(key)
    return files,missing


def _decision_rows(stage,episode_path):
    episodes=_read_episodes(episode_path); rows=[]
    bins=(("0–199",0,200),("200–399",200,400),("400–599",400,600),("600+",600,10**12))
    for outcome in ("all","success","failure"):
        eps=episodes if outcome=="all" else [e for e in episodes if bool(e.get("success"))==(outcome=="success")]
        for label,lo,hi in bins:
            d=[x for e in eps for x in e.get("decisions",[]) if lo<=int(x.get("frame",0))<hi]
            def vals(key): return [x[key] for x in d if x.get(key) is not None]
            outside=vals("zbar1_outside_old")
            outside_a=[[x["zbar1_outside_old_by_arm"][a] for x in d if "zbar1_outside_old_by_arm" in x] for a in range(2)]
            sat=[[x["g_theta_clip_saturation_by_arm"][a] for x in d if "g_theta_clip_saturation_by_arm" in x] for a in range(2)]
            sign=[[x["gripper_sign_changed_by_arm"][a] for x in d if "gripper_sign_changed_by_arm" in x
                   and x["gripper_sign_changed_by_arm"][a] is not None] for a in range(2)]
            delta=vals("zbar_delta_norm"); coherence=vals("coherence")
            rows.append((stage,outcome,label,len(d),_pct(sum(outside),len(outside)),
                *[_pct(sum(v),len(v)) for v in outside_a],
                *[float(np.mean(v)) if v else None for v in sat],
                *[_pct(sum(v),len(v)) for v in sign],
                np.percentile(delta,[50,90]).tolist() if delta else None,
                np.percentile(coherence,[50,90]).tolist() if coherence else None))
    return rows


def render_report():
    start_path=LOGS/"source_hashes_start.json"
    start=read_json(start_path) if start_path.is_file() else {}
    start_files=start.get("files",{})
    end_files,missing_end=_input_end_manifest()
    changed={key:{"start":start_files.get(key,{}).get("sha256"),"end":end_files.get(key,{}).get("sha256")}
        for key in sorted(set(start_files)|set(end_files))
        if start_files.get(key,{}).get("sha256")!=end_files.get(key,{}).get("sha256")}
    write_json(LOGS/"source_hashes_end.json",{"files":end_files,"missing":missing_end})
    write_json(LOGS/"input_changes.json",{"changed":bool(changed),"entries":changed})
    mtime0=start.get("protected_mtime",{}); mtime1=_mtime_manifest(PROTECTED_ROOTS)
    mtime_changed={p:{"start":mtime0.get(p),"end":mtime1.get(p)}
        for p in sorted(set(mtime0)|set(mtime1)) if mtime0.get(p)!=mtime1.get(p)}
    write_json(LOGS/"protected_mtime_end.json",{"changed":mtime_changed})
    branch=subprocess.check_output(["git","-C",str(ROOT),"branch","--show-current"],text=True).strip()
    head=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    commits=subprocess.check_output(["git","-C",str(ROOT),"log","--oneline",
        f"{EXPECTED_ANCESTOR}..HEAD"],text=True).splitlines()
    smi=sorted(str(p.relative_to(LOGS)) for p in LOGS.glob("*.nvidia-smi.txt"))
    s0=(_get_result("S0") or {}).get("result",{})
    lines=["# Graph Critic v2.1pf — P_lambda posterior-conditioned flow","",
        f"생성 시각: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}","","## 1. 동기화와 입력","",
        f"- branch {branch}; HEAD {head}; 기준 ancestor {EXPECTED_ANCESTOR}.",
        f"- jax.devices() {s0.get('jax_devices')}.",
        f"- 입력 변경 {bool(changed)}; 변경 항목 {changed}; 누락 {missing_end}.",
        f"- 보호 경로 mtime 변경 {mtime_changed}; nvidia-smi 파일 {smi}.","",
        "| 입력 | 경로 | 시작 SHA256 | 보고 시 SHA256 |","|---|---|---|---|"]
    for key in sorted(set(start_files)|set(end_files)):
        p=start_files.get(key,{}).get("path",end_files.get(key,{}).get("path","—"))
        lines.append(f"| {key} | {p} | {start_files.get(key,{}).get('sha256','—')} | {end_files.get(key,{}).get('sha256','—')} |")
    lines.extend(("","## 2. 결과 표",""))
    offline=[]
    for step in E0_STEPS:
        name=f"E0_{step}"; record=_get_result(name); value=(record or {}).get("result",{})
        offline.append((step,value.get("successes"),value.get("success_rate"),value.get("success_length_p50"),
                        record.get("status") if record else "미실행"))
    _md_table(lines,("checkpoint","성공 수","성공률","성공 길이 p50","상태"),offline)
    online_rows=[]; total_steps=0
    base=_get_result("E0_100000"); baseval=(base or {}).get("result",{})
    online_rows.append((0,"—",baseval.get("success_rate"),baseval.get("success_length_p50"),0,
                        None,None,None,None,None))
    for r in range(1,5):
        c=_get_result(f"collect_{r}"); e=_get_result(f"E{r}"); g=_get_result(f"graph_{r}")
        cv=(c or {}).get("result",{}); ev=(e or {}).get("result",{}); gv=(g or {}).get("result",{})
        total_steps+=int(cv.get("env_step_sum",0)); bridges=gv.get("bridges",{})
        online_rows.append((r,cv.get("success_rate"),ev.get("success_rate"),ev.get("success_length_p50"),
            total_steps,gv.get("nodes"),bridges.get("online_offline"),bridges.get("online_same_episode"),
            bridges.get("online_cross_episode"),gv.get("reachable_node_fraction")))
    _md_table(lines,("round","수집 성공률","평가 성공률","평가 성공 길이 p50","누적 수집 env step","노드 수",
        "bridge 온-오프","온-같은 episode","온-다른 episode","reachable 비율"),online_rows)
    lines.extend(("","### 참조값","","| 항목 | 값 |","|---|---|",
        "| v2.1gf-trf F1 25k/50k/75k/100k | 12 (516.5) / 42 (505) / 36 (455) / 40 (449) |",
        "| v2.1gf-tro 평가 r0–r4 | 40 (449) / 32 (556) / 18 (512) / 16 (504.5) / 20 (508.5) |",
        "| v2.1gf-tro 수집 r1–r4 | 30 / 24 / 14 / 24 |",
        "| BC / GSR / 그래프 선택 N=32 | 43.6 (594.9) / 42.0 (463.2) / 40.0 (397.6) |"))
    lines.extend(("","## 3. 상수와 풀이 확인",""))
    pf=read_json(W_OUT/"pf_constants.json") if (W_OUT/"pf_constants.json").is_file() else {}
    unit=(_get_result("U") or {}).get("result",{})
    if not unit:
        unit_path=W_OUT/"checks/unit.json"
        unit=read_json(unit_path) if unit_path.is_file() else {}
    _md_table(lines,("상수","값"),[(k,pf.get(k)) for k in ("kappa_T","tau_T","kappa_z",
        "kappa_z_excluded_d_le_1e-8","epsilon","rho","inverse_beta","M","T","solver_T","conditions")])
    _md_table(lines,("시험","결과"),list(unit.get("unit",{}).items()))
    _md_table(lines,("풀이 대조 항목","값"),list(unit.get("solver_comparison",{}).items()))
    lines.extend(("","## 4. 라벨 진단",""))
    label_rows=[]
    for r in range(5):
        path=W_OUT/("labels" if r==0 else f"round_{r}/labels")/"summary.json"
        summary=read_json(path) if path.is_file() else {}
        for v in range(3):
            for split in ("offline","online"):
                for k,cond in enumerate(CONDITIONS):
                    d=summary.get("diagnostics",{}).get(f"variant_{v}_{split}_k{k}")
                    if d: label_rows.append((r,v,split,k,cond,d.get("valid_rows"),d.get("is_vertex_fraction"),
                        d.get("support_p50_p90"),d.get("other_demo_mass_mean"),d.get("source_ratio_p50"),
                        d.get("ybar1_norm_p50_p90"),d.get("mprev_fraction")))
    _md_table(lines,("L round","변형","행 그룹","k","(alpha,eta)","valid","is_vertex","support p50/p90",
        "other_demo_mass mean","source_ratio p50","norm ybar1 p50/p90","m_prev=1 비율"),label_rows)
    lines.extend(("","## 5. Flow 학습",""))
    flow_rows=[]
    for r,stage in [(0,"F0"),(1,"F1"),(2,"F2"),(3,"F3"),(4,"F4")]:
        result=(_get_result(stage) or {}).get("result",{})
        for step,digest in sorted(result.get("checkpoints",{}).items(),key=lambda kv:int(kv[0])):
            flow_rows.append((r,int(step),digest,result.get("seconds"),result.get("mse_5k")))
    _md_table(lines,("round","checkpoint","SHA256","학습 초","MSE 5k 기록"),flow_rows)
    lines.extend(("","## 6. 결정 진단",""))
    episode_sources=[(f"E0_{s}",W_OUT/"eval"/f"E0_{s}/episodes.jsonl") for s in E0_STEPS]
    episode_sources += [(f"E{r}",W_OUT/"eval"/f"E{r}/episodes.jsonl") for r in range(1,5)]
    episode_sources += [(f"collect_{r}",W_OUT/f"round_{r}/collection/episodes.jsonl") for r in range(1,5)]
    diagnostic_rows=[]
    for stage,path in episode_sources: diagnostic_rows.extend(_decision_rows(stage,path))
    _md_table(lines,("stage","결과","frame","결정 수","old 밖 전체","arm0","arm1",
        "g_theta 포화 arm0","arm1","그리퍼 부호 변경 arm0","arm1","zbar_delta p50/p90","coherence p50/p90"),
        diagnostic_rows)
    lines.extend(("","## 7. 진행 단계 도달 비율",""))
    progress=[]; progress_names=("lid","lift","deliver","payload_bin","trash_bin")
    for stage,path in episode_sources:
        eps=_read_episodes(path)
        for outcome in ("success","failure"):
            chosen=[e for e in eps if bool(e.get("success"))==(outcome=="success")]
            reached=[]
            for i in range(5):
                reached.append(_pct(sum(len(e.get("progress_first_frame",[]))>i and
                    e["progress_first_frame"][i] is not None for e in chosen),len(chosen)))
            progress.append((stage,outcome,len(chosen),*reached))
    _md_table(lines,("stage","outcome","episodes",*progress_names),progress)
    lines.extend(("","## 8. 확인, 자원, 실패·건너뜀·stale",""))
    resources=[]; checks=[]
    for stage in STAGES:
        record=_get_result(stage)
        if not record:
            resources.append((stage,"미실행",None,None,None,None,None,None,None,None,None)); continue
        resources.append((stage,record.get("status"),record.get("exit_code"),record.get("MemoryMax"),
            record.get("W"),record.get("wall_time_seconds"),record.get("throughput"),record.get("throughput_unit"),
            record.get("max_process_tree_PSS_bytes"),record.get("max_process_tree_RSS_bytes"),record.get("GPU")))
        if record.get("failed_checks"):
            checks.append((stage,record["failed_checks"]))
        elif stage=="U" and unit.get("failed_checks"):
            checks.append((stage,unit["failed_checks"]))
    _md_table(lines,("stage","status","exit","MemoryMax","W","wall s","throughput","unit","max PSS","max RSS","GPU"),resources)
    lines.extend(("","### failed_checks","")); _md_table(lines,("stage","failed_checks"),checks)
    stale_out=sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*.stale.*"))
    stale_results=sorted(p.name for p in LOGS.glob("*.result.stale.*.json"))
    skipped=[(s,(_get_result(s) or {}).get("missing")) for s in STAGES
             if (_get_result(s) or {}).get("status","").startswith("skipped")]
    failures=[(s,(_get_result(s) or {}).get("error")) for s in STAGES
              if (_get_result(s) or {}).get("status")=="failed"]
    fixes=subprocess.check_output(["git","-C",str(ROOT),"log","--oneline","--grep=^Fix v2.1pf",
        f"{EXPECTED_ANCESTOR}..HEAD"],text=True).splitlines()
    lines.extend(("",f"- 실패 {failures}; 건너뜀 {skipped}; stale outputs {stale_out}; stale results {stale_results}.",
        f"- R4 수정 커밋 {fixes}; 입력 변경 {changed}; 보호 경로 mtime 변경 {mtime_changed}."))
    lines.extend(("","## 9. 산출물, 커밋, push 명령","",
        f"- 산출물 {W_OUT}; 보고서 {REPORT}.","- QC: 변경 없음; FQL: 변경 없음; DQC: 변경 없음.",
        *[f"- {line}" for line in commits],"","### push 명령","",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"report":str(REPORT),"sha256":sha(REPORT),"input_changed":bool(changed),
        "protected_mtime_changed":bool(mtime_changed),"missing_inputs":missing_end,"stage_count":len(STAGES)}


def _is_complete(stage):
    path=LOGS/f"{stage}.result.json"
    if stage in ("S0","report") or not path.is_file(): return False
    record=read_json(path)
    return record.get("exit_code")==0 and record.get("status")=="completed" and \
        record.get("dependency_sha256")==dependency_sha256(stage)


def _dependents(stage):
    found=set(); frontier=[stage]
    while frontier:
        parent=frontier.pop()
        for child,required in DEPENDS.items():
            if parent in required and child not in found:
                found.add(child); frontier.append(child)
    return sorted(found,key=lambda name:STAGES.index(name))


def prepare_stage(stage):
    if stage not in DEPENDS: raise ValueError(f"unknown stage {stage}")
    if _is_complete(stage): return {"action":"skip_complete","stage":stage}
    if stage!="report":
        stamp=time.strftime("%Y%m%d%H%M%S")
        old=LOGS/f"{stage}.result.json"
        if old.exists(): old.rename(LOGS/f"{stage}.result.stale.{stamp}.json")
        output=Path(stage_output(stage))
        if stage!="S0" and output.exists() and not output.is_symlink():
            output.rename(output.with_name(output.name+f".stale.{stamp}"))
        for dependent in _dependents(stage):
            path=LOGS/f"{dependent}.result.json"
            if path.exists(): path.rename(LOGS/f"{dependent}.result.stale.{stamp}.json")
    return {"action":"run","stage":stage,"dependency_sha256":dependency_sha256(stage)}


def prerequisite_failures(stage):
    failures=[]
    for prerequisite in DEPENDS[stage]:
        path=LOGS/f"{prerequisite}.result.json"
        if not path.is_file(): failures.append(prerequisite); continue
        if read_json(path).get("exit_code")!=0: failures.append(prerequisite)
    return failures


def record_skipped(stage):
    missing=prerequisite_failures(stage)
    write_json(LOGS/f"{stage}.result.json",{"stage":stage,"exit_code":3,"status":"skipped_prerequisite",
        "missing":missing,"dependency_sha256":dependency_sha256(stage),"MemoryMax":0,"MemoryMax_bytes":0,"W":0,
        "wall_time_seconds":0.0,"wall_seconds":0.0,"throughput":None,"throughput_unit":None,
        "max_process_tree_PSS_bytes":0,"max_process_tree_RSS_bytes":0,"GPU_requested":stage in GPU_STAGES,
        "GPU_used":[],"GPU":False,"failed_checks":["skipped_prerequisite"],"output_paths":[stage_output(stage)]})
    return missing


def record_launch_failure(stage,exit_code,memory_max,workers,console):
    write_json(LOGS/f"{stage}.result.json",{"stage":stage,"exit_code":int(exit_code),"status":"failed",
        "dependency_sha256":dependency_sha256(stage),"MemoryMax":int(memory_max),"MemoryMax_bytes":int(memory_max),
        "W":int(workers),"wall_time_seconds":None,"wall_seconds":None,"throughput":None,"throughput_unit":None,
        "max_process_tree_PSS_bytes":None,"max_process_tree_RSS_bytes":None,"GPU_requested":stage in GPU_STAGES,
        "GPU_used":[],"GPU":None,"failed_checks":["systemd_stage_launch"],"output_paths":[stage_output(stage)],
        "console_log":str(console),"error":{"exit_code":int(exit_code)}})


def dry_run():
    print("stages:")
    for stage in STAGES:
        print(f"  {stage}: prerequisites={','.join(DEPENDS[stage]) or 'none'}; "
              f"inputs={','.join(str(x) for x in dependency_paths(stage).values()) or '—'}; "
              f"output={stage_output(stage)}")
    print("inputs:")
    for key,path in sorted(input_paths().items()): print(f"  {'있음' if path.is_file() else '없음'} {key}: {path}")


def _cli():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("stage",nargs="?"); parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--stage",dest="stage_option"); parser.add_argument("--prepare")
    parser.add_argument("--prerequisites"); parser.add_argument("--record-skipped")
    parser.add_argument("--record-launch-failure",nargs=5); parser.add_argument("-h","--help",action="store_true")
    args=parser.parse_args()
    if args.help:
        print("usage: v21pf_flow.py STAGE | unit | --dry-run | --stage NAME | --prepare NAME | --prerequisites NAME")
        return 0
    if args.dry_run:
        if args.stage or args.stage_option or args.prepare or args.prerequisites: return 2
        dry_run(); return 0
    if args.prepare:
        print(json.dumps(prepare_stage(args.prepare),ensure_ascii=False)); return 0
    if args.prerequisites:
        print(json.dumps(prerequisite_failures(args.prerequisites),ensure_ascii=False)); return 0
    if args.record_skipped:
        print(json.dumps({"missing":record_skipped(args.record_skipped)},ensure_ascii=False)); return 0
    if args.record_launch_failure:
        stage,rc,memory,workers,console=args.record_launch_failure
        record_launch_failure(stage,int(rc),int(memory),int(workers),console); return 0
    if args.stage=="unit":
        print(json.dumps(unit_tests(),ensure_ascii=False,sort_keys=True)); return 0
    stage=args.stage_option or args.stage
    if not stage or stage not in DEPENDS:
        parser.print_usage(sys.stderr); return 2
    missing=prerequisite_failures(stage)
    if missing:
        record_skipped(stage); return 3
    prepared=prepare_stage(stage)
    if prepared["action"]=="skip_complete":
        print(json.dumps(prepared,ensure_ascii=False),flush=True); return 0
    return run_stage(stage)


if __name__=="__main__":
    raise SystemExit(_cli())
