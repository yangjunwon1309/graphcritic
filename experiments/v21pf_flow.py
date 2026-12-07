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
from functools import partial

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
PD_ITERATIONS = 60
PD_SIGMA = 0.1
EPS = 1e-6
RHO = 0.01
BETA = 1.0
M_SAMPLES = 3
CONDITIONS = ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0),
              (0.0, 1.0), (0.5, 1.0), (1.0, 1.0))
FLOW_STEPS_BY_ROUND = {r: 100000 + 20000 * r for r in range(5)}
E0_STEPS = (25000, 50000, 75000, 100000)
LABEL_BLOCK = 4096
SOLVE_BATCH = 8192
CHAIN_SOLVE_BATCH = 2048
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


def write_json_if_changed(path: Path, value):
    path = Path(path)
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == payload:
        return False
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
    return True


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
              "conditions": [list(x) for x in CONDITIONS], "K": PD_ITERATIONS,
              "centering_sigma": PD_SIGMA}
        write_json_if_changed(W_OUT / "pf_constants.json", pf)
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
    write_json_if_changed(LOGS / "S0_gate.json", result)
    if not result["passed"]: raise RuntimeError(f"S0 failed: missing={missing}; mismatches={mismatches}")
    write_json_if_changed(LOGS / "source_hashes_start.json",
                          {"files": files, "protected_mtime": result["protected_mtime"]})
    return result


_PD_KERNEL = None


def _configured_k():
    path=W_OUT/"pf_constants.json"
    if path.is_file():
        return int(read_json(path).get("K",PD_ITERATIONS))
    return PD_ITERATIONS


def _project_simplex_jax(values, mask):
    import jax.numpy as jnp
    active = jnp.sum(mask.astype(jnp.int32), axis=-1)
    ordered = jnp.sort(jnp.where(mask, values, -jnp.inf), axis=-1)[..., ::-1]
    cumulative = jnp.cumsum(ordered, axis=-1)
    ranks = jnp.arange(1, 17, dtype=values.dtype)
    condition = (ordered - (cumulative - 1.0) / ranks > 0.0) & (active[..., None] >= ranks.astype(jnp.int32))
    rho_idx = jnp.maximum(jnp.max(jnp.where(condition, ranks.astype(jnp.int32), 0), axis=-1), 1)
    theta = (jnp.take_along_axis(cumulative, (rho_idx - 1)[..., None], axis=-1)[..., 0] - 1.0) / rho_idx
    return jnp.where(mask, jnp.maximum(values - theta[..., None], 0.0), 0.0)


def _pd_kernel():
    global _PD_KERNEL
    if _PD_KERNEL is not None:
        return _PD_KERNEL
    import jax
    import jax.numpy as jnp

    @partial(jax.jit, static_argnums=(10,))
    def solve(ga, gz, lin, wz, mask, kt, kz, rho, eps, sigma, max_iterations):
        dtype = jnp.float64
        mask_f = mask.astype(dtype)
        active_count = jnp.sum(mask_f, axis=1)
        min_lin = jnp.min(jnp.where(mask, lin, jnp.inf), axis=1)
        lin_shift = jnp.where(mask, lin - min_lin[:, None], 0.0)
        max_lin = jnp.max(jnp.where(mask, lin_shift, 0.0), axis=1)
        max_a = jnp.max(jnp.where(mask, jnp.diagonal(ga, axis1=1, axis2=2), 0.0), axis=1)
        max_z = jnp.max(jnp.where(mask, jnp.diagonal(gz, axis1=1, axis2=2), 0.0), axis=1)
        scale = (1.0 + max_lin + kt * jnp.sqrt(jnp.maximum(max_a, 0.0))
                 + wz * kz * jnp.sqrt(jnp.maximum(max_z, 0.0)))
        lin_s = lin_shift / scale[:, None]
        kt_s = kt / scale
        kz_s = kz / scale
        rho_s = rho / scale
        eye = jnp.eye(16, dtype=dtype)

        def value_grad(lam):
            ba = jnp.einsum("bij,b...j->b...i", ga, lam)
            bz = jnp.einsum("bij,b...j->b...i", gz, lam)
            qa = jnp.maximum(jnp.sum(lam * ba, axis=-1), 0.0)
            qz = jnp.maximum(jnp.sum(lam * bz, axis=-1), 0.0)
            ra = jnp.sqrt(qa + eps * eps)
            rz = jnp.sqrt(qz + eps * eps)
            extra = (1,) * (lam.ndim - 2)
            lin_e = lin_s.reshape((lin_s.shape[0],) + extra + (16,))
            kt_e = kt_s.reshape((kt_s.shape[0],) + extra)
            kz_e = kz_s.reshape((kz_s.shape[0],) + extra)
            rho_e = rho_s.reshape((rho_s.shape[0],) + extra)
            wz_e = wz.reshape((wz.shape[0],) + extra)
            grad = (lin_e + kt_e[..., None] * ba / ra[..., None]
                    + (wz_e * kz_e)[..., None] * bz / rz[..., None] + rho_e[..., None] * lam)
            return grad, ba, bz, ra, rz

        def residual(lam, mu, nu):
            grad, _, _, _, _ = value_grad(lam)
            extra = (1,) * (lam.ndim - 2)
            mask_e = mask.reshape((mask.shape[0],) + extra + (16,))
            active_e = active_count.reshape((active_count.shape[0],) + extra)
            nu_e = nu[..., None]
            rd = jnp.where(mask_e, grad - mu + nu_e, 0.0)
            rp = jnp.sum(lam, axis=-1) - 1.0
            gap = jnp.sum(lam * mu, axis=-1) / active_e
            rc = jnp.where(mask_e, lam * mu - sigma * gap[..., None], 0.0)
            norm = jnp.sqrt(jnp.sum(rd * rd, axis=-1) + rp * rp + jnp.sum(rc * rc, axis=-1))
            return rd, rp, rc, gap, norm

        lam = mask_f / active_count[:, None]
        mu = mask_f
        nu = jnp.zeros((ga.shape[0],), dtype=dtype)
        rd, rp, rc, gap, _ = residual(lam, mu, nu)
        converged = (gap <= 1e-12) & (jnp.max(jnp.abs(rd), axis=1) <= 1e-10) & (jnp.abs(rp) <= 1e-12)
        iterations = jnp.zeros((ga.shape[0],), dtype=jnp.int32)

        def body(step, carry):
            lam, mu, nu, converged, iterations = carry
            grad, ba, bz, ra, rz = value_grad(lam)
            qa = jnp.maximum(jnp.sum(lam * ba, axis=1), 0.0)
            qz = jnp.maximum(jnp.sum(lam * bz, axis=1), 0.0)
            hess_a = ga / ra[:, None, None] - (ba[:, :, None] * ba[:, None, :]) / ra[:, None, None]**3
            hess_z = gz / rz[:, None, None] - (bz[:, :, None] * bz[:, None, :]) / rz[:, None, None]**3
            hess = kt_s[:, None, None] * hess_a + (wz * kz_s)[:, None, None] * hess_z + rho_s[:, None, None] * eye
            rd, rp, rc, gap, norm0 = residual(lam, mu, nu)
            safe_lam = jnp.where(mask, lam, 1.0)
            ratio = jnp.where(mask, mu / safe_lam, 0.0)
            matrix = hess + jnp.eye(16, dtype=dtype)[None, :, :] * ratio[:, :, None]
            pair_mask = mask[:, :, None] & mask[:, None, :]
            matrix = jnp.where(pair_mask, matrix, 0.0) + jnp.eye(16, dtype=dtype)[None, :, :] * (~mask).astype(dtype)[:, :, None]
            rhs = jnp.where(mask, -rd - rc / safe_lam, 0.0)
            one = mask_f
            # Congruence scaling preserves the Newton equations while keeping
            # tiny-lambda coordinates from dominating the float64 Schur solve.
            diagonal_scale = jnp.sqrt(jnp.maximum(jnp.diagonal(matrix, axis1=1, axis2=2),
                                                   jnp.finfo(dtype).tiny))
            matrix_scaled = matrix / diagonal_scale[:, :, None] / diagonal_scale[:, None, :]
            rhs_scaled = rhs / diagonal_scale
            one_scaled = one / diagonal_scale
            solved_scaled = jnp.linalg.solve(matrix_scaled,
                jnp.stack((rhs_scaled, one_scaled), axis=-1))
            a = solved_scaled[:, :, 0] / diagonal_scale
            b = solved_scaled[:, :, 1] / diagonal_scale
            schur = jnp.sum(one * b, axis=1)
            # Schur complement for sum(dlambda) = -r_p:
            # sum(a) - sum(b) * dnu = -r_p.
            dnu = (rp + jnp.sum(one * a, axis=1)) / schur
            dlam = a - b * dnu[:, None]
            dmu = jnp.where(mask, (-rc - mu * dlam) / safe_lam, 0.0)
            denom_lam = jnp.where(dlam < 0.0, dlam, -1.0)
            denom_mu = jnp.where(dmu < 0.0, dmu, -1.0)
            ratio_lam = jnp.where(mask & (dlam < 0.0), -lam / denom_lam, jnp.inf)
            ratio_mu = jnp.where(mask & (dmu < 0.0), -mu / denom_mu, jnp.inf)
            step_p = jnp.minimum(1.0, 0.99 * jnp.min(ratio_lam, axis=1))
            step_d = jnp.minimum(1.0, 0.99 * jnp.min(ratio_mu, axis=1))
            step0 = jnp.minimum(step_p, step_d)
            candidates = step0[:, None] * jnp.power(0.5, jnp.arange(20, dtype=dtype))[None, :]
            lam_try = lam[:, None, :] + candidates[:, :, None] * dlam[:, None, :]
            mu_try = mu[:, None, :] + candidates[:, :, None] * dmu[:, None, :]
            nu_try = nu[:, None] + candidates * dnu[:, None]
            _, _, _, _, norm_try = residual(lam_try, mu_try, nu_try)
            acceptable = norm_try <= (1.0 - 0.01 * candidates) * norm0[:, None]
            any_ok = jnp.any(acceptable, axis=1)
            index = jnp.where(any_ok, jnp.argmax(acceptable.astype(jnp.int32), axis=1), 19)
            step_size = jnp.take_along_axis(candidates, index[:, None], axis=1)[:, 0]
            step_size = jnp.where(converged, 0.0, step_size)
            next_lam = lam + step_size[:, None] * dlam
            next_mu = mu + step_size[:, None] * dmu
            next_nu = nu + step_size * dnu
            next_lam = jnp.where(mask, next_lam, 0.0)
            next_mu = jnp.where(mask, next_mu, 0.0)
            rd1, rp1, rc1, gap1, _ = residual(next_lam, next_mu, next_nu)
            done_now = (gap1 <= 1e-12) & (jnp.max(jnp.abs(rd1), axis=1) <= 1e-10) & (jnp.abs(rp1) <= 1e-12)
            newly_done = (~converged) & done_now
            next_iterations = jnp.where(newly_done, step + 1, iterations)
            return next_lam, next_mu, next_nu, converged | done_now, next_iterations

        lam, mu, nu, converged, iterations = jax.lax.fori_loop(
            0, max_iterations, body, (lam, mu, nu, converged, iterations))
        iterations = jnp.where(converged, iterations, max_iterations)
        lam_out = jnp.where(mask & (lam > 1e-10), lam, 0.0)
        lam_out = lam_out / jnp.sum(lam_out, axis=1, keepdims=True)
        diag_a = jnp.diagonal(ga, axis1=1, axis2=2)
        diag_z = jnp.diagonal(gz, axis1=1, axis2=2)
        vertices = (lin + kt * jnp.sqrt(jnp.maximum(diag_a, 0.0) + eps * eps)
                    + wz[:, None] * kz * jnp.sqrt(jnp.maximum(diag_z, 0.0) + eps * eps) + 0.5 * rho)
        chosen = jnp.argmin(jnp.where(mask, vertices, jnp.inf), axis=1)
        vertex = jax.nn.one_hot(chosen, 16, dtype=dtype)
        value_out = jnp.sum(lam_out * lin, axis=1) + kt * jnp.sqrt(
            jnp.maximum(jnp.einsum("bi,bij,bj->b", lam_out, ga, lam_out), 0.0) + eps * eps)
        value_out += wz * kz * jnp.sqrt(jnp.maximum(jnp.einsum("bi,bij,bj->b", lam_out, gz, lam_out), 0.0) + eps * eps)
        value_out += 0.5 * rho * jnp.sum(lam_out * lam_out, axis=1)
        vertex_value = jnp.sum(vertex * lin, axis=1) + kt * jnp.sqrt(jnp.maximum(jnp.diagonal(ga, axis1=1, axis2=2)[jnp.arange(ga.shape[0]), chosen], 0.0) + eps * eps)
        vertex_value += wz * kz * jnp.sqrt(jnp.maximum(jnp.diagonal(gz, axis1=1, axis2=2)[jnp.arange(ga.shape[0]), chosen], 0.0) + eps * eps) + 0.5 * rho
        fallback = value_out > vertex_value
        lam_out = jnp.where(fallback[:, None], vertex, lam_out)
        value_out = jnp.where(fallback, vertex_value, value_out)
        lambda_pre_cut = jnp.where(fallback[:, None], vertex, lam)
        grad_pre_cut, _, _, r_a_pre_cut, r_z_pre_cut = value_grad(lambda_pre_cut)
        projected_pre_cut = _project_simplex_jax(lambda_pre_cut - grad_pre_cut, mask)
        pg_res_pre_cut = jnp.max(jnp.abs(lambda_pre_cut - projected_pre_cut), axis=1)
        grad_out, _, _, _, _ = value_grad(lam_out)
        projected = _project_simplex_jax(lam_out - grad_out, mask)
        pg_res = jnp.max(jnp.abs(lam_out - projected), axis=1)
        return (lam_out, value_out, iterations, converged, fallback, pg_res,
                pg_res_pre_cut, r_a_pre_cut, r_z_pre_cut, lam)

    _PD_KERNEL = solve
    return _PD_KERNEL


def solve_pd(ga, gz, lin, wz, mask, *, kappa_t, kappa_z, rho=RHO, eps=EPS, sigma=PD_SIGMA,
             K_use=None, batch_size=SOLVE_BATCH):
    import jax
    import jax.numpy as jnp
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("solve_pd requires jax_enable_x64=True before array creation")
    K_use=_configured_k() if K_use is None else int(K_use)
    if K_use < 1: raise ValueError(f"K_use must be positive, got {K_use}")
    batch_size=int(batch_size)
    if batch_size < 1: raise ValueError(f"batch_size must be positive, got {batch_size}")
    values = [np.asarray(ga, np.float64), np.asarray(gz, np.float64), np.asarray(lin, np.float64),
              np.asarray(wz, np.float64), np.asarray(mask, bool)]
    if values[0].ndim != 3 or values[0].shape[1:] != (16, 16):
        raise ValueError(f"G_A must be [B,16,16], got {values[0].shape}")
    if values[1].shape != values[0].shape or values[2].shape != values[0].shape[:1] + (16,) or \
       values[3].shape != values[0].shape[:1] or values[4].shape != values[2].shape:
        raise ValueError("solve_pd input shapes disagree")
    if np.any(values[4].sum(axis=1) == 0):
        raise ValueError("simplex mask has an empty row")
    device=jax.devices()[0]
    device_values=[jax.device_put(jnp.asarray(value),device) for value in values]
    outputs = [[] for _ in range(10)]
    started = time.perf_counter()
    for lo in range(0, len(values[2]), batch_size):
        hi = min(lo + batch_size, len(values[2])); count = hi - lo
        block = [v[lo:hi] for v in device_values]
        if count < batch_size:
            pad = batch_size - count
            block[0] = jnp.pad(block[0], ((0,pad),(0,0),(0,0)))
            block[1] = jnp.pad(block[1], ((0,pad),(0,0),(0,0)))
            block[2] = jnp.pad(block[2], ((0,pad),(0,0)))
            block[3] = jnp.pad(block[3], (0,pad))
            block[4] = jnp.pad(block[4], ((0,pad),(0,0))).at[count:,0].set(True)
        result = _pd_kernel()(*block, jnp.float64(kappa_t),
                              jnp.float64(kappa_z), jnp.float64(rho), jnp.float64(eps),
                              jnp.float64(sigma), K_use)
        for bucket, array in zip(outputs, result):
            bucket.append(np.asarray(array)[:count])
    result = tuple(np.concatenate(bucket,axis=0) for bucket in outputs)
    solve_pd.last_pre_pg = result[6]
    solve_pd.last_r_a_pre_cut = result[7]
    solve_pd.last_r_z_pre_cut = result[8]
    solve_pd.last_lambda_raw = result[9]
    # Diagnostic elapsed time is intentionally kept outside the solver return tuple.
    solve_pd.last_seconds = time.perf_counter() - started
    return result[:6]


def _precompile_label_solvers(K_use):
    """Compile the only label-solver shapes used by L0 before processing rows."""
    K_use = int(K_use)
    shapes = list(dict.fromkeys(((SOLVE_BATCH, K_use), (SOLVE_BATCH, 200),
                                 (CHAIN_SOLVE_BATCH, K_use))))
    for batch_size, K in shapes:
        ga = np.zeros((batch_size, 16, 16), dtype=np.float32)
        gz = np.zeros_like(ga)
        lin = np.zeros((batch_size, 16), dtype=np.float32)
        wz = np.zeros((batch_size,), dtype=np.float32)
        mask = np.zeros((batch_size, 16), dtype=bool)
        mask[:, 0] = True
        started = time.perf_counter()
        solve_pd(ga, gz, lin, wz, mask, kappa_t=1.0, kappa_z=1.0,
                 K_use=K, batch_size=batch_size)
        print(f"label_solver_precompile K={K} batch={batch_size} "
              f"seconds={time.perf_counter()-started:.3f}", flush=True)


def _enable_pd_x64():
    import jax
    jax.config.update("jax_enable_x64", True)


def _project_simplex_numpy(values, mask):
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    indices = np.flatnonzero(mask)
    result = np.zeros_like(values)
    if not len(indices):
        raise ValueError("simplex mask has no active entries")
    active = values[indices]
    ordered = np.sort(active)[::-1]
    cumulative = np.cumsum(ordered)
    ranks = np.arange(1, len(ordered) + 1, dtype=np.float64)
    good = ordered - (cumulative - 1.0) / ranks > 0.0
    rho = int(np.flatnonzero(good)[-1]) + 1
    theta = (cumulative[rho - 1] - 1.0) / rho
    result[indices] = np.maximum(active - theta, 0.0)
    return result


def _np_objective(lam, ga, gz, lin, wz, kt, kz, rho, eps):
    qa = max(float(lam @ ga @ lam), 0.0); qz = max(float(lam @ gz @ lam), 0.0)
    return float(lin @ lam + kt*math.sqrt(qa+eps*eps)+wz*kz*math.sqrt(qz+eps*eps)+0.5*rho*(lam@lam))


def _np_gradient(lam, ga, gz, lin, wz, kt, kz, rho, eps):
    qa = max(float(lam @ ga @ lam), 0.0); qz = max(float(lam @ gz @ lam), 0.0)
    return (lin + kt*(ga@lam)/math.sqrt(qa+eps*eps)
            + wz*kz*(gz@lam)/math.sqrt(qz+eps*eps) + rho*lam)


def _np_hessian(lam, ga, gz, wz, kt, kz, rho, eps):
    ba = ga @ lam; bz = gz @ lam
    qa = max(float(lam @ ba), 0.0); qz = max(float(lam @ bz), 0.0)
    ra = math.sqrt(qa + eps*eps); rz = math.sqrt(qz + eps*eps)
    return (kt*(ga/ra - np.outer(ba,ba)/(ra**3))
            + wz*kz*(gz/rz - np.outer(bz,bz)/(rz**3)) + rho*np.eye(len(lam)))


def lambda_stability(problems, K_use, K_ref=200, *, kappa_t, kappa_z, rho=RHO,
                     eps=EPS, sigma=PD_SIGMA, return_vectors=False):
    """Compare the same problem batch at K_use and K_ref."""
    arrays=tuple(np.asarray(x) for x in problems)
    use=solve_pd(*arrays,kappa_t=kappa_t,kappa_z=kappa_z,rho=rho,eps=eps,sigma=sigma,K_use=K_use)
    lam_use,j_use,iterations_use,converged_use,_fallback_use,pg_post_use=use
    pg_pre_use=np.asarray(solve_pd.last_pre_pg,dtype=np.float64).copy()
    r_a_use=np.asarray(solve_pd.last_r_a_pre_cut,dtype=np.float64).copy()
    r_z_use=np.asarray(solve_pd.last_r_z_pre_cut,dtype=np.float64).copy()
    reference=solve_pd(*arrays,kappa_t=kappa_t,kappa_z=kappa_z,rho=rho,eps=eps,sigma=sigma,K_use=K_ref)
    lam_ref,j_ref,iterations_ref,converged_ref,_fallback_ref,pg_post_ref=reference
    pg_pre_ref=np.asarray(solve_pd.last_pre_pg,dtype=np.float64).copy()
    r_a_ref=np.asarray(solve_pd.last_r_a_pre_cut,dtype=np.float64).copy()
    r_z_ref=np.asarray(solve_pd.last_r_z_pre_cut,dtype=np.float64).copy()
    d_lambda=np.max(np.abs(np.asarray(lam_use,dtype=np.float64)-np.asarray(lam_ref,dtype=np.float64)),axis=1)
    d_j=np.asarray(j_use,dtype=np.float64)-np.asarray(j_ref,dtype=np.float64)
    result={"K_use":int(K_use),"K_ref":int(K_ref),"problems":int(len(d_lambda)),
        "d_lambda_p50_p99_max":[float(x) for x in np.percentile(d_lambda,[50,99])]+[float(np.max(d_lambda))],
        "d_lambda_le_1e-5_fraction":float(np.mean(d_lambda<=1e-5)),
        "d_lambda_le_1e-3_fraction":float(np.mean(d_lambda<=1e-3)),"dJ_max":float(np.max(d_j)),
        "K_use_converged_fraction":float(np.mean(np.asarray(converged_use,dtype=bool))),
        "K_use_iterations_p50_p99_max":[float(x) for x in np.percentile(iterations_use,[50,99])]+[int(np.max(iterations_use))],
        "K_use_pg_res_pre_p50_p99_max":[float(x) for x in np.percentile(pg_pre_use,[50,99])]+[float(np.max(pg_pre_use))],
        "K_use_pg_res_post_p50_p99_max":[float(x) for x in np.percentile(pg_post_use,[50,99])]+[float(np.max(pg_post_use))],
        "K_use_min_r_A_or_r_Z_le_1e-4_count":int(np.count_nonzero((r_a_use<=1e-4)|(r_z_use<=1e-4))),
        "K_ref_converged_fraction":float(np.mean(np.asarray(converged_ref,dtype=bool))),
        "K_ref_iterations_p50_p99_max":[float(x) for x in np.percentile(iterations_ref,[50,99])]+[int(np.max(iterations_ref))],
        "K_ref_pg_res_pre_p50_p99_max":[float(x) for x in np.percentile(pg_pre_ref,[50,99])]+[float(np.max(pg_pre_ref))],
        "K_ref_pg_res_post_p50_p99_max":[float(x) for x in np.percentile(pg_post_ref,[50,99])]+[float(np.max(pg_post_ref))],
        "K_ref_min_r_A_or_r_Z_le_1e-4_count":int(np.count_nonzero((r_a_ref<=1e-4)|(r_z_ref<=1e-4)))}
    if return_vectors:
        result["_d_lambda_values"]=d_lambda
        result["_dJ_values"]=d_j
    return result


def _lambda_stability_pass(result):
    return (result["d_lambda_le_1e-5_fraction"]>=0.999 and
            result["d_lambda_p50_p99_max"][2]<=1e-3 and result["dJ_max"]<=1e-8)


def _data_lambda_stability_pass(result):
    return (result["d_lambda_le_1e-3_fraction"]>=0.99 and
            result["d_lambda_p50_p99_max"][2]<=1e-2 and result["dJ_max"]<=1e-3)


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
    """Create P_lambda posterior MAP and perturb-and-MAP labels."""
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state
    transport, data, _, _ = _assert_workspace()
    r = int(round_id)
    free_before=int(shutil.disk_usage(W_OUT).free)
    removed_files=[]
    if free_before < 30_000_000_000:
        for previous_round in range(r):
            previous_labels=W_OUT/("labels" if previous_round==0 else f"round_{previous_round}/labels")
            for filename in ("targets.npy","zprev.npy","lambda_stats.npy"):
                path=previous_labels/filename
                if path.is_file():
                    path.unlink(); removed_files.append(str(path))
    free_after=int(shutil.disk_usage(W_OUT).free)
    disk_space={"free_before_bytes":free_before,"free_after_bytes":free_after,
        "removed_files":removed_files,"threshold_delete_bytes":30_000_000_000,
        "threshold_fail_bytes":15_000_000_000}
    write_json(LOGS/f"L{r}.disk_space.json",disk_space)
    if free_after < 15_000_000_000:
        raise RuntimeError(f"label stage disk space below 15 GB after cleanup: {disk_space}")
    folder = data.graph_dir(r)
    destination = W_OUT / ("labels" if r == 0 else f"round_{r}/labels")
    tmp = destination / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    constants = read_json(W_OUT / "constants.json")
    pf = read_json(W_OUT / "pf_constants.json")
    precompile_started = time.perf_counter()
    _precompile_label_solvers(int(pf["K"]))
    precompile_seconds = time.perf_counter() - precompile_started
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
    solver_records=[]
    solver_gap_v_values=[]
    solver_elapsed=0.0
    stability_elapsed=0.0
    stability_capacity = 6*n + 3*24*math.ceil(n/LABEL_BLOCK)*256 + 4096
    stability_tmp = {
        "ga": np.lib.format.open_memmap(tmp/"stability_ga.npy", mode="w+",
            dtype="float32", shape=(stability_capacity,16,16)),
        "gz": np.lib.format.open_memmap(tmp/"stability_gz.npy", mode="w+",
            dtype="float32", shape=(stability_capacity,16,16)),
        "lin": np.lib.format.open_memmap(tmp/"stability_lin.npy", mode="w+",
            dtype="float32", shape=(stability_capacity,16)),
        "wz": np.lib.format.open_memmap(tmp/"stability_wz.npy", mode="w+",
            dtype="float32", shape=(stability_capacity,)),
        "mask": np.lib.format.open_memmap(tmp/"stability_mask.npy", mode="w+",
            dtype="bool", shape=(stability_capacity,16)),
    }
    stability_count=0
    stability_batch_records=[]
    def solve_record(*args, **kwargs):
        nonlocal solver_elapsed,stability_elapsed,stability_count
        result=solve_pd(*args, **kwargs)
        solver_elapsed+=solve_pd.last_seconds
        solver_records.append(tuple(np.asarray(value) for value in result[2:])+
            (np.asarray(solve_pd.last_pre_pg),np.asarray(solve_pd.last_r_a_pre_cut),
             np.asarray(solve_pd.last_r_z_pre_cut)))
        fallback_ids=np.flatnonzero(np.asarray(result[4],dtype=bool))
        if len(fallback_ids):
            ga=np.asarray(args[0],dtype=np.float64); gz=np.asarray(args[1],dtype=np.float64)
            linear=np.asarray(args[2],dtype=np.float64); wz=np.asarray(args[3],dtype=np.float64)
            mask=np.asarray(args[4],dtype=bool); raw_lambda=np.asarray(solve_pd.last_lambda_raw,dtype=np.float64)
            kt=float(kwargs["kappa_t"]); kz=float(kwargs["kappa_z"])
            rho=float(kwargs.get("rho",RHO)); eps=float(kwargs.get("eps",EPS))
            diag_a=np.diagonal(ga,axis1=1,axis2=2); diag_z=np.diagonal(gz,axis1=1,axis2=2)
            vertices=(linear+kt*np.sqrt(np.maximum(diag_a,0.0)+eps**2)
                +wz[:,None]*kz*np.sqrt(np.maximum(diag_z,0.0)+eps**2)+0.5*rho)
            vertex_ids=np.argmin(np.where(mask,vertices,np.inf),axis=1)
            for i in fallback_ids:
                gap=_np_objective(raw_lambda[i],ga[i],gz[i],linear[i],float(wz[i]),kt,kz,rho,eps)-vertices[i,vertex_ids[i]]
                solver_gap_v_values.append(float(gap))
        batch_count=min(256,len(args[2]))
        if batch_count:
            end=stability_count+batch_count
            if end>stability_capacity:
                raise RuntimeError(f"lambda stability sample capacity exceeded: {end}>{stability_capacity}")
            for name,value in zip(("ga","gz","lin","wz","mask"),args[:5]):
                array=np.asarray(value)
                if name!="mask" and array.dtype != np.float32:
                    raise RuntimeError(f"stability input {name} expected float32, got {array.dtype}")
                stability_tmp[name][stability_count:end]=array[:batch_count]
            stability_batch_records.append({"batch_index":len(stability_batch_records),
                "start":stability_count,"problems":batch_count})
            stability_count=end
        return result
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
                lam,jv,iters,converged,fallback,pg_res=solve_record(base["ga"][ids],gz,alpha*base["cost"][ids],
                    eta*mp.astype(np.float32),mask,kappa_t=pf["kappa_T"],kappa_z=pf["kappa_z"],
                    rho=pf["rho"],eps=pf["epsilon"],
                    batch_size=CHAIN_SOLVE_BATCH if eta else SOLVE_BATCH)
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
            lam,jval,iters,converged,fallback,pg_res=solve_record(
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
    goal_path_scale=max(1.0,float(np.max(np.abs(target_head)))) if target_head.size else 1.0
    goal_path_limit=1e-5*goal_path_scale
    if goal_path_max>goal_path_limit: raise RuntimeError(
        f"goal path roundtrip={goal_path_max} limit={goal_path_limit} scale={goal_path_scale}")
    for value in output.values(): value.flush()
    hashes={f"{key}.npy":sha(destination/f"{key}.npy") for key in output}
    solver_values=[np.concatenate([record[i] for record in solver_records]) for i in range(4)]
    iterations_all,converged_all,fallback_all,pg_all=solver_values
    pg_pre_all=np.concatenate([record[4] for record in solver_records])
    r_a_all=np.concatenate([record[5] for record in solver_records])
    r_z_all=np.concatenate([record[6] for record in solver_records])
    gap_values=np.asarray(solver_gap_v_values,dtype=np.float64)
    for value in stability_tmp.values():
        value.flush()
    stability_d_lambda=[]; stability_dj=[]
    stability_started=time.perf_counter()
    for lo in range(0,stability_count,SOLVE_BATCH):
        hi=min(stability_count,lo+SOLVE_BATCH)
        batch=tuple(np.asarray(stability_tmp[name][lo:hi]) for name in ("ga","gz","lin","wz","mask"))
        diagnostic=lambda_stability(batch,int(pf["K"]),200,
            kappa_t=pf["kappa_T"],kappa_z=pf["kappa_z"],rho=pf["rho"],
            eps=pf["epsilon"],return_vectors=True)
        stability_d_lambda.append(diagnostic.pop("_d_lambda_values"))
        stability_dj.append(diagnostic.pop("_dJ_values"))
    stability_elapsed=time.perf_counter()-stability_started
    if stability_d_lambda:
        all_d_lambda=np.concatenate(stability_d_lambda); all_dj=np.concatenate(stability_dj)
        for record in stability_batch_records:
            lo=record.pop("start"); hi=lo+record["problems"]
            dl=all_d_lambda[lo:hi]; dj=all_dj[lo:hi]
            record.update({"d_lambda_p99":float(np.percentile(dl,99)),
                "d_lambda_max":float(np.max(dl)),"dJ_max":float(np.max(dj))})
    solver_summary={
        "iterations_p50_p99_max":[float(x) for x in np.percentile(iterations_all,[50,99])]+[int(np.max(iterations_all))],
        "converged_fraction":float(np.mean(converged_all.astype(bool))),
        "fallback_count":int(np.count_nonzero(fallback_all)),
        "fallback_nonconverged_fraction":(float(np.mean(~converged_all.astype(bool)[fallback_all.astype(bool)]))
            if np.any(fallback_all) else 0.0),
        "pg_res_p50_p99_max":[float(x) for x in np.percentile(pg_all,[50,99])]+[float(np.max(pg_all))],
        "pg_res_pre_p50_p99_max":[float(x) for x in np.percentile(pg_pre_all,[50,99])]+[float(np.max(pg_pre_all))],
        "min_r_A_or_r_Z_le_1e-4_count":int(np.count_nonzero((r_a_all<=1e-4)|(r_z_all<=1e-4))),
        "min_r_A_or_r_Z_le_1e-4_fraction":float(np.mean((r_a_all<=1e-4)|(r_z_all<=1e-4))),
        "fallback_gap_v_p50_p99_max":([float(x) for x in np.percentile(gap_values,[50,99])]+
            [float(np.max(gap_values))] if len(gap_values) else [None,None,0.0]),
        "seconds":float(solver_elapsed),"problems":int(len(iterations_all))}
    if stability_d_lambda:
        solver_summary["lambda_stability_batch_diagnostics"]={
            "K_use":int(pf["K"]),"K_ref":200,"batch_size":256,
            "batch_count":len(stability_batch_records),"problem_count":int(len(all_d_lambda)),
            "d_lambda_p99":float(np.percentile(all_d_lambda,99)),
            "d_lambda_max":float(np.max(all_d_lambda)),"dJ_max":float(np.max(all_dj)),
            "extra_solver_seconds":float(stability_elapsed),"batches":stability_batch_records,
            "padded_solver_batch":SOLVE_BATCH}
    solver_summary["notes"]={
        "iterations_p50_p99_max":solver_summary["iterations_p50_p99_max"],
        "converged_fraction":solver_summary["converged_fraction"],
        "fallback_count":solver_summary["fallback_count"],
        "fallback_nonconverged_fraction":solver_summary["fallback_nonconverged_fraction"],
        "pg_res_p50_p99_max":solver_summary["pg_res_p50_p99_max"],
        "pg_res_pre_p50_p99_max":solver_summary["pg_res_pre_p50_p99_max"],
        "min_r_A_or_r_Z_le_1e-4_count":solver_summary["min_r_A_or_r_Z_le_1e-4_count"],
        "min_r_A_or_r_Z_le_1e-4_fraction":solver_summary["min_r_A_or_r_Z_le_1e-4_fraction"],
        "fallback_gap_v_p50_p99_max":solver_summary["fallback_gap_v_p50_p99_max"],
        "lambda_stability_batch_diagnostics":solver_summary.get("lambda_stability_batch_diagnostics")}
    summary={"round":r,"rows":capacity,"source_rows":n,"offline_rows":n0,
        "online_row_count":max(0,n-n0),
        "valid_by_variant":[int(np.count_nonzero(temps[v]["valid"])) for v in range(3)],
        "diagnostics":diagnostics,
        "solver_precompile_seconds":float(precompile_seconds),
        "solver":solver_summary,
        "goal_path_max":float(goal_path_max),"goal_path_scale":goal_path_scale,
        "goal_path_limit":goal_path_limit,"disk_space":disk_space,"array_sha256":hashes,
        "seconds":float(time.perf_counter()-started)}
    write_json(destination/"summary.json",summary)
    del temps
    shutil.rmtree(tmp,ignore_errors=True)
    print(f"labels round={r} complete seconds={summary['seconds']:.1f}",flush=True)
    return summary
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


def unit_tests(K_use=None):
    K_use=_configured_k() if K_use is None else int(K_use)
    failures, metrics = [], {}
    rng = np.random.default_rng(0)

    ga = np.zeros((1, 16, 16), np.float64); gz = np.zeros_like(ga)
    mask = np.zeros((1, 16), bool); mask[0, :3] = True
    lin = np.zeros((1, 16), np.float64); lin[0, :3] = (3.0, 1.0, 2.0)
    l1, *_ = solve_pd(ga, gz, lin, np.zeros(1), mask, kappa_t=0, kappa_z=0, rho=0,K_use=K_use)
    error1 = float(np.max(np.abs(l1[0, :3] - (0.0, 1.0, 0.0))))
    metrics["U1"] = {"lambda": l1[0, :3].tolist(), "max_error": error1}
    if error1 > 1e-6: failures.append("U1")

    A = rng.normal(size=(3, 5)); q = 0.3*A[0] + 0.7*A[1]; D = A-q
    ga2 = np.zeros((1, 16, 16), np.float64); ga2[0, :3, :3] = D @ D.T
    m2 = np.zeros((1, 16), bool); m2[0, :3] = True
    l2, *_ = solve_pd(ga2, gz, np.zeros((1, 16)), np.zeros(1), m2,
                      kappa_t=1, kappa_z=0, rho=0,K_use=K_use)
    error2 = float(np.max(np.abs(l2[0, :3] - (0.3, 0.7, 0.0))))
    metrics["U2"] = {"lambda": l2[0, :3].tolist(), "max_error": error2,
                      "third": float(l2[0, 2])}
    if error2 > 1e-3: failures.append("U2")

    c3 = rng.normal(size=(10000, 16)); g3 = rng.gumbel(size=(10000, 16))
    full_mask = np.ones((10000, 16), bool)
    zeros3 = np.zeros((10000, 16, 16), np.float64)
    l3, *_ = solve_pd(zeros3, zeros3, c3+g3, np.zeros(10000), full_mask,
                      kappa_t=0, kappa_z=0, rho=0,K_use=K_use)
    agreement = float(np.mean(np.argmax(l3, axis=1) == np.argmin(c3+g3, axis=1)))
    vertex = float(np.mean(np.max(l3, axis=1) >= 1.0-1e-8))
    metrics["U3"] = {"agreement": agreement, "vertex_fraction": vertex}
    if agreement < 0.99 or vertex < 1.0: failures.append("U3")

    b = 1000
    da = rng.normal(size=(b, 16, 8)); dz = rng.normal(size=(b, 16, 8))
    ga4 = np.einsum("bik,bjk->bij", da, da); gz4 = np.einsum("bik,bjk->bij", dz, dz)
    lin4 = rng.normal(size=(b, 16)); wz4 = rng.random(b)
    m4 = rng.random((b, 16)) > 0.25
    empty = np.flatnonzero(m4.sum(axis=1) == 0); m4[empty, 0] = True
    problems4=(ga4,gz4,lin4,wz4,m4)
    l4, j4, it4, cv4, fb4, pg4 = solve_pd(*problems4,
                                           kappa_t=1.3, kappa_z=0.8, rho=RHO,K_use=K_use)
    pg4_pre = np.asarray(solve_pd.last_pre_pg).copy()
    r_a4_pre=np.asarray(solve_pd.last_r_a_pre_cut).copy()
    r_z4_pre=np.asarray(solve_pd.last_r_z_pre_cut).copy()
    pg4_failed = pg4_pre > 1e-6
    j_start = []
    for i in range(b):
        diagonal = lin4[i] + 1.3*np.sqrt(np.maximum(np.diag(ga4[i]), 0)+EPS**2)
        diagonal += wz4[i]*0.8*np.sqrt(np.maximum(np.diag(gz4[i]), 0)+EPS**2)+0.5*RHO
        vertex_id = int(np.flatnonzero(m4[i])[np.argmin(diagonal[m4[i]])])
        onehot = np.zeros(16); onehot[vertex_id] = 1.0
        j_start.append(_np_objective(onehot, ga4[i], gz4[i], lin4[i], wz4[i], 1.3, 0.8, RHO, EPS))
    j_gap = j4 - np.asarray(j_start)
    sum_error = np.abs(l4.sum(axis=1)-1.0)
    mask_out = np.where(m4, 0.0, l4)
    stability4=lambda_stability(problems4,K_use,200,kappa_t=1.3,kappa_z=0.8,rho=RHO)
    feasibility_pass=(np.min(l4)>=0 and np.max(sum_error)<=1e-9 and np.max(np.abs(mask_out))==0 and
                       np.max(j_gap)<=1e-6)
    metrics["U4"] = {"K_use":K_use,"sum_error_max": float(np.max(sum_error)), "lambda_min": float(np.min(l4)),
        "mask_out_max": float(np.max(np.abs(mask_out))), "J_minus_start_max": float(np.max(j_gap)),
        "feasibility_pass":bool(feasibility_pass)}
    if not feasibility_pass: failures.append("U4")

    _assert_workspace()
    constants_path = W_OUT/"constants.json" if (W_OUT/"constants.json").is_file() else TRK/"constants.json"
    graph_path = W_OUT/"graph" if (W_OUT/"graph").exists() else TRG
    stats = read_json(constants_path); obs = np.load(graph_path/"observations.npy", mmap_mode="r", allow_pickle=False)
    ids = np.sort(rng.choice(len(obs), 100, replace=False))
    z = rng.normal(0.0, 0.1, size=(100, 16)); absolute = _to_abs(obs[ids], z)
    back = _from_abs(obs[ids], absolute, stats, normalize=False)
    max_roundtrip = float(np.max(np.abs(back-z)))
    metrics["U5"] = {"max_abs": max_roundtrip}
    if max_roundtrip > 1e-8: failures.append("U5")

    gradient_errors=[]; hessian_errors=[]; h=1e-6
    for _ in range(10):
        da=rng.normal(size=(16,7)); dz=rng.normal(size=(16,5)); ga5=da@da.T; gz5=dz@dz.T
        ll=rng.dirichlet(np.ones(16)); linear=rng.normal(size=16); wzv=float(rng.random())
        analytic_g=_np_gradient(ll,ga5,gz5,linear,wzv,1.2,.9,RHO,EPS)
        analytic_h=_np_hessian(ll,ga5,gz5,wzv,1.2,.9,RHO,EPS)
        numeric_g=np.empty(16); numeric_h=np.empty((16,16))
        for j in range(16):
            plus=ll.copy(); minus=ll.copy(); plus[j]+=h; minus[j]-=h
            numeric_g[j]=(_np_objective(plus,ga5,gz5,linear,wzv,1.2,.9,RHO,EPS)-
                          _np_objective(minus,ga5,gz5,linear,wzv,1.2,.9,RHO,EPS))/(2*h)
            gp=_np_gradient(plus,ga5,gz5,linear,wzv,1.2,.9,RHO,EPS)
            gm=_np_gradient(minus,ga5,gz5,linear,wzv,1.2,.9,RHO,EPS)
            numeric_h[:,j]=(gp-gm)/(2*h)
        gradient_errors.append(float(np.linalg.norm(analytic_g-numeric_g)/max(np.linalg.norm(analytic_g),1e-12)))
        hessian_errors.append(float(np.linalg.norm(analytic_h-numeric_h)/max(np.linalg.norm(numeric_h),1e-12)))
    metrics["U6"]={"gradient_relative_error_max":max(gradient_errors),
        "hessian_relative_error_max":max(hessian_errors),"gradient_values":gradient_errors,"hessian_values":hessian_errors}
    if max(gradient_errors)>1e-4 or max(hessian_errors)>1e-4: failures.append("U6")

    d1=rng.normal(size=(100,16,6)); d2=rng.normal(size=(100,16,5))
    ga7=np.einsum("bik,bjk->bij",d1,d1); gz7=np.einsum("bik,bjk->bij",d2,d2)
    lin7=rng.normal(size=(100,16)); wz7=rng.random(100); mask7=rng.random((100,16))>.2
    empty=np.flatnonzero(mask7.sum(axis=1)==0); mask7[empty,0]=True
    base, *_=solve_pd(ga7,gz7,lin7,wz7,mask7,kappa_t=1.1,kappa_z=.7,K_use=K_use)
    shifted, *_=solve_pd(ga7,gz7,lin7+7.0,wz7,mask7,kappa_t=1.1,kappa_z=.7,K_use=K_use)
    shift_error=float(np.max(np.abs(base-shifted)))
    notes={"U4_lambda_stability":stability4,
        "U4_pg_res_pre_le_1e-6_fraction":float(np.mean(pg4_pre<=1e-6)),
        "U4_pg_res_pre_p50_p99_max":[float(x) for x in np.percentile(pg4_pre,[50,99])]+[float(np.max(pg4_pre))],
        "U4_pg_res_post_p50_p99_max":[float(x) for x in np.percentile(pg4,[50,99])]+[float(np.max(pg4))],
        "U4_pg_res_failed_count":int(np.count_nonzero(pg4_failed)),
        "U4_pg_res_failed_p50_p99_max":([float(x) for x in np.percentile(pg4_pre[pg4_failed],[50,99])]
            +[float(np.max(pg4_pre[pg4_failed]))] if np.any(pg4_failed) else None),
        "U4_r_A_min_failed":float(np.min(r_a4_pre[pg4_failed])) if np.any(pg4_failed) else None,
        "U4_r_Z_min_failed":float(np.min(r_z4_pre[pg4_failed])) if np.any(pg4_failed) else None,
        "U4_min_r_A_or_r_Z_le_1e-4_count":int(np.count_nonzero((r_a4_pre<=1e-4)|(r_z4_pre<=1e-4))),
        "U4_iterations_p50_p99_max":[float(x) for x in np.percentile(it4,[50,99])]+[int(np.max(it4))],
        "U4_converged_fraction":float(np.mean(cv4.astype(bool))),
        "U4_fallback_count":int(np.count_nonzero(fb4)),"U7_lambda_max_abs_difference":shift_error}
    return {"unit":metrics,"failed_checks":failures,"notes":notes,"K_use":K_use}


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
    state_scale=max(1.0,float(np.max(np.abs(np.asarray(states[:256])))))
    target_sample=np.asarray(targets[:256]).reshape(-1,16)
    target_scale=max(1.0,float(np.max(np.abs(target_sample))))
    label_scale=max(1.0,float(label_info.get("goal_path_scale",1.0)))
    path_checks={
        "state":{"error":float(state_max),"scale":state_scale,"limit":1e-5*state_scale},
        "target":{"error":float(target_max),"scale":target_scale,"limit":1e-5*target_scale},
        "label_goal":{"error":float(label_info["goal_path_max"]),"scale":label_scale,
            "limit":float(label_info.get("goal_path_limit",1e-5*label_scale))}}
    path_max=max(value["error"] for value in path_checks.values())
    path_max_ratio=max(value["error"]/max(value["limit"],1e-300) for value in path_checks.values())
    if path_max_ratio>1.0: raise RuntimeError(f"flow path roundtrip checks={path_checks}")
    final=previous_count+n_steps
    checkpoints.setdefault(str(final),sha(out/f"ema_{final}.msgpack"))
    return {"round":r,"steps":n_steps,"cumulative_steps":final,"seconds":time.perf_counter()-started,
        "rows":int(len(rows)),"mse_5k":history,"checkpoints":checkpoints,"path_max":path_max,
        "path_max_ratio":path_max_ratio,"path_roundtrip_checks":path_checks,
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
    if len(active)==1:
        value=_np_objective(start,ga,gz,lin,wz,kappa_t,kappa_z,rho,eps)
        return start,value,True,0.0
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
    value=_np_objective(full,ga,gz,lin,wz,kappa_t,kappa_z,rho,eps)
    shifted=lin[active]-np.min(lin[active])
    scale=(1.0+float(np.max(shifted))
        +kappa_t*math.sqrt(max(float(np.max(np.diag(ga)[active])),0.0))
        +wz*kappa_z*math.sqrt(max(float(np.max(np.diag(gz)[active])),0.0)))
    grad_s=_np_gradient(full,ga,gz,lin,wz,kappa_t,kappa_z,rho,eps)/scale
    pg=float(np.max(np.abs(full-_project_simplex_numpy(full-grad_s,mask))))
    return full,value,bool(result.success),pg


_SOLVER_DATA_CACHE=None


def _solver_data_problem_arrays():
    global _SOLVER_DATA_CACHE
    if _SOLVER_DATA_CACHE is not None:
        return _SOLVER_DATA_CACHE
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    _,data,_,_= _assert_workspace()
    folder=data.graph_dir(0); obs=data.array(folder,"observations"); phase=data.array(folder,"phase")
    raw=data.array(folder,"raw_s"); offsets=data.array(folder,"offsets")
    constants=read_json(W_OUT/"constants.json")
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
    # The revised U table contains 4,000 total problems: 2,000 valid rows,
    # one uniformly represented condition per row, and MAP plus one perturbation.
    condition_ids=np.resize(np.arange(len(CONDITIONS),dtype=np.int32),len(payload))
    rng.shuffle(condition_ids)
    problems=[]; keys=[]; condition_counts=np.bincount(condition_ids,minlength=len(CONDITIONS))
    gumbel_streams={k:np.random.default_rng([0,0,k,1]) for k in range(6)}
    for i,((ga,z,c,mask),k) in enumerate(zip(payload,condition_ids)):
        alpha,eta=CONDITIONS[int(k)]
        for m in (0,1):
            g=np.zeros(16,np.float64)
            if m:
                u=gumbel_streams[int(k)].uniform(1e-12,1.0,size=16)
                g=-np.log(-np.log(u)); g[~mask]=0.0
            if eta:
                active=np.flatnonzero(mask); p=int(rng.choice(active))
                zp=z[p].astype(np.float64)+rng.normal(0.0,0.1,16)
                diff=z.astype(np.float64)-zp[None,:]
                gz=np.where(mask[:,None]&mask[None,:],diff@diff.T,0.0)
                wz=1.0
            else:
                gz=np.zeros((16,16),np.float64); wz=0.0
            problems.append((ga.astype(np.float64),gz,alpha*c.astype(np.float64)+g,wz,mask.astype(bool)))
            keys.append((i,int(k),m))
    if len(problems)!=4000: raise RuntimeError(f"expected 4,000 solver problems, got {len(problems)}")
    arrays=[np.stack([problem[i] for problem in problems]) for i in range(5)]
    meta={"rows":len(selected),"problems":len(problems),"condition_counts":condition_counts.tolist(),
          "MAP_and_perturb_per_condition":(condition_counts*2).tolist(),
          "seconds":float(time.perf_counter()-started)}
    _SOLVER_DATA_CACHE=(arrays,meta)
    return _SOLVER_DATA_CACHE


def _solver_data_check(arrays,meta,K_use):
    pf=read_json(W_OUT/"pf_constants.json")
    started=time.perf_counter()
    lam,j_pd,iterations,converged,fallback,pg_pd=solve_pd(*arrays,
        kappa_t=pf["kappa_T"],kappa_z=pf["kappa_z"],rho=pf["rho"],eps=pf["epsilon"],K_use=K_use)
    lambda_pd_raw=np.asarray(solve_pd.last_lambda_raw,dtype=np.float64)
    pg_pd_pre=np.asarray(solve_pd.last_pre_pg,dtype=np.float64)
    r_a_pd=np.asarray(solve_pd.last_r_a_pre_cut,dtype=np.float64)
    r_z_pd=np.asarray(solve_pd.last_r_z_pre_cut,dtype=np.float64)
    pd_seconds=float(solve_pd.last_seconds)
    reference_started=time.perf_counter()
    refs=[]; ref_values=[]; ref_success=[]; ref_pg=[]
    for aa,zz,ll,ww,mm in zip(*arrays):
        ref,refj,success,pg=_reference_solver(aa,zz,ll,float(ww),mm,
            pf["kappa_T"],pf["kappa_z"],pf["rho"],pf["epsilon"])
        refs.append(ref); ref_values.append(refj); ref_success.append(success); ref_pg.append(pg)
    reference_seconds=time.perf_counter()-reference_started
    refs=np.asarray(refs); ref_values=np.asarray(ref_values); ref_pg=np.asarray(ref_pg)
    jdiff=np.asarray(j_pd,dtype=np.float64)-ref_values
    lambda_diff=np.max(np.abs(np.asarray(lam,dtype=np.float64)-refs),axis=1)
    diag_a=np.diagonal(arrays[0],axis1=1,axis2=2)
    diag_z=np.diagonal(arrays[1],axis1=1,axis2=2)
    vertex_values=(arrays[2]+pf["kappa_T"]*np.sqrt(np.maximum(diag_a,0.0)+pf["epsilon"]**2)
        +arrays[3][:,None]*pf["kappa_z"]*np.sqrt(np.maximum(diag_z,0.0)+pf["epsilon"]**2)
        +0.5*pf["rho"])
    vertex_ids=np.argmin(np.where(arrays[4],vertex_values,np.inf),axis=1)
    fallback_ids=np.flatnonzero(np.asarray(fallback,dtype=bool))
    gap_v=np.asarray([
        _np_objective(lambda_pd_raw[i],arrays[0][i],arrays[1][i],arrays[2][i],float(arrays[3][i]),
            pf["kappa_T"],pf["kappa_z"],pf["rho"],pf["epsilon"])-
        float(vertex_values[i,vertex_ids[i]]) for i in fallback_ids],dtype=np.float64)
    j_fraction=float(np.mean(jdiff<=1e-3))
    j_better_fraction=float(np.mean(jdiff < -1e-6))
    pg_fraction=float(np.mean(pg_pd_pre<=1e-6))
    converged_fraction=float(np.mean(np.asarray(converged,dtype=bool)))
    ref_good=ref_pg<=1e-6
    metrics={"K_use":int(K_use),"rows":meta["rows"],"problems":meta["problems"],
        "condition_counts":meta["condition_counts"],"MAP_and_perturb_per_condition":meta["MAP_and_perturb_per_condition"],
        "data_generation_seconds":meta.get("seconds"),
        "pg_res_pre_le_1e-6_fraction":pg_fraction,
        "J_pd_minus_J_ref_le_1e-3_fraction":j_fraction,
        "J_pd_lt_J_ref_minus_1e-6_fraction":j_better_fraction,
        "J_pd_lt_J_ref_minus_1e-6_count":int(np.count_nonzero(jdiff < -1e-6)),
        "J_pd_minus_J_ref_max":float(np.max(jdiff)),
        "J_pd_minus_J_ref_p50_p99_max":[float(x) for x in np.percentile(jdiff,[50,99])]+[float(np.max(jdiff))],
        "converged_fraction":converged_fraction,"fallback_count":int(np.count_nonzero(fallback)),
        "fallback_nonconverged_fraction":(float(np.mean(~np.asarray(converged,dtype=bool)[fallback_ids]))
            if len(fallback_ids) else 0.0),
        "fallback_gap_v_p50_p99_max":([float(x) for x in np.percentile(gap_v,[50,99])]+
            [float(np.max(gap_v))] if len(gap_v) else [None,None,0.0]),
        "fallback_gap_v_max":float(np.max(gap_v)) if len(gap_v) else 0.0,
        "min_r_A_or_r_Z_le_1e-4_count":int(np.count_nonzero((r_a_pd<=1e-4)|(r_z_pd<=1e-4))),
        "min_r_A_or_r_Z_le_1e-4_fraction":float(np.mean((r_a_pd<=1e-4)|(r_z_pd<=1e-4))),
        "solve_pd_iterations_p50_p99_max":[float(x) for x in np.percentile(iterations,[50,99])]+[int(np.max(iterations))],
        "solve_pd_pg_res_p50_p99_max":[float(x) for x in np.percentile(pg_pd,[50,99])]+[float(np.max(pg_pd))],
        "solve_pd_pg_res_pre_p50_p99_max":[float(x) for x in np.percentile(pg_pd_pre,[50,99])]+[float(np.max(pg_pd_pre))],
        "SLSQP_pg_res_p50_p99_max":[float(x) for x in np.percentile(ref_pg,[50,99])]+[float(np.max(ref_pg))],
        "lambda_abs_diff_p50_p99_max":[float(x) for x in np.percentile(lambda_diff,[50,99])]+[float(np.max(lambda_diff))],
        "lambda_abs_diff_p99_SLSQP_pg_res_le_1e-6":float(np.percentile(lambda_diff[ref_good],99)) if np.any(ref_good) else None,
        "SLSQP_converged_count":int(np.count_nonzero(ref_success)),"SLSQP_pg_good_count":int(np.count_nonzero(ref_good)),
        "SLSQP_vertex_fraction":float(np.mean(np.max(refs,axis=1)>=0.999)),
        "objective_gate_pass":bool(j_fraction>=0.999 and float(np.max(jdiff))<=1e-2),
        "fallback_gap_gate_pass":bool((float(np.max(gap_v)) if len(gap_v) else 0.0)<=1e-2),
        "solve_pd_seconds":pd_seconds,"SLSQP_seconds":float(reference_seconds),
        "seconds":float(time.perf_counter()-started)}
    failed=[]
    if not metrics["objective_gate_pass"]: failed.append("objective_gap")
    if not metrics["fallback_gap_gate_pass"]: failed.append("fallback_gap_v")
    metrics["failed_checks"]=failed
    metrics["notes"]={"fallback_count_not_a_gate":metrics["fallback_count"],
        "fallback_nonconverged_fraction":metrics["fallback_nonconverged_fraction"],
        "fallback_gap_v_p50_p99_max":metrics["fallback_gap_v_p50_p99_max"],
        "lambda_stability_d_lambda_le_1e-5_fraction":None,
        "lambda_abs_diff_p50_p99_max":metrics["lambda_abs_diff_p50_p99_max"],
        "SLSQP_pg_res_p50_p99_max":metrics["SLSQP_pg_res_p50_p99_max"],
        "SLSQP_converged_count":metrics["SLSQP_converged_count"],
        "SLSQP_vertex_fraction":metrics["SLSQP_vertex_fraction"],
        "J_pd_lt_J_ref_minus_1e-6_fraction":metrics["J_pd_lt_J_ref_minus_1e-6_fraction"],
        "converged_fraction":metrics["converged_fraction"],
        "solve_pd_iterations_p50_p99_max":metrics["solve_pd_iterations_p50_p99_max"],
        "solve_pd_pg_res_p50_p99_max":metrics["solve_pd_pg_res_p50_p99_max"],
        "solve_pd_pg_res_pre_p50_p99_max":metrics["solve_pd_pg_res_pre_p50_p99_max"],
        "min_r_A_or_r_Z_le_1e-4_count":metrics["min_r_A_or_r_Z_le_1e-4_count"]}
    metrics["notes"]["min_r_A_or_r_Z_le_1e-4_fraction"]=metrics["min_r_A_or_r_Z_le_1e-4_fraction"]
    return metrics


def run_unit_stage():
    checks=W_OUT/"checks"; checks.mkdir(parents=True,exist_ok=True)
    K_initial=_configured_k()
    if K_initial not in (60,120): raise ValueError(f"rev3 supports K=60 or K=120, got {K_initial}")
    arrays,meta=_solver_data_problem_arrays()
    constants=read_json(W_OUT/"pf_constants.json")
    unit_attempts={}; data_attempts={}
    def run_attempt(k):
        unit_result=unit_tests(k)
        stability=lambda_stability(arrays,k,200,kappa_t=constants["kappa_T"],
            kappa_z=constants["kappa_z"],rho=constants["rho"],eps=constants["epsilon"])
        comparison=_solver_data_check(arrays,meta,k)
        a_pass=(stability["d_lambda_le_1e-3_fraction"]>=0.99 and
            stability["d_lambda_p50_p99_max"][2]<=1e-2 and stability["dJ_max"]<=1e-3)
        b_pass=bool(comparison["objective_gate_pass"])
        c_pass=bool(comparison["fallback_gap_gate_pass"])
        comparison["lambda_stability"]=stability
        record={"K_use":int(k),"unit":unit_result,"lambda_stability":stability,
            "solver_comparison":comparison,"gate_pass":{"a":a_pass,"b":b_pass,"c":c_pass},
            "failed_checks":[]}
        comparison["notes"]["lambda_stability_d_lambda_le_1e-5_fraction"]=stability.get(
            "d_lambda_le_1e-5_fraction")
        comparison["notes"]["lambda_stability_p50_p99_max"]=stability.get("d_lambda_p50_p99_max")
        comparison["notes"]["lambda_stability_dJ_max"]=stability.get("dJ_max")
        if unit_result["failed_checks"]: record["failed_checks"].append("unit_gate")
        if not a_pass: record["failed_checks"].append("data_lambda_stability")
        record["failed_checks"].extend(comparison["failed_checks"])
        record["notes"]={"unit":unit_result.get("notes",{}),
            "data_lambda_stability":{"d_lambda_le_1e-5_fraction":stability.get("d_lambda_le_1e-5_fraction"),
                "pg_res_pre_K_use":stability.get("K_use_pg_res_pre_p50_p99_max"),
                "pg_res_pre_K_200":stability.get("K_ref_pg_res_pre_p50_p99_max"),
                "converged_K_use":stability.get("K_use_converged_fraction"),
                "converged_K_200":stability.get("K_ref_converged_fraction"),
                "iterations_K_use":stability.get("K_use_iterations_p50_p99_max"),
                "min_r_A_or_r_Z_le_1e-4_K_use":stability.get("K_use_min_r_A_or_r_Z_le_1e-4_count")},
            "solver_comparison":comparison.get("notes",{})}
        unit_attempts[str(k)]=unit_result
        data_attempts[str(k)]=record
        return record

    first=run_attempt(K_initial)
    current_k=K_initial
    current=first
    overall_pass=not first["failed_checks"]
    if not overall_pass and K_initial==60:
        current_k=120
        current=run_attempt(current_k)
        overall_pass=not current["failed_checks"]

    result={"K_initial":K_initial,"K_use":current_k,"K_selected":current_k if overall_pass else None,
        "unit_attempts":unit_attempts,"data_gate_attempts":data_attempts,
        "data_sample":{"rows":meta["rows"],"problems":meta["problems"],
            "condition_counts":meta["condition_counts"],
            "MAP_and_perturb_per_condition":meta["MAP_and_perturb_per_condition"],
            "generation_seconds":meta["seconds"]},
        "unit":current["unit"]["unit"],"solver_comparison":current["solver_comparison"],
        "failed_checks":[] if overall_pass else current["failed_checks"],
        "notes":current.get("notes",{}),
        "rev3_fallback_reference":{"K60_fallback_count":1270,"K60_nonconverged_fraction":0.304,
            "K120_fallback_count":1094,"K120_nonconverged_fraction":0.275}}
    if overall_pass:
        pf_path=W_OUT/"pf_constants.json"; pf=read_json(pf_path); pf["K"]=current_k; write_json(pf_path,pf)
    else:
        result["K_selected"]=None
    write_json(checks/"unit.json",result)
    if result["failed_checks"]: print(f"U checks failed: {result['failed_checks']}",flush=True)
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
    rel=flow_file.relative_to(W_OUT)
    if rel.parts[0]=="flow": flow_stage="F0"
    else: flow_stage=f"F{int(rel.parts[0].split('_')[1])}"
    flow_step_match=re.search(r"ema_(\d+)\.msgpack$",flow_file.name)
    flow_step=flow_step_match.group(1) if flow_step_match else None
    flow_record=_get_result(flow_stage) or {}
    expected_flow=(flow_record.get("result",{}).get("checkpoints",{}).get(flow_step)
        if flow_step is not None else None)
    if expected_flow is None or expected_flow!=flow_hash:
        raise RuntimeError(f"flow checkpoint SHA256 mismatch: stage={flow_stage} step={flow_step} "
            f"expected={expected_flow} actual={flow_hash}")
    if tuple(inverse_hashes)!=EXPECTED_INVERSE:
        raise RuntimeError(f"inverse checkpoint SHA256 mismatch: expected={EXPECTED_INVERSE} actual={inverse_hashes}")
    predict_raw=inverse_learning.inverse_predictor(0,clip=False)
    predict_clip=inverse_learning.inverse_predictor(0,clip=True)
    zero=np.zeros((1,135),np.float32)
    clip_probe=float(np.max(np.abs(predict_raw(zero)-predict_clip(zero))))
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
    hash_failures=[]
    if expected_flow is None or expected_flow!=flow_hash:
        hash_failures.append("flow_sha256")
    if tuple(inverse_hashes)!=EXPECTED_INVERSE:
        hash_failures.append("inverse_sha256")
    failed=list(hash_failures)
    result.update({"stage":name,"flow_path":str(flow_file),"flow_sha256":flow_hash,
        "flow_sha256_expected_from_F":expected_flow,"flow_sha256_source_stage":flow_stage,
        "inverse_sha256":inverse_hashes,"inverse_sha256_expected":list(EXPECTED_INVERSE),
        "notes":{"phase_execution_check":phase_check.tolist(),"missing_decision_diagnostics":missing[:20],
            "inverse_clip_probe_max_abs_difference":clip_probe},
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
    flow_rel=flow_path.relative_to(W_OUT)
    flow_stage="F0" if flow_rel.parts[0]=="flow" else f"F{int(flow_rel.parts[0].split('_')[1])}"
    flow_expected=(_get_result(flow_stage) or {}).get("result",{}).get("checkpoints",{}).get(str(step))
    if flow_expected is None or flow_expected!=sha(flow_path):
        raise RuntimeError(f"collection flow SHA256 mismatch before retry loop: {flow_stage} {step}")
    inverse_hashes=[sha(W_OUT/"inverse"/f"seed_{i}.msgpack") for i in range(5)]
    if tuple(inverse_hashes)!=EXPECTED_INVERSE:
        raise RuntimeError("collection inverse SHA256 mismatch before retry loop")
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
    if stage=="U" or re.fullmatch(r"L[0-4]",stage):
        _enable_pd_x64()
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
        "origin/quasi_develop..HEAD"],text=True).splitlines()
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
    lines.extend(("","## 3. 상수와 풀이 확인",""))
    pf=read_json(W_OUT/"pf_constants.json") if (W_OUT/"pf_constants.json").is_file() else {}
    unit=(_get_result("U") or {}).get("result",{})
    if not unit:
        unit_path=W_OUT/"checks/unit.json"
        unit=read_json(unit_path) if unit_path.is_file() else {}
    _md_table(lines,("상수","값"),[(k,pf.get(k)) for k in ("kappa_T","tau_T","kappa_z",
        "kappa_z_excluded_d_le_1e-8","epsilon","rho","inverse_beta","M","K","centering_sigma","conditions")])
    _md_table(lines,("시험","결과"),list(unit.get("unit",{}).items()))
    unit_gate_rows=[]
    unit_values=unit.get("unit",{})
    current_unit_attempt=unit.get("unit_attempts",{}).get(str(unit.get("K_use")),{})
    unit_failed=set(current_unit_attempt.get("failed_checks",[]))
    for name,metric,key,threshold,passed in [
        ("U1","max_error","U1","≤ 1e-6","U1" not in unit_failed),
        ("U2","max_error","U2","≤ 1e-3","U2" not in unit_failed),
        ("U3","agreement","U3","≥ 0.99 and vertex_fraction = 1","U3" not in unit_failed),
        ("U4","J_minus_start_max","U4","≤ start + 1e-6",unit_values.get("U4",{}).get("feasibility_pass")),
        ("U5","max_abs","U5","≤ 1e-8","U5" not in unit_failed),
        ("U6","relative_error_max","U6","≤ 1e-4", "U6" not in unit_failed)]:
        block=unit_values.get(key,{})
        value=(max(block.get("gradient_relative_error_max",0),block.get("hessian_relative_error_max",0))
            if name=="U6" else ((block.get("agreement"),block.get("vertex_fraction")) if name=="U3"
            else block.get(metric)))
        unit_gate_rows.append((name,value,threshold,passed))
    _md_table(lines,("U 차단 확인","값","기준","통과"),unit_gate_rows)
    u4=unit.get("unit",{}).get("U4",{})
    attempted_k_values={int(k) for k in unit.get("unit_attempts",{})}
    attempted_k_values.update(int(k) for k in unit.get("data_gate_attempts",{}))
    last_attempted_k=max(attempted_k_values) if attempted_k_values else unit.get("K_use",u4.get("K_use"))
    u4_attempt_rows=[]
    for k in sorted(unit.get("unit_attempts",{}),key=int):
        attempt=unit["unit_attempts"][k]; u4k=attempt.get("unit",{}).get("U4",{})
        u4notes=attempt.get("notes",{})
        stab=u4notes.get("U4_lambda_stability",{})
        if stab:
            u4_attempt_rows.append((k,u4k.get("feasibility_pass"),
                stab.get("d_lambda_le_1e-5_fraction"),stab.get("d_lambda_p50_p99_max"),stab.get("dJ_max"),
                u4notes.get("U4_pg_res_pre_le_1e-6_fraction"),u4notes.get("U4_pg_res_pre_p50_p99_max"),
                u4notes.get("U4_pg_res_post_p50_p99_max"),u4notes.get("U4_converged_fraction"),
                u4notes.get("U4_iterations_p50_p99_max"),u4notes.get("U4_min_r_A_or_r_Z_le_1e-4_count"),
                stab.get("K_ref_converged_fraction"),stab.get("K_ref_pg_res_pre_p50_p99_max")))
    lines.extend(("","### U4 판정 시도",""))
    _md_table(lines,("K_use","U4 실행 가능","dλ ≤ 1e-5 비율(기록)","dλ p50/p99/최대(기록)","dJ 최대(기록)",
        "절단 전 pg_res ≤ 1e-6 비율","절단 전 pg_res p50/p99/최대",
        "절단 후 pg_res p50/p99/최대","K_use converged 비율","반복 p50/p99/최대","min(r_A,r_Z) ≤ 1e-4 수",
        "K=200 converged 비율","K=200 절단 전 pg_res p50/p99/최대"),u4_attempt_rows)
    data_attempt_rows=[]
    data_record_rows=[]
    for k in sorted(unit.get("data_gate_attempts",{}),key=int):
        attempt=unit["data_gate_attempts"][k]
        stab=attempt.get("lambda_stability",{})
        comp=attempt.get("solver_comparison",{})
        gates=attempt.get("gate_pass",{})
        if stab and comp:
            data_attempt_rows.append((k,stab.get("d_lambda_le_1e-3_fraction"),
                (stab.get("d_lambda_p50_p99_max") or [None,None,None])[2],stab.get("dJ_max"),
                gates.get("a"),comp.get("J_pd_minus_J_ref_le_1e-3_fraction"),
                comp.get("J_pd_minus_J_ref_max"),gates.get("b"),comp.get("fallback_gap_v_max"),
                gates.get("c"),unit.get("K_selected")==int(k)))
            data_record_rows.extend([
                (k,"dλ ≤ 1e-5 비율",stab.get("d_lambda_le_1e-5_fraction")),
                (k,"dλ p50/p99/최대",stab.get("d_lambda_p50_p99_max")),
                (k,"K_use converged 비율",stab.get("K_use_converged_fraction")),
                (k,"K_use iterations p50/p99/max",stab.get("K_use_iterations_p50_p99_max")),
                (k,"K_use pg_res pre p50/p99/max",stab.get("K_use_pg_res_pre_p50_p99_max")),
                (k,"K_use pg_res post p50/p99/max",stab.get("K_use_pg_res_post_p50_p99_max")),
                (k,"K_use min(r_A,r_Z) ≤ 1e-4 수",stab.get("K_use_min_r_A_or_r_Z_le_1e-4_count")),
                (k,"K=200 converged 비율",stab.get("K_ref_converged_fraction")),
                (k,"K=200 iterations p50/p99/max",stab.get("K_ref_iterations_p50_p99_max")),
                (k,"K=200 pg_res pre p50/p99/max",stab.get("K_ref_pg_res_pre_p50_p99_max")),
                (k,"K=200 pg_res post p50/p99/max",stab.get("K_ref_pg_res_post_p50_p99_max")),
                (k,"K=200 min(r_A,r_Z) ≤ 1e-4 수",stab.get("K_ref_min_r_A_or_r_Z_le_1e-4_count")),
                (k,"max |λ_pd−λ_ref| p50/p99/max",comp.get("lambda_abs_diff_p50_p99_max")),
                (k,"J_pd < J_ref−1e-6 비율",comp.get("J_pd_lt_J_ref_minus_1e-6_fraction")),
                (k,"SLSQP converged 수",comp.get("SLSQP_converged_count")),
                (k,"SLSQP pg_res p50/p99/max",comp.get("SLSQP_pg_res_p50_p99_max")),
                (k,"J_pd−J_ref p50/p99/max",comp.get("J_pd_minus_J_ref_p50_p99_max")),
                (k,"fallback 수 (기록만)",comp.get("fallback_count")),
                (k,"fallback gap_v p50/p99/max",comp.get("fallback_gap_v_p50_p99_max")),
                (k,"fallback gap_v 최대",comp.get("fallback_gap_v_max")),
                (k,"dλ ≤ 1e-3 비율",stab.get("d_lambda_le_1e-3_fraction")),
                (k,"SLSQP λ 차이 p50/p99/max",comp.get("lambda_abs_diff_p50_p99_max"))])
    _md_table(lines,("K_use","dλ ≤ 1e-3 비율","dλ 최대","dJ 최대 (step)","3.2(a) 통과",
        "J_pd−J_ref ≤ 1e-3 비율","max(J_pd−J_ref)","3.2(b) 통과","fallback gap_v 최대",
        "3.2(c) 통과","선택"),data_attempt_rows)
    _md_table(lines,("K_use","기록 항목","값"),data_record_rows)
    lines.extend(("","### U4 절단 전·후 사영 기울기 잔차",""))
    unit_notes=unit.get("notes",{}).get("unit",{})
    _md_table(lines,("항목","값"),[
        ("K_initial",unit.get("K_initial")),
        ("마지막 시도 K_use",last_attempted_k),
        ("K_selected",unit.get("K_selected")),
        ("U4 판정 기준","λ ≥ 0; |Σλ−1| ≤ 1e-9; mask 밖 0; J(λ_out) ≤ 시작 꼭짓점 + 1e-6"),
        ("절단 전 pg_res ≤ 1e-6 비율",unit_notes.get("U4_pg_res_pre_le_1e-6_fraction")),
        ("절단 전 pg_res p50/p99/최대",unit_notes.get("U4_pg_res_pre_p50_p99_max")),
        ("절단 후 pg_res p50/p99/최대",unit_notes.get("U4_pg_res_post_p50_p99_max")),
        ("실패 사례 수",unit_notes.get("U4_pg_res_failed_count")),
        ("실패 사례 절단 전 pg_res p50/p99/최대",unit_notes.get("U4_pg_res_failed_p50_p99_max")),
        ("실패 사례 r_A 최솟값",unit_notes.get("U4_r_A_min_failed")),
        ("실패 사례 r_Z 최솟값",unit_notes.get("U4_r_Z_min_failed")),
        ("min(r_A,r_Z) ≤ 1e-4 문제 수",unit_notes.get("U4_min_r_A_or_r_Z_le_1e-4_count")),
        ("K_use converged 비율",unit_notes.get("U4_converged_fraction")),
        ("K_use 반복 수 p50/p99/최대",unit_notes.get("U4_iterations_p50_p99_max")),
        ("U7 이동 불변성 최대 차이(기록)",unit_notes.get("U7_lambda_max_abs_difference")),
        ("U4 비선형 제약 통과",u4.get("feasibility_pass")),
        ("U4 dλ ≤ 1e-5 비율",(u4.get("lambda_stability",{}).get("d_lambda_le_1e-5_fraction"))),
        ("U4 dλ 최대",(u4.get("lambda_stability",{}).get("d_lambda_p50_p99_max") or [None,None,None])[2]),
        ("U4 λ 안정성 통과",u4.get("lambda_stability_pass")),
        ("U4 dJ 최대",u4.get("lambda_stability",{}).get("dJ_max")),
        ("U4 dJ 안정성 통과",u4.get("dJ_stability_pass"))])
    detailed_gate_rows=[]
    for k in sorted(unit.get("data_gate_attempts",{}),key=int):
        attempt=unit["data_gate_attempts"][k]
        stab=attempt.get("lambda_stability",{}); comp=attempt.get("solver_comparison",{})
        if not stab or not comp: continue
        dfrac=stab.get("d_lambda_le_1e-3_fraction")
        dmax=(stab.get("d_lambda_p50_p99_max") or [None,None,None])[2]
        djmax=stab.get("dJ_max")
        jfrac=comp.get("J_pd_minus_J_ref_le_1e-3_fraction")
        jmax=comp.get("J_pd_minus_J_ref_max")
        fallback=comp.get("fallback_count")
        detailed_gate_rows.extend([
            (f"K={k} (a) dλ ≤ 1e-3 비율",dfrac,"≥ 0.99",dfrac is not None and dfrac>=0.99),
            (f"K={k} (a) 최대 dλ",dmax,"≤ 1e-2",dmax is not None and dmax<=1e-2),
            (f"K={k} (a) 최대 dJ",djmax,"≤ 1e-3 step",djmax is not None and djmax<=1e-3),
            (f"K={k} (b) J_pd−J_ref ≤ 1e-3 비율",jfrac,"≥ 0.999",jfrac is not None and jfrac>=0.999),
            (f"K={k} (b) 최대 J_pd−J_ref",jmax,"≤ 1e-2 step",jmax is not None and jmax<=1e-2),
            (f"K={k} (c) fallback gap_v 최대",comp.get("fallback_gap_v_max"),"≤ 1e-2 step",
                comp.get("fallback_gap_gate_pass"))])
    _md_table(lines,("U 데이터 게이트","값","기준","통과"),detailed_gate_rows)
    lines.extend(("","### 개정 3 실제 데이터 게이트 실패 기록",""))
    _md_table(lines,("K_use","fallback 수","미수렴 비율"),[(60,1270,0.304),(120,1094,0.275)])
    rev1_u4=(0.988,12,1.1e-6,0.973)
    rev1_checks=sorted(W_OUT.glob("checks.rev1.*/unit.json"))
    if rev1_checks:
        old1=read_json(rev1_checks[-1]); old_u4=old1.get("unit",{}).get("U4",{})
        rev1_u4=(old_u4.get("pg_res_pre_le_1e-6_fraction",rev1_u4[0]),
            old_u4.get("pg_res_failed_count",rev1_u4[1]),old_u4.get("r_A_min_failed",rev1_u4[2]),
            old_u4.get("converged_fraction",rev1_u4[3]))
    lines.extend(("","### 개정 1 U4 기록",f"- 파일 {rev1_checks[-1] if rev1_checks else '사용자 제공 기록'}"))
    _md_table(lines,("절단 전 pg_res ≤ 1e-6 비율","실패 수","r_A 최소","converged 비율"),[rev1_u4])
    rev2_checks=sorted(W_OUT.glob("checks.rev2.*/unit.json"))
    rev2_rows=[]
    for path in rev2_checks:
        old2=read_json(path)
        for k,attempt in sorted(old2.get("data_gate_attempts",{}).items(),key=lambda item:int(item[0])):
            stab=attempt.get("lambda_stability",{})
            if stab:
                rev2_rows.append((k,stab.get("d_lambda_le_1e-5_fraction"),
                    (stab.get("d_lambda_p50_p99_max") or [None,None,None])[2],stab.get("dJ_max"),
                    stab.get("K_ref_converged_fraction"),str(path)))
    lines.extend(("","### 개정 2 실제 데이터 게이트 기록",
        f"- 파일 {', '.join(str(p) for p in rev2_checks) if rev2_checks else '없음'}"))
    _md_table(lines,("K_use","dλ ≤ 1e-5 비율","dλ 최대","dJ 최대","K=200 converged 비율","파일"),rev2_rows)
    prior_checks=sorted(W_OUT.glob("checks.v0.*/unit.json"))
    if prior_checks:
        old=read_json(prior_checks[-1]); old_rows=[]
        attempts=[]
        if old.get("solver_comparison"): attempts.append(old["solver_comparison"])
        if old.get("solver_comparison_retry_T4000"): attempts.append(old["solver_comparison_retry_T4000"])
        for attempt in attempts:
            old_rows.append((attempt.get("T"),attempt.get("problems"),
                attempt.get("J_batch_minus_ref_le_1e-3_fraction"),
                attempt.get("J_batch_minus_ref_max"),attempt.get("lambda_abs_diff_p99")))
        lines.extend(("","### 개정 전 기록",f"- 파일 {prior_checks[-1]}."))
        _md_table(lines,("시도 T","문제 수","J 차이 ≤ 1e-3 비율","J 차이 최대","λ 차이 p99"),old_rows)
    else:
        lines.extend(("","### 개정 전 기록","없음"))
    lines.extend(("","## 4. 라벨 진단",""))
    label_rows=[]
    for r in (0,):
        path=W_OUT/"labels"/"summary.json"
        summary=read_json(path) if path.is_file() else {}
        for v in range(3):
            for split in ("offline",):
                for k,cond in enumerate(CONDITIONS):
                    d=summary.get("diagnostics",{}).get(f"variant_{v}_{split}_k{k}")
                    solver=summary.get("solver",{})
                    stability=solver.get("lambda_stability_batch_diagnostics",{})
                    if d: label_rows.append((r,v,split,k,cond,d.get("valid_rows"),d.get("is_vertex_fraction"),
                        d.get("support_p50_p90"),d.get("other_demo_mass_mean"),d.get("source_ratio_p50"),
                        d.get("ybar1_norm_p50_p90"),d.get("mprev_fraction"),
                        solver.get("iterations_p50_p99_max"),solver.get("converged_fraction"),
                        solver.get("fallback_count"),solver.get("fallback_gap_v_p50_p99_max"),
                        solver.get("pg_res_p50_p99_max"),solver.get("pg_res_pre_p50_p99_max"),
                        solver.get("min_r_A_or_r_Z_le_1e-4_count"),solver.get("seconds"),
                        stability.get("batch_count"),stability.get("d_lambda_p99"),
                        stability.get("d_lambda_max"),stability.get("dJ_max")))
    _md_table(lines,("L round","변형","행 그룹","k","(alpha,eta)","valid","is_vertex","support p50/p90",
        "other_demo_mass mean","source_ratio p50","norm ybar1 p50/p90","m_prev=1 비율",
        "PD 반복 p50/p99/max","PD converged","PD fallback 수","PD fallback gap_v p50/p99/max",
        "PD pg_res p50/p99/max","PD pg_res pre p50/p99/max","min(r_A,r_Z) ≤ 1e-4 수","PD 초",
        "λ 안정성 batch 수","배치 첫 256 dλ p99","배치 첫 256 dλ 최대","배치 첫 256 dJ 최대"),label_rows)
    disk_rows=[]
    for r in (0,):
        label_dir=W_OUT/"labels"
        summary=read_json(label_dir/"summary.json") if (label_dir/"summary.json").is_file() else {}
        disk=summary.get("disk_space")
        if disk is None:
            disk_path=LOGS/f"L{r}.disk_space.json"
            disk=read_json(disk_path) if disk_path.is_file() else {}
        if disk: disk_rows.append((f"L{r}",disk.get("free_before_bytes"),disk.get("removed_files"),
            disk.get("free_after_bytes"),disk.get("threshold_delete_bytes"),disk.get("threshold_fail_bytes")))
    _md_table(lines,("stage","free before bytes","deleted files","free after bytes","delete threshold","fail threshold"),disk_rows)
    perf_paths=[p for p in W_OUT.glob("checks*/perf.json") if p.is_file()]
    if perf_paths:
        perf_path=max(perf_paths,key=lambda path:path.stat().st_mtime_ns)
        perf=read_json(perf_path)
        lines.extend(("","### L0 속도 프로파일","",f"- perf 파일 {perf_path}.",""))
        backend_rows=[]
        before=perf.get("solve_pd_backend_measurements_before_optimization",{})
        for name,block in sorted(before.items()):
            if not isinstance(block,dict) or "repeats" not in block: continue
            backend_rows.append((f"{name} 전",block.get("jax_default_backend"),block.get("jax_devices"),
                block.get("array_input_device"),[x.get("problems_per_second") for x in block["repeats"]],
                [x.get("compile_events") for x in block["repeats"]],
                block.get("jax_log_compiles_recompilations_after_repeat1")))
        after=perf.get("gpu_post_optimization",{})
        if after:
            backend_rows.append(("GPU 후",after.get("jax_default_backend"),after.get("jax_devices"),
                after.get("array_input_device"),[x.get("problems_per_second") for x in after.get("repeats",[])],
                [x.get("compile_events") for x in after.get("repeats",[])],
                after.get("jax_log_compiles_recompilations_after_repeat1")))
        _md_table(lines,("백엔드","default_backend","device","입력 배열 device","문제/초 반복 1–3",
            "compile 이벤트 반복 1–3","반복 1 이후 재컴파일 수"),backend_rows)
        profile_rows=[]
        for key,label in (("L0_first_20000_before_optimization","수정 전"),
                          ("L0_first_20000_after_optimization","수정 후")):
            block=perf.get(key,{})
            timings=block.get("timings_seconds",{})
            profile_rows.append((label,block.get("source_rows"),block.get("wall_time_seconds"),
                timings.get("query_seconds"),timings.get("goal_seconds"),timings.get("from_abs_seconds"),
                timings.get("to_abs_seconds"),timings.get("G_calculation_seconds"),
                timings.get("solve_pd_direct_seconds"),timings.get("solve_pd_inside_lambda_stability_seconds"),
                timings.get("lambda_stability_seconds"),timings.get("memmap_write_assignment_seconds"),
                timings.get("memmap_flush_seconds"),timings.get("solver_precompile_seconds")))
        _md_table(lines,("프로파일","행 수","wall s","query s","goal s","from_abs s","to_abs s","G s",
            "solve_pd s","solve_pd stability s","λ 안정성 s","memmap assign s","flush s","precompile s"),
            profile_rows)
        equivalence=perf.get("numerical_equivalence",{})
        target=perf.get("performance_targets",{})
        actual_l0=_get_result("L0") or {}
        actual_value=actual_l0.get("result",{})
        _md_table(lines,("항목","값"),[
            ("solve_pd 8,192문제/회 GPU warm 반복 최저 문제/초",
                target.get("warm_GPU_solve_pd_min_of_repeats_2_3_problems_per_second")),
            ("20,000행 solve_pd 직접 처리량 문제/초",
                target.get("profile_direct_solver_effective_problems_per_second")),
            ("solve_pd 목표 문제/초",target.get("minimum_problems_per_second")),
            ("solve_pd 목표 통과",target.get("standalone_solve_pd_pass")),
            ("20,000행 직접 처리량 통과",target.get("profile_direct_solver_pass")),
            ("전체 L0 예상 wall s",perf.get("L0_full_projection",{}).get("projected_wall_time_seconds")),
            ("전체 L0 예상 상한 s",perf.get("L0_full_projection",{}).get("limit_seconds")),
            ("전체 L0 예상 통과",perf.get("L0_full_projection",{}).get("pass")),
            ("현재 L0 wall s",actual_l0.get("wall_time_seconds")),
            ("현재 L0 solve_pd 문제 수",actual_value.get("solve_pd_problem_count")),
            ("현재 L0 λ 안정성 표본 수",actual_value.get("lambda_stability_problem_count")),
            ("동일 1,000문제 λ 최대 차이",equivalence.get("max_abs_lambda_difference_before_vs_after")),
            ("λ 최대 차이 기준",equivalence.get("limit")),
            ("동일 1,000문제 λ 비교 통과",equivalence.get("pass")),
            ("20,000행 라벨 배열 해시 동일",equivalence.get("first_20000_profile_label_array_sha256_equal")),
            ("20,000행 λ 안정성 기록 동일",equivalence.get("first_20000_profile_lambda_stability_records_equal")),
            ("수학 상수·solver 방정식 변경",perf.get("implementation",{}).get("math_constants_and_solver_equations_changed"))])
    lines.extend(("","## 5. Flow 학습",""))
    flow_rows=[]
    for r,stage in [(0,"F0")]:
        result=(_get_result(stage) or {}).get("result",{})
        for step,digest in sorted(result.get("checkpoints",{}).items(),key=lambda kv:int(kv[0])):
            flow_rows.append((r,int(step),digest,result.get("seconds"),result.get("mse_5k")))
    _md_table(lines,("round","checkpoint","SHA256","학습 초","MSE 5k 기록"),flow_rows)
    flow_path_rows=[]
    for r,stage in [(0,"F0")]:
        result=(_get_result(stage) or {}).get("result",{})
        for name,check in result.get("path_roundtrip_checks",{}).items():
            flow_path_rows.append((r,name,check.get("error"),check.get("scale"),check.get("limit"),
                result.get("path_max_ratio"),result.get("path_max_ratio",float("inf"))<=1.0))
    _md_table(lines,("round","path","오차","배열 scale","허용치","최대 상대 비율","통과"),flow_path_rows)
    lines.extend(("","## 6. 결정 진단",""))
    episode_sources=[(f"E0_{s}",W_OUT/"eval"/f"E0_{s}/episodes.jsonl") for s in E0_STEPS]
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
    def _latest_existing(paths):
        existing=[Path(path) for path in paths if Path(path).exists()]
        return max(existing,key=lambda path:path.stat().st_mtime_ns) if existing else None
    old_s0_path=_latest_existing(LOGS.glob("S0.result.stale.*.json"))
    new_s0_record=_get_result("S0") or {}
    old_s0_record=read_json(old_s0_path) if old_s0_path else {}
    old_s0=old_s0_record.get("result",{}); new_s0=new_s0_record.get("result",{})
    stale_stamp=(old_s0_path.name.removeprefix("S0.result.stale.").removesuffix(".json")
                 if old_s0_path else "")
    old_u_path=LOGS/f"U.result.stale.{stale_stamp}.json" if stale_stamp else None
    old_u=read_json(old_u_path) if old_u_path and old_u_path.is_file() else {}
    new_u=_get_result("U") or {}
    old_inputs=old_s0.get("inputs",{}); new_inputs=new_s0.get("inputs",{})
    input_changed_keys=sorted(k for k in set(old_inputs)|set(new_inputs)
                              if old_inputs.get(k)!=new_inputs.get(k))
    old_extras=old_s0.get("extra_graph_sha256",{}); new_extras=new_s0.get("extra_graph_sha256",{})
    extra_changed_keys=sorted(k for k in set(old_extras)|set(new_extras)
                              if old_extras.get(k)!=new_extras.get(k))
    protected_changed_paths=sorted(k for k in set(old_s0.get("protected_mtime",{}))|
                                   set(new_s0.get("protected_mtime",{}))
                                   if old_s0.get("protected_mtime",{}).get(k)!=
                                   new_s0.get("protected_mtime",{}).get(k))
    old_pf_hash=old_u.get("dependency_sha256",{}).get("pf_constants")
    new_pf_hash=new_u.get("dependency_sha256",{}).get("pf_constants")
    old_u_deps=old_u.get("dependency_sha256",{}); new_u_deps=new_u.get("dependency_sha256",{})
    u_dependency_changed_keys=sorted(k for k in set(old_u_deps)|set(new_u_deps)
                                     if old_u_deps.get(k)!=new_u_deps.get(k))
    idempotency_commit=subprocess.check_output(["git","-C",str(ROOT),"log","-1","--format=%h",
        "--grep=^Make v2.1pf S0 idempotent",f"{EXPECTED_ANCESTOR}..HEAD"],text=True).strip()
    lines.extend(("","### S0 재실행 및 stale 비교","",
        "- S0 입력 manifest의 31개 항목과 graph extra manifest의 해시 변경 키는 모두 `[]`이며, 보호 경로 mtime 변경도 `[]`이다. 이전·새 `pf_constants.json` SHA256은 같고 값 변경 키는 `[]`이다.",
        "- 이전 S0 준비 코드는 S0을 다시 실행할 때 입력·출력 내용이 같아도 모든 dependent 결과를 stale로 이동했다. U dependency 해시는 이전·새 값이 같고, 이번 stale 처리는 입력 값 변경으로 발생한 것이 아니다.",
        "- S0 기록에서 달라진 항목은 HEAD 문자열(`b4c2cdc…` → `9ec23de…`)이다. 출력 JSON은 같은 내용이면 다시 쓰지 않고, S0 재실행만으로 dependent 결과를 stale 처리하지 않도록 `c442507 Make v2.1pf S0 idempotent`에서 수정했다.",""))
    _md_table(lines,("항목","이전","재실행","변경 키/수"),[
        ("S0 결과 파일",str(old_s0_path) if old_s0_path else None,str(LOGS/"S0.result.json"),None),
        ("branch",old_s0.get("branch"),new_s0.get("branch"),None),
        ("HEAD",old_s0.get("head"),new_s0.get("head"),None),
        ("입력 manifest 항목 수",len(old_inputs),len(new_inputs),len(input_changed_keys)),
        ("입력 manifest 변경 키",None,None,input_changed_keys),
        ("graph extra 변경 키",None,None,extra_changed_keys),
        ("보호 경로 mtime 변경 경로 수",len(protected_changed_paths),len(protected_changed_paths),
            protected_changed_paths),
        ("pf_constants SHA256",old_pf_hash,new_pf_hash,None),
        ("pf_constants 변경 키",None,None,[] if old_pf_hash and old_pf_hash==new_pf_hash else "old JSON unavailable"),
        ("U 입력 dependency SHA 변경 키",None,None,u_dependency_changed_keys),
        ("S0 idempotency commit",None,idempotency_commit,"Make v2.1pf S0 idempotent")])
    stale_rows=[]
    for stage in ("L0","F0",*[f"E0_{step}" for step in E0_STEPS]):
        result_path=LOGS/f"{stage}.result.stale.{stale_stamp}.json" if stale_stamp else None
        if stage=="L0": output_path=_latest_existing(W_OUT.glob("labels.stale.*"))
        elif stage=="F0": output_path=_latest_existing(W_OUT.glob("flow.stale.*"))
        else: output_path=_latest_existing((W_OUT/"eval").glob(f"{stage}.stale.*"))
        stale_rows.append((stage,str(result_path) if result_path else None,
            bool(result_path and result_path.is_file()),str(output_path) if output_path else None,
            bool(output_path and output_path.exists())))
    _md_table(lines,("stage","이전 result 경로","result 보존","이전 출력 경로","출력 보존"),stale_rows)
    old_labels_dir=_latest_existing(W_OUT.glob("labels.stale.*"))
    old_labels_summary=read_json(old_labels_dir/"summary.json") if old_labels_dir and (old_labels_dir/"summary.json").is_file() else {}
    new_labels_summary=read_json(W_OUT/"labels"/"summary.json") if (W_OUT/"labels"/"summary.json").is_file() else {}
    old_array_hashes=old_labels_summary.get("array_sha256",{}); new_array_hashes=new_labels_summary.get("array_sha256",{})
    label_hash_rows=[(name,old_array_hashes.get(name),new_array_hashes.get(name),
        old_array_hashes.get(name)==new_array_hashes.get(name))
        for name in sorted(set(old_array_hashes)|set(new_array_hashes))]
    _md_table(lines,("L0 배열","이전 SHA256","새 SHA256","동일"),label_hash_rows)
    old_f0_path=LOGS/f"F0.result.stale.{stale_stamp}.json" if stale_stamp else None
    old_f0_result=read_json(old_f0_path).get("result",{}) if old_f0_path and old_f0_path.is_file() else {}
    new_f0_result=(_get_result("F0") or {}).get("result",{})
    old_checkpoints=old_f0_result.get("checkpoints",{}); new_checkpoints=new_f0_result.get("checkpoints",{})
    checkpoint_rows=[(step,old_checkpoints.get(step),new_checkpoints.get(step),
        old_checkpoints.get(step)==new_checkpoints.get(step))
        for step in sorted(set(old_checkpoints)|set(new_checkpoints),key=int)]
    _md_table(lines,("F0 checkpoint step","이전 SHA256","새 SHA256","동일"),checkpoint_rows)
    e0_compare_rows=[]
    for step in E0_STEPS:
        stage=f"E0_{step}"
        old_path=LOGS/f"{stage}.result.stale.{stale_stamp}.json" if stale_stamp else None
        old_value=read_json(old_path).get("result",{}) if old_path and old_path.is_file() else {}
        new_value=(_get_result(stage) or {}).get("result",{})
        e0_compare_rows.append((stage,old_value.get("successes"),old_value.get("success_rate"),
            new_value.get("successes"),new_value.get("success_rate")))
    _md_table(lines,("E0 stage","이전 성공 수","이전 성공률","새 성공 수","새 성공률"),e0_compare_rows)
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
    revision_hash=subprocess.check_output(["git","-C",str(ROOT),"log","-1","--format=%H",
        "--grep=^Revise v2.1pf checks: blocking set and relaxed tolerances (rev4)",
        f"{EXPECTED_ANCESTOR}..HEAD"],text=True).strip()
    prior_fixes=subprocess.check_output(["git","-C",str(ROOT),"log","--oneline","--grep=^Fix v2.1pf",
        f"{EXPECTED_ANCESTOR}..{revision_hash}"],text=True).splitlines()
    fixes=subprocess.check_output(["git","-C",str(ROOT),"log","--oneline","--grep=^Fix v2.1pf",
        f"{revision_hash}..HEAD"],text=True).splitlines()
    fixes=[line for line in fixes if "(spec correction)" not in line]
    u4_spec_correction_rev1=subprocess.check_output(["git","-C",str(ROOT),"log","-1","--oneline",
        "--grep=^Fix v2.1pf rev1 U4 tolerance (spec correction)",
        f"{EXPECTED_ANCESTOR}..HEAD"],text=True).strip()
    u4_spec_correction_rev2=subprocess.check_output(["git","-C",str(ROOT),"log","-1","--oneline",
        "--grep=^Fix v2.1pf rev2 U gate: lambda stability criterion (spec correction)",
        f"{EXPECTED_ANCESTOR}..HEAD"],text=True).strip()
    u4_spec_correction_rev3=subprocess.check_output(["git","-C",str(ROOT),"log","-1","--oneline",
        "--grep=^Fix v2.1pf rev3 data gate: label-precision tolerances (spec correction)",
        f"{EXPECTED_ANCESTOR}..HEAD"],text=True).strip()
    lines.extend(("",f"- 실패 {failures}; 건너뜀 {skipped}; stale outputs {stale_out}; stale results {stale_results}.",
        f"- 개정 전 v2.1pf 수정 커밋 {prior_fixes}; 이번 개정 R4 코드 수정 횟수 {len(fixes)} (허용 3); 이번 개정 수정 커밋 {fixes}; 개정 1–3 정정 커밋(수정 횟수 미포함) {u4_spec_correction_rev1}, {u4_spec_correction_rev2}, {u4_spec_correction_rev3}; 입력 변경 {changed}; 보호 경로 mtime 변경 {mtime_changed}."))
    lines.extend(("","## 9. 산출물, 커밋, push 명령","",
        f"- 산출물 {W_OUT}; 보고서 {REPORT}.","- QC: 변경 없음; FQL: 변경 없음; DQC: 변경 없음.",
        *[f"- {line}" for line in commits],"","### push 명령","",
        "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc"))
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
        for dependent in (() if stage == "S0" else _dependents(stage)):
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
        _enable_pd_x64()
        watcher=_TreeMemoryWatch("unit_cli",int(os.environ.get("V21PF_MEMORY_MAX","0")))
        watcher.start()
        try:
            result=unit_tests()
        finally:
            pss,rss,exceeded=watcher.close()
        print(json.dumps(result,ensure_ascii=False,sort_keys=True))
        print(json.dumps({"unit_cli_memory":{"max_process_tree_PSS_bytes":int(pss),
            "max_process_tree_RSS_bytes":int(rss),"exceeded":bool(exceeded)}},sort_keys=True),flush=True)
        return 1 if result["failed_checks"] or exceeded else 0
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
