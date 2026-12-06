#!/usr/bin/env python3
"""v2.1gf-trk: multihorizon inverse targets and step-calibrated labels."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

TR2 = ROOT / "outputs/robomimic/transport_mh/v21gf_tr2/mh300"
CAN4 = ROOT / "outputs/robomimic/can_mh/v21gf_can4/wb20"
TRANSPORT_H5 = Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5"
CAN_H5 = ROOT / "outputs/robomimic/can_mh/v21wb/data/wb_subset.hdf5"
OUT = ROOT / "outputs/robomimic/v21gf_trk"
TRANSPORT_OUT = OUT / "transport_mh300"
CAN_OUT = OUT / "can_wb20"
LOGS = OUT / "logs"
REPORT = ROOT / "docs/reports/v2.1gf_trk_multihorizon.md"

EXPECTED = {
    "transport_hdf5": "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347",
    "transport_constants": "f6466fd8cd95603500229031fdaaabbb861a602058226fc3d239249af35f0e6d",
    "transport_cost": "53d823d7fa780283bcb84a86de1b06987c2a46e4af35febc7a39daa884ff5cde",
    "transport_observations": "7a50c44c53a754425c1dc5ae0ff424d834a212e84ccc22b34daede0a26481bf6",
    "transport_offsets": "02c9f743e582b15d30e0e8095110493169e97be989a6034983a9c9b2fc682380",
    "transport_phase": "a4f77b846b3a93c77fa57313226b5a494a455515c47044ee5bb21105839766d5",
    "transport_val_demo": "3db3705bb53c651b4f0e6248cf3bee614b0b9758afd528fe49df75da233c809b",
    "transport_candidates": {
        "cand_C_self": "9898f0e53b0ec9f4f8f3d79e78b6290babc84e8ddf1165909bfe71c02a5b5f6b",
        "cand_C_succ": "1eaa0d953f3468d2d1927dcd8253d18980c807c2db147c339dd7c719674f169e",
        "cand_index": "030dc9d24d4f4c71db1b4243cc040585143ecaae00d31c2585e014cc2f495c66",
        "cand_is_online": "c57343101cfa65a2d82f7ee36900f5b0b0dddde8edba3405885374c479a79e86",
        "cand_onew": "209bd269eee690566ed5b5945ae043261a770ebea115b35fbe39b8b06b1a256d",
        "cand_succ_index": "608b9f006e3e62c482f607574761de2e96a9f2c63518ffcf5f348fb1b001b9e2",
    },
    "transport_inverse": [
        "751400bfd84e8f3017e8d3c7372addcf37c4686658acee1d499c9094bd29a43d",
        "6898bbd3ce81cc6a67d2dd6a0e117f1856f2e1b4ec79d927bd1e4650538edb8b",
        "75cb2defb5b6f08d15fde6e1819032e05b73678b5111bd59ba357280f5a3d12f",
        "760ab40e08a609e4d0d7df014b002bb6dc7c4cb282ad6108dbd30c7e0b305cfd",
        "5660b4afde8b30514a66a1d6735de759d72e9d925cb36988cb3c18afdf3102e2",
    ],
    "transport_flow": "b18869d04c3ceca16f2cae79da8c392ddbdb2c48a33943da756a87e6d05c9ced",
    "transport_p_episodes": "8ebf8c45e74f0c9c9f82d02c08e1ea6d846daea4588d6145f9a2a86ba381bd8e",
    "transport_f_episodes": "24ceff9d03e862cf30fb47a71cce5c231ae8531e778cb38052ec8881e2543637",
    "can_constants": "8f9927c1a4d778803a0ccc4247e70bdc5c1af28825e15b75ef008ba86f35cb90",
    "can_states": "c099369dc1f87926b0e6d49fe15b702e208b412fd9438dfbcc824bcf11794bc1",
    "can_actions": "26617df71cb48eedf103471ce19dfc26e087e258861c80590a9a85f1eaa15b27",
    "can_offsets": "2bf4fdcf980c7077c3276ed5a1b57d2ed58be58ab179850d3f912c830105108a",
    "can_val_demo": "f830812c836e5b549f3c04d5b7562ca2ced194ab6c4784d28e283571409fbf23",
    "can_table": "e84e12be82fa868b05dfb899d1fe4a80f73831ac0c3da20518510ac830de0118",
    "can_inverse": [
        "33e33b1cf05af58c8ad46fcbbe044c73fb9c0dbc567820fa31fe25bab8353b35",
        "841cb4d16370a9011f857c580f022bf809d46c07b24f81e8917e222fddbda91a",
        "6490dc904516c018395d4c7317e2fea1934e233fb9a45b59591867921bd45b9e",
        "58e830fe5902cc9eecc86f24b0a213122c81bea593782e9a902ec1c3336fb2c2",
        "f88599444e2f69510c1771c27be26549ad2bc805d7ed3b86d8e10df829e88a68",
    ],
    "can_hdf5": "a0ec63d1340d1f3ce26d93c64e290b1b04e30058ec7569c94fa74e6085e9d6cd",
}

SOURCE_CODE = (
    "experiments/v21gf_task.py", "experiments/v21gf_phase.py", "experiments/v21gf_data.py",
    "experiments/v21gf_can2_geometry.py", "experiments/v21gf_can4_wb20.py",
    "experiments/v21gf_transport.py", "experiments/v21gf_transport_data.py",
    "experiments/v21gf_transport_learning.py", "experiments/v21gf_learning.py",
    "experiments/v21gf_transport_online.py", "experiments/v21gf_online.py",
)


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


def mmap(path: Path):
    return np.load(Path(path), mmap_mode="r", allow_pickle=False)


def save_memmap(path: Path, values, dtype=None):
    values = np.asarray(values, dtype=dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = np.lib.format.open_memmap(path, mode="w+", dtype=values.dtype, shape=values.shape)
    result[...] = values
    result.flush()
    del result


def source_paths():
    tgraph = TR2 / "graph"
    tcand = tgraph / "candidates"
    t_eval = TR2 / "eval/round_0"
    cgraph = CAN4 / "graph"
    paths = {
        "transport_hdf5": TRANSPORT_H5,
        "transport_constants": TR2 / "constants.json",
        "transport_cost_steps": tgraph / "cost_steps.npy",
        "transport_observations": tgraph / "observations.npy",
        "transport_offsets": tgraph / "offsets.npy",
        "transport_phase": tgraph / "phase.npy",
        "transport_val_demo": tgraph / "val_demo.npy",
        "transport_raw_s": tgraph / "raw_s.npy",
        "transport_normalized": tgraph / "normalized.npy",
        "transport_neighbor_normalized": tgraph / "neighbor_normalized.npy",
        "transport_actions": tgraph / "actions.npy",
        "transport_success": tgraph / "success.npy",
        "transport_old_flow_100k": TR2 / "flow/ema_100000.msgpack",
        "transport_p_episodes": t_eval / "P/episodes.jsonl",
        "transport_f_episodes": t_eval / "flow_100000/episodes.jsonl",
        "can_hdf5": CAN_H5,
        "can_constants": CAN4 / "constants.json",
        "can_states": cgraph / "states.npy",
        "can_actions": cgraph / "actions.npy",
        "can_offsets": cgraph / "offsets.npy",
        "can_val_demo": cgraph / "val_demo.npy",
        "can_normalized": cgraph / "normalized.npy",
        "can_neighbor_normalized": cgraph / "neighbor_normalized.npy",
        "can_cost_steps_v": cgraph / "cost_steps_v.npy",
        "can_phase_closed": CAN4 / "phase/data_closed.npy",
        "can_table": CAN4 / "candidates/round_0/table.npz",
        "can_geometry_constants": ROOT / "outputs/robomimic/can_mh/v21gf_can2/wb20/constants.json",
        "can_geometry_metadata": ROOT / "outputs/robomimic/can_mh/v21gf_can2/wb20/geometry/geometry.json",
        "can_geometry_neighbor_normalized": ROOT / "outputs/robomimic/can_mh/v21gf_can2/wb20/geometry/neighbor_normalized.npy",
    }
    paths.update({f"transport_candidate_{k}": tcand / f"{k}.npy"
                  for k in EXPECTED["transport_candidates"]})
    paths.update({f"transport_inverse_seed_{i}": TR2 / f"inverse/seed_{i}.msgpack"
                  for i in range(5)})
    paths.update({f"can_inverse_seed_{i}": CAN4 / f"inverse/seed_{i}.msgpack"
                  for i in range(5)})
    paths.update({name.replace("/", "__"): ROOT / name for name in SOURCE_CODE})
    return paths


def input_gate():
    from datetime import datetime, timezone, timedelta

    missing, hashes, mismatches, metadata = [], {}, {}, {}
    paths = source_paths()
    for key, path in paths.items():
        if not path.is_file():
            missing.append(str(path))
            continue
        hashes[key] = sha(path)
        stat = path.stat()
        metadata[key] = {
            "path": str(path), "sha256": hashes[key],
            "mtime_kst": datetime.fromtimestamp(stat.st_mtime, timezone(timedelta(hours=9))).isoformat(),
        }
    expected_map = {
        "transport_hdf5": EXPECTED["transport_hdf5"],
        "transport_constants": EXPECTED["transport_constants"],
        "transport_cost_steps": EXPECTED["transport_cost"],
        "transport_observations": EXPECTED["transport_observations"],
        "transport_offsets": EXPECTED["transport_offsets"],
        "transport_phase": EXPECTED["transport_phase"],
        "transport_val_demo": EXPECTED["transport_val_demo"],
        "transport_old_flow_100k": EXPECTED["transport_flow"],
        "transport_p_episodes": EXPECTED["transport_p_episodes"],
        "transport_f_episodes": EXPECTED["transport_f_episodes"],
        "can_hdf5": EXPECTED["can_hdf5"], "can_constants": EXPECTED["can_constants"],
        "can_states": EXPECTED["can_states"], "can_actions": EXPECTED["can_actions"],
        "can_offsets": EXPECTED["can_offsets"], "can_val_demo": EXPECTED["can_val_demo"],
        "can_table": EXPECTED["can_table"],
    }
    expected_map.update({f"transport_candidate_{key}": value
                         for key, value in EXPECTED["transport_candidates"].items()})
    expected_map.update({f"transport_inverse_seed_{i}": value
                         for i, value in enumerate(EXPECTED["transport_inverse"])})
    expected_map.update({f"can_inverse_seed_{i}": value
                         for i, value in enumerate(EXPECTED["can_inverse"])})
    for key, expected in expected_map.items():
        actual = hashes.get(key)
        if actual != expected:
            mismatches[key] = {"expected": expected, "actual": actual}

    constants = read_json(TR2 / "constants.json") if (TR2 / "constants.json").is_file() else {}
    can_constants = read_json(CAN4 / "constants.json") if (CAN4 / "constants.json").is_file() else {}
    numeric_mismatch = {}
    if abs(float(constants.get("kappa_T", np.nan)) - 6.1125458) > 1e-7:
        numeric_mismatch["kappa_T"] = constants.get("kappa_T")
    if abs(float(can_constants.get("kappa_new", np.nan)) - 9.02490250731) > 1e-10:
        numeric_mismatch["kappa_new"] = can_constants.get("kappa_new")
    if numeric_mismatch:
        mismatches["kappa_values"] = numeric_mismatch

    expected_successes = {"transport_p_episodes": 14, "transport_f_episodes": 6}
    episode_results = {}
    for key, count in expected_successes.items():
        path = paths[key]
        if path.is_file():
            entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            successes = sum(bool(row.get("success")) for row in entries)
            episode_results[key] = {"episodes": len(entries), "successes": successes,
                                    "path": str(path), "sha256": hashes.get(key)}
            if len(entries) != 50 or successes != count:
                mismatches[key + "_counts"] = {"expected": [50, count],
                                                "actual": [len(entries), successes]}
            mtime = path.stat().st_mtime
            start = datetime(2026, 12, 6, 19, 6, tzinfo=timezone(timedelta(hours=9))).timestamp()
            end = datetime(2026, 12, 6, 21, 58, tzinfo=timezone(timedelta(hours=9))).timestamp()
            metadata[key]["mtime_in_tr2_rerun_window_record_only"] = bool(start <= mtime <= end)

    root_clean = not __import__("subprocess").check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain=v1"], text=True).strip()
    submodules = {}
    expected_submodules = {"third_party/qc": "d2d62340b7dc3149f04a640870352f95ca5ab1e8",
                           "third_party/fql": "e8cd16eb490332924dfa2492097219f181765933",
                           "third_party/dqc": "f9ba3c71e479cac163e34de3a9f69f19813de4fd"}
    for name, expected in expected_submodules.items():
        import subprocess
        path = ROOT / name
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(path), "status", "--porcelain=v1"], text=True).strip())
        submodules[name] = {"head": head, "expected": expected, "clean": not dirty,
                            "passed": head == expected and not dirty}
    ancestor = os.system(f"git -C {ROOT} merge-base --is-ancestor d3725ec HEAD") == 0
    branch = __import__("subprocess").check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
    passed = not missing and not mismatches and root_clean and all(x["passed"] for x in submodules.values())
    result = {"passed": passed, "missing": missing, "mismatches": mismatches,
              "hashes": metadata, "baseline_episode_counts": episode_results,
              "branch": branch, "head": __import__("subprocess").check_output(
                  ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              "d3725ec_ancestor": ancestor, "root_clean": root_clean,
              "submodules": submodules,
              "transport_graph_symlink": os.readlink(TR2 / "graph") if (TR2 / "graph").is_symlink() else None,
              "transport_constants": {k: constants.get(k) for k in
                  ("kappa_T", "tau_T", "mu_z", "sigma_z", "mu_p", "sigma_p_dim", "perturb_scale")},
              "can_constants": {k: can_constants.get(k) for k in
                  ("kappa_new", "tau_new", "mu_s", "sigma_s", "mu_z", "sigma_z", "mu_new", "sigma_new")}}
    if branch != "v2.1oc" or not ancestor:
        result["passed"] = False
        result.setdefault("mismatches", {})["root_state"] = {"branch": branch, "d3725ec_ancestor": ancestor}
    if result["passed"]:
        OUT.mkdir(parents=True, exist_ok=True)
        LOGS.mkdir(parents=True, exist_ok=True)
        write_json(LOGS / "source_hashes_start.json", {"files": metadata})
        write_json(OUT / "gates/input.json", result)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / "gates/input.json", result)
    print(json.dumps({"passed": result["passed"], "missing": missing,
                      "mismatches": mismatches, "files": len(metadata)}, sort_keys=True), flush=True)
    if not result["passed"]:
        raise RuntimeError(f"S0 input gate failed: missing={missing}, mismatches={mismatches}")
    return result


def _task_paths(task):
    if task == "transport_mh300":
        return {"task_out": TRANSPORT_OUT, "source_out": TR2, "graph": TR2 / "graph",
                "state": "normalized", "raw": "observations", "action": "actions",
                "offsets": "offsets", "val": "val_demo", "phase": "phase",
                "task_name": "transport", "kappa": 6.112545794746638,
                "state_dim": 119, "goal_dim": 16, "arms": 2, "action_dim": 14}
    if task == "can_wb20":
        return {"task_out": CAN_OUT, "source_out": CAN4, "graph": CAN4 / "graph",
                "state": "normalized", "raw": "states", "action": "actions",
                "offsets": "offsets", "val": "val_demo", "phase": "phase/data_closed.npy",
                "task_name": "can", "kappa": 9.024902507308452,
                "state_dim": 37, "goal_dim": 8, "arms": 1, "action_dim": 7}
    raise ValueError(task)


def _neighbor_path(task):
    spec = _task_paths(task)
    if task == "transport_mh300":
        return spec["graph"] / "neighbor_normalized.npy"
    return spec["graph"] / "neighbor_normalized.npy"


def _cross_demo_nearest(features, demo_ids, rows):
    """Exact nearest other-demo Euclidean distance, with float64 final norms."""
    from scipy.spatial import cKDTree

    x = np.asarray(features, dtype=np.float64)
    tree = cKDTree(x)
    rows = np.asarray(rows, dtype=np.int64)
    answer = np.empty(len(rows), dtype=np.float64)
    for begin in range(0, len(rows), 128):
        query_rows = rows[begin:begin+128]
        pending = np.arange(len(query_rows), dtype=np.int64)
        k = min(32, len(x))
        while len(pending):
            distances, indices = tree.query(x[query_rows[pending]], k=k, workers=1)
            if k == 1:
                distances, indices = distances[:, None], indices[:, None]
            valid = demo_ids[indices] != demo_ids[query_rows[pending], None]
            found = np.any(valid, axis=1)
            if np.any(found):
                first = np.argmax(valid[found], axis=1)
                chosen = indices[found, first]
                query = x[query_rows[pending[found]]]
                answer[begin + pending[found]] = np.linalg.norm(x[chosen] - query, axis=1)
            pending = pending[~found]
            if len(pending):
                if k >= len(x):
                    raise RuntimeError("No cross-demo neighbor exists")
                k = min(len(x), k * 2)
    return answer


def k_task():
    result = {}
    for task in ("transport_mh300", "can_wb20"):
        spec = _task_paths(task)
        offsets = mmap(spec["graph"] / f"{spec['offsets']}.npy").astype(np.int64, copy=False)
        features = mmap(_neighbor_path(task))
        demo_sizes = np.diff(offsets)
        demo_ids = np.repeat(np.arange(len(demo_sizes), dtype=np.int32), demo_sizes)
        count = min(5000, len(features))
        sample = np.random.default_rng(0).choice(len(features), size=count, replace=False)
        distances = _cross_demo_nearest(features, demo_ids, sample)
        D1 = spec["kappa"] * distances
        p90 = float(np.percentile(D1, 90))
        raw_k = int(5 * np.ceil(p90 / 5.0))
        K = min(60, max(5, raw_k))
        entry = {"sample_seed": 0, "sample_rows": count, "D1_p10_p50_p90_p99":
                 np.percentile(D1, [10, 50, 90, 99]).tolist(), "kappa": spec["kappa"],
                 "K_task": K, "raw_K_task": raw_k, "clamped_at_60": bool(raw_k > 60),
                 "H": list(range(5, K + 1, 5)), "features_shape": list(features.shape),
                 "demos": int(len(demo_sizes)), "rows": int(len(features))}
        result[task] = entry
        write_json(spec["task_out"] / "gates/k_task.json", entry)
    write_json(LOGS / "k_task.json", result)
    return result


def _goal_batch(task, rows, k, context):
    if task == "transport_mh300":
        from v21gf_task import TRANSPORT, goal
        obs, phase = context["raw"], context["phase"]
        z, _, _, _ = goal(TRANSPORT, obs[rows], obs[rows+k], phase[rows], reference_distance=0.10)
        return z
    import v21gf_data as data
    states, phase = context["raw"], context["phase"]
    return data.goal(states[rows, :23], states[rows+k, :23], phase_closed=phase[rows])


def _load_pair_context(task):
    spec = _task_paths(task)
    graph = spec["graph"]
    if task == "transport_mh300":
        import v21gf_transport as transport
        import v21gf_transport_data as data
        transport.OUT = TR2
        data.OUT = TR2
        constants = read_json(TR2 / "constants.json")
        context = {"raw": mmap(graph / "observations.npy"), "phase": mmap(graph / "phase.npy"),
                   "offsets": mmap(graph / "offsets.npy"), "val_demo": mmap(graph / "val_demo.npy"),
                   "state": mmap(graph / "normalized.npy"), "actions": mmap(graph / "actions.npy"),
                   "constants": constants}
    else:
        import v21gf_data as data
        data.OUT = CAN4
        data.ROWS = len(mmap(graph / "states.npy"))
        data.TASK = "can"
        constants = read_json(CAN4 / "constants.json")
        context = {"raw": mmap(graph / "states.npy"), "phase": mmap(CAN4 / "phase/data_closed.npy"),
                   "offsets": mmap(graph / "offsets.npy"), "val_demo": mmap(graph / "val_demo.npy"),
                   "state": mmap(graph / "normalized.npy"), "actions": mmap(graph / "actions.npy"),
                   "constants": constants}
    return spec, context


def _z_statistics(z_raw, arms):
    pieces = []
    for arm in range(arms):
        sl = slice(arm * 8, arm * 8 + 8)
        pieces.append(np.column_stack((np.linalg.norm(z_raw[:, sl.start:sl.start+3], axis=1),
                                       np.linalg.norm(z_raw[:, sl.start+3:sl.start+6], axis=1))))
    return np.concatenate(pieces, axis=1).astype(np.float32)


def build_pairs(task):
    spec, context = _load_pair_context(task)
    task_out = spec["task_out"]
    k_info = read_json(task_out / "gates/k_task.json")
    requested = list(k_info["H"])
    offsets = np.asarray(context["offsets"], dtype=np.int64)
    val_demo = np.asarray(context["val_demo"], dtype=bool)
    constants = context["constants"]
    mu_z, sigma_z = np.asarray(constants["mu_z"], dtype=np.float64), np.asarray(constants["sigma_z"], dtype=np.float64)
    if task == "transport_mh300":
        import v21gf_transport_data as data
        data.OUT = TR2
    else:
        import v21gf_data as data
        data.OUT, data.TASK = CAN4, "can"
    pair_root = task_out / "pairs"
    pair_root.mkdir(parents=True, exist_ok=True)
    records, used = {}, []
    for k in requested:
        rng_val = np.random.default_rng(0)
        rows = np.concatenate([np.arange(int(lo), max(int(lo), int(hi)-k), dtype=np.int64)
                               for lo, hi in zip(offsets[:-1], offsets[1:])])
        demo = np.searchsorted(offsets, rows, side="right") - 1
        in_val = val_demo[demo]
        train_rows = rows[~in_val]
        val_all = rows[in_val]
        if len(train_rows) == 0 or len(val_all) == 0:
            records[str(k)] = {"train_pairs": int(len(train_rows)), "val_pairs": int(len(val_all)),
                               "excluded_zero_pair_k": True}
            continue
        used.append(int(k))
        directory = pair_root / f"k_{k:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        val_selected = val_all if len(val_all) <= 2000 else np.sort(rng_val.choice(val_all, 2000, replace=False))
        save_memmap(directory / "train_rows.npy", train_rows, "int64")
        save_memmap(directory / "val_rows.npy", val_selected, "int64")
        train_z = np.lib.format.open_memmap(directory / "train_zbar.npy", mode="w+", dtype="float32",
                                           shape=(len(train_rows), spec["goal_dim"]))
        val_z = np.lib.format.open_memmap(directory / "val_zbar.npy", mode="w+", dtype="float32",
                                         shape=(len(val_selected), spec["goal_dim"]))
        train_geo = np.lib.format.open_memmap(directory / "train_goal_magnitudes.npy", mode="w+",
                                              dtype="float32", shape=(len(train_rows), spec["arms"]*2))
        val_geo = np.lib.format.open_memmap(directory / "val_goal_magnitudes.npy", mode="w+",
                                            dtype="float32", shape=(len(val_all), spec["arms"]*2))
        selected_index = {int(row): idx for idx, row in enumerate(val_selected)}
        val_dest = np.asarray([selected_index.get(int(row), -1) for row in val_all], dtype=np.int64)
        sample_cursor = 0
        for split_rows, z_store, geo_store, label in ((train_rows, train_z, train_geo, "train"),
                                                       (val_all, None, val_geo, "val")):
            for start in range(0, len(split_rows), 2048):
                batch = split_rows[start:start+2048]
                zraw = _goal_batch(task, batch, int(k), context)
                zbar = ((zraw - mu_z) / sigma_z).astype(np.float32)
                geo = _z_statistics(zraw, spec["arms"])
                geo_store[start:start+len(batch)] = geo
                if label == "train":
                    z_store[start:start+len(batch)] = zbar
                else:
                    dest = val_dest[start:start+len(batch)]
                    keep = dest >= 0
                    if np.any(keep):
                        val_z[dest[keep]] = zbar[keep]
                if label == "val":
                    sample_cursor += int(np.count_nonzero(val_dest[start:start+len(batch)] >= 0))
        train_z.flush(); val_z.flush(); train_geo.flush(); val_geo.flush()
        def magnitudes(array):
            columns = []
            for arm in range(spec["arms"]):
                for item, offset in (("position", arm*2), ("rotation", arm*2+1)):
                    columns.append({"arm": arm, "type": item,
                                    "p50_p90": np.percentile(array[:, offset], [50, 90]).tolist()})
            return columns
        records[str(k)] = {"train_pairs": int(len(train_rows)), "val_pairs": int(len(val_all)),
                           "val_sample_pairs": int(len(val_selected)), "excluded_zero_pair_k": False,
                           "train_goal_magnitudes": magnitudes(train_geo),
                           "val_goal_magnitudes": magnitudes(val_geo),
                           "files": {name: str(directory / name) for name in
                                     ("train_rows.npy", "train_zbar.npy", "val_rows.npy", "val_zbar.npy")}}
        del train_z, val_z, train_geo, val_geo
    result = {"task": task, "requested_H": requested, "used_H": used,
              "excluded_zero_pair_k": [int(k) for k in requested if int(k) not in used],
              "k": records, "val_sample_seed": 0, "val_max_pairs_per_k": 2000,
              "goal_statistics_frozen": True}
    write_json(task_out / "gates/pairs.json", result)
    return result


def _z_range(task, ks):
    spec = _task_paths(task)
    root = spec["task_out"] / "pairs"
    per_k = {}
    for k in ks:
        rows = mmap(root / f"k_{k:03d}/train_rows.npy")
        z = mmap(root / f"k_{k:03d}/train_zbar.npy")
        per_k[int(k)] = {"count": int(len(rows)), "z": z}
    dims = spec["goal_dim"]
    all_low, all_high, old_low, old_high = [], [], [], []
    if 5 not in per_k:
        raise RuntimeError(f"k=5 missing from {task} H")
    for dim in range(dims):
        merged = np.concatenate([np.asarray(per_k[k]["z"][:, dim], dtype=np.float32) for k in ks])
        p = np.percentile(merged, [0.5, 99.5])
        all_low.append(float(p[0])); all_high.append(float(p[1]))
        pold = np.percentile(np.asarray(per_k[5]["z"][:, dim], dtype=np.float32), [0.5, 99.5])
        old_low.append(float(pold[0])); old_high.append(float(pold[1]))
    result = {"new": {"low": all_low, "high": all_high, "pair_count": sum(v["count"] for v in per_k.values()),
                       "source_k": [int(k) for k in ks]},
              "old": {"low": old_low, "high": old_high, "pair_count": per_k[5]["count"], "source_k": [5]}}
    write_json(spec["task_out"] / "gates/z_ranges.json", result)
    return result


def action_diagnostics(zbar, raw_action, ranges, arm_width, arms):
    z = np.asarray(zbar, dtype=np.float64).reshape(-1)
    action = np.asarray(raw_action, dtype=np.float64).reshape(5, arms * 7)
    result = {"zbar": z.tolist()}
    for label in ("new", "old"):
        bound = ranges[label]
        low, high = np.asarray(bound["low"], dtype=np.float64), np.asarray(bound["high"], dtype=np.float64)
        outside = (z < low) | (z > high)
        result[f"zbar_outside_{label}"] = bool(np.any(outside))
        result[f"zbar_outside_{label}_by_arm"] = [bool(np.any(outside[i*arm_width:(i+1)*arm_width]))
                                                       for i in range(arms)]
    saturated = np.abs(action) > 1.0
    result["g_theta_saturation_by_arm"] = [float(np.mean(saturated[:, i*7:(i+1)*7]))
                                            for i in range(arms)]
    return result


def _predictor_template(task):
    import jax
    import jax.numpy as jnp
    from v21iq_inverse import _model_factory
    spec = _task_paths(task)
    model = _model_factory(spec["action_dim"] * 5)
    sample = jnp.zeros((1, spec["state_dim"] + spec["goal_dim"]), dtype=jnp.float32)
    template = model.init(jax.random.PRNGKey(0), sample)["params"]
    return model, template


def inverse_predictor_from(path, task=None, *, clip=True):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp

    path = Path(path)
    if task is None:
        task = "transport_mh300" if "transport_mh300" in str(path) else "can_wb20"
    model, template = _predictor_template(task)
    params = [serial.from_bytes(template, (path / f"seed_{seed}.msgpack").read_bytes()) for seed in range(5)]

    @jax.jit
    def apply(x):
        return jnp.stack([model.apply({"params": one}, x) for one in params])

    def predict(inputs):
        value = np.asarray(apply(np.asarray(inputs, dtype=np.float32)), dtype=np.float64).mean(axis=0)
        return np.clip(value, -1.0, 1.0) if clip else value
    predict.parameter_sha256 = [sha(path / f"seed_{seed}.msgpack") for seed in range(5)]
    return predict


def _predict_and_error(predict, x, y, arms):
    pred = []
    for start in range(0, len(x), 512):
        pred.append(np.asarray(predict(np.asarray(x[start:start+512], dtype=np.float32))))
    pred = np.concatenate(pred, axis=0).reshape(-1, 5, arms, 7)
    ref = np.asarray(y, dtype=np.float64).reshape(-1, 5, arms, 7)
    out = {}
    for arm in range(arms):
        d = np.abs(pred[:, :, arm] - ref[:, :, arm])
        out[str(arm)] = {
            "position_command_p50_p90": np.percentile(d[..., :3], [50, 90]).tolist(),
            "rotation_command_p50_p90": np.percentile(d[..., 3:6], [50, 90]).tolist(),
            "gripper_command_p50_p90": np.percentile(d[..., 6], [50, 90]).tolist(),
        }
    return pred, out


def _old_predictor(task):
    if task == "transport_mh300":
        import v21gf_transport as transport
        import v21gf_transport_data as data
        import v21gf_transport_learning as learning
        transport.OUT = TR2; data.OUT = TR2; learning.OUT = TR2
        return learning.inverse_predictor(0, clip=True)
    import v21gf_data as data
    import v21gf_learning as learning
    data.OUT, data.TASK = CAN4, "can"
    return learning.inverse_predictor(0, clip=True)


def _verify_zbar_k5(task, context, train_rows, train_z):
    rows = np.asarray(train_rows[:1000], dtype=np.int64)
    actual = np.asarray(train_z[:len(rows)], dtype=np.float64)
    if task == "transport_mh300":
        import v21gf_transport as transport
        import v21gf_transport_data as data
        import v21gf_transport_learning as learning
        transport.OUT = TR2; data.OUT = TR2; learning.OUT = TR2
        full = learning.inverse_inputs(0, rows)
        old = full[:, data.STATE_DIM:].astype(np.float64)
    else:
        import v21gf_can4_wb20 as can4
        runtime = can4.setup_runtime()
        neighborhood = can4.CandidateNeighborhood(0)
        raw = context["raw"]
        old = neighborhood.normalized_goals(raw[rows], rows + 5,
                                             phase_closed=np.asarray(context["phase"][rows], dtype=bool))
    difference = float(np.max(np.abs(actual - np.asarray(old, dtype=np.float64))))
    if difference > 1e-6:
        raise RuntimeError(f"{task} k=5 normalized goal differs from original input path: {difference}")
    return {"pairs": int(len(rows)), "max_abs_difference": difference, "limit": 1e-6}


def train_inverse_multihorizon(task):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from v21iq_inverse import _model_factory

    started = time.perf_counter()
    spec = _task_paths(task)
    task_out = spec["task_out"]
    pair_info = read_json(task_out / "gates/pairs.json")
    ks = [int(k) for k in pair_info["used_H"]]
    _, context = _load_pair_context(task)
    graph, pair_root = spec["graph"], task_out / "pairs"
    states, actions = context["state"], context["actions"]
    train_by_k, val_by_k = {}, {}
    for k in ks:
        directory = pair_root / f"k_{k:03d}"
        train_by_k[k] = (mmap(directory / "train_rows.npy"), mmap(directory / "train_zbar.npy"))
        val_by_k[k] = (mmap(directory / "val_rows.npy"), mmap(directory / "val_zbar.npy"))
    first_rows, first_z = train_by_k[5]
    zbar_check = _verify_zbar_k5(task, context, first_rows, first_z)
    model = _model_factory(spec["action_dim"] * 5)
    optimizer = optax.adamw(learning_rate=1e-3, weight_decay=1e-4)

    @jax.jit
    def update(params, state, xb, yb):
        loss, grad = jax.value_and_grad(lambda p: jnp.mean((model.apply({"params": p}, xb) - yb) ** 2))(params)
        updates, state = optimizer.update(grad, state, params)
        return optax.apply_updates(params, updates), state, loss

    @jax.jit
    def val_loss(params, xb, yb):
        return jnp.mean((model.apply({"params": params}, xb) - yb) ** 2)

    @jax.jit
    def training_ensemble(params_tuple, xb):
        return jnp.stack([model.apply({"params": params}, xb) for params in params_tuple])

    def batches(rows, zbar, begin, end):
        r = np.asarray(rows[begin:end], dtype=np.int64)
        x = np.column_stack((np.asarray(states[r], dtype=np.float32), np.asarray(zbar[begin:end], dtype=np.float32)))
        y = np.asarray(actions[r[:, None] + np.arange(5)].reshape(len(r), -1), dtype=np.float32)
        return x, y

    val_arrays = {}
    for k in ks:
        rows, zbar = val_by_k[k]
        # Keep the prescribed <= 2,000 rows per horizon in a bounded array.
        chunks = [batches(rows, zbar, begin, min(begin+512, len(rows)))
                  for begin in range(0, len(rows), 512)]
        val_arrays[k] = chunks

    train_dir = task_out / "inverse"
    train_dir.mkdir(parents=True, exist_ok=True)
    models = []
    all_best_params = []
    for seed in range(5):
        params = model.init(jax.random.PRNGKey(seed),
                            jnp.zeros((1, spec["state_dim"] + spec["goal_dim"]), dtype=jnp.float32))["params"]
        opt_state = optimizer.init(params)
        rng = np.random.default_rng(seed)
        best, best_step, best_params, misses = np.inf, 0, params, 0
        steps = 0
        for steps in range(1, 50_001):
            counts = rng.multinomial(1024, np.full(len(ks), 1.0 / len(ks)))
            xb_parts, yb_parts = [], []
            for k, count in zip(ks, counts):
                if count == 0:
                    continue
                rows, zbar = train_by_k[k]
                picks = rng.integers(0, len(rows), int(count))
                selected_rows = np.asarray(rows[picks], dtype=np.int64)
                xb_parts.append(np.column_stack((np.asarray(states[selected_rows], dtype=np.float32),
                                                 np.asarray(zbar[picks], dtype=np.float32))))
                yb_parts.append(np.asarray(actions[selected_rows[:, None] + np.arange(5)]
                                           .reshape(len(selected_rows), -1), dtype=np.float32))
            xb, yb = np.concatenate(xb_parts), np.concatenate(yb_parts)
            permutation = rng.permutation(len(xb))
            params, opt_state, train_value = update(params, opt_state,
                                                    jnp.asarray(xb[permutation]), jnp.asarray(yb[permutation]))
            if steps % 1000:
                continue
            by_k = {}
            for k in ks:
                losses = []
                count = 0
                for vx, vy in val_arrays[k]:
                    losses.append(float(val_loss(params, jnp.asarray(vx), jnp.asarray(vy))) * len(vx))
                    count += len(vx)
                by_k[str(k)] = float(sum(losses) / count)
            value = float(np.mean(list(by_k.values())))
            if value < best:
                best, best_step, best_params, misses = value, steps, params, 0
            else:
                misses += 1
            print(f"{task} inverse seed={seed} step={steps} val={value:.8g}", flush=True)
            if misses >= 5:
                break
        payload = serial.to_bytes(jax.device_get(best_params))
        path = train_dir / f"seed_{seed}.msgpack"
        temp = path.with_suffix(".tmp")
        temp.write_bytes(payload); temp.replace(path)
        digest = sha(path)
        all_best_params.append(best_params)
        models.append({"seed": seed, "best_step": best_step, "executed_step": steps,
                       "best_val_mse": float(best), "sha256": digest})
    ranges = _z_range(task, ks)
    predictor = inverse_predictor_from(train_dir, task, clip=True)
    old_predict = _old_predictor(task)
    val_errors = {}
    path_check = 0.0
    for k in ks:
        rows, zbar = val_by_k[k]
        all_new, all_old, all_y = [], [], []
        for begin in range(0, len(rows), 512):
            end = min(begin+512, len(rows))
            x, y = batches(rows, zbar, begin, end)
            # Direct training-parameter route and the saved evaluation path must agree.
            direct = np.asarray(training_ensemble(tuple(all_best_params), jnp.asarray(x))).mean(axis=0)
            direct = np.clip(direct, -1., 1.)
            routed = predictor(x)
            path_check = max(path_check, float(np.max(np.abs(direct-routed))))
            all_new.append(routed); all_old.append(old_predict(x)); all_y.append(y)
        new_error = _prediction_error(np.concatenate(all_new), np.concatenate(all_y), spec["arms"])
        old_error = _prediction_error(np.concatenate(all_old), np.concatenate(all_y), spec["arms"])
        val_errors[str(k)] = {"pairs": int(len(rows)), "new_multihorizon": new_error,
                              "existing_k5": old_error}
    if path_check > 1e-5:
        raise RuntimeError(f"{task} saved evaluation predictor max difference {path_check}")
    result = {"task": task, "models": models, "used_H": ks,
              "pair_counts": {k: {"train": pair_info["k"][str(k)]["train_pairs"],
                                  "val": pair_info["k"][str(k)]["val_pairs"],
                                  "val_sample": pair_info["k"][str(k)]["val_sample_pairs"]}
                              for k in ks},
              "zbar_k5_path_check": zbar_check,
              "evaluation_predictor_path_max_abs_difference": path_check,
              "evaluation_predictor_path_limit": 1e-5,
              "z_ranges": ranges, "val_action_errors": val_errors,
              "elapsed_seconds": time.perf_counter()-started,
              "devices": [str(device) for device in jax.devices()]}
    write_json(task_out / "gates/inverse_training.json", result)
    return result


def _prediction_error(pred, ref, arms):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 5, arms, 7)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1, 5, arms, 7)
    result = {}
    for arm in range(arms):
        delta = np.abs(pred[:, :, arm] - ref[:, :, arm])
        result[str(arm)] = {"position_command_p50_p90": np.percentile(delta[..., :3], [50, 90]).tolist(),
                            "rotation_command_p50_p90": np.percentile(delta[..., 3:6], [50, 90]).tolist(),
                            "gripper_command_p50_p90": np.percentile(delta[..., 6], [50, 90]).tolist()}
    return result


def _prepare_transport_workspace():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as inverse_learning

    TRANSPORT_OUT.mkdir(parents=True, exist_ok=True)
    graph_link = TRANSPORT_OUT / "graph"
    if not graph_link.exists() and not graph_link.is_symlink():
        graph_link.symlink_to(os.path.relpath(TR2 / "graph", graph_link.parent), target_is_directory=True)
    transport.OUT = TRANSPORT_OUT
    data.OUT = TRANSPORT_OUT
    inverse_learning.OUT = TRANSPORT_OUT
    constants_path = TRANSPORT_OUT / "constants.json"
    if not constants_path.exists():
        shutil.copyfile(TR2 / "constants.json", constants_path)
    return transport, data, inverse_learning


def perturb_calibration():
    started = time.perf_counter()
    transport, data, _ = _prepare_transport_workspace()
    from v21gf_task import TRANSPORT, raw_state
    from v21gf_transport import OFFLINE_ROWS

    graph = TR2 / "graph"
    stats = read_json(TR2 / "constants.json")
    observations = mmap(graph / "observations.npy")
    features = mmap(graph / "neighbor_normalized.npy")
    offsets = np.asarray(mmap(graph / "offsets.npy"), dtype=np.int64)
    demo_ids = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
    sample = np.random.default_rng(0).choice(len(observations), size=min(10000, len(observations)), replace=False)
    epsilon = np.random.default_rng(1).normal(size=(len(sample), 39))
    mu_p, sigma_p = np.asarray(stats["mu_p"], dtype=np.float64), np.asarray(stats["sigma_p_dim"], dtype=np.float64)
    kappa = float(stats["kappa_T"])
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(features, dtype=np.float64))
    query_workers = max(1, min(8, (os.cpu_count() or 1) - 2))
    def measure(sigma, need_quantiles=False):
        perturbed = np.asarray(observations[sample], dtype=np.float64).copy()
        p = (perturbed[:, :39] - mu_p) / sigma_p
        perturbed[:, :39] = (p + float(sigma)*epsilon) * sigma_p + mu_p
        o = ((raw_state(TRANSPORT, perturbed) - np.asarray(stats["mu_T"], dtype=np.float64))
             / np.asarray(stats["sigma_T"], dtype=np.float64))
        d = np.empty(len(sample), dtype=np.float64)
        for begin in range(0, len(sample), 256):
            rows = sample[begin:begin+256]
            k = min(32, len(features)); pending = np.arange(len(rows))
            while len(pending):
                dist, idx = tree.query(o[begin+pending], k=k, workers=query_workers)
                if k == 1:
                    dist, idx = dist[:, None], idx[:, None]
                diff = demo_ids[idx] != demo_ids[rows[pending], None]
                found = np.any(diff, axis=1)
                if np.any(found):
                    pos = np.argmax(diff[found], axis=1)
                    selected = idx[found, pos]
                    d[begin+pending[found]] = np.linalg.norm(
                        o[begin+pending[found]].astype(np.float64)-features[selected].astype(np.float64), axis=1)
                pending = pending[~found]
                if len(pending):
                    if k >= len(features):
                        raise RuntimeError("No different-demo row for perturbation query")
                    k = min(len(features), k*2)
        step_distance = kappa*d
        return {"sigma": float(sigma), "m_p50": float(np.percentile(step_distance,50)),
                "D_p_p10_p90": np.percentile(step_distance,[10,90]).tolist(),
                "D_p_p50": float(np.percentile(step_distance,50))}
    sigma = float(stats["perturb_scale"])
    records = [measure(sigma)]
    converged = abs(records[-1]["m_p50"]-5.) <= .1
    for _ in range(6):
        if converged:
            break
        sigma = sigma * 5. / records[-1]["m_p50"]
        records.append(measure(sigma))
        converged = abs(records[-1]["m_p50"]-5.) <= .1
    bisection = []
    if not converged:
        below = [r for r in records if r["m_p50"] < 5.]
        above = [r for r in records if r["m_p50"] > 5.]
        if not below or not above:
            raise RuntimeError(f"sigma calibration failed to bracket D*=5: {records}")
        lo = max(below, key=lambda r: r["sigma"])
        hi = min(above, key=lambda r: r["sigma"])
        for _ in range(10):
            mid = measure((lo["sigma"]+hi["sigma"])/2)
            bisection.append(mid)
            if mid["m_p50"] < 5.:
                lo = mid
            else:
                hi = mid
    final = min(records+bisection, key=lambda r: abs(r["m_p50"]-5.))
    perturb = {"sample_seed":0,"sample_rows":int(len(sample)),"epsilon_seed":1,
               "target_D_star":5.0,"sigma_0":float(stats["perturb_scale"]),
               "iterations":records,"bisection":bisection,
               "perturb_scale_step":float(final["sigma"]),"final_m_p50":float(final["m_p50"]),
               "D_p_p10_p90":final["D_p_p10_p90"],"elapsed_seconds":time.perf_counter()-started,
               "nearest_excludes_same_demo":True,"cKDTree_query_workers":query_workers}
    write_json(TRANSPORT_OUT / "perturbation.json", perturb)
    return perturb


def _compute_label_range_summary(labels_dir, ranges, kappa):
    info = read_json(labels_dir / "summary.json")
    n = int(info["rows"])
    ids = mmap(labels_dir / "source_ids.npy")[:n]
    weights = mmap(labels_dir / "weights.npy")[:n]
    goals = mmap(labels_dir / "goals.npy")[:n]
    result = {}
    for variant, name in enumerate(("original", "perturb_1", "perturb_2")):
        count = {"new": 0, "old": 0}; outside = {"new": 0, "old": 0}
        for start in range(0, n, 1024):
            end = min(start+1024,n)
            selected_rows = ids[start:end,0] == variant
            if not np.any(selected_rows):
                continue
            w = np.asarray(weights[start:end][selected_rows], dtype=np.float64)
            z = np.asarray(goals[start:end][selected_rows], dtype=np.float64)
            keep = w > 0.01
            for kind in ("new","old"):
                lo = np.asarray(ranges[kind]["low"], dtype=np.float64)
                hi = np.asarray(ranges[kind]["high"], dtype=np.float64)
                flags = (z < lo[None,None,:]) | (z > hi[None,None,:])
                outside[kind] += int(np.count_nonzero(np.any(flags,axis=2) & keep))
                count[kind] += int(np.count_nonzero(keep))
        result[name] = {kind: {"out_of_range_candidates": outside[kind], "candidates": count[kind],
                               "fraction": outside[kind]/count[kind] if count[kind] else None}
                        for kind in ("new","old")}
    return result


def labels():
    transport, data, learning_module = _prepare_transport_workspace()
    perturb = read_json(TRANSPORT_OUT / "perturbation.json")
    constants = read_json(TR2 / "constants.json")
    constants["perturb_scale"] = float(perturb["perturb_scale_step"])
    write_json(TRANSPORT_OUT / "constants.json", constants)
    summary = learning_module.relabel(0)
    ranges = read_json(TRANSPORT_OUT / "gates/z_ranges.json")
    labels_dir = TRANSPORT_OUT / "labels"
    ranges_summary = _compute_label_range_summary(labels_dir, ranges, constants["kappa_T"])
    noise = summary["M1_5"]
    distance = noise["perturbed_state_distances"]
    result = {"counts_original_perturb1_perturb2": summary["counts"],
              "rows": summary["rows"], "noise_check": noise,
              "perturbation_Dp_p50_p90": {
                  variant: (np.asarray(values["distance_to_original_o_bar_p50_p90"])*constants["kappa_T"]).tolist()
                  for variant,values in distance.items()},
              "nearest_step_p50_p90": {
                  variant: (np.asarray(values["nearest_dist_p50_p90"])*constants["kappa_T"]).tolist()
                  for variant,values in distance.items()},
              "label_zbar_outside_train_range_w_gt_0_01": ranges_summary}
    if min(summary["counts"][1:]) <= 0 or noise["standardized_noise_ratio_min_max"][0] < .97 or \
            noise["standardized_noise_ratio_min_max"][1] > 1.03:
        raise RuntimeError(f"K2 label checks failed: {result}")
    write_json(labels_dir / "trk_summary.json", result)
    return result


def flow_train():
    _prepare_transport_workspace()
    import v21gf_transport_data as data
    import v21gf_learning as learning
    data.OUT = TRANSPORT_OUT
    data.read_json = read_json
    learning.data = data
    result = learning.train_flow(0)
    hashes = {step: sha(TRANSPORT_OUT / "flow" / f"ema_{step}.msgpack")
              for step in (25000,50000,75000,100000)}
    result["checkpoint_sha256"] = hashes
    result["source_label"] = str(TRANSPORT_OUT / "labels")
    write_json(TRANSPORT_OUT / "gates/flow_training.json", result)
    return result


def _setup_transport_eval():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as inverse_learning
    import v21gf_transport_online as online
    import v21gf_learning as flow_learning
    transport.OUT = TRANSPORT_OUT
    data.OUT = TRANSPORT_OUT
    inverse_learning.OUT = TRANSPORT_OUT
    online.OUT = TRANSPORT_OUT
    flow_learning.data = data
    data.read_json = read_json
    return transport, data, inverse_learning, online, flow_learning


def _setup_can_eval():
    import v21gf_can4_wb20 as can4
    runtime = can4.setup_runtime()
    import v21gf_online as online
    online.WORKERS = max(1, min(13, int(os.environ.get("V21GF_WORKERS", str(can4.WORKERS)))))
    # Protect the precomputed hysteresis phases: all online phases are driven by issued actions.
    return can4, runtime


def eval_gate():
    result = {"inverse": {}, "flow": {}}
    expected_old_flow = EXPECTED["transport_flow"]
    actual_old_flow = sha(TR2 / "flow/ema_100000.msgpack")
    if actual_old_flow != expected_old_flow:
        raise RuntimeError(f"old flow hash mismatch {actual_old_flow}")
    result["flow"]["old_100000"] = {"path": str(TR2 / "flow/ema_100000.msgpack"),
                                     "sha256": actual_old_flow, "passed": True}
    hashes = read_json(TRANSPORT_OUT / "gates/inverse_training.json")["models"]
    for task, task_out in (("transport_mh300",TRANSPORT_OUT),("can_wb20",CAN_OUT)):
        model_hashes = [sha(task_out / f"inverse/seed_{i}.msgpack") for i in range(5)]
        recorded = [row["sha256"] for row in read_json(task_out / "gates/inverse_training.json")["models"]]
        if model_hashes != recorded:
            raise RuntimeError(f"{task} inverse checkpoint hash mismatch")
        predictor = inverse_predictor_from(task_out / "inverse", task, clip=False)
        if predictor.parameter_sha256 != model_hashes:
            raise RuntimeError(f"{task} predictor loaded different weights")
        result["inverse"][task] = {"path": str(task_out / "inverse"), "sha256": model_hashes,
                                   "loaded_sha256": predictor.parameter_sha256, "passed": True}
    flow_train_result = read_json(TRANSPORT_OUT / "gates/flow_training.json")
    for step in (25000,50000,75000,100000):
        path = TRANSPORT_OUT / f"flow/ema_{step}.msgpack"
        digest = sha(path)
        if digest != flow_train_result["checkpoint_sha256"][str(step)]:
            raise RuntimeError(f"new flow {step} hash mismatch")
        result["flow"][str(step)] = {"path":str(path),"sha256":digest,"passed":True}
    result["passed"] = True
    write_json(OUT / "gates/eval_gate.json", result)
    return result


def _decision_summary(episodes, arms, transport=False):
    def summarize(decisions):
        total = len(decisions)
        row = {"decisions": total}
        if not total:
            return row
        for name in ("new", "old"):
            flags = [d[f"zbar_outside_{name}"] for d in decisions]
            row[f"zbar_outside_{name}_fraction"] = float(np.mean(flags))
            row[f"zbar_outside_{name}_by_arm"] = [float(np.mean(
                [d[f"zbar_outside_{name}_by_arm"][a] for d in decisions])) for a in range(arms)]
        row["g_theta_saturation_by_arm"] = [float(np.mean(
            [d["g_theta_saturation_by_arm"][a] for d in decisions])) for a in range(arms)]
        modes = {}
        if any("mode" in d for d in decisions):
            for mode in sorted({d.get("mode") for d in decisions if d.get("mode") is not None}):
                modes[mode] = sum(d.get("mode") == mode for d in decisions)
            row["mode_counts"] = modes
            vals = [d["d_step"] for d in decisions if d.get("d_step") is not None]
            row["d_step_p10_p50_p90"] = np.percentile(vals,[10,50,90]).tolist() if vals else None
        return row
    all_decisions = [d for episode in episodes for d in episode.get("decisions", [])]
    result = {"all": summarize(all_decisions)}
    for success, key in ((True,"success"),(False,"failure")):
        result[key] = summarize([d for episode in episodes if bool(episode["success"]) == success
                                 for d in episode.get("decisions",[])])
    if transport:
        for name, lo, hi in (("0_199",0,200),("200_399",200,400),
                             ("400_599",400,600),("600_plus",600,None)):
            selected = [d for d in all_decisions if int(d.get("frame",-1)) >= lo and
                        (hi is None or int(d.get("frame",-1)) < hi)]
            result[name] = summarize(selected)
    return result


def _transport_progress(episodes):
    names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    result = {}
    for outcome in (True,False):
        rows = [e for e in episodes if bool(e["success"]) == outcome]
        result["success" if outcome else "failure"] = {
            "episodes": len(rows),
            "reached_fraction": [float(np.mean([e["progress_first_frame"][i] is not None for e in rows]))
                                 if rows else None for i in range(5)],
            "stages": list(names)}
    return result


def eval_transport(name, mode, step=None):
    started = time.perf_counter()
    transport, data, inverse_learning, online, flow_learning = _setup_transport_eval()
    ranges = read_json(TRANSPORT_OUT / "gates/z_ranges.json")
    predictor = inverse_predictor_from(TRANSPORT_OUT / "inverse", "transport_mh300", clip=False)
    flow = None
    if mode == "flow":
        flow_path = (TR2 / "flow/ema_100000.msgpack" if name == "T-F0" else
                     TRANSPORT_OUT / f"flow/ema_{step}.msgpack")
        expected = EXPECTED["transport_flow"] if name == "T-F0" else \
            read_json(TRANSPORT_OUT / "gates/flow_training.json")["checkpoint_sha256"][str(step)]
        if sha(flow_path) != expected:
            raise RuntimeError(f"flow hash mismatch before {name}")
        flow = flow_learning.flow_predictor(0, 100000 if name == "T-F0" else step, 1)
    destination = TRANSPORT_OUT / "eval" / name
    result = online.eval_policy(0, "planner" if mode == "planner" else "flow",
                                None if mode == "planner" else (100000 if name == "T-F0" else step),
                                output_dir=destination, inverse_predictor_override=predictor,
                                flow_predictor_override=flow, inverse_z_ranges=ranges)
    episodes = _read_jsonl(destination / "episodes.jsonl")
    diagnostics = _decision_summary(episodes, 2, transport=True)
    result["trk_decision_summary"] = diagnostics
    result["transport_progress_reached_fraction"] = _transport_progress(episodes)
    result["inverse_sha256"] = predictor.parameter_sha256
    result["flow_sha256"] = (None if flow is None else sha(TR2 / "flow/ema_100000.msgpack"
                              if name == "T-F0" else TRANSPORT_OUT / f"flow/ema_{step}.msgpack"))
    result["elapsed_seconds"] = time.perf_counter()-started
    write_json(destination / "trk_summary.json", result)
    return result


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def eval_can():
    started = time.perf_counter()
    can4, runtime = _setup_can_eval()
    ranges = read_json(CAN_OUT / "gates/z_ranges.json")
    predictor = inverse_predictor_from(CAN_OUT / "inverse", "can_wb20", clip=False)
    destination = CAN_OUT / "eval/C-P"
    result = can4.evaluate(0, "planner", None, "C-P", runtime, output_dir=destination,
                           inverse_predictor_override=predictor, inverse_z_ranges=ranges)
    episodes = _read_jsonl(destination / "episodes.jsonl")
    result["trk_decision_summary"] = _decision_summary(episodes,1,transport=False)
    result["inverse_sha256"] = predictor.parameter_sha256
    result["elapsed_seconds"] = time.perf_counter()-started
    write_json(destination / "trk_summary.json",result)
    return result


def _hash_end():
    start_path = LOGS / "source_hashes_start.json"
    if not start_path.is_file():
        raise RuntimeError("start input hash manifest is missing")
    start = read_json(start_path)["files"]
    current = {}
    for key,path in source_paths().items():
        if path.is_file():
            st = path.stat()
            current[key] = {"path":str(path),"sha256":sha(path),"mtime_unix":st.st_mtime}
        else:
            current[key] = {"path":str(path),"missing":True}
    end_by_key = {key:value.get("sha256") for key,value in current.items()}
    start_by_key = {key:value.get("sha256") for key,value in start.items()}
    comparison = {key:{"path":current[key]["path"],"start":start_by_key.get(key),
                       "end":end_by_key.get(key),"same":start_by_key.get(key)==end_by_key.get(key)}
                  for key in current}
    result = {"passed": all(row["same"] for row in comparison.values()),"files":comparison}
    write_json(LOGS / "source_hashes_end.json",{"files":current})
    write_json(LOGS / "source_hash_comparison.json",result)
    if not result["passed"]:
        raise RuntimeError("one or more input hashes changed during v2.1gf-trk")
    return result


def _md_table(header, rows):
    return "| " + " | ".join(header) + " |\n|" + "|".join(["---"]*len(header)) + "|\n" + \
        "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in rows) + "\n"


def report():
    hashes = _hash_end()
    gate = read_json(OUT / "gates/input.json")
    kt = read_json(LOGS / "k_task.json")
    inv_t = read_json(TRANSPORT_OUT / "gates/inverse_training.json")
    inv_c = read_json(CAN_OUT / "gates/inverse_training.json")
    perturb = read_json(TRANSPORT_OUT / "perturbation.json")
    label = read_json(TRANSPORT_OUT / "labels/trk_summary.json")
    flow = read_json(TRANSPORT_OUT / "gates/flow_training.json")
    evals = {}
    for name in ("T-P","T-F0","T-F-25000","T-F-50000","T-F-75000","T-F-100000"):
        evals[name] = read_json(TRANSPORT_OUT / "eval" / name / "trk_summary.json")
    evals["C-P"] = read_json(CAN_OUT / "eval/C-P/trk_summary.json")
    lines = ["# Graph Critic v2.1gf-trk — 다중 거리 목표와 step 단위 섭동 결과", "",
             "## 1. 동기화·입력·nvidia-smi·절전 억제", "",
             f"- 브랜치 `{gate['branch']}`, HEAD `{gate['head']}`, d3725ec ancestor `{gate['d3725ec_ancestor']}`, input gate `{gate['passed']}`.",
             "- QC/FQL/DQC HEAD: `d2d6234` / `e8cd16e` / `f9ba3c7`.",
             "- 절전 억제: `systemd-inhibit --what=sleep:idle --who=graphcritic --why=v2.1gf-trk --mode=block`.",
             "- 입력 SHA256 시작·보고 직전 비교:", "",
             _md_table(["입력", "SHA256 시작", "SHA256 끝", "같음"],
                       [[k,v["start"],v["end"],v["same"]] for k,v in hashes["files"].items()]),
             "- Transport baseline: P 14/50, flow 100k 6/50; source episodes JSONL 해시는 1절 표.",
             "- Reused input file and code hashes: `logs/source_hashes_start.json`, `logs/source_hashes_end.json`.",
             "- GPU stage records: `logs/*.nvidia-smi.txt`; runner inhibition command recorded above.",
             "", "## 2. K_task", "",
             _md_table(["task", "D1 p10", "D1 p50", "D1 p90", "D1 p99", "K_task", "clamp60", "|H|"],
                       [[task,*[f"{x:.8g}" for x in item["D1_p10_p50_p90_p99"]],item["K_task"],item["clamped_at_60"],len(item["H"])]
                        for task,item in kt.items()]),
             "", "## 3. gθ — 쌍, 학습, 검증", ""]
    for task,result in (("Transport",inv_t),("Can WB20",inv_c)):
        lines += [f"### {task}", "",
                  _md_table(["k", "train pairs", "val pairs", "val sample", "train ‖Δp‖/‖ω‖ p50/p90"],
                            [[k,v["train_pairs"],v["val_pairs"],v["val_sample_pairs"],
                              json.dumps({"train":v["train_goal_magnitudes"],"val":v["val_goal_magnitudes"]},
                                         separators=(",",":"))]
                             for k,v in result["pair_counts"].items()]),
                  _md_table(["seed", "best step", "executed step", "best val MSE", "SHA256"],
                            [[m["seed"],m["best_step"],m["executed_step"],m["best_val_mse"],m["sha256"]]
                             for m in result["models"]]),
                  _md_table(["k", "pairs", "new gθ error by arm", "existing k=5 gθ error by arm"],
                            [[k,v["pairs"],json.dumps(v["new_multihorizon"],separators=(",",":")),
                              json.dumps(v["existing_k5"],separators=(",",":"))]
                             for k,v in result["val_action_errors"].items()]),
                  f"- z̄ k=5 path max difference: {result['zbar_k5_path_check']['max_abs_difference']}; evaluation predictor path max difference: {result['evaluation_predictor_path_max_abs_difference']}.",
                  ""]
    lines += ["## 4. Transport 섭동과 flow", "",
              _md_table(["반복", "σ", "m(σ) p50", "D_p p10", "D_p p90"],
                        [[i+1,r["sigma"],r["m_p50"],r["D_p_p10_p90"][0],r["D_p_p10_p90"][1]]
                         for i,r in enumerate(perturb["iterations"]+perturb["bisection"])]),
              f"- σ*: {perturb['perturb_scale_step']}; m(σ*): {perturb['final_m_p50']}; D_p p10/p90: {perturb['D_p_p10_p90']}.",
              f"- Labels original/perturb1/perturb2: {label['counts_original_perturb1_perturb2']}; standardized noise ratio min/max: {label['noise_check']['standardized_noise_ratio_min_max']}.",
              f"- Perturbation D_p p50/p90: `{label['perturbation_Dp_p50_p90']}`; nearest step p50/p90: `{label['nearest_step_p50_p90']}`.",
              f"- Label goal z̄ outside train ranges, w>0.01: `{label['label_zbar_outside_train_range_w_gt_0_01']}`.",
              _md_table(["checkpoint", "steps", "SHA256"],
                        [[step,step,digest] for step,digest in flow["checkpoint_sha256"].items()]),
              "", "## 5. Rollout 성공률·성공 길이", "",
              _md_table(["run", "episodes", "successes", "success rate", "success length p50", "gθ SHA256", "flow SHA256"],
                        [[name,r["episodes"],r["successes"],r["success_rate"],r["success_length_p50"],
                          json.dumps(r["inverse_sha256"]),r.get("flow_sha256")] for name,r in evals.items()]),
              _md_table(["reference", "success rate", "success length p50"],
                        [["Transport tr2 P, existing gθ",0.28,326],["Transport tr2 flow100k, existing gθ",0.12,396],
                         ["Transport projection P",0.32,331],["Transport projection flow100k",0.30,422],
                         ["BC",0.436,594.9],["GSR",0.42,463.2],["Graph selection N=32",0.40,397.6],
                         ["Can WB20 can4 P",0.94,104],["Can WB20 projection P",0.80,107]]),
              "", "## 6. 결정 기록", ""]
    for name,r in evals.items():
        lines += [f"### {name}", "",
                  _md_table(["group", "decisions", "z̄ new outside", "z̄ old outside", "new by arm", "old by arm", "gθ saturation by arm", "P mode counts", "d_step p10/p50/p90"],
                            [[group,v.get("decisions"),v.get("zbar_outside_new_fraction"),v.get("zbar_outside_old_fraction"),
                              v.get("zbar_outside_new_by_arm"),v.get("zbar_outside_old_by_arm"),
                              v.get("g_theta_saturation_by_arm"),v.get("mode_counts"),v.get("d_step_p10_p50_p90")]
                             for group,v in r["trk_decision_summary"].items()]), ""]
    lines += ["## 7. Transport 진행 단계 도달률", ""]
    for name in ("T-P","T-F0","T-F-25000","T-F-50000","T-F-75000","T-F-100000"):
        lines.append(f"- {name}: `{evals[name]['transport_progress_reached_fraction']}`")
    lines += ["", "## 8. 확인·수정", "",
              f"- z̄ k=5 check: Transport `{inv_t['zbar_k5_path_check']}`; Can `{inv_c['zbar_k5_path_check']}`.",
              f"- evaluation predictor path max difference: Transport `{inv_t['evaluation_predictor_path_max_abs_difference']}`; Can `{inv_c['evaluation_predictor_path_max_abs_difference']}`.",
              f"- label check: `{label['noise_check']['standardized_noise_ratio_min_max']}`, labels `{label['counts_original_perturb1_perturb2']}`.",
              f"- rollout parameter hashes: `{read_json(OUT / 'gates/eval_gate.json')}`.",
              "- `experiments/v21gf_multihorizon.py:input_gate` — expected Transport offsets hash had a transposed substring; corrected to the trq report hash and verified against the file.",
              "- `experiments/v21gf_multihorizon.py:train_inverse_multihorizon` — eager versus JIT output differed by `4.003465175628218e-4`; validation comparison now uses the evaluation JIT ensemble route.",
              "- `experiments/v21gf_multihorizon.py:_load_pair_context` — Can import needed repository root on `sys.path`; added it.",
              "- `experiments/v21gf_multihorizon.py:perturb_calibration` — first exact cKDTree attempt was terminated after 1202.8 s; retry uses parallel exact cKDTree queries. Input distances are unchanged.",
              "- `experiments/v21gf_multihorizon.py:build_pairs` — validation pair samples use a fresh seed 0 generator per horizon.",
              "- evaluator changes: optional predictor overrides with unchanged default routes.",
              "", "## 9. 단계별 자원", "",
              _resource_table(), "", "## 10. 커밋 목록", "",
              _commit_list(), "", "## push 명령", "",
              "- QC: 변경 없음.", "- FQL: 변경 없음.", "- DQC: 변경 없음.",
              "- 루트: `cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc`.", ""]
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text("\n".join(lines))
    return {"path":str(REPORT),"sha256":sha(REPORT),"input_hashes_passed":hashes["passed"]}


def _resource_table():
    rows=[]
    if LOGS.is_dir():
        for path in sorted(LOGS.glob("*.result.json")):
            result=read_json(path)
            metrics_path=Path(result.get("metrics_json",""))
            metrics=read_json(metrics_path) if metrics_path.is_file() else {}
            time_path=Path(result.get("time_path",""))
            wall=result.get("wall_seconds")
            pss=metrics.get("max_process_tree_pss_bytes")
            rss=metrics.get("max_process_tree_rss_bytes_record_only")
            rows.append([result.get("stage"),result.get("memory_cap_bytes"),result.get("workers"),wall,
                         result.get("throughput"),pss,rss,result.get("exit_code"),result.get("gpu_used")])
    return _md_table(["stage","MemoryMax bytes","W","wall s","throughput","max PSS bytes","max RSS bytes","exit","GPU"],rows)


def _commit_list():
    import subprocess
    try:
        commits=subprocess.check_output(["git","-C",str(ROOT),"log","--oneline","origin/quasi_develop..HEAD"],text=True).strip()
    except subprocess.CalledProcessError:
        commits=""
    return "\n".join(f"- `{line}`" for line in commits.splitlines()) if commits else "- 변경 없음"


def dispatch(stage, argument=None):
    funcs = {
        "input_gate": lambda: input_gate(),
        "k_task": lambda: k_task(),
        "pairs_transport": lambda: build_pairs("transport_mh300"),
        "train_transport": lambda: train_inverse_multihorizon("transport_mh300"),
        "pairs_can": lambda: build_pairs("can_wb20"),
        "train_can": lambda: train_inverse_multihorizon("can_wb20"),
        "perturb_calibration": lambda: perturb_calibration(),
        "labels": lambda: labels(),
        "flow_train": lambda: flow_train(),
        "eval_gate": lambda: eval_gate(),
        "eval_tp": lambda: eval_transport("T-P","planner"),
        "eval_tf0": lambda: eval_transport("T-F0","flow"),
        "eval_tf25": lambda: eval_transport("T-F-25000","flow",25000),
        "eval_tf50": lambda: eval_transport("T-F-50000","flow",50000),
        "eval_tf75": lambda: eval_transport("T-F-75000","flow",75000),
        "eval_tf100": lambda: eval_transport("T-F-100000","flow",100000),
        "eval_cp": lambda: eval_can(),
        "report": lambda: report(),
    }
    if stage not in funcs:
        raise SystemExit(f"unknown stage {stage}; choose from {', '.join(funcs)}")
    result=funcs[stage]()
    print(json.dumps(result,sort_keys=True,allow_nan=False),flush=True)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: v21gf_multihorizon.py STAGE")
    dispatch(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else None)
