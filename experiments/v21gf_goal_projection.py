#!/usr/bin/env python3
"""v2.1gf-trq goal-length projection, audit, and prescribed rollouts."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments"), str(ROOT)]
TRANSPORT = ROOT / "outputs/robomimic/transport_mh/v21gf_tr2/mh300"
CAN4 = ROOT / "outputs/robomimic/can_mh/v21gf_can4/wb20"
CAN2 = ROOT / "outputs/robomimic/can_mh/v21gf_can2/wb20"
TRANSPORT_REF_P = TRANSPORT / "eval/round_0/P/episodes.jsonl"
TRANSPORT_REF_FLOW = TRANSPORT / "eval/round_0/flow_100000/episodes.jsonl"
TRANSPORT_H5 = Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5"
CAN_H5 = ROOT / "outputs/robomimic/can_mh/v21wb/data/wb_subset.hdf5"
OUT = ROOT / "outputs/robomimic/v21gf_trq"
TRANSPORT_OUT = OUT / "transport_mh300"
CAN_OUT = OUT / "can_wb20"
EXPECTED = {
    TRANSPORT_H5: "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347",
    TRANSPORT / "constants.json": "f6466fd8cd95603500229031fdaaabbb861a602058226fc3d239249af35f0e6d",
    TRANSPORT / "graph/cost_steps.npy": "53d823d7fa780283bcb84a86de1b06987c2a46e4af35febc7a39daa884ff5cde",
    TRANSPORT / "flow/ema_100000.msgpack": "b18869d04c3ceca16f2cae79da8c392ddbdb2c48a33943da756a87e6d05c9ced",
    CAN_H5: "a0ec63d1340d1f3ce26d93c64e290b1b04e30058ec7569c94fa74e6085e9d6cd",
    CAN4 / "constants.json": "8f9927c1a4d778803a0ccc4247e70bdc5c1af28825e15b75ef008ba86f35cb90",
    CAN4 / "candidates/round_0/table.npz": "e84e12be82fa868b05dfb899d1fe4a80f73831ac0c3da20518510ac830de0118",
}
EXPECTED_TRANSPORT_CANDIDATES = {
    "cand_C_self": "9898f0e53b0ec9f4f8f3d79e78b6290babc84e8ddf1165909bfe71c02a5b5f6b",
    "cand_C_succ": "1eaa0d953f3468d2d1927dcd8253d18980c807c2db147c339dd7c719674f169e",
    "cand_index": "030dc9d24d4f4c71db1b4243cc040585143ecaae00d31c2585e014cc2f495c66",
    "cand_is_online": "c57343101cfa65a2d82f7ee36900f5b0b0dddde8edba3405885374c479a79e86",
    "cand_onew": "209bd269eee690566ed5b5945ae043261a770ebea115b35fbe39b8b06b1a256d",
    "cand_succ_index": "608b9f006e3e62c482f607574761de2e96a9f2c63518ffcf5f348fb1b001b9e2",
}
EXPECTED_INVERSE = {
    TRANSPORT: [
        "751400bfd84e8f3017e8d3c7372addcf37c4686658acee1d499c9094bd29a43d",
        "6898bbd3ce81cc6a67d2dd6a0e117f1856f2e1b4ec79d927bd1e4650538edb8b",
        "75cb2defb5b6f08d15fde6e1819032e05b73678b5111bd59ba357280f5a3d12f",
        "760ab40e08a609e4d0d7df014b002bb6dc7c4cb282ad6108dbd30c7e0b305cfd",
        "5660b4afde8b30514a66a1d6735de759d72e9d925cb36988cb3c18afdf3102e2",
    ],
    CAN4: [
        "33e33b1cf05af58c8ad46fcbbe044c73fb9c0dbc567820fa31fe25bab8353b35",
        "841cb4d16370a9011f857c580f022bf809d46c07b24f81e8917e222fddbda91a",
        "6490dc904516c018395d4c7317e2fea1934e233fb9a45b59591867921bd45b9e",
        "58e830fe5902cc9eecc86f24b0a213122c81bea593782e9a902ec1c3336fb2c2",
        "f88599444e2f69510c1771c27be26549ad2bc805d7ed3b86d8e10df829e88a68",
    ],
}
TRANSPORT_TRAIN = TRANSPORT / "graph"
CAN_TRAIN = CAN4 / "graph"
ARMS = {"transport_mh300": 2, "can_wb20": 1}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def repo_state() -> dict:
    def git(path, *args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    return {
        "branch": git(ROOT, "branch", "--show-current"),
        "head": git(ROOT, "rev-parse", "HEAD"),
        "fd3deea_is_ancestor": subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "fd3deea", "HEAD"]).returncode == 0,
        "repo_dirty": {str(repo): bool(git(repo, "status", "--porcelain"))
                       for repo in (ROOT, ROOT / "third_party/qc", ROOT / "third_party/fql", ROOT / "third_party/dqc")},
        "submodule_heads": {
            "qc": git(ROOT / "third_party/qc", "rev-parse", "HEAD"),
            "fql": git(ROOT / "third_party/fql", "rev-parse", "HEAD"),
            "dqc": git(ROOT / "third_party/dqc", "rev-parse", "HEAD"),
        },
    }


def input_paths() -> dict[Path, str | None]:
    paths = dict(EXPECTED)
    paths.update({TRANSPORT / f"graph/candidates/{name}.npy": digest
                  for name, digest in EXPECTED_TRANSPORT_CANDIDATES.items()})
    for source, digests in EXPECTED_INVERSE.items():
        paths.update({source / f"inverse/seed_{seed}.msgpack": digest
                      for seed, digest in enumerate(digests)})
    for path in (
        TRANSPORT / "graph/observations.npy", TRANSPORT / "graph/phase.npy",
        TRANSPORT / "graph/offsets.npy", TRANSPORT / "graph/val_demo.npy",
        TRANSPORT_REF_P, TRANSPORT_REF_FLOW,
        CAN_TRAIN / "states.npy", CAN_TRAIN / "actions.npy",
        CAN_TRAIN / "offsets.npy", CAN_TRAIN / "val_demo.npy",
    ):
        paths.setdefault(path, None)
    return paths


def source_snapshot() -> dict:
    paths = input_paths()
    files = {}
    missing = []
    for path in paths:
        if not path.is_file():
            missing.append(str(path))
            continue
        stat = path.stat()
        files[str(path)] = {
            "sha256": sha(path),
            "mtime_unix": stat.st_mtime,
            "mtime_local": datetime.fromtimestamp(stat.st_mtime, ZoneInfo("Asia/Seoul")).isoformat(),
        }
    return {"files": files, "missing": missing}


def input_gate() -> dict:
    paths = input_paths()
    snapshot = source_snapshot()
    actual = {path: row["sha256"] for path, row in snapshot["files"].items()}
    missing = list(snapshot["missing"])
    mismatches = {str(path): {"expected": digest, "actual": actual.get(str(path))}
                  for path, digest in paths.items()
                  if digest is not None and actual.get(str(path)) != digest}

    reference = {}
    for path, expected_successes in ((TRANSPORT_REF_P, 14), (TRANSPORT_REF_FLOW, 6)):
        if not path.is_file():
            continue
        episodes = jsonl(path)
        seeds = sorted(int(row["seed"]) for row in episodes)
        successes = sum(bool(row["success"]) for row in episodes)
        reference[str(path)] = {"episodes": len(episodes), "successes": successes,
                                "expected_episodes": 50, "expected_successes": expected_successes,
                                "seeds": seeds, "sha256": actual[str(path)]}
        if len(episodes) != 50 or successes != expected_successes or seeds != list(range(1000, 1050)):
            mismatches[str(path) + " counts/seeds"] = {
                "expected": {"episodes": 50, "successes": expected_successes,
                             "seeds": list(range(1000, 1050))},
                "actual": {"episodes": len(episodes), "successes": successes, "seeds": seeds},
            }

    repos = repo_state()
    if any(repos["repo_dirty"].values()):
        mismatches["repo_dirty"] = repos["repo_dirty"]
    if repos["branch"] != "v2.1oc":
        mismatches["branch"] = {"expected": "v2.1oc", "actual": repos["branch"]}
    if not repos["fd3deea_is_ancestor"]:
        mismatches["fd3deea_ancestor"] = {"expected": True, "actual": False}
    expected_submodules = {"qc": "d2d62340b7dc3149f04a640870352f95ca5ab1e8",
                           "fql": "e8cd16eb490332924dfa2492097219f181765933",
                           "dqc": "f9ba3c71e479cac163e34de3a9f69f19813de4fd"}
    if repos["submodule_heads"] != expected_submodules:
        mismatches["submodule_heads"] = {"expected": expected_submodules, "actual": repos["submodule_heads"]}

    start_time = datetime.fromtimestamp(time.time(), ZoneInfo("Asia/Seoul"))
    window_start = datetime(2026, 12, 6, 19, 6, tzinfo=ZoneInfo("Asia/Seoul")).timestamp()
    window_end = datetime(2026, 12, 6, 21, 58, tzinfo=ZoneInfo("Asia/Seoul")).timestamp()
    mtimes = {}
    for path, item in snapshot["files"].items():
        if path.startswith(str(TRANSPORT)) or path == str(TRANSPORT_H5):
            mtimes[path] = {"mtime_local": item["mtime_local"],
                            "within_rerun_window_record_only": window_start <= item["mtime_unix"] <= window_end}

    passed = not missing and not mismatches
    result = {
        "passed": passed, "missing": missing, "mismatches": mismatches,
        "sha256": actual, "expected_sha256": {str(k): v for k, v in paths.items() if v is not None},
        "source_snapshot_start": snapshot, "reference_evaluations": reference,
        "transport_mtimes_record_only": mtimes, "repo_state": repos,
        "started_local": start_time.isoformat(),
    }
    write_json(OUT / "gates/input.json", result)
    write_json(OUT / "logs/source_hashes_start.json", snapshot)
    print(json.dumps(result, sort_keys=True), flush=True)
    if not passed:
        raise SystemExit(2)
    return result


class GoalProjection:
    def __init__(self, arms: int, cap_p, cap_omega, low, high):
        self.arms = int(arms)
        self.cap_p = np.asarray(cap_p, dtype=np.float64)
        self.cap_omega = np.asarray(cap_omega, dtype=np.float64)
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)

    def project_raw_values(self, raw_goal):
        original = np.asarray(raw_goal, dtype=np.float64)
        flat = original.reshape(-1, self.arms * 8).copy()
        alpha = np.ones((len(flat), self.arms), dtype=np.float64)
        for arm in range(self.arms):
            base = arm * 8
            dp_norm = np.linalg.norm(flat[:, base:base+3], axis=1)
            w_norm = np.linalg.norm(flat[:, base+3:base+6], axis=1)
            use = dp_norm > 1e-12
            alpha[use, arm] = np.minimum(alpha[use, arm], self.cap_p[arm] / dp_norm[use])
            use = w_norm > 1e-12
            alpha[use, arm] = np.minimum(alpha[use, arm], self.cap_omega[arm] / w_norm[use])
            alpha[:, arm] = np.clip(alpha[:, arm], 0.0, 1.0)
            flat[:, base:base+6] *= alpha[:, arm, None]
        return flat.reshape(original.shape), alpha.reshape(*original.shape[:-1], self.arms)

    def _range_info(self, zbar):
        values = np.asarray(zbar, dtype=np.float64).reshape(-1, self.arms * 8)
        outside = (values < self.low[None, :]) | (values > self.high[None, :])
        return {
            "zbar_outside_pre": bool(np.any(outside)),
            "zbar_outside_by_arm": [bool(np.any(outside[:, a*8:(a+1)*8])) for a in range(self.arms)],
        }

    def _record(self, pre, post, alpha, roundtrip_max):
        pre = np.asarray(pre, dtype=np.float64).reshape(-1)
        post = np.asarray(post, dtype=np.float64).reshape(-1)
        pre_range = self._range_info(pre)
        post_range = self._range_info(post)
        return {
            "alpha_by_arm": np.asarray(alpha, dtype=np.float64).reshape(-1).tolist(),
            "zbar_pre": pre.tolist(), "zbar_post": post.tolist(),
            "zbar_outside_pre": pre_range["zbar_outside_pre"],
            "zbar_outside_pre_by_arm": pre_range["zbar_outside_by_arm"],
            "zbar_outside_post": post_range["zbar_outside_pre"],
            "zbar_outside_post_by_arm": post_range["zbar_outside_by_arm"],
            "normalization_roundtrip_max_abs": float(roundtrip_max),
        }

    def project_raw(self, raw_goal, stats):
        mu = np.asarray(stats["mu_z"], dtype=np.float64)
        sigma = np.asarray(stats["sigma_z"], dtype=np.float64)
        raw = np.asarray(raw_goal, dtype=np.float64)
        pre = (raw - mu) / sigma
        projected, alpha = self.project_raw_values(raw)
        post = (projected - mu) / sigma
        info = self._record(pre, post, alpha, 0.0)
        return post.astype(np.float32), info

    def project_normalized(self, zbar, stats):
        mu = np.asarray(stats["mu_z"], dtype=np.float64)
        sigma = np.asarray(stats["sigma_z"], dtype=np.float64)
        pre = np.asarray(zbar, dtype=np.float64)
        raw = pre * sigma + mu
        roundtrip = (raw - mu) / sigma
        projected, alpha = self.project_raw_values(raw)
        post = (projected - mu) / sigma
        info = self._record(pre, post, alpha, float(np.max(np.abs(roundtrip-pre))))
        return post.astype(np.float32), info


def _pair_rows(offsets):
    return np.concatenate([np.arange(int(lo), max(int(lo), int(hi)-5), dtype=np.int64)
                           for lo, hi in zip(offsets[:-1], offsets[1:])])


def _norm_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return [float(v) for v in np.percentile(values, [50, 90, 99])]


def _training_goals(task: str, directory: Path):
    if task == "transport_mh300":
        import v21gf_transport as transport
        import v21gf_transport_data as data
        from v21gf_task import TRANSPORT as TASK, goal
        transport.OUT = TRANSPORT
        transport.SOURCE = TRANSPORT_H5
        data.OUT = TRANSPORT
        data.SOURCE = TRANSPORT_H5
        graph = TRANSPORT / "graph"
        offsets = np.load(graph / "offsets.npy", mmap_mode="r", allow_pickle=False)
        val_demo = np.load(graph / "val_demo.npy", mmap_mode="r", allow_pickle=False)
        phase = np.load(graph / "phase.npy", mmap_mode="r", allow_pickle=False)
        observations = np.load(graph / "observations.npy", mmap_mode="r", allow_pickle=False)
        rows = _pair_rows(offsets)
        demos = np.searchsorted(offsets, rows, side="right") - 1
        train_rows = rows[~np.asarray(val_demo[demos], dtype=bool)]
        constants = read_json(TRANSPORT / "constants.json")
        arms = 2

        def batch_goal(batch):
            return goal(TASK, observations[batch], observations[batch+5], phase[batch],
                        reference_distance=0.10)[0]

    elif task == "can_wb20":
        import v21gf_data as data
        from v21gf_phase import phase_sequence
        data.OUT = CAN4
        data.ROWS = 33203
        data.TASK = "can"
        graph = CAN4 / "graph"
        offsets = np.load(graph / "offsets.npy", mmap_mode="r", allow_pickle=False)
        val_demo = np.load(graph / "val_demo.npy", mmap_mode="r", allow_pickle=False)
        observations = np.load(graph / "states.npy", mmap_mode="r", allow_pickle=False)
        actions = np.load(graph / "actions.npy", mmap_mode="r", allow_pickle=False)
        rows = _pair_rows(offsets)
        demos = np.searchsorted(offsets, rows, side="right") - 1
        train_rows = rows[~np.asarray(val_demo[demos], dtype=bool)]
        phase = np.zeros(len(observations), dtype=np.bool_)
        for lo, hi in zip(offsets[:-1], offsets[1:]):
            phase[int(lo):int(hi)] = phase_sequence(
                np.asarray(actions[int(lo):int(hi), 6], dtype=np.float64))
        constants = read_json(CAN4 / "constants.json")
        arms = 1

        def batch_goal(batch):
            return data.goal(observations[batch], observations[batch+5],
                             phase_closed=phase[batch])
    else:
        raise ValueError(task)

    goal_path = directory / f"{task}_train_z_raw.npy"
    goals = np.lib.format.open_memmap(goal_path, mode="w+", dtype="float64",
                                     shape=(len(train_rows), arms * 8))
    for begin in range(0, len(train_rows), 4096):
        batch = train_rows[begin:begin+4096]
        goals[begin:begin+len(batch)] = batch_goal(batch)
    goals.flush()
    mu, sigma = np.asarray(constants["mu_z"], dtype=np.float64), np.asarray(constants["sigma_z"], dtype=np.float64)
    zbar = (goals - mu) / sigma
    low, high = np.percentile(zbar, [0.5, 99.5], axis=0)
    cap_p, cap_omega, distribution = [], [], []
    norms = []
    for arm in range(arms):
        base = arm * 8
        p = np.linalg.norm(goals[:, base:base+3], axis=1)
        omega = np.linalg.norm(goals[:, base+3:base+6], axis=1)
        norms.append((p, omega))
        cap_p.append(float(np.percentile(p, 99)))
        cap_omega.append(float(np.percentile(omega, 99)))
        distribution.append({"arm": arm, "delta_p_p50_p90_p99": _norm_summary(p),
                             "omega_p50_p90_p99": _norm_summary(omega)})
    return {
        "task": task, "source_graph": str(graph), "source_constants": str(
            TRANSPORT / "constants.json" if task == "transport_mh300" else CAN4 / "constants.json"),
        "train_demos": int(np.count_nonzero(~np.asarray(val_demo, dtype=bool))),
        "validation_demos": int(np.count_nonzero(np.asarray(val_demo, dtype=bool))),
        "all_same_demo_pairs": int(len(rows)), "training_pairs": int(len(train_rows)),
        "raw_goal_path": str(goal_path), "raw_goal_sha256": sha(goal_path),
        "mu_z": mu.tolist(), "sigma_z": sigma.tolist(), "cap_delta_p": cap_p,
        "cap_omega": cap_omega, "norm_distribution": distribution,
        "zbar_p0_5_p99_5": {"low": low.tolist(), "high": high.tolist()},
        "arms": arms,
    }


def projection_fit() -> dict:
    directory = OUT / "projection"
    directory.mkdir(parents=True, exist_ok=True)
    fitted = {}
    for task in ("transport_mh300", "can_wb20"):
        fitted[task] = _training_goals(task, directory)
    write_json(directory / "fit.json", fitted)
    return fitted


def _projection_from_fit(fit, task):
    row = fit[task]
    bounds = row["zbar_p0_5_p99_5"]
    return GoalProjection(row["arms"], row["cap_delta_p"], row["cap_omega"],
                          bounds["low"], bounds["high"])


def projection_checks(fit) -> dict:
    rng = np.random.default_rng(0)
    result = {}
    for task in ("transport_mh300", "can_wb20"):
        row = fit[task]
        raw = np.load(row["raw_goal_path"], mmap_mode="r", allow_pickle=False)
        projection = _projection_from_fit(fit, task)
        ids = np.sort(rng.choice(len(raw), size=1000, replace=False))
        sample = np.asarray(raw[ids], dtype=np.float64)
        _, alpha_train = projection.project_raw_values(sample)
        random_scaled = sample.copy()
        arms = row["arms"]
        for arm in range(arms):
            base = arm * 8
            random_scaled[:, base:base+6] *= 10.0
        projected, alpha = projection.project_raw_values(random_scaled)
        checks = []
        roundtrip_by_arm = []
        mu, sigma = np.asarray(row["mu_z"]), np.asarray(row["sigma_z"])
        zbar = (sample-mu)/sigma
        rt, rt_info = projection.project_normalized(zbar, {"mu_z": mu, "sigma_z": sigma})
        alpha_normalized = np.asarray(rt_info["alpha_by_arm"], dtype=np.float64).reshape(1000, arms)
        for arm in range(arms):
            base = arm * 8
            pos_norm = np.linalg.norm(projected[:, base:base+3], axis=1)
            omega_norm = np.linalg.norm(projected[:, base+3:base+6], axis=1)
            before6 = random_scaled[:, base:base+6]
            after6 = projected[:, base:base+6]
            denom = np.linalg.norm(before6, axis=1) * np.linalg.norm(after6, axis=1)
            cos = np.divide(np.sum(before6*after6, axis=1), denom,
                            out=np.ones(len(before6)), where=denom > 0)
            grip_diff = float(np.max(np.abs(projected[:, base+6:base+8] - random_scaled[:, base+6:base+8])))
            checks.append({
                "alpha_lt_1_train_pair_fraction": float(np.mean(alpha_train[:, arm] < 1.0)),
                "alpha_lt_1_random_scaled_fraction": float(np.mean(alpha[:, arm] < 1.0)),
                "alpha_random_scaled_p10_p50": [float(v) for v in np.percentile(alpha[:, arm], [10, 50])],
                "projected_delta_p_max": float(pos_norm.max()),
                "cap_delta_p": float(row["cap_delta_p"][arm]),
                "projected_omega_max": float(omega_norm.max()),
                "cap_omega": float(row["cap_omega"][arm]),
                "direction_cosine_min": float(cos.min()),
                "gripper_max_abs_change": grip_diff,
                "flow_alpha1_roundtrip_max_abs": float(np.max(np.abs(
                    rt[alpha_normalized[:, arm] == 1.0, base:base+8] -
                    zbar[alpha_normalized[:, arm] == 1.0, base:base+8])))
                    if np.any(alpha_normalized[:, arm] == 1.0) else 0.0,
            })
            item = checks[-1]
            if (item["projected_delta_p_max"] > item["cap_delta_p"] * (1.0 + 1e-9)
                    or item["projected_omega_max"] > item["cap_omega"] * (1.0 + 1e-9)
                    or item["direction_cosine_min"] < 1.0 - 1e-9
                    or item["gripper_max_abs_change"] != 0.0
                    or item["flow_alpha1_roundtrip_max_abs"] > 1e-6):
                raise RuntimeError(f"Projection audit failed: {task} arm {arm}: {item}")
        result[task] = {"sample_seed": 0, "sample_pairs": 1000,
                        "arms": checks, "passed": True}
    write_json(OUT / "gates/projection.json", result)
    return result


def setup_transport():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_learning as learning
    transport.OUT, transport.SOURCE = TRANSPORT, TRANSPORT_H5
    data.OUT, data.SOURCE = TRANSPORT, TRANSPORT_H5
    learning.OUT, learning.SOURCE = TRANSPORT, TRANSPORT_H5
    return transport, data, learning


def replay_saved_queries() -> dict:
    from v21gf_candidates import planner_decide, query_candidates
    transport, data, _ = setup_transport()
    stats = json.loads((TRANSPORT / "constants.json").read_text())
    table = transport.table_for(0)
    episodes = sorted(jsonl(TRANSPORT_REF_P), key=lambda row: int(row["seed"]))
    decisions = [decision for episode in episodes for decision in episode["decisions"]]
    selected = decisions[:200]
    idx16_mismatches = mode_mismatches = target_mismatches = 0
    details = []
    for saved in selected:
        query = query_candidates(np.asarray(saved["query"], dtype=np.float32), table,
                                 float(stats["tau_T"]), table.kappa).row(0)
        mode, target = planner_decide(query, table)
        # Saved rollout logs store source row IDs, while query.idx16 contains
        # positions inside the candidate table.
        idx16_diff = int(not np.array_equal(
            table.cand_index[query.idx16], np.asarray(saved["idx16"], dtype=np.int64)))
        mode_diff = int(mode != saved["mode"])
        target_diff = int(int(target) != int(saved["target"]))
        idx16_mismatches += idx16_diff
        mode_mismatches += mode_diff
        target_mismatches += target_diff
        details.append({"idx16_mismatch": idx16_diff, "mode_mismatch": mode_diff,
                        "target_mismatch": target_diff})
    result = {"source": str(TRANSPORT_REF_P), "saved_decisions_checked": len(selected),
              "idx16_mismatches": idx16_mismatches, "mode_mismatches": mode_mismatches,
              "target_mismatches": target_mismatches, "mismatch_details": details,
              "zbar_compared": False,
              "passed": len(selected) == 200 and idx16_mismatches == 0
              and mode_mismatches == 0 and target_mismatches == 0}
    write_json(OUT / "gates/saved_query_check.json", result)
    return result


def rollout(task: str) -> dict:
    fit = read_json(OUT / "projection/fit.json")
    projection = _projection_from_fit(fit, task)
    workers = int(os.environ["V21GF_WORKERS"])
    if task == "transport_mh300":
        transport, data, _ = setup_transport()
        transport.WORKERS = workers
        import v21gf_transport_online as online
        online.WORKERS = workers
        mode, step = ("planner", None) if os.environ["V21GF_STAGE"] == "q1" else ("flow", 100000)
        name = "Q1_P_projection" if mode == "planner" else "Q2_flow_100000_projection"
        dest = TRANSPORT_OUT / name
        result = online.eval_policy(0, mode, step, goal_projection=projection, output_dir=dest)
        result["output"] = str(dest)
    else:
        import v21gf_can4_wb20 as can4
        runtime = can4.setup_runtime()
        runtime[2].WORKERS = workers
        dest = CAN_OUT / "Q3_P_projection"
        result = runtime[2].evaluate(0, "planner", None, dest, goal_projection=projection)
        result["output"] = str(dest)
    if int(result.get("episodes", 0)) != 50:
        raise RuntimeError(f"Expected 50 episodes, result={result}")
    write_json(Path(result["output"]) / "projection_summary.json", result)
    return result


def _rate(n, d):
    return float(n/d) if d else None


def _q(values, percentiles=(10, 50)):
    values = np.asarray(values, dtype=np.float64)
    return [float(x) for x in np.percentile(values, percentiles)] if len(values) else [None] * len(percentiles)


def _decision_summary(decisions, arms):
    if not decisions:
        return {"decisions": 0}
    alphas = np.asarray([d["alpha_by_arm"] for d in decisions], dtype=np.float64)
    saturation = np.asarray([d["g_theta_saturation_by_arm"] for d in decisions], dtype=np.float64)
    pre_all = [bool(d["zbar_outside_pre"]) for d in decisions]
    post_all = [bool(d["zbar_outside_post"]) for d in decisions]
    pre_arm = np.asarray([d["zbar_outside_pre_by_arm"] for d in decisions], dtype=bool)
    post_arm = np.asarray([d["zbar_outside_post_by_arm"] for d in decisions], dtype=bool)
    result = {"decisions": len(decisions),
              "alpha_lt_1_fraction_by_arm": [float(np.mean(alphas[:, i] < 1.0)) for i in range(arms)],
              "alpha_p10_p50_by_arm": [_q(alphas[:, i]) for i in range(arms)],
              "zbar_outside_pre_fraction": float(np.mean(pre_all)),
              "zbar_outside_post_fraction": float(np.mean(post_all)),
              "zbar_outside_pre_fraction_by_arm": np.mean(pre_arm, axis=0).tolist(),
              "zbar_outside_post_fraction_by_arm": np.mean(post_arm, axis=0).tolist(),
              "g_theta_saturation_fraction_by_arm": np.mean(saturation, axis=0).tolist()}
    modes = [d.get("mode") for d in decisions if d.get("mode") is not None]
    result["planner_mode_counts"] = {str(value): modes.count(value) for value in sorted(set(modes))}
    return result


def collect_decision_tables() -> dict:
    result = {}
    for label, path, arms, transport in (
        ("Q1", TRANSPORT_OUT / "Q1_P_projection/episodes.jsonl", 2, True),
        ("Q2", TRANSPORT_OUT / "Q2_flow_100000_projection/episodes.jsonl", 2, True),
        ("Q3", CAN_OUT / "Q3_P_projection/episodes.jsonl", 1, False),
    ):
        episodes = jsonl(path)
        groups = {
            "all": [(ep, d) for ep in episodes for d in ep["decisions"]],
            "success": [(ep, d) for ep in episodes if ep["success"] for d in ep["decisions"]],
            "failure": [(ep, d) for ep in episodes if not ep["success"] for d in ep["decisions"]],
        }
        rows = {name: _decision_summary([d for _, d in items], arms) for name, items in groups.items()}
        if transport:
            for lo, hi, title in ((0, 200, "frame_0_199"), (200, 400, "frame_200_399"),
                                  (400, 600, "frame_400_599"), (600, 10**9, "frame_600_plus")):
                items = [(ep, d) for ep, d in groups["all"] if lo <= int(d["frame"]) < hi]
                rows[title] = _decision_summary([d for _, d in items], arms)
                for category in ("success", "failure"):
                    items = [(ep, d) for ep, d in groups[category] if lo <= int(d["frame"]) < hi]
                    rows[f"{title}_{category}"] = _decision_summary([d for _, d in items], arms)
        result[label] = rows
    return result


def rollout_summary(label: str, path: Path):
    episodes = jsonl(path / "episodes.jsonl")
    lengths = [int(ep["length"]) for ep in episodes if ep["success"]]
    return {"episodes": len(episodes), "successes": len(lengths),
            "success_rate": _rate(len(lengths), len(episodes)),
            "success_length_p50": float(np.median(lengths)) if lengths else None,
            "label": label}


def progress_tables() -> dict:
    phases = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    result = {}
    for label, folder in (("Q1", TRANSPORT_OUT / "Q1_P_projection"),
                          ("Q2", TRANSPORT_OUT / "Q2_flow_100000_projection")):
        episodes = jsonl(folder / "episodes.jsonl")
        table = {}
        for outcome, select in (("success", [e for e in episodes if e["success"]]),
                                ("failure", [e for e in episodes if not e["success"]])):
            table[outcome] = {"episodes": len(select), "reach_fraction": [
                _rate(sum(e["progress_first_frame"][i] is not None for e in select), len(select))
                for i in range(len(phases))]}
        result[label] = {"phase_names": list(phases), "outcomes": table}
    return result


def _markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"]*len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def _journal_sleep(started_local):
    try:
        proc = subprocess.run(["journalctl", "--since", started_local, "--no-pager", "-o", "short-iso"],
                              text=True, capture_output=True, check=False)
        lines = proc.stdout.splitlines()
        selected = [line for line in lines if any(token in line.lower() for token in
                    ("systemd-sleep", "suspend", "hibernate", "sleep.target", "suspending system"))]
        return {"journalctl_exit_code": proc.returncode, "matched_lines": selected,
                "matched_line_count": len(selected), "stderr": proc.stderr.strip()}
    except Exception as exc:
        return {"journalctl_error": f"{type(exc).__name__}: {exc}", "matched_lines": [],
                "matched_line_count": None}


def render_report() -> dict:
    fit = read_json(OUT / "projection/fit.json")
    checks = read_json(OUT / "gates/projection.json")
    none_check = read_json(OUT / "gates/saved_query_check.json")
    gate = read_json(OUT / "gates/input.json")
    source_start = read_json(OUT / "logs/source_hashes_start.json")
    source_report = source_snapshot()
    write_json(OUT / "logs/source_hashes_report.json", source_report)
    start_hashes = {path: item["sha256"] for path, item in source_start["files"].items()}
    report_hashes = {path: item["sha256"] for path, item in source_report["files"].items()}
    source_hash_diffs = {path: {"start": start_hashes.get(path), "report": report_hashes.get(path)}
                         for path in sorted(set(start_hashes) | set(report_hashes))
                         if start_hashes.get(path) != report_hashes.get(path)}
    q_results = {
        "Q1": rollout_summary("Transport P + 투영", TRANSPORT_OUT / "Q1_P_projection"),
        "Q2": rollout_summary("Transport flow 100k + 투영", TRANSPORT_OUT / "Q2_flow_100000_projection"),
        "Q3": rollout_summary("Can WB20 P + 투영", CAN_OUT / "Q3_P_projection"),
    }
    decision_tables = collect_decision_tables()
    progress = progress_tables()
    resources = []
    for path in sorted((OUT / "logs").glob("*.resources.json")):
        resources.append((path.stem.removesuffix(".resources"), read_json(path)))
    failed_attempts = []
    attempt_resources = list((OUT / "logs").glob("*.attempt.*/resources.json"))
    attempt_resources += list((OUT / "logs").glob("*.attempt.*/*.resources.json"))
    for path in sorted(attempt_resources):
        metrics = read_json(path)
        if int(metrics.get("exit_code", 0)) != 0:
            failed_attempts.append((path.parent.name, metrics))
    smi_rows = []
    for stage in ("q1", "q2", "q3"):
        smi_path = OUT / "logs" / f"{stage}.nvidia-smi.txt"
        if smi_path.is_file():
            smi_text = smi_path.read_text(errors="replace")
            first = next((line.strip() for line in smi_text.splitlines() if "NVIDIA-SMI" in line), "recorded")
            smi_rows.append((stage, first, str(smi_path)))
        else:
            smi_rows.append((stage, "not recorded", ""))
    run_start = gate["started_local"]
    sleep_record = _journal_sleep(run_start)
    write_json(OUT / "logs/sleep_inhibit.json", {
        "scope_command": "systemd-inhibit --what=sleep:idle --who=graphcritic --why=v2.1gf-trq --mode=block",
        "stage_scopes_inhibited": [name for name, _ in resources],
        "actual_suspend_journal_search": sleep_record,
    })
    sleep_record = read_json(OUT / "logs/sleep_inhibit.json")

    lines = ["# Graph Critic v2.1gf-trq — 목표 이동량 투영 실행 결과", "",
             "## 1. 동기화·입력·nvidia-smi·절전 기록", "",
             f"- branch `{gate['repo_state']['branch']}`, HEAD `{gate['repo_state']['head']}`, fd3deea ancestor `{gate['repo_state']['fd3deea_is_ancestor']}`.",
             f"- 입력 게이트 passed `{gate['passed']}`; missing `{len(gate['missing'])}`; mismatch `{len(gate['mismatches'])}`.",
             _markdown_table(["stage", "nvidia-smi", "record"], smi_rows),
             f"- 절전 억제 `{sleep_record['scope_command']}`; 실제 suspend 검색 줄 수 `{sleep_record['actual_suspend_journal_search'].get('matched_line_count')}`.", "",
             _markdown_table(["입력 경로", "SHA256", "mtime KST", "재실행 기간 여부(기록만)"],
                             [(path, item["sha256"], item["mtime_local"],
                               gate["transport_mtimes_record_only"].get(path, {}).get("within_rerun_window_record_only"))
                              for path, item in sorted(gate["source_snapshot_start"]["files"].items())]), "",
             "## 2. 학습 쌍 상한·투영 확인", ""]
    cap_rows = []
    for task in ("transport_mh300", "can_wb20"):
        for arm, stats in enumerate(fit[task]["norm_distribution"]):
            cap_rows.append((task, arm, fit[task]["cap_delta_p"][arm], fit[task]["cap_omega"][arm],
                             stats["delta_p_p50_p90_p99"], stats["omega_p50_p90_p99"],
                             fit[task]["training_pairs"]))
    lines.extend([_markdown_table(["task", "arm", "c_p", "c_ω", "‖Δp‖ p50/p90/p99", "‖ω‖ p50/p90/p99", "train pairs"], cap_rows), ""])
    audit_rows = []
    for task, row in checks.items():
        for arm, item in enumerate(row["arms"]):
            audit_rows.append((task, arm, item["alpha_lt_1_train_pair_fraction"],
                               item["alpha_lt_1_random_scaled_fraction"], item["projected_delta_p_max"],
                               item["cap_delta_p"], item["projected_omega_max"], item["cap_omega"],
                               item["direction_cosine_min"], item["gripper_max_abs_change"],
                               item["flow_alpha1_roundtrip_max_abs"]))
    lines.extend([_markdown_table(["task", "arm", "train α<1 frac", "×10 α<1 frac", "projected ‖Δp‖ max", "c_p", "projected ‖ω‖ max", "c_ω", "cos min", "gripper Δ max", "α=1 roundtrip max"], audit_rows), "",
                  f"- P query 재계산: 결정 `{none_check['saved_decisions_checked']}`, idx16 불일치 `{none_check['idx16_mismatches']}`, mode 불일치 `{none_check['mode_mismatches']}`, target 불일치 `{none_check['target_mismatches']}`, z̄ 비교 `{none_check['zbar_compared']}`.", "",
                  "## 3. 결과", "",
                  _markdown_table(["평가", "설정", "episodes", "successes", "success rate", "success length p50"],
                                  [(key, q_results[key]["label"], q_results[key]["episodes"], q_results[key]["successes"],
                                    q_results[key]["success_rate"], q_results[key]["success_length_p50"]) for key in ("Q1", "Q2", "Q3")] +
                                   [("참조", "Transport P v2.1gf-tr2 round 0", 50, 14, 0.28, 326),
                                    ("참조", "Transport flow 100k v2.1gf-tr2 round 0", 50, 6, 0.12, 396),
                                    ("참조", "Transport P v2.1gf-trd R3", 50, 11, 0.22, 363),
                                    ("참조", "Transport flow 100k v2.1gf-trd R4", 50, 10, 0.20, 455.5),
                                    ("참조", "Transport BC", 250, 109, 0.436, 594.9),
                                    ("참조", "Transport GSR", 250, 105, 0.42, 463.2),
                                    ("참조", "Can WB20 v2.1gf-can4 round 0 P", 50, 47, 0.94, 104)]), "",
                  "## 4. 결정별 표", "",
                  _markdown_table(["eval", "group", "decisions", "α<1 by arm", "α p10/p50 by arm", "z̄ outside pre all/by arm", "z̄ outside post all/by arm", "gθ saturation by arm", "P modes"],
                                  [(label, group, values.get("decisions", 0), values.get("alpha_lt_1_fraction_by_arm"),
                                    values.get("alpha_p10_p50_by_arm"),
                                    [values.get("zbar_outside_pre_fraction"), values.get("zbar_outside_pre_fraction_by_arm")],
                                    [values.get("zbar_outside_post_fraction"), values.get("zbar_outside_post_fraction_by_arm")],
                                    values.get("g_theta_saturation_fraction_by_arm"), values.get("planner_mode_counts", {}))
                                   for label, table in decision_tables.items() for group, values in table.items()]), "",
                  "## 5. Transport 진행 단계", "",
                  _markdown_table(["eval", "outcome", "episodes", "phase", "reach fraction"],
                                  [(label, outcome, vals["episodes"], name, rate)
                                   for label, item in progress.items()
                                   for outcome, vals in item["outcomes"].items()
                                   for name, rate in zip(item["phase_names"], vals["reach_fraction"])] +
                                  [(label, outcome, episodes, phase, value) for label, outcome, episodes, values in (
                                      ("tr2 P 0", "failure", 36, [0.97222222, 0.22222222, 0.0, 0.77777778]),
                                      ("tr2 P 0", "success", 14, [1.0, 0.57142857, 0.92857143, 1.0]),
                                      ("tr2 flow 0/100k", "failure", 44, [1.0, 0.29545455, 0.022727273, 0.70454545]),
                                      ("tr2 flow 0/100k", "success", 6, [1.0, 0.83333333, 1.0, 1.0]))
                                   for phase, value in zip(("lid moved", "payload near robot1", "payload in bin", "trash in bin"), values)]), "",
                  "## 6-0. 보호 입력 해시 시작·보고 직전", "",
                  f"- 시작 파일 수 `{len(start_hashes)}`; 보고 직전 파일 수 `{len(report_hashes)}`; SHA256 불일치 `{len(source_hash_diffs)}`.",
                  _markdown_table(["input", "start SHA256", "report SHA256", "same"],
                                  [(path, start_hashes.get(path), report_hashes.get(path), start_hashes.get(path) == report_hashes.get(path))
                                   for path in sorted(set(start_hashes) | set(report_hashes))]), "",
                  "## 6. 단계 자원", "",
                  _markdown_table(["stage", "MemoryMax B", "W", "wall s", "throughput", "PSS max B", "RSS max B", "exit", "GPU"],
                                  [(name, m.get("memory_max_bytes"), m.get("workers"), m.get("wall_seconds"),
                                    f"{m.get('throughput_per_second')} {m.get('throughput_unit') or ''}",
                                    m.get("pss_bytes"), m.get("rss_bytes_record_only"), m.get("exit_code"), m.get("gpu"))
                                   for name, m in resources]), ""])
    if failed_attempts:
        lines.extend(["### 실패한 시도", "", _markdown_table(["stage attempt", "reason", "MemoryMax B", "W", "wall s", "PSS B", "RSS B", "exit", "GPU"],
                       [(name, m.get("failure_reason"), m.get("memory_max_bytes"), m.get("workers"), m.get("wall_seconds"),
                         m.get("pss_bytes"), m.get("rss_bytes_record_only"), m.get("exit_code"), m.get("gpu"))
                        for name, m in failed_attempts]), ""])
    lines.extend(["## 7. 커밋 목록·push 명령", "",
                  "- QC: 변경 없음", "- FQL: 변경 없음", "- DQC: 변경 없음", ""])
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline", "origin/quasi_develop..HEAD"],
                                      text=True).splitlines()
    lines.extend([f"- `{line}`" for line in commits] if commits else ["- 변경 없음"])
    lines.extend(["", "```bash",
                  "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
                  "```", ""])
    path = ROOT / "docs/reports/v2.1gf_trq_goal_projection.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    result = {"report": str(path), "rollouts": q_results, "decision_tables": decision_tables,
              "progress": progress, "resource_stages": len(resources),
              "failed_attempts": len(failed_attempts), "sleep_record": sleep_record}
    return result


def run_stage(stage: str):
    if stage == "input_gate":
        return input_gate()
    if stage == "projection":
        fit = projection_fit()
        checks = projection_checks(fit)
        return {"fit": fit, "projection_checks": checks}
    if stage == "check_none":
        return replay_saved_queries()
    if stage in ("q1", "q2"):
        return rollout("transport_mh300")
    if stage == "q3":
        return rollout("can_wb20")
    if stage == "report":
        return render_report()
    raise ValueError(f"unknown stage {stage}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: v21gf_goal_projection.py STAGE")
    stage = sys.argv[1]
    started = time.perf_counter()
    result = run_stage(stage)
    result["stage"] = stage
    result["python_seconds"] = time.perf_counter() - started
    write_json(OUT / "logs" / f"{stage}.result.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
