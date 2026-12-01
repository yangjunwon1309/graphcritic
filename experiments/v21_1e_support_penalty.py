#!/usr/bin/env python3
"""Fixed support-distance penalty evaluation for v2.1.1e Square checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/v21e/support_penalty"
REV1_GATES = OUT / "gates_rev1.json"
REV1_CALIB = OUT / "calib_rev1.json"
REV1_REPORT = OUT / "revision1_report.json"
REV1_SUMMARY = OUT / "summary_rev1.json"
REV2_GATES = OUT / "gates_rev2.json"
REV2_SUMMARY = OUT / "summary_rev2.json"
DIAG = ROOT / "outputs/robomimic/v21e/selection_ood_diag"
META_PATH = DIAG / "subset_memmap/square/metadata.json"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
NS = (4, 32)
REV2_NS = (4, 8, 32)
EXPECTED_SUBSET = "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515"
EXPECTED_CRITIC = "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3"
ROOT_ANCESTOR = "ea60e30"
DQC_ANCESTORS = ("978f34a", "6eb751e")
QC_ANCESTOR = "d2d6234"
FQL_HEAD = "e8cd16eb490332924dfa2492097219f181765933"

sys.path.insert(0, str(ROOT / "third_party/dqc"))
sys.path.insert(1, str(ROOT / "third_party/qc"))
sys.path.insert(2, str(ROOT / "third_party/fql"))
sys.path.insert(3, str(ROOT / "experiments"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value, *, replace: bool = False) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"refusing to overwrite v2.1.1e output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _ancestor(repo: Path, commit: str) -> bool:
    return subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"],
        check=False,
    ).returncode == 0


def _gpu_processes() -> dict:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True, capture_output=True, check=False,
    )
    return {"exit_code": int(result.returncode),
            "rows": [line.strip() for line in result.stdout.splitlines() if line.strip()],
            "stderr": result.stderr.strip()}


def _all_square_records() -> list[dict]:
    rows = []
    base = ROOT / "outputs/robomimic/v21e"
    for n in (4, 8, 32):
        rows.append({"source": "gc_select", "phase": "final", "step": 150_000,
                     "n": n, "seed_start": 1000, "seed_end": 1049})
    for step in (50_000, 100_000):
        for n in (4, 8):
            rows.append({"source": "small_n", "phase": "final", "step": step,
                         "n": n, "seed_start": 1000, "seed_end": 1049})
    for step in (50_000, 100_000):
        rows.append({"source": "gc_select", "phase": "screen", "step": step,
                     "n": 32, "seed_start": 0, "seed_end": 49})
    for row in rows:
        step = int(row["step"])
        n = int(row["n"])
        stem = f"actor_{step:06d}_n{n}"
        if row["source"] == "small_n":
            directory = base / "small_n/evaluations/square"
        else:
            directory = base / f"gc_select/evaluations/square/{row['phase']}"
        row.update({
            "id": f"square_{row['phase']}_{step}_n{n}",
            "json_path": str(directory / f"{stem}.json"),
            "npz_path": str(directory / f"{stem}.npz"),
            "replay_npz_path": str(DIAG / f"replays/square/square_{row['phase']}_{step}_n{n}.npz"),
            "replay_json_path": str(DIAG / f"replays/square/square_{row['phase']}_{step}_n{n}.json"),
        })
    return rows


def _validate_record(row: dict) -> dict:
    jp = Path(row["json_path"])
    npz = Path(row["npz_path"])
    replay_npz = Path(row["replay_npz_path"])
    replay_json = Path(row["replay_json_path"])
    checks = {"json_exists": jp.is_file(), "npz_exists": npz.is_file(),
              "replay_npz_exists": replay_npz.is_file(), "replay_json_exists": replay_json.is_file()}
    details = {}
    if all(checks.values()):
        meta = json.loads(jp.read_text())
        replay_meta = json.loads(replay_json.read_text())
        checks.update({
            "task": meta.get("task") == "square",
            "checkpoint_step": int(meta.get("checkpoint_step", -1)) == int(row["step"]),
            "n": int(meta.get("n", -1)) == int(row["n"]),
            "episodes": int(meta.get("episodes", -1)) == 50,
            "critic_step": int(meta.get("critic_checkpoint_step", -1)) == 300_000,
            "critic_hash": meta.get("critic_sha256") == EXPECTED_CRITIC,
            "seeds": meta.get("reset_seeds") == [row["seed_start"], row["seed_end"]],
            "replay_match": bool(replay_meta.get("all_episodes_match")),
        })
        with np.load(npz, allow_pickle=False) as data:
            scores = np.asarray(data["candidate_scores"])
            actions = np.asarray(data["candidate_actions"])
            selected = np.asarray(data["selected_index"])
            episodes = np.asarray(data["episode_index"])
            required = {"episode_success", "episode_length", "episode_step"}.issubset(data.files)
            checks["array_shapes"] = (
                scores.ndim == 2 and scores.shape[1] == int(row["n"])
                and actions.shape == (*scores.shape, 35) and selected.shape == (scores.shape[0],)
                and episodes.shape == (scores.shape[0],) and required
            )
            details["decisions"] = int(scores.shape[0])
            details["candidate_shape"] = list(actions.shape)
        with np.load(replay_npz, allow_pickle=False) as replay:
            checks["replay_observations"] = replay["decision_observations"].shape == (details["decisions"], 23)
    return {**row, "checks": checks, **details, "passed": bool(checks and all(checks.values()))}


def run_gate(output_path: Path | None = None) -> dict:
    output_path = output_path or (OUT / "gates.json")
    repos = {
        "root": (ROOT, "quasi_develop"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    repo_rows = {}
    for name, (repo, branch) in repos.items():
        actual_branch = _git(repo, "branch", "--show-current")
        head = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
        branch_ok = actual_branch == branch
        repo_rows[name] = {"path": str(repo), "branch": actual_branch, "head": head,
                           "expected_branch": branch or "detached", "dirty": dirty,
                           "branch_ok": branch_ok, "clean": not dirty}
    pointers = {}
    for path, name in (("third_party/qc", "qc"), ("third_party/fql", "fql"),
                       ("third_party/dqc", "dqc")):
        pointer = _git(ROOT, "rev-parse", f"HEAD:{path}")
        pointers[path] = {"root_pointer": pointer, "worktree_head": repo_rows[name]["head"],
                          "matches": pointer == repo_rows[name]["head"]}
    ancestry = {
        "root_contains_ea60e30": _ancestor(ROOT, ROOT_ANCESTOR),
        "dqc_contains_978f34a": _ancestor(ROOT / "third_party/dqc", DQC_ANCESTORS[0]),
        "dqc_contains_6eb751e": _ancestor(ROOT / "third_party/dqc", DQC_ANCESTORS[1]),
        "qc_contains_d2d6234": _ancestor(ROOT / "third_party/qc", QC_ANCESTOR),
        "fql_exact": repo_rows["fql"]["head"] == FQL_HEAD,
    }
    gpu = _gpu_processes()
    subset_path = ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"
    subset_hash = _sha256(subset_path) if subset_path.is_file() else None
    run_dir = ROOT / "outputs/robomimic/square_mh/v21e/runs/GRAPH/seed0/dqc/v21e-square-graph-s0/sd00020261201_024542"
    checkpoints = {str(step): (run_dir / f"params_{step}.pkl").is_file() for step in STEPS}
    meta_path = ROOT / "outputs/robomimic/v21e/report_metrics.json"
    final_path = ROOT / "outputs/robomimic/v21e/final/square.json"
    small_path = ROOT / "outputs/robomimic/v21e/small_n/eval_square.json"
    gc_path = ROOT / "outputs/robomimic/v21e/gc_select/final_square.json"
    d1d_required = [DIAG / "gates.json", DIAG / "summary.json", DIAG / "metrics_square.json",
                   META_PATH, DIAG / "replays/square"]
    memmap_meta = json.loads(META_PATH.read_text()) if META_PATH.is_file() else {}
    memmap_files = {key: Path(memmap_meta.get("files", {}).get(key, ""))
                    for key in ("observations", "actions", "action_chunks")}
    d1d = {
        "required_paths": {str(path): path.exists() for path in d1d_required},
        "metadata_source_sha256": memmap_meta.get("source_sha256"),
        "metadata_rows": memmap_meta.get("rows"),
        "metadata_files": {key: {"path": str(path), "exists": path.is_file()}
                           for key, path in memmap_files.items()},
        "metrics_eval_count": None,
    }
    if (DIAG / "metrics_square.json").is_file():
        metrics_json = json.loads((DIAG / "metrics_square.json").read_text())
        d1d["metrics_eval_count"] = len(metrics_json.get("evaluations", []))
    records = [_validate_record(row) for row in _all_square_records()]
    required_sources = all(path.is_file() for path in (meta_path, final_path, small_path, gc_path))
    task_inputs_pass = (
        subset_hash == EXPECTED_SUBSET and all(checkpoints.values()) and required_sources
        and all(d1d["required_paths"].values())
        and d1d["metadata_source_sha256"] == EXPECTED_SUBSET
        and all(item["exists"] for item in d1d["metadata_files"].values())
        and d1d["metrics_eval_count"] == 9 and len(records) == 9
        and all(row["passed"] for row in records)
    )
    passed = (
        all(row["clean"] and row["branch_ok"] for row in repo_rows.values())
        and all(row["matches"] for row in pointers.values()) and all(ancestry.values())
        and gpu["exit_code"] == 0 and not gpu["rows"] and task_inputs_pass
    )
    result = {
        "stage": "v2.1.1e G0 start and input gate", "repositories": repo_rows,
        "submodule_pointers": pointers, "ancestry": ancestry, "gpu_processes": gpu,
        "subset": {"path": str(subset_path), "sha256": subset_hash,
                   "expected_sha256": EXPECTED_SUBSET, "passed": subset_hash == EXPECTED_SUBSET},
        "graph_run_dir": str(run_dir), "checkpoints": checkpoints,
        "critic_sha256_expected": EXPECTED_CRITIC,
        "v21e_source_jsons": {str(path): path.is_file() for path in (meta_path, final_path, small_path, gc_path)},
        "v211d_inputs": d1d, "square_records": records,
        "passed": bool(passed),
    }
    _write(output_path, result)
    if not passed:
        return result
    # Restore once to verify the checkpoint's actual action-critic pytree hash.
    import v21e_small_n as prior
    context = prior._task_context("square")
    _, actual_hash = prior._restore_actor_and_critic("square", context, 50_000)
    result["restored_critic"] = {"actual_sha256": actual_hash,
                                 "expected_sha256": EXPECTED_CRITIC,
                                 "passed": actual_hash == EXPECTED_CRITIC}
    result["passed"] = bool(result["passed"] and actual_hash == EXPECTED_CRITIC)
    _write(output_path, result, replace=True)
    return result


def run_gate_rev1() -> dict:
    return run_gate(REV1_GATES)


def run_gate_rev2() -> dict:
    result = run_gate(REV2_GATES)
    calib_checks = {"exists": REV1_CALIB.is_file()}
    if calib_checks["exists"]:
        calib = json.loads(REV1_CALIB.read_text())
        calib_checks.update({
            "revision": calib.get("revision") == 1,
            "tau": calib.get("tau") == 6.207466411590575,
            "used_lambda": calib.get("used_lambda") == 1.0,
            "q90": calib.get("q90") == 9.299023246765135,
        })
    existing_n8 = []
    sources = {
        50_000: (ROOT / "outputs/robomimic/v21e/small_n/eval_square.json", "small_n"),
        100_000: (ROOT / "outputs/robomimic/v21e/small_n/eval_square.json", "small_n"),
        150_000: (ROOT / "outputs/robomimic/v21e/gc_select/final_square.json", "gc_select"),
        200_000: (ROOT / "outputs/robomimic/v21e/small_n/eval_square.json", "small_n"),
    }
    for step, (path, source) in sources.items():
        if not path.is_file():
            existing_n8.append({"step": step, "source": str(path), "passed": False,
                                "reason": "source JSON missing"})
            continue
        payload = json.loads(path.read_text())
        rows = payload.get("evaluations", [])
        matches = [row for row in rows if int(row.get("checkpoint_step", -1)) == step
                   and int(row.get("n", -1)) == 8]
        row = matches[0] if len(matches) == 1 else {}
        checks = {
            "unique_row": len(matches) == 1,
            "task": row.get("task") == "square",
            "episodes": int(row.get("episodes", -1)) == 50,
            "reset_seeds": row.get("reset_seeds") == [1000, 1049],
            "critic_step": int(row.get("critic_checkpoint_step", -1)) == 300_000,
            "critic_hash": row.get("critic_sha256") == EXPECTED_CRITIC,
        }
        expected_rate = {50_000: 0.20, 100_000: 0.38, 150_000: 0.26, 200_000: 0.20}[step]
        checks["expected_success_rate"] = row.get("success_rate") == expected_rate
        existing_n8.append({"step": step, "source": str(path), "source_kind": source,
                            "checks": checks, "passed": all(checks.values()),
                            "success_rate": row.get("success_rate"),
                            "success_episode_length_p50": row.get("success_episode_length_p50")})
    penalty_n8 = []
    for step in STEPS:
        jp = OUT / f"evaluations/square/actor_{step:06d}_n8.json"
        npz = jp.with_suffix(".npz")
        present = jp.exists() or npz.exists()
        valid = False
        if jp.is_file() and npz.is_file() and calib_checks.get("exists"):
            meta = json.loads(jp.read_text())
            valid = (meta.get("task") == "square" and meta.get("checkpoint_step") == step
                     and meta.get("n") == 8 and meta.get("episodes") == 50
                     and meta.get("reset_seeds") == [1000, 1049]
                     and meta.get("critic_checkpoint_step") == 300_000
                     and meta.get("critic_sha256") == EXPECTED_CRITIC
                     and meta.get("lambda") == 1.0 and meta.get("tau") == calib["tau"])
        penalty_n8.append({"step": step, "json": str(jp), "npz": str(npz),
                           "present": present, "valid": valid,
                           "passed": (not present) or valid})
    result["rev2"] = {"calib_rev1": calib_checks, "existing_n8": existing_n8,
                      "penalty_n8_outputs": penalty_n8}
    result["passed"] = bool(result.get("passed") and all(calib_checks.values())
                            and all(row["passed"] for row in existing_n8)
                            and all(row["passed"] for row in penalty_n8))
    _write(REV2_GATES, result, replace=True)
    return result


def _require_gate() -> dict:
    path = OUT / "gates.json"
    if not path.is_file():
        raise RuntimeError(f"G0 gate is missing: {path}")
    result = json.loads(path.read_text())
    if not result.get("passed"):
        raise RuntimeError("G0 failed; later stages are blocked")
    return result


def _require_gate_rev1() -> dict:
    if not REV1_GATES.is_file():
        raise RuntimeError(f"revision 1 G0 gate is missing: {REV1_GATES}")
    result = json.loads(REV1_GATES.read_text())
    if not result.get("passed"):
        raise RuntimeError("revision 1 G0 failed; later stages are blocked")
    return result


def _support_arrays():
    from scipy.spatial import cKDTree

    metadata = json.loads(META_PATH.read_text())
    obs_mm = np.load(metadata["files"]["observations"], mmap_mode="r", allow_pickle=False)
    chunks_mm = np.load(metadata["files"]["action_chunks"], mmap_mode="r", allow_pickle=False)
    mean = np.asarray(metadata["observation_mean"], dtype=np.float64)
    std = np.asarray(metadata["observation_std"], dtype=np.float64)
    action_std = np.asarray(metadata["action_chunk_std_35d"], dtype=np.float64)
    obs_z = (obs_mm.astype(np.float64) - mean) / std
    tree = cKDTree(obs_z, compact_nodes=True, balanced_tree=True)
    return metadata, obs_mm, chunks_mm, action_std, obs_z, tree


def _candidate_u(query_obs: np.ndarray, candidates: np.ndarray, *, metadata: dict,
                 chunks_mm, action_std: np.ndarray, tree) -> np.ndarray:
    query_obs = np.asarray(query_obs, dtype=np.float64).reshape(-1, 23)
    candidates = np.asarray(candidates, dtype=np.float64)
    if candidates.ndim != 3 or candidates.shape[0] != query_obs.shape[0] or candidates.shape[2] != 35:
        raise ValueError(f"candidate shape {candidates.shape} incompatible with {query_obs.shape}")
    mean = np.asarray(metadata["observation_mean"], dtype=np.float64)
    std = np.asarray(metadata["observation_std"], dtype=np.float64)
    query_z = (query_obs - mean) / std
    _, neighbors = tree.query(query_z, k=16, workers=1)
    neighbors = np.asarray(neighbors, dtype=np.int64)
    output = np.empty(candidates.shape[:2], dtype=np.float32)
    for start in range(0, len(query_obs), 64):
        end = min(start + 64, len(query_obs))
        references = np.asarray(chunks_mm[neighbors[start:end]], dtype=np.float64)
        delta = (candidates[start:end, :, None, :] - references[:, None, :, :]) / action_std
        output[start:end] = np.sqrt(np.sum(delta * delta, axis=-1)).min(axis=2).astype(np.float32)
    return output


def _record_paths(spec: dict) -> tuple[Path, Path, Path]:
    return Path(spec["json_path"]), Path(spec["npz_path"]), Path(spec["replay_npz_path"])


def _existing_record_arrays(spec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, npz_path, replay_path = _record_paths(spec)
    with np.load(npz_path, allow_pickle=False) as source:
        candidates = np.asarray(source["candidate_actions"], dtype=np.float32)
        scores = np.asarray(source["candidate_scores"], dtype=np.float32)
        selected = np.asarray(source["selected_index"], dtype=np.int64)
        ep_idx = np.asarray(source["episode_index"], dtype=np.int64)
    with np.load(replay_path, allow_pickle=False) as replay:
        obs = np.asarray(replay["decision_observations"], dtype=np.float32)
    return obs, candidates, scores, selected, ep_idx


def _self_u_distribution(metadata: dict, obs_mm, chunks_mm, action_std, obs_z) -> np.ndarray:
    import h5py
    from scipy.spatial import cKDTree

    subset = ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"
    with h5py.File(subset, "r") as h5:
        data = h5["data"]
        names = sorted(data.keys(), key=lambda name: int(name.split("_")[-1]))
        lengths = [int(data[name].attrs["num_samples"]) for name in names]
    if names != metadata["demo_order"] or sum(lengths) != len(obs_mm):
        raise RuntimeError("subset demo order / rows differ from v2.1.1d memmap")
    all_rows = np.arange(len(obs_mm), dtype=np.int64)
    output = np.empty(len(obs_mm), dtype=np.float32)
    cursor = 0
    for length in lengths:
        own = np.arange(cursor, cursor + length, dtype=np.int64)
        other = np.concatenate((all_rows[:cursor], all_rows[cursor + length:]))
        tree = cKDTree(obs_z[other], compact_nodes=True, balanced_tree=True)
        _, local_idx = tree.query(obs_z[own], k=16, workers=1)
        refs_idx = other[np.asarray(local_idx, dtype=np.int64)]
        for start in range(0, length, 64):
            end = min(start + 64, length)
            references = np.asarray(chunks_mm[refs_idx[start:end]], dtype=np.float64)
            candidates = np.asarray(chunks_mm[own[start:end]], dtype=np.float64)
            delta = (candidates[:, None, :] - references) / action_std
            output[cursor + start:cursor + end] = np.sqrt(np.sum(delta * delta, axis=-1)).min(axis=1).astype(np.float32)
        cursor += length
    return output


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    output = np.empty_like(values)
    positive = values >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output


def run_calibrate() -> dict:
    _require_gate()
    if (OUT / "calib.json").exists():
        raise FileExistsError(OUT / "calib.json")
    metadata, obs_mm, chunks_mm, action_std, obs_z, tree = _support_arrays()
    self_u = _self_u_distribution(metadata, obs_mm, chunks_mm, action_std, obs_z)
    specs = _all_square_records()
    all_u = []
    value_spreads = []
    changed = {}
    for spec in specs:
        query_obs, candidates, scores, old_selected, _ = _existing_record_arrays(spec)
        u = _candidate_u(query_obs, candidates, metadata=metadata, chunks_mm=chunks_mm,
                         action_std=action_std, tree=tree)
        all_u.append(u.reshape(-1))
        values = _sigmoid(scores)
        value_spreads.append(np.max(values, axis=1) - np.min(values, axis=1))
        changed[spec["id"]] = {"record": spec, "decision_count": int(len(scores)),
                               "candidate_u": u, "scores": scores, "old_selected": old_selected}
    candidate_u = np.concatenate(all_u)
    self_percentiles = np.percentile(np.asarray(self_u, dtype=np.float64), [50, 90, 99])
    candidate_percentiles = np.percentile(np.asarray(candidate_u, dtype=np.float64), [50, 90, 99])
    tau = float(self_percentiles[1])
    q90 = float(candidate_percentiles[1])
    passed = q90 > tau
    lam = float(1.0 / (q90 - tau)) if passed else None
    per_record = []
    for spec in specs:
        record = changed[spec["id"]]
        u = record["candidate_u"]
        scores = record["scores"]
        old_selected = record["old_selected"]
        vprime = _sigmoid(scores) - (0.0 if lam is None else lam) * np.maximum(0.0, u - tau)
        new_selected = np.argmax(vprime, axis=1)
        per_record.append({
            "id": spec["id"], "source": spec["source"], "step": spec["step"], "n": spec["n"],
            "decisions": int(len(u)),
            "selection_changed_decisions": int(np.count_nonzero(new_selected != old_selected)),
            "selection_changed_fraction": float(np.mean(new_selected != old_selected)),
        })
    report_u = float(tau + 0.1 * (q90 - tau)) if passed else None
    result = {
        "square_subset_sha256": EXPECTED_SUBSET,
        "critic_sha256": EXPECTED_CRITIC,
        "self_u_definition": "row action chunk against 16 nearest observations outside the same demo",
        "candidate_u_definition": "v2.1.1d standardized observation KNN and minimum standardized 35D action-chunk distance",
        "self_u_count": int(len(self_u)),
        "self_u_percentiles_p50_p90_p99": [float(x) for x in self_percentiles],
        "candidate_u_count": int(len(candidate_u)),
        "candidate_u_percentiles_p50_p90_p99": [float(x) for x in candidate_percentiles],
        "tau": tau, "q90": q90, "lambda": lam, "q90_gt_tau": passed,
        "penalty_at_tau_plus_0_1_gap": float(lam * (report_u - tau)) if passed else None,
        "value_range_max_minus_min_p50_p90": [
            float(x) for x in np.percentile(np.concatenate(value_spreads), [50, 90])
        ],
        "selection_change_by_record": per_record,
        "passed": bool(passed),
    }
    _write(OUT / "calib.json", result)
    gates = json.loads((OUT / "gates.json").read_text())
    gates["calibration"] = {"tau": tau, "q90": q90, "lambda": lam, "passed": bool(passed)}
    gates["passed"] = bool(gates.get("passed") and passed)
    _write(OUT / "gates.json", gates, replace=True)
    return result


def _require_calib() -> dict:
    _require_gate()
    path = OUT / "calib.json"
    if not path.is_file():
        raise RuntimeError("calibration is missing")
    result = json.loads(path.read_text())
    if not result.get("passed") or not result.get("q90_gt_tau"):
        raise RuntimeError("q90 <= tau; evaluation is blocked")
    return result


def run_gate_u() -> dict:
    _require_calib()
    metadata, obs_mm, chunks_mm, action_std, _, tree = _support_arrays()
    spec = next(row for row in _all_square_records()
                if row["source"] == "gc_select" and row["phase"] == "final"
                and row["step"] == 150_000 and row["n"] == 4)
    query_obs, candidates, _, selected, _ = _existing_record_arrays(spec)
    u = _candidate_u(query_obs, candidates, metadata=metadata, chunks_mm=chunks_mm,
                     action_std=action_std, tree=tree)
    selected_u = u[np.arange(len(u)), selected]
    percentile = 100.0 * np.mean(u <= selected_u[:, None], axis=1)
    top10_fraction = float(np.mean(percentile >= 90.0))
    values = {"selected_u_percentile_mean": float(np.mean(percentile)),
              "selected_u_top10_fraction": top10_fraction,
              "selected_u_mean": float(np.mean(selected_u))}
    # The gate compares values at exactly the report precision used by v2.1.1d.
    passed = (f"{values['selected_u_percentile_mean']:.3f}" == "60.393"
              and f"{100.0 * top10_fraction:.2f}" == "24.75"
              and f"{values['selected_u_mean']:.4f}" == "3.7046")
    result = {"gate": "G1", "evaluation": spec, "expected": {
        "selected_u_percentile_mean_percent": 60.393,
        "selected_u_top10_fraction_percent": 24.75, "selected_u_mean": 3.7046},
        "observed": values, "passed": bool(passed)}
    gates = json.loads((OUT / "gates.json").read_text())
    gates["G1"] = result
    gates["passed"] = bool(gates.get("passed") and passed)
    _write(OUT / "gates.json", gates, replace=True)
    return result


def run_calib_rev1() -> dict:
    _require_gate_rev1()
    if REV1_CALIB.exists():
        raise FileExistsError(REV1_CALIB)
    original = json.loads((OUT / "calib.json").read_text())
    tau = float(original["tau"])
    q90 = float(original["q90"])
    rule_lambda = float(original["lambda"])
    expected_tau = 6.2074664116
    if abs(tau - expected_tau) > 5e-11:
        raise RuntimeError(f"existing tau differs from requested fixed value: {tau}")
    if not q90 > tau:
        raise RuntimeError(f"q90 must exceed tau: q90={q90}, tau={tau}")
    result = {
        "revision": 1,
        "source": "outputs/robomimic/v21e/support_penalty/calib.json",
        "tau": tau,
        "q90": q90,
        "rule_lambda": rule_lambda,
        "used_lambda": 1.0,
        "lambda": 1.0,
        "q90_gt_tau": True,
    }
    _write(REV1_CALIB, result)
    return result


def run_report_rev1() -> dict:
    _require_gate_rev1()
    calib = json.loads(REV1_CALIB.read_text())
    if calib.get("used_lambda") != 1.0:
        raise RuntimeError("revision 1 fixed lambda is not 1")
    metadata, _, chunks_mm, action_std, _, tree = _support_arrays()
    rows = []
    total_decisions = 0
    total_lambda0_match = 0
    total_lambda1_changed = 0
    for spec in _all_square_records():
        observations, candidates, scores, recorded_selected, _ = _existing_record_arrays(spec)
        u = _candidate_u(observations, candidates, metadata=metadata,
                         chunks_mm=chunks_mm, action_std=action_std, tree=tree)
        values = _sigmoid(scores)
        lambda0_selected = np.argmax(values, axis=1)
        lambda1_selected = np.argmax(
            values - np.maximum(0.0, u - float(calib["tau"])), axis=1
        )
        lambda0_match = lambda0_selected == recorded_selected
        lambda1_changed = lambda1_selected != recorded_selected
        count = int(len(recorded_selected))
        total_decisions += count
        total_lambda0_match += int(lambda0_match.sum())
        total_lambda1_changed += int(lambda1_changed.sum())
        rows.append({
            "id": spec["id"], "source": spec["source"], "phase": spec["phase"],
            "checkpoint_step": int(spec["step"]), "n": int(spec["n"]),
            "decisions": count,
            "lambda0_matches_recorded": int(lambda0_match.sum()),
            "lambda0_match_fraction": float(lambda0_match.mean()),
            "lambda1_changes_from_recorded": int(lambda1_changed.sum()),
            "lambda1_change_fraction": float(lambda1_changed.mean()),
        })
    old_g2_path = OUT / "g2_n4.json"
    if not old_g2_path.is_file():
        raise FileNotFoundError(old_g2_path)
    old_g2 = json.loads(old_g2_path.read_text())
    result = {
        "revision": 1,
        "tau": float(calib["tau"]), "q90": float(calib["q90"]),
        "rule_lambda": float(calib["rule_lambda"]), "used_lambda": 1.0,
        "v211d_records": rows,
        "all_records": {
            "decisions": total_decisions,
            "lambda0_matches_recorded": total_lambda0_match,
            "lambda0_match_fraction": total_lambda0_match / total_decisions,
            "lambda1_changes_from_recorded": total_lambda1_changed,
            "lambda1_change_fraction": total_lambda1_changed / total_decisions,
        },
        "first_execution_g2_n4": old_g2,
        "first_execution_g2_n32": "not run",
    }
    _write(REV1_REPORT, result)
    return result


def _require_g1() -> dict:
    calib = _require_calib()
    gates = json.loads((OUT / "gates.json").read_text())
    if not gates.get("G1", {}).get("passed"):
        raise RuntimeError("G1 failed; G2 and evaluation are blocked")
    return calib


class _Tracker:
    def __init__(self, env):
        self.env = env
        self.episode_index = -1
        self.step_index = 0

    def reset(self, *args, **kwargs):
        self.episode_index += 1
        self.step_index = 0
        return self.env.reset(*args, **kwargs)

    def step(self, action):
        result = self.env.step(action)
        self.step_index += 1
        return result

    def close(self):
        return self.env.close()


def _flatten_obs(value) -> np.ndarray:
    if isinstance(value, dict):
        return np.concatenate([np.asarray(value[key], dtype=np.float32).reshape(-1)
                               for key in ("robot0_eef_pos", "robot0_eef_quat",
                                           "robot0_gripper_qpos", "object")])
    return np.asarray(value, dtype=np.float32).reshape(-1)


class _PenaltyPolicy:
    def __init__(self, agent, tracker, count: int, support: dict, lam: float, tau: float):
        self.agent, self.tracker, self.count = agent, tracker, int(count)
        self.support, self.lam, self.tau = support, float(lam), float(tau)
        self.records = []

    def sample_actions(self, observations, goals=None, seed=None, best_of_n_override=None):
        import jax

        count = self.count if best_of_n_override is None else int(best_of_n_override)
        _, candidates, scores, _ = self.agent.sample_actions_with_scores(
            observations, goals=goals, seed=seed, best_of_n_override=count
        )
        candidates = np.asarray(jax.device_get(candidates), dtype=np.float32).reshape(count, 35)
        scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(count)
        obs_flat = _flatten_obs(observations)
        u = _candidate_u(obs_flat[None, :], candidates[None, :, :], **self.support)[0]
        value = _sigmoid(scores)
        adjusted = value - self.lam * np.maximum(0.0, u - self.tau)
        selected = int(np.argmax(scores)) if self.lam == 0.0 else int(np.argmax(adjusted))
        ordinary = int(np.argmax(scores))
        self.records.append({
            "episode_index": int(self.tracker.episode_index),
            "episode_step": int(self.tracker.step_index),
            "observation": obs_flat.astype(np.float32),
            "candidate_actions": candidates,
            "candidate_scores": scores,
            "candidate_u": u,
            "candidate_vprime": adjusted.astype(np.float32),
            "selected_index": selected,
            "unpenalized_selected_index": ordinary,
            "tau_exceed_count": int(np.count_nonzero(u > self.tau)),
        })
        return candidates[selected]


def _do_eval(step: int, count: int, *, lam: float, tau: float, episodes: int,
             seed_start: int, suffix: str) -> dict:
    import jax
    from utils.evaluation import evaluate, flatten
    from utils.robomimic import make_robomimic_env
    import v21e_small_n as prior

    context = prior._task_context("square")
    agent, critic_hash = prior._restore_actor_and_critic("square", context, step)
    if critic_hash != EXPECTED_CRITIC:
        raise RuntimeError(f"restored critic hash mismatch: {critic_hash}")
    support_metadata, obs_mm, chunks_mm, action_std, _, tree = _support_arrays()
    support = {"metadata": support_metadata, "chunks_mm": chunks_mm,
               "action_std": action_std, "tree": tree}
    env0 = make_robomimic_env(
        "square", seed=0, dataset_type="mh",
        dataset_path=str(ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"),
    )
    env = _Tracker(env0)
    policy = _PenaltyPolicy(agent, env, count, support, lam, tau)
    try:
        np.random.seed(0)
        metrics, trajectories, _ = evaluate(
            agent=policy, agent_name=context["config"]["agent_name"], env=env,
            goal_conditioned=False, num_eval_episodes=episodes, num_video_episodes=0,
            action_dim=int(context["data"].actions.shape[-1]), action_chunk_eval_size=None,
            best_of_n_override=count, reset_seed_start=seed_start,
            report_success_episode_length_p50=True,
        )
    finally:
        env.close()
    successes, lengths = [], []
    for trajectory in trajectories:
        final_info = trajectory["info"][-1] if trajectory.get("info") else {}
        successes.append(float(flatten(final_info).get("success", 0.0)) > 0.0)
        lengths.append(len(trajectory["action"]))
    success_arr = np.asarray(successes, dtype=np.bool_)
    length_arr = np.asarray(lengths, dtype=np.int32)
    if len(success_arr) != episodes or len(policy.records) == 0:
        raise RuntimeError("evaluation did not complete all episodes or decisions")
    eval_dir = OUT / "evaluations/square"
    stem = f"actor_{step:06d}_n{count}{suffix}"
    npz_path, json_path = eval_dir / f"{stem}.npz", eval_dir / f"{stem}.json"
    if npz_path.exists() or json_path.exists():
        raise FileExistsError(f"refusing to overwrite evaluation {stem}")
    eval_dir.mkdir(parents=True, exist_ok=True)
    episode_idx = np.asarray([r["episode_index"] for r in policy.records], dtype=np.int16)
    episode_step = np.asarray([r["episode_step"] for r in policy.records], dtype=np.int16)
    arrays = {
        "episode_index": episode_idx,
        "episode_step": episode_step,
        "decision_observation": np.stack([r["observation"] for r in policy.records]).astype(np.float32),
        "candidate_actions": np.stack([r["candidate_actions"] for r in policy.records]).astype(np.float32),
        "candidate_scores": np.stack([r["candidate_scores"] for r in policy.records]).astype(np.float32),
        "candidate_u": np.stack([r["candidate_u"] for r in policy.records]).astype(np.float32),
        "candidate_vprime": np.stack([r["candidate_vprime"] for r in policy.records]).astype(np.float32),
        "selected_index": np.asarray([r["selected_index"] for r in policy.records], dtype=np.int16),
        "unpenalized_selected_index": np.asarray([r["unpenalized_selected_index"] for r in policy.records], dtype=np.int16),
        "tau_exceed_count": np.asarray([r["tau_exceed_count"] for r in policy.records], dtype=np.int16),
        "episode_success": success_arr,
        "episode_length": length_arr,
    }
    with npz_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    result = {
        "task": "square", "checkpoint_step": int(step), "critic_checkpoint_step": 300_000,
        "critic_sha256": critic_hash, "n": int(count), "episodes": int(episodes),
        "reset_seeds": [int(seed_start), int(seed_start + episodes - 1)],
        "lambda": float(lam), "tau": float(tau), "decisions": int(len(policy.records)),
        "successes": int(success_arr.sum()), "success_rate": float(success_arr.mean()),
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
        "episode_log_path": str(npz_path),
    }
    _write(json_path, result)
    del policy, agent, context, obs_mm
    jax.clear_caches()
    return result


def _compare_g2(count: int, actual: dict, source_spec: dict) -> dict:
    metadata, _, chunks_mm, action_std, _, tree = _support_arrays()
    source_json, source_npz, replay_npz = _record_paths(source_spec)
    with np.load(source_npz, allow_pickle=False) as data:
        src_ep = np.asarray(data["episode_index"], dtype=np.int64)
        src_step = np.asarray(data["episode_step"], dtype=np.int64)
        src_actions = np.asarray(data["candidate_actions"], dtype=np.float32)
        src_scores = np.asarray(data["candidate_scores"], dtype=np.float32)
        src_selected = np.asarray(data["selected_index"], dtype=np.int64)
        src_success = np.asarray(data["episode_success"], dtype=np.bool_)[:3]
        src_length = np.asarray(data["episode_length"], dtype=np.int64)[:3]
    with np.load(replay_npz, allow_pickle=False) as data:
        replay_obs = np.asarray(data["decision_observations"], dtype=np.float32)
    old_rows = np.flatnonzero(src_ep < 3)
    source_u = _candidate_u(replay_obs[old_rows], src_actions[old_rows], metadata=metadata,
                            chunks_mm=chunks_mm, action_std=action_std, tree=tree)
    actual_json = json.loads(Path(actual["episode_log_path"]).with_suffix(".json").read_text())
    with np.load(actual["episode_log_path"], allow_pickle=False) as data:
        new_ep = np.asarray(data["episode_index"], dtype=np.int64)
        new_step = np.asarray(data["episode_step"], dtype=np.int64)
        new_obs = np.asarray(data["decision_observation"], dtype=np.float32)
        new_actions = np.asarray(data["candidate_actions"], dtype=np.float32)
        new_scores = np.asarray(data["candidate_scores"], dtype=np.float32)
        new_u = np.asarray(data["candidate_u"], dtype=np.float32)
        new_selected = np.asarray(data["selected_index"], dtype=np.int64)
        new_success = np.asarray(data["episode_success"], dtype=np.bool_)
        new_length = np.asarray(data["episode_length"], dtype=np.int64)
    source_lookup = {(int(src_ep[row]), int(src_step[row])): int(row) for row in old_rows}
    replay_lookup = {(int(new_ep[row]), int(new_step[row])): int(row) for row in range(len(new_ep))}
    source_u_lookup = {key: source_u[pos] for pos, key in enumerate(
        ( (int(src_ep[row]), int(src_step[row])) for row in old_rows)
    )}
    common_keys = sorted(set(source_lookup).intersection(replay_lookup))
    source_only = sorted(set(source_lookup).difference(replay_lookup))
    replay_only = sorted(set(replay_lookup).difference(source_lookup))
    src_common = np.asarray([source_lookup[key] for key in common_keys], dtype=np.int64)
    new_common = np.asarray([replay_lookup[key] for key in common_keys], dtype=np.int64)
    source_u_common = np.stack([source_u_lookup[key] for key in common_keys]).astype(np.float64)
    same_keys = not source_only and not replay_only
    action_error = float(np.max(np.abs(src_actions[src_common] - new_actions[new_common]))) if common_keys else None
    score_error = float(np.max(np.abs(src_scores[src_common] - new_scores[new_common]))) if common_keys else None
    selected_same = bool(common_keys and np.array_equal(src_selected[src_common], new_selected[new_common]))
    selected_action_error = (
        float(np.max(np.abs(
            src_actions[src_common, src_selected[src_common]]
            - new_actions[new_common, new_selected[new_common]]
        ))) if common_keys else None
    )
    obs_error = float(np.max(np.abs(replay_obs[src_common] - new_obs[new_common]))) if common_keys else None
    u_error = float(np.max(np.abs(source_u_common - new_u[new_common]))) if common_keys else None
    outcomes_match = bool(np.array_equal(src_success, new_success) and np.array_equal(src_length, new_length))
    pass_rows = bool(same_keys and selected_same and selected_action_error is not None
                     and selected_action_error <= 1e-6
                     and obs_error is not None and obs_error <= 1e-6
                     and u_error is not None and u_error <= 1e-6 and outcomes_match)
    return {
        "gate": "G2", "n": int(count), "checkpoint_step": 150_000,
        "critic_sha256": EXPECTED_CRITIC, "source_json": str(source_json),
        "actual_json": str(Path(actual["episode_log_path"]).with_suffix(".json")),
        "episodes": 3, "decisions_source": int(len(old_rows)), "decisions_replay": int(len(new_ep)),
        "common_decisions": int(len(common_keys)), "source_only_decisions": int(len(source_only)),
        "replay_only_decisions": int(len(replay_only)),
        "decision_keys_match": bool(same_keys), "selected_indices_match": selected_same,
        "max_candidate_action_abs_error": action_error,
        "max_selected_action_abs_error": selected_action_error,
        "max_candidate_score_abs_error": score_error,
        "max_observation_abs_error": obs_error,
        "max_u_abs_error": u_error,
        "success_and_length_match": outcomes_match,
        "passed": pass_rows,
    }


def _record_g2_result(count: int, result: dict) -> dict:
    source_spec = next(row for row in _all_square_records()
                       if row["source"] == "gc_select" and row["phase"] == "final"
                       and row["step"] == 150_000 and row["n"] == count)
    compared = _compare_g2(count, result, source_spec)
    gate_path = OUT / f"g2_n{count}.json"
    _write(gate_path, compared)
    gates = json.loads((OUT / "gates.json").read_text())
    g2 = gates.setdefault("G2", {})
    g2[str(count)] = compared
    gates["passed"] = bool(gates.get("passed") and compared["passed"]
                           and all(row.get("passed", False) for row in g2.values()))
    _write(OUT / "gates.json", gates, replace=True)
    return compared


def run_gate_lambda0(count: int) -> dict:
    calib = _require_g1()
    if count not in NS:
        raise ValueError(count)
    result = _do_eval(150_000, count, lam=0.0, tau=float(calib["tau"]), episodes=3,
                      seed_start=1000, suffix=f"_gate_lambda0")
    return _record_g2_result(count, result)


def run_record_g2(count: int) -> dict:
    gates = json.loads((OUT / "gates.json").read_text())
    if not (OUT / "calib.json").is_file() or not gates.get("G1", {}).get("passed"):
        raise RuntimeError("G0/calibration/G1 inputs are not available for G2 record comparison")
    path = OUT / f"evaluations/square/actor_150000_n{count}_gate_lambda0.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return _record_g2_result(count, json.loads(path.read_text()))


def _require_g2() -> dict:
    _require_g1()
    gates = json.loads((OUT / "gates.json").read_text())
    g2 = gates.get("G2", {})
    if not all(str(n) in g2 and g2[str(n)].get("passed") for n in NS):
        raise RuntimeError("G2 not passed for N=4 and N=32; evaluation is blocked")
    return json.loads((OUT / "calib.json").read_text())


def run_penalty_eval(step: int, count: int) -> dict:
    _require_gate_rev1()
    if not REV1_CALIB.is_file():
        raise RuntimeError("revision 1 calibration record is missing")
    calib = json.loads(REV1_CALIB.read_text())
    if calib.get("used_lambda") != 1.0:
        raise RuntimeError("revision 1 evaluations require lambda=1")
    if step not in STEPS or count not in NS:
        raise ValueError((step, count))
    stem = OUT / f"evaluations/square/actor_{step:06d}_n{count}.json"
    npz_stem = stem.with_suffix(".npz")
    if stem.exists() and npz_stem.exists():
        existing = json.loads(stem.read_text())
        expected = (existing.get("checkpoint_step") == step and existing.get("n") == count
                    and existing.get("lambda") == 1.0
                    and existing.get("tau") == calib["tau"]
                    and existing.get("reset_seeds") == [1000, 1049]
                    and existing.get("critic_sha256") == EXPECTED_CRITIC)
        if expected:
            return {**existing, "skipped_existing": True}
        raise RuntimeError(f"existing output does not match evaluation request: {stem}")
    if stem.exists() or npz_stem.exists():
        raise RuntimeError(f"partial output exists; refusing to overwrite: {stem}")
    return _do_eval(step, count, lam=1.0, tau=float(calib["tau"]),
                    episodes=50, seed_start=1000, suffix="")


def run_penalty_eval_n8(step: int) -> dict:
    if not REV2_GATES.is_file() or not json.loads(REV2_GATES.read_text()).get("passed"):
        raise RuntimeError("revision 2 G0 gate is missing or failed")
    if not REV1_CALIB.is_file():
        raise RuntimeError("revision 1 calibration record is missing")
    calib = json.loads(REV1_CALIB.read_text())
    if calib.get("used_lambda") != 1.0 or calib.get("tau") != 6.207466411590575:
        raise RuntimeError("revision 2 requires fixed revision 1 tau and lambda")
    if step not in STEPS:
        raise ValueError(step)
    stem = OUT / f"evaluations/square/actor_{step:06d}_n8.json"
    npz_stem = stem.with_suffix(".npz")
    if stem.exists() and npz_stem.exists():
        existing = json.loads(stem.read_text())
        expected = (existing.get("task") == "square" and existing.get("checkpoint_step") == step
                    and existing.get("n") == 8 and existing.get("episodes") == 50
                    and existing.get("lambda") == 1.0 and existing.get("tau") == calib["tau"]
                    and existing.get("reset_seeds") == [1000, 1049]
                    and existing.get("critic_checkpoint_step") == 300_000
                    and existing.get("critic_sha256") == EXPECTED_CRITIC)
        if expected:
            return {**existing, "skipped_existing": True}
        raise RuntimeError(f"existing output does not match revision 2 evaluation: {stem}")
    if stem.exists() or npz_stem.exists():
        raise RuntimeError(f"partial output exists; refusing to overwrite: {stem}")
    return _do_eval(step, 8, lam=1.0, tau=float(calib["tau"]),
                    episodes=50, seed_start=1000, suffix="")


def _source_eval(task_path: Path, run_key: str, count: int, step: int) -> dict | None:
    payload = json.loads(task_path.read_text())
    rows = payload["runs"][run_key]["evaluations"][str(count)]
    matches = [row for row in rows if int(row.get("checkpoint_step", -1)) == step]
    if len(matches) > 1:
        raise RuntimeError(f"duplicate source evaluation rows at {task_path} N={count}, step={step}")
    return matches[0] if matches else None


def _reuse_small_or_gc(step: int, count: int) -> dict | None:
    if count in (4, 8) and step in (50_000, 100_000, 200_000):
        path = ROOT / "outputs/robomimic/v21e/small_n/eval_square.json"
        matches = [row for row in json.loads(path.read_text())["evaluations"]
                   if int(row.get("checkpoint_step", -1)) == step and int(row.get("n", -1)) == count]
        source = "v21e/small_n/eval_square.json"
    elif count in (4, 8) and step == 150_000:
        path = ROOT / "outputs/robomimic/v21e/gc_select/final_square.json"
        matches = [row for row in json.loads(path.read_text())["evaluations"]
                   if int(row.get("checkpoint_step", -1)) == step and int(row.get("n", -1)) == count]
        source = "v21e/gc_select/final_square.json"
    elif count == 32 and step in (50_000, 100_000, 200_000):
        path = ROOT / "outputs/robomimic/v21e/final/square.json"
        row = _source_eval(path, "GRAPH", count, step)
        matches = [] if row is None else [row]
        source = "v21e/final/square.json"
    elif count == 32 and step == 150_000:
        path = ROOT / "outputs/robomimic/v21e/gc_select/final_square.json"
        matches = [row for row in json.loads(path.read_text())["evaluations"]
                   if int(row.get("checkpoint_step", -1)) == step and int(row.get("n", -1)) == count]
        source = "v21e/gc_select/final_square.json"
    else:
        return None
    if len(matches) != 1:
        raise RuntimeError(f"required existing evaluation missing: {source}, N={count}, step={step}")
    row = matches[0]
    if (row.get("task") != "square" or int(row.get("checkpoint_step", -1)) != step
            or int(row.get("n", -1)) != count or int(row.get("episodes", -1)) != 50
            or row.get("reset_seeds") != [1000, 1049]
            or int(row.get("critic_checkpoint_step", -1)) != 300_000
            or row.get("critic_sha256") != EXPECTED_CRITIC):
        raise RuntimeError(f"existing evaluation metadata failed validation: {source}, N={count}, step={step}")
    return {"checkpoint_step": step, "n": count, "success_rate": float(row["success_rate"]),
            "success_episode_length_p50": row.get("success_episode_length_p50"),
            "source": source, "reused": True}


def _penalty_metrics(path: Path, tau: float) -> dict:
    from scipy.stats import rankdata

    with np.load(path, allow_pickle=False) as data:
        u = np.asarray(data["candidate_u"], dtype=np.float64)
        scores = np.asarray(data["candidate_scores"], dtype=np.float64)
        selected = np.asarray(data["selected_index"], dtype=np.int64)
        ordinary = np.asarray(data["unpenalized_selected_index"], dtype=np.int64)
        exceed = np.asarray(data["tau_exceed_count"], dtype=np.int64)
        ep_idx = np.asarray(data["episode_index"], dtype=np.int64)
        ep_success = np.asarray(data["episode_success"], dtype=np.bool_)
    selected_u = u[np.arange(len(u)), selected]
    percentile = 100.0 * np.mean(u <= selected_u[:, None], axis=1)
    groups = {"all": np.ones(len(u), dtype=bool),
              "success": ep_success[ep_idx], "failure": ~ep_success[ep_idx]}
    result = {}
    for name, mask in groups.items():
        result[name] = {
            "decisions": int(mask.sum()),
            "selection_changed_fraction": float(np.mean(selected[mask] != ordinary[mask])) if mask.any() else None,
            "all_candidates_exceed_tau_fraction": float(np.mean(exceed[mask] == u.shape[1])) if mask.any() else None,
            "selected_u_mean": float(np.mean(selected_u[mask])) if mask.any() else None,
            "selected_u_percentile_mean": float(np.mean(percentile[mask])) if mask.any() else None,
            "selected_u_top10_fraction": float(np.mean(percentile[mask] >= 90.0)) if mask.any() else None,
        }
    return result


def run_summary() -> dict:
    _require_gate_rev1()
    calib = json.loads(REV1_CALIB.read_text())
    final_path = ROOT / "outputs/robomimic/v21e/final/square.json"
    checkpoints = []
    columns = {
        "N=1 existing": [], "N=4 existing": [], "N=4 penalty": [],
        "N=32 existing": [], "N=32 penalty": [],
    }
    eval_metrics = []
    for step in STEPS:
        n1 = _source_eval(final_path, "GRAPH", 1, step)
        n1row = None if n1 is None else {
            "checkpoint_step": step, "n": 1, "success_rate": float(n1["success_rate"]),
            "success_episode_length_p50": n1.get("success_episode_length_p50"),
            "source": "v21e/final/square.json", "reused": True}
        n4old = _reuse_small_or_gc(step, 4)
        n32old = _reuse_small_or_gc(step, 32)
        new_rows = {}
        for count in NS:
            path = OUT / f"evaluations/square/actor_{step:06d}_n{count}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            row = json.loads(path.read_text())
            if (row.get("checkpoint_step") != step or row.get("n") != count
                    or row.get("episodes") != 50 or row.get("reset_seeds") != [1000, 1049]
                    or row.get("critic_sha256") != EXPECTED_CRITIC
                    or row.get("lambda") != 1.0 or row.get("tau") != calib["tau"]):
                raise RuntimeError(f"penalty evaluation metadata failed validation: {path}")
            new_rows[count] = row
        row = {"checkpoint_step": step, "N=1 existing": n1row,
               "N=4 existing": n4old,
               "N=4 penalty": {"success_rate": new_rows[4]["success_rate"],
                               "success_episode_length_p50": new_rows[4]["success_episode_length_p50"],
                               "source": str(OUT / f"evaluations/square/actor_{step:06d}_n4.json"),
                               "reused": False},
               "N=32 existing": n32old,
               "N=32 penalty": {"success_rate": new_rows[32]["success_rate"],
                                "success_episode_length_p50": new_rows[32]["success_episode_length_p50"],
                                "source": str(OUT / f"evaluations/square/actor_{step:06d}_n32.json"),
                                "reused": False}}
        for key in columns:
            columns[key].append(row[key])
        checkpoints.append(row)
        for count in NS:
            json_path = OUT / f"evaluations/square/actor_{step:06d}_n{count}.json"
            row_metrics = json.loads(json_path.read_text())
            row_metrics["groups"] = _penalty_metrics(json_path.with_suffix(".npz"), float(calib["tau"]))
            eval_metrics.append(row_metrics)
    means = {}
    for key, rows in columns.items():
        values = [float(row["success_rate"]) for row in rows if row is not None]
        means[key] = {"mean_success_rate": float(np.mean(values)) if values else None,
                      "count": len(values)}
    result = {
        "task": "square", "steps": list(STEPS), "final_seed_interval": [1000, 1049],
        "calibration": {"tau": calib["tau"], "q90": calib["q90"],
                        "rule_lambda": calib["rule_lambda"], "used_lambda": 1.0},
        "checkpoint_rows": checkpoints, "column_means": means,
        "penalty_evaluations": eval_metrics,
        "existing_sources": {
            "N=1": "outputs/robomimic/v21e/final/square.json GRAPH N=1",
            "N=4": "outputs/robomimic/v21e/small_n/eval_square.json and outputs/robomimic/v21e/gc_select/final_square.json",
            "N=32": "outputs/robomimic/v21e/final/square.json and outputs/robomimic/v21e/gc_select/final_square.json",
        },
    }
    _write(REV1_SUMMARY, result)
    return result


def run_summary_rev2() -> dict:
    gates = json.loads(REV2_GATES.read_text())
    if not gates.get("passed"):
        raise RuntimeError("revision 2 G0 gate failed")
    calib = json.loads(REV1_CALIB.read_text())
    final_path = ROOT / "outputs/robomimic/v21e/final/square.json"
    names = ("N=1 existing", "N=4 existing", "N=4 λ=1", "N=8 existing",
             "N=8 λ=1", "N=32 existing", "N=32 λ=1")
    columns = {name: [] for name in names}
    checkpoint_rows = []
    eval_metrics = []
    for step in STEPS:
        n1 = _source_eval(final_path, "GRAPH", 1, step)
        n1row = None if n1 is None else {
            "checkpoint_step": step, "n": 1, "success_rate": float(n1["success_rate"]),
            "success_episode_length_p50": n1.get("success_episode_length_p50"),
            "source": "v21e/final/square.json", "reused": True}
        old = {count: _reuse_small_or_gc(step, count) for count in (4, 8, 32)}
        new = {}
        for count in REV2_NS:
            path = OUT / f"evaluations/square/actor_{step:06d}_n{count}.json"
            if count == 8 and not path.is_file():
                raise FileNotFoundError(path)
            if count in NS and not path.is_file():
                # Revision 1 N=4 and N=32 values are already committed artifacts.
                raise FileNotFoundError(path)
            row = json.loads(path.read_text())
            if (row.get("checkpoint_step") != step or row.get("n") != count
                    or row.get("episodes") != 50 or row.get("reset_seeds") != [1000, 1049]
                    or row.get("critic_sha256") != EXPECTED_CRITIC
                    or row.get("lambda") != 1.0 or row.get("tau") != calib["tau"]):
                raise RuntimeError(f"penalty evaluation metadata failed validation: {path}")
            new[count] = row
        row = {
            "checkpoint_step": step,
            "N=1 existing": n1row,
            "N=4 existing": old[4],
            "N=4 λ=1": {"success_rate": new[4]["success_rate"],
                        "checkpoint_step": step, "n": 4,
                        "success_episode_length_p50": new[4]["success_episode_length_p50"],
                        "source": str(OUT / f"evaluations/square/actor_{step:06d}_n4.json"),
                        "reused": False},
            "N=8 existing": old[8],
            "N=8 λ=1": {"success_rate": new[8]["success_rate"],
                        "checkpoint_step": step, "n": 8,
                        "success_episode_length_p50": new[8]["success_episode_length_p50"],
                        "source": str(OUT / f"evaluations/square/actor_{step:06d}_n8.json"),
                        "reused": False},
            "N=32 existing": old[32],
            "N=32 λ=1": {"success_rate": new[32]["success_rate"],
                         "checkpoint_step": step, "n": 32,
                         "success_episode_length_p50": new[32]["success_episode_length_p50"],
                         "source": str(OUT / f"evaluations/square/actor_{step:06d}_n32.json"),
                         "reused": False},
        }
        checkpoint_rows.append(row)
        for name in names:
            columns[name].append(row[name])
        json_path = OUT / f"evaluations/square/actor_{step:06d}_n8.json"
        metric_row = json.loads(json_path.read_text())
        metric_row["groups"] = _penalty_metrics(json_path.with_suffix(".npz"), float(calib["tau"]))
        eval_metrics.append(metric_row)
    means = {}
    for name, rows in columns.items():
        values = [row for row in rows if row is not None]
        rates = [float(row["success_rate"]) for row in values]
        lengths = [float(row["success_episode_length_p50"]) for row in values
                   if row.get("success_episode_length_p50") is not None]
        best_rate = max(rates) if rates else None
        best_steps = [int(row["checkpoint_step"]) for row in values
                      if best_rate is not None and float(row["success_rate"]) == best_rate]
        means[name] = {
            "mean_success_rate": float(np.mean(rates)) if rates else None,
            "mean_success_episode_length_p50": float(np.mean(lengths)) if lengths else None,
            "count": len(values), "best_success_rate": best_rate,
            "best_steps": best_steps,
        }
    result = {
        "revision": 2, "task": "square", "steps": list(STEPS),
        "final_seed_interval": [1000, 1049],
        "calibration": {"tau": calib["tau"], "q90": calib["q90"],
                        "rule_lambda": calib["rule_lambda"], "used_lambda": 1.0},
        "checkpoint_rows": checkpoint_rows, "column_means": means,
        "n8_penalty_evaluations": eval_metrics,
        "existing_sources": {
            "N=1": "outputs/robomimic/v21e/final/square.json GRAPH N=1",
            "N=4": "outputs/robomimic/v21e/small_n/eval_square.json and outputs/robomimic/v21e/gc_select/final_square.json",
            "N=8": "outputs/robomimic/v21e/small_n/eval_square.json and outputs/robomimic/v21e/gc_select/final_square.json",
            "N=32": "outputs/robomimic/v21e/final/square.json and outputs/robomimic/v21e/gc_select/final_square.json",
        },
    }
    _write(REV2_SUMMARY, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    args = parser.parse_args()
    stage = args.stage
    if stage == "gate":
        result = run_gate()
    elif stage == "gate-rev1":
        result = run_gate_rev1()
    elif stage == "gate-rev2":
        result = run_gate_rev2()
    elif stage == "calib-rev1":
        result = run_calib_rev1()
    elif stage == "report-rev1":
        result = run_report_rev1()
    elif stage == "calibrate":
        result = run_calibrate()
    elif stage == "gate-u":
        result = run_gate_u()
    elif stage == "gate-lambda0-n4":
        result = run_gate_lambda0(4)
    elif stage == "gate-lambda0-n32":
        result = run_gate_lambda0(32)
    elif stage == "gate-lambda0-compare-n4":
        result = run_record_g2(4)
    elif stage in {"summary", "summary-rev1"}:
        result = run_summary()
    elif stage == "summary-rev2":
        result = run_summary_rev2()
    elif stage.startswith("eval-n8-"):
        result = run_penalty_eval_n8(int(stage.split("-")[-1]))
    elif stage.startswith("eval-n"):
        _, nstep = stage.split("-", 1)
        n_text, step_text = nstep.split("-", 1)
        result = run_penalty_eval(int(step_text), int(n_text[1:]))
    else:
        parser.error(f"unknown stage {stage}")
    print(json.dumps({"stage": stage, "passed": result.get("passed", True)}, sort_keys=True))
    if stage in {"gate", "gate-rev1", "gate-rev2", "calibrate", "gate-u", "gate-lambda0-n4", "gate-lambda0-n32",
                 "gate-lambda0-compare-n4"} and not result.get("passed"):
        raise SystemExit(4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
