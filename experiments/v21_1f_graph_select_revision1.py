#!/usr/bin/env python3
"""Revision 1: task/N-generalized v2.1.1f graph selector evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/robomimic/v21e/graph_select"
OUT = BASE / "revision1"
DIAG = ROOT / "outputs/robomimic/v21e/selection_ood_diag"
SUPPORT = ROOT / "outputs/robomimic/v21e/support_penalty"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
SEEDS = [1000, 1049]
LAMBDA = 1.0
RHO = 0.5
EXPECTED = {
    "square": {
        "subset": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
        "critic": "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3",
        "rows": 48_765,
    },
    "can": {
        "subset": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
        "critic": "d6acadb290f87cd5c2e1f2bd4fbfe9578820a55e5e486fbde5b1c57927e7ce80",
        "rows": 34_402,
    },
}
sys.path.insert(0, str(ROOT / "third_party/dqc"))
sys.path.insert(1, str(ROOT / "third_party/qc"))
sys.path.insert(2, str(ROOT / "third_party/fql"))
sys.path.insert(3, str(ROOT / "experiments"))


def _prior():
    import v21e_small_n as prior
    return prior


def _base():
    import v21_1f_graph_select as base
    return base


def _write(path: Path, value: dict, *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(f"refusing to overwrite {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _ancestor(repo: Path, commit: str) -> bool:
    return subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"],
        check=False,
    ).returncode == 0


def _gpu_compute() -> dict:
    p = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return {"exit_code": p.returncode,
            "rows": [line.strip() for line in p.stdout.splitlines() if line.strip()],
            "stderr": p.stderr.strip()}


def _memmap_paths(task: str) -> tuple[Path, dict]:
    meta_path = DIAG / f"subset_memmap/{task}/metadata.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return meta_path, metadata


def _graph_dir(task: str) -> Path:
    return ROOT / f"outputs/robomimic/{task}_mh/v21b/graph"


def _run_g0() -> dict:
    import v21e_checkpoint_protocol as protocol

    repos = {
        "root": (ROOT, "quasi_develop"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    states = {}
    for key, (repo, expected_branch) in repos.items():
        branch = _git(repo, "branch", "--show-current")
        head = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
        states[key] = {"path": str(repo), "branch": branch, "head": head,
                       "dirty": dirty, "branch_passed": branch == expected_branch,
                       "clean_passed": not dirty}
    pointers = {}
    for path, key in (("third_party/qc", "qc"), ("third_party/fql", "fql"),
                      ("third_party/dqc", "dqc")):
        pointer = _git(ROOT, "rev-parse", f"HEAD:{path}")
        pointers[path] = {"root_pointer": pointer, "worktree_head": states[key]["head"],
                          "passed": pointer == states[key]["head"]}
    old_gate_path = BASE / "gates.json"
    old_gates = json.loads(old_gate_path.read_text()) if old_gate_path.is_file() else {}
    old_g1 = old_gates.get("G1", {})
    old_g2 = old_gates.get("G2", {})
    old_square_g0 = old_gates.get("G0", {})
    gpu = _gpu_compute()
    task_rows = {}
    source_files = [
        ROOT / "outputs/robomimic/v21e/report_metrics.json",
        ROOT / "outputs/robomimic/v21e/final/can.json",
        ROOT / "outputs/robomimic/v21e/final/square.json",
        ROOT / "outputs/robomimic/v21e/small_n/eval_can.json",
        ROOT / "outputs/robomimic/v21e/small_n/eval_square.json",
        ROOT / "outputs/robomimic/v21e/gc_select/final_can.json",
        ROOT / "outputs/robomimic/v21e/gc_select/final_square.json",
        SUPPORT / "calib_rev1.json",
        DIAG / "gates.json", DIAG / "summary.json",
        DIAG / "metrics_can.json", DIAG / "metrics_square.json",
    ]
    required_files = {str(path): path.is_file() for path in source_files}
    for task, expected in EXPECTED.items():
        subset = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
        memmap_path, metadata = _memmap_paths(task)
        run_dir = protocol._run_dir(task, "GRAPH")
        graph = _graph_dir(task)
        checkpoints = {str(step): (run_dir / f"params_{step}.pkl").is_file() for step in STEPS}
        memmap_files = metadata.get("files", {})
        memmap_checks = {
            name: Path(memmap_files.get(name, "")).is_file()
            for name in ("observations", "actions", "action_chunks")
        }
        graph_files = {name: graph / name for name in (
            "cost_steps.npy", "graph_adv_weights.npy", "geometry_observations.npy")}
        graph_shapes = {}
        for name, path in graph_files.items():
            if path.is_file():
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                graph_shapes[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            else:
                graph_shapes[name] = {"exists": False}
        subset_hash = _sha256(subset) if subset.is_file() else None
        task_rows[task] = {
            "subset_path": str(subset), "subset_sha256": subset_hash,
            "expected_subset_sha256": expected["subset"],
            "subset_passed": subset_hash == expected["subset"],
            "rows_expected": expected["rows"], "memmap_metadata_path": str(memmap_path),
            "memmap_rows": metadata.get("rows"), "memmap_source_sha256": metadata.get("source_sha256"),
            "memmap_file_checks": memmap_checks,
            "memmap_passed": (metadata.get("rows") == expected["rows"]
                              and metadata.get("source_sha256") == expected["subset"]
                              and all(memmap_checks.values())),
            "run_dir": str(run_dir), "checkpoints": checkpoints,
            "checkpoints_passed": all(checkpoints.values()),
            "critic_sha256_expected": expected["critic"],
            "graph_paths": {name: str(path) for name, path in graph_files.items()},
            "graph_shapes": graph_shapes,
        }
        expected_shapes = {
            "cost_steps.npy": [expected["rows"]],
            "graph_adv_weights.npy": [expected["rows"]],
            "geometry_observations.npy": [expected["rows"], 23],
        }
        task_rows[task]["graph_passed"] = all(
            graph_shapes[name].get("shape") == shape for name, shape in expected_shapes.items())
        task_rows[task]["passed"] = bool(
            task_rows[task]["subset_passed"] and task_rows[task]["memmap_passed"]
            and task_rows[task]["checkpoints_passed"] and task_rows[task]["graph_passed"])

    calib_path = SUPPORT / "calib_rev1.json"
    calib = json.loads(calib_path.read_text()) if calib_path.is_file() else {}
    tau_square = float(calib.get("tau", -1))
    square_calib_passed = tau_square == 6.207466411590575 and calib.get("used_lambda") == 1.0
    # G1 is reused from the first execution; it is intentionally not executed again.
    ancestry = {
        "root_contains_dc27495": _ancestor(ROOT, "dc27495"),
        "dqc_contains_978f34a": _ancestor(ROOT / "third_party/dqc", "978f34a"),
        "dqc_contains_f9ba3c7": _ancestor(ROOT / "third_party/dqc", "f9ba3c7"),
        "qc_contains_d2d6234": _ancestor(ROOT / "third_party/qc", "d2d6234"),
        "fql_exact_e8cd16e": states["fql"]["head"] == "e8cd16eb490332924dfa2492097219f181765933",
    }
    prechecks = {
        "repositories_clean_and_branches": all(x["clean_passed"] and x["branch_passed"] for x in states.values()),
        "submodule_pointers_match": all(x["passed"] for x in pointers.values()),
        "required_ancestry": all(ancestry.values()),
        "no_gpu_compute_processes_before_gate": gpu["exit_code"] == 0 and not gpu["rows"],
        "required_existing_jsons": all(required_files.values()),
        "square_first_run_g0_passed": bool(old_square_g0.get("passed")),
        "first_run_g1_reused_passed": bool(old_g1.get("passed")),
        "square_first_run_g2_reused_passed": bool(old_g2.get("passed")),
        "square_and_can_inputs": all(row["passed"] for row in task_rows.values()),
        "square_calibration": square_calib_passed,
    }
    # Restore both task critics and verify their parameter-tree hashes, without evaluation.
    restored = {}
    if all(prechecks.values()):
        import gc
        import jax
        import v21e_small_n as prior
        for task in ("square", "can"):
            ctx = prior._task_context(task)
            agent, critic_hash = prior._restore_actor_and_critic(task, ctx, 50_000)
            restored[task] = {"actual_sha256": critic_hash,
                              "expected_sha256": EXPECTED[task]["critic"],
                              "passed": critic_hash == EXPECTED[task]["critic"]}
            del agent, ctx
            jax.clear_caches()
            gc.collect()
    else:
        restored = {task: {"attempted": False, "passed": False} for task in EXPECTED}
    checks = {
        **prechecks,
        "restored_critic_hashes": all(row["passed"] for row in restored.values()),
    }
    result = {
        "stage": "v2.1.1f revision1 G0", "synchronization": "completed; no updates required",
        "repositories": states, "submodule_pointers": pointers, "ancestry": ancestry,
        "gpu_compute_processes_before_gate": gpu, "required_existing_jsons": required_files,
        "first_run_square_G0": old_square_g0, "first_run_G1_reused": old_g1,
        "first_run_square_G2_reused": old_g2,
        "tasks": task_rows, "square_calibration": {"path": str(calib_path), "tau": tau_square,
                                                      "used_lambda": calib.get("used_lambda"),
                                                      "passed": square_calib_passed},
        "restored_critics": restored, "checks": checks,
        "passed": all(checks.values()),
    }
    _write(OUT / "gates_revision1.json", result, replace=(OUT / "gates_revision1.json").exists())
    return result


def _load_task_memmaps(task: str):
    from scipy.spatial import cKDTree

    metadata_path, metadata = _memmap_paths(task)
    if not metadata:
        raise FileNotFoundError(metadata_path)
    observations = np.load(metadata["files"]["observations"], mmap_mode="r", allow_pickle=False)
    chunks = np.load(metadata["files"]["action_chunks"], mmap_mode="r", allow_pickle=False)
    obs_mean = np.asarray(metadata["observation_mean"], dtype=np.float64)
    obs_std = np.asarray(metadata["observation_std"], dtype=np.float64)
    action_std = np.asarray(metadata["action_chunk_std_35d"], dtype=np.float64)
    obs_z = (np.asarray(observations, dtype=np.float64) - obs_mean) / obs_std
    tree = cKDTree(obs_z, compact_nodes=True, balanced_tree=True)
    return metadata_path, metadata, observations, chunks, action_std, obs_z, tree


def _self_u_distribution(task: str, metadata: dict, obs_mm, chunks_mm,
                         action_std: np.ndarray, obs_z: np.ndarray) -> np.ndarray:
    import h5py
    from scipy.spatial import cKDTree

    subset = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
    with h5py.File(subset, "r") as h5:
        data = h5["data"]
        names = sorted(data.keys(), key=lambda name: int(name.split("_")[-1]))
        lengths = [int(data[name].attrs["num_samples"]) for name in names]
    if names != metadata.get("demo_order") or sum(lengths) != len(obs_mm):
        raise RuntimeError(f"{task}: subset demo order / row count differs from v2.1.1d memmap")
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
            stop = min(start + 64, length)
            references = np.asarray(chunks_mm[refs_idx[start:stop]], dtype=np.float64)
            candidates = np.asarray(chunks_mm[own[start:stop]], dtype=np.float64)
            delta = (candidates[:, None, :] - references) / action_std
            output[cursor + start:cursor + stop] = np.sqrt(np.sum(delta * delta, axis=-1)).min(axis=1).astype(np.float32)
        cursor += length
    return output


def _run_prepare_can() -> dict:
    g0_path = OUT / "gates_revision1.json"
    g0 = json.loads(g0_path.read_text()) if g0_path.is_file() else {}
    if not g0.get("passed"):
        raise RuntimeError("revision1 G0 missing or failed")
    metadata_path, metadata, obs_mm, chunks, action_std, obs_z, _ = _load_task_memmaps("can")
    self_u = _self_u_distribution("can", metadata, obs_mm, chunks, action_std, obs_z)
    percentiles = np.percentile(self_u.astype(np.float64), [50, 90, 99])
    calib = {
        "task": "can", "subset_sha256": EXPECTED["can"]["subset"],
        "memmap_metadata": str(metadata_path), "self_u_definition": "row action chunk vs 16 nearest observations outside same demo",
        "self_u_count": int(len(self_u)), "tau": float(percentiles[1]),
        "self_u_p50": float(percentiles[0]), "self_u_p90": float(percentiles[1]),
        "self_u_p99": float(percentiles[2]), "used_lambda": LAMBDA,
    }
    calib_path = BASE / "calib_can.json"
    if calib_path.exists():
        previous = json.loads(calib_path.read_text())
        if previous != calib:
            raise ValueError(f"existing Can calibration does not match recomputation: {calib_path}")
        calib["reused"] = True
    else:
        _write(calib_path, calib)
        calib["reused"] = False

    import v21e_small_n as prior
    context = prior._task_context("can")
    dataset_obs = np.asarray(context["data"].observations, dtype=np.float32)
    graph_dir = _graph_dir("can")
    graph_obs = np.load(graph_dir / "geometry_observations.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(graph_dir / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(graph_dir / "graph_adv_weights.npy", mmap_mode="r", allow_pickle=False)
    row_errors = {
        "memmap_vs_loader": float(np.max(np.abs(np.asarray(obs_mm, dtype=np.float32).astype(np.float64)
                                                   - dataset_obs.astype(np.float64)))),
        "memmap_vs_graph": float(np.max(np.abs(np.asarray(obs_mm, dtype=np.float32).astype(np.float64)
                                                  - np.asarray(graph_obs, dtype=np.float32).astype(np.float64)))),
        "loader_vs_graph": float(np.max(np.abs(dataset_obs.astype(np.float64)
                                                 - np.asarray(graph_obs, dtype=np.float32).astype(np.float64)))),
    }
    offsets = np.asarray(context["data"].demo_offsets, dtype=np.int64)
    base = _base()
    advantage, end_rows = base._advantages_by_row(offsets, costs)
    positive = np.asarray(weights) > 0
    errors = np.abs(advantage[positive] - 5.0 * np.log(np.asarray(weights[positive], dtype=np.float64)))
    g2 = {
        "rows": int(len(obs_mm)), "memmap_shape": list(obs_mm.shape),
        "loader_shape": list(dataset_obs.shape), "graph_shape": list(graph_obs.shape),
        "cost_rows": int(len(costs)), "weight_rows": int(len(weights)),
        "row_max_abs_errors": row_errors,
        "row_alignment_passed": all(value == 0.0 for value in row_errors.values()),
        "positive_weight_rows": int(np.count_nonzero(positive)),
        "advantage_weight_max_abs_error": float(errors.max()) if errors.size else None,
        "advantage_weight_tolerance": 1e-3,
        "advantage_weight_passed": bool(errors.size and errors.max() <= 1e-3),
        "demo_count": int(len(offsets) - 1), "end_row_first_last": [int(end_rows[0]), int(end_rows[-1])],
    }
    g2["passed"] = bool(
        g2["row_alignment_passed"] and g2["advantage_weight_passed"]
        and len(obs_mm) == len(dataset_obs) == len(graph_obs) == len(costs) == len(weights) == EXPECTED["can"]["rows"]
    )
    _write(OUT / "can_preparation.json", {"calibration": calib, "G2_Can": g2,
                                           "passed": bool(g2["passed"])}, replace=True)
    _write(OUT / "gates_can.json", {"G0": g0["passed"], "G1_reused": True,
                                    "G2_Can": g2, "passed": bool(g0["passed"] and g0.get("first_run_G1_reused", {}).get("passed") and g2["passed"])}, replace=True)
    return {"calibration": calib, "G2_Can": g2,
            "passed": bool(g0["passed"] and g2["passed"])}


def _candidate_support(query_obs: np.ndarray, proposals: np.ndarray, metadata: dict,
                       chunks_mm, action_std: np.ndarray, tree) -> tuple[np.ndarray, np.ndarray]:
    return _base()._candidate_support(query_obs, proposals, metadata=metadata,
                                      chunks_mm=chunks_mm, action_std=action_std, tree=tree)


def _choose(vprime: np.ndarray, support: np.ndarray, advantage: np.ndarray,
            proposals: np.ndarray, previous: np.ndarray | None, m: int,
            tau_limit: float) -> tuple[int, str]:
    top = np.argsort(-vprime, kind="stable")[:m]
    eligible = [int(i) for i in top if support[i] <= tau_limit]
    if not eligible:
        return int(top[int(np.argmax(vprime[top]))]), "a"
    best_adv = max(float(advantage[i]) for i in eligible)
    tied = [i for i in eligible if abs(float(advantage[i]) - best_adv) < 1e-6]
    if len(tied) == 1:
        return tied[0], "b"
    if previous is None:
        return int(tied[int(np.argmax(vprime[tied]))]), "d"
    time = np.arange(11, dtype=np.float64)
    weights = np.power(RHO, time)
    losses = {
        i: float(np.sum(weights[:, None] * (
            proposals[i, :77].reshape(11, 7) - previous[35:112].reshape(11, 7)
        ) ** 2)) for i in tied
    }
    return min(tied, key=lambda i: (losses[i], i)), "c"


class _Policy:
    def __init__(self, agent, tracker, support_context: dict, task: str, count: int, tau: float):
        self.agent, self.tracker, self.context = agent, tracker, support_context
        self.task, self.count, self.tau = task, int(count), float(tau)
        self.m = max(2, self.count // 4)
        self.records = []
        self.previous = None
        self.previous_episode = None

    def sample_actions(self, observations, goals=None, seed=None, best_of_n_override=None):
        import jax
        import jax.numpy as jnp
        from scipy.special import expit

        count = self.count if best_of_n_override is None else int(best_of_n_override)
        if count != self.count:
            raise ValueError(f"expected N={self.count}, got {count}")
        _, prefixes, scores, _, proposals = self.agent.sample_actions_with_scores_and_proposals(
            observations, goals=goals, seed=seed, best_of_n_override=count)
        prefixes = np.asarray(jax.device_get(prefixes), dtype=np.float32).reshape(count, 35)
        scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(count)
        proposals = np.asarray(jax.device_get(proposals), dtype=np.float32).reshape(count, 112)
        if self.previous_episode != self.tracker.episode_index:
            self.previous = None
            self.previous_episode = int(self.tracker.episode_index)
        observation = _base()._flatten_obs(observations)
        support, nearest = _candidate_support(
            observation, proposals, self.context["metadata"], self.context["chunks"],
            self.context["action_std"], self.context["tree"])
        advantage = self.context["advantages"][nearest].astype(np.float32)
        vprime = (expit(scores.astype(np.float64))
                  - LAMBDA * np.maximum(0.0, support.astype(np.float64) - self.tau)).astype(np.float32)
        selected, stage = _choose(vprime, support, advantage, proposals,
                                  self.previous, self.m, self.tau)
        baseline = int(np.argmax(vprime))
        percentile = float(np.mean(support <= support[selected]) * 100.0)
        self.records.append({
            "episode_index": int(self.tracker.episode_index),
            "episode_step": int(self.tracker.step_index),
            "observation": observation.astype(np.float32), "candidate_prefixes": prefixes,
            "candidate_proposals": proposals, "candidate_scores": scores,
            "candidate_u": support, "candidate_vprime": vprime,
            "nearest_demo_row": nearest.astype(np.int32), "candidate_graph_advantage": advantage,
            "selected_index": selected, "selection_stage": stage,
            "lambda_rule_selected_index": baseline, "selected_u_percentile": percentile,
        })
        self.previous = proposals[selected].copy()
        return jnp.asarray(prefixes[selected])


def _evaluation_path(task: str, step: int, count: int) -> tuple[Path, Path]:
    stem = f"actor_{step:06d}_n{count}"
    base = OUT / "evaluations" / task / stem
    return base.with_suffix(".json"), base.with_suffix(".npz")


def _valid_eval(path: Path, task: str, step: int, count: int, tau: float) -> dict | None:
    if not path.is_file():
        return None
    row = json.loads(path.read_text())
    valid = (row.get("task") == task and int(row.get("checkpoint_step", -1)) == step
             and int(row.get("critic_checkpoint_step", -1)) == 300_000
             and row.get("critic_sha256") == EXPECTED[task]["critic"]
             and int(row.get("n", -1)) == count and int(row.get("m", -1)) == max(2, count // 4)
             and int(row.get("episodes", -1)) == 50 and row.get("reset_seeds") == SEEDS
             and float(row.get("lambda", -1)) == LAMBDA and float(row.get("tau", -1)) == tau)
    return row if valid else None


def _run_eval(task: str, count: int, step: int) -> dict:
    import jax
    from utils.evaluation import evaluate, flatten
    from utils.robomimic import make_robomimic_env

    if task == "square":
        old_gate_path = BASE / "gates.json"
        old = json.loads(old_gate_path.read_text())
        if not old.get("G1", {}).get("passed") or not old.get("G2", {}).get("passed"):
            raise RuntimeError("Square first-run G1/G2 gate is missing or failed")
        g0 = json.loads((OUT / "gates_revision1.json").read_text())
        tau = float(json.loads((SUPPORT / "calib_rev1.json").read_text())["tau"])
    else:
        gates = json.loads((OUT / "gates_can.json").read_text())
        if not gates.get("passed"):
            raise RuntimeError("Can G0/G1/G2_Can gate is missing or failed")
        tau = float(json.loads((BASE / "calib_can.json").read_text())["tau"])
    json_path, npz_path = _evaluation_path(task, step, count)
    existing = _valid_eval(json_path, task, step, count, tau)
    if existing is not None and npz_path.is_file():
        return {**existing, "reused": True}
    if json_path.exists() or npz_path.exists():
        raise FileExistsError(f"partial or mismatched evaluation exists: {json_path}")

    prior = _prior()
    context = prior._task_context(task)
    agent, critic_hash = prior._restore_actor_and_critic(task, context, step)
    if critic_hash != EXPECTED[task]["critic"]:
        raise RuntimeError(f"{task} critic hash mismatch: {critic_hash}")
    metadata_path, metadata, observations, chunks, action_std, obs_z, tree = _load_task_memmaps(task)
    costs = np.load(_graph_dir(task) / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    advantages, end_rows = _base()._advantages_by_row(np.asarray(context["data"].demo_offsets), costs)
    support_context = {"metadata": metadata, "observations": observations, "chunks": chunks,
                       "action_std": action_std, "obs_z": obs_z, "tree": tree,
                       "advantages": advantages, "end_rows": end_rows}
    subset = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
    tracker = _base()._Tracker(make_robomimic_env(
        task, seed=0, dataset_type="mh", dataset_path=str(subset)))
    policy = _Policy(agent, tracker, support_context, task, count, tau)
    try:
        np.random.seed(0)
        metrics, trajectories, _ = evaluate(
            agent=policy, agent_name=context["config"]["agent_name"], env=tracker,
            goal_conditioned=False, num_eval_episodes=50, num_video_episodes=0,
            action_dim=int(context["data"].actions.shape[-1]), action_chunk_eval_size=None,
            best_of_n_override=count, reset_seed_start=SEEDS[0],
            report_success_episode_length_p50=True)
    finally:
        tracker.close()
    success = []
    length = []
    for trajectory in trajectories:
        info = trajectory["info"][-1] if trajectory.get("info") else {}
        success.append(float(flatten(info).get("success", 0.0)) > 0.0)
        length.append(len(trajectory["action"]))
    success = np.asarray(success, dtype=np.bool_)
    length = np.asarray(length, dtype=np.int32)
    if len(success) != 50 or len(policy.records) == 0:
        raise RuntimeError(f"{task} step={step} N={count}: incomplete evaluation")
    records = policy.records
    arrays = {
        "episode_index": np.asarray([r["episode_index"] for r in records], dtype=np.int16),
        "episode_step": np.asarray([r["episode_step"] for r in records], dtype=np.int16),
        "decision_observation": np.stack([r["observation"] for r in records]).astype(np.float32),
        "candidate_prefixes": np.stack([r["candidate_prefixes"] for r in records]).astype(np.float32),
        "candidate_proposals": np.stack([r["candidate_proposals"] for r in records]).astype(np.float32),
        "candidate_scores": np.stack([r["candidate_scores"] for r in records]).astype(np.float32),
        "candidate_u": np.stack([r["candidate_u"] for r in records]).astype(np.float32),
        "candidate_vprime": np.stack([r["candidate_vprime"] for r in records]).astype(np.float32),
        "nearest_demo_row": np.stack([r["nearest_demo_row"] for r in records]).astype(np.int32),
        "candidate_graph_advantage": np.stack([r["candidate_graph_advantage"] for r in records]).astype(np.float32),
        "selected_index": np.asarray([r["selected_index"] for r in records], dtype=np.int16),
        "selection_stage": np.asarray([r["selection_stage"] for r in records], dtype="U1"),
        "lambda_rule_selected_index": np.asarray([r["lambda_rule_selected_index"] for r in records], dtype=np.int16),
        "selected_u_percentile": np.asarray([r["selected_u_percentile"] for r in records], dtype=np.float32),
        "episode_success": success, "episode_length": length,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with npz_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    result = {
        "task": task, "checkpoint_step": int(step), "critic_checkpoint_step": 300_000,
        "critic_sha256": critic_hash, "n": count, "m": max(2, count // 4),
        "episodes": 50, "reset_seeds": SEEDS, "lambda": LAMBDA, "tau": tau,
        "decisions": len(records), "successes": int(success.sum()),
        "success_rate": float(success.mean()),
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
        "episode_log_path": str(npz_path), "memmap_metadata": str(metadata_path), "reused": False,
    }
    _write(json_path, result)
    del policy, agent, context
    jax.clear_caches()
    return result


def _validate_source(row: dict, task: str, step: int, n: int, *, critic=True) -> bool:
    ok = (row.get("task") == task and int(row.get("checkpoint_step", -1)) == step
          and int(row.get("n", -1)) == n and int(row.get("episodes", -1)) == 50
          and row.get("reset_seeds") == SEEDS)
    if critic:
        ok = ok and int(row.get("critic_checkpoint_step", -1)) == 300_000
        ok = ok and row.get("critic_sha256") == EXPECTED[task]["critic"]
    return bool(ok)


def _existing_rows(task: str, column: str) -> dict[int, dict]:
    root = ROOT / "outputs/robomimic/v21e"
    rows: dict[int, dict] = {}
    if column == "bc":
        data = json.loads((root / f"final/{task}.json").read_text())
        source = data["runs"]["BC"]["evaluations"].get("1", [])
        for row in source:
            step = int(row["checkpoint_step"])
            if _validate_source(row, task, step, 1, critic=False):
                rows[step] = row
    elif column == "gsr":
        data = json.loads((root / f"final/{task}.json").read_text())
        source = data["runs"]["GRAPH"]["evaluations"].get("1", [])
        for row in source:
            step = int(row["checkpoint_step"])
            if _validate_source(row, task, step, 1, critic=False):
                rows[step] = row
    elif column in {"old4", "old8"}:
        n = int(column[-1])
        data = json.loads((root / f"small_n/eval_{task}.json").read_text())
        for row in data.get("evaluations", []):
            step = int(row["checkpoint_step"])
            if int(row.get("n", -1)) == n and _validate_source(row, task, step, n):
                rows[step] = row
        gcpath = root / f"gc_select/final_{task}.json"
        gc = json.loads(gcpath.read_text())
        for row in gc.get("evaluations", []):
            step = int(row["checkpoint_step"])
            if int(row.get("n", -1)) == n and _validate_source(row, task, step, n):
                rows[step] = row
    elif column == "old32":
        data = json.loads((root / f"final/{task}.json").read_text())
        for row in data["runs"]["GRAPH"]["evaluations"].get("32", []):
            step = int(row["checkpoint_step"])
            if _validate_source(row, task, step, 32):
                rows[step] = row
        gcpath = root / f"gc_select/final_{task}.json"
        gc = json.loads(gcpath.read_text())
        for row in gc.get("evaluations", []):
            step = int(row["checkpoint_step"])
            if int(row.get("n", -1)) == 32 and _validate_source(row, task, step, 32):
                rows[step] = row
    elif column.startswith("lambda"):
        n = int(column.removeprefix("lambda"))
        if task != "square":
            return rows
        # step is the first token for these source records, so enumerate checkpoints instead.
        for step in STEPS:
            path = SUPPORT / "evaluations/square" / f"actor_{step:06d}_n{n}.json"
            if path.is_file():
                row = json.loads(path.read_text())
                tau = float(json.loads((SUPPORT / "calib_rev1.json").read_text())["tau"])
                if (_validate_source(row, task, step, n) and row.get("lambda") == 1.0
                        and float(row.get("tau", -1)) == tau):
                    rows[step] = row
    return rows


def _new_rows(task: str, count: int, *, square_n32_first_run=False) -> dict[int, dict]:
    rows = {}
    if square_n32_first_run:
        for step in STEPS:
            path = BASE / "evaluations/square" / f"actor_{step:06d}_n32.json"
            if path.is_file():
                row = json.loads(path.read_text())
                if _validate_source(row, "square", step, 32) and row.get("lambda") == 1.0:
                    rows[step] = row
        return rows
    tau = float(json.loads((SUPPORT / "calib_rev1.json").read_text())["tau"]) if task == "square" else float(json.loads((BASE / "calib_can.json").read_text())["tau"])
    for step in STEPS:
        jp, npz = _evaluation_path(task, step, count)
        row = _valid_eval(jp, task, step, count, tau)
        if row is not None and npz.is_file():
            rows[step] = row
    return rows


def _cell(row: dict | None, source: str) -> dict | None:
    if row is None:
        return None
    return {"success_rate": float(row["success_rate"]),
            "success_episode_length_p50": row.get("success_episode_length_p50"),
            "source": source}


def _column_summary(rows_by_step: dict[int, dict]) -> dict:
    all_cells = [(step, row) for step, row in sorted(rows_by_step.items())]
    late_cells = [(step, row) for step, row in all_cells if step >= 100_000]
    def means(cells):
        return {
            "available_cells": len(cells),
            "mean_success_rate": float(np.mean([float(row["success_rate"]) for _, row in cells])) if cells else None,
            "mean_success_episode_length_p50": float(np.mean([
                float(row["success_episode_length_p50"]) for _, row in cells
                if row.get("success_episode_length_p50") is not None])) if any(
                    row.get("success_episode_length_p50") is not None for _, row in cells) else None,
        }
    best = max(all_cells, key=lambda x: (float(x[1]["success_rate"]), x[0])) if all_cells else None
    return {"all_checkpoints": means(all_cells), "checkpoints_100k_300k": means(late_cells),
            "highest_success": ({"checkpoint_step": int(best[0]), **_cell(best[1], "existing/new")}
                                if best else None)}


def _selection_metrics(task: str, count: int, rows: dict[int, dict]) -> dict:
    result = {}
    for step in STEPS:
        if step not in rows:
            continue
        _, npz_path = _evaluation_path(task, step, count)
        if task == "square" and count == 32 and not npz_path.is_file():
            npz_path = BASE / "evaluations/square" / f"actor_{step:06d}_n32.npz"
        with np.load(npz_path, allow_pickle=False) as data:
            stages = data["selection_stage"].astype("U1")
            episodes = np.asarray(data["episode_index"], dtype=np.int64)
            success = np.asarray(data["episode_success"], dtype=np.bool_)[episodes]
            selected = np.asarray(data["selected_index"], dtype=np.int64)
            baseline = np.asarray(data["lambda_rule_selected_index"], dtype=np.int64)
            adv = np.asarray(data["candidate_graph_advantage"], dtype=np.float64)
            u = np.asarray(data["candidate_u"], dtype=np.float64)
            selected_adv = adv[np.arange(len(selected)), selected]
            selected_u = u[np.arange(len(selected)), selected]
            pct = np.asarray(data["selected_u_percentile"], dtype=np.float64)
        groups = {"all": np.ones(len(stages), dtype=np.bool_), "success": success, "failure": ~success}
        metrics = {}
        for name, mask in groups.items():
            n = int(mask.sum())
            metrics[name] = {
                "decisions": n,
                "stage_fraction": {s: float(np.mean(stages[mask] == s)) if n else None for s in ("a", "b", "c", "d")},
                "different_from_lambda1_fraction": float(np.mean(selected[mask] != baseline[mask])) if n else None,
                "selected_advantage_mean": float(np.mean(selected_adv[mask])) if n else None,
                "selected_advantage_zero_fraction": float(np.mean(np.abs(selected_adv[mask]) <= 1e-6)) if n else None,
                "selected_u_mean": float(np.mean(selected_u[mask])) if n else None,
                "selected_u_percentile_mean": float(np.mean(pct[mask])) if n else None,
                "selected_u_top10_fraction": float(np.mean(pct[mask] >= 90.0)) if n else None,
            }
        result[str(step)] = metrics
    return result


def _run_summary() -> dict:
    gates = json.loads((OUT / "gates_revision1.json").read_text())
    if not gates.get("passed"):
        raise RuntimeError("revision1 G0 failed")
    can_gate_path = OUT / "gates_can.json"
    can_gate = json.loads(can_gate_path.read_text()) if can_gate_path.is_file() else {}
    if not can_gate.get("passed"):
        raise RuntimeError("Can preparation gate missing or failed")
    outputs = {}
    for task in ("square", "can"):
        if task == "square":
            columns = {
                "BC N=1 existing": _existing_rows(task, "bc"),
                "GSR N=1 existing": _existing_rows(task, "gsr"),
                "Graph Critic N=32 existing": _existing_rows(task, "old32"),
                "Graph Critic λ=1 N=4": _existing_rows(task, "lambda4"),
                "Graph Critic λ=1 N=8": _existing_rows(task, "lambda8"),
                "Graph Critic λ=1 N=32": _existing_rows(task, "lambda32"),
                "Graph selection N=4": _new_rows(task, 4),
                "Graph selection N=8": _new_rows(task, 8),
                "Graph selection N=32": _new_rows(task, 32, square_n32_first_run=True),
            }
        else:
            columns = {
                "BC N=1 existing": _existing_rows(task, "bc"),
                "GSR N=1 existing": _existing_rows(task, "gsr"),
                "Graph Critic N=4 existing": _existing_rows(task, "old4"),
                "Graph Critic N=8 existing": _existing_rows(task, "old8"),
                "Graph Critic N=32 existing": _existing_rows(task, "old32"),
                "Graph selection N=4": _new_rows(task, 4),
                "Graph selection N=8": _new_rows(task, 8),
                "Graph selection N=32": _new_rows(task, 32),
            }
        table = []
        for step in STEPS:
            table.append({"checkpoint_step": step, **{
                col: _cell(rows.get(step), "existing" if "existing" in col or "λ=1" in col
                           else "graph_select_revision1") for col, rows in columns.items()}})
        aggregates = {col: _column_summary(rows) for col, rows in columns.items()}
        selection = {}
        for count in ((4, 8) if task == "square" else (4, 8, 32)):
            selection[str(count)] = _selection_metrics(task, count, _new_rows(task, count))
        if task == "square":
            # N=32 graph selection is the unchanged first execution with M=8.
            selection["32"] = _selection_metrics(task, 32, _new_rows(task, 32, square_n32_first_run=True))
        outputs[task] = {"columns": list(columns), "checkpoint_rows": table,
                         "aggregates": aggregates, "selection_metrics": selection}
    result = {
        "revision": 1, "selection": {"lambda": 1.0, "rho": 0.5,
            "tau_square": float(json.loads((SUPPORT / "calib_rev1.json").read_text())["tau"]),
            "tau_can": float(json.loads((BASE / "calib_can.json").read_text())["tau"]),
            "m_by_n": {"4": 2, "8": 2, "32": 8}},
        "tasks": outputs, "gates_passed": True,
    }
    _write(OUT / "summary_revision1.json", result, replace=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate-g0", "prepare-can", "summary")
                        + tuple(f"eval-{task}-n{n}-{step}" for task, counts in
                                (("square", (8, 4)), ("can", (32, 8, 4)))
                                for n in counts for step in STEPS))
    parser.add_argument("--task", choices=("square", "can"))
    parser.add_argument("--n", type=int)
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    if args.stage == "gate-g0":
        result = _run_g0()
    elif args.stage == "prepare-can":
        result = _run_prepare_can()
    elif args.stage == "summary":
        result = _run_summary()
    else:
        task = args.task
        count = args.n
        step = args.step
        if not task or not count or not step:
            _, task, ntext, steptext = args.stage.split("-")
            count, step = int(ntext.removeprefix("n")), int(steptext)
        result = _run_eval(task, count, step)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("passed", True) else 4


if __name__ == "__main__":
    raise SystemExit(main())
