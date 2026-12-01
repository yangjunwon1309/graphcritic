#!/usr/bin/env python3
"""v2.1.1f Square graph-and-backward-consistency candidate selection."""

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
OUT = ROOT / "outputs/robomimic/v21e/graph_select"
DIAG = ROOT / "outputs/robomimic/v21e/selection_ood_diag"
SUPPORT = ROOT / "outputs/robomimic/v21e/support_penalty"
GRAPH = ROOT / "outputs/robomimic/square_mh/v21b/graph"
SUBSET = ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"
MEMMAP_META = DIAG / "subset_memmap/square/metadata.json"
EXPECTED_SUBSET = "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515"
EXPECTED_CRITIC = "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3"
EXPECTED_QC = "d2d6234"
EXPECTED_DQC_BASE = "978f34a"
EXPECTED_FQL = "e8cd16eb490332924dfa2492097219f181765933"
EXPECTED_ROOT_ANCESTOR = "dc27495"
EXPECTED_DQC_NEW = "f9ba3c7"
TAU = 6.207466411590575
LAMBDA = 1.0
RHO = 0.5
COUNT = 32
M = 8
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
EVAL_SEEDS = [1000, 1049]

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


def _write(path: Path, value: dict, *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(f"refusing to overwrite {path}")
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _ancestor(repo: Path, commit: str) -> bool:
    return subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"],
        check=False,
    ).returncode == 0


def _gpu_compute_processes() -> dict:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return {"exit_code": result.returncode, "rows": rows}


def _prior():
    import v21e_small_n as prior
    return prior


def _write_gate_part(name: str, result: dict) -> dict:
    path = OUT / "gates.json"
    gates = json.loads(path.read_text()) if path.is_file() else {}
    gates[name] = result
    gate_names = ("G0", "G1", "G2")
    gates["passed"] = all(gates.get(key, {}).get("passed", False) for key in gate_names)
    _write(path, gates, replace=path.exists())
    return gates


def run_g0() -> dict:
    prior = _prior()
    repos = {
        "root": (ROOT, "quasi_develop"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    repo_state = {}
    for key, (repo, branch) in repos.items():
        branch_actual = _git(repo, "branch", "--show-current")
        head = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
        repo_state[key] = {
            "path": str(repo), "branch_expected": branch or "detached",
            "branch_actual": branch_actual, "head": head, "dirty": dirty,
            "branch_passed": branch_actual == branch, "clean_passed": not dirty,
        }
    pointers = {}
    for path, key in (("third_party/qc", "qc"), ("third_party/fql", "fql"),
                      ("third_party/dqc", "dqc")):
        root_pointer = _git(ROOT, "rev-parse", f"HEAD:{path}")
        pointers[path] = {"root_pointer": root_pointer, "worktree_head": repo_state[key]["head"],
                          "passed": root_pointer == repo_state[key]["head"]}

    subset_hash = _sha256(SUBSET) if SUBSET.is_file() else None
    metadata = json.loads(MEMMAP_META.read_text()) if MEMMAP_META.is_file() else {}
    run_dir = prior._run_dir("square")
    checkpoints = {str(step): (run_dir / f"params_{step}.pkl").is_file() for step in STEPS}
    required_json = {
        str(path): path.is_file() for path in (
            ROOT / "outputs/robomimic/v21e/report_metrics.json",
            ROOT / "outputs/robomimic/v21e/final/square.json",
            ROOT / "outputs/robomimic/v21e/small_n/eval_square.json",
            ROOT / "outputs/robomimic/v21e/gc_select/final_square.json",
            ROOT / "outputs/robomimic/v21e/selection_ood_diag/gates.json",
            ROOT / "outputs/robomimic/v21e/selection_ood_diag/summary.json",
            ROOT / "outputs/robomimic/v21e/selection_ood_diag/metrics_square.json",
            MEMMAP_META,
            SUPPORT / "calib_rev1.json",
        )
    }
    diag_records = []
    metrics_path = DIAG / "metrics_square.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        for row in metrics.get("evaluations", []):
            eval_id = row.get("evaluation", {}).get("id", "")
            replay = DIAG / "replays/square" / f"{eval_id}.npz"
            diag_records.append({"id": eval_id, "replay_path": str(replay),
                                 "replay_exists": replay.is_file(),
                                 "decisions": row.get("decisions")})
    calib_path = SUPPORT / "calib_rev1.json"
    calib = json.loads(calib_path.read_text()) if calib_path.is_file() else {}
    graph_files = {
        name: GRAPH / name for name in ("cost_steps.npy", "graph_adv_weights.npy",
                                       "geometry_observations.npy")
    }
    graph_inventory = {name: {"path": str(path), "exists": path.is_file()}
                       for name, path in graph_files.items()}
    if all(path.is_file() for path in graph_files.values()):
        for name, path in graph_files.items():
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            graph_inventory[name]["shape"] = list(arr.shape)
            graph_inventory[name]["dtype"] = str(arr.dtype)

    repo_checks = all(x["branch_passed"] and x["clean_passed"] for x in repo_state.values())
    pointer_checks = all(x["passed"] for x in pointers.values())
    ancestry = {
        "root_contains_dc27495": _ancestor(ROOT, EXPECTED_ROOT_ANCESTOR),
        "dqc_contains_978f34a": _ancestor(ROOT / "third_party/dqc", EXPECTED_DQC_BASE),
        "dqc_contains_new_function_commit": _ancestor(ROOT / "third_party/dqc", EXPECTED_DQC_NEW),
        "qc_contains_d2d6234": _ancestor(ROOT / "third_party/qc", EXPECTED_QC),
        "fql_exact_e8cd16e": repo_state["fql"]["head"] == EXPECTED_FQL,
    }
    gpu = _gpu_compute_processes()
    calib_passed = (calib.get("revision") == 1 and calib.get("tau") == TAU
                    and calib.get("used_lambda") == 1.0)
    memmap_files = metadata.get("files", {})
    memmap_passed = (
        metadata.get("source_sha256") == EXPECTED_SUBSET and metadata.get("rows") == 48_765
        and all(Path(memmap_files.get(k, "")).is_file()
                for k in ("observations", "actions", "action_chunks"))
    )
    graph_passed = all(x["exists"] for x in graph_inventory.values())
    if graph_passed:
        graph_passed = (
            graph_inventory["cost_steps.npy"]["shape"] == [48_765]
            and graph_inventory["graph_adv_weights.npy"]["shape"] == [48_765]
            and graph_inventory["geometry_observations.npy"]["shape"] == [48_765, 23]
        )
    inputs_passed = (
        subset_hash == EXPECTED_SUBSET and all(checkpoints.values())
        and all(required_json.values()) and metadata.get("rows") == 48_765
        and metadata.get("source_sha256") == EXPECTED_SUBSET
        and len(diag_records) == 9 and all(row["replay_exists"] for row in diag_records)
        and calib_passed and memmap_passed and graph_passed
    )
    restored = {"attempted": False, "passed": False}
    if inputs_passed:
        context = prior._task_context("square")
        _, critic_hash = prior._restore_actor_and_critic("square", context, 50_000)
        restored = {"attempted": True, "expected_sha256": EXPECTED_CRITIC,
                    "actual_sha256": critic_hash, "passed": critic_hash == EXPECTED_CRITIC}
        del context
    checks = {
        "repositories_clean_and_branches": repo_checks,
        "submodule_pointers_match": pointer_checks,
        "required_ancestry": all(ancestry.values()),
        "no_gpu_compute_processes": gpu["exit_code"] == 0 and not gpu["rows"],
        "subset_and_checkpoint_inventory": subset_hash == EXPECTED_SUBSET and all(checkpoints.values()),
        "v211d_and_v21e_inputs": all(required_json.values()) and len(diag_records) == 9
            and all(row["replay_exists"] for row in diag_records),
        "calibration": calib_passed,
        "memmap_and_graph_inventory": memmap_passed and graph_passed,
        "restored_critic_hash": restored["passed"],
    }
    result = {
        "stage": "v2.1.1f G0 start and data gate", "repositories": repo_state,
        "submodule_pointers": pointers, "ancestry": ancestry, "gpu_compute_processes": gpu,
        "subset": {"path": str(SUBSET), "sha256": subset_hash,
                   "expected_sha256": EXPECTED_SUBSET, "passed": subset_hash == EXPECTED_SUBSET},
        "graph_run_dir": str(run_dir), "actor_checkpoints": checkpoints,
        "critic_sha256_expected": EXPECTED_CRITIC, "restored_critic": restored,
        "required_jsons": required_json, "v211d_records": diag_records,
        "memmap_metadata": {"path": str(MEMMAP_META), "rows": metadata.get("rows"),
                            "source_sha256": metadata.get("source_sha256"),
                            "passed": memmap_passed},
        "calibration": {"path": str(calib_path), "tau": calib.get("tau"),
                        "used_lambda": calib.get("used_lambda"), "passed": calib_passed},
        "graph_inventory": graph_inventory, "checks": checks,
        "passed": all(checks.values()),
    }
    _write_gate_part("G0", result)
    return result


def _require_gate(name: str) -> dict:
    gates_path = OUT / "gates.json"
    if not gates_path.is_file():
        raise FileNotFoundError(f"G0 gate missing: {gates_path}")
    gates = json.loads(gates_path.read_text())
    if not gates.get(name, {}).get("passed"):
        raise RuntimeError(f"{name} gate is missing or failed")
    return gates


def run_g1() -> dict:
    _require_gate("G0")
    import jax
    from jax import numpy as jnp

    prior = _prior()
    context = prior._task_context("square")
    agent, critic_hash = prior._restore_actor_and_critic("square", context, 50_000)
    metrics = json.loads((DIAG / "metrics_square.json").read_text())
    cases = []
    max_errors = {"selected": 0.0, "prefix": 0.0, "score": 0.0, "proposal_prefix": 0.0}
    index_equal = True
    for case_idx, row in enumerate(metrics["evaluations"][:8]):
        eval_id = row["evaluation"]["id"]
        replay_path = DIAG / "replays/square" / f"{eval_id}.npz"
        with np.load(replay_path, allow_pickle=False) as replay:
            obs = np.asarray(replay["decision_observations"][0], dtype=np.float32)
        obs_jax = jnp.asarray(obs)
        key = jax.random.PRNGKey(case_idx + 1)
        old = agent.sample_actions_with_scores(
            obs_jax, seed=key, best_of_n_override=COUNT
        )
        new = agent.sample_actions_with_scores_and_proposals(
            obs_jax, seed=key, best_of_n_override=COUNT
        )
        old_selected, old_prefix, old_scores, old_idx = [np.asarray(jax.device_get(x)) for x in old]
        new_selected, new_prefix, new_scores, new_idx, proposals = [
            np.asarray(jax.device_get(x)) for x in new
        ]
        proposal_prefix = proposals[..., :35]
        errors = {
            "selected": float(np.max(np.abs(old_selected.astype(np.float64) - new_selected.astype(np.float64)))),
            "prefix": float(np.max(np.abs(old_prefix.astype(np.float64) - new_prefix.astype(np.float64)))),
            "score": float(np.max(np.abs(old_scores.astype(np.float64) - new_scores.astype(np.float64)))),
            "proposal_prefix": float(np.max(np.abs(new_prefix.astype(np.float64) - proposal_prefix.astype(np.float64)))),
        }
        for name, error in errors.items():
            max_errors[name] = max(max_errors[name], error)
        index_case_equal = np.array_equal(old_idx, new_idx)
        index_equal = index_equal and index_case_equal
        cases.append({"case": case_idx, "source_eval": eval_id,
                      "source_decision_index": 0, "key": [int(x) for x in np.asarray(key)],
                      "errors": errors, "indices_equal": index_case_equal,
                      "proposal_shape": list(proposals.shape),
                      "prefix_shape": list(new_prefix.shape)})
    passed = index_equal and all(error <= 1e-6 for error in max_errors.values())
    result = {"gate": "G1", "cases": cases, "max_abs_errors": max_errors,
              "all_indices_equal": index_equal, "tolerance": 1e-6, "passed": passed}
    _write_gate_part("G1", result)
    del agent, context
    jax.clear_caches()
    return result


def _load_support_arrays():
    from scipy.spatial import cKDTree

    metadata = json.loads(MEMMAP_META.read_text())
    observations = np.load(metadata["files"]["observations"], mmap_mode="r", allow_pickle=False)
    action_chunks = np.load(metadata["files"]["action_chunks"], mmap_mode="r", allow_pickle=False)
    obs_mean = np.asarray(metadata["observation_mean"], dtype=np.float64)
    obs_std = np.asarray(metadata["observation_std"], dtype=np.float64)
    action_std = np.asarray(metadata["action_chunk_std_35d"], dtype=np.float64)
    obs_z = (np.asarray(observations, dtype=np.float64) - obs_mean) / obs_std
    tree = cKDTree(obs_z, compact_nodes=True, balanced_tree=True)
    return metadata, observations, action_chunks, action_std, obs_z, tree


def _advantages_by_row(offsets: np.ndarray, costs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_count = int(len(costs))
    row = np.arange(row_count, dtype=np.int64)
    ends = np.empty(row_count, dtype=np.int64)
    for start, stop in zip(offsets[:-1], offsets[1:]):
        ends[int(start):int(stop)] = int(stop) - 1
    end_row = np.minimum(row + 5, ends)
    cost64 = np.asarray(costs, dtype=np.float64)
    advantage = cost64 - ((end_row - row).astype(np.float64) + cost64[end_row])
    return advantage, end_row


def run_g2() -> dict:
    _require_gate("G1")
    import v21e_small_n as prior

    metadata, obs_mm, _, _, _, _ = _load_support_arrays()
    context = prior._task_context("square")
    # _task_context returns an adapter with the QC-ordered observation rows.
    data = context["data"]
    dataset_obs = np.asarray(data.observations, dtype=np.float32)
    graph_obs = np.load(GRAPH / "geometry_observations.npy", mmap_mode="r", allow_pickle=False)
    row_errors = {
        "subset_memmap_vs_dataset": float(np.max(np.abs(
            np.asarray(obs_mm, dtype=np.float32).astype(np.float64) - dataset_obs.astype(np.float64)
        ))),
        "subset_memmap_vs_graph": float(np.max(np.abs(
            np.asarray(obs_mm, dtype=np.float32).astype(np.float64)
            - np.asarray(graph_obs, dtype=np.float32).astype(np.float64)
        ))),
        "dataset_vs_graph": float(np.max(np.abs(
            dataset_obs.astype(np.float64) - np.asarray(graph_obs, dtype=np.float32).astype(np.float64)
        ))),
    }
    offsets = np.asarray(data.demo_offsets, dtype=np.int64)
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(GRAPH / "graph_adv_weights.npy", mmap_mode="r", allow_pickle=False)
    advantages, end_rows = _advantages_by_row(offsets, costs)
    positive = np.asarray(weights) > 0.0
    weight_adv_error = np.abs(advantages[positive] - 5.0 * np.log(np.asarray(weights[positive], dtype=np.float64)))
    result = {
        "gate": "G2", "rows": int(len(obs_mm)),
        "subset_memmap_shape": list(obs_mm.shape), "dataset_observations_shape": list(dataset_obs.shape),
        "graph_observations_shape": list(graph_obs.shape), "cost_rows": int(len(costs)),
        "weight_rows": int(len(weights)), "row_max_abs_errors": row_errors,
        "row_alignment_passed": all(value == 0.0 for value in row_errors.values()),
        "positive_weight_rows": int(np.count_nonzero(positive)),
        "advantage_weight_max_abs_error": float(weight_adv_error.max()) if weight_adv_error.size else None,
        "advantage_weight_tolerance": 1e-3,
        "advantage_weight_passed": bool(weight_adv_error.size and weight_adv_error.max() <= 1e-3),
        "demo_count": int(len(offsets) - 1), "row_end_first_last": [int(end_rows[0]), int(end_rows[-1])],
    }
    result["passed"] = bool(result["row_alignment_passed"] and result["advantage_weight_passed"]
                             and len(costs) == len(obs_mm) == len(weights) == 48_765
                             and metadata.get("rows") == 48_765)
    _write_gate_part("G2", result)
    return result


def _candidate_support(query_obs: np.ndarray, proposals: np.ndarray, *, metadata: dict,
                       chunks_mm, action_std: np.ndarray, tree) -> tuple[np.ndarray, np.ndarray]:
    query_obs = np.asarray(query_obs, dtype=np.float64).reshape(1, 23)
    proposals = np.asarray(proposals, dtype=np.float64)
    if proposals.ndim != 2 or proposals.shape[1] != 112:
        raise ValueError(f"expected N x 112 proposals, got {proposals.shape}")
    candidate_prefix = proposals[:, :35]
    mean = np.asarray(metadata["observation_mean"], dtype=np.float64)
    std = np.asarray(metadata["observation_std"], dtype=np.float64)
    query_z = (query_obs - mean) / std
    _, neighbors = tree.query(query_z, k=16, workers=1)
    neighbors = np.asarray(neighbors, dtype=np.int64).reshape(-1)
    references = np.asarray(chunks_mm[neighbors], dtype=np.float64)
    delta = (candidate_prefix[:, None, :] - references[None, :, :]) / action_std
    distances = np.sqrt(np.sum(delta * delta, axis=-1))
    nearest_order = np.argmin(distances, axis=1)
    nearest_rows = neighbors[nearest_order]
    return distances[np.arange(len(proposals)), nearest_order].astype(np.float32), nearest_rows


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
        return np.concatenate([
            np.asarray(value[key], dtype=np.float32).reshape(-1)
            for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
        ])
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _choose(vprime: np.ndarray, support: np.ndarray, advantage: np.ndarray,
            proposals: np.ndarray, previous: np.ndarray | None) -> tuple[int, str]:
    top = np.argsort(-vprime, kind="stable")[:M]
    eligible = [int(i) for i in top if support[i] <= TAU]
    if not eligible:
        return int(top[int(np.argmax(vprime[top]))]), "a"
    best_adv = max(float(advantage[i]) for i in eligible)
    tied = [i for i in eligible if abs(float(advantage[i]) - best_adv) < 1e-6]
    if len(tied) == 1:
        return tied[0], "b"
    if previous is not None:
        tau = np.arange(11, dtype=np.float64)
        weights = np.power(RHO, tau)
        losses = {
            i: float(np.sum(weights[:, None] * (proposals[i, :77].reshape(11, 7)
                  - previous[35:112].reshape(11, 7)) ** 2))
            for i in tied
        }
        return min(tied, key=lambda i: (losses[i], i)), "c"
    return int(tied[int(np.argmax(vprime[tied]))]), "d"


class _GraphPolicy:
    def __init__(self, agent, tracker, support_context):
        self.agent = agent
        self.tracker = tracker
        self.context = support_context
        self.records = []
        self.previous_proposal: np.ndarray | None = None
        self.previous_episode_index: int | None = None

    def sample_actions(self, observations, goals=None, seed=None, best_of_n_override=None):
        import jax

        count = COUNT if best_of_n_override is None else int(best_of_n_override)
        if count != COUNT:
            raise ValueError(f"v2.1.1f only supports N={COUNT}")
        _, prefixes, scores, old_indices, proposals = self.agent.sample_actions_with_scores_and_proposals(
            observations, goals=goals, seed=seed, best_of_n_override=count
        )
        prefixes = np.asarray(jax.device_get(prefixes), dtype=np.float32).reshape(count, 35)
        scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(count)
        proposals = np.asarray(jax.device_get(proposals), dtype=np.float32).reshape(count, 112)
        if self.previous_episode_index != self.tracker.episode_index:
            self.previous_proposal = None
            self.previous_episode_index = int(self.tracker.episode_index)
        observation = _flatten_obs(observations)
        support, nearest = _candidate_support(
            observation, proposals, metadata=self.context["metadata"],
            chunks_mm=self.context["action_chunks"], action_std=self.context["action_std"],
            tree=self.context["tree"],
        )
        advantage = self.context["advantages"][nearest].astype(np.float32)
        from scipy.special import expit

        vprime = (expit(scores.astype(np.float64))
                  - LAMBDA * np.maximum(0.0, support.astype(np.float64) - TAU)).astype(np.float32)
        selected, stage = _choose(vprime, support, advantage, proposals,
                                  self.previous_proposal)
        lambda_selected = int(np.argmax(vprime))
        selected_u_percentile = float(np.mean(support <= support[selected]) * 100.0)
        self.records.append({
            "episode_index": int(self.tracker.episode_index),
            "episode_step": int(self.tracker.step_index),
            "observation": observation.astype(np.float32),
            "candidate_prefixes": prefixes,
            "candidate_proposals": proposals,
            "candidate_scores": scores,
            "candidate_u": support,
            "candidate_vprime": vprime,
            "nearest_demo_row": nearest,
            "candidate_graph_advantage": advantage,
            "selected_index": selected,
            "selection_stage": stage,
            "lambda_rule_selected_index": lambda_selected,
            "selected_u_percentile": selected_u_percentile,
        })
        self.previous_proposal = proposals[selected].copy()
        return prefixes[selected]


def _evaluation_path(step: int) -> tuple[Path, Path]:
    base = OUT / "evaluations/square" / f"actor_{step:06d}_n32"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def _valid_eval_json(path: Path, step: int) -> dict | None:
    if not path.is_file():
        return None
    row = json.loads(path.read_text())
    valid = (
        row.get("task") == "square" and int(row.get("checkpoint_step", -1)) == step
        and int(row.get("critic_checkpoint_step", -1)) == 300_000
        and row.get("critic_sha256") == EXPECTED_CRITIC
        and int(row.get("n", -1)) == COUNT and int(row.get("episodes", -1)) == 50
        and row.get("reset_seeds") == EVAL_SEEDS and float(row.get("lambda", -1)) == LAMBDA
        and float(row.get("tau", -1)) == TAU
    )
    return row if valid else None


def _do_eval(step: int) -> dict:
    import jax
    from utils.evaluation import evaluate, flatten
    from utils.robomimic import make_robomimic_env

    json_path, npz_path = _evaluation_path(step)
    existing = _valid_eval_json(json_path, step)
    if existing is not None and npz_path.is_file():
        return {**existing, "reused": True}
    if json_path.exists() or npz_path.exists():
        raise FileExistsError(f"partial or mismatched output exists for step {step}; refusing overwrite")
    prior = _prior()
    context = prior._task_context("square")
    agent, critic_hash = prior._restore_actor_and_critic("square", context, step)
    if critic_hash != EXPECTED_CRITIC:
        raise RuntimeError(f"restored 300k critic hash mismatch: {critic_hash}")
    metadata, observations, action_chunks, action_std, obs_z, tree = _load_support_arrays()
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    advantages, end_rows = _advantages_by_row(np.asarray(context["data"].demo_offsets), costs)
    support_context = {"metadata": metadata, "observations": observations,
                       "action_chunks": action_chunks, "action_std": action_std,
                       "obs_z": obs_z, "tree": tree, "advantages": advantages,
                       "end_rows": end_rows}
    env0 = make_robomimic_env(
        "square", seed=0, dataset_type="mh", dataset_path=str(SUBSET)
    )
    env = _Tracker(env0)
    policy = _GraphPolicy(agent, env, support_context)
    try:
        np.random.seed(0)
        metrics, trajectories, _ = evaluate(
            agent=policy, agent_name=context["config"]["agent_name"], env=env,
            goal_conditioned=False, num_eval_episodes=50, num_video_episodes=0,
            action_dim=int(context["data"].actions.shape[-1]), action_chunk_eval_size=None,
            best_of_n_override=COUNT, reset_seed_start=EVAL_SEEDS[0],
            report_success_episode_length_p50=True,
        )
    finally:
        env.close()
    successes, lengths = [], []
    for trajectory in trajectories:
        info = trajectory["info"][-1] if trajectory.get("info") else {}
        successes.append(float(flatten(info).get("success", 0.0)) > 0.0)
        lengths.append(len(trajectory["action"]))
    success_array = np.asarray(successes, dtype=np.bool_)
    length_array = np.asarray(lengths, dtype=np.int32)
    if len(success_array) != 50 or len(policy.records) == 0:
        raise RuntimeError("evaluation did not complete 50 episodes or decisions")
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
        "episode_success": success_array,
        "episode_length": length_array,
    }
    OUT_DIR = json_path.parent
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with npz_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    result = {
        "task": "square", "checkpoint_step": int(step), "critic_checkpoint_step": 300_000,
        "critic_sha256": critic_hash, "n": COUNT, "m": M, "episodes": 50,
        "reset_seeds": EVAL_SEEDS, "lambda": LAMBDA, "tau": TAU,
        "decisions": len(records), "successes": int(success_array.sum()),
        "success_rate": float(success_array.mean()),
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
        "episode_log_path": str(npz_path), "reused": False,
    }
    _write(json_path, result)
    del policy, agent, context
    jax.clear_caches()
    return result


def _source_eval(task: str, step: int, n: int, *, source: str) -> dict | None:
    if source == "v21e_final":
        path = ROOT / "outputs/robomimic/v21e/final/square.json"
        data = json.loads(path.read_text())
        rows = data["runs"]["GRAPH"]["evaluations"].get(str(n), [])
    elif source == "gc_select":
        path = ROOT / "outputs/robomimic/v21e/gc_select/final_square.json"
        data = json.loads(path.read_text())
        rows = data.get("evaluations", [])
    elif source in ("support_penalty",):
        path = SUPPORT / "evaluations/square" / f"actor_{step:06d}_n{n}.json"
        if not path.is_file():
            return None
        row = json.loads(path.read_text())
        valid = (row.get("task") == "square" and int(row.get("checkpoint_step", -1)) == step
                 and int(row.get("critic_checkpoint_step", -1)) == 300_000
                 and row.get("critic_sha256") == EXPECTED_CRITIC
                 and int(row.get("n", -1)) == n and int(row.get("episodes", -1)) == 50
                 and row.get("reset_seeds") == EVAL_SEEDS and row.get("lambda") == 1.0
                 and row.get("tau") == TAU)
        if valid:
            return row
        raise ValueError(f"invalid support-penalty source row: {path}")
    else:
        raise ValueError(source)
    matches = [row for row in rows if int(row.get("checkpoint_step", -1)) == step
               and int(row.get("n", -1)) == n]
    if len(matches) != 1:
        return None
    row = matches[0]
    if source == "v21e_final":
        valid = (row.get("task") == "square" and int(row.get("episodes", 0)) == 50
                 and row.get("reset_seeds") == EVAL_SEEDS)
    else:
        valid = (data.get("task") == "square" and int(data.get("episodes", 0)) == 50
                 and data.get("reset_seeds") == EVAL_SEEDS
                 and int(data.get("critic_checkpoint_step", -1)) == 300_000
                 and data.get("critic_sha256") == EXPECTED_CRITIC)
    if not valid:
        raise ValueError(f"invalid existing evaluation source: {path}")
    return row


def _cell(row: dict | None, source: str | None = None) -> dict | None:
    if row is None:
        return None
    return {"success_rate": float(row["success_rate"]),
            "success_episode_length_p50": row.get("success_episode_length_p50"),
            "source": source or row.get("episode_log_path", "new")}


def _summary() -> dict:
    _require_gate("G2")
    rows = []
    columns = ("N=1 existing", "N=4 λ=1", "N=8 λ=1", "N=32 existing",
               "N=32 λ=1", "N=32 graph selection")
    for step in STEPS:
        n1 = _source_eval("square", step, 1, source="v21e_final")
        n4 = _source_eval("square", step, 4, source="support_penalty")
        n8 = _source_eval("square", step, 8, source="support_penalty")
        n32_old = _source_eval("square", step, 32, source="v21e_final")
        if n32_old is None:
            n32_old = _source_eval("square", step, 32, source="gc_select")
        n32_penalty = _source_eval("square", step, 32, source="support_penalty")
        eval_json, _ = _evaluation_path(step)
        n32_graph = _valid_eval_json(eval_json, step)
        if n32_graph is None:
            raise FileNotFoundError(f"new graph-selection evaluation missing/invalid: {eval_json}")
        row = {
            "checkpoint_step": step,
            columns[0]: _cell(n1, "v21e/final/square.json"),
            columns[1]: _cell(n4, f"support_penalty/evaluations/square/actor_{step:06d}_n4.json"),
            columns[2]: _cell(n8, f"support_penalty/evaluations/square/actor_{step:06d}_n8.json"),
            columns[3]: _cell(n32_old, "v21e/final/square.json or gc_select/final_square.json"),
            columns[4]: _cell(n32_penalty, f"support_penalty/evaluations/square/actor_{step:06d}_n32.json"),
            columns[5]: _cell(n32_graph, str(eval_json)),
        }
        rows.append(row)
    means = {}
    for column in columns:
        cells = [(row["checkpoint_step"], row[column]) for row in rows if row[column] is not None]
        if not cells:
            means[column] = {"available_cells": 0, "mean_success_rate": None,
                             "mean_success_episode_length_p50": None, "best": None}
            continue
        best_step, best_cell = max(cells, key=lambda pair: (pair[1]["success_rate"], pair[0]))
        means[column] = {
            "available_cells": len(cells),
            "mean_success_rate": float(np.mean([cell["success_rate"] for _, cell in cells])),
            "mean_success_episode_length_p50": float(np.mean([
                float(cell["success_episode_length_p50"]) for _, cell in cells
                if cell.get("success_episode_length_p50") is not None
            ])) if any(cell.get("success_episode_length_p50") is not None for _, cell in cells) else None,
            "best": {"checkpoint_step": int(best_step), **best_cell},
        }
    selection = {}
    for step in STEPS:
        path, npz_path = _evaluation_path(step)
        with np.load(npz_path, allow_pickle=False) as record:
            stages = record["selection_stage"].astype("U1")
            episode_idx = np.asarray(record["episode_index"], dtype=np.int64)
            successes = np.asarray(record["episode_success"], dtype=np.bool_)
            episode_success = successes[episode_idx]
            selected = np.asarray(record["selected_index"], dtype=np.int64)
            baseline = np.asarray(record["lambda_rule_selected_index"], dtype=np.int64)
            cand_a = np.asarray(record["candidate_graph_advantage"], dtype=np.float64)
            cand_u = np.asarray(record["candidate_u"], dtype=np.float64)
            selected_a = cand_a[np.arange(len(selected)), selected]
            selected_u = cand_u[np.arange(len(selected)), selected]
            selected_pct = np.asarray(record["selected_u_percentile"], dtype=np.float64)
        groups = {"all": np.ones(len(stages), dtype=np.bool_),
                  "success": episode_success,
                  "failure": ~episode_success}
        group_metrics = {}
        for group, mask in groups.items():
            count = int(mask.sum())
            group_metrics[group] = {
                "decisions": count,
                "stage_fraction": {stage: float(np.mean(stages[mask] == stage)) if count else None
                                   for stage in ("a", "b", "c", "d")},
                "different_from_lambda_rule_fraction": float(np.mean(selected[mask] != baseline[mask])) if count else None,
                "selected_graph_advantage_mean": float(np.mean(selected_a[mask])) if count else None,
                "selected_graph_advantage_zero_fraction": float(np.mean(np.abs(selected_a[mask]) <= 1e-6)) if count else None,
                "selected_u_mean": float(np.mean(selected_u[mask])) if count else None,
                "selected_u_percentile_mean": float(np.mean(selected_pct[mask])) if count else None,
                "selected_u_top10_fraction": float(np.mean(selected_pct[mask] >= 90.0)) if count else None,
            }
        selection[str(step)] = group_metrics
    result = {
        "task": "square", "selection": {"n": COUNT, "m": M, "lambda": LAMBDA,
                                         "tau": TAU, "rho": RHO},
        "checkpoint_columns": list(columns), "checkpoint_rows": rows,
        "column_means_and_best": means, "selection_metrics": selection,
        "evaluation_seeds": EVAL_SEEDS,
        "gates_passed": True,
    }
    _write(OUT / "summary.json", result, replace=(OUT / "summary.json").exists())
    return result


def main() -> int:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["gate-g0", "gate-g1", "gate-g2", "eval-50000",
                                          "eval-100000", "eval-150000", "eval-200000",
                                          "eval-250000", "eval-300000", "summary"])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output
    if args.stage == "gate-g0":
        result = run_g0()
    elif args.stage == "gate-g1":
        result = run_g1()
    elif args.stage == "gate-g2":
        result = run_g2()
    elif args.stage == "summary":
        result = _summary()
    else:
        step = int(args.stage.removeprefix("eval-"))
        result = _do_eval(step)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("passed", True) else 4


if __name__ == "__main__":
    raise SystemExit(main())
