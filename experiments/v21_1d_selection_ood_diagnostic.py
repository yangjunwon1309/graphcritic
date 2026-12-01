#!/usr/bin/env python3
"""Offline replay and candidate-support diagnostics for existing v2.1e records."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/v21e/selection_ood_diag"
DQC = ROOT / "third_party/dqc"
sys.path.insert(0, str(DQC))
sys.path.insert(1, str(ROOT / "third_party/qc"))
sys.path.insert(2, str(ROOT / "third_party/fql"))
sys.path.insert(3, str(ROOT / "experiments"))

EXPECTED = {
    "can": {
        "subset_sha256": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
        "critic_sha256": "d6acadb290f87cd5c2e1f2bd4fbfe9578820a55e5e486fbde5b1c57927e7ce80",
    },
    "square": {
        "subset_sha256": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
        "critic_sha256": "4af38cf4102c758d3743c42192b1dc36903ef09acaecc3ae79a3c579439efea3",
    },
}
PREIMPLEMENTATION_HEAD = "9e3cebeaf219441d24b22efc9faec6e94d37fd3b"


def _evaluation_specs() -> list[dict]:
    rows = []

    def add(task: str, source: str, step: int, n: int, seed_start: int, seed_end: int, hard=False):
        if source == "small_n":
            base = ROOT / "outputs/robomimic/v21e/small_n/evaluations"
            phase = "final"
            path = base / task / f"actor_{step:06d}_n{n}"
        else:
            base = ROOT / "outputs/robomimic/v21e/gc_select/evaluations"
            phase = "final" if seed_start == 1000 else "screen"
            stem = f"actor_{step:06d}_n{n}"
            path = base / task / phase / stem
        rows.append({
            "task": task, "source": source, "step": step, "n": n,
            "seed_start": seed_start, "seed_end": seed_end,
            "hard": hard, "id": f"{task}_{phase}_{step}_n{n}",
            "json_path": str(path.with_suffix(".json")),
            "npz_path": str(path.with_suffix(".npz")),
        })

    # Required hard input: Square 150k final, N=4/8/32.
    for n in (4, 8, 32):
        add("square", "gc_select", 150_000, n, 1000, 1049, hard=True)
    # Optional existing small-N final evaluations named by the request.
    for task, steps in (("square", (50_000, 100_000)), ("can", (50_000,))):
        for step in steps:
            for n in (4, 8):
                add(task, "small_n", step, n, 1000, 1049)
    # Optional existing N=32 screens named by the request.
    for task, steps in (("square", (50_000, 100_000)), ("can", (50_000,))):
        for step in steps:
            add(task, "gc_select", step, 32, 0, 49)
    return rows


EVALUATIONS = _evaluation_specs()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic output: {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _running_experiment_processes() -> list[dict]:
    import psutil

    found = []
    markers = ("experiments/", "train.py", "v21e", "v21t", "rollout", "evaluate")
    ignored = {os.getpid()}
    try:
        ignored.update(parent.pid for parent in psutil.Process().parents())
    except psutil.Error:
        pass
    for proc in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        try:
            info = proc.info
            exe = (info.get("exe") or info.get("name") or "").lower()
            cmd = " ".join(info.get("cmdline") or []).lower()
            if ("python" in exe or "pixi" in exe) and any(token in cmd for token in markers):
                if int(info.get("pid", -1)) not in ignored:
                    found.append({"pid": info["pid"], "exe": info.get("exe"), "cmdline": info.get("cmdline")})
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return found


def _input_check(row: dict) -> dict:
    task, n, step = row["task"], int(row["n"]), int(row["step"])
    jp, npz_path = Path(row["json_path"]), Path(row["npz_path"])
    result = {**row, "present": jp.is_file() and npz_path.is_file()}
    if not result["present"]:
        result["passed"] = False
        result["reason"] = "missing JSON or NPZ"
        return result
    meta = json.loads(jp.read_text())
    expected = EXPECTED[task]
    checks = {
        "task": meta.get("task") == task,
        "checkpoint_step": int(meta.get("checkpoint_step", -1)) == step,
        "candidate_count": int(meta.get("n", -1)) == n,
        "episodes": int(meta.get("episodes", -1)) == 50,
        "critic_step": int(meta.get("critic_checkpoint_step", -1)) == 300_000,
        "critic_hash": meta.get("critic_sha256") == expected["critic_sha256"],
        "seed_interval": meta.get("reset_seeds") == [row["seed_start"], row["seed_end"]],
    }
    if "critic_hash_passed" in meta:
        checks["critic_hash_flag"] = bool(meta["critic_hash_passed"])
    with np.load(npz_path, allow_pickle=False) as data:
        required = {
            "episode_index", "episode_step", "candidate_actions", "candidate_scores",
            "selected_index", "episode_success", "episode_length",
        }
        checks["arrays"] = required.issubset(data.files)
        if checks["arrays"]:
            d = int(data["episode_index"].shape[0])
            checks["array_shapes"] = (
                data["episode_index"].shape == (d,)
                and data["episode_step"].shape == (d,)
                and data["candidate_actions"].shape == (d, n, 35)
                and data["candidate_scores"].shape == (d, n)
                and data["selected_index"].shape == (d,)
                and data["episode_success"].shape == (50,)
                and data["episode_length"].shape == (50,)
            )
            checks["episode_indices"] = (
                np.all((data["episode_index"] >= 0) & (data["episode_index"] < 50))
                and set(np.unique(data["episode_index"]).tolist()) == set(range(50))
            )
            checks["selected_indices"] = bool(np.all((data["selected_index"] >= 0) & (data["selected_index"] < n)))
            checks["lengths"] = bool(np.all(data["episode_length"] > 0))
    result.update({"metadata": meta, "checks": checks, "passed": all(checks.values())})
    return result


def _gpu_compute_apps() -> dict:
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True, capture_output=True, check=False,
    )
    return {"exit_code": proc.returncode, "rows": [x.strip() for x in proc.stdout.splitlines() if x.strip()],
            "stderr": proc.stderr.strip()}


def run_gate() -> dict:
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
        repo_rows[name] = {"path": str(repo), "branch": actual_branch, "head": head,
                           "expected_branch": branch or "detached", "dirty": dirty,
                           "branch_ok": actual_branch == branch,
                           "clean": not dirty}
    pointers = {}
    for path, name in (("third_party/qc", "qc"), ("third_party/fql", "fql"), ("third_party/dqc", "dqc")):
        pointer = _git(ROOT, "rev-parse", f"HEAD:{path}")
        pointers[path] = {"root_pointer": pointer, "worktree_head": repo_rows[name]["head"],
                          "matches": pointer == repo_rows[name]["head"]}
    ancestor = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "28768b3", "HEAD"], check=False
    ).returncode == 0
    gpu = _gpu_compute_apps()
    running = _running_experiment_processes()
    subsets = {}
    critic_source = {}
    gc_gate_path = ROOT / "outputs/robomimic/v21e/gc_select/gates.json"
    old_gate = json.loads(gc_gate_path.read_text()) if gc_gate_path.is_file() else {}
    for task, expected in EXPECTED.items():
        subset = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
        subset_hash = _sha256(subset) if subset.is_file() else None
        subsets[task] = {"path": str(subset), "sha256": subset_hash,
                         "expected_sha256": expected["subset_sha256"],
                         "passed": subset_hash == expected["subset_sha256"]}
        source = old_gate.get("restored_critics", {}).get(task, {})
        inventory = old_gate.get("inventory", {}).get(task, {})
        run_dir = Path(inventory.get("run_dir", ""))
        critic_file = run_dir / "params_300000.pkl"
        checkpoint_steps = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
        checkpoint_inventory = {
            str(step): (run_dir / f"params_{step}.pkl").is_file()
            for step in checkpoint_steps
        }
        critic_source[task] = {"source_gate": str(gc_gate_path),
                               "actual_sha256": source.get("actual_sha256"),
                               "expected_sha256": expected["critic_sha256"],
                               "critic_checkpoint_path": str(critic_file),
                               "critic_checkpoint_exists": critic_file.is_file(),
                               "critic_checkpoint_file_sha256": _sha256(critic_file) if critic_file.is_file() else None,
                               "all_graph_checkpoints": checkpoint_inventory,
                               "passed": source.get("actual_sha256") == expected["critic_sha256"]
                                        and bool(source.get("passed")) and critic_file.is_file()
                                        and all(checkpoint_inventory.values())}
    inputs = [_input_check(row) for row in EVALUATIONS]
    hard_inputs = [item for item in inputs if item["hard"]]
    optional = [item for item in inputs if not item["hard"]]
    passed = (
        all(row["clean"] and row["branch_ok"] for row in repo_rows.values())
        and all(item["matches"] for item in pointers.values())
        and ancestor and gpu["exit_code"] == 0 and not gpu["rows"]
        and not running and all(item["passed"] for item in subsets.values())
        and all(item["passed"] for item in critic_source.values())
        and all(item["passed"] for item in hard_inputs)
    )
    result = {
        "stage": "v2.1.1d input and start gate",
        "preimplementation_root_head": PREIMPLEMENTATION_HEAD,
        "repositories": repo_rows,
        "submodule_pointers": pointers,
        "root_contains_28768b3": ancestor,
        "gpu_compute_apps": gpu,
        "running_experiment_processes": running,
        "subsets": subsets,
        "critic_hashes": critic_source,
        "hard_inputs": hard_inputs,
        "optional_inputs": optional,
        "optional_missing": [x["id"] for x in optional if not x["present"]],
        "passed": bool(passed),
    }
    _write_json(OUT / "gates.json", result)
    return result


def _require_gate() -> dict:
    path = OUT / "gates.json"
    if not path.is_file():
        raise RuntimeError("input gate output is missing")
    gate = json.loads(path.read_text())
    if not gate.get("passed"):
        raise RuntimeError("input gate failed")
    return gate


def _subset_path(task: str) -> Path:
    return ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"


def _obs_from_flattened(observation: dict | np.ndarray) -> np.ndarray:
    if not isinstance(observation, dict):
        return np.asarray(observation, dtype=np.float32).reshape(-1)
    return np.concatenate([
        np.asarray(observation["robot0_eef_pos"], dtype=np.float32).reshape(-1),
        np.asarray(observation["robot0_eef_quat"], dtype=np.float32).reshape(-1),
        np.asarray(observation["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
        np.asarray(observation["object"], dtype=np.float32).reshape(-1),
    ])


def _replay_one(spec: dict, env) -> dict:
    source_path = Path(spec["npz_path"])
    with np.load(source_path, allow_pickle=False) as data:
        ep_idx = np.asarray(data["episode_index"], dtype=np.int64)
        ep_step = np.asarray(data["episode_step"], dtype=np.int64)
        actions = np.asarray(data["candidate_actions"], dtype=np.float32)
        selected = np.asarray(data["selected_index"], dtype=np.int64)
        expected_success = np.asarray(data["episode_success"], dtype=bool)
        expected_length = np.asarray(data["episode_length"], dtype=np.int64)
    observations = np.empty((len(ep_idx), 23), dtype=np.float32)
    observed = np.zeros(len(ep_idx), dtype=bool)
    episode_summaries = []
    outcomes_match = True
    for episode in range(50):
        idxs = np.flatnonzero(ep_idx == episode)
        idxs = idxs[np.argsort(ep_step[idxs], kind="stable")]
        obs, _ = env.reset(options={"seed": int(spec["seed_start"]) + episode})
        obs = _obs_from_flattened(obs)
        elapsed = 0
        success = False
        done = False
        for record_idx in idxs:
            if done:
                raise RuntimeError(f"{spec['id']} episode {episode}: recorded decision after termination")
            if int(ep_step[record_idx]) != elapsed:
                raise RuntimeError(
                    f"{spec['id']} episode {episode}: recorded step {ep_step[record_idx]} != replay step {elapsed}"
                )
            if obs.shape != (23,):
                raise RuntimeError(f"{spec['id']}: observation shape {obs.shape}, expected (23,)")
            observations[int(record_idx)] = obs
            observed[int(record_idx)] = True
            chosen = actions[record_idx, selected[record_idx]].reshape(5, 7)
            for action in chosen:
                obs_dict, reward, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
                obs = _obs_from_flattened(obs_dict)
                elapsed += 1
                success = success or bool((info or {}).get("success", False)) or float(reward) > 0
                done = bool(terminated or truncated)
                if done:
                    break
        if not done:
            # The recorded evaluator stops at its environment horizon; failure at that
            # horizon is terminal in the robomimic wrapper.
            raise RuntimeError(f"{spec['id']} episode {episode}: replay ended without environment termination")
        matched = bool(success) == bool(expected_success[episode]) and elapsed == int(expected_length[episode])
        outcomes_match = outcomes_match and matched
        episode_summaries.append({
            "episode_index": episode, "reset_seed": int(spec["seed_start"]) + episode,
            "replay_success": bool(success), "recorded_success": bool(expected_success[episode]),
            "replay_length": int(elapsed), "recorded_length": int(expected_length[episode]),
            "matched": bool(matched),
        })
    if not bool(np.all(observed)):
        raise RuntimeError(f"{spec['id']}: replay did not reconstruct every recorded decision observation")
    return {"observations": observations, "episodes": episode_summaries,
            "all_episodes_match": bool(outcomes_match),
            "decision_count": int(len(observations)),
            "replay_successes": int(sum(x["replay_success"] for x in episode_summaries))}


def run_replay(task: str) -> dict:
    _require_gate()
    from utils.robomimic import make_robomimic_env

    gate = json.loads((OUT / "gates.json").read_text())
    available = {row["id"] for row in gate["hard_inputs"] + gate["optional_inputs"] if row["present"]}
    rows = [row for row in EVALUATIONS if row["task"] == task and row["id"] in available]
    env = make_robomimic_env(task, seed=0, dataset_type="mh", dataset_path=str(_subset_path(task)))
    all_match = True
    output_rows = []
    try:
        for spec in rows:
            replay = _replay_one(spec, env)
            all_match = all_match and replay["all_episodes_match"]
            stem = OUT / "replays" / task / spec["id"]
            if stem.with_suffix(".npz").exists() or stem.with_suffix(".json").exists():
                raise FileExistsError(f"refusing to overwrite replay result for {spec['id']}")
            stem.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                stem.with_suffix(".npz"), decision_observations=replay.pop("observations"),
            )
            record = {"evaluation": spec, **replay}
            _write_json(stem.with_suffix(".json"), record)
            output_rows.append({"id": spec["id"], "matched": record["all_episodes_match"],
                                "decision_count": record["decision_count"],
                                "successes": record["replay_successes"],
                                "episodes": record["episodes"]})
            if not record["all_episodes_match"]:
                break
    finally:
        env.close()
    summary = {"task": task, "evaluations": output_rows,
               "all_episodes_match": all_match, "passed": all_match and len(output_rows) == len(rows)}
    _write_json(OUT / f"replay_{task}.json", summary)
    return summary


def _prepare_subset_memmaps(task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    import h5py

    task_dir = OUT / "subset_memmap" / task
    task_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: task_dir / f"{name}.npy" for name in ("observations", "actions", "action_chunks")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(f"subset memmap already exists; refusing to overwrite: {task_dir}")
    source = _subset_path(task)
    demos = []
    with h5py.File(source, "r") as h5:
        data = h5["data"]
        names = sorted(data.keys(), key=lambda name: int(name.split("_")[-1]))
        for name in names:
            demos.append((name, int(data[name].attrs["num_samples"])))
        total = sum(count for _, count in demos)
        obs_mm = np.lib.format.open_memmap(paths["observations"], mode="w+", dtype=np.float32,
                                           shape=(total, 23))
        action_mm = np.lib.format.open_memmap(paths["actions"], mode="w+", dtype=np.float32,
                                              shape=(total, 7))
        chunk_mm = np.lib.format.open_memmap(paths["action_chunks"], mode="w+", dtype=np.float32,
                                             shape=(total, 35))
        cursor = 0
        for name, count in demos:
            group = data[name]
            obs_group = group["obs"]
            flat_obs = np.concatenate([
                np.asarray(obs_group[key], dtype=np.float32)
                for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
            ], axis=-1)
            acts = np.asarray(group["actions"], dtype=np.float32)
            if flat_obs.shape != (count, 23) or acts.shape != (count, 7):
                raise RuntimeError(f"{task}/{name}: got obs {flat_obs.shape}, actions {acts.shape}")
            obs_mm[cursor:cursor + count] = flat_obs
            action_mm[cursor:cursor + count] = acts
            positions = np.arange(count, dtype=np.int64)[:, None]
            offsets = np.arange(5, dtype=np.int64)[None, :]
            action_idxs = np.minimum(positions + offsets, count - 1)
            chunk_mm[cursor:cursor + count] = acts[action_idxs].reshape(count, 35)
            cursor += count
        obs_mm.flush(); action_mm.flush(); chunk_mm.flush()
    obs_mean = np.asarray(obs_mm, dtype=np.float64).mean(axis=0)
    obs_std = np.asarray(obs_mm, dtype=np.float64).std(axis=0)
    action_std = np.asarray(chunk_mm, dtype=np.float64).std(axis=0)
    obs_std[obs_std < 1e-8] = 1.0
    action_std[action_std < 1e-8] = 1.0
    metadata = {
        "task": task, "source_path": str(source), "source_sha256": _sha256(source),
        "rows": int(len(obs_mm)), "demos": int(len(demos)),
        "demo_order": [name for name, _ in demos],
        "observation_feature_order": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"],
        "observation_mean": obs_mean.tolist(), "observation_std": obs_std.tolist(),
        "action_chunk_std_35d": action_std.tolist(),
        "action_chunk_rule": "five consecutive actions; indices clipped to each demo final action",
        "files": {name: str(path) for name, path in paths.items()},
    }
    _write_json(task_dir / "metadata.json", metadata)
    return obs_mm, action_mm, chunk_mm, metadata


def _correlation_rows(scores: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, int]:
    from scipy.stats import spearmanr

    result = np.full(scores.shape[0], np.nan, dtype=np.float64)
    valid = 0
    for i in range(scores.shape[0]):
        if np.ptp(scores[i]) == 0 or np.ptp(values[i]) == 0:
            continue
        corr = spearmanr(scores[i], values[i]).statistic
        if np.isfinite(corr):
            result[i] = float(corr)
            valid += 1
    return result, valid


def _group_metrics(mask: np.ndarray, ep_idx: np.ndarray, ep_success: np.ndarray,
                   scores: np.ndarray, u: np.ndarray, mismatch: np.ndarray,
                   selected: np.ndarray, score_u: np.ndarray,
                   score_gap: np.ndarray) -> dict:
    selected_u = u[np.arange(len(u)), selected]
    selected_gap = mismatch[np.arange(len(mismatch)), selected]
    percentile = 100.0 * np.mean(u <= selected_u[:, None], axis=1)
    selected_top10 = percentile >= 90.0
    return {
        "episodes": int(len(np.unique(ep_idx[mask]))),
        "decisions": int(mask.sum()),
        "selected_u_percentile_mean": float(np.mean(percentile[mask])) if mask.any() else None,
        "selected_u_mean": float(np.mean(selected_u[mask])) if mask.any() else None,
        "candidate_u_mean": float(np.mean(u[mask])) if mask.any() else None,
        "spearman_score_u_mean": float(np.nanmean(score_u[mask])) if np.isfinite(score_u[mask]).any() else None,
        "spearman_score_u_valid_decisions": int(np.isfinite(score_u[mask]).sum()),
        "spearman_score_u_total_decisions": int(mask.sum()),
        "selected_head_mismatch_mean": float(np.mean(selected_gap[mask])) if mask.any() else None,
        "candidate_head_mismatch_mean": float(np.mean(mismatch[mask])) if mask.any() else None,
        "spearman_score_head_mismatch_mean": float(np.nanmean(score_gap[mask])) if np.isfinite(score_gap[mask]).any() else None,
        "spearman_score_head_mismatch_valid_decisions": int(np.isfinite(score_gap[mask]).sum()),
        "spearman_score_head_mismatch_total_decisions": int(mask.sum()),
        "selected_u_top10_fraction": float(np.mean(selected_top10[mask])) if mask.any() else None,
    }


def _analyze_eval(spec: dict, agent, obs_mm, chunk_mm, metadata: dict) -> dict:
    import jax
    import jax.numpy as jnp
    from scipy.spatial import cKDTree

    replay_path = OUT / "replays" / spec["task"] / f"{spec['id']}.npz"
    replay_meta_path = OUT / "replays" / spec["task"] / f"{spec['id']}.json"
    replay_meta = json.loads(replay_meta_path.read_text())
    if not replay_meta.get("all_episodes_match"):
        raise RuntimeError(f"replay mismatch for {spec['id']}")
    with np.load(replay_path, allow_pickle=False) as replay:
        query_obs = np.asarray(replay["decision_observations"], dtype=np.float32)
    with np.load(spec["npz_path"], allow_pickle=False) as data:
        ep_idx = np.asarray(data["episode_index"], dtype=np.int64)
        ep_step = np.asarray(data["episode_step"], dtype=np.int64)
        candidates = np.asarray(data["candidate_actions"], dtype=np.float32)
        scores = np.asarray(data["candidate_scores"], dtype=np.float32)
        selected = np.asarray(data["selected_index"], dtype=np.int64)
        ep_success = np.asarray(data["episode_success"], dtype=bool)
        if len(query_obs) != len(ep_idx):
            raise RuntimeError(f"{spec['id']}: replay observations not aligned to decisions")
    mean = np.asarray(metadata["observation_mean"], dtype=np.float64)
    std = np.asarray(metadata["observation_std"], dtype=np.float64)
    tree_data = (np.asarray(obs_mm, dtype=np.float64) - mean) / std
    tree = cKDTree(tree_data, compact_nodes=True, balanced_tree=True)
    query_z = (query_obs.astype(np.float64) - mean) / std
    _, neighbor_idx = tree.query(query_z, k=16, workers=1)
    neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
    action_std35 = np.asarray(metadata["action_chunk_std_35d"], dtype=np.float64)
    count = int(spec["n"])
    u = np.empty((len(ep_idx), count), dtype=np.float32)
    for start in range(0, len(ep_idx), 64):
        end = min(start + 64, len(ep_idx))
        refs = np.asarray(chunk_mm[neighbor_idx[start:end]], dtype=np.float64)
        cand = candidates[start:end].astype(np.float64)
        delta = (cand[:, :, None, :] - refs[:, None, :, :]) / action_std35
        distances = np.sqrt(np.sum(delta * delta, axis=-1))
        u[start:end] = distances.min(axis=2).astype(np.float32)

    critic = agent.network.select("action_critic")
    def apply_critic(observations, actions):
        return critic(observations, goals=None, actions=actions)
    critic_jit = jax.jit(apply_critic)
    mismatch = np.empty_like(scores, dtype=np.float32)
    score_error = 0.0
    for start in range(0, len(ep_idx), 128):
        end = min(start + 128, len(ep_idx))
        b = end - start
        obs_batch = np.repeat(query_obs[start:end, None, :], count, axis=1).reshape(b * count, 23)
        act_batch = candidates[start:end].reshape(b * count, 35)
        heads = np.asarray(jax.device_get(critic_jit(
            jnp.asarray(obs_batch), jnp.asarray(act_batch)
        )), dtype=np.float32)
        if heads.shape == (b * count, 2):
            heads = heads.T
        if heads.shape != (2, b * count):
            raise RuntimeError(f"critic head output shape {heads.shape}, expected (2, {b * count})")
        head_rows = heads.reshape(2, b, count)
        mismatch[start:end] = np.abs(head_rows[0] - head_rows[1])
        computed = np.mean(head_rows, axis=0)
        score_error = max(score_error, float(np.max(np.abs(computed - scores[start:end]))))

    score_u, _ = _correlation_rows(scores, u)
    score_gap, _ = _correlation_rows(scores, mismatch)
    decision_success = ep_success[ep_idx]
    all_mask = np.ones(len(ep_idx), dtype=bool)
    result = {
        "evaluation": spec,
        "episodes": 50,
        "successes": int(ep_success.sum()),
        "failures": int((~ep_success).sum()),
        "decisions": int(len(ep_idx)),
        "decision_step_range": [int(ep_step.min()), int(ep_step.max())],
        "critic_checkpoint_step": 300_000,
        "critic_sha256": EXPECTED[spec["task"]]["critic_sha256"],
        "recomputed_score_max_abs_error": score_error,
        "metric_definitions": {
            "u": "minimum L2 distance in standardized 35D action-chunk space to the 16 nearest standardized observation rows",
            "selected_u_percentile": "100 times fraction of candidate u values less than or equal to selected u",
            "top_10_percent": "selected percentile >= 90",
            "correlation": "per-decision Spearman correlation; constant vectors omitted from mean",
        },
        "groups": {
            "all": _group_metrics(all_mask, ep_idx, ep_success, scores, u, mismatch, selected, score_u, score_gap),
            "successful_episodes": _group_metrics(decision_success, ep_idx, ep_success, scores, u, mismatch, selected, score_u, score_gap),
            "failed_episodes": _group_metrics(~decision_success, ep_idx, ep_success, scores, u, mismatch, selected, score_u, score_gap),
        },
    }
    if not math.isfinite(score_error):
        raise RuntimeError(f"{spec['id']}: nonfinite critic score error")
    return result


def run_analyze(task: str) -> dict:
    _require_gate()
    replay_summary_path = OUT / f"replay_{task}.json"
    if not replay_summary_path.is_file() or not json.loads(replay_summary_path.read_text()).get("passed"):
        raise RuntimeError(f"{task} R0 replay gate has not passed")
    import jax
    import v21e_small_n as small_n

    context = small_n._task_context(task)
    agent, critic_hash = small_n._restore_actor_and_critic(task, context, 300_000)
    if critic_hash != EXPECTED[task]["critic_sha256"]:
        raise RuntimeError(f"{task} critic hash changed: {critic_hash}")
    obs_mm, _, chunk_mm, metadata = _prepare_subset_memmaps(task)
    gate = json.loads((OUT / "gates.json").read_text())
    available = {row["id"] for row in gate["hard_inputs"] + gate["optional_inputs"] if row["present"]}
    evals = [row for row in EVALUATIONS if row["task"] == task and row["id"] in available]
    results = []
    for spec in evals:
        results.append(_analyze_eval(spec, agent, obs_mm, chunk_mm, metadata))
    output = {"task": task, "critic_sha256": critic_hash, "evaluations": results}
    _write_json(OUT / f"metrics_{task}.json", output)
    del agent, context
    jax.clear_caches()
    return output


def run_summary() -> dict:
    _require_gate()
    tasks = {}
    for task in ("can", "square"):
        replay_path = OUT / f"replay_{task}.json"
        metrics_path = OUT / f"metrics_{task}.json"
        if not replay_path.is_file() or not metrics_path.is_file():
            raise RuntimeError(f"missing {task} replay or metrics summary")
        replay = json.loads(replay_path.read_text())
        metrics = json.loads(metrics_path.read_text())
        if not replay.get("passed"):
            raise RuntimeError(f"{task} replay gate failed")
        tasks[task] = {"replay": replay, "metrics": metrics}
    output = {
        "gate": json.loads((OUT / "gates.json").read_text()),
        "tasks": tasks,
        "evaluation_order": [row["id"] for row in EVALUATIONS],
        "all_replays_passed": all(tasks[t]["replay"]["passed"] for t in tasks),
    }
    _write_json(OUT / "summary.json", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("gate", "replay-can", "replay-square", "analyze-can", "analyze-square", "summary"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.output.resolve() != OUT.resolve():
        raise RuntimeError(f"output must be restricted to {OUT}")
    if args.stage == "gate":
        result = run_gate()
    elif args.stage.startswith("replay-"):
        result = run_replay(args.stage.removeprefix("replay-"))
    elif args.stage.startswith("analyze-"):
        result = run_analyze(args.stage.removeprefix("analyze-"))
    else:
        result = run_summary()
    print(json.dumps({"stage": args.stage, "passed": result.get("passed", True)}, sort_keys=True))
    if args.stage == "gate" and not result.get("passed"):
        raise SystemExit(4)
    if args.stage.startswith("replay-") and not result.get("passed"):
        raise SystemExit(5)


if __name__ == "__main__":
    main()
