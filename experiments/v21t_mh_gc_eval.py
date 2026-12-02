#!/usr/bin/env python3
"""N=1 BC Transport MH checkpoint evaluation and parallel gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(os.environ.get("GRAPHCRITIC_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc"
BASE_EVAL = OUT / "eval"
EVAL = Path(os.environ.get("V21T_GC_EVAL_DIR", BASE_EVAL)).resolve()
CACHE_ROOT = Path(os.environ.get("V21T_GC_CACHE_DIR", EVAL / "cache")).resolve()
DATA = Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5"
RUN_DIR = ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/runs/GRAPH/seed0/dqc/v21t-mh-gc-transport-graph-s0/sd00020261202_015648"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
SCREEN_SEEDS = tuple(range(50))
FINAL_SEEDS = tuple(range(1000, 1050))
EXPECTED_DATA_HASH = "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347"
GRAPH_DIR = ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/graph"
EXPECTED_GRAPH_TARGETS = "222f78a3b087a334abf44ea6a31a529ae93f4685161e5095f8196b3481833a41"
EXPECTED_GSR_WEIGHTS = "b2d05721f4aead8e85d65c464e34657a166f10380c0de915b3df18e6a8e05e16"
GRAPH_TARGETS = GRAPH_DIR / "graph_targets.npz"
GSR_WEIGHTS = GRAPH_DIR / "gsr_retrieval_weights.npy"
COUNT = 32
LAMBDA = 1.0
RHO = 0.5
PREFIX_DIM = 70
FULL_DIM = 224
OBS_DIM = 59
SCREEN_SPECS = tuple((condition, step) for condition in ("GSR", "GC") for step in STEPS)
CHECKPOINT_HASHES = {
    50_000: "9328ac86fe799e722391ab3d6602301bd656bd92ba8ea76383f2154d41bc9b1d",
    100_000: "e0ba33687ce8675e0a25066b4a71094918bae9f9ebf7f74a9ead3d4cba0b9751",
    150_000: "6651306f5fd954fbc5b84f4ac00cbfae336680c01bb8cfef231e374d1955b3f0",
    200_000: "a22f556d18000bcdd807798b197a87bd2c1bff18549bc18955ce70beea21f6aa",
    250_000: "a02610bafe824a14e7d657167c226b54b5bf4c6c163c008f75671a3990997c85",
    300_000: "7d86fd3105bbc53153714e95f3218025418f4842741fb4569d8c3bb1b6de3250",
}


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_state() -> dict:
    repos = {
        "root": (ROOT, "v2.1t-mh-gc-eval"),
        "qc": (ROOT / "third_party/qc", "graph-critic"),
        "fql": (ROOT / "third_party/fql", ""),
        "dqc": (ROOT / "third_party/dqc", "graph-critic"),
    }
    result = {}
    for name, (repo, expected_branch) in repos.items():
        branch = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
        result[name] = {"path": str(repo), "branch": branch, "expected_branch": expected_branch,
                        "head": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
                        "dirty": dirty, "passed": not dirty and branch == expected_branch}
    return result


def _gpu_snapshot(stage: str, require_self: bool = False) -> dict:
    command = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"]
    raw = subprocess.check_output(command, text=True)
    EVAL.joinpath("logs").mkdir(parents=True, exist_ok=True)
    (EVAL / "logs" / f"{stage}.gpu-during.csv").write_text(raw)
    rows = [line.strip() for line in raw.splitlines()[1:] if line.strip()]
    pids = []
    for row in rows:
        try:
            pids.append(int(row.split(",", 1)[0].strip()))
        except ValueError:
            continue
    own = os.getpid()
    return {"pid": own, "compute_pids": pids, "raw": raw,
            "passed": pids == [own] if require_self else not pids}


def _g0() -> dict:
    repos = _repo_state()
    for name, row in repos.items():
        if not row["passed"]:
            raise RuntimeError(f"starting repository state failed for {name}: {row}")
    if not subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "5adf13d", "HEAD"], check=False).returncode == 0:
        raise RuntimeError("root does not contain required v2.1.1f ancestor 5adf13d")
    expected_pointers = {
        "third_party/qc": ("d2d6234", "qc"),
        "third_party/fql": ("e8cd16eb490332924dfa2492097219f181765933", "fql"),
        "third_party/dqc": ("f9ba3c7", "dqc"),
    }
    pointers = {}
    for path, (prefix, repo_name) in expected_pointers.items():
        actual = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", f"HEAD:{path}"], text=True).strip()
        pointers[path] = {"actual": actual, "expected": prefix,
                          "passed": actual.startswith(prefix) and actual == repos[repo_name]["head"]}
        if not pointers[path]["passed"]:
            raise RuntimeError(f"submodule pointer mismatch: {path}: {pointers[path]}")
    bench = ROOT / ".pixi/envs/bench/bin/python"
    if not bench.is_file():
        raise RuntimeError(f"bench Python missing: {bench}")
    actual_data_hash = _sha256(DATA) if DATA.is_file() else None
    if actual_data_hash != EXPECTED_DATA_HASH:
        raise RuntimeError(f"required original MH dataset hash mismatch or missing: {actual_data_hash}")
    graph_hashes = {}
    for path, expected in ((GRAPH_TARGETS, EXPECTED_GRAPH_TARGETS), (GSR_WEIGHTS, EXPECTED_GSR_WEIGHTS)):
        actual = _sha256(path) if path.is_file() else None
        graph_hashes[path.name] = {"path": str(path), "sha256": actual, "expected": expected,
                                   "passed": actual == expected}
        if actual != expected:
            raise RuntimeError(f"required GRAPH artifact hash mismatch or missing: {graph_hashes[path.name]}")
    for name in ("cost_steps.npy", "graph_adv_weights.npy"):
        if not (GRAPH_DIR / name).is_file():
            raise RuntimeError(f"required graph artifact missing: {GRAPH_DIR / name}")
    checkpoints = {}
    for step in STEPS:
        path = RUN_DIR / f"params_{step}.pkl"
        actual = _sha256(path) if path.is_file() else None
        checkpoints[str(step)] = {"path": str(path), "sha256": actual,
                                  "expected": CHECKPOINT_HASHES[step], "passed": actual == CHECKPOINT_HASHES[step]}
        if actual != CHECKPOINT_HASHES[step]:
            raise RuntimeError(f"required GRAPH checkpoint hash mismatch or missing: {checkpoints[str(step)]}")
    flags_path = RUN_DIR / "flags.json"
    if not flags_path.is_file():
        raise RuntimeError(f"missing GRAPH flags: {flags_path}")
    flags = json.loads(flags_path.read_text())
    flag_data_path = Path(flags.get("robomimic_dataset_path", "")).expanduser()
    if flags.get("critic_mode") != "graph" or flag_data_path.resolve() != DATA.resolve():
        raise RuntimeError(f"GRAPH flags data or critic mode mismatch: {flags}")
    import h5py
    with h5py.File(DATA, "r") as dataset_file:
        demo_count = len(dataset_file["data"])
        rows = sum(int(dataset_file["data"][name]["actions"].shape[0])
                   for name in dataset_file["data"])
    if demo_count != 300 or rows != 195800:
        raise RuntimeError(f"original Transport MH dataset has {demo_count} demos and {rows} rows")
    bc_eval = ROOT / "outputs/robomimic/transport_mh/v21t_mh/eval"
    bc_required = [bc_eval / "screen/episodes.jsonl", bc_eval / "screen/selection.json",
                   bc_eval / "final/episodes.jsonl"]
    if not all(path.is_file() for path in bc_required):
        raise RuntimeError(f"required BC evaluation records missing: {[str(p) for p in bc_required if not p.is_file()]}")
    from third_party.dqc.utils.robomimic import make_robomimic_env
    env = make_robomimic_env("transport", seed=0, dataset_type="mh", dataset_path=str(DATA))
    try:
        horizon = int(env.max_episode_length)
    finally:
        env.close()
    if horizon != 800:
        raise RuntimeError(f"Transport max_episode_length={horizon}, expected 800")
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
                         capture_output=True, text=True, check=False)
    gpu_rows = [line.strip() for line in gpu.stdout.splitlines()[1:] if line.strip()]
    if gpu.returncode != 0 or gpu_rows:
        raise RuntimeError(f"G0 requires no GPU compute processes: {gpu.stdout}")
    result = {"passed": True, "repositories": repos, "submodule_pointers": pointers,
              "root_ancestor_5adf13d": True, "bench_python": str(bench),
              "dataset": {"path": str(DATA), "sha256": actual_data_hash, "demos": demo_count,
                          "rows": rows, "passed": True},
              "graph_artifacts": graph_hashes, "flags": {"path": str(flags_path),
                  "robomimic_dataset_path": str(flag_data_path), "critic_mode": flags["critic_mode"]},
              "checkpoints": checkpoints, "bc_records": [str(p) for p in bc_required],
              "max_episode_length": horizon, "gpu_compute_processes": gpu_rows}
    _write(EVAL / "g0.json", result)
    return result


def _tree_sha256(tree) -> str:
    import jax
    import numpy as np
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _load_training_fields():
    from utils.robomimic import attach_bc_weights, attach_graph_targets, load_robomimic_fields
    fields, data = load_robomimic_fields(
        "transport", str(DATA), protocol="absorbing_goal", dataset_type="mh",
        cache_dir=str(CACHE_ROOT / "robomimic"),
    )
    attach_graph_targets(fields, GRAPH_TARGETS, data.dataset_id, horizon=5, gamma=0.995)
    attach_bc_weights(fields, GSR_WEIGHTS, data.dataset_id)
    return fields, data


def _load_agents(specs: list[dict], *, gpu_stage: str) -> dict:
    """Restore GRAPH EMA actors and install the run's 300k action critic."""
    import flax
    import jax
    import numpy as np
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent

    fields, data = _load_training_fields()
    flags = json.loads((RUN_DIR / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = flags["agent"].get("bc_weight_mode", "external")
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    template = agents[config["agent_name"]].create(0, sample, config)
    critic_agent = restore_agent(template, str(RUN_DIR), 300_000)
    critic_params = flax.core.unfreeze(critic_agent.network.params)
    critic_modules = {name: critic_params[name] for name in
                      ("modules_action_critic", "modules_target_action_critic") if name in critic_params}
    critic_hash = _tree_sha256(critic_modules["modules_action_critic"])
    restored = {}
    by_step = {}
    for spec in specs:
        step = int(spec["step"])
        if step not in by_step:
            actor_agent = restore_agent(template, str(RUN_DIR), step)
            actor_params = flax.core.unfreeze(actor_agent.network.params)
            actor_params.update(critic_modules)
            if isinstance(actor_agent.network.params, flax.core.FrozenDict):
                actor_params = flax.core.freeze(actor_params)
            actor_agent = actor_agent.replace(
                network=actor_agent.network.replace(params=jax.device_put(actor_params)),
                ema_actor_params=jax.device_put(actor_agent.ema_actor_params),
            )
            jax.block_until_ready(actor_agent.ema_actor_params)
            by_step[step] = actor_agent
        condition = spec["condition"]
        if condition not in ("GSR", "GC"):
            raise ValueError(f"unknown policy condition {condition!r}")
        eval_id = spec.get("eval_id", f"{condition}-{step}")
        restored[eval_id] = {"agent": by_step[step], "run": condition, "condition": condition,
                             "step": step, "checkpoint_sha256": CHECKPOINT_HASHES[step],
                             "critic_sha256": critic_hash, "config": config,
                             "n": int(spec.get("n", 1 if condition == "GSR" else COUNT))}
    devices = [str(device) for device in jax.devices()]
    if not any("gpu" in device.lower() or "cuda" in device.lower() for device in devices):
        raise RuntimeError(f"GPU backend not active for {gpu_stage}: {devices}")
    gpu = _gpu_snapshot(gpu_stage, require_self=True)
    if not gpu["passed"]:
        raise RuntimeError(f"GPU process list must contain only coordinator PID {os.getpid()}: {gpu}")
    return restored


def _memmap_mean_std(array, block_rows: int = 4096):
    import numpy as np
    rows, dims = array.shape
    total = np.zeros(dims, dtype=np.float64)
    for start in range(0, rows, block_rows):
        total += np.asarray(array[start:min(start + block_rows, rows)], dtype=np.float64).sum(axis=0)
    mean = total / rows
    squared = np.zeros(dims, dtype=np.float64)
    for start in range(0, rows, block_rows):
        block = np.asarray(array[start:min(start + block_rows, rows)], dtype=np.float64)
        delta = block - mean
        squared += np.sum(delta * delta, axis=0)
    return mean, np.sqrt(squared / rows)


def _prepare_search_cache(fields=None, data=None) -> dict:
    import numpy as np
    cache = CACHE_ROOT
    support = cache / "support"
    support.mkdir(parents=True, exist_ok=True)
    paths = {
        "observations_f32": support / "observations_standardized_f32.npy",
        "observations_f64": support / "observations_standardized_f64.npy",
        "action_chunks": support / "action_chunks.npy",
    }
    metadata_path = support / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("source_sha256") != EXPECTED_DATA_HASH:
            raise RuntimeError("support cache source hash mismatch")
        for key, path in paths.items():
            if not path.is_file() or metadata.get("files", {}).get(key) != str(path):
                raise RuntimeError(f"support cache file missing or mismatched: {key}")
        return metadata
    existing = [str(path) for path in [*paths.values(), metadata_path] if path.exists()]
    if existing:
        raise FileExistsError(f"incomplete support-cache outputs; refusing overwrite: {existing}")
    if fields is None or data is None:
        fields, data = _load_training_fields()
    obs = np.load(cache / "robomimic/observations.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(cache / "robomimic/actions.npy", mmap_mode="r", allow_pickle=False)
    source_demo = np.load(cache / "robomimic/source_demo.npy", mmap_mode="r", allow_pickle=False)
    if obs.shape != (195800, OBS_DIM) or actions.shape != (195800, 14):
        raise RuntimeError(f"Transport data memmap dimensions mismatch: {obs.shape}, {actions.shape}")
    offsets = np.asarray(data.demo_offsets, dtype=np.int64)
    if len(offsets) != 301 or int(offsets[-1]) != 195800:
        raise RuntimeError(f"Transport demo boundaries mismatch: {offsets.shape}, {offsets[-1]}")
    action_chunks = np.lib.format.open_memmap(
        paths["action_chunks"], mode="w+", dtype=np.float32, shape=(len(actions), PREFIX_DIM)
    )
    offsets4 = np.arange(5, dtype=np.int64)[None, :]
    for lo_raw, hi_raw in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        acts = np.asarray(actions[lo:hi], dtype=np.float32)
        pos = np.arange(hi - lo, dtype=np.int64)[:, None]
        indices = np.minimum(pos + offsets4, hi - lo - 1)
        action_chunks[lo:hi] = acts[indices].reshape(hi - lo, PREFIX_DIM)
    action_chunks.flush()
    obs_mean, obs_std = _memmap_mean_std(obs)
    action_mean, action_std = _memmap_mean_std(action_chunks)
    obs_excluded = np.flatnonzero(obs_std < 1e-8).astype(np.int64)
    obs_active = np.flatnonzero(obs_std >= 1e-8).astype(np.int64)
    obs_std_safe = obs_std.copy()
    obs_std_safe[obs_excluded] = 1.0
    action_std_safe = action_std.copy()
    action_std_safe[action_std_safe < 1e-8] = 1.0
    z32 = np.lib.format.open_memmap(paths["observations_f32"], mode="w+", dtype=np.float32,
                                    shape=(len(obs), len(obs_active)))
    z64 = np.lib.format.open_memmap(paths["observations_f64"], mode="w+", dtype=np.float64,
                                    shape=(len(obs), len(obs_active)))
    for start in range(0, len(obs), 4096):
        end = min(start + 4096, len(obs))
        block = np.asarray(obs[start:end], dtype=np.float64)
        normalized = (block[:, obs_active] - obs_mean[obs_active]) / obs_std_safe[obs_active]
        z64[start:end] = normalized
        z32[start:end] = normalized.astype(np.float32)
    z32.flush(); z64.flush()
    metadata = {
        "task": "transport", "dataset_type": "mh", "source_path": str(DATA),
        "source_sha256": EXPECTED_DATA_HASH, "rows": int(len(obs)), "demo_count": int(len(offsets) - 1),
        "observation_dim": OBS_DIM, "action_dim": 14, "prefix_dim": PREFIX_DIM,
        "observation_mean": obs_mean.tolist(), "observation_std": obs_std.tolist(),
        "active_observation_dims": obs_active.tolist(), "excluded_observation_dims": obs_excluded.tolist(),
        "action_chunk_mean": action_mean.tolist(), "action_chunk_std": action_std_safe.tolist(),
        "action_chunk_rule": "five consecutive actions; action indices clipped to each demo final action",
        "files": {key: str(path) for key, path in paths.items()},
        "source_demo_path": str(cache / "robomimic/source_demo.npy"),
    }
    _write(metadata_path, metadata)
    return metadata


class _GpuSearch:
    def __init__(self, metadata: dict):
        import jax
        import jax.numpy as jnp
        import numpy as np
        self.metadata = metadata
        self.obs_mm = np.load(metadata["files"]["observations_f64"], mmap_mode="r", allow_pickle=False)
        self.obs32_mm = np.load(metadata["files"]["observations_f32"], mmap_mode="r", allow_pickle=False)
        self.chunks_mm = np.load(metadata["files"]["action_chunks"], mmap_mode="r", allow_pickle=False)
        self.demo_mm = np.load(metadata["source_demo_path"], mmap_mode="r", allow_pickle=False)
        self.obs_device = jax.device_put(jnp.asarray(self.obs32_mm, dtype=jnp.float32))
        self.norm_device = jnp.sum(self.obs_device * self.obs_device, axis=1)
        self.demo_device = jax.device_put(jnp.asarray(self.demo_mm, dtype=jnp.int32))
        obs_device = self.obs_device
        norm_device = self.norm_device
        demo_device = self.demo_device

        @jax.jit
        def top512(queries, excluded_demo):
            query_norm = jnp.sum(queries * queries, axis=1, keepdims=True)
            distances = jnp.maximum(query_norm + norm_device[None, :]
                                    - 2.0 * (queries @ obs_device.T), 0.0)
            mask = (excluded_demo[:, None] >= 0) & (demo_device[None, :] == excluded_demo[:, None])
            distances = jnp.where(mask, jnp.inf, distances)
            _, indices = jax.lax.top_k(-distances, 512)
            return indices
        self._top512 = top512
        jax.block_until_ready(self.norm_device)

    def top512(self, query_z32, excluded_demo=None):
        import jax
        import jax.numpy as jnp
        import numpy as np
        queries = np.asarray(query_z32, dtype=np.float32).reshape(-1, self.obs32_mm.shape[1])
        if excluded_demo is None:
            excluded = np.full(len(queries), -1, dtype=np.int32)
        else:
            excluded = np.asarray(excluded_demo, dtype=np.int32).reshape(len(queries))
        result = self._top512(jnp.asarray(queries), jnp.asarray(excluded))
        return np.asarray(jax.device_get(result), dtype=np.int64)

    def refine(self, query_z64, candidates, excluded_demo=None):
        import numpy as np
        query = np.asarray(query_z64, dtype=np.float64).reshape(-1, self.obs_mm.shape[1])
        indices = np.asarray(candidates, dtype=np.int64).reshape(len(query), -1)
        refs = np.asarray(self.obs_mm[indices], dtype=np.float64)
        delta = refs - query[:, None, :]
        distances2 = np.sum(delta * delta, axis=-1)
        if excluded_demo is not None:
            excluded = np.asarray(excluded_demo, dtype=np.int32).reshape(len(query))
            demos = np.asarray(self.demo_mm[indices], dtype=np.int32)
            distances2[demos == excluded[:, None]] = np.inf
        rows = np.arange(len(query))[:, None]
        order = np.lexsort((indices, distances2), axis=1)[:, :16]
        nearest = indices[rows, order]
        nearest_distances = np.sqrt(distances2[rows, order])
        return nearest, nearest_distances

    def query_raw(self, query_obs, excluded_demo=None):
        import numpy as np
        mean = np.asarray(self.metadata["observation_mean"], dtype=np.float64)
        std = np.asarray(self.metadata["observation_std"], dtype=np.float64)
        active = np.asarray(self.metadata["active_observation_dims"], dtype=np.int64)
        raw = np.asarray(query_obs, dtype=np.float64).reshape(-1, OBS_DIM)
        qz64 = (raw[:, active] - mean[active]) / std[active]
        candidates = self.top512(qz64.astype(np.float32), excluded_demo)
        nearest, distances = self.refine(qz64, candidates, excluded_demo)
        return nearest, distances


def _cpu_exact_neighbors(search: _GpuSearch, query_z64, excluded_demo=None) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np
    queries = np.asarray(query_z64, dtype=np.float64).reshape(-1, search.obs_mm.shape[1])
    result_idx = np.empty((len(queries), 16), dtype=np.int64)
    result_dist = np.empty((len(queries), 16), dtype=np.float64)
    ref_norm = np.asarray(np.sum(search.obs_mm * search.obs_mm, axis=1), dtype=np.float64)
    exclusions = (np.full(len(queries), -1, dtype=np.int32) if excluded_demo is None
                  else np.asarray(excluded_demo, dtype=np.int32).reshape(len(queries)))
    for start in range(0, len(queries), 16):
        end = min(start + 16, len(queries))
        q = queries[start:end]
        d2 = np.maximum(np.sum(q * q, axis=1, keepdims=True) + ref_norm[None, :]
                        - 2.0 * (q @ np.asarray(search.obs_mm, dtype=np.float64).T), 0.0)
        ex = exclusions[start:end]
        if np.any(ex >= 0):
            demo_rows = np.asarray(search.demo_mm, dtype=np.int32)
            mask = (ex[:, None] >= 0) & (demo_rows[None, :] == ex[:, None])
            d2[mask] = np.inf
        idx = np.argpartition(d2, 15, axis=1)[:, :16]
        values = np.take_along_axis(d2, idx, axis=1)
        order = np.lexsort((idx, values), axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        values = np.take_along_axis(values, order, axis=1)
        result_idx[start:end] = idx
        result_dist[start:end] = np.sqrt(values)
    return result_idx, result_dist


def _advantages_by_row(offsets, costs):
    import numpy as np
    row_count = int(len(costs))
    row = np.arange(row_count, dtype=np.int64)
    ends = np.empty(row_count, dtype=np.int64)
    for start, stop in zip(offsets[:-1], offsets[1:]):
        ends[int(start):int(stop)] = int(stop) - 1
    end_row = np.minimum(row + 5, ends)
    cost64 = np.asarray(costs, dtype=np.float64)
    return cost64 - ((end_row - row).astype(np.float64) + cost64[end_row]), end_row


def _candidate_support(query_obs, proposals, *, n, search, action_std):
    import numpy as np
    n = int(n)
    proposals = np.asarray(proposals, dtype=np.float32).reshape(n, FULL_DIM)
    nearest, _ = search.query_raw(query_obs, excluded_demo=None)
    rows = nearest.reshape(-1)
    references = np.asarray(search.chunks_mm[rows], dtype=np.float64)
    candidate_prefix = proposals[:, :PREFIX_DIM].astype(np.float64)
    std = np.asarray(action_std, dtype=np.float64).reshape(PREFIX_DIM)
    delta = (candidate_prefix[:, None, :] - references[None, :, :]) / std
    distances = np.sqrt(np.sum(delta * delta, axis=-1))
    order = np.argmin(distances, axis=1)
    return distances[np.arange(n), order].astype(np.float32), rows[order]


def _choose(vprime, support, advantage, proposals, previous, *, m):
    import numpy as np
    top = np.argsort(-np.asarray(vprime), kind="stable")[:int(m)]
    eligible = [int(i) for i in top if support[i] <= float(TAU)]
    if not eligible:
        return int(top[int(np.argmax(np.asarray(vprime)[top]))]), "a"
    best = max(float(advantage[i]) for i in eligible)
    tied = [i for i in eligible if abs(float(advantage[i]) - best) < 1e-6]
    if len(tied) == 1:
        return tied[0], "b"
    if previous is not None:
        weights = np.power(RHO, np.arange(11, dtype=np.float64))
        losses = {}
        for i in tied:
            candidate = proposals[i, :154].reshape(11, 14)
            previous_suffix = previous[70:224].reshape(11, 14)
            losses[i] = float(np.sum(weights[:, None] * (candidate - previous_suffix) ** 2))
        return min(tied, key=lambda i: (losses[i], i)), "c"
    return int(tied[int(np.argmax(np.asarray(vprime)[tied]))]), "d"


def _run_g1() -> dict:
    import jax
    import jax.numpy as jnp
    import numpy as np
    specs = [{"condition": "GC", "step": 50_000, "eval_id": "GC-50000"}]
    agents = _load_agents(specs, gpu_stage="g1")
    actor = agents["GC-50000"]["agent"]
    fields, data = _load_training_fields()
    observations = np.asarray(fields["observations"], dtype=np.float32)
    cases = []
    errors = {"selected": 0.0, "prefix": 0.0, "score": 0.0, "proposal_prefix": 0.0}
    indices_equal = True
    for case in range(8):
        obs = jnp.asarray(observations[case], dtype=jnp.float32)
        key = jax.random.PRNGKey(case + 1)
        old = actor.sample_actions_with_scores(obs, seed=key, best_of_n_override=COUNT)
        new = actor.sample_actions_with_scores_and_proposals(obs, seed=key, best_of_n_override=COUNT)
        old_values = [np.asarray(jax.device_get(value)) for value in old]
        new_values = [np.asarray(jax.device_get(value)) for value in new]
        old_selected, old_prefix, old_scores, old_index = old_values
        selected, prefix, scores, index, proposals = new_values
        proposals = proposals.reshape(COUNT, FULL_DIM)
        local = {
            "selected": float(np.max(np.abs(old_selected.astype(np.float64) - selected.astype(np.float64)))),
            "prefix": float(np.max(np.abs(old_prefix.astype(np.float64) - prefix.astype(np.float64)))),
            "score": float(np.max(np.abs(old_scores.astype(np.float64) - scores.astype(np.float64)))),
            "proposal_prefix": float(np.max(np.abs(prefix.astype(np.float64) - proposals[:, :PREFIX_DIM].astype(np.float64)))),
        }
        for name, value in local.items():
            errors[name] = max(errors[name], value)
        same_indices = bool(np.array_equal(old_index, index))
        indices_equal = indices_equal and same_indices
        cases.append({"case": case, "dataset_row": case, "key": [int(v) for v in np.asarray(key)],
                      "proposal_shape": list(proposals.shape), "prefix_shape": list(prefix.shape),
                      "indices_equal": same_indices, "max_abs_errors": local})
    passed = indices_equal and all(value <= 1e-6 for value in errors.values())
    result = {"gate": "G1", "cases": cases, "max_abs_errors": errors,
              "critic_checkpoint_step": 300_000,
              "critic_checkpoint_sha256": agents["GC-50000"]["critic_sha256"],
              "all_indices_equal": indices_equal, "proposal_shape": [COUNT, FULL_DIM],
              "prefix_shape": [COUNT, PREFIX_DIM], "tolerance": 1e-6, "passed": bool(passed)}
    _write(EVAL / "g1.json", result)
    if not passed:
        raise RuntimeError(f"G1 failed: {json.dumps(result)}")
    del agents, actor, fields, data
    jax.clear_caches()
    return result


def _run_g2() -> dict:
    import numpy as np
    fields, data = _load_training_fields()
    metadata = _prepare_search_cache(fields, data)
    search = _GpuSearch(metadata)
    gpu = _gpu_snapshot("g2", require_self=True)
    if not gpu["passed"]:
        raise RuntimeError(f"G2 GPU process list mismatch: {gpu}")
    n = int(metadata["rows"])
    rng = np.random.default_rng(0)
    query_rows = rng.integers(0, n, size=2000, dtype=np.int64)
    obs_rows = np.load(EVAL / "cache/robomimic/observations.npy", mmap_mode="r", allow_pickle=False)
    qdemo = np.asarray(search.demo_mm[query_rows], dtype=np.int32)
    qz64 = np.asarray(search.obs_mm[query_rows], dtype=np.float64)
    summaries = {}
    all_passed = True
    for mode, selected, exclude in (("same_demo_excluded", np.arange(1000), True),
                                     ("no_exclusion", np.arange(1000, 2000), False)):
        rows = query_rows[selected]
        queries = qz64[selected]
        exclusions = qdemo[selected] if exclude else None
        q32 = np.asarray(search.obs32_mm[rows], dtype=np.float32)
        candidate_blocks = []
        for block_start in range(0, len(rows), 64):
            block_end = min(block_start + 64, len(rows))
            ex_block = None if exclusions is None else exclusions[block_start:block_end]
            candidate_blocks.append(search.top512(q32[block_start:block_end], ex_block))
        top512 = np.concatenate(candidate_blocks, axis=0)
        gpu_idx, gpu_dist = search.refine(queries, top512, exclusions)
        cpu_idx, cpu_dist = _cpu_exact_neighbors(search, queries, exclusions)
        distance_error = np.abs(gpu_dist - cpu_dist)
        distance_tolerance = 1e-5 * (1.0 + cpu_dist)
        passed_rows = np.all(distance_error <= distance_tolerance, axis=1)
        index_set_equal_rows = np.all(np.sort(gpu_idx, axis=1) == np.sort(cpu_idx, axis=1), axis=1)
        passed = bool(np.all(passed_rows))
        all_passed = all_passed and passed
        summaries[mode] = {"queries": int(len(rows)), "seed": 0,
                           "distance_tolerance": "1e-5 * (1 + d_CPU)",
                           "passed_queries": int(np.count_nonzero(passed_rows)),
                           "failed_queries": int(np.count_nonzero(~passed_rows)),
                           "index_set_mismatched_queries": int(np.count_nonzero(~index_set_equal_rows)),
                           "max_abs_distance_error": float(np.max(distance_error)),
                           "max_error_over_tolerance": float(np.max(distance_error / distance_tolerance)),
                           "passed": passed}
    result = {"gate": "G2", "observation_dim": OBS_DIM,
              "active_dimensions": int(len(metadata["active_observation_dims"])),
              "excluded_dimensions": metadata["excluded_observation_dims"],
              "topk_gpu_float32": 512, "exact_refinement_float64": 16,
              "same_demo_excluded_mode": summaries["same_demo_excluded"],
              "no_exclusion_mode": summaries["no_exclusion"], "passed": bool(all_passed)}
    _write(EVAL / "g2.json", result)
    if not all_passed:
        raise RuntimeError(f"G2 failed: {json.dumps(result)}")
    del search, fields, data, obs_rows
    return result


def _run_g3() -> dict:
    import numpy as np
    fields, data = _load_training_fields()
    costs = np.load(GRAPH_DIR / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(GRAPH_DIR / "graph_adv_weights.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.asarray(data.demo_offsets, dtype=np.int64)
    advantages, end_rows = _advantages_by_row(offsets, costs)
    positive = np.asarray(weights) > 0.0
    errors = np.abs(advantages[positive] - 5.0 * np.log(np.asarray(weights[positive], dtype=np.float64)))
    row_aligned = (len(data.observations) == len(costs) == len(weights) == 195800
                   and int(offsets[-1]) == 195800 and len(offsets) == 301)
    max_error = float(errors.max()) if errors.size else None
    passed = bool(row_aligned and errors.size > 0 and max_error <= 1e-3)
    result = {"gate": "G3", "row_count_data_cost_weight": [len(data.observations), len(costs), len(weights)],
              "demo_offsets_count": len(offsets), "demo_rows_last": int(offsets[-1]),
              "positive_weight_rows": int(np.count_nonzero(positive)),
              "advantage_relation": "A = C(j) - ((e_j-j)+C(e_j)); e_j=min(j+5,demo_last)",
              "max_abs_A_minus_5ln_w": max_error, "tolerance": 1e-3,
              "row_alignment_passed": row_aligned, "passed": passed}
    _write(EVAL / "g3.json", result)
    if not passed:
        raise RuntimeError(f"G3 failed: {json.dumps(result)}")
    return result


def _run_calibration() -> dict:
    import jax
    import numpy as np
    metadata = _prepare_search_cache()
    search = _GpuSearch(metadata)
    gpu = _gpu_snapshot("calib", require_self=True)
    if not gpu["passed"]:
        raise RuntimeError(f"calibration GPU process list mismatch: {gpu}")
    n = int(metadata["rows"])
    u_path = EVAL / "cache/self_u.npy"
    if u_path.exists():
        raise FileExistsError(f"refusing to overwrite calibration memmap: {u_path}")
    output = np.lib.format.open_memmap(u_path, mode="w+", dtype=np.float32, shape=(n,))
    chunks = search.chunks_mm
    active = np.asarray(metadata["active_observation_dims"], dtype=np.int64)
    mean = np.asarray(metadata["observation_mean"], dtype=np.float64)[active]
    std = np.asarray(metadata["observation_std"], dtype=np.float64)[active]
    for start in range(0, n, 64):
        end = min(start + 64, n)
        q64 = np.asarray(search.obs_mm[start:end], dtype=np.float64)
        q32 = np.asarray(search.obs32_mm[start:end], dtype=np.float32)
        exclusions = np.asarray(search.demo_mm[start:end], dtype=np.int32)
        top512 = search.top512(q32, exclusions)
        nearest, _ = search.refine(q64, top512, exclusions)
        refs = np.asarray(chunks[nearest], dtype=np.float64)
        own = np.asarray(chunks[start:end], dtype=np.float64)
        action_std = np.asarray(metadata["action_chunk_std"], dtype=np.float64)
        distance = np.sqrt(np.sum(((own[:, None, :] - refs) / action_std) ** 2, axis=-1))
        output[start:end] = np.min(distance, axis=1).astype(np.float32)
    output.flush()
    q = np.quantile(np.asarray(output), [0.50, 0.90, 0.99]).astype(np.float64)
    result = {"passed": bool(np.isfinite(q).all() and q[1] > 0.0),
              "rows": n, "tau": float(q[1]), "self_u_p50": float(q[0]),
              "self_u_p90": float(q[1]), "self_u_p99": float(q[2]),
              "observation_dim": OBS_DIM, "active_dimensions": metadata["active_observation_dims"],
              "excluded_dimensions": metadata["excluded_observation_dims"],
              "action_chunk_std": metadata["action_chunk_std"],
              "search": "GPU float32 top 512; float64 exact refinement to nearest 16; same demo excluded",
              "self_u_path": str(u_path)}
    _write(EVAL / "calib.json", result)
    if not result["passed"]:
        raise RuntimeError(f"calibration failed: {json.dumps(result)}")
    global TAU
    TAU = result["tau"]
    del search, output
    jax.clear_caches()
    return result


def _proc_mem(pid: int) -> tuple[int, int]:
    pss = rss = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("Pss:"):
                    pss = int(line.split()[1]) * 1024
                elif line.startswith("Rss:"):
                    rss = int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        pass
    return pss, rss


def _worker_memory_monitor(stop: threading.Event, pids: list[int], records: list[dict]) -> None:
    """Measure each worker from the coordinator so light workers import no psutil."""
    import psutil
    processes = []
    for pid in pids:
        try:
            processes.append(psutil.Process(pid))
        except psutil.Error:
            processes.append(None)
    while True:
        for index, process in enumerate(processes):
            if process is None:
                continue
            try:
                memory = process.memory_full_info()
                records[index]["maximum_pss_bytes"] = max(
                    records[index]["maximum_pss_bytes"], int(memory.pss))
                records[index]["maximum_rss_bytes"] = max(
                    records[index]["maximum_rss_bytes"], int(memory.rss))
            except psutil.Error:
                continue
        if stop.wait(1.0):
            break


def _integration_state(env):
    import mujoco
    raw = getattr(env, "env", env)
    sim = getattr(raw, "sim", None)
    if sim is None:
        sim = getattr(getattr(raw, "env", None), "sim", None)
    if sim is None:
        raise RuntimeError(f"cannot find MuJoCo sim on {type(raw).__name__}")
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    size = int(mujoco.mj_stateSize(model, state_type))
    state = __import__("numpy").empty((size,), dtype=__import__("numpy").float64)
    mujoco.mj_getState(model, data, state, state_type)
    return state


def _worker_main(worker_id, task_queue, messages, reply_queue, dataset_path: str,
                 env_meta: dict, worker_kind: str) -> None:
    import os
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu",
                       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    import numpy as np
    env = None
    try:
        if worker_kind != "robomimic":
            raise ValueError(f"this evaluation requires robomimic workers, got {worker_kind!r}")
        from third_party.dqc.utils.robomimic import make_robomimic_env
        env = make_robomimic_env("transport", seed=0, dataset_type="mh", dataset_path=dataset_path)
        if int(env.max_episode_length) != 800:
            raise RuntimeError(f"worker env horizon is {env.max_episode_length}, expected 800")
        messages.put(("ready", worker_id, None))
        request_counter = 0
        while True:
            task = task_queue.get()
            if task is None:
                break
            try:
                seed = int(task["seed"])
                observation, _ = env.reset(options={"seed": seed})
                done = success = False
                frames = decisions = 0
                info = {}
                action_trace, selection_trace = [], []
                capture_action_trace = bool(task.get("capture_action_trace", False))
                capture_integration_state = bool(task.get("capture_integration_state", False))
                max_frames = int(task.get("max_frames", 800))
                while not done and frames < max_frames:
                    request_id = (worker_id, request_counter)
                    request_counter += 1
                    messages.put(("action_request", worker_id, request_id,
                                  str(task["eval_id"]), seed, decisions,
                                  np.asarray(observation, dtype=np.float32)))
                    try:
                        reply = reply_queue.get(timeout=180.0)
                    except queue.Empty as exc:
                        raise TimeoutError("no coordinator response for 180 seconds") from exc
                    if reply[0] != request_id or reply[1] != "ok":
                        raise RuntimeError(f"actor reply mismatch/error: {reply}")
                    actions = np.asarray(reply[2], dtype=np.float32).reshape(-1)
                    if actions.size != PREFIX_DIM:
                        raise RuntimeError(f"actor returned {actions.size} values, expected {PREFIX_DIM}")
                    if len(reply) > 3 and reply[3] is not None:
                        selection_trace.append(reply[3])
                    actions = np.clip(actions, -1.0, 1.0).reshape(5, 14)
                    decisions += 1
                    for action in actions:
                        if done or frames >= max_frames:
                            break
                        if capture_action_trace:
                            action_trace.append(action.copy())
                        observation, reward, terminated, truncated, info = env.step(action)
                        frames += 1
                        success = bool(success or float(reward) > 0.0 or float(info.get("success", 0)) > 0.0)
                        done = bool(terminated or truncated)
                last_state = _integration_state(env) if capture_integration_state else None
                result = {**task, "success": bool(success), "length": int(frames),
                          "decision_count": int(decisions), "executed_action_frames": int(frames),
                          "final_integration_state": last_state.tolist() if last_state is not None else None,
                          "action_trace": (np.concatenate(action_trace, axis=0).reshape(-1).tolist()
                                           if capture_action_trace else None),
                          "selection_trace": selection_trace,
                          "last_info_success": float(info.get("success", 0.0)),
                          "worker_id": worker_id}
                messages.put(("task_done", worker_id, result))
            except BaseException as exc:
                messages.put(("task_error", worker_id, {"task": task, "error_type": type(exc).__name__,
                                                         "error": str(exc), "traceback": traceback.format_exc()}))
                break
    except BaseException as exc:
        messages.put(("worker_error", worker_id, {"error_type": type(exc).__name__, "error": str(exc),
                                                   "traceback": traceback.format_exc()}))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        messages.put(("stopped", worker_id, None))


def _actor_action(actor_info: dict, observation, seed: int, decision: int, *,
                  eval_id: str, support_context: dict | None, policy_states: dict):
    import jax
    import jax.numpy as jnp
    import numpy as np
    agent = actor_info["agent"]
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
    started = time.perf_counter()
    if actor_info["condition"] == "GSR":
        sample_key = jax.random.split(key, 1)[0]
        noise = jax.random.normal(sample_key, (FULL_DIM,), dtype=jnp.float32)
        actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
        full = agent.compute_flow_actions(jnp.asarray(observation, dtype=jnp.float32), noise,
                                          actor_params=actor_params)
        actions = np.asarray(jax.device_get(full), dtype=np.float32).reshape(FULL_DIM)[:PREFIX_DIM]
        return np.clip(actions, -1.0, 1.0), time.perf_counter() - started, None
    if support_context is None:
        raise RuntimeError("Graph Critic policy requires Transport support context")
    n = int(actor_info["n"])
    m = max(2, n // 4)
    _, _, scores, _, proposals = agent.sample_actions_with_scores_and_proposals(
        jnp.asarray(observation, dtype=jnp.float32), goals=None, seed=key,
        best_of_n_override=n,
    )
    scores = np.asarray(jax.device_get(scores), dtype=np.float32).reshape(n)
    proposals = np.asarray(jax.device_get(proposals), dtype=np.float32).reshape(n, FULL_DIM)
    support, nearest_rows = _candidate_support(
        observation, proposals, n=n, search=support_context["search"],
        action_std=support_context["action_std"],
    )
    advantage = support_context["advantages"][nearest_rows].astype(np.float32)
    from scipy.special import expit
    vprime = (expit(scores.astype(np.float64))
              - LAMBDA * np.maximum(0.0, support.astype(np.float64) - float(support_context["tau"])))
    state_key = (str(eval_id), int(seed))
    previous = policy_states.get(state_key)
    selected, stage = _choose(vprime, support, advantage, proposals, previous, m=m)
    argmax_index = int(np.argmax(vprime))
    selected_u = float(support[selected])
    percentile = float(np.mean(support <= selected_u) * 100.0)
    policy_states[state_key] = proposals[selected].copy()
    selection = {"decision": int(decision), "selected_index": int(selected),
                 "selection_stage": stage, "argmax_vprime_index": argmax_index,
                 "selected_differs_from_argmax": bool(selected != argmax_index),
                 "selected_advantage": float(advantage[selected]),
                 "selected_u": selected_u, "selected_u_percentile": percentile,
                 "tau": float(support_context["tau"])}
    return np.clip(proposals[selected, :PREFIX_DIM], -1.0, 1.0), time.perf_counter() - started, selection


def _run_tasks(agents_by_id: dict, tasks: list[dict], workers: int,
               result_callback=None, support_context: dict | None = None) -> tuple[list[dict], list[dict], float]:
    if workers < 1:
        raise ValueError(f"worker count must be positive: {workers}")
    context = mp.get_context("spawn")
    task_queue = context.Queue()
    message_queue = context.Queue()
    reply_queues = [context.Queue() for _ in range(workers)]
    worker_kind = "robomimic"
    processes = [context.Process(target=_worker_main,
                 args=(wid, task_queue, message_queue, reply_queues[wid], str(DATA), {}, worker_kind),
                 name=f"v21t-mh-gc-env-{wid}") for wid in range(workers)]
    old_env = {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS",
                                                      "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                      "OPENBLAS_NUM_THREADS")}
    try:
        for key, value in {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu",
                           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                           "OPENBLAS_NUM_THREADS": "1"}.items():
            os.environ[key] = value
        for process in processes:
            process.start()
        worker_memory = [{"worker_id": wid, "maximum_pss_bytes": 0,
                          "maximum_rss_bytes": 0} for wid in range(workers)]
        memory_stop = threading.Event()
        memory_monitor = threading.Thread(target=_worker_memory_monitor,
            args=(memory_stop, [process.pid for process in processes], worker_memory), daemon=True)
        memory_monitor.start()
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    results = []
    inference_seconds = 0.0
    completed = 0
    stopped = set()
    policy_states = {}
    try:
        for task in tasks:
            task_queue.put(task)
        for _ in processes:
            task_queue.put(None)
        while len(stopped) < workers:
            try:
                message = message_queue.get(timeout=180.0)
            except queue.Empty as exc:
                raise TimeoutError("env-worker stage made no progress for 180 seconds") from exc
            kind, worker_id, payload = message[:3]
            if kind == "action_request":
                _, _, request_id, eval_id, seed, decision, observation = message
                if eval_id not in agents_by_id:
                    reply_queues[worker_id].put((request_id, "error", f"unknown eval_id {eval_id}"))
                    continue
                try:
                    action, elapsed, selection = _actor_action(
                        agents_by_id[eval_id], observation, seed, decision, eval_id=eval_id,
                        support_context=support_context, policy_states=policy_states,
                    )
                    inference_seconds += elapsed
                    reply_queues[worker_id].put((request_id, "ok", action, selection))
                except BaseException as exc:
                    reply_queues[worker_id].put((request_id, "error", f"{type(exc).__name__}: {exc}"))
            elif kind == "task_done":
                state_key = (str(payload["eval_id"]), int(payload["seed"]))
                policy_states.pop(state_key, None)
                if result_callback is not None:
                    result_callback(payload)
                results.append(payload)
                completed += 1
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps({"worker": worker_id, **payload}, ensure_ascii=False))
            elif kind == "stopped":
                stopped.add(worker_id)
        if completed != len(tasks):
            raise RuntimeError(f"worker task count mismatch: {completed}/{len(tasks)}")
        for process in processes:
            process.join(timeout=30.0)
        bad = [(process.name, process.exitcode) for process in processes if process.exitcode != 0]
        if bad:
            raise RuntimeError(f"worker exit codes: {bad}")
        return results, worker_memory, inference_seconds
    finally:
        if "memory_stop" in locals():
            memory_stop.set()
        if "memory_monitor" in locals():
            memory_monitor.join(timeout=5.0)
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=10.0)
        for q in [task_queue, message_queue, *reply_queues]:
            q.close()


def _stage_metrics(stage: str, started: float, count: int, inference: float, workers: int,
                   worker_memory: list[dict], extra: dict | None = None) -> dict:
    wall = time.perf_counter() - started
    pss_values = [int(row.get("maximum_pss_bytes", 0)) for row in worker_memory if row]
    rss_values = [int(row.get("maximum_rss_bytes", 0)) for row in worker_memory if row]
    worker_type = "robomimic"
    result = {"stage": stage, "workers": workers, "worker_type": worker_type,
              "episodes": count, "wall_seconds": wall,
              "episodes_per_second": count / wall if wall else None,
              "inference_seconds": inference, "inference_occupancy": inference / wall if wall else None,
              "worker_max_pss_bytes": max(pss_values, default=0),
              "worker_max_rss_bytes": max(rss_values, default=0),
              "worker_memory": worker_memory,
              "memory_cap_bytes": int(os.environ.get("V21T_MEMORY_CAP_BYTES", "0")),
              "exit_code": 0}
    if extra:
        result.update(extra)
    return result


def _load_support_context() -> dict:
    import numpy as np
    calib_path = EVAL / "calib.json"
    if not calib_path.is_file():
        raise FileNotFoundError(f"Transport tau calibration missing: {calib_path}")
    calib = json.loads(calib_path.read_text())
    if not calib.get("passed"):
        raise RuntimeError("Transport tau calibration did not pass")
    global TAU
    TAU = float(calib["tau"])
    metadata = _prepare_search_cache()
    search = _GpuSearch(metadata)
    fields, data = _load_training_fields()
    costs = np.load(GRAPH_DIR / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    advantages, end_rows = _advantages_by_row(np.asarray(data.demo_offsets, dtype=np.int64), costs)
    if len(advantages) != int(metadata["rows"]):
        raise RuntimeError("Transport graph advantage rows do not match support-search rows")
    action_std = np.asarray(metadata["action_chunk_std"], dtype=np.float64)
    del fields, data, costs, end_rows
    return {"search": search, "advantages": advantages, "action_std": action_std,
            "tau": TAU, "metadata": metadata}


def _specs_for_screen() -> list[dict]:
    return [{"condition": condition, "run": condition, "step": step,
             "eval_id": f"{condition}-{step}", "checkpoint_sha256": CHECKPOINT_HASHES[step],
             "n": 1 if condition == "GSR" else COUNT}
            for condition, step in SCREEN_SPECS]


def _p0() -> int:
    import psutil
    started = time.perf_counter()
    specs = [{"condition": condition, "run": condition, "step": step,
              "eval_id": f"{condition}-{step}"} for condition, step in SCREEN_SPECS]
    agents = _load_agents(specs, gpu_stage="p0")
    support = _load_support_context()
    main_pss = int(psutil.Process().memory_full_info().pss)
    tasks = [{"eval_id": f"{condition}-50000", "condition": condition, "run": condition,
              "step": 50_000, "n": 1 if condition == "GSR" else COUNT,
              "checkpoint_sha256": CHECKPOINT_HASHES[50_000],
              "seed": seed, "max_frames": 100}
             for condition, seed in (("GSR", 0), ("GC", 1))]
    results, worker_memory, inference = _run_tasks(agents, tasks, 2, support_context=support)
    if len(results) != 2 or any(row["length"] != 100 for row in results):
        raise RuntimeError(f"P0 workers did not each execute exactly 100 frames: {results}")
    pw = max((int(row.get("maximum_pss_bytes", 0)) for row in worker_memory), default=0)
    cap = int(os.environ["V21T_MEMORY_CAP_BYTES"])
    physical = psutil.cpu_count(logical=False)
    workers = min(int(physical) - 2, math.floor((0.8 * cap - main_pss) / pw)) if physical and pw else 0
    passed = bool(physical and physical > 2 and pw > 0 and workers >= 1)
    metrics = _stage_metrics("P0", started, len(results), inference, 2, worker_memory)
    record = {**metrics, "P_main_bytes": main_pss, "P_w_bytes": pw,
              "physical_cores": physical, "W": workers, "memory_cap_bytes": cap,
              "formula": "min(physical_cores-2, floor((0.80*MemoryMax-P_main)/P_w))",
              "P_main_after": ["six actor checkpoints", "300k critic modules", "GPU observation index", "graph A"],
              "probe_conditions": ["GSR N=1", "Graph Critic N=32"],
              "probe_frames_each": 100, "passed": passed}
    _write(EVAL / "p0.json", record)
    print(json.dumps(record, indent=2), flush=True)
    del agents, support
    return 0 if passed else 4


def _p1(workers: int, attempt: int = 1) -> int:
    started = time.perf_counter()
    condition = "GC"
    eval_id = "GC-N4-50000"
    specs = [{"condition": condition, "run": condition, "step": 50_000,
              "eval_id": eval_id, "n": 4}]
    agents = _load_agents(specs, gpu_stage="p1")
    support = _load_support_context()
    tasks = [{"eval_id": eval_id, "condition": condition, "run": condition,
              "step": 50_000, "n": 4, "m": 2,
              "checkpoint_sha256": CHECKPOINT_HASHES[50_000],
              "seed": seed, "capture_action_trace": True,
              "capture_integration_state": True} for seed in range(4)]
    seq_start = time.perf_counter()
    sequential, mem1, inf1 = _run_tasks(agents, tasks, 1, support_context=support)
    seq_wall = time.perf_counter() - seq_start
    par_start = time.perf_counter()
    concurrent, memw, infw = _run_tasks(agents, tasks, workers, support_context=support)
    par_wall = time.perf_counter() - par_start
    left = {(row["eval_id"], int(row["seed"])): row for row in sequential}
    right = {(row["eval_id"], int(row["seed"])): row for row in concurrent}
    comparisons = []
    for key in sorted(left):
        a, b = left[key], right[key]
        trace_a = a.get("selection_trace", [])
        trace_b = b.get("selection_trace", [])
        selector_equal = ([(x["decision"], x["selected_index"], x["selection_stage"])
                           for x in trace_a]
                          == [(x["decision"], x["selected_index"], x["selection_stage"])
                              for x in trace_b])
        action_a, action_b = a.get("action_trace") or [], b.get("action_trace") or []
        action_lengths_equal = len(action_a) == len(action_b)
        action_diff = (float(max((abs(x - y) for x, y in zip(action_a, action_b)), default=0.0))
                       if action_lengths_equal else None)
        state_a, state_b = a.get("final_integration_state"), b.get("final_integration_state")
        state_lengths_equal = (state_a is not None and state_b is not None and len(state_a) == len(state_b))
        state_diff = (max((abs(x - y) for x, y in zip(state_a, state_b)), default=0.0)
                      if state_lengths_equal else None)
        one_passed = bool(a["success"] == b["success"] and a["length"] == b["length"]
                          and a["decision_count"] == b["decision_count"] and selector_equal
                          and action_lengths_equal and action_diff == 0.0
                          and state_lengths_equal and state_diff <= 1e-9)
        comparisons.append({"seed": key[1], "success_equal": a["success"] == b["success"],
                           "length_equal": a["length"] == b["length"],
                           "decision_count_equal": a["decision_count"] == b["decision_count"],
                           "selection_index_stage_step_equal": selector_equal,
                           "selection_decisions": len(trace_a),
                           "action_max_abs_diff": action_diff,
                           "integration_state_max_abs_diff": state_diff,
                           "passed": one_passed})
    passed = len(comparisons) == 4 and all(row["passed"] for row in comparisons)
    metrics = _stage_metrics("P1-N4", started, 8, inf1 + infw, workers, mem1 + memw)
    cap = int(os.environ["V21T_MEMORY_CAP_BYTES"])
    record = {**metrics, "attempt": int(attempt), "W": workers, "memory_cap_bytes": cap,
              "n": 4, "m": 2,
              "W1_wall_seconds": seq_wall, "W_wall_seconds": par_wall,
              "W1_inference_seconds": inf1, "W_inference_seconds": infw,
              "W1_inference_occupancy": inf1 / seq_wall if seq_wall else None,
              "W_inference_occupancy": infw / par_wall if par_wall else None,
              "comparisons": comparisons, "passed": bool(passed)}
    _write(EVAL / "p1.json", record)
    print(json.dumps(record, indent=2), flush=True)
    del agents, support
    return 0 if passed else 4


def _record_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _run_eval_stage(stage: str, workers: int, specs: list[dict], seeds: tuple[int, ...],
                    jsonl_path: Path) -> int:
    started = time.perf_counter()
    agents = _load_agents(specs, gpu_stage=stage)
    support = _load_support_context()
    existing = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                existing.add((row["eval_id"], int(row["seed"])))
    tasks = []
    for spec in specs:
        eval_n = int(spec.get("n", 1 if spec["condition"] == "GSR" else COUNT))
        for seed in seeds:
            key = (spec["eval_id"], int(seed))
            if key in existing:
                continue
            tasks.append({"eval_id": spec["eval_id"], "condition": spec["condition"],
                          "run": spec["condition"], "step": int(spec["step"]),
                          "n": eval_n, "m": max(2, eval_n // 4) if spec["condition"] == "GC" else None,
                          "seed": int(seed), "W": workers,
                          "checkpoint_sha256": spec["checkpoint_sha256"],
                          "critic_checkpoint_step": 300_000 if spec["condition"] == "GC" else None,
                          "critic_sha256": (agents[spec["eval_id"]]["critic_sha256"]
                                            if spec["condition"] == "GC" else None)})
    def persist_result(result: dict) -> None:
        result.pop("action_trace", None)
        result.pop("final_integration_state", None)
        _record_jsonl(jsonl_path, result)
    results, worker_memory, inference = _run_tasks(
        agents, tasks, workers, result_callback=persist_result, support_context=support)
    expected_keys = {(spec["eval_id"], int(seed)) for spec in specs for seed in seeds}
    final_rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    got = {(row["eval_id"], int(row["seed"])) for row in final_rows}
    if not expected_keys.issubset(got):
        raise RuntimeError(f"evaluation result count incomplete: {len(got)} expected {len(expected_keys)}")
    metrics = _stage_metrics(stage, started, len(results), inference, workers, worker_memory,
                             {"expected_episodes": len(expected_keys),
                              "resumed_episodes": len(expected_keys) - len(results),
                              "jsonl": str(jsonl_path)})
    _write(EVAL / stage / "resources.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    del agents, support
    return 0


def _screen(workers: int) -> int:
    return _run_eval_stage("screen", workers, _specs_for_screen(), SCREEN_SEEDS,
                           EVAL / "screen" / "episodes.jsonl")


def _read_records(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _summarize(rows: list[dict]) -> dict:
    import numpy as np
    successful = [int(row["length"]) for row in rows if row["success"]]
    return {"episodes": len(rows), "successes": len(successful),
            "success_rate": len(successful) / len(rows) if rows else None,
            "success_length_p50": float(np.median(successful)) if successful else None}


def _select() -> int:
    records = _read_records(EVAL / "screen/episodes.jsonl")
    output = {"conditions": {}}
    for condition in ("GSR", "GC"):
        by_step = []
        for step in STEPS:
            eval_id = f"{condition}-{step}"
            rows = [row for row in records if row["eval_id"] == eval_id]
            if len(rows) != 50 or {int(row["seed"]) for row in rows} != set(SCREEN_SEEDS):
                raise RuntimeError(f"screen records incomplete for {eval_id}: {len(rows)}")
            by_step.append({"condition": condition, "step": step,
                            "checkpoint_sha256": CHECKPOINT_HASHES[step], **_summarize(rows)})
        ranked = sorted(by_step, key=lambda row: (row["success_rate"], row["step"]), reverse=True)
        selected = ranked[:3]
        selected_steps = {row["step"] for row in selected}
        for row in by_step:
            row["selected"] = row["step"] in selected_steps
        output["conditions"][condition] = {
            "checkpoints": by_step, "top3": selected,
            "top3_mean_success_rate": sum(row["success_rate"] for row in selected) / 3,
        }
    output["passed"] = True
    _write(EVAL / "screen/selection.json", output)
    print(json.dumps(output, indent=2), flush=True)
    return 0


def _final(workers: int) -> int:
    selection = json.loads((EVAL / "screen/selection.json").read_text())
    specs = []
    for condition in ("GSR", "GC"):
        for row in selection["conditions"][condition]["top3"]:
            step = int(row["step"])
            specs.append({"condition": condition, "run": condition, "step": step,
                          "eval_id": f"FINAL-{condition}-{step}",
                          "checkpoint_sha256": CHECKPOINT_HASHES[step],
                          "n": 1 if condition == "GSR" else COUNT})
    return _run_eval_stage("final", workers, specs, FINAL_SEEDS,
                           EVAL / "final" / "episodes.jsonl")


def _rev2_final(workers: int) -> int:
    specs = []
    requested = ((4, STEPS), (8, STEPS), (32, (50_000, 250_000, 300_000)))
    for n, steps in requested:
        for step in steps:
            specs.append({"condition": "GC", "run": "GC", "step": step, "n": n,
                          "eval_id": f"GC-N{n}-{step}",
                          "checkpoint_sha256": CHECKPOINT_HASHES[step]})
    return _run_eval_stage("rev2_final", workers, specs, FINAL_SEEDS,
                           EVAL / "final" / "episodes.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g0", "g1", "g2", "g3", "calib", "p0", "p1",
                                           "screen", "select", "final", "rev2_final"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "g0":
        result = _g0()
    elif args.stage == "g1":
        result = _run_g1()
    elif args.stage == "g2":
        result = _run_g2()
    elif args.stage == "g3":
        result = _run_g3()
    elif args.stage == "calib":
        result = _run_calibration()
    elif args.stage == "p0":
        return _p0()
    elif args.stage == "p1":
        if args.workers is None:
            parser.error("p1 requires --workers")
        return _p1(args.workers, args.attempt)
    elif args.stage == "screen":
        if args.workers is None:
            parser.error("screen requires --workers")
        return _screen(args.workers)
    elif args.stage == "select":
        return _select()
    elif args.stage == "final":
        if args.workers is None:
            parser.error("final requires --workers")
        return _final(args.workers)
    elif args.stage == "rev2_final":
        if args.workers is None:
            parser.error("rev2_final requires --workers")
        return _rev2_final(args.workers)
    else:
        return 2
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
