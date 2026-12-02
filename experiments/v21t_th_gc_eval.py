#!/usr/bin/env python3
"""Tool Hang PH BC, GSR, and graph-selected GRAPH checkpoint evaluation."""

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
OUT = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th_gc"
BASE_EVAL = OUT / "eval"
EVAL = Path(os.environ.get("V21T_TH_GC_EVAL_DIR", BASE_EVAL)).resolve()
CACHE_ROOT = Path(os.environ.get("V21T_TH_GC_CACHE_DIR", EVAL / "cache")).resolve()
DATA = Path.home() / ".robomimic/tool_hang/ph/low_dim_v15.hdf5"
RUN_DIR = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th_gc/runs/GRAPH/seed0/dqc/v21t-th-gc-tool-hang-ph-graph-s0/sd00020261202_161730"
BC_RUN_DIR = ROOT / "outputs/robomimic/tool_hang_ph/v21t/runs/BC_train_only/seed0/dqc/v21t-tool_hang-ph-bc-train-only-s0/sd00020261201_171045"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
SCREEN_SEEDS = tuple(range(50))
FINAL_SEEDS = tuple(range(1000, 1050))
EXPECTED_DATA_HASH = "c5cb01b119a109a3d4842ca515906e86f1f35a8ee1a333d22b3503c1a513a8f4"
EXPECTED_ROWS = 95_962
EXPECTED_DEMOS = 200
GRAPH_DIR = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th_gc/graph"
EXPECTED_GRAPH_TARGETS = "273b8c21728e03e0aca1f96f90510c6ca9b245cf9fe6e55789c77e4371f046e5"
EXPECTED_GSR_WEIGHTS = "b6b904edca7d49768dba33c712ac22120e6aecf15c0996237b548f21b55e50ad"
GRAPH_TARGETS = GRAPH_DIR / "graph_targets.npz"
GSR_WEIGHTS = GRAPH_DIR / "gsr_retrieval_weights.npy"
COUNT = 32
LAMBDA = 1.0
RHO = 0.5
OBS_DIM = 53
SEARCH_OBS_DIM = 30
SEARCH_DIMENSIONS = tuple(range(0, 9)) + tuple(range(16, 23)) + tuple(range(30, 37)) + tuple(range(44, 51))
PREFIX_DIM = 35
FULL_DIM = 112
ACTION_DIM = 7
HORIZON = 1000
SCREEN_SPECS = tuple((condition, step) for condition in ("GSR", "GC") for step in STEPS)
CHECKPOINT_HASHES = {
    50_000: "979e2b224d1297f230b3ce27890fb2353a6dff0657f393ee7972f49a34a9ff50",
    100_000: "1fa7488c79332d0308650f66029090163e11bb7549cb3d3fa25c79cf3bd03572",
    150_000: "0cda334639995138d4d4ef6a3a108cd02375347582edfc6195d308a169b1a5ac",
    200_000: "1512905d2818e6cbed9cfdfdb9bcb65c2662d30273e49121f841ab3eb0ce7f2a",
    250_000: "285e9bda315bb0809f9fe56618f5bd0bdc2ec63cbe58e59553aa9ab982c10c64",
    300_000: "cd01b478bcf54f4a597c4b56ff400ccce248e9b29ef3603d7900839585d62861",
}
BC_STEPS = (100_000, 150_000, 200_000)
BC_CHECKPOINT_HASHES = {
    100_000: "0d45272527ffadcdae9b06ea2796faa2e3e5bdf708b6d4577cbe7e5d35454980",
    150_000: "66b8eeb0c031efb0a268b8c0480e918fb4cfe103efc0d7accc2498eaec35dd8e",
    200_000: "edccb100b32f6a4c86733dd09d9c6dbf670f694d297d5fdd4264d6498724a2ff",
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
        "root": (ROOT, "v2.1t-th-gc-eval"),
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
    import h5py
    import numpy as np
    repos = _repo_state()
    for name, row in repos.items():
        if not row["passed"]:
            raise RuntimeError(f"starting repository state failed for {name}: {row}")
    if subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "395d112", "HEAD"], check=False).returncode != 0:
        raise RuntimeError("root does not contain required v2.1.1f revision-1 ancestor 395d112")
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
    for name in ("cost_steps.npy",):
        if not (GRAPH_DIR / name).is_file():
            raise RuntimeError(f"required graph artifact missing: {GRAPH_DIR / name}")
    costs = np.load(GRAPH_DIR / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    if costs.shape != (EXPECTED_ROWS,):
        raise RuntimeError(f"cost_steps shape mismatch: {costs.shape}, expected {(EXPECTED_ROWS,)}")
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
    graph_flag_path_original = str(flag_data_path)
    if flags.get("critic_mode") != "graph":
        raise RuntimeError(f"GRAPH flags critic mode mismatch: {flags.get('critic_mode')}")
    if flag_data_path.resolve() != DATA.resolve():
        flags["robomimic_dataset_path"] = str(DATA)
        _write(flags_path, flags)
        flag_data_path = DATA
    with h5py.File(DATA, "r") as dataset_file:
        demo_names = sorted(dataset_file["data"].keys(), key=lambda name: int(name.removeprefix("demo_")))
        demo_count = len(demo_names)
        rows = sum(int(dataset_file[f"data/{name}/actions"].shape[0]) for name in demo_names)
        first = dataset_file[f"data/{demo_names[0]}"]
        observation_dim = sum(int(first[f"obs/{key}"].shape[-1]) for key in
                              ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"))
        action_dim = int(first["actions"].shape[-1])
        hdf5_lengths = [int(dataset_file[f"data/{name}/actions"].shape[0]) for name in demo_names]
    if demo_count != EXPECTED_DEMOS or rows != EXPECTED_ROWS or observation_dim != OBS_DIM or action_dim != ACTION_DIM:
        raise RuntimeError(f"Tool Hang dataset dimensions mismatch: demos={demo_count}, rows={rows}, obs={observation_dim}, actions={action_dim}")
    bc_flags_path = BC_RUN_DIR / "flags.json"
    if not bc_flags_path.is_file():
        raise RuntimeError(f"missing BC flags: {bc_flags_path}")
    bc_flags = json.loads(bc_flags_path.read_text())
    bc_data_path = Path(bc_flags.get("robomimic_dataset_path", "")).expanduser()
    bc_flag_path_original = str(bc_data_path)
    if bc_flags.get("critic_mode") != "bc":
        raise RuntimeError(f"BC flags critic mode mismatch: {bc_flags.get('critic_mode')}")
    if bc_data_path.resolve() != DATA.resolve():
        bc_flags["robomimic_dataset_path"] = str(DATA)
        _write(bc_flags_path, bc_flags)
        bc_data_path = DATA
    bc_checkpoints = {}
    for step, expected in BC_CHECKPOINT_HASHES.items():
        path = BC_RUN_DIR / f"params_{step}.pkl"
        actual = _sha256(path) if path.is_file() else None
        bc_checkpoints[str(step)] = {"path": str(path), "sha256": actual,
                                     "expected": expected, "passed": actual == expected}
        if actual != expected:
            raise RuntimeError(f"required BC checkpoint hash mismatch or missing: {bc_checkpoints[str(step)]}")
    bc_screen_path = OUT / "bc_screen_recount.json"
    if not bc_screen_path.is_file():
        raise RuntimeError(f"required BC selection recount missing: {bc_screen_path}")
    bc_screen = json.loads(bc_screen_path.read_text())
    bc_selected = [int(step) for step in bc_screen.get("top3_700", [])]
    if bc_selected != [100_000, 200_000, 150_000]:
        raise RuntimeError(f"BC top-three selection mismatch: {bc_selected}")
    from third_party.dqc.utils.robomimic import make_robomimic_env
    env = make_robomimic_env("tool_hang", seed=0, dataset_type="ph", dataset_path=str(DATA))
    try:
        horizon = int(env.max_episode_length)
    finally:
        env.close()
    if horizon != HORIZON:
        raise RuntimeError(f"Tool Hang max_episode_length={horizon}, expected {HORIZON}")
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
                         capture_output=True, text=True, check=False)
    gpu_rows = [line.strip() for line in gpu.stdout.splitlines()[1:] if line.strip()]
    if gpu.returncode != 0 or gpu_rows:
        raise RuntimeError(f"G0 requires no GPU compute processes: {gpu.stdout}")
    result = {"passed": True, "repositories": repos, "submodule_pointers": pointers,
              "root_ancestor_395d112": True, "bench_python": str(bench),
              "dataset": {"path": str(DATA), "sha256": actual_data_hash, "demos": demo_count,
                          "rows": rows, "observation_dim": observation_dim,
                          "action_dim": action_dim, "demo_ids": demo_names,
                          "demo_lengths": hdf5_lengths, "passed": True},
              "graph_artifacts": graph_hashes, "flags": {"path": str(flags_path),
                  "original_robomimic_dataset_path": graph_flag_path_original,
                  "robomimic_dataset_path": str(flag_data_path), "critic_mode": flags["critic_mode"]},
              "checkpoints": checkpoints,
              "cost_steps": {"path": str(GRAPH_DIR / "cost_steps.npy"), "shape": list(costs.shape)},
              "bc_flags": {"path": str(bc_flags_path),
                  "original_robomimic_dataset_path": bc_flag_path_original,
                  "robomimic_dataset_path": str(bc_data_path), "critic_mode": bc_flags["critic_mode"]},
              "bc_checkpoints": bc_checkpoints,
              "bc_selection": {"path": str(bc_screen_path), "top3_700": bc_selected},
              "success_termination_evidence": [
                  "third_party/qc/envs/robomimic_utils.py:309-318",
                  "third_party/dqc/utils/evaluation.py:102-126",
                  "experiments/v21t_toolhang_bc_eval.py:232-239"],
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
        "tool_hang", str(DATA), protocol="absorbing_goal", dataset_type="ph",
        cache_dir=str(CACHE_ROOT / "robomimic"),
    )
    attach_graph_targets(fields, GRAPH_TARGETS, data.dataset_id, horizon=5, gamma=0.995)
    attach_bc_weights(fields, GSR_WEIGHTS, data.dataset_id)
    return fields, data


def _load_agents(specs: list[dict], *, gpu_stage: str) -> dict:
    """Restore BC or GRAPH EMA actors and install the GRAPH 300k critic only for GC."""
    import flax
    import jax
    import numpy as np
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent

    fields, data = _load_training_fields()
    dataset = Dataset.create(**fields)
    flags_by_source = {
        "GRAPH": json.loads((RUN_DIR / "flags.json").read_text()),
        "BC": json.loads((BC_RUN_DIR / "flags.json").read_text()),
    }
    templates = {}
    configs = {}
    for source, flags in flags_by_source.items():
        config = ConfigDict(flags["agent"])
        config.critic_mode = flags["critic_mode"]
        config["bc_weight_mode"] = flags["agent"].get("bc_weight_mode", "none")
        sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
        sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
        templates[source] = agents[config["agent_name"]].create(0, sample, config)
        configs[source] = config
    graph_critic = restore_agent(templates["GRAPH"], str(RUN_DIR), 300_000)
    critic_params = flax.core.unfreeze(graph_critic.network.params)
    critic_modules = {name: critic_params[name] for name in
                      ("modules_action_critic", "modules_target_action_critic") if name in critic_params}
    if "modules_action_critic" not in critic_modules or "modules_target_action_critic" not in critic_modules:
        raise RuntimeError("300k GRAPH checkpoint lacks the action critic modules")
    critic_hash = _tree_sha256(critic_modules["modules_action_critic"])
    restored = {}
    by_step = {}
    for spec in specs:
        step = int(spec["step"])
        condition = spec["condition"]
        if condition not in ("BC", "GSR", "GC"):
            raise ValueError(f"unknown policy condition {condition!r}")
        source = "BC" if condition == "BC" else "GRAPH"
        source_key = (source, step)
        if source_key not in by_step:
            source_dir = BC_RUN_DIR if source == "BC" else RUN_DIR
            actor_agent = restore_agent(templates[source], str(source_dir), step)
            if source == "GRAPH":
                actor_params = flax.core.unfreeze(actor_agent.network.params)
                actor_params.update(critic_modules)
                if isinstance(actor_agent.network.params, flax.core.FrozenDict):
                    actor_params = flax.core.freeze(actor_params)
                actor_agent = actor_agent.replace(
                    network=actor_agent.network.replace(params=jax.device_put(actor_params)),
                    ema_actor_params=jax.device_put(actor_agent.ema_actor_params),
                )
            else:
                actor_agent = actor_agent.replace(
                    ema_actor_params=jax.device_put(actor_agent.ema_actor_params),
                )
            jax.block_until_ready(actor_agent.ema_actor_params)
            by_step[source_key] = actor_agent
        eval_id = spec.get("eval_id", f"{condition}-{step}")
        hashes = BC_CHECKPOINT_HASHES if source == "BC" else CHECKPOINT_HASHES
        restored[eval_id] = {"agent": by_step[source_key], "run": source, "condition": condition,
                             "step": step, "checkpoint_sha256": hashes[step],
                             "critic_sha256": critic_hash if condition == "GC" else None,
                             "config": configs[source],
                             "n": int(spec.get("n", 1 if condition in ("BC", "GSR") else COUNT))}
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
        "search_observations": support / "observations_search_30d.npy",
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
    if obs.shape != (EXPECTED_ROWS, OBS_DIM) or actions.shape != (EXPECTED_ROWS, ACTION_DIM):
        raise RuntimeError(f"Tool Hang data memmap dimensions mismatch: {obs.shape}, {actions.shape}")
    offsets = np.asarray(data.demo_offsets, dtype=np.int64)
    if len(offsets) != EXPECTED_DEMOS + 1 or int(offsets[-1]) != EXPECTED_ROWS:
        raise RuntimeError(f"Tool Hang demo boundaries mismatch: {offsets.shape}, {offsets[-1]}")
    search_obs = np.lib.format.open_memmap(
        paths["search_observations"], mode="w+", dtype=np.float32,
        shape=(EXPECTED_ROWS, SEARCH_OBS_DIM),
    )
    for start in range(0, EXPECTED_ROWS, 4096):
        end = min(start + 4096, EXPECTED_ROWS)
        search_obs[start:end] = np.asarray(obs[start:end][:, list(SEARCH_DIMENSIONS)], dtype=np.float32)
    search_obs.flush()
    action_chunks = np.lib.format.open_memmap(
        paths["action_chunks"], mode="w+", dtype=np.float32, shape=(EXPECTED_ROWS, PREFIX_DIM)
    )
    offsets4 = np.arange(5, dtype=np.int64)[None, :]
    for lo_raw, hi_raw in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        acts = np.asarray(actions[lo:hi], dtype=np.float32)
        pos = np.arange(hi - lo, dtype=np.int64)[:, None]
        indices = np.minimum(pos + offsets4, hi - lo - 1)
        action_chunks[lo:hi] = acts[indices].reshape(hi - lo, PREFIX_DIM)
    action_chunks.flush()
    obs_mean, obs_std = _memmap_mean_std(search_obs)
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
        block = np.asarray(search_obs[start:end], dtype=np.float64)
        normalized = (block[:, obs_active] - obs_mean[obs_active]) / obs_std_safe[obs_active]
        z64[start:end] = normalized
        z32[start:end] = normalized.astype(np.float32)
    z32.flush(); z64.flush()
    metadata = {
        "task": "tool_hang", "dataset_type": "ph", "source_path": str(DATA),
        "source_sha256": EXPECTED_DATA_HASH, "rows": int(len(obs)), "demo_count": int(len(offsets) - 1),
        "observation_dim": OBS_DIM, "search_observation_dim": SEARCH_OBS_DIM,
        "search_dimensions": list(SEARCH_DIMENSIONS), "action_dim": ACTION_DIM,
        "prefix_dim": PREFIX_DIM,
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
        raw = raw[:, np.asarray(SEARCH_DIMENSIONS, dtype=np.int64)]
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
    """Port of v2.1.1f experiments/v21_1f_graph_select.py::_advantages_by_row."""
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
    """v2.1.1f selection rule with Tool Hang's 7D actions and 112D proposals."""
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
            candidate = proposals[i, :11 * ACTION_DIM].reshape(11, ACTION_DIM)
            previous_suffix = previous[5 * ACTION_DIM:16 * ACTION_DIM].reshape(11, ACTION_DIM)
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
    observations = np.load(CACHE_ROOT / "robomimic/observations.npy", mmap_mode="r", allow_pickle=False)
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
    result = {"gate": "G2", "actor_observation_dim": OBS_DIM,
              "search_observation_dim": SEARCH_OBS_DIM,
              "search_dimensions": list(SEARCH_DIMENSIONS),
              "active_dimensions": int(len(metadata["active_observation_dims"])),
              "excluded_dimensions": metadata["excluded_observation_dims"],
              "topk_gpu_float32": 512, "exact_refinement_float64": 16,
              "same_demo_excluded_mode": summaries["same_demo_excluded"],
              "no_exclusion_mode": summaries["no_exclusion"], "passed": bool(all_passed)}
    _write(EVAL / "g2.json", result)
    if not all_passed:
        raise RuntimeError(f"G2 failed: {json.dumps(result)}")
    del search, fields, data
    return result


def _run_g3() -> dict:
    import numpy as np
    fields, data = _load_training_fields()
    costs = np.load(GRAPH_DIR / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.asarray(data.demo_offsets, dtype=np.int64)
    g0 = json.loads((EVAL / "g0.json").read_text())
    hdf5_lengths = np.asarray(g0["dataset"]["demo_lengths"], dtype=np.int64)
    loader_lengths = np.diff(offsets)
    hdf5_boundaries = np.concatenate(([0], np.cumsum(hdf5_lengths, dtype=np.int64)))
    row_aligned = bool(
        len(data.observations) == len(costs) == EXPECTED_ROWS
        and len(offsets) == EXPECTED_DEMOS + 1 and int(offsets[0]) == 0
        and int(offsets[-1]) == EXPECTED_ROWS
        and np.array_equal(offsets, hdf5_boundaries)
        and np.array_equal(loader_lengths, hdf5_lengths)
    )
    advantages, _ = _advantages_by_row(offsets, costs)
    advantage64 = np.asarray(advantages, dtype=np.float64)
    passed = row_aligned
    result = {"gate": "G3", "rows_data_cost_steps": [len(data.observations), len(costs)],
              "expected_rows": EXPECTED_ROWS, "demo_offsets_count": len(offsets),
              "demo_rows_last": int(offsets[-1]),
              "demo_boundaries_equal_hdf5": bool(np.array_equal(offsets, hdf5_boundaries)),
              "demo_lengths_equal_hdf5": bool(np.array_equal(loader_lengths, hdf5_lengths)),
              "A_distribution_report_only": {
                  "A_zero_fraction": float(np.mean(advantage64 == 0.0)),
                  "A_negative_fraction": float(np.mean(advantage64 < 0.0)),
                  "A_min": float(np.min(advantage64)),
                  "A_gt_1e-6_rows": int(np.count_nonzero(advantage64 > 1e-6)),
              },
              "A_definition": "A = C(j) - ((e_j-j)+C(e_j)); e_j=min(j+5,demo_last)",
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
    active_raw = [SEARCH_DIMENSIONS[i] for i in metadata["active_observation_dims"]]
    constant_raw = [SEARCH_DIMENSIONS[i] for i in metadata["excluded_observation_dims"]]
    all_search_dims = set(SEARCH_DIMENSIONS)
    result = {"passed": bool(np.isfinite(q).all() and q[1] > 0.0),
              "rows": n, "tau": float(q[1]), "self_u_p50": float(q[0]),
              "self_u_p90": float(q[1]), "self_u_p99": float(q[2]),
              "actor_observation_dim": OBS_DIM, "search_observation_dim": SEARCH_OBS_DIM,
              "used_dimensions": active_raw,
              "constant_dimensions_excluded_from_search": constant_raw,
              "relative_sensor_and_progress_dimensions_excluded": sorted(set(range(OBS_DIM)) - all_search_dims),
              "active_dimension_indices_within_search_vector": metadata["active_observation_dims"],
              "excluded_dimension_indices_within_search_vector": metadata["excluded_observation_dims"],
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
        env = make_robomimic_env("tool_hang", seed=0, dataset_type="ph", dataset_path=dataset_path)
        if int(env.max_episode_length) != HORIZON:
            raise RuntimeError(f"worker env horizon is {env.max_episode_length}, expected {HORIZON}")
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
                max_frames = int(task.get("max_frames", HORIZON))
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
                    actions = np.clip(actions, -1.0, 1.0).reshape(5, ACTION_DIM)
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
                result = {**task, "success": bool(success), "success_1000": bool(success),
                          "success_700": bool(success and frames <= 700),
                          "t_star": int(frames) if success else None, "length": int(frames),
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
    if actor_info["condition"] in ("BC", "GSR"):
        sample_key = jax.random.split(key, 1)[0]
        noise = jax.random.normal(sample_key, (FULL_DIM,), dtype=jnp.float32)
        actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
        full = agent.compute_flow_actions(jnp.asarray(observation, dtype=jnp.float32), noise,
                                          actor_params=actor_params)
        actions = np.asarray(jax.device_get(full), dtype=np.float32).reshape(FULL_DIM)[:PREFIX_DIM]
        return np.clip(actions, -1.0, 1.0), time.perf_counter() - started, None
    if support_context is None:
        raise RuntimeError("Graph Critic policy requires Tool Hang support context")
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
    selection = {"decision": int(decision), "candidate_scores": scores.tolist(),
                 "candidate_u": support.astype(np.float64).tolist(),
                 "candidate_vprime": np.asarray(vprime, dtype=np.float64).tolist(),
                 "nearest_demo_row": nearest_rows.astype(np.int64).tolist(),
                 "candidate_graph_advantage": advantage.astype(np.float64).tolist(),
                 "selected_index": int(selected),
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
        raise FileNotFoundError(f"Tool Hang tau calibration missing: {calib_path}")
    calib = json.loads(calib_path.read_text())
    if not calib.get("passed"):
        raise RuntimeError("Tool Hang tau calibration did not pass")
    global TAU
    TAU = float(calib["tau"])
    metadata = _prepare_search_cache()
    search = _GpuSearch(metadata)
    fields, data = _load_training_fields()
    costs = np.load(GRAPH_DIR / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    advantages, end_rows = _advantages_by_row(np.asarray(data.demo_offsets, dtype=np.int64), costs)
    if len(advantages) != int(metadata["rows"]):
        raise RuntimeError("Tool Hang graph advantage rows do not match support-search rows")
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
    specs = ([{"condition": "BC", "run": "BC", "step": step,
               "eval_id": f"BC-{step}"} for step in BC_STEPS]
             + [{"condition": condition, "run": condition, "step": step,
                 "eval_id": f"{condition}-{step}"} for condition, step in SCREEN_SPECS])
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
    workers = min(int(physical) - 2, math.floor((0.7 * cap - main_pss) / pw)) if physical and pw else 0
    passed = bool(physical and physical > 2 and pw > 0 and workers >= 1)
    metrics = _stage_metrics("P0", started, len(results), inference, 2, worker_memory)
    record = {**metrics, "P_main_bytes": main_pss, "P_w_bytes": pw,
              "physical_cores": physical, "W": workers, "memory_cap_bytes": cap,
              "formula": "min(physical_cores-2, floor((0.70*MemoryMax-P_main)/P_w))",
              "P_main_after": ["three BC EMA actors", "six GRAPH EMA actors", "300k critic modules",
                               "GPU observation index", "graph A"],
              "probe_conditions": ["GSR N=1", "Graph Critic N=32"],
              "probe_frames_each": 100, "passed": passed}
    _write(EVAL / "p0.json", record)
    print(json.dumps(record, indent=2), flush=True)
    del agents, support
    return 0 if passed else 4


def _p1(workers: int, attempt: int = 1) -> int:
    started = time.perf_counter()
    specs = [
        {"condition": "GSR", "run": "GSR", "step": 50_000,
         "eval_id": "P1-GSR-N1-50000", "n": 1},
        {"condition": "GC", "run": "GC", "step": 50_000,
         "eval_id": "P1-GC-N32-50000", "n": 32},
    ]
    agents = _load_agents(specs, gpu_stage="p1")
    support = _load_support_context()
    tasks = []
    for spec in specs:
        for seed in range(4):
            tasks.append({"eval_id": spec["eval_id"], "condition": spec["condition"],
                          "run": spec["run"], "step": 50_000, "n": int(spec["n"]),
                          "m": max(2, int(spec["n"]) // 4) if spec["condition"] == "GC" else None,
                          "checkpoint_sha256": CHECKPOINT_HASHES[50_000], "seed": seed,
                          "capture_action_trace": True, "capture_integration_state": True})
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
        one_passed = bool(a["success"] == b["success"] and a.get("t_star") == b.get("t_star")
                          and a["length"] == b["length"]
                          and a["decision_count"] == b["decision_count"] and selector_equal
                          and action_lengths_equal and action_diff == 0.0
                          and state_lengths_equal and state_diff <= 1e-9)
        comparisons.append({"eval_id": key[0], "seed": key[1],
                           "success_equal": a["success"] == b["success"],
                           "t_star_equal": a.get("t_star") == b.get("t_star"),
                           "length_equal": a["length"] == b["length"],
                           "decision_count_equal": a["decision_count"] == b["decision_count"],
                           "selection_index_stage_step_equal": selector_equal,
                           "selection_decisions": len(trace_a),
                           "action_max_abs_diff": action_diff,
                           "integration_state_max_abs_diff": state_diff,
                           "passed": one_passed})
    passed = len(comparisons) == 8 and all(row["passed"] for row in comparisons)
    metrics = _stage_metrics("P1", started, 16, inf1 + infw, workers, mem1 + memw)
    cap = int(os.environ["V21T_MEMORY_CAP_BYTES"])
    record = {**metrics, "attempt": int(attempt), "W": workers, "memory_cap_bytes": cap,
              "policies": [{"condition": "GSR", "n": 1}, {"condition": "GC", "n": 32, "m": 8}],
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
    successful_1000 = [row for row in rows if bool(row["success"])]
    successful_700 = [int(row["t_star"]) for row in rows
                      if row.get("t_star") is not None and int(row["t_star"]) <= 700]
    return {"episodes": len(rows), "successes_700": len(successful_700),
            "success_700_rate": len(successful_700) / len(rows) if rows else None,
            "success_700_t_star_p50": float(np.median(successful_700)) if successful_700 else None,
            "successes_1000": len(successful_1000),
            "success_1000_rate": len(successful_1000) / len(rows) if rows else None}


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
        ranked = sorted(by_step, key=lambda row: (row["success_700_rate"], row["step"]), reverse=True)
        selected = ranked[:3]
        selected_steps = {row["step"] for row in selected}
        for row in by_step:
            row["selected"] = row["step"] in selected_steps
        output["conditions"][condition] = {
            "checkpoints": by_step, "top3": selected,
            "top3_mean_success_700_rate": sum(row["success_700_rate"] for row in selected) / 3,
        }
    output["passed"] = True
    _write(EVAL / "screen/selection.json", output)
    print(json.dumps(output, indent=2), flush=True)
    return 0


def _final(workers: int) -> int:
    selection = json.loads((EVAL / "screen/selection.json").read_text())
    specs = [{"condition": "BC", "run": "BC", "step": step,
              "eval_id": f"FINAL-BC-{step}", "checkpoint_sha256": BC_CHECKPOINT_HASHES[step], "n": 1}
             for step in (100_000, 200_000, 150_000)]
    for row in selection["conditions"]["GSR"]["top3"]:
        step = int(row["step"])
        specs.append({"condition": "GSR", "run": "GSR", "step": step,
                      "eval_id": f"FINAL-GSR-{step}",
                      "checkpoint_sha256": CHECKPOINT_HASHES[step], "n": 1})
    for n in (32, 4, 8):
        for step in STEPS:
            specs.append({"condition": "GC", "run": "GC", "step": step, "n": n,
                          "eval_id": f"FINAL-GC-N{n}-{step}",
                          "checkpoint_sha256": CHECKPOINT_HASHES[step]})
    return _run_eval_stage("final", workers, specs, FINAL_SEEDS,
                           EVAL / "final" / "episodes.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g0", "g1", "g2", "g3", "calib", "p0", "p1",
                                           "screen", "select", "final"))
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
    else:
        return 2
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
