#!/usr/bin/env python3
"""v2.1wb worse/better subsets, graph gates, training and evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
GAMMA = 0.995
H = 5
FRACTIONS = {"can": 0.20, "square": 0.50}
SOURCE_HASHES = {
    "can": "c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7",
    "square": "da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d",
}
WO_HASHES = {
    "can": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
    "square": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
}
OUT = ROOT / "outputs/robomimic/v21wb"


def _task_out(task: str) -> Path:
    return ROOT / f"outputs/robomimic/{task}_mh/v21wb"


def _subset(task: str) -> Path:
    return _task_out(task) / "data/wb_subset.hdf5"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_sha256(tree) -> str:
    import jax
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _write(path: Path, value, *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return _decode(value.item())
    return value


def _source(task: str) -> Path:
    return Path.home() / f".robomimic/{task}/mh/low_dim_v15.hdf5"


def _quality_masks(h5, demo_names: list[str]) -> dict[str, list[str]]:
    result = {}
    for skill in ("better", "okay", "worse"):
        key = f"mask/{skill}"
        if key not in h5:
            raise RuntimeError(f"required quality key is absent: {key}")
        result[skill] = [_decode(x) for x in h5[key][:]]
    flattened = [name for values in result.values() for name in values]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(demo_names):
        raise RuntimeError("better/okay/worse masks do not partition source demos")
    return result


def stage_data(task: str) -> dict:
    import h5py
    from experiments.v21_gsr_composition import _first_move

    if task not in FRACTIONS:
        raise ValueError(task)
    source = _source(task)
    digest = _sha256(source)
    if digest != SOURCE_HASHES[task]:
        raise RuntimeError(f"source SHA256 mismatch for {task}: {digest}")
    with h5py.File(source, "r") as src:
        names = sorted(src["data"], key=lambda x: int(x.removeprefix("demo_")))
        masks = _quality_masks(src, names)
        better_count = int(round(FRACTIONS[task] * len(masks["better"])))
        rng = np.random.default_rng(0)
        picked_better = sorted(
            rng.choice(masks["better"], size=better_count, replace=False).tolist(),
            key=lambda x: int(x.removeprefix("demo_")))
        picked = {"worse": list(masks["worse"]), "better": picked_better, "okay": []}
        chosen = set(picked["worse"] + picked["better"])
        selected = [name for name in names if name in chosen]
        output = _subset(task)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            manifest = _task_out(task) / "g0_selection.json"
            if not manifest.is_file():
                raise FileExistsError(f"partial WB subset exists without manifest: {output}")
            old = json.loads(manifest.read_text())
            if (old.get("selected_demo_ids") != selected or old.get("source_sha256") != digest
                    or old.get("subset_sha256") != _sha256(output)):
                raise RuntimeError(f"existing WB subset differs from seed-0 selection: {output}")
        else:
            temp = output.with_suffix(".hdf5.tmp")
            temp.unlink(missing_ok=True)
            with h5py.File(temp, "w") as dst:
                for key, value in src.attrs.items():
                    dst.attrs[key] = value
                data_group = dst.create_group("data")
                for key, value in src["data"].attrs.items():
                    if key == "total":
                        data_group.attrs[key] = len(selected)
                    elif key in ("num_samples", "num_transitions"):
                        data_group.attrs[key] = int(sum(len(src[f"data/{n}/actions"]) for n in selected))
                    else:
                        data_group.attrs[key] = value
                for name in selected:
                    src.copy(f"data/{name}", data_group, name=name)
                masks_group = dst.create_group("mask")
                for skill in ("better", "okay", "worse"):
                    values = [name for name in picked[skill] if name in chosen]
                    masks_group.create_dataset(skill, data=np.asarray(values, dtype=h5py.string_dtype("utf-8")))
            os.replace(temp, output)

        lengths_by_quality = {skill: [] for skill in ("worse", "better")}
        rows_by_quality = {skill: 0 for skill in ("worse", "better")}
        failed_moves = {skill: [] for skill in ("worse", "better")}
        selected_successes = {skill: 0 for skill in ("worse", "better")}
        source_lengths = []
        for name in names:
            length = int(src[f"data/{name}"].attrs["num_samples"])
            source_lengths.append(length)
            if name not in chosen:
                continue
            skill = "worse" if name in masks["worse"] else "better"
            group = src[f"data/{name}"]
            lengths_by_quality[skill].append(length)
            rows_by_quality[skill] += length
            rewards = np.asarray(group["rewards"], dtype=np.float32).reshape(-1)
            selected_successes[skill] += int(np.any(rewards > 0))
            if not np.any(rewards > 0):
                obs = np.concatenate([np.asarray(group[f"obs/{key}"]) for key in (
                    "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")], axis=-1)
                failed_moves[skill].append(_first_move(task, obs) is not None)

    subset_hash = _sha256(output)
    wo_path = ROOT / f"outputs/robomimic/{task}_mh/v21/g0_selection.json"
    wo = json.loads(wo_path.read_text())
    wo_worse = wo["selected_demo_ids_by_quality"]["worse"]
    if set(wo_worse) != set(picked["worse"]):
        raise RuntimeError(f"{task}: WB worse demo IDs differ from WO worse IDs")

    def length_stats(values):
        return [float(x) for x in np.quantile(values, [.1, .5, .9])] + [int(max(values))]

    quality_counts = {skill: len(masks[skill]) for skill in ("worse", "better", "okay")}
    selected_ids = {skill: picked[skill] for skill in ("worse", "better", "okay")}
    record = {
        "task": task, "source_path": str(source), "source_sha256": digest,
        "subset_path": str(output), "subset_sha256": subset_hash,
        "filter_keys": ["mask/better", "mask/okay", "mask/worse"],
        "quality_demo_counts_source": quality_counts,
        "composition": {"worse": len(picked["worse"]), "better": len(picked["better"]), "okay": 0},
        "selected_transition_rows_by_quality": rows_by_quality,
        "selected_transition_rows": int(sum(rows_by_quality.values())),
        "selected_demo_ids_by_quality": selected_ids, "selected_demo_ids": selected,
        "length_p10_p50_p90_max_by_quality": {
            skill: length_stats(lengths_by_quality[skill]) for skill in ("worse", "better")},
        "selected_success_demos_by_quality": selected_successes,
        "failed_demos_with_first_movement_by_quality": {
            skill: {"count": len(failed_moves[skill]), "moved": int(sum(failed_moves[skill]))}
            for skill in ("worse", "better")},
        "selection": {"seed": 0, "fraction_of_better": FRACTIONS[task],
                      "selected_better_count": better_count,
                      "count_rule": "all worse plus round(fraction * better demos), NumPy default_rng(0), source order"},
        "gates": {"worse_ids_equal_wo": True, "better_count_correct": better_count == int(round(FRACTIONS[task] * quality_counts["better"])),
                  "okay_count_zero": len(picked["okay"]) == 0},
    }
    record["gates"]["passed"] = all(record["gates"].values())
    _write(_task_out(task) / "g0_selection.json", record, replace=(_task_out(task) / "g0_selection.json").exists())
    return record


def _configure_graph(task: str):
    import experiments.v21_gsr_composition as composition
    import experiments.v21b_local_rate_graph as graph

    composition._out = _task_out
    composition._subset_path = _subset
    graph.OUT_NAME = "v21wb"
    graph.QUALITY_SKILLS = ("worse", "better")
    graph._subset_path = _subset
    graph._load_data = composition._load_data

    def validate(task_name: str, data) -> dict:
        manifest = json.loads((_task_out(task_name) / "g0_selection.json").read_text())
        subset_hash = _sha256(_subset(task_name))
        import h5py
        with h5py.File(_subset(task_name), "r") as h5:
            names = sorted(h5["data"], key=lambda x: int(x.removeprefix("demo_")))
            embedded = {skill: [_decode(x) for x in h5[f"mask/{skill}"][:]]
                        for skill in ("better", "okay", "worse")}
        passed = bool(
            subset_hash == manifest["subset_sha256"]
            and tuple(names) == tuple(data.demo_names) == tuple(manifest["selected_demo_ids"])
            and embedded == manifest["selected_demo_ids_by_quality"]
            and not embedded["okay"]
            and set(embedded["worse"]) == set(json.loads(
                (ROOT / f"outputs/robomimic/{task_name}_mh/v21/g0_selection.json").read_text()
            )["selected_demo_ids_by_quality"]["worse"])
        )
        return {"passed": passed, "subset_path": str(_subset(task_name)),
                "subset_sha256": subset_hash, "demo_count": len(names),
                "row_count": len(data.observations), "composition": manifest["composition"],
                "worse_ids_equal_wo": passed, "okay_demo_count": len(embedded["okay"]),
                "selected_demo_ids_by_quality": embedded}

    graph._validate_g0 = validate
    return graph


def stage_audit(task: str, watch) -> dict:
    graph = _configure_graph(task)
    result = graph.stage_audit(task, watch)
    gates = result["G0"].get("passed", False) and result["G1_pre_graph"].get("passed", False)
    result["passed"] = bool(gates)
    _write(_task_out(task) / "audit.json", result, replace=True)
    return result


def stage_graph(task: str, watch) -> dict:
    graph = _configure_graph(task)
    result = graph.stage_graph(task, watch)
    _write(_task_out(task) / "graph/gates.json", result, replace=True)
    return result


def _prepare_memmaps(task: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    import h5py
    task_dir = OUT / "subset_memmap" / task
    task_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: task_dir / f"{name}.npy" for name in ("observations", "actions", "action_chunks")}
    meta_path = task_dir / "metadata.json"
    if meta_path.is_file() and all(path.is_file() for path in paths.values()):
        metadata = json.loads(meta_path.read_text())
        if metadata.get("source_sha256") != _sha256(_subset(task)):
            raise RuntimeError(f"{task}: existing memmap source hash mismatch")
        return (metadata, np.load(paths["observations"], mmap_mode="r", allow_pickle=False),
                np.load(paths["actions"], mmap_mode="r", allow_pickle=False),
                np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False))
    if any(path.exists() for path in (*paths.values(), meta_path)):
        raise FileExistsError(f"partial v2.1wb memmap at {task_dir}")
    with h5py.File(_subset(task), "r") as h5:
        names = sorted(h5["data"], key=lambda x: int(x.removeprefix("demo_")))
        lengths = [int(h5[f"data/{name}"].attrs["num_samples"]) for name in names]
        total = sum(lengths)
        obs_mm = np.lib.format.open_memmap(paths["observations"], mode="w+", dtype=np.float32, shape=(total, 23))
        act_mm = np.lib.format.open_memmap(paths["actions"], mode="w+", dtype=np.float32, shape=(total, 7))
        chunk_mm = np.lib.format.open_memmap(paths["action_chunks"], mode="w+", dtype=np.float32, shape=(total, 35))
        cursor = 0
        for name, count in zip(names, lengths):
            group = h5[f"data/{name}"]
            obs = np.concatenate([np.asarray(group[f"obs/{key}"], dtype=np.float32) for key in (
                "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")], axis=-1)
            actions = np.asarray(group["actions"], dtype=np.float32)
            if obs.shape != (count, 23) or actions.shape != (count, 7):
                raise RuntimeError(f"{task}/{name}: unexpected observations/actions {obs.shape}/{actions.shape}")
            obs_mm[cursor:cursor + count] = obs
            act_mm[cursor:cursor + count] = actions
            idx = np.minimum(np.arange(count)[:, None] + np.arange(5)[None, :], count - 1)
            chunk_mm[cursor:cursor + count] = actions[idx].reshape(count, 35)
            cursor += count
        obs_mm.flush(); act_mm.flush(); chunk_mm.flush()
    mean = np.asarray(obs_mm, dtype=np.float64).mean(axis=0)
    std = np.asarray(obs_mm, dtype=np.float64).std(axis=0)
    action_std = np.asarray(chunk_mm, dtype=np.float64).std(axis=0)
    std[std < 1e-8] = 1.0
    action_std[action_std < 1e-8] = 1.0
    metadata = {
        "task": task, "source_path": str(_subset(task)), "source_sha256": _sha256(_subset(task)),
        "rows": int(total), "demos": len(names), "demo_order": names, "demo_lengths": lengths,
        "observation_feature_order": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"],
        "observation_mean": mean.tolist(), "observation_std": std.tolist(),
        "action_chunk_std_35d": action_std.tolist(),
        "action_chunk_rule": "five consecutive actions clipped to the same demo final action",
        "files": {key: str(path) for key, path in paths.items()},
    }
    _write(meta_path, metadata)
    return metadata, obs_mm, act_mm, chunk_mm


def _self_u(task: str, metadata: dict, obs_mm, chunk_mm, action_std: np.ndarray) -> np.ndarray:
    import h5py
    from scipy.spatial import cKDTree
    names = metadata["demo_order"]
    lengths = metadata["demo_lengths"]
    with h5py.File(_subset(task), "r") as h5:
        actual_names = sorted(h5["data"], key=lambda x: int(x.removeprefix("demo_")))
    if names != actual_names or sum(lengths) != len(obs_mm):
        raise RuntimeError("WB subset order or row count differs from memmap")
    obs_z = (np.asarray(obs_mm, dtype=np.float64) - np.asarray(metadata["observation_mean"])) / np.asarray(metadata["observation_std"])
    all_rows = np.arange(len(obs_mm), dtype=np.int64)
    output = np.empty(len(obs_mm), dtype=np.float32)
    cursor = 0
    for length in lengths:
        own = np.arange(cursor, cursor + length, dtype=np.int64)
        other = np.concatenate((all_rows[:cursor], all_rows[cursor + length:]))
        tree = cKDTree(obs_z[other], compact_nodes=True, balanced_tree=True)
        _, near = tree.query(obs_z[own], k=16, workers=1)
        refs = other[np.asarray(near, dtype=np.int64)]
        for start in range(0, length, 64):
            end = min(start + 64, length)
            reference_chunks = np.asarray(chunk_mm[refs[start:end]], dtype=np.float64)
            candidates = np.asarray(chunk_mm[own[start:end]], dtype=np.float64)
            delta = (candidates[:, None, :] - reference_chunks) / action_std
            output[cursor + start:cursor + end] = np.sqrt(np.sum(delta * delta, axis=-1)).min(axis=1).astype(np.float32)
        cursor += length
    return output


def stage_support(task: str) -> dict:
    metadata, obs, _, chunks = _prepare_memmaps(task)
    action_std = np.asarray(metadata["action_chunk_std_35d"], dtype=np.float64)
    self_u = _self_u(task, metadata, obs, chunks, action_std)
    p10, p50, p90, p99 = np.percentile(self_u.astype(np.float64), [10, 50, 90, 99])
    result = {"task": task, "subset_sha256": metadata["source_sha256"], "rows": metadata["rows"],
              "self_u_definition": "35D row action chunk to nearest among 16 observation-nearest rows outside same demo",
              "self_u_count": int(len(self_u)), "self_u_p10": float(p10), "self_u_p50": float(p50),
              "self_u_p90": float(p90), "self_u_p99": float(p99), "tau": float(p90),
              "used_lambda": 1.0, "memmap_metadata": str(OUT / "subset_memmap" / task / "metadata.json")}
    path = OUT / f"calib_{task}.json"
    if path.exists():
        old = json.loads(path.read_text())
        for key in ("subset_sha256", "rows", "tau", "self_u_p50", "self_u_p90", "self_u_p99"):
            if old.get(key) != result.get(key):
                raise RuntimeError(f"existing calibration mismatch at {key}: {path}")
        result["reused"] = True
    else:
        result["reused"] = False
        _write(path, result)
    return result


def _load_wb_fields(task: str):
    from utils.robomimic import load_robomimic_fields
    return load_robomimic_fields(task, str(_subset(task)), protocol="absorbing_goal", dataset_type="mh")


def _agent_config(critic_mode: str):
    from agents.dqc import get_config
    cfg = get_config()
    graph_mode = critic_mode == "graph"
    cfg.update({
        "critic_mode": critic_mode, "actor_type": "adaln_zero", "actor_pred_horizon": 16,
        "policy_chunk_size": 5, "actor_hidden_dims": (512, 512, 512, 512),
        "actor_layer_norm": True, "actor_lr_schedule": "warmup_cosine_500_300000",
        "flow_steps": 10, "discount": GAMMA, "lr": 3e-4, "batch_size": 256,
        "best_of_n": 32, "bc_weight_mode": "external" if graph_mode else "none",
        "backup_horizon": H if graph_mode else 16,
        "use_chunk_critic": not graph_mode,
        "graph_target_level": "action" if graph_mode else "chunk",
    })
    return cfg


def _attach_graph_data(task: str, fields: dict, data) -> tuple[dict, dict]:
    from utils.robomimic import attach_bc_weights, attach_graph_targets
    graph_dir = _task_out(task) / "graph"
    target_path = graph_dir / "graph_targets.npz"
    weight_path = graph_dir / "gsr_retrieval_weights.npy"
    target = attach_graph_targets(fields, target_path, data.dataset_id, horizon=H, gamma=GAMMA)
    weight = attach_bc_weights(fields, weight_path, data.dataset_id)
    return target, weight


def stage_b0(task: str) -> dict:
    import jax
    from agents import agents
    from agents.dqc import actor_warmup_cosine_lr
    from utils.datasets import CSingleDataset, Dataset

    graph_gate = json.loads((_task_out(task) / "graph/gates.json").read_text())
    if not graph_gate.get("passed"):
        raise RuntimeError(f"{task}: graph G1/G2/G3/G4 gates failed")
    fields, data = _load_wb_fields(task)
    _, weight_meta = _attach_graph_data(task, fields, data)
    weights = np.load(_task_out(task) / "graph/gsr_retrieval_weights.npy", mmap_mode="r", allow_pickle=False)
    cfg = _agent_config("graph")
    sampler = CSingleDataset(Dataset.create(**fields), cfg, robomimic_absorbing_goals=True)
    row = int(sampler.dataset.valid_idxs[0])
    batch = sampler.sample(1, idxs=np.asarray([row], dtype=np.int64))
    from utils.robomimic import array_content_sha256
    batch_weight = np.asarray(batch["bc_weight"], dtype=np.float64).reshape(-1)
    expected_weight = np.asarray(weights[[row]], dtype=np.float64).reshape(-1)
    weight_error = float(np.max(np.abs(batch_weight - expected_weight)))
    agent = agents[cfg["agent_name"]].create(0, batch, cfg)
    actor_params = agent.network.params["modules_actor_bc"]
    parameter_count = int(sum(np.asarray(x).size for x in jax.tree_util.tree_leaves(actor_params)))
    expected_lr = {0: 0.0, 250: 1.5e-4, 500: 3e-4, 150_250: 1.5e-4, 300_000: 0.0}
    observed_lr = {str(k): float(actor_warmup_cosine_lr(k, peak_lr=3e-4)) for k in expected_lr}
    lr_error = max(abs(observed_lr[str(k)] - v) for k, v in expected_lr.items())
    result = {
        "task": task, "actor_parameter_count": parameter_count,
        "expected_actor_parameter_count": 3_966_064,
        "actor_lr_schedule": "warmup 500 + cosine to zero at 300000",
        "actor_lr_points": observed_lr,
        "expected_actor_lr_points": {str(k): v for k, v in expected_lr.items()},
        "actor_lr_max_abs_error": float(lr_error), "critic_lr": 3e-4,
        "external_weight_path": str(_task_out(task) / "graph/gsr_retrieval_weights.npy"),
        "external_weight_rows": int(len(weights)), "dataset_rows": int(len(data.observations)),
        "first_batch_row": row, "first_batch_weight": batch_weight.tolist(),
        "file_weight": expected_weight.tolist(), "first_batch_weight_max_abs_error": weight_error,
        "weight_content_sha256": array_content_sha256(weights), "weight_metadata": weight_meta,
    }
    result["passed"] = bool(
        parameter_count == 3_966_064 and lr_error <= 1e-9 and float(cfg.lr) == 3e-4
        and len(weights) == len(data.observations) and weight_error <= 1e-6
    )
    _write(_task_out(task) / "b0.json", result, replace=True)
    return result


def _run_dir(task: str, condition: str) -> Path:
    base = _task_out(task) / f"runs/{condition}/seed0/dqc"
    matches = [path.parent for path in base.rglob("flags.json")]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {task}/{condition} run under {base}, found {matches}")
    return matches[0]


def stage_train(task: str, condition: str) -> dict:
    gate = json.loads((_task_out(task) / "b0.json").read_text())
    if not gate.get("passed"):
        raise RuntimeError(f"{task} B0 failed; training stopped")
    graph_gates = json.loads((_task_out(task) / "graph/gates.json").read_text())
    if not graph_gates.get("passed"):
        raise RuntimeError(f"{task} graph gates failed; training stopped")
    if condition not in ("BC", "GRAPH"):
        raise ValueError(condition)
    dqc = ROOT / "third_party/dqc"
    subset = _subset(task)
    output = _task_out(task)
    save_dir = output / f"runs/{condition}/seed0"
    run_group = f"v21wb-{task}-{condition.lower()}-s0"
    graph_mode = condition == "GRAPH"
    command = [
        str(ROOT / ".pixi/envs/bench/bin/python"), str(dqc / "main.py"),
        f"--run_group={run_group}", "--seed=0", f"--env_name={task}-mh-low_dim",
        "--task_mode=robomimic", f"--robomimic_task={task}", "--robomimic_dataset_type=mh",
        f"--robomimic_dataset_path={subset}", f"--robomimic_cache_dir={output / 'data/cache'}",
        "--robomimic_protocol=absorbing_goal", "--offline_steps=300000", "--log_interval=5000",
        "--eval_interval=0", "--save_interval=50000", "--eval_episodes=0", "--video_episodes=0",
        "--report_success_episode_length_p50=False", f"--agent={dqc / 'agents/dqc.py'}",
        "--agent.actor_type=adaln_zero", "--agent.actor_pred_horizon=16", "--agent.policy_chunk_size=5",
        f"--agent.backup_horizon={H if graph_mode else 16}",
        f"--agent.use_chunk_critic={'False' if graph_mode else 'True'}",
        f"--agent.graph_target_level={'action' if graph_mode else 'chunk'}",
        "--agent.actor_hidden_dims=512,512,512,512", "--agent.actor_layer_norm=True",
        "--agent.batch_size=256", "--agent.lr=0.0003",
        "--agent.actor_lr_schedule=warmup_cosine_500_300000", "--agent.discount=0.995",
        "--agent.flow_steps=10", "--agent.best_of_n=32",
        f"--agent.bc_weight_mode={'external' if graph_mode else 'none'}",
        "--best_of_n_eval_values=1", f"--critic_mode={'graph' if graph_mode else 'bc'}",
        f"--save_dir={save_dir}",
    ]
    if graph_mode:
        command += [f"--bc_weights={output / 'graph/gsr_retrieval_weights.npy'}",
                    f"--graph_targets={output / 'graph/graph_targets.npz'}"]
    env = os.environ.copy()
    env.update({"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "MUJOCO_GL": "egl",
                "JAX_PLATFORMS": "cuda", "PYTHONPATH": ":".join(str(ROOT / p) for p in (
                    "", "third_party/qc", "third_party/dqc", "third_party/fql"))})
    existing_flags = list(save_dir.rglob("flags.json")) if save_dir.exists() else []
    if existing_flags:
        if len(existing_flags) != 1:
            raise RuntimeError(f"refusing to overwrite ambiguous existing run: {existing_flags}")
        run_dir = existing_flags[0].parent
        if not all((run_dir / f"params_{step}.pkl").is_file() for step in STEPS):
            raise RuntimeError(f"refusing to overwrite incomplete existing run: {run_dir}")
        reused_existing = True
    else:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        run_dir = _run_dir(task, condition)
        reused_existing = False
    result = _verify_training_outputs(task, condition, run_dir, reused_existing=reused_existing)
    _write(output / "runs" / condition / "train_record.json", result, replace=True)
    if not result["passed"]:
        raise RuntimeError(f"{task}/{condition}: training evaluation was not disabled or checkpoints missing")
    return result


def _verify_training_outputs(task: str, condition: str, run_dir: Path, *, reused_existing: bool) -> dict:
    output = _task_out(task)
    flags = json.loads((run_dir / "flags.json").read_text())
    eval_path = run_dir / "eval.csv"
    eval_rows = (list(csv.DictReader(eval_path.open(newline="", encoding="utf-8")))
                 if eval_path.is_file() else [])
    wall_path = run_dir / "evaluation_wall_times.jsonl"
    eval_wall_rows = wall_path.read_text().splitlines() if wall_path.is_file() else []
    checkpoints = {}
    for step in STEPS:
        path = run_dir / f"params_{step}.pkl"
        if not path.is_file():
            raise RuntimeError(f"missing {condition} checkpoint {path}")
        checkpoints[str(step)] = {"path": str(path), "sha256": _sha256(path)}
    critic_tree_sha256 = None
    if condition == "GRAPH":
        import gc
        import jax
        context = _task_context(task, "GRAPH")
        critic_agent, _ = _restore(task, context, 300_000, critic=False)
        critic_tree_sha256 = _tree_sha256(critic_agent.network.params["modules_action_critic"])
        del critic_agent, context
        jax.clear_caches()
        gc.collect()
    result = {"task": task, "condition": condition, "run_dir": str(run_dir),
              "eval_interval": flags.get("eval_interval"), "eval_csv_rows": len(eval_rows),
              "eval_csv_exists": eval_path.is_file(), "evaluation_wall_time_rows": len(eval_wall_rows),
              "dataset_path_matches": flags.get("robomimic_dataset_path") == str(_subset(task)),
              "training_evaluations_absent": (flags.get("eval_interval") == 0
                                                and flags.get("eval_episodes") == 0
                                                and flags.get("video_episodes") == 0
                                                and len(eval_rows) == 0 and not eval_wall_rows),
              "reused_existing_run": reused_existing,
              "checkpoint_sha256": checkpoints, "critic_tree_sha256": critic_tree_sha256,
              "passed": False}
    result["passed"] = bool(result["training_evaluations_absent"] and result["dataset_path_matches"]
                             and len(checkpoints) == 6 and (condition != "GRAPH" or critic_tree_sha256))
    return result


def stage_verify_train(task: str, condition: str) -> dict:
    run_dir = _run_dir(task, condition)
    result = _verify_training_outputs(task, condition, run_dir, reused_existing=True)
    if not result["passed"]:
        raise RuntimeError(f"{task}/{condition}: existing training outputs failed verification")
    _write(_task_out(task) / "runs" / condition / "train_record.json", result, replace=True)
    return result


def _task_context(task: str, condition: str):
    import flax
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent

    run_dir = _run_dir(task, condition)
    flags = json.loads((run_dir / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    fields, data = _load_wb_fields(task)
    if flags["critic_mode"] == "graph":
        _attach_graph_data(task, fields, data)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    template = agents[config["agent_name"]].create(0, sample, config)
    return {"flax": flax, "config": config, "data": data, "dataset": dataset,
            "sampler": sampler, "template": template, "run_dir": run_dir,
            "restore_agent": restore_agent}


def _restore(task: str, context: dict, step: int, *, critic: bool):
    flax = context["flax"]
    restore = context["restore_agent"]
    template, run_dir = context["template"], context["run_dir"]
    actor = restore(template, str(run_dir), int(step))
    critic_hash = None
    if critic:
        critic_agent = restore(template, str(run_dir), 300_000)
        actor_params = flax.core.unfreeze(actor.network.params)
        critic_params = flax.core.unfreeze(critic_agent.network.params)
        for key in ("modules_action_critic", "modules_target_action_critic"):
            if key in critic_params:
                actor_params[key] = critic_params[key]
        if isinstance(actor.network.params, flax.core.FrozenDict):
            actor_params = flax.core.freeze(actor_params)
        actor = actor.replace(network=actor.network.replace(params=actor_params))
        critic_hash = _tree_sha256(actor_params["modules_action_critic"])
        expected_hash = _tree_sha256(critic_params["modules_action_critic"])
        if critic_hash != expected_hash:
            raise RuntimeError("restored actor does not contain the WB GRAPH 300k critic")
    return actor, critic_hash


def stage_g4(task: str) -> dict:
    import jax
    from utils.robomimic import array_content_sha256
    import v21_1f_graph_select as selector_base

    graph_dir = _task_out(task) / "graph"
    metadata = json.loads((OUT / f"subset_memmap/{task}/metadata.json").read_text())
    obs_mm = np.load(metadata["files"]["observations"], mmap_mode="r", allow_pickle=False)
    graph_obs = np.load(graph_dir / "geometry_observations.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(graph_dir / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(graph_dir / "graph_adv_weights.npy", mmap_mode="r", allow_pickle=False)
    fields, data = _load_wb_fields(task)
    loader_obs = np.asarray(fields["observations"], dtype=np.float32)
    row_errors = {
        "memmap_vs_loader": float(np.max(np.abs(np.asarray(obs_mm, dtype=np.float64) - loader_obs.astype(np.float64)))),
        "memmap_vs_graph": float(np.max(np.abs(np.asarray(obs_mm, dtype=np.float64) - np.asarray(graph_obs, dtype=np.float64)))),
        "loader_vs_graph": float(np.max(np.abs(loader_obs.astype(np.float64) - np.asarray(graph_obs, dtype=np.float64)))),
    }
    advantage, end_rows = selector_base._advantages_by_row(np.asarray(data.demo_offsets), costs)
    positive = np.asarray(weights) > 0
    weight_error = np.abs(advantage[positive] - H * np.log(np.asarray(weights[positive], dtype=np.float64)))
    g1f_path = ROOT / "outputs/robomimic/v21e/graph_select/gates.json"
    g1f = json.loads(g1f_path.read_text()) if g1f_path.is_file() else {}
    reused_dqc_gate = bool(g1f.get("G1", {}).get("passed", False))
    train_record = json.loads((_task_out(task) / "runs/GRAPH/train_record.json").read_text())
    context = _task_context(task, "GRAPH")
    critic_agent, _ = _restore(task, context, 300_000, critic=False)
    critic_tree_hash = _tree_sha256(critic_agent.network.params["modules_action_critic"])
    critic_file = context["run_dir"] / "params_300000.pkl"
    result = {
        "task": task, "rows": len(obs_mm), "row_shapes": {
            "memmap": list(obs_mm.shape), "loader": list(loader_obs.shape), "graph": list(graph_obs.shape)},
        "row_max_abs_errors": row_errors, "row_alignment_passed": all(x == 0.0 for x in row_errors.values()),
        "cost_rows": len(costs), "graph_adv_weight_rows": len(weights),
        "positive_weight_rows": int(positive.sum()),
        "advantage_weight_max_abs_error": float(weight_error.max()) if weight_error.size else None,
        "advantage_weight_tolerance": 1e-3,
        "advantage_weight_passed": bool(weight_error.size and weight_error.max() <= 1e-3),
        "dqc_candidate_function_gate_source": str(g1f_path), "dqc_candidate_function_gate_reused_passed": reused_dqc_gate,
        "critic_checkpoint": str(critic_file), "critic_file_sha256": _sha256(critic_file),
        "critic_tree_sha256": critic_tree_hash,
        "training_record_critic_tree_sha256": train_record.get("critic_tree_sha256"),
        "critic_hash_match_passed": bool(train_record.get("critic_tree_sha256")
                                           and critic_tree_hash == train_record["critic_tree_sha256"]),
        "demo_count": len(data.demo_names), "row_end_first_last": [int(end_rows[0]), int(end_rows[-1])],
    }
    result["passed"] = bool(result["row_alignment_passed"] and result["advantage_weight_passed"]
                             and reused_dqc_gate and result["critic_hash_match_passed"]
                             and len(costs) == len(obs_mm) == len(weights) == len(loader_obs))
    _write(graph_dir / "g4.json", result, replace=True)
    del context, critic_agent
    jax.clear_caches()
    return result


def _evaluation_paths(task: str, split: str, condition: str, n: int, step: int) -> tuple[Path, Path]:
    stem = f"actor_{step:06d}_n{n}"
    base = _task_out(task) / "evaluations" / split / condition / f"n{n}" / stem
    return base.with_suffix(".json"), base.with_suffix(".npz")


def _valid_evaluation(path: Path, task: str, split: str, condition: str, n: int,
                      step: int, tau: float | None, critic_hash: str | None) -> dict | None:
    if not path.is_file():
        return None
    row = json.loads(path.read_text())
    seed_start = 0 if split == "screening" else 1000
    valid = (row.get("task") == task and row.get("split") == split
             and row.get("condition") == condition and int(row.get("checkpoint_step", -1)) == step
             and int(row.get("n", -1)) == n and int(row.get("episodes", -1)) == 50
             and row.get("reset_seeds") == [seed_start, seed_start + 49])
    if condition == "GRAPH":
        valid = valid and int(row.get("critic_checkpoint_step", -1)) == 300_000
        valid = valid and row.get("critic_tree_sha256") == critic_hash
        valid = valid and float(row.get("tau", -1)) == tau and float(row.get("lambda", -1)) == 1.0
        valid = valid and int(row.get("m", -1)) == max(2, n // 4)
    return row if valid else None


def stage_evaluate(task: str, split: str, condition: str, n: int, step: int) -> dict:
    import flax
    import jax
    from utils.evaluation import evaluate, flatten
    from utils.robomimic import make_robomimic_env
    import v21_1f_graph_select as selector_base
    import v21_1f_graph_select_revision1 as selector

    if task not in FRACTIONS or split not in ("screening", "final") or condition not in ("BC", "GSR", "GRAPH"):
        raise ValueError((task, split, condition))
    if step not in STEPS or (condition == "BC" and n != 1) or (condition == "GSR" and n != 1):
        raise ValueError((task, split, condition, n, step))
    if condition == "GRAPH":
        gate_path = _task_out(task) / "graph/g4.json"
        if not gate_path.is_file() or not json.loads(gate_path.read_text()).get("passed"):
            raise RuntimeError(f"{task} G4 is missing or failed")
        if split == "final":
            e1_path = _task_out(task) / "e1.json"
            if not e1_path.is_file() or not json.loads(e1_path.read_text()).get("passed"):
                raise RuntimeError(f"{task} E1 is missing or failed")
        if split == "screening" and n != 32:
            raise ValueError("Graph selection screening uses N=32 only")
        if split == "final" and n not in (4, 8, 32):
            raise ValueError("Graph selection final uses N=4, 8, 32")
    if condition in ("BC", "GSR") and split == "final":
        e1_path = _task_out(task) / "e1.json"
        if not e1_path.is_file() or not json.loads(e1_path.read_text()).get("passed"):
            raise RuntimeError(f"{task} E1 is missing or failed")
        selection_path = _task_out(task) / f"selection_{condition.lower()}.json"
        selected_steps = {int(row["step"]) for row in json.loads(selection_path.read_text())["top3"]}
        if step not in selected_steps:
            raise RuntimeError(f"{task}/{condition}: final step {step} is outside selected top-3")

    context = _task_context(task, "BC" if condition == "BC" else "GRAPH")
    graph_select = condition == "GRAPH"
    tau = float(json.loads((OUT / f"calib_{task}.json").read_text())["tau"]) if graph_select else None
    actor, critic_hash = _restore(task, context, step, critic=graph_select)
    if graph_select:
        expected = json.loads((_task_out(task) / "graph/g4.json").read_text())["critic_tree_sha256"]
        if critic_hash != expected:
            raise RuntimeError(f"{task}: loaded 300k critic hash {critic_hash} != G4 {expected}")
    json_path, npz_path = _evaluation_paths(task, split, condition, n, step)
    existing = _valid_evaluation(json_path, task, split, condition, n, step, tau, critic_hash)
    if existing is not None:
        if graph_select and not npz_path.is_file():
            raise RuntimeError(f"valid graph evaluation JSON has no NPZ: {npz_path}")
        return {**existing, "reused": True}
    if json_path.exists() or npz_path.exists():
        raise FileExistsError(f"partial or mismatched WB evaluation exists: {json_path}")

    subset = _subset(task)
    env = make_robomimic_env(task, seed=0, dataset_type="mh", dataset_path=str(subset))
    policy = actor
    records = []
    if graph_select:
        metadata = json.loads((OUT / f"subset_memmap/{task}/metadata.json").read_text())
        chunks = np.load(metadata["files"]["action_chunks"], mmap_mode="r", allow_pickle=False)
        action_std = np.asarray(metadata["action_chunk_std_35d"], dtype=np.float64)
        from scipy.spatial import cKDTree
        obs_mm = np.load(metadata["files"]["observations"], mmap_mode="r", allow_pickle=False)
        obs_z = (np.asarray(obs_mm, dtype=np.float64) - np.asarray(metadata["observation_mean"])) / np.asarray(metadata["observation_std"])
        tree = cKDTree(obs_z, compact_nodes=True, balanced_tree=True)
        costs = np.load(_task_out(task) / "graph/cost_steps.npy", mmap_mode="r", allow_pickle=False)
        advantages, end_rows = selector_base._advantages_by_row(np.asarray(context["data"].demo_offsets), costs)
        support_context = {"metadata": metadata, "observations": obs_mm, "chunks": chunks,
                           "action_std": action_std, "obs_z": obs_z, "tree": tree,
                           "advantages": advantages, "end_rows": end_rows}
        tracker = selector_base._Tracker(env)
        policy = selector._Policy(actor, tracker, support_context, task, n, tau)
    try:
        np.random.seed(0)
        metrics, trajectories, _ = evaluate(
            agent=policy, agent_name=context["config"]["agent_name"], env=tracker if graph_select else env,
            goal_conditioned=False, num_eval_episodes=50, num_video_episodes=0,
            action_dim=int(context["data"].actions.shape[-1]), action_chunk_eval_size=None,
            best_of_n_override=int(n), reset_seed_start=0 if split == "screening" else 1000,
            report_success_episode_length_p50=True)
    finally:
        (tracker if graph_select else env).close()
    successes, lengths = [], []
    for trajectory in trajectories:
        info = trajectory["info"][-1] if trajectory.get("info") else {}
        successes.append(float(flatten(info).get("success", 0.0)) > 0.0)
        lengths.append(len(trajectory["action"]))
    successes = np.asarray(successes, dtype=np.bool_)
    lengths = np.asarray(lengths, dtype=np.int32)
    if successes.shape != (50,) or lengths.shape != (50,):
        raise RuntimeError("evaluation did not return 50 episode outcomes")
    result = {
        "task": task, "split": split, "condition": condition, "run_dir": str(context["run_dir"]),
        "checkpoint_step": int(step), "n": int(n), "episodes": 50,
        "reset_seeds": [0 if split == "screening" else 1000, 49 if split == "screening" else 1049],
        "successes": int(successes.sum()), "success_rate": float(successes.mean()),
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
        "critic_checkpoint_step": 300_000 if graph_select else None,
        "critic_tree_sha256": critic_hash, "tau": tau,
        "lambda": 1.0 if graph_select else None, "m": max(2, n // 4) if graph_select else None,
        "reused": False,
    }
    if graph_select:
        records = policy.records
        if len(records) == 0:
            raise RuntimeError("graph selection produced no decision records")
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
            "episode_success": successes, "episode_length": lengths,
        }
        with npz_path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        result.update({"decisions": len(records), "episode_log_path": str(npz_path),
                       "candidate_prefix_shape": list(arrays["candidate_prefixes"].shape),
                       "candidate_proposal_shape": list(arrays["candidate_proposals"].shape)})
    _write(json_path, result)
    del context, actor
    jax.clear_caches()
    return result


def stage_select(task: str, condition: str) -> dict:
    if condition not in ("BC", "GSR", "GRAPH"):
        raise ValueError(condition)
    n = 32 if condition == "GRAPH" else 1
    rows = []
    for step in STEPS:
        path, _ = _evaluation_paths(task, "screening", condition, n, step)
        if not path.is_file():
            raise FileNotFoundError(path)
        row = json.loads(path.read_text())
        if row.get("episodes") != 50 or row.get("reset_seeds") != [0, 49]:
            raise RuntimeError(f"invalid screening row: {path}")
        rows.append({"step": step, "success_rate": float(row["success_rate"]), "path": str(path)})
    top3 = sorted(rows, key=lambda row: (row["success_rate"], row["step"]), reverse=True)[:3]
    result = {"task": task, "condition": condition, "n": n, "screening": rows, "top3": top3,
              "tie_rule": "higher checkpoint step"}
    _write(_task_out(task) / f"selection_{condition.lower()}.json", result, replace=True)
    return result


def stage_e1(task: str) -> dict:
    selections = {cond: json.loads((_task_out(task) / f"selection_{cond.lower()}.json").read_text())
                  for cond in ("BC", "GSR", "GRAPH")}
    checks = {}
    for condition, n in (("BC", 1), ("GSR", 1), ("GRAPH", 32)):
        screen_rows = _screen_rows(task, condition, n)
        screen_seeds = sorted({tuple(row["reset_seeds"]) for row in screen_rows})
        selected_steps = {int(row["step"]) for row in selections[condition]["top3"]}
        final_seed_pairs = []
        for step in sorted(selected_steps):
            path, _ = _evaluation_paths(task, "final", condition, n, step)
            if path.is_file():
                final_seed_pairs.append(tuple(json.loads(path.read_text()).get("reset_seeds", [])))
        disjoint = all(not (set(screen) & set(final))
                       for screen in screen_seeds for final in final_seed_pairs)
        checks[condition] = {
            "screen_reset_seeds": [list(pair) for pair in screen_seeds],
            "selected_steps": sorted(selected_steps), "selected_count": len(selected_steps),
            "final_existing_seed_pairs": [list(pair) for pair in final_seed_pairs],
            "screen_final_seeds_disjoint": disjoint,
            "passed": bool(screen_seeds == [(0, 49)] and len(selected_steps) == 3 and disjoint
                            and all(pair == (1000, 1049) for pair in final_seed_pairs)),
        }
    result = {"task": task, "conditions": checks,
              "passed": all(row["passed"] for row in checks.values())}
    _write(_task_out(task) / "e1.json", result, replace=True)
    return result


def _screen_rows(task: str, condition: str, n: int) -> list[dict]:
    rows = []
    for step in STEPS:
        path, _ = _evaluation_paths(task, "screening", condition, n, step)
        rows.append(json.loads(path.read_text()))
    return rows


def _final_rows(task: str, condition: str, n: int, steps: list[int]) -> list[dict]:
    rows = []
    for step in steps:
        path, _ = _evaluation_paths(task, "final", condition, n, step)
        rows.append(json.loads(path.read_text()))
    return rows


def _aggregate(rows: list[dict]) -> dict:
    return {
        "count": len(rows),
        "mean_success_rate": float(np.mean([float(x["success_rate"]) for x in rows])) if rows else None,
        "mean_success_length_p50": float(np.mean([float(x["success_episode_length_p50"]) for x in rows
                                                  if x.get("success_episode_length_p50") is not None]))
            if any(x.get("success_episode_length_p50") is not None for x in rows) else None,
        "highest": ({"step": max(rows, key=lambda x: (float(x["success_rate"]), int(x["checkpoint_step"])))["checkpoint_step"],
                     "success_rate": max(rows, key=lambda x: (float(x["success_rate"]), int(x["checkpoint_step"])))["success_rate"]}
                    if rows else None),
    }


def _selection_metrics(task: str, split: str, step: int, n: int) -> dict:
    import scipy.stats
    _, npz = _evaluation_paths(task, split, "GRAPH", n, step)
    with np.load(npz, allow_pickle=False) as data:
        stages = data["selection_stage"].astype("U1")
        ep_idx = np.asarray(data["episode_index"], dtype=np.int64)
        success = np.asarray(data["episode_success"], dtype=np.bool_)[ep_idx]
        selected = np.asarray(data["selected_index"], dtype=np.int64)
        baseline = np.asarray(data["lambda_rule_selected_index"], dtype=np.int64)
        adv = np.asarray(data["candidate_graph_advantage"], dtype=np.float64)
        support = np.asarray(data["candidate_u"], dtype=np.float64)
        percentile = np.asarray(data["selected_u_percentile"], dtype=np.float64)
    chosen_adv = adv[np.arange(len(selected)), selected]
    chosen_u = support[np.arange(len(selected)), selected]
    groups = {"all": np.ones(len(stages), dtype=bool), "success": success, "failure": ~success}
    result = {}
    for name, mask in groups.items():
        values = stages[mask]
        count = int(mask.sum())
        result[name] = {
            "decisions": count,
            "stage_fraction": {tag: float(np.mean(values == tag)) if count else None for tag in "abcd"},
            "different_from_argmax_vprime_fraction": float(np.mean(selected[mask] != baseline[mask])) if count else None,
            "selected_A_mean": float(np.mean(chosen_adv[mask])) if count else None,
            "selected_A_zero_fraction": float(np.mean(np.abs(chosen_adv[mask]) <= 1e-6)) if count else None,
            "selected_u_mean": float(np.mean(chosen_u[mask])) if count else None,
            "selected_u_percentile_mean": float(np.mean(percentile[mask])) if count else None,
            "selected_u_top10_fraction": float(np.mean(percentile[mask] >= 90.0)) if count else None,
        }
    return result


def _resource_rows() -> list[dict]:
    import re
    log_dir = OUT / "logs"
    caps_path = log_dir / "memory_caps.jsonl"
    caps = [json.loads(x) for x in caps_path.read_text().splitlines()] if caps_path.is_file() else []
    rows = []
    for marker in sorted(log_dir.glob("*.clean-start.txt")):
        stage = marker.name.removesuffix(".clean-start.txt")
        time_path = log_dir / f"{stage}.time.log"
        text = time_path.read_text(errors="replace") if time_path.is_file() else ""
        elapsed = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(.+)", text)
        rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
        status = re.search(r"Exit status:\s*(\d+)", text)
        cap = min(caps, key=lambda x: abs(float(x.get("timestamp_unix", 0)) - marker.stat().st_mtime)) if caps else {}
        eval_files = list((OUT / "logs").glob(f"{stage}.eval-result.json"))
        episodes_per_second = None
        if stage.startswith("eval-") and elapsed:
            import datetime
            parts = elapsed.group(1).strip().split(":")
            seconds = sum(float(v) * (60 ** (len(parts) - i - 1)) for i, v in enumerate(parts))
            episodes_per_second = 50.0 / seconds if seconds else None
        rows.append({"stage": stage, "memory_max_bytes": cap.get("memory_max_bytes"),
                     "wall_time": elapsed.group(1).strip() if elapsed else None,
                     "max_rss_kib": int(rss.group(1)) if rss else None,
                     "exit_code": int(status.group(1)) if status else None,
                     "episodes_per_second": episodes_per_second})
    return rows


def _wo_quality_table(task: str) -> dict:
    import h5py
    path = ROOT / f"outputs/robomimic/{task}_mh/v21/data/gsr_subset.hdf5"
    result = {}
    with h5py.File(path, "r") as h5:
        for quality in ("worse", "okay"):
            demos = [_decode(x) for x in h5[f"mask/{quality}"][:]]
            lengths = [int(h5[f"data/{name}"].attrs["num_samples"]) for name in demos]
            result[quality] = {"demos": len(demos), "rows": int(sum(lengths)),
                               "length_p10_p50_p90_max": [float(x) for x in np.quantile(lengths, [.1, .5, .9])] + [max(lengths)]}
    return result


def _gate_data(task: str) -> dict:
    paths = {
        "subset": _task_out(task) / "g0_selection.json",
        "audit": _task_out(task) / "audit.json",
        "graph": _task_out(task) / "graph/gates.json",
        "support": OUT / f"calib_{task}.json",
        "b0": _task_out(task) / "b0.json",
        "g4": _task_out(task) / "graph/g4.json",
    }
    return {key: json.loads(path.read_text()) for key, path in paths.items()}


def stage_summary() -> dict:
    result = {"tasks": {}, "resources": _resource_rows(), "comparisons": {},
              "source_records": {}}
    for task in ("can", "square"):
        gates = _gate_data(task)
        selections = {cond: json.loads((_task_out(task) / f"selection_{cond.lower()}.json").read_text())
                      for cond in ("BC", "GSR", "GRAPH")}
        task_result = {
            "gates": gates,
            "screening": {}, "final": {}, "graph_selection_metrics": {},
            "selected_steps": {key: [int(x["step"]) for x in value["top3"]]
                               for key, value in selections.items()},
        }
        for condition, n in (("BC", 1), ("GSR", 1)):
            screened = _screen_rows(task, condition, n)
            chosen = [int(x["step"]) for x in selections[condition]["top3"]]
            final = _final_rows(task, condition, n, chosen)
            task_result["screening"][condition] = {"rows": screened, "aggregate": _aggregate(screened),
                                                     "selected_steps": chosen}
            task_result["final"][condition] = {"rows": final, "aggregate": _aggregate(final)}
        graph_screen = _screen_rows(task, "GRAPH", 32)
        graph_top3 = [int(x["step"]) for x in selections["GRAPH"]["top3"]]
        task_result["screening"]["GRAPH_N32"] = {"rows": graph_screen,
            "aggregate": _aggregate(graph_screen), "selected_steps": graph_top3}
        task_result["final"]["GRAPH"] = {}
        for n in (32, 4, 8):
            rows = _final_rows(task, "GRAPH", n, list(STEPS))
            task_result["final"]["GRAPH"][str(n)] = {
                "rows": rows, "aggregate_six": _aggregate(rows),
                "aggregate_100k_300k": _aggregate([x for x in rows if int(x["checkpoint_step"]) >= 100_000]),
                "aggregate_graph_screen_top3": _aggregate([x for x in rows if int(x["checkpoint_step"]) in graph_top3]),
            }
            for split in ("screening", "final"):
                if split == "screening" and n != 32:
                    continue
                selected_rows = graph_screen if split == "screening" else rows
                task_result["graph_selection_metrics"][f"{split}_n{n}"] = {
                    str(int(x["checkpoint_step"])): _selection_metrics(task, split, int(x["checkpoint_step"]), n)
                    for x in selected_rows
                }
        result["tasks"][task] = task_result
        result["source_records"][task] = {
            "source_path": str(_source(task)), "source_sha256": SOURCE_HASHES[task],
            "wo_subset_sha256": WO_HASHES[task], "wo_quality": _wo_quality_table(task),
            "wb_g0": gates["subset"], "wb_graph": gates["graph"],
            "wo_graph_gates_path": str(ROOT / f"outputs/robomimic/{task}_mh/v21b/graph/gates.json"),
            "wo_graph_gates": json.loads((ROOT / f"outputs/robomimic/{task}_mh/v21b/graph/gates.json").read_text()),
        }
    _write(OUT / "summary.json", result, replace=True)
    _write(OUT / "report_metrics.json", result, replace=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "audit", "graph", "support", "b0", "train", "verify-train", "g4",
        "eval", "select", "e1", "summary"))
    parser.add_argument("--task", choices=("can", "square"))
    parser.add_argument("--condition", choices=("BC", "GSR", "GRAPH"))
    parser.add_argument("--split", choices=("screening", "final"))
    parser.add_argument("--n", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--memory-cap-bytes", type=int, default=int(os.environ.get("V20_MEMORY_CAP_BYTES", "0")))
    parser.add_argument("--abort-json", type=Path, default=Path(os.environ["V20_ABORT_JSON"]) if os.environ.get("V20_ABORT_JSON") else None)
    args = parser.parse_args()
    if args.stage != "summary" and args.task is None:
        parser.error("--task is required")
    if args.stage == "data":
        result = stage_data(args.task)
    elif args.stage == "audit":
        from experiments.v19_memory import RSSWatch
        with RSSWatch(f"v21wb-audit-{args.task}", args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
            result = stage_audit(args.task, watch)
    elif args.stage == "graph":
        from experiments.v19_memory import RSSWatch
        with RSSWatch(f"v21wb-graph-{args.task}", args.memory_cap_bytes, args.abort_json, interval_s=1.0) as watch:
            result = stage_graph(args.task, watch)
    elif args.stage == "support":
        result = stage_support(args.task)
    elif args.stage == "b0":
        result = stage_b0(args.task)
    elif args.stage == "train":
        if args.condition not in ("BC", "GRAPH"):
            parser.error("train requires --condition BC or GRAPH")
        result = stage_train(args.task, args.condition)
    elif args.stage == "verify-train":
        if args.condition not in ("BC", "GRAPH"):
            parser.error("verify-train requires --condition BC or GRAPH")
        result = stage_verify_train(args.task, args.condition)
    elif args.stage == "g4":
        result = stage_g4(args.task)
    elif args.stage == "eval":
        if args.condition is None or args.split is None or args.n is None or args.step is None:
            parser.error("eval requires --condition, --split, --n and --step")
        result = stage_evaluate(args.task, args.split, args.condition, args.n, args.step)
        _write(OUT / "logs" / f"eval-{args.task}-{args.split}-{args.condition.lower()}-n{args.n}-{args.step}.eval-result.json",
               {"episodes": 50, "decisions": result.get("decisions")}, replace=True)
    elif args.stage == "select":
        if args.condition is None:
            parser.error("select requires --condition")
        result = stage_select(args.task, args.condition)
    elif args.stage == "e1":
        result = stage_e1(args.task)
    else:
        result = stage_summary()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    passed = result.get("passed", True)
    return 0 if passed else 4


if __name__ == "__main__":
    raise SystemExit(main())
