#!/usr/bin/env python3
"""Prepare and gate the v2.0s compact absorbing-goal robomimic protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np

from graphcritic.envs.robomimic import (
    absorbing_goal_costs,
    load_robomimic_mh,
    make_dqc_absorbing_goal_arrays,
)

GAMMA = 0.995
H_GRAPH = 5
H_TD = 25
HELDOUT_SEED = 0
HELDOUT_FRACTION = 0.10


def _output(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20s"


def _content_sha256(array) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _goal_arrays(task: str):
    data = load_robomimic_mh(task)
    arrays = make_dqc_absorbing_goal_arrays(data.rewards, data.demo_offsets)
    costs, goal_rows = absorbing_goal_costs(data.rewards, data.demo_offsets)
    return data, arrays, costs, goal_rows


def gate_g0(task: str) -> dict:
    """Check reset_to at the first success reward row and its next state."""
    from robomimic.utils import env_utils as EnvUtils
    from robomimic.utils import file_utils as FileUtils
    from robomimic.utils import obs_utils as ObsUtils

    data, arrays, _, _ = _goal_arrays(task)
    ObsUtils.initialize_obs_modality_mapping_from_dict({
        "low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"],
    })
    env_meta = FileUtils.get_env_metadata_from_dataset(str(data.path))
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=False
    )
    rows = []
    try:
        with h5py.File(data.path, "r") as source:
            for demo_id in range(min(20, len(data.demo_names))):
                reward_row_global = int(arrays["first_reward_rows"][demo_id])
                if reward_row_global < 0:
                    rows.append({"demo": data.demo_names[demo_id], "status": "no_success_reward"})
                    continue
                demo_lo = int(data.demo_offsets[demo_id])
                j = reward_row_global - demo_lo
                group = source[f"data/{data.demo_names[demo_id]}"]
                states = group["states"]
                model = group.attrs.get("model_file")
                ep_meta = group.attrs.get("ep_meta")
                if isinstance(model, bytes):
                    model = model.decode("utf-8")
                if isinstance(ep_meta, bytes):
                    ep_meta = ep_meta.decode("utf-8")

                def check_state(index: int) -> bool:
                    payload = {"states": np.asarray(states[index])}
                    if model is not None:
                        payload["model"] = model
                    if ep_meta is not None:
                        payload["ep_meta"] = ep_meta
                    env.reset_to(payload)
                    raw = getattr(env, "env", None)
                    checker = getattr(raw, "_check_success", None)
                    if callable(checker):
                        return bool(checker())
                    reward_fn = getattr(raw, "reward", None)
                    if callable(reward_fn):
                        return bool(float(reward_fn()) > 0.0)
                    raise RuntimeError("robosuite environment exposes no success predicate")

                if j + 1 >= len(states):
                    rows.append({"demo": data.demo_names[demo_id], "status": "goal_state_missing"})
                    continue
                at_reward_row = check_state(j)
                at_goal_state = check_state(j + 1)
                rows.append({
                    "demo": data.demo_names[demo_id],
                    "first_reward_row_global": reward_row_global,
                    "first_reward_frame_in_demo": j,
                    "expected_goal_state_frame_in_demo": j + 1,
                    "success_at_j": at_reward_row,
                    "success_at_j_plus_1": at_goal_state,
                    "passed": (not at_reward_row) and at_goal_state,
                })
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
    passed = len(rows) == 20 and all(bool(row.get("passed", False)) for row in rows)
    result = {"task": task, "sampled_demos": len(rows), "passed": passed, "rows": rows}
    path = _output(task) / "gates" / "g0_reset_success.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def gate_g1(task: str) -> dict:
    data, arrays, _, goal_rows = _goal_arrays(task)
    goal_count = int(np.count_nonzero(arrays["masks"] == 0.0))
    mask_zero_count = int(np.count_nonzero(arrays["masks"] == 0.0))
    expected_goal_count = int(sum(
        max(0, int(hi) - int(goal))
        for hi, goal in zip(data.demo_offsets[1:], goal_rows)
    ))
    terminal_count = int(np.count_nonzero(arrays["terminals"] > 0.0))
    final_rows = np.asarray(data.demo_offsets[1:] - 1, dtype=np.int64)
    expected_terminals = np.zeros(len(data.observations), dtype=np.float32)
    expected_terminals[final_rows] = 1.0
    terminal_only_demos = [
        {"demo": data.demo_names[i], "final_row": int(hi) - 1,
         "final_reward": float(data.rewards[int(hi) - 1])}
        for i, hi in enumerate(data.demo_offsets[1:])
        if float(data.rewards[int(hi) - 1]) <= 0.0
    ]
    passed = (
        goal_count == mask_zero_count == expected_goal_count
        and terminal_count == 300
        and np.array_equal(arrays["terminals"], expected_terminals)
        and int(np.count_nonzero(arrays["valids"] == 0.0)) == 300
    )
    result = {
        "task": task,
        "row_count": len(data.observations),
        "goal_state_rows": goal_count,
        "masks_zero_rows": mask_zero_count,
        "expected_absorbing_goal_rows": expected_goal_count,
        "terminal_rows": terminal_count,
        "valid_zero_rows": int(np.count_nonzero(arrays["valids"] == 0.0)),
        "terminal_rows_without_reward": terminal_only_demos,
        "first_goal_state_global_rows_p10_p50_p90": [
            float(x) for x in np.quantile(goal_rows, [0.1, 0.5, 0.9])
        ],
        "passed": passed,
    }
    path = _output(task) / "gates" / "g1_arrays.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _build_targets_and_weights(task: str, data, arrays, own_cost, goal_rows, graph_dir: Path) -> dict:
    with np.load(graph_dir / "d1_full_graph_arrays.npz", allow_pickle=False) as archive:
        c_all = np.asarray(archive["cost_steps"], dtype=np.float32)
    with np.load(graph_dir / "graph_arrays.npz", allow_pickle=False) as archive:
        c_train = np.asarray(archive["cost_steps"], dtype=np.float32)
    d1 = json.loads((graph_dir / "d1.json").read_text())
    heldout = np.asarray(d1["heldout_better_demo_ids"], dtype=np.int64)
    heldout_mask = np.isin(data.source_demo, heldout)
    n = len(data.observations)
    if c_all.shape != (n,) or c_train.shape != (n,):
        raise ValueError("v2.0s graph costs do not preserve the QC row count")

    y = np.zeros(n, dtype=np.float32)
    y_g0 = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=np.bool_)
    g0_valid = np.zeros(n, dtype=np.bool_)
    loss_mask = np.zeros(n, dtype=np.bool_)
    g0_loss_mask = np.zeros(n, dtype=np.bool_)
    graph_advantage = np.zeros(n, dtype=np.float32)
    g0_advantage = np.zeros(n, dtype=np.float32)
    weight = np.ones(n, dtype=np.float32)
    exponent_error_direct = []
    exponent_error_graph = []
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(data.demo_offsets[:-1], data.demo_offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        goal = int(goal_rows[demo_id])
        for row in range(lo, hi):
            k = max(0, goal - row)
            # A graph action chunk and its shifted endpoint must fit before
            # the compact terminal-only row (valids=0).
            if row + H_GRAPH >= hi:
                continue
            g0_valid[row] = True
            g0_advantage[row] = float(own_cost[row]) - min(H_GRAPH, k) - float(
                own_cost[min(row + H_GRAPH, goal)]
            ) if k > H_GRAPH else float(own_cost[row]) - k
            if k <= H_GRAPH:
                y[row] = np.float32(GAMMA ** k)
                y_g0[row] = np.float32(GAMMA ** k)
                valid[row] = True
                exponent_error_direct.append(abs(np.log(max(float(y[row]), 1e-30)) / np.log(GAMMA) - k))
            else:
                y_g0[row] = np.float32(GAMMA ** (H_GRAPH + float(own_cost[row + H_GRAPH])))
                if np.isfinite(c_train[row + H_GRAPH]):
                    y[row] = np.float32(GAMMA ** (H_GRAPH + float(c_train[row + H_GRAPH])))
                    valid[row] = True
                    exponent = np.log(max(float(y[row]), 1e-30)) / np.log(GAMMA)
                    exponent_error_graph.append(abs(exponent - (H_GRAPH + float(c_train[row + H_GRAPH]))))
                else:
                    # Held-out continuations have no training-graph cost. They
                    # stay outside graph loss but retain an aligned finite slot.
                    y[row] = 0.0
            if np.isfinite(c_all[row]):
                endpoint_cost = 0.0 if k <= H_GRAPH else float(c_all[row + H_GRAPH])
                graph_advantage[row] = np.float32(
                    float(c_all[row]) - min(H_GRAPH, k) - endpoint_cost
                )
            if valid[row]:
                loss_mask[row] = not bool(heldout_mask[row])
            g0_loss_mask[row] = not bool(heldout_mask[row])
            if g0_valid[row]:
                if graph_advantage[row] > 1e-4:
                    raise ValueError(f"positive graph advantage {graph_advantage[row]} at row {row}")
                if graph_advantage[row] > 0.0:
                    graph_advantage[row] = 0.0
                if np.isfinite(graph_advantage[row]):
                    weight[row] = np.float32(np.exp(0.2 * float(graph_advantage[row])))

    dqc_dir = _output(task) / "dqc"
    dqc_dir.mkdir(parents=True, exist_ok=True)
    target_path = dqc_dir / "graph_targets.npz"
    np.savez_compressed(target_path, y=y, valid=valid, loss_mask=loss_mask)
    target_meta = {
        "schema_version": "robomimic_v20s_dqc_gamma_pow_v1",
        "dataset_id": data.dataset_id,
        "row_count": n,
        "h": H_GRAPH,
        "gamma": GAMMA,
        "graph_hash": d1["graph_hash_heldout"],
        "observations_content_sha256": _content_sha256(data.observations),
        "actions_content_sha256": _content_sha256(data.actions),
        "y_content_sha256": _content_sha256(y),
        "valid_content_sha256": _content_sha256(valid),
        "loss_mask_content_sha256": _content_sha256(loss_mask),
        "source_graph_dir": str(graph_dir.relative_to(ROOT)),
        "heldout_better_demo_ids": heldout.tolist(),
        "target_definition": "gamma^k when k=max(0,g-t)<=5, otherwise gamma^(5+C_graph(t+5))",
    }
    target_path.with_suffix(".json").write_text(
        json.dumps(target_meta, indent=2, sort_keys=True) + "\n"
    )

    g0_path = dqc_dir / "g0_targets.npz"
    np.savez_compressed(g0_path, y=y_g0, valid=g0_valid, loss_mask=g0_loss_mask)
    g0_meta = {
        "schema_version": "robomimic_v20s_dqc_gamma_pow_v1",
        "dataset_id": data.dataset_id,
        "row_count": n,
        "h": H_GRAPH,
        "gamma": GAMMA,
        "graph_hash": d1["graph_hash_full"] + ":G0",
        "observations_content_sha256": _content_sha256(data.observations),
        "actions_content_sha256": _content_sha256(data.actions),
        "y_content_sha256": _content_sha256(y_g0),
        "valid_content_sha256": _content_sha256(g0_valid),
        "loss_mask_content_sha256": _content_sha256(g0_loss_mask),
        "target_definition": "gamma^k when k=max(0,g-t)<=5, otherwise gamma^(5+C0(t+5))",
    }
    g0_path.with_suffix(".json").write_text(
        json.dumps(g0_meta, indent=2, sort_keys=True) + "\n"
    )
    g0_weights_path = dqc_dir / "g0_weights_unit.npy"
    g0_weights = np.ones(n, dtype=np.float32)
    np.save(g0_weights_path, g0_weights, allow_pickle=False)
    g0_weights_path.with_suffix(".json").write_text(json.dumps({
        "schema_version": "robomimic_v20s_graph_adv_weights_v1",
        "dataset_id": data.dataset_id,
        "row_count": n,
        "qc_observations_content_sha256": _content_sha256(data.observations),
        "actions_content_sha256": _content_sha256(data.actions),
        "weights_content_sha256": _content_sha256(g0_weights),
        "normalization": "none",
        "definition": "unit weights because G0 advantage is identically zero",
    }, indent=2, sort_keys=True) + "\n")

    weights_path = dqc_dir / "graph_adv.npy"
    np.save(weights_path, weight, allow_pickle=False)
    weights_meta = {
        "schema_version": "robomimic_v20s_graph_adv_weights_v1",
        "dataset_id": data.dataset_id,
        "row_count": n,
        "qc_observations_content_sha256": _content_sha256(data.observations),
        "actions_content_sha256": _content_sha256(data.actions),
        "weights_content_sha256": _content_sha256(weight),
        "graph_hash": d1["graph_hash_full"],
        "gamma": GAMMA,
        "h": H_GRAPH,
        "normalization": "none",
        "advantage_definition": "C(s_t) - (min(5,k) + C(s_{t+5})); successful chunks use C(goal)=0",
    }
    weights_path.with_suffix(".json").write_text(
        json.dumps(weights_meta, indent=2, sort_keys=True) + "\n"
    )

    graph_diff = np.asarray(own_cost, dtype=np.float64) - c_all.astype(np.float64)
    finite = np.isfinite(own_cost) & np.isfinite(c_all)
    shorter = finite & (c_all < np.asarray(own_cost, dtype=np.float64) - 1e-8)
    reductions = graph_diff[shorter]
    result = {
        "task": task,
        "status": "prepared",
        "row_count": n,
        "graph_valid_rows": int(np.count_nonzero(valid)),
        "graph_loss_mask_rows": int(np.count_nonzero(loss_mask)),
        "heldout_better_demo_ids": heldout.tolist(),
        "G0_max_abs_advantage": float(np.max(np.abs(g0_advantage[g0_valid]))) if np.any(g0_valid) else None,
        "graph_advantage_valid_p10_p50_p90": [
            float(x) for x in np.quantile(graph_advantage[valid], [0.1, 0.5, 0.9])
        ] if np.any(valid) else None,
        "graph_C_le_C0_all_finite_rows": bool(np.all(c_all[finite] <= np.asarray(own_cost)[finite] + 1e-6)),
        "C_graph_less_C0_rows": int(np.count_nonzero(shorter)),
        "C_graph_less_C0_fraction": float(np.count_nonzero(shorter) / max(1, np.count_nonzero(finite))),
        "shortening_p50_p90": [float(x) for x in np.quantile(reductions, [0.5, 0.9])] if len(reductions) else [None, None],
        "v20g_reference_fraction": 0.13880665419727242,
        "v20g_reference_shortening_p50_p90": [71.44324684143066, 238.1608691215515],
        "graph_target_direct_exponent_error_max": max(exponent_error_direct, default=0.0),
        "graph_target_continuation_exponent_error_max": max(exponent_error_graph, default=0.0),
        "target_path": str(target_path.relative_to(ROOT)),
        "target_sha256": _file_sha256(target_path),
        "g0_target_path": str(g0_path.relative_to(ROOT)),
        "g0_target_sha256": _file_sha256(g0_path),
        "g0_unit_weight_path": str(g0_weights_path.relative_to(ROOT)),
        "g0_max_target_difference_vs_graph_valid": float(
            np.max(np.abs(y_g0[g0_valid] - np.power(GAMMA, np.maximum(0, np.asarray(goal_rows)[data.source_demo[g0_valid]] - np.flatnonzero(g0_valid)))))
        ) if np.any(g0_valid) else None,
        "weight_path": str(weights_path.relative_to(ROOT)),
        "weights_content_sha256": weights_meta["weights_content_sha256"],
        "weight_min_max": [float(weight.min()), float(weight.max())],
    }
    result["passed"] = (
        result["G0_max_abs_advantage"] is not None
        and result["G0_max_abs_advantage"] <= 1e-6
        and result["g0_max_target_difference_vs_graph_valid"] <= 1e-6
        and result["graph_C_le_C0_all_finite_rows"]
        and result["graph_target_direct_exponent_error_max"] < 1e-3
        and result["graph_target_continuation_exponent_error_max"] < 1e-3
        and int(np.count_nonzero(valid)) > 0
    )
    (dqc_dir / "prepare.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return result


def gate_g3(task: str, memory_cap_bytes: int, abort_json: Path) -> dict:
    from experiments.v19_memory import RSSWatch
    from experiments.v20g_diagnostics import _load_validated_data, stage_graph

    data, arrays, own_cost, goal_rows = _goal_arrays(task)
    graph_dir = _output(task) / "graphs" / "v1"
    graph_dir.mkdir(parents=True, exist_ok=True)
    movement_path = (
        ROOT / "outputs/robomimic/can_mh/v20f/s1_movement.json"
        if task == "can" else ROOT / "outputs/robomimic/square_mh/v20g/s1_movement.json"
    )
    with RSSWatch("v20s-g3-graph", memory_cap_bytes, abort_json, interval_s=1.0) as watch:
        stage_result = stage_graph(
            task, "V1", watch, out_dir=graph_dir, goal_state_rows=goal_rows,
            movement_path=movement_path,
        )
        data = _load_validated_data(task)
        result = _build_targets_and_weights(task, data, arrays, own_cost, goal_rows, graph_dir)
        result["graph_hash_full"] = stage_result["graph_hash_full"]
        result["graph_hash_heldout"] = stage_result["graph_hash_heldout"]
        result["graph_d1"] = stage_result["d1"]
    gate_path = _output(task) / "gates" / "g3_graph_rebuild.json"
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def gate_g2(task: str) -> dict:
    # Run the actual DQC compact sampler deterministically over every start row.
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.datasets import CSingleDataset, Dataset
    from utils.robomimic import load_robomimic_fields

    fields, data = load_robomimic_fields(task, protocol="absorbing_goal")
    _, _, _, goal_rows = _goal_arrays(task)
    result = {"task": task, "gamma": GAMMA, "row_count": len(data.observations), "horizons": {}}
    for horizon in (H_TD, H_GRAPH):
        config = {
            "backup_horizon": horizon,
            "discount": GAMMA,
            "critic_mode": "td",
            "policy_chunk_size": 5,
        }
        dataset = Dataset.create(**fields)
        sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
        all_k = np.empty(len(data.observations), dtype=np.int32)
        sampled_k = np.empty_like(all_k)
        sampled_reward = np.empty(len(all_k), dtype=np.float32)
        sampled_mask = np.empty(len(all_k), dtype=np.float32)
        sampled_critic_valid = np.empty(len(all_k), dtype=np.float32)
        for lo in range(0, len(all_k), 4096):
            hi = min(len(all_k), lo + 4096)
            idxs = np.arange(lo, hi, dtype=np.int64)
            batch = sampler.sample(len(idxs), idxs=idxs)
            actual = np.maximum(0, goal_rows[data.source_demo[idxs]] - idxs).astype(np.int32)
            all_k[lo:hi] = actual
            sampled_k[lo:hi] = np.asarray(batch["high_value_backup_horizon"], dtype=np.int32)
            sampled_reward[lo:hi] = np.asarray(batch["high_value_rewards"], dtype=np.float32)
            sampled_mask[lo:hi] = np.asarray(batch["high_value_masks"], dtype=np.float32)
            sampled_critic_valid[lo:hi] = np.asarray(batch["high_value_critic_valids"], dtype=np.float32)
        direct = all_k <= horizon
        expected = np.power(GAMMA, all_k[direct]).astype(np.float32)
        error = np.abs(sampled_reward[direct] - expected)
        goal_start = np.asarray(fields["masks"]) == 0.0
        bins = {
            "0": int(np.count_nonzero(all_k == 0)),
            "1_to_5": int(np.count_nonzero((all_k >= 1) & (all_k <= 5))),
            "6_to_25": int(np.count_nonzero((all_k >= 6) & (all_k <= 25))),
            "26_plus": int(np.count_nonzero(all_k > 25)),
        }
        row = {
            "horizon": horizon,
            "k_distribution_bins": bins,
            "k_le_horizon_starts": int(np.count_nonzero(direct)),
            "k_le_horizon_target_max_abs_error_vs_gamma_k": float(np.max(error)) if len(error) else None,
            "goal_start_rows": int(np.count_nonzero(goal_start)),
            "goal_start_y_equals_one": bool(np.all(sampled_reward[goal_start] == 1.0)),
            "sampler_success_mask_zero_count": int(np.count_nonzero(sampled_mask == 0.0)),
            "critic_valid_starts": int(np.count_nonzero(sampled_critic_valid > 0.0)),
            "backup_horizon_counts": {
                str(k): int(np.count_nonzero(sampled_k == k))
                for k in sorted(set(sampled_k.tolist()))
            },
        }
        if horizon == H_GRAPH:
            graph_target_path = _output(task) / "dqc" / "graph_targets.npz"
            graph_dir = _output(task) / "graphs" / "v1"
            with np.load(graph_target_path, allow_pickle=False) as archive:
                graph_y = np.asarray(archive["y"], dtype=np.float32)
                graph_valid = np.asarray(archive["valid"], dtype=np.bool_)
            with np.load(graph_dir / "graph_arrays.npz", allow_pickle=False) as archive:
                c_graph = np.asarray(archive["cost_steps"], dtype=np.float32)
            direct_mask = graph_valid & (all_k <= H_GRAPH)
            direct_error = np.abs(
                np.log(np.maximum(graph_y[direct_mask], 1e-30)) / np.log(GAMMA)
                - all_k[direct_mask]
            )
            cont_mask = graph_valid & (all_k > H_GRAPH)
            expected_exp = np.empty(np.count_nonzero(cont_mask), dtype=np.float64)
            rows = np.flatnonzero(cont_mask)
            for i, row_id in enumerate(rows):
                endpoint = int(row_id) + H_GRAPH
                expected_exp[i] = H_GRAPH + float(c_graph[endpoint])
            continuation_error = np.abs(
                np.log(np.maximum(graph_y[cont_mask], 1e-30)) / np.log(GAMMA)
                - expected_exp
            )
            row["graph_target_direct_rows"] = int(np.count_nonzero(direct_mask))
            row["graph_target_continuation_rows"] = int(np.count_nonzero(cont_mask))
            row["graph_direct_exponent_max_error"] = float(np.max(direct_error)) if len(direct_error) else 0.0
            row["graph_continuation_exponent_max_error"] = float(np.max(continuation_error)) if len(continuation_error) else 0.0
            with np.load(graph_target_path, allow_pickle=False) as archive:
                graph_loss_mask = np.asarray(archive["loss_mask"], dtype=np.bool_)
            row["graph_target_loss_mask_rows"] = int(np.count_nonzero(graph_loss_mask))
        result["horizons"][str(horizon)] = row
    result["passed"] = (
        all(result["horizons"][str(h)]["k_le_horizon_starts"] > 0 for h in (H_TD, H_GRAPH))
        and all(result["horizons"][str(h)]["goal_start_y_equals_one"] for h in (H_TD, H_GRAPH))
        and result["horizons"][str(H_GRAPH)]["graph_direct_exponent_max_error"] < 1e-3
        and result["horizons"][str(H_GRAPH)]["graph_continuation_exponent_max_error"] < 1e-3
    )
    path = _output(task) / "gates" / "g2_sampler_targets.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def gate_g4(task: str) -> dict:
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    from utils.datasets import CSingleDataset, Dataset
    from utils.robomimic import attach_graph_targets, load_robomimic_fields

    old_fields, data = load_robomimic_fields(task, protocol="legacy_next_observations")
    old_graph_path = ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20o" / "dqc" / "graph_targets.npz"
    counts = {}
    for method, horizon in (("DQC_td", 25), ("DQC_graph", 5)):
        fields = dict(old_fields)
        mode = "td" if method == "DQC_td" else "graph"
        config = {"backup_horizon": horizon, "discount": GAMMA, "critic_mode": mode, "policy_chunk_size": 5}
        if mode == "graph":
            attach_graph_targets(fields, old_graph_path, data.dataset_id, horizon=horizon, gamma=GAMMA)
        old_dataset = CSingleDataset(Dataset.create(**fields), config)
        counts[method] = int(len(old_dataset.dataset.valid_idxs))
    new_fields, _ = load_robomimic_fields(task, protocol="absorbing_goal")
    new_count = int(np.count_nonzero(new_fields["valids"] > 0.0))
    result = {
        "task": task,
        "v20o_actor_sample_rows": counts,
        "v20s_actor_sample_rows": new_count,
        "increase_vs_v20o": {key: new_count - value for key, value in counts.items()},
        "v20s_goal_tail_actor_rows_included": int(np.count_nonzero(
            (new_fields["masks"] == 0.0) & (new_fields["valids"] > 0.0)
        )),
    }
    path = _output(task) / "gates" / "g4_actor_rows.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def summarize_qc_tail(task: str) -> dict:
    data, arrays, _, goal_rows = _goal_arrays(task)
    h = H_GRAPH
    qc_valid = np.zeros(len(data.observations), dtype=np.bool_)
    for lo_raw, hi_raw in zip(data.demo_offsets[:-1], data.demo_offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        for row in range(lo, max(lo, hi - h)):
            end = row + h
            if end >= hi or np.any(data.terminals[row:end - 1]):
                continue
            qc_valid[row] = True
    goal_tail_rows = arrays["masks"] == 0.0
    reward_tail_rows = np.zeros(len(data.observations), dtype=np.bool_)
    positive_reward_rows_after_first = 0
    for lo_raw, hi_raw in zip(data.demo_offsets[:-1], data.demo_offsets[1:]):
        lo, hi = int(lo_raw), int(hi_raw)
        first = np.flatnonzero(data.rewards[lo:hi] > 0.0)
        if len(first):
            first_global = lo + int(first[0])
            reward_tail_rows[first_global:hi] = data.rewards[first_global:hi] > 0.0
            positive_reward_rows_after_first += int(np.count_nonzero(data.rewards[first_global + 1:hi] > 0.0))
    qc_success_tail_rows = data.terminals.astype(bool)
    result = {
        "task": task,
        "qc_loader_masks_are_1_minus_dones": True,
        "qc_loader_terminals_use_hdf5_dones": True,
        "qc_zero_mask_rows": int(np.count_nonzero(data.terminals)),
        "qc_terminal_rows": int(np.count_nonzero(data.terminals)),
        "raw_positive_reward_rows": int(np.count_nonzero(data.rewards > 0.0)),
        "positive_reward_rows_from_first_success_onward": int(np.count_nonzero(reward_tail_rows)),
        "positive_reward_rows_strictly_after_first_success": positive_reward_rows_after_first,
        "qc_terminal_tail_rows_invalidated_by_h5_chunk_rule": int(
            np.count_nonzero(qc_success_tail_rows & ~qc_valid)
        ),
        "goal_tail_rows": int(np.count_nonzero(goal_tail_rows)),
        "goal_tail_rows_with_h5_graph_target_validity": int(np.count_nonzero(goal_tail_rows & qc_valid)),
        "first_goal_rows": int(len(goal_rows)),
        "code_rule": "QC h-step target validity rejects a terminal before the last action; QC robomimic loader retains repeated dones and rewards.",
    }
    path = _output(task) / "gates" / "qc_tail_protocol.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["output"] = str(path.relative_to(ROOT))
    return result


def _find_run_dir(task: str, label: str) -> Path:
    root = _output(task) / "runs" / label / "seed0"
    matches = sorted({path.parent for path in root.rglob("params_300000.pkl")}) if root.exists() else []
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one 300k checkpoint under {root}, found {len(matches)}")
    return matches[0]


def posttrain_td_outputs(task: str, run_dir: Path | None = None) -> dict:
    """Measure TD networks and the actual compact sampler targets at 300k."""
    sys.path.insert(0, str(ROOT / "third_party/dqc"))
    import jax
    import jax.numpy as jnp
    import ml_collections
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent
    from utils.robomimic import load_robomimic_fields

    selected_run = run_dir or _find_run_dir(task, "S1" if task == "square" else "C1")
    flags = json.loads((selected_run / "flags.json").read_text())
    config = ml_collections.ConfigDict(flags["agent"])
    config.critic_mode = "td"
    config.graph_target_level = "chunk"
    fields, data = load_robomimic_fields(task, flags.get("robomimic_dataset_path"),
                                         protocol="absorbing_goal")
    fields["actions"] = np.clip(fields["actions"], -1 + 1e-5, 1 - 1e-5).astype(np.float32)
    dataset = Dataset.create(**fields)
    view = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    example_idx = int(view.dataset.valid_idxs[0])
    example = view.sample(1, idxs=np.asarray([example_idx], dtype=np.int64))
    agent = agents[config["agent_name"]].create(int(flags.get("seed", 0)), example, config)
    agent = restore_agent(agent, str(selected_run), 300_000)

    costs, goals = absorbing_goal_costs(data.rewards, data.demo_offsets)
    rng = np.random.default_rng(0)
    all_rows = np.arange(len(data.observations), dtype=np.int64)
    success_rows = all_rows[
        (goals[data.source_demo] - all_rows >= 1)
        & (goals[data.source_demo] - all_rows <= 5)
    ]
    c0_rows = all_rows[(costs >= 5) & (costs < 25)]
    rows_c0 = np.sort(rng.choice(c0_rows, size=min(1000, len(c0_rows)), replace=False))
    rows_random = np.sort(rng.choice(all_rows, size=min(2000, len(all_rows)), replace=False))
    groups = {
        "success_within_next_5_actions": success_rows,
        "C0_5_to_25_seed0": rows_c0,
        "random_rows_seed0": rows_random,
    }
    action_dim = int(agent.config["ac_action_dim"])
    horizon = int(config["backup_horizon"])
    gamma = float(config["discount"])
    outputs = {name: {key: [] for key in (
        "chunk_q", "value_q", "action_q", "chunk_target", "action_target",
        "value_target", "gamma_C0", "critic_valid", "k"
    )} for name in groups}

    def _head_mean_sigmoid(logits):
        return np.asarray(jax.device_get(jnp.mean(jax.nn.sigmoid(logits), axis=0))).reshape(-1)

    for name, rows in groups.items():
        group_out = outputs[name]
        for start in range(0, len(rows), 256):
            chosen = rows[start:start + 256]
            batch = view.sample(len(chosen), idxs=chosen)
            obs = jnp.asarray(batch["observations"], dtype=jnp.float32)
            goals_in = batch["high_value_goals"]
            chunk = jnp.asarray(batch["high_value_action_chunks"], dtype=jnp.float32)
            # `ac_action_dim` is already policy_chunk_size * env_action_dim.
            # The batch's chunk field is flattened to backup_horizon * env_action_dim,
            # so the action critic consumes its first `ac_action_dim` values.
            action5 = chunk[:, :action_dim]
            q_chunk_logits = agent.network.select("chunk_critic")(
                obs, goals=goals_in, actions=chunk
            )
            q_value_logits = agent.network.select("value")(obs, goals=goals_in)
            q_action_logits = agent.network.select("action_critic")(
                obs, goals=goals_in, actions=action5
            )
            q_target_action_logits = agent.network.select("target_action_critic")(
                obs, goals=goals_in, actions=action5
            )
            next_obs = jnp.asarray(batch["high_value_next_observations"], dtype=jnp.float32)
            v_next_logits = agent.network.select("value")(next_obs, goals=goals_in)
            chunk_q = _head_mean_sigmoid(q_chunk_logits)
            value_q = _head_mean_sigmoid(q_value_logits)
            action_q = _head_mean_sigmoid(q_action_logits)
            value_next = _head_mean_sigmoid(v_next_logits)
            value_target = _head_mean_sigmoid(q_target_action_logits)
            backup_k = np.asarray(batch["high_value_backup_horizon"], dtype=np.int32)
            rewards = np.asarray(batch["high_value_rewards"], dtype=np.float32)
            masks = np.asarray(batch["high_value_masks"], dtype=np.float32)
            chunk_target = rewards + np.power(gamma, backup_k) * masks * value_next
            critic_valid = np.asarray(batch["high_value_critic_valids"], dtype=bool)
            group_out["chunk_q"].append(chunk_q)
            group_out["value_q"].append(value_q)
            group_out["action_q"].append(action_q)
            group_out["chunk_target"].append(chunk_target)
            group_out["action_target"].append(chunk_q)
            group_out["value_target"].append(value_target)
            group_out["gamma_C0"].append(np.power(gamma, costs[chosen]))
            group_out["critic_valid"].append(critic_valid)
            group_out["k"].append(np.maximum(0, goals[data.source_demo[chosen]] - chosen))

    def quantiles(values):
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if not len(arr):
            return {"p10": None, "p50": None, "p90": None}
        return {"p10": float(np.quantile(arr, .1)), "p50": float(np.quantile(arr, .5)),
                "p90": float(np.quantile(arr, .9))}

    result_groups = {}
    for name, series in outputs.items():
        combined = {key: np.concatenate(parts) if parts else np.empty(0)
                    for key, parts in series.items()}
        eligible = combined["critic_valid"].astype(bool)
        result_groups[name] = {
            "rows": int(len(combined["k"])),
            "H25_critic_valid_rows": int(eligible.sum()),
            "k_all_rows": quantiles(combined["k"]),
            "network_sigmoid_outputs_all_rows": {
                key: quantiles(combined[key]) for key in ("chunk_q", "value_q", "action_q")
            },
            "sampler_targets_all_rows": {
                key: quantiles(combined[key]) for key in (
                    "chunk_target", "action_target", "value_target", "gamma_C0"
                )
            },
            "sampler_target_source_counts_all_rows": {
                "success_direct_reward_rows": int(np.count_nonzero(
                    (combined["k"] <= horizon) & (combined["k"] > 0)
                )),
                "bootstrap_rows": int(np.count_nonzero(combined["k"] > horizon)),
                "goal_start_rows": int(np.count_nonzero(combined["k"] == 0)),
            },
            "actual_training_targets_H25_critic_valid_rows": {
                key: quantiles(combined[key][eligible]) for key in (
                    "chunk_target", "action_target", "value_target", "gamma_C0"
                )
            },
            "actual_target_source_counts": {
                "success_direct_reward_rows": int(np.count_nonzero(
                    (combined["k"] <= horizon) & (combined["k"] > 0) & eligible
                )),
                "bootstrap_rows": int(np.count_nonzero(
                    (combined["k"] > horizon) & eligible
                )),
                "goal_start_rows": int(np.count_nonzero((combined["k"] == 0) & eligible)),
            },
        }
    result = {
        "task": task,
        "run_dir": str(selected_run.relative_to(ROOT)),
        "checkpoint_step": 300000,
        "protocol": "absorbing_goal",
        "gamma": gamma,
        "backup_horizon": horizon,
        "groups": result_groups,
    }
    path = _output(task) / "posttrain" / "td_outputs_300000.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    del agent, view, dataset
    return {**result, "output": str(path.relative_to(ROOT))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g0", "g1", "g2", "g3", "g4", "qc", "posttrain"))
    parser.add_argument("--task", choices=("can", "square"), required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--memory-cap-bytes", type=int,
        default=int(os.environ.get("V20S_MEMORY_CAP_BYTES", "0")),
    )
    parser.add_argument(
        "--abort-json", type=Path,
        default=Path(os.environ["V20S_ABORT_JSON"]) if os.environ.get("V20S_ABORT_JSON") else None,
    )
    args = parser.parse_args()
    if args.stage == "g0":
        result = gate_g0(args.task)
    elif args.stage == "g1":
        result = gate_g1(args.task)
    elif args.stage == "g2":
        result = gate_g2(args.task)
    elif args.stage == "g3":
        if args.memory_cap_bytes <= 0 or args.abort_json is None:
            parser.error("g3 requires --memory-cap-bytes and --abort-json")
        result = gate_g3(args.task, args.memory_cap_bytes, args.abort_json)
    elif args.stage == "g4":
        result = gate_g4(args.task)
    elif args.stage == "posttrain":
        result = posttrain_td_outputs(args.task, args.run_dir)
    else:
        result = summarize_qc_tail(args.task)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result.get("passed", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
