#!/usr/bin/env python3
"""Online graph-goal inverse policies for v2.1ig."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]
import numpy as np
import v21iq_inverse as iq
import v21fq_learned_arrival as fq
import v21oc_oracle_continuous_adv as oc

OUT = ROOT / "outputs/robomimic/square_mh/v21oc/inverse_online"
IQ_OUT = iq.OUT
GRAPH = iq.GRAPH
DATA = iq.DATA
META_PATH = iq.META_PATH
K = 16
HORIZON = 400
SEEDS = tuple(range(1000, 1050))
WORKERS = 10
TAU_U = 6.2074664116
EXPECTED_THETA_SHA = {
    0: "210099677486641aa5c6be01a5575f18c05bba76fca10e1a979ed53a06f0b140",
    1: "e602df95a229a2cc95278ccc279ca587a8fa61abf0796af2ac9ca54248d94f07",
    2: "c172b66e14a9555635bb0a0437d77d0561afcc023371b3f1f5d502c2c7953035",
    3: "c5a3f7596d1d4d8831d9fecc51804f97074bdf443de57c7d4fc6b242a4e997dc",
    4: "32910d08c01a0ebb0c531c9ae7288098cc6355dbc7a7ca4d4e5f97116ef7bb84",
}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _append(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def _input_gate() -> dict:
    from scipy.spatial.transform import Rotation  # noqa: F401

    required = {
        "iq_input_gate": IQ_OUT / "input_gate.json",
        "iq_coordinate_check": IQ_OUT / "theta_coordinate_check.json",
        "iq_prepared_extra_stats": IQ_OUT / "prepared/extra_standardization.json",
        "normalized_obs": iq.OLD / "cache/normalized_obs.npy",
        "metadata": META_PATH,
        "subset_hdf5": DATA,
        "cost_steps": GRAPH / "cost_steps.npy",
        "demo_offsets": fq.OUT / "demo_offsets.npy",
        "demo_ids": fq.OUT / "demo_ids.npy",
        "actor_g4_100k": ROOT / "outputs/robomimic/square_mh/v21oc/gates/g4_100000.json",
        "u_reference": iq.OLD / "score_u.npy",
        "action_std_reference": META_PATH,
        "search_ood_chunk_memmap": ROOT / "outputs/robomimic/v21e/selection_ood_diag/subset_memmap/square/action_chunks.npy",
    }
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("v2.1ig input missing: " + ", ".join(missing))

    iq_gate = json.loads(required["iq_input_gate"].read_text())
    coord = json.loads(required["iq_coordinate_check"].read_text())
    if not iq_gate.get("passed"):
        raise RuntimeError("v2.1iq input gate did not pass")
    if not coord.get("passed") or max(float(coord.get("training_path_vs_evaluation_path_input_max_abs", math.inf)),
                                      float(coord.get("training_path_vs_evaluation_path_prediction_max_abs", math.inf))) > 1e-5:
        raise RuntimeError(f"v2.1iq g_theta coordinate check failed: {coord}")

    hashes = {"subset": _sha(DATA), "metadata": _sha(META_PATH),
              "cost_steps": _sha(GRAPH / "cost_steps.npy")}
    expected_hashes = {"subset": iq.SUBSET_SHA, "metadata": iq.META_SHA, "cost_steps": iq.COST_SHA}
    if hashes != expected_hashes or hashes != iq_gate.get("input_hashes"):
        raise RuntimeError(f"v2.1iq input hash mismatch: {hashes} != {expected_hashes}")

    theta_hashes = {}
    for seed, expected in EXPECTED_THETA_SHA.items():
        path = IQ_OUT / f"training/seed_{seed}/best_params.msgpack"
        if not path.is_file():
            raise FileNotFoundError(path)
        theta_hashes[str(seed)] = _sha(path)
        if theta_hashes[str(seed)] != expected:
            raise RuntimeError(f"g_theta parameter SHA mismatch at seed {seed}: {theta_hashes[str(seed)]}")

    actor_hashes = {}
    for step, expected in oc.ACTOR_SHA.items():
        path = oc.RUN / f"params_{step}.pkl"
        if not path.is_file():
            raise FileNotFoundError(path)
        actor_hashes[str(step)] = _sha(path)
        if actor_hashes[str(step)] != expected:
            raise RuntimeError(f"actor EMA SHA mismatch at {step}: {actor_hashes[str(step)]}")

    g4 = json.loads(required["actor_g4_100k"].read_text())
    if g4.get("evaluation_critic_tree_sha256") != iq.CRITIC_TREE_SHA:
        raise RuntimeError(f"critic tree SHA mismatch in G4: {g4.get('evaluation_critic_tree_sha256')}")
    coordinate = iq_gate.get("osc_coordinate_convention", {})
    output_max = iq_gate.get("osc_config", {}).get("output_max")
    slices = iq_gate.get("observation_slices", {})
    expected_slices = {"robot0_eef_pos": [0, 3], "robot0_eef_quat_xyzw": [3, 7],
        "robot0_gripper_qpos": [7, 9], "SquareNut_world_pos": [16, 19],
        "SquareNut_world_quat_xyzw": [19, 23]}
    if any(slices.get(k) != v for k, v in expected_slices.items()):
        raise RuntimeError(f"observation coordinate metadata mismatch: {slices}")
    if coordinate.get("input_ref_frame") != "world" or coordinate.get("rotation_update") != "R_delta @ R_current":
        raise RuntimeError(f"OSC coordinate metadata mismatch: {coordinate}")
    if output_max is None or list(output_max[:3]) != [0.05, 0.05, 0.05] or list(output_max[3:]) != [0.5, 0.5, 0.5]:
        raise RuntimeError(f"OSC output_max mismatch: {output_max}")

    meta, paths = fq._metadata()
    normalized = np.load(iq.OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(fq.OUT / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    demo_ids = np.load(fq.OUT / "demo_ids.npy", mmap_mode="r", allow_pickle=False)
    std = np.asarray(meta["observation_std"], dtype=np.float64)
    mean = np.asarray(meta["observation_mean"], dtype=np.float64)
    sigma_a = np.asarray(meta["action_chunk_std_35d"], dtype=np.float64)
    action_chunks = np.load(paths["action_chunks"], mmap_mode="r", allow_pickle=False)
    u_reference = np.load(iq.OLD / "score_u.npy", mmap_mode="r", allow_pickle=False)
    if normalized.shape != (48765, 23) or costs.shape != (48765,) or len(demo_ids) != 48765:
        raise RuntimeError(f"input array shape mismatch: obs={normalized.shape}, C={costs.shape}, demos={demo_ids.shape}")
    if len(offsets) != 151 or std.shape != (23,) or sigma_a.shape != (35,) or np.any(std <= 0) or np.any(sigma_a <= 0):
        raise RuntimeError("metadata/demo split dimensions mismatch")
    if action_chunks.shape != (48765, 35) or u_reference.shape != (116, 32):
        raise RuntimeError(f"u/action reference shape mismatch: chunks={action_chunks.shape}, u={u_reference.shape}")
    source_hashes = {name: _sha(path) for name, path in paths.items()}
    if source_hashes != iq_gate.get("source_memmap_sha256", source_hashes):
        raise RuntimeError("source memmap hash differs from v2.1iq input gate")

    result = {"passed": True, "input_hashes": hashes, "source_memmap_hashes": source_hashes,
        "g_theta_parameter_sha256": theta_hashes, "actor_ema_sha256": actor_hashes,
        "critic_tree_sha256": iq.CRITIC_TREE_SHA, "coordinate_check": coord,
        "standardization": {"mean_dimension": int(len(mean)), "std_dimension": int(len(std)),
                            "metadata_sha256": hashes["metadata"]},
        "shapes": {"normalized_obs": list(normalized.shape), "cost_steps": list(costs.shape),
                   "demo_offsets": list(offsets.shape), "demo_ids": list(demo_ids.shape)},
        "demo_count": int(len(offsets) - 1), "tau_u": TAU_U,
        "observation_slices": expected_slices, "quaternion_order": "xyzw",
        "osc_coordinate_convention": coordinate, "output_max": output_max,
        "actor_checkpoints": sorted(int(s) for s in actor_hashes),
        "nvidia_smi": "recorded by stage runner immediately before each GPU evaluation"}

    # tau_s: sampled source rows; each distance is the 16th nearest observation in another demo.
    from scipy.spatial import cKDTree
    n = len(normalized)
    ids = np.random.default_rng(0).choice(n, size=5000, replace=False).astype(np.int64)
    max_demo_len = int(np.diff(np.asarray(offsets, dtype=np.int64)).max())
    query_k = min(n, max_demo_len + 16)
    z = np.asarray(normalized, dtype=np.float64)
    tree = cKDTree(z, compact_nodes=True, balanced_tree=True)
    distances, indices = tree.query(z[ids], k=query_k, workers=1)
    if query_k == 1:
        distances, indices = distances[:, None], indices[:, None]
    ids_demo = np.asarray(demo_ids[ids], dtype=np.int64)
    row_demos = np.asarray(demo_ids, dtype=np.int64)
    cross16 = np.empty(len(ids), dtype=np.float64)
    for i in range(len(ids)):
        cross = distances[i][row_demos[indices[i]] != ids_demo[i]]
        if len(cross) < 16:
            raise RuntimeError(f"not enough other-demo neighbors for sampled row {ids[i]}: {len(cross)}")
        cross16[i] = float(cross[15])
    tau_s = float(np.percentile(cross16, 90, method="linear"))
    _save_npy(OUT / "tau_sample_rows.npy", ids, np.int64)
    _save_npy(OUT / "tau_sample_cross_demo_16th.npy", cross16, np.float64)
    result["tau_s"] = {"value": tau_s, "sample_count": 5000, "seed": 0,
        "sampling": "without replacement", "percentile": 90, "percentile_method": "linear",
        "rng": "numpy.default_rng(0)",
        "query_k": query_k, "distance": "standardized observation Euclidean",
        "source_rows_sha256": _sha(OUT / "tau_sample_rows.npy"),
        "distances_sha256": _sha(OUT / "tau_sample_cross_demo_16th.npy")}
    _json(OUT / "input_gate_tau.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def _save_npy(path: Path, arr, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = np.asarray(arr, dtype=dtype)
    target = np.lib.format.open_memmap(path, mode="w+", dtype=value.dtype, shape=value.shape)
    target[...] = value
    target.flush()
    del target


def _load_runtime():
    import flax
    import jax
    import jax.numpy as jnp
    from scipy.spatial import cKDTree

    gate = json.loads((OUT / "input_gate_tau.json").read_text())
    if not gate.get("passed"):
        raise RuntimeError("input gate/tau stage is incomplete")
    meta, paths = fq._metadata()
    obs = np.load(iq.OLD / "cache/normalized_obs.npy", mmap_mode="r", allow_pickle=False)
    costs = np.load(GRAPH / "cost_steps.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(fq.OUT / "demo_offsets.npy", mmap_mode="r", allow_pickle=False)
    demo_ids = np.load(fq.OUT / "demo_ids.npy", mmap_mode="r", allow_pickle=False)
    end_rows = np.load(fq.OUT / "end_rows.npy", mmap_mode="r", allow_pickle=False)
    tree = cKDTree(np.asarray(obs, dtype=np.float64), compact_nodes=True, balanced_tree=True)
    model, params, results = iq._load_theta()
    extra_stats = json.loads((IQ_OUT / "prepared/extra_standardization.json").read_text())
    extra_mean = np.asarray(extra_stats["mean"], dtype=np.float64)
    extra_std = np.asarray(extra_stats["std"], dtype=np.float64)
    if len(params) != 5 or len(results) != 5:
        raise RuntimeError("expected the existing five-model g_theta ensemble")
    return {"gate": gate, "meta": meta, "paths": paths, "obs": obs, "costs": costs,
        "offsets": offsets, "demo_ids": demo_ids, "end_rows": end_rows, "tree": tree,
        "model": model, "theta_params": params, "theta_results": results,
        "extra_mean": extra_mean, "extra_std": extra_std,
        "mean": np.asarray(meta["observation_mean"], dtype=np.float64),
        "std": np.asarray(meta["observation_std"], dtype=np.float64),
        "sigma_a": np.asarray(meta["action_chunk_std_35d"], dtype=np.float64),
        "tau_s": float(gate["tau_s"]["value"])}


def _goal_at_state(xnorm, target_norm, vnorm, runtime):
    goals = iq._goal_features(np.asarray(xnorm)[None], np.asarray(vnorm)[None],
                              np.asarray(target_norm)[None], runtime["mean"], runtime["std"])
    extra = iq._gtheta_extra(goals, np.asarray(vnorm)[None])
    model_input = np.concatenate([np.asarray(xnorm, dtype=np.float32)[None],
        np.asarray(runtime["current_h"], dtype=np.float32)[None],
        ((extra - runtime["extra_mean"]) / runtime["extra_std"]).astype(np.float32)], axis=1)
    action = iq._theta_predict(runtime["model"], runtime["theta_params"], model_input)[0]
    return np.clip(action, -1.0, 1.0), goals


def _nearest_goal(xnorm, runtime):
    d, rows = runtime["tree"].query(np.asarray(xnorm, dtype=np.float64), k=K, workers=1)
    d, rows = np.asarray(d, dtype=np.float64).reshape(-1), np.asarray(rows, dtype=np.int64).reshape(-1)
    valid = (rows + 5 <= np.asarray(runtime["end_rows"][rows], dtype=np.int64)) & (d <= runtime["tau_s"])
    rows, d = rows[valid], d[valid]
    if not len(rows):
        return {"rows": rows, "distances": d, "goal_row": None, "goal_node": None,
                "goal_cost": None, "nearest_row": int(np.asarray(runtime["tree"].query(xnorm, k=1)[1]))}
    nodes = rows + 5
    costs = np.asarray(runtime["costs"][nodes], dtype=np.float64)
    order = np.lexsort((rows, d, costs))
    nearest_row = int(np.asarray(runtime["tree"].query(xnorm, k=1)[1]))
    return {"rows": rows, "distances": d, "goal_row": int(rows[order[0]]),
        "goal_node": int(nodes[order[0]]), "goal_cost": float(costs[order[0]]),
        "nearest_row": nearest_row}


def _actor_candidates_only(actor, observation, seed: int, decision: int):
    """Sample the same ordered actor proposals as v2.1oc without critic scoring."""
    import jax
    import jax.numpy as jnp

    agent = actor["agent"]
    config = agent.config
    actor_params = agent.network.params
    if config.get("actor_type", "flow") == "adaln_zero":
        actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
    keys = jax.random.split(key, 32)
    observation = jnp.asarray(observation, dtype=jnp.float32)
    actor_action_dim = int(config.get("actor_action_dim", config["ac_action_dim"]))

    def sample_one(one_key):
        noise = jax.random.normal(one_key, (actor_action_dim,))
        return agent.compute_flow_actions(observation, noise, actor_params=actor_params)

    proposals = np.asarray(jax.device_get(jax.vmap(sample_one)(keys)), dtype=np.float32).reshape(32, -1)
    prefixes = proposals[:, :int(config["ac_action_dim"])].copy()
    return proposals, prefixes


def _evaluate(rule: str, step: int) -> dict:
    import jax

    runtime = _load_runtime()
    actor_fields, data, context, support = oc._load_context()
    actor = oc._load_agent(context, int(step))
    if actor["checkpoint_sha256"] != oc.ACTOR_SHA[int(step)] or actor["critic_tree_sha256"] != iq.CRITIC_TREE_SHA:
        raise RuntimeError("actor/critic checkpoint mismatch")

    eval_id = f"v21ig-{rule}-{int(step)}"
    stage_dir = OUT / rule / str(int(step))
    decision_dir = stage_dir / "decisions"
    decision_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = stage_dir / "episodes.jsonl"
    existing_rows = _read_jsonl(episodes_path)
    completed = {int(row["seed"]) for row in existing_rows if row.get("eval_id") == eval_id}
    tasks = [{"kind": "eval", "eval_id": eval_id, "seed": int(seed), "max_frames": HORIZON}
             for seed in SEEDS if int(seed) not in completed]
    for task in tasks:
        partial = decision_dir / f"seed_{int(task['seed'])}.jsonl.partial"
        partial.unlink(missing_ok=True)

    pool = oc.WorkerPool(WORKERS)
    states = {}
    pending = len(tasks)
    completed_now = []
    inference = 0.0
    started = time.perf_counter()
    try:
        for task in tasks:
            pool.tasks.put(task)
        while pending:
            message = pool.messages.get(timeout=180.0)
            kind, worker_id, payload = message[:3]
            if kind == "action_request":
                _, _, req, req_eval_id, seed, decision, frame, raw_obs, _ = message
                key = (str(req_eval_id), int(seed))
                state = states.get(key)
                xraw = np.asarray(raw_obs, dtype=np.float64).reshape(23)
                xnorm = (xraw - runtime["mean"]) / runtime["std"]
                if state is None:
                    h = np.zeros(35, dtype=np.float32)
                    v = np.zeros(23, dtype=np.float64)
                    actor_previous = None
                else:
                    h = np.asarray(state["last_chunk"], dtype=np.float32)
                    v = xnorm - np.asarray(state["previous_x"], dtype=np.float64)
                    actor_previous = state["actor_previous"]

                goal = _nearest_goal(xnorm, runtime)
                inverse_action = None
                goal_features = None
                if goal["goal_node"] is not None:
                    target_norm = np.asarray(runtime["obs"][int(goal["goal_node"])], dtype=np.float64)
                    runtime["current_h"] = h
                    inverse_action, goal_features = _goal_at_state(xnorm, target_norm, v, runtime)

                mode = "inverse" if inverse_action is not None else "fallback"
                chosen_index = None
                chosen_distance = None
                support_count = None
                support_empty = None
                if mode == "fallback":
                    action, elapsed, detail = oc._candidate_record(actor, raw_obs, seed, decision,
                        eval_id, support, actor_previous, continuous=False, project=True)
                    inference += elapsed
                    proposals = np.asarray(detail["proposals"], dtype=np.float32)
                    chosen_index = int(detail["selected_index"])
                    actor_previous_next = proposals[chosen_index].copy()
                elif rule == "A":
                    action = inverse_action.astype(np.float32).reshape(5, 7)
                    actor_previous_next = None
                else:
                    sample_started = time.perf_counter()
                    proposals, prefixes = _actor_candidates_only(actor, raw_obs, seed, decision)
                    query = np.asarray(raw_obs, dtype=np.float32).reshape(1, 23).astype(np.float64)
                    support_u, _nearest = support["base"]._candidate_support(query.reshape(-1), proposals,
                        metadata=support["metadata"], chunks_mm=support["chunks"],
                        action_std=support["action_std"], tree=support["tree"])
                    support_u = np.asarray(support_u, dtype=np.float64).reshape(32)
                    inference += time.perf_counter() - sample_started
                    eligible = np.flatnonzero(support_u <= TAU_U)
                    support_count = int(len(eligible))
                    support_empty = support_count == 0
                    if support_empty:
                        eligible = np.arange(32, dtype=np.int64)
                    distances = np.linalg.norm((prefixes.astype(np.float64) - inverse_action[None, :]) /
                                               runtime["sigma_a"][None, :], axis=1)
                    chosen_index = min((int(i) for i in eligible), key=lambda i: (float(distances[i]), i))
                    chosen_distance = float(distances[chosen_index])
                    action = prefixes[chosen_index].reshape(5, 7).astype(np.float32)
                    actor_previous_next = proposals[chosen_index].copy()

                action = np.clip(np.asarray(action, dtype=np.float32).reshape(5, 7), -1.0, 1.0)
                actual_chunk = action.reshape(35).copy()
                # The actor's backward-coherence history is absent after any inverse chunk.
                if mode == "inverse" and rule == "A":
                    actor_previous_next = None
                states[key] = {"last_chunk": actual_chunk, "previous_x": xnorm.copy(),
                               "actor_previous": actor_previous_next}
                near_cost = float(runtime["costs"][goal["nearest_row"]])
                row = {"eval_id": eval_id, "seed": int(seed), "decision": int(decision),
                    "frame": int(frame), "mode": mode, "candidate_count": int(len(goal["rows"])),
                    "goal_row": goal["goal_row"], "goal_node": goal["goal_node"],
                    "goal_cost": goal["goal_cost"], "nearest_current_node": int(goal["nearest_row"]),
                    "nearest_current_cost": near_cost, "support_candidate_count": support_count,
                    "support_empty": support_empty, "chosen_candidate_index": chosen_index,
                    "chosen_distance": chosen_distance,
                    "tau_s": runtime["tau_s"]}
                _append(decision_dir / f"seed_{int(seed)}.jsonl.partial", row)
                pool.replies[worker_id].put((req, "ok", action, {k: v for k, v in row.items()
                    if k not in ("seed", "frame", "candidate_count", "goal_row", "goal_node", "goal_cost",
                                 "nearest_current_node", "nearest_current_cost", "support_candidate_count",
                                 "support_empty", "chosen_candidate_index", "chosen_distance", "tau_s")}))
            elif kind == "task_done":
                result = payload
                key = (str(result["eval_id"]), int(result["seed"]))
                states.pop(key, None)
                saved = {k: v for k, v in result.items() if k not in ("kind", "decisions")}
                saved["eval_id"] = eval_id
                seed = int(saved["seed"])
                partial = decision_dir / f"seed_{seed}.jsonl.partial"
                final_decisions = decision_dir / f"seed_{seed}.jsonl"
                partial.replace(final_decisions)
                _append(episodes_path, saved)
                completed_now.append(saved)
                pending -= 1
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps({"worker": worker_id, **payload}, ensure_ascii=False))
    finally:
        worker_memory = pool.close()
    wall = time.perf_counter() - started

    rows = [r for r in _read_jsonl(episodes_path) if r.get("eval_id") == eval_id]
    if {int(r["seed"]) for r in rows} != set(SEEDS):
        raise RuntimeError(f"incomplete episodes: {len(rows)}/{len(SEEDS)}")
    decisions = []
    for seed in SEEDS:
        decisions.extend(_read_jsonl(decision_dir / f"seed_{seed}.jsonl"))
    fallback = sum(row["mode"] == "fallback" for row in decisions)
    inverse_rows = [row for row in decisions if row["mode"] == "inverse"]
    support_evaluated = [row for row in inverse_rows if rule == "B"]
    support_empty_count = sum(bool(row["support_empty"]) for row in support_evaluated)
    successful_lengths = [int(r["length"]) for r in rows if bool(r["success"])]
    summary = {"passed": True, "rule": rule, "checkpoint": int(step),
        "episode_count": len(rows), "success_count": len(successful_lengths),
        "success_rate": len(successful_lengths) / len(rows),
        "successful_length_p50": float(np.median(successful_lengths)) if successful_lengths else None,
        "decision_count": len(decisions), "fallback_decisions": int(fallback),
        "fallback_decision_rate": float(fallback / len(decisions)) if decisions else None,
        "support_evaluated_decisions": len(support_evaluated),
        "support_empty_decisions": int(support_empty_count),
        "support_empty_rate": float(support_empty_count / len(support_evaluated)) if support_evaluated else None,
        "success_rate_references": {"existing_rule_by_checkpoint": {"100000": 0.40,
             "200000": 0.32, "300000": 0.24}, "mean": 0.32},
        "actor_sha256": actor["checkpoint_sha256"], "critic_tree_sha256": actor["critic_tree_sha256"],
        "tau_s": runtime["tau_s"], "workers": WORKERS,
        "wall_seconds": wall, "episodes_per_second": len(completed_now) / wall if wall else None,
        "inference_seconds": inference, "inference_occupancy": inference / wall if wall else None,
        "worker_memory": worker_memory}
    _json(stage_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    del actor_fields, data, context, support, actor, runtime
    jax.clear_caches()
    return summary


def _report() -> None:
    gate = json.loads((OUT / "input_gate_tau.json").read_text())
    if not gate.get("passed"):
        raise RuntimeError("v2.1ig input gate/tau result missing or failed")
    lines = ["# Graph Critic v2.1ig online", "", "## 1. 입력 확인", "",
        f"- subset SHA-256: `{gate['input_hashes']['subset']}`",
        f"- metadata SHA-256: `{gate['input_hashes']['metadata']}`",
        f"- cost_steps SHA-256: `{gate['input_hashes']['cost_steps']}`",
        f"- gθ parameter SHA-256: {json.dumps(gate['g_theta_parameter_sha256'], sort_keys=True)}",
        f"- actor EMA SHA-256: {json.dumps(gate['actor_ema_sha256'], sort_keys=True)}",
        f"- critic tree SHA-256: `{gate['critic_tree_sha256']}`",
        f"- gθ coordinate check max difference: input={gate['coordinate_check']['training_path_vs_evaluation_path_input_max_abs']:.10g}, prediction={gate['coordinate_check']['training_path_vs_evaluation_path_prediction_max_abs']:.10g}, limit={gate['coordinate_check']['limit']:.10g}.",
        f"- τ_s: {gate['tau_s']['value']:.12g}; sample count={gate['tau_s']['sample_count']}; seed={gate['tau_s']['seed']}; p90 method={gate['tau_s']['percentile_method']}.",
        "- OSC: world; R_goal = R_delta·R_current; output_max position=0.05, rotation=0.5; quaternion=xyzw.",
        "- nvidia-smi outputs: `logs/` per evaluation stage.", "",
        "## 2. 평가 표", "",
        "기존 규칙 성공률: 100k=0.40, 200k=0.32, 300k=0.24; 평균=0.32.", "",
        "| checkpoint | rule | success / episodes | success rate | successful length p50 | fallback / decisions | fallback rate | B support empty / evaluated | B support empty rate |",
        "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|"]
    results = []
    a_first = OUT / "A" / "100000" / "summary.json"
    a_no_fallback = a_first.is_file() and json.loads(a_first.read_text())["fallback_decisions"] == 0
    for rule in ("A", "B"):
        for step in (100000, 200000, 300000):
            path = OUT / rule / str(step) / "summary.json"
            if path.is_file():
                s = json.loads(path.read_text())
                results.append(s)
                length = "—" if s["successful_length_p50"] is None else f"{s['successful_length_p50']:.8g}"
                support_pair = f"{s['support_empty_decisions']} / {s['support_evaluated_decisions']}" if rule == "B" else "—"
                support_rate = "—" if s["support_empty_rate"] is None else f"{s['support_empty_rate']:.8g}"
                lines.append(f"| {step} | {rule} | {s['success_count']} / {s['episode_count']} | {s['success_rate']:.8g} | {length} | {s['fallback_decisions']} / {s['decision_count']} | {s['fallback_decision_rate']:.8g} | {support_pair} | {support_rate} |")
            elif rule == "A" and step in (200000, 300000) and a_no_fallback:
                lines.append(f"| {step} | A | skipped: 100k fallback=0 | — | — | — | — | — | — |")
            else:
                raise FileNotFoundError(path)
    lines += ["", "## 3. 단계별 자원", "",
        "| stage | MemoryMax bytes | W | wall seconds | episodes/second | max PSS bytes | max RSS bytes (record only) | exit code | GPU |", "|---|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    stage_names = ["input_gate_tau"]
    for rule in ("A", "B"):
        for step in (100000, 200000, 300000):
            if (OUT / rule / str(step) / "summary.json").is_file():
                stage_names.append(f"eval_{rule}_{step}")
    nvidia_rows = []
    for stage in stage_names:
        p = OUT / "logs" / f"{stage}.resources.json"
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        if stage.startswith("eval_") and r.get("wall_seconds"):
            r["episodes_per_second"] = 50.0 / float(r["wall_seconds"])
            p.write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")
        lines.append(f"| {stage} | {r.get('memory_cap_bytes','')} | {r.get('workers','—')} | {r.get('wall_seconds','—')} | {r.get('episodes_per_second','—')} | {r.get('max_process_tree_pss_bytes','')} | {r.get('max_process_tree_rss_bytes_record_only','')} | {r.get('exit_code','')} | {r.get('gpu','—')} |")
        gpu_log = OUT / "logs" / f"{stage}.nvidia-smi.txt"
        if gpu_log.is_file():
            text = gpu_log.read_text(errors="replace")
            header = next((line.strip() for line in text.splitlines() if "NVIDIA-SMI" in line), "not available")
            gpu_name = "not available"
            for line in text.splitlines():
                match = __import__("re").search(r"\|\s*0\s+(.+?)\s+(?:Off|On)\s+\|", line)
                if match:
                    gpu_name = match.group(1).strip()
                    break
            nvidia_rows.append(f"{stage}: {header}; GPU={gpu_name}; log=`{gpu_log}`")
    if nvidia_rows:
        lines += ["", "nvidia-smi:", *[f"- {row}" for row in nvidia_rows]]
    commits = __import__("subprocess").check_output(
        ["git", "-C", str(ROOT), "log", "--oneline", "origin/quasi_develop..HEAD"], text=True).splitlines()
    lines += ["", "## 4. 커밋 목록", "", "- QC: 변경 없음.", "- FQL: 변경 없음.", "- DQC: 변경 없음.", "- 보고서 commit은 이 파일과 구현 commit을 포함한다.", "", "### Push 대상 커밋(보고서 commit 이전)", ""]
    lines.extend(f"- `{commit}`" for commit in commits)
    lines += ["", "## push 명령", "", "- QC: 변경 없음.", "- FQL: 변경 없음.", "- DQC: 변경 없음.",
        "```bash", "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc", "```", ""]
    (ROOT / "docs/reports/v2.1ig_online.md").write_text("\n".join(lines))


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("input_gate_tau")
    e = sub.add_parser("evaluate")
    e.add_argument("--rule", choices=("A", "B"), required=True)
    e.add_argument("--step", type=int, choices=(100000, 200000, 300000), required=True)
    sub.add_parser("report")
    a = p.parse_args()
    if a.stage == "input_gate_tau":
        _input_gate()
    elif a.stage == "evaluate":
        _evaluate(a.rule, a.step)
    else:
        _report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
