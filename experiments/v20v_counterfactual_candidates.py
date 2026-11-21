#!/usr/bin/env python3
"""Collect Square BC-candidate counterfactual outcomes and compare selectors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
for entry in (str(ROOT), str(DQC), str(ROOT / "experiments")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import v20t_oracle_lookahead as v20t
import v20u_oracle_fix as v20u
from utils.robomimic import load_robomimic_fields, make_robomimic_env


OUT = ROOT / "outputs/robomimic/square_mh/v20v"
R0 = ROOT / "outputs/robomimic/square_mh/v20q/r0"
ACTOR_RUN = v20t.P1_RUN
ACTOR_TARGET = v20t.P1_TARGET
CRITIC_RUN = v20t.P2_RUN
CRITIC_TARGET = v20t.P2_TARGET
GAMMA = 0.995
MAX_FRAMES = 400
N_CANDIDATES = 4
N_CONTINUATIONS = 3
HANDLE_LOCAL_POS = np.asarray([0.054, 0.0, 0.0], dtype=np.float64)
PHASE_COUNTS = {"boundary": 40, "early_approach": 10, "post_move": 10}
LAMBDAS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)


def _json_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _feature_matrix(observations: np.ndarray) -> np.ndarray:
    """Handle-site-frame EEF xyz, relative rot6d (first two rows), gripper gap."""
    from scipy.spatial.transform import Rotation

    obs = np.asarray(observations, dtype=np.float64)
    if obs.ndim == 1:
        obs = obs[None, :]
    if obs.shape[1] != 23:
        raise ValueError(f"expected QC robomimic obs width 23, got {obs.shape}")
    eef_pos = obs[:, 0:3]
    eef_quat = obs[:, 3:7]  # QC robomimic convention: xyzw
    opening = obs[:, 7] - obs[:, 8]
    obj_pos = obs[:, 16:19]
    obj_quat = obs[:, 19:23]  # xyzw
    object_rotation = Rotation.from_quat(obj_quat)
    eef_rotation = Rotation.from_quat(eef_quat)
    # The handle site is attached to the nut object body, so its rotation is
    # the object rotation and its local origin is HANDLE_LOCAL_POS.
    eef_pos_in_site = object_rotation.inv().apply(eef_pos - obj_pos) - HANDLE_LOCAL_POS
    relative_rotation = object_rotation.inv() * eef_rotation
    rot_mats = relative_rotation.as_matrix()
    rot6d = rot_mats[:, :2, :].reshape((-1, 6))
    return np.concatenate((eef_pos_in_site, rot6d, opening[:, None]), axis=1).astype(np.float64)


def _feature_scale_and_tree() -> tuple[np.ndarray, np.ndarray, np.ndarray, cKDTree, dict]:
    fields, data = load_robomimic_fields("square")
    observations = np.asarray(fields["observations"], dtype=np.float32)
    features = _feature_matrix(observations)
    means = np.mean(features, axis=0)
    stds = np.std(features, axis=0, ddof=0)
    if np.any(stds < 1e-10):
        raise RuntimeError("dataset feature has near-zero standard deviation")
    standardized = (features - means) / stds
    tree = cKDTree(standardized, compact_nodes=True, balanced_tree=True)
    metadata = {
        "dataset_id": str(data.dataset_id),
        "rows": int(len(features)),
        "feature_names": ["handle_site_relative_eef_xyz_x", "handle_site_relative_eef_xyz_y",
                          "handle_site_relative_eef_xyz_z", "eef_rot6d_row0_x", "eef_rot6d_row0_y",
                          "eef_rot6d_row0_z", "eef_rot6d_row1_x", "eef_rot6d_row1_y",
                          "eef_rot6d_row1_z", "gripper_opening_q0_minus_q1"],
        "feature_frame": "SquareNut handle_site frame; relative position R_object.T*(eef-object)-[0.054,0,0]; relative orientation R_object.T*R_eef",
        "rotation_6d_convention": "first two rows of relative rotation matrix, row-major",
        "handle_site_local_position_m": HANDLE_LOCAL_POS.tolist(),
        "quaternion_order": "xyzw",
        "standardization": "dataset feature mean and population standard deviation; Euclidean distances in z-score coordinates",
        "feature_mean": means.tolist(),
        "feature_std": stds.tolist(),
    }
    return observations, features, means, tree, {**metadata, "std": stds}


def _support_distance(observation: np.ndarray, means: np.ndarray, stds: np.ndarray, tree: cKDTree) -> tuple[float, np.ndarray]:
    feature = _feature_matrix(observation)[0]
    scaled = (feature - means) / stds
    distances, _ = tree.query(scaled, k=5, workers=1)
    return float(np.mean(distances)), feature


def _distance_to_handle(observation: np.ndarray) -> float:
    feature = _feature_matrix(observation)[0]
    return float(np.linalg.norm(feature[:3]))


def _candidate_phase(row: dict) -> str | None:
    if row["phase"] == "post_move":
        return "post_move"
    distance = _distance_to_handle(row["saved_observation"])
    if distance < 0.05:
        return "boundary"
    if distance > 0.15:
        return "early_approach"
    return None


def _pick_phase(candidates: list[dict], count: int, rng: np.random.Generator) -> list[dict]:
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    by_outcome = {False: [], True: []}
    for row in shuffled:
        by_outcome[bool(row["r0_success"])].append(row)

    def capacity(rows: list[dict]) -> int:
        counts: dict[int, int] = {}
        for row in rows:
            counts[row["seed"]] = min(2, counts.get(row["seed"], 0) + 1)
        return sum(counts.values())

    caps = {outcome: capacity(rows) for outcome, rows in by_outcome.items()}
    if sum(caps.values()) < count:
        raise RuntimeError(f"not enough phase candidates: need={count}, capacities={caps}")
    if caps[False] and caps[True]:
        success_count = int(round(count * caps[True] / sum(caps.values())))
        success_count = min(count - 1, max(1, success_count))
    else:
        success_count = count if caps[True] else 0
    failure_count = count - success_count
    if success_count > caps[True]:
        failure_count += success_count - caps[True]
        success_count = caps[True]
    if failure_count > caps[False]:
        success_count += failure_count - caps[False]
        failure_count = caps[False]

    selected: list[dict] = []
    per_seed: dict[int, int] = {}
    for outcome, need in ((True, success_count), (False, failure_count)):
        for row in by_outcome[outcome]:
            seed = int(row["seed"])
            if per_seed.get(seed, 0) >= 2:
                continue
            selected.append(row)
            per_seed[seed] = per_seed.get(seed, 0) + 1
            if sum(bool(x["r0_success"]) == outcome for x in selected) >= need:
                break
    if len(selected) != count:
        raise RuntimeError(f"phase selection failed: got {len(selected)} of {count}")
    return selected


def _select_states(replayed: list[dict]) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(0)
    pools = {phase: [] for phase in PHASE_COUNTS}
    for episode in replayed:
        success = bool(episode["saved"]["success"])
        for row in episode["decisions"]:
            phase = _candidate_phase(row)
            if phase is not None:
                pools[phase].append({
                    "seed": int(row["seed"]), "decision": int(row["decision"]),
                    "frame": int(row["frame"]), "phase": phase,
                    "r0_success": success,
                    "saved_observation": row["saved_observation"].copy(),
                    "saved_flat": row["saved_flat"].copy(),
                })
    selected: list[dict] = []
    pool_report = {}
    for phase, count in PHASE_COUNTS.items():
        pool_report[phase] = {
            "available_decisions": len(pools[phase]),
            "available_success_episode_decisions": sum(x["r0_success"] for x in pools[phase]),
            "available_failure_episode_decisions": sum(not x["r0_success"] for x in pools[phase]),
        }
        selected.extend(_pick_phase(pools[phase], count, rng))
    # Assign stable state numbers, then stratify A/B by phase with a fresh
    # seed-0 generator so selection and split are independently reproducible.
    for state_number, row in enumerate(selected):
        row["state_number"] = state_number
    split_rng = np.random.default_rng(0)
    for phase in PHASE_COUNTS:
        rows = [x for x in selected if x["phase"] == phase]
        indices = np.arange(len(rows))
        split_rng.shuffle(indices)
        for offset, idx in enumerate(indices):
            rows[int(idx)]["split"] = "A" if offset < len(rows) // 2 else "B"
    if len({x["seed"] for x in selected if x["r0_success"]}) == 0 or len({x["seed"] for x in selected if not x["r0_success"]}) == 0:
        raise RuntimeError("selected states must include both successful and failed R0 episodes")
    for phase in PHASE_COUNTS:
        rows = [x for x in selected if x["phase"] == phase]
        pool_report[phase]["selected_count"] = len(rows)
        pool_report[phase]["selected_success_episode_count"] = sum(x["r0_success"] for x in rows)
        pool_report[phase]["selected_failure_episode_count"] = sum(not x["r0_success"] for x in rows)
        pool_report[phase]["max_states_per_episode"] = max(
            sum(x["seed"] == seed for x in rows) for seed in {x["seed"] for x in rows}
        )
    return selected, pool_report


def _continuation_key(state_number: int, repeat: int, decision: int):
    key = jax.random.PRNGKey(0)
    key = jax.random.fold_in(key, int(state_number))
    key = jax.random.fold_in(key, int(repeat))
    return jax.random.fold_in(key, int(decision))


def _sample_one_chunk(actor, observation: np.ndarray, state_number: int, repeat: int, decision: int) -> np.ndarray:
    noise = jax.random.normal(_continuation_key(state_number, repeat, decision), (1, v20t.ACTION_SIZE))
    obs = jnp.asarray(observation, dtype=jnp.float32)[None, :]
    action = actor.compute_flow_actions(obs, noise)
    return np.asarray(jax.device_get(action), dtype=np.float32).reshape(v20t.HORIZON, v20t.ACTION_DIM)


def _successor_value(actor, critic, observation: np.ndarray, seed: int, decision: int) -> float:
    noise = jax.random.normal(v20t._episode_key(seed, decision, stream=1),
                              (32, v20t.ACTION_SIZE))[:N_CANDIDATES]
    obs = jnp.asarray(observation, dtype=jnp.float32)
    obs_batch = jnp.broadcast_to(obs, (N_CANDIDATES, obs.shape[-1]))
    actions = actor.compute_flow_actions(obs_batch, noise)
    logits = critic.network.select("action_critic")(obs_batch, goals=None, actions=actions)
    if logits.ndim == 3 and logits.shape[-1] == 1:
        logits = logits[..., 0]
    # Match v2.0t/u: two-head sigmoid mean for each action, then mean over
    # four fixed-noise actor actions.
    return float(jax.device_get(jnp.mean(jnp.mean(jax.nn.sigmoid(logits), axis=0))))


def _run_chunk(env, chunk: np.ndarray, max_steps: int, absolute_start_frame: int) -> dict:
    observation = None
    done = False
    success = False
    first_success_frame = -1
    used = 0
    last_info: dict = {}
    trace = []
    for action in np.asarray(chunk, dtype=np.float32)[:max_steps]:
        observation, _, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
        observation = np.asarray(observation, dtype=np.float32)
        trace.append(observation.copy())
        used += 1
        last_info = info
        if bool(info.get("success", 0)):
            success = True
            if first_success_frame < 0:
                first_success_frame = absolute_start_frame + used
        done = bool(terminated or truncated)
        if done or used >= max_steps:
            break
    qpos, qvel = v20u._data_arrays(env)
    return {"observation": observation, "done": done, "success": success,
            "first_success_frame": first_success_frame, "used": used,
            "qpos": qpos, "qvel": qvel, "trace": trace, "info": last_info}


def _continue_episode(env, snapshot: dict, actor, chunk: np.ndarray, observation: np.ndarray,
                      frame: int, state_number: int, repeat: int) -> dict:
    v20u._restore_wrapper(snapshot, env)
    elapsed = 0
    success = False
    first_success_frame = -1
    done = False
    result = _run_chunk(env, chunk, min(v20t.HORIZON, MAX_FRAMES - frame), frame)
    observation = result["observation"]
    elapsed += result["used"]
    done = result["done"]
    success = result["success"]
    first_success_frame = result["first_success_frame"]
    decision = 0
    while not done and frame + elapsed < MAX_FRAMES:
        continuation = _sample_one_chunk(actor, observation, state_number, repeat, decision)
        result = _run_chunk(env, continuation, min(v20t.HORIZON, MAX_FRAMES - frame - elapsed), frame + elapsed)
        observation = result["observation"]
        elapsed += result["used"]
        if result["success"] and first_success_frame < 0:
            first_success_frame = result["first_success_frame"]
        success = success or result["success"]
        done = result["done"]
        decision += 1
        if result["used"] <= 0:
            raise RuntimeError("continuation executed zero steps")
    qpos, qvel = v20u._data_arrays(env)
    return {
        "success": bool(success or result["info"].get("success", 0)),
        "success_frame_from_decision": int(first_success_frame - frame) if first_success_frame >= 0 else -1,
        "absolute_success_frame": int(first_success_frame),
        "final_frame": int(frame + elapsed),
        "final_qpos": qpos,
        "final_qvel": qvel,
    }


def _replay_and_snapshot_selected(env, selected: list[dict]) -> dict[tuple[int, int], dict]:
    by_seed: dict[int, set[int]] = {}
    for row in selected:
        by_seed.setdefault(int(row["seed"]), set()).add(int(row["decision"]))
    snapshots: dict[tuple[int, int], dict] = {}
    for seed in sorted(by_seed):
        replay = v20u._replay_r0_episode(env, seed, snapshot_decisions=by_seed[seed])
        if replay["saved_flat_max_abs"] != 0.0 or replay["saved_observation_max_abs"] != 0.0:
            raise RuntimeError(f"R0 replay did not reproduce seed {seed}: {replay['saved_flat_max_abs']}, {replay['saved_observation_max_abs']}")
        if replay["replayed_success"] != replay["saved"]["success"] or replay["replayed_length"] != replay["saved"]["length"]:
            raise RuntimeError(f"R0 replay outcome differs for seed {seed}")
        for row in replay["decisions"]:
            if "runtime_snapshot" in row:
                snapshots[(seed, int(row["decision"]))] = row["runtime_snapshot"]
    if len(snapshots) != len(selected):
        raise RuntimeError(f"saved runtime snapshots {len(snapshots)} != selected states {len(selected)}")
    return snapshots


def run_gate(output: Path) -> dict:
    actor, actor_view, actor_dataset, _, _ = v20t._restore_agent(ACTOR_RUN, ACTOR_TARGET)
    env = make_robomimic_env("square", seed=0)
    try:
        replayed = [v20u._replay_r0_episode(env, seed) for seed in range(50)]
        for episode in replayed:
            if episode["saved_flat_max_abs"] != 0.0 or episode["saved_observation_max_abs"] != 0.0:
                raise RuntimeError(f"R0 replay mismatch for seed {episode['seed']}")
            if episode["replayed_success"] != episode["saved"]["success"] or episode["replayed_length"] != episode["saved"]["length"]:
                raise RuntimeError(f"R0 outcome mismatch for seed {episode['seed']}")
        selected, pool_report = _select_states(replayed)
        selected.sort(key=lambda x: (list(PHASE_COUNTS).index(x["phase"]), x["state_number"]))
        for idx, row in enumerate(selected):
            row["state_number"] = idx
        # Recompute the phase-stratified A/B split after stable sorting.
        split_rng = np.random.default_rng(0)
        for phase in PHASE_COUNTS:
            rows = [x for x in selected if x["phase"] == phase]
            indices = np.arange(len(rows))
            split_rng.shuffle(indices)
            for offset, idx in enumerate(indices):
                rows[int(idx)]["split"] = "A" if offset < len(rows) // 2 else "B"
        representative = [next(row for row in selected if row["phase"] == phase) for phase in PHASE_COUNTS]
        snapshots = _replay_and_snapshot_selected(env, representative)
        checks = []
        for row in representative:
            state_number = int(row["state_number"])
            seed, decision, frame = int(row["seed"]), int(row["decision"]), int(row["frame"])
            chunks = v20t._sample_chunks(actor, row["saved_observation"], seed, decision)
            snapshot = snapshots[(seed, decision)]
            first = _continue_episode(env, snapshot, actor, chunks[0], row["saved_observation"], frame, state_number, 0)
            second = _continue_episode(env, snapshot, actor, chunks[0], row["saved_observation"], frame, state_number, 0)
            qpos_delta = v20u._max_delta(first["final_qpos"], second["final_qpos"])
            passed = (first["success"] == second["success"] and
                      first["absolute_success_frame"] == second["absolute_success_frame"] and
                      qpos_delta == 0.0)
            checks.append({
                "state_number": state_number, "seed": seed, "decision": decision,
                "phase": row["phase"], "candidate": 0, "continuation_repeat": 0,
                "first": {k: v for k, v in first.items() if k not in {"final_qpos", "final_qvel"}},
                "second": {k: v for k, v in second.items() if k not in {"final_qpos", "final_qvel"}},
                "final_qpos_max_abs_difference": qpos_delta,
                "passed": bool(passed),
            })
        passed = len(checks) == 3 and all(x["passed"] for x in checks)
        result = {
            "schema_version": "robomimic_v20v_determinism_gate_v1",
            "passed": bool(passed),
            "replay": {"episodes": 50, "success_match": sum(x["saved"]["success"] == x["replayed_success"] for x in replayed),
                       "length_match": sum(x["saved"]["length"] == x["replayed_length"] for x in replayed),
                       "max_abs_observation_difference": max(x["saved_observation_max_abs"] for x in replayed),
                       "max_abs_flat_state_difference": max(x["saved_flat_max_abs"] for x in replayed)},
            "state_pools_and_selection": pool_report,
            "selected_states": [{
                **{k: v for k, v in row.items() if k not in {"saved_observation", "saved_flat"}},
                "saved_observation": np.asarray(row["saved_observation"], dtype=np.float32).tolist(),
                "saved_flat": np.asarray(row["saved_flat"], dtype=np.float64).tolist(),
            } for row in selected],
            "gate_repeats": checks,
            "criteria": {"same_success": True, "same_success_frame": True, "final_qpos_max_abs_difference": 0.0},
            "continuation_noise": "PRNGKey(0) folded with (state_number, c, continuation_decision)",
        }
        _json_write(output / "gate.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "selected_states"}, indent=2), flush=True)
        if not passed:
            raise RuntimeError("G determinism gate failed; counterfactual collection is gated off")
        return result
    finally:
        v20t._close_env(env)
        del actor, actor_view, actor_dataset


def _run_one_counterfactual(env, snapshot: dict, actor, chunk: np.ndarray,
                            observation: np.ndarray, row: dict, repeat: int) -> dict:
    return _continue_episode(
        env, snapshot, actor, chunk, observation, int(row["frame"]),
        int(row["state_number"]), repeat,
    )


def run_collect(output: Path) -> dict:
    gate_path = output / "gate.json"
    if not gate_path.is_file():
        raise FileNotFoundError("G gate is missing")
    gate = json.loads(gate_path.read_text())
    if not gate.get("passed"):
        raise RuntimeError("G determinism gate failed; collection is gated off")
    actor, actor_view, actor_dataset, _, _ = v20t._restore_agent(ACTOR_RUN, ACTOR_TARGET)
    critic, critic_view, critic_dataset, _, _ = v20t._restore_agent(CRITIC_RUN, CRITIC_TARGET)
    dataset_obs, _, means, tree, feature_meta = _feature_scale_and_tree()
    stds = np.asarray(feature_meta.pop("std"), dtype=np.float64)
    env = make_robomimic_env("square", seed=0)
    selected = gate["selected_states"]
    by_seed: dict[int, list[dict]] = {}
    for row in selected:
        by_seed.setdefault(int(row["seed"]), []).append(row)
    output.mkdir(parents=True, exist_ok=True)
    state_summaries = []
    try:
        for seed in sorted(by_seed):
            selected_for_seed = by_seed[seed]
            snapshots = _replay_and_snapshot_selected(env, selected_for_seed)
            for row in selected_for_seed:
                state_number, decision = int(row["state_number"]), int(row["decision"])
                snapshot = snapshots[(seed, decision)]
                obs = np.asarray(row["saved_observation"], dtype=np.float32)
                chunks = v20t._sample_chunks(actor, obs, seed, decision)
                branch_rows = []
                for candidate in range(N_CANDIDATES):
                    v20u._restore_wrapper(snapshot, env)
                    branch = v20u._execute_chunk(env, chunks[candidate])
                    successor = np.asarray(branch["observation"], dtype=np.float32)
                    # Critic value uses exactly the v2.0t/u four fixed actor
                    # proposals and mean of sigmoid critic heads.
                    vhat = _successor_value(actor, critic, successor, seed, decision)
                    t_hat = float(np.log(np.clip(vhat, 1e-6, 1.0 - 1e-6)) / np.log(GAMMA))
                    support, feature = _support_distance(successor, means, stds, tree)
                    outcomes = []
                    for repeat in range(N_CONTINUATIONS):
                        outcomes.append(_run_one_counterfactual(
                            env, snapshot, actor, chunks[candidate], obs, row, repeat,
                        ))
                    successes = sum(x["success"] for x in outcomes)
                    branch_rows.append({
                        "candidate": candidate,
                        "candidate_chunk": chunks[candidate].astype(np.float32).tolist(),
                        "vhat_successor": vhat,
                        "t_hat_successor_frames": t_hat,
                        "support_distance_5nn_mean": support,
                        "successes": int(successes),
                        "continuations": N_CONTINUATIONS,
                        "p_success": float(successes / N_CONTINUATIONS),
                        "successful_frames_from_decision": [x["success_frame_from_decision"] for x in outcomes if x["success"]],
                        "continuation_outcomes": [{k: v for k, v in x.items() if k not in {"final_qpos", "final_qvel"}} for x in outcomes],
                        "successor_feature": feature.tolist(),
                    })
                record = {
                    "state_number": state_number, "reset_seed": seed,
                    "decision_number": decision, "frame": int(row["frame"]),
                    "phase": row["phase"], "split": row["split"],
                    "r0_success": bool(row["r0_success"]),
                    "candidate_results": branch_rows,
                }
                path = output / "states" / f"state_{state_number:03d}.json"
                _json_write(path, record)
                state_summaries.append({"state_number": state_number, "phase": row["phase"],
                                        "split": row["split"], "path": str(path.relative_to(ROOT))})
                print(f"collected state={state_number:02d}/59 seed={seed:02d} decision={decision} phase={row['phase']}", flush=True)
                del branch_rows, record
        summary = {
            "schema_version": "robomimic_v20v_counterfactual_collection_v1",
            "states": len(state_summaries), "candidate_count": N_CANDIDATES,
            "continuations_per_candidate": N_CONTINUATIONS,
            "counterfactual_episodes": len(state_summaries) * N_CANDIDATES * N_CONTINUATIONS,
            "actor_checkpoint": str(ACTOR_RUN.relative_to(ROOT)), "actor_step": 300_000,
            "critic_checkpoint": str(CRITIC_RUN.relative_to(ROOT)), "critic_step": 300_000,
            "value_definition": "mean over four fixed actor proposals of mean(sigmoid(two action_critic heads))",
            "success_frame_definition": "first successful environment frame minus original decision frame; -1 when unsuccessful",
            "support_distance": feature_meta,
            "selected_states": state_summaries,
        }
        _json_write(output / "collection_summary.json", summary)
        return summary
    finally:
        v20t._close_env(env)
        del actor, critic, actor_view, actor_dataset, critic_view, critic_dataset, dataset_obs, tree


def _bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return [float("nan"), float("nan")]
    indices = rng.integers(0, len(values), size=(2000, len(values)))
    means = np.mean(values[indices], axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _spearman_mean(x: np.ndarray, y: np.ndarray) -> float | None:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    value = spearmanr(x, y).statistic
    return float(value) if np.isfinite(value) else None


def run_analyze(output: Path) -> dict:
    gate = json.loads((output / "gate.json").read_text())
    if not gate.get("passed"):
        raise RuntimeError("G determinism gate failed; analysis is gated off")
    rows = []
    for path in sorted((output / "states").glob("state_*.json")):
        rows.append(json.loads(path.read_text()))
    if len(rows) != 60:
        raise RuntimeError(f"expected 60 state files, found {len(rows)}")
    for row in rows:
        if len(row["candidate_results"]) != 4 or any(x["continuations"] != 3 for x in row["candidate_results"]):
            raise RuntimeError("counterfactual collection is incomplete")
    rng = np.random.default_rng(0)
    rule_choices: dict[str, np.ndarray] = {}
    rule_choices["random"] = np.full((len(rows),), -1, dtype=np.int8)
    rule_choices["oracle_best"] = np.zeros((len(rows),), dtype=np.int8)
    rule_choices["progress"] = np.zeros((len(rows),), dtype=np.int8)
    rule_choices["support_only"] = np.zeros((len(rows),), dtype=np.int8)
    rule_choices["phasewise_disable"] = np.zeros((len(rows),), dtype=np.int8)
    for lam in LAMBDAS:
        rule_choices[f"pessimistic_lambda_{lam:g}"] = np.zeros((len(rows),), dtype=np.int8)

    data = []
    for i, row in enumerate(rows):
        candidates = row["candidate_results"]
        p = np.asarray([x["p_success"] for x in candidates], dtype=np.float64)
        t = np.asarray([x["t_hat_successor_frames"] for x in candidates], dtype=np.float64)
        d = np.asarray([x["support_distance_5nn_mean"] for x in candidates], dtype=np.float64)
        rule_choices["random"][i] = -1
        rule_choices["oracle_best"][i] = int(np.argmax(p))
        rule_choices["progress"][i] = int(np.argmin(t))
        rule_choices["support_only"][i] = int(np.argmin(d))
        rule_choices["phasewise_disable"][i] = -1 if row["phase"] == "boundary" else int(np.argmin(t))
        for lam in LAMBDAS:
            rule_choices[f"pessimistic_lambda_{lam:g}"][i] = int(np.argmin(t + lam * d))
        data.append({"p": p, "t": t, "d": d, "phase": row["phase"], "split": row["split"]})

    # One random candidate draw per state is used for the paired bootstrap;
    # the point estimate for the random rule is E[p_i] over its four choices.
    p_matrix = np.stack([x["p"] for x in data])
    t_matrix = np.stack([x["t"] for x in data])
    d_matrix = np.stack([x["d"] for x in data])
    oracle = np.max(p_matrix, axis=1)
    phases = ["boundary", "early_approach", "post_move", "all"]

    def indices_for(phase: str) -> np.ndarray:
        return np.arange(len(rows)) if phase == "all" else np.asarray([i for i, x in enumerate(data) if x["phase"] == phase], dtype=np.int64)

    rule_names = ["random", "oracle_best", "progress", "support_only", "phasewise_disable"] + [f"pessimistic_lambda_{x:g}" for x in LAMBDAS]
    rule_table = []
    for phase in phases:
        idx = indices_for(phase)
        random_expected = np.mean(np.mean(p_matrix[idx], axis=1))
        for rule in rule_names:
            choice = rule_choices[rule][idx]
            chosen = np.where(choice < 0, np.mean(p_matrix[idx], axis=1), p_matrix[idx, np.arange(len(idx)), np.maximum(choice, 0)])
            if rule == "random":
                paired_diff = np.zeros(len(idx), dtype=np.float64)
                mean_selected = float(random_expected)
            else:
                paired_diff = chosen - np.mean(p_matrix[idx], axis=1)
                mean_selected = float(np.mean(chosen))
            regret = oracle[idx] - chosen
            ci = _bootstrap_ci(paired_diff, rng)
            rule_table.append({
                "phase": phase, "rule": rule, "states": int(len(idx)),
                "mean_selected_p": mean_selected,
                "mean_regret_vs_oracle": float(np.mean(regret)),
                "mean_difference_vs_random": float(np.mean(paired_diff)),
                "paired_state_bootstrap_95ci_vs_random": ci,
            })

    # Lambda is selected using A only. Ties follow the declared lambda order.
    split_rows = []
    lambda_a_values = {}
    for lam in LAMBDAS:
        key = f"pessimistic_lambda_{lam:g}"
        values = {}
        for split in ("A", "B"):
            idx = np.asarray([i for i, row in enumerate(rows) if row["split"] == split], dtype=np.int64)
            choice = rule_choices[key][idx]
            chosen = p_matrix[idx, np.arange(len(idx)), choice]
            selected_p = float(np.mean(chosen))
            selected_regret = float(np.mean(oracle[idx] - chosen))
            values[split] = {"mean_selected_p": selected_p, "mean_regret_vs_oracle": selected_regret, "states": len(idx)}
        lambda_a_values[lam] = values["A"]["mean_selected_p"]
        split_rows.append({"lambda": lam, "A": values["A"], "B": values["B"]})
    selected_lambda = max(LAMBDAS, key=lambda lam: lambda_a_values[lam])
    selected_lambda_key = f"pessimistic_lambda_{selected_lambda:g}"
    lambda_selected_by_split = {}
    for split in ("A", "B"):
        idx = np.asarray([i for i, row in enumerate(rows) if row["split"] == split], dtype=np.int64)
        choice = rule_choices[selected_lambda_key][idx]
        chosen = p_matrix[idx, np.arange(len(idx)), choice]
        lambda_selected_by_split[split] = {
            "mean_selected_p": float(np.mean(chosen)),
            "mean_regret_vs_oracle": float(np.mean(oracle[idx] - chosen)),
            "states": len(idx),
        }

    contrast_table = []
    correlation_table = []
    for phase in phases:
        idx = indices_for(phase)
        gap = np.max(p_matrix[idx], axis=1) - np.mean(p_matrix[idx], axis=1)
        range_p = np.max(p_matrix[idx], axis=1) - np.min(p_matrix[idx], axis=1)
        contrast_table.append({
            "phase": phase, "states": int(len(idx)),
            "max_minus_mean_p_p50": float(np.percentile(gap, 50)),
            "max_minus_mean_p_p90": float(np.percentile(gap, 90)),
            "fraction_max_minus_min_at_least_2_over_3": float(np.mean(range_p >= (2.0 / 3.0))),
        })
        corr_t = [_spearman_mean(-t_matrix[i], p_matrix[i]) for i in idx]
        corr_d = [_spearman_mean(-d_matrix[i], p_matrix[i]) for i in idx]
        valid_t = [x for x in corr_t if x is not None]
        valid_d = [x for x in corr_d if x is not None]
        correlation_table.append({
            "phase": phase,
            "states": int(len(idx)),
            "valid_t_states": len(valid_t), "mean_spearman_minus_t_vs_p": float(np.mean(valid_t)) if valid_t else None,
            "valid_d_states": len(valid_d), "mean_spearman_minus_d_vs_p": float(np.mean(valid_d)) if valid_d else None,
        })

    result = {
        "schema_version": "robomimic_v20v_offline_selector_analysis_v1",
        "states": len(rows), "p_values": [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
        "candidate_contrast": contrast_table,
        "selector_comparison": rule_table,
        "lambda_selection": {
            "split": "phase-stratified A/B, 20 boundary + 5 early-approach + 5 post-move states per split",
            "selection_rule": "highest mean selected p on A; ties use first lambda in ascending listed order",
            "selected_lambda": selected_lambda,
            "all_lambda_A_B": split_rows,
            "selected_lambda_A": lambda_selected_by_split["A"],
            "selected_lambda_B": lambda_selected_by_split["B"],
        },
        "within_state_correlations": correlation_table,
        "offline_rules": {
            "random": "state mean of four candidate p values",
            "oracle_best": "argmax p_i",
            "progress": "argmin T_hat_i",
            "support_only": "argmin d_i",
            "pessimistic": "argmin (T_hat_i + lambda*d_i)",
            "phasewise_disable": "boundary uses random state mean; other phases use progress",
            "bootstrap": "paired state-unit bootstrap, 2000 resamples, selected p minus per-state random mean",
        },
    }
    _json_write(output / "offline_analysis.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "collect", "analyze"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == "gate":
        run_gate(output)
    elif args.stage == "collect":
        run_collect(output)
    else:
        run_analyze(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
