#!/usr/bin/env python3
"""Evaluate DQC actor chunks with one-step MuJoCo lookahead for v2.0t."""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party/dqc"
for entry in (str(ROOT), str(DQC)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

from agents import agents
from graphcritic.bridges.robomimic_events import settling_movement_nodes
from utils.datasets import CSingleDataset, Dataset
from utils.flax_utils import restore_agent
from utils.robomimic import attach_graph_targets, load_robomimic_fields, make_robomimic_env


OUT = ROOT / "outputs/robomimic/square_mh/v20t"
P1_RUN = ROOT / "outputs/robomimic/square_mh/v20p/runs/P1/dqc/v20p-square-p1-g0-bc-s0/sd00020261120_142145"
P2_RUN = ROOT / "outputs/robomimic/square_mh/v20p/runs/P2/dqc/v20p-square-p2-graph-no-awr-s0/sd00020261120_151928"
P1_TARGET = ROOT / "outputs/robomimic/square_mh/v20p/g0/graph_targets.npz"
P2_TARGET = ROOT / "outputs/robomimic/square_mh/v20o/dqc/graph_targets.npz"
GAMMA = 0.995
HORIZON = 5
ACTION_DIM = 7
ACTION_SIZE = HORIZON * ACTION_DIM
N_CANDIDATES = 4
EPISODES = 50
COMMON_STATE_ATOL = 1e-6


def _close_env(env) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()
        return
    close = getattr(getattr(env, "env", None), "close", None)
    if callable(close):
        close()


def _restore_agent(run_dir: Path, target_path: Path, step: int = 300_000):
    flags = json.loads((run_dir / "flags.json").read_text(encoding="utf-8"))
    if flags.get("task_mode") != "robomimic" or flags.get("env_name") != "square-mh-low_dim":
        raise ValueError(f"unexpected task in {run_dir}/flags.json")
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    if config.get("graph_target_level") != "action" or int(config["policy_chunk_size"]) != HORIZON:
        raise ValueError(f"{run_dir} is not the v2.0p h=5 action-critic run")
    fields, data = load_robomimic_fields("square", flags.get("robomimic_dataset_path"))
    attach_graph_targets(
        fields,
        target_path,
        data.dataset_id,
        horizon=int(config["backup_horizon"]),
        gamma=float(config["discount"]),
    )
    fields["actions"] = np.clip(fields["actions"], -1.0 + 1e-5, 1.0 - 1e-5).astype(np.float32, copy=False)
    dataset = Dataset.create(**fields)
    view = CSingleDataset(dataset, config)
    sample = view.sample(1, idxs=np.asarray([int(view.dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(int(flags.get("seed", 0)), sample, config)
    agent = restore_agent(agent, str(run_dir), step)
    return agent, view, dataset, data, flags


def _episode_key(seed: int, decision: int, stream: int = 0):
    key = jax.random.PRNGKey(0)
    key = jax.random.fold_in(key, int(seed))
    key = jax.random.fold_in(key, int(decision))
    return jax.random.fold_in(key, int(stream))


def _sample_chunks(actor, observation: np.ndarray, seed: int, decision: int) -> np.ndarray:
    """Use the first four proposals from a fixed 32-noise batch."""
    noise = jax.random.normal(_episode_key(seed, decision), (32, ACTION_SIZE))[:N_CANDIDATES]
    obs = jnp.asarray(observation, dtype=jnp.float32)
    obs_batch = jnp.broadcast_to(obs, (N_CANDIDATES, obs.shape[-1]))
    actions = actor.compute_flow_actions(obs_batch, noise)
    return np.asarray(jax.device_get(actions), dtype=np.float32).reshape(N_CANDIDATES, HORIZON, ACTION_DIM)


def _score_successors(actor, critic, observations: np.ndarray, seed: int, decision: int):
    """Estimate each successor's value by averaging four actor-action q values."""
    value_noise = jax.random.normal(_episode_key(seed, decision, stream=1), (32, ACTION_SIZE))[:N_CANDIDATES]
    obs = jnp.asarray(observations, dtype=jnp.float32)
    obs_batch = jnp.broadcast_to(obs[:, None, :], (N_CANDIDATES, N_CANDIDATES, obs.shape[-1]))
    noise_batch = jnp.broadcast_to(
        value_noise[None, :, :], (N_CANDIDATES, N_CANDIDATES, ACTION_SIZE)
    )
    flat_obs = obs_batch.reshape((-1, obs.shape[-1]))
    flat_noise = noise_batch.reshape((-1, ACTION_SIZE))
    actions = actor.compute_flow_actions(flat_obs, flat_noise)
    logits = critic.network.select("action_critic")(
        flat_obs, goals=None, actions=actions
    )
    if logits.ndim == 3 and logits.shape[-1] == 1:
        logits = logits[..., 0]
    q = jnp.mean(jax.nn.sigmoid(logits), axis=0).reshape((N_CANDIDATES, N_CANDIDATES))
    values = jnp.mean(q, axis=1)
    q_np = np.asarray(jax.device_get(q), dtype=np.float32)
    value_np = np.asarray(jax.device_get(values), dtype=np.float32)
    return value_np, q_np


def _sim_data(env):
    return env.env.env.sim.data


def _sim_arrays(env):
    data = _sim_data(env)
    return np.asarray(data.qpos).copy(), np.asarray(data.qvel).copy()


def _copy_rng_state():
    return np.random.get_state(), random.getstate()


def _restore_rng_state(state) -> None:
    np.random.set_state(state[0])
    random.setstate(state[1])


def _simulate_branch(branch_env, payload: dict, frame: int, chunk: np.ndarray):
    """Restore only the independent branch environment and execute one chunk."""
    rng_state = _copy_rng_state()
    try:
        restore_payload = {
            "states": np.asarray(payload["states"]).copy(),
            "model": str(payload["model"]),
        }
        if payload.get("ep_meta") is not None:
            restore_payload["ep_meta"] = str(payload["ep_meta"])
        branch_env.env.reset_to(restore_payload)
        branch_env.t = int(frame)
        branch_env.episode_length = int(frame)
        branch_env.episode_return = 0.0
        observation = np.asarray(branch_env.get_observation(), dtype=np.float32)
        done = False
        success = False
        used = 0
        for action in chunk:
            observation, _, terminated, truncated, info = branch_env.step(np.clip(action, -1.0, 1.0))
            observation = np.asarray(observation, dtype=np.float32)
            used += 1
            success = success or bool(info.get("success", 0))
            done = bool(terminated or truncated)
            if done:
                break
        qpos, qvel = _sim_arrays(branch_env)
        return observation.copy(), success, qpos, qvel, used
    finally:
        _restore_rng_state(rng_state)


def _stats(values: list[float] | np.ndarray) -> dict:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(array):
        return {"n": 0, "p10": None, "p50": None, "p90": None}
    p10, p50, p90 = np.percentile(array, [10, 50, 90])
    return {"n": int(len(array)), "p10": float(p10), "p50": float(p50), "p90": float(p90)}


def _determinism_extremes(rollout_dir: Path) -> dict:
    """Read one episode at a time and summarize branch/main state differences."""
    qpos_values: list[np.ndarray] = []
    qvel_values: list[np.ndarray] = []
    for episode_idx in range(EPISODES):
        path = rollout_dir / f"episode_{episode_idx:02d}.npz"
        with np.load(path, allow_pickle=False) as archive:
            qpos_values.append(np.asarray(archive["selected_qpos_max_abs_diff"], dtype=np.float64))
            qvel_values.append(np.asarray(archive["selected_qvel_max_abs_diff"], dtype=np.float64))
    qpos = np.concatenate(qpos_values)
    qvel = np.concatenate(qvel_values)

    def summarize(values: np.ndarray) -> dict:
        return {
            "n": int(values.size),
            "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)),
        }

    return {"qpos_max_abs_diff": summarize(qpos), "qvel_max_abs_diff": summarize(qvel)}


def _phase_labels(frame_observations: list[np.ndarray], decision_frames: list[int]):
    observations = np.asarray(frame_observations, dtype=np.float32)
    settle, first_move, _ = settling_movement_nodes(observations, enabled=True)
    labels = ["post_move" if first_move is not None and frame >= first_move else "pre_move"
              for frame in decision_frames]
    return labels, settle, first_move


def _prefix_choice_agreement(o1_dir: Path, episode_idx: int, current: dict[str, np.ndarray]) -> dict:
    prior_path = o1_dir / f"episode_{episode_idx:02d}.npz"
    with np.load(prior_path, allow_pickle=False) as archive:
        prior_states = np.asarray(archive["decision_sim_states"], dtype=np.float64)
        prior_choices = np.asarray(archive["selected_candidate"], dtype=np.int8)
    new_states = current["decision_sim_states"]
    new_choices = current["selected_candidate"]
    compared = 0
    agreed = 0
    first_divergence = None
    for idx in range(min(len(prior_states), len(new_states))):
        if prior_states[idx].shape != new_states[idx].shape:
            first_divergence = idx
            break
        state_delta = float(np.max(np.abs(prior_states[idx] - new_states[idx])))
        if state_delta > COMMON_STATE_ATOL:
            first_divergence = idx
            break
        compared += 1
        agreed += int(prior_choices[idx] == new_choices[idx])
    return {
        "reset_seed": episode_idx,
        "same_state_decisions": compared,
        "same_choice_decisions": agreed,
        "choice_agreement": (agreed / compared) if compared else None,
        "first_state_divergence_decision": first_divergence,
    }


def run(variant: str, output: Path) -> dict:
    if variant not in {"o1", "o2"}:
        raise ValueError("variant must be o1 or o2")
    if not (P1_RUN / "params_300000.pkl").is_file() or not (P2_RUN / "params_300000.pkl").is_file():
        raise FileNotFoundError("v2.0p P1/P2 300k checkpoints are required")

    actor, actor_view, actor_dataset, data, actor_flags = _restore_agent(P1_RUN, P1_TARGET)
    critic_run, critic_target = (P2_RUN, P2_TARGET) if variant == "o1" else (P1_RUN, P1_TARGET)
    if variant == "o1":
        critic, critic_view, critic_dataset, _, critic_flags = _restore_agent(critic_run, critic_target)
    else:
        critic, critic_view, critic_dataset, critic_flags = actor, actor_view, actor_dataset, actor_flags
    if int(actor.config["ac_action_dim"]) != ACTION_SIZE or int(critic.config["ac_action_dim"]) != ACTION_SIZE:
        raise ValueError("v2.0p actor/critic action chunk width is not 5×7")

    main_env = make_robomimic_env("square", seed=0)
    branch_env = make_robomimic_env("square", seed=0)
    output.mkdir(parents=True, exist_ok=True)
    episode_rows = []
    spread_by_phase = {"pre_move": [], "post_move": []}
    qpos_errors: list[float] = []
    qvel_errors: list[float] = []
    branch_success_count = 0
    branch_evaluations = 0
    paired_agreement_rows = []
    try:
        branch_env.reset(options={"seed": 0})
        for episode_idx in range(EPISODES):
            observation, _ = main_env.reset(options={"seed": episode_idx})
            observation = np.asarray(observation, dtype=np.float32)
            frame_observations = [observation.copy()]
            decision_frames: list[int] = []
            decision_observations: list[np.ndarray] = []
            decision_sim_states: list[np.ndarray] = []
            decision_qpos: list[np.ndarray] = []
            decision_qvel: list[np.ndarray] = []
            candidate_chunks: list[np.ndarray] = []
            successor_observations: list[np.ndarray] = []
            value_q: list[np.ndarray] = []
            t_hat: list[np.ndarray] = []
            selected_candidate: list[int] = []
            branch_success: list[np.ndarray] = []
            branch_step_counts: list[np.ndarray] = []
            main_step_counts: list[int] = []
            selected_qpos_delta: list[float] = []
            selected_qvel_delta: list[float] = []
            length = 0
            decision = 0
            done = False
            info = {}

            while not done:
                frame = length
                payload = main_env.env.get_state()
                chunks = _sample_chunks(actor, observation, episode_idx, decision)
                branch_obs, branch_successes, branch_qpos, branch_qvel, branch_steps = [], [], [], [], []
                for candidate in range(N_CANDIDATES):
                    next_obs, success, qpos, qvel, branch_used = _simulate_branch(
                        branch_env, payload, frame, chunks[candidate]
                    )
                    branch_obs.append(next_obs)
                    branch_successes.append(success)
                    branch_qpos.append(qpos)
                    branch_qvel.append(qvel)
                    branch_steps.append(branch_used)
                branch_obs_array = np.asarray(branch_obs, dtype=np.float32)
                values, candidate_q = _score_successors(actor, critic, branch_obs_array, episode_idx, decision)
                candidate_t = np.log(np.clip(values.astype(np.float64), 1e-6, 1.0 - 1e-6)) / np.log(GAMMA)
                chosen = int(np.argmax(values))

                decision_frames.append(frame)
                decision_observations.append(observation.copy())
                decision_sim_states.append(np.asarray(payload["states"], dtype=np.float64).copy())
                main_qpos, main_qvel = _sim_arrays(main_env)
                decision_qpos.append(main_qpos)
                decision_qvel.append(main_qvel)
                candidate_chunks.append(chunks.copy())
                successor_observations.append(branch_obs_array)
                value_q.append(candidate_q)
                t_hat.append(candidate_t.astype(np.float32))
                selected_candidate.append(chosen)
                branch_success.append(np.asarray(branch_successes, dtype=np.bool_))
                branch_step_counts.append(np.asarray(branch_steps, dtype=np.int8))

                branch_success_count += int(np.count_nonzero(branch_successes))
                branch_evaluations += N_CANDIDATES
                chosen_branch_qpos = branch_qpos[chosen]
                chosen_branch_qvel = branch_qvel[chosen]
                used = 0
                for action in chunks[chosen]:
                    observation, _, terminated, truncated, info = main_env.step(np.clip(action, -1.0, 1.0))
                    observation = np.asarray(observation, dtype=np.float32)
                    frame_observations.append(observation.copy())
                    length += 1
                    used += 1
                    done = bool(terminated or truncated)
                    if done:
                        break
                actual_qpos, actual_qvel = _sim_arrays(main_env)
                selected_qpos_delta.append(float(np.max(np.abs(actual_qpos - chosen_branch_qpos))))
                selected_qvel_delta.append(float(np.max(np.abs(actual_qvel - chosen_branch_qvel))))
                main_step_counts.append(used)
                decision += 1
                if used <= 0:
                    raise RuntimeError("main environment did not execute a candidate action")

            labels, settling_frame, first_move = _phase_labels(frame_observations, decision_frames)
            ranges = np.asarray([float(row.max() - row.min()) for row in t_hat], dtype=np.float64)
            for phase in ("pre_move", "post_move"):
                spread_by_phase[phase].extend(ranges[np.asarray(labels) == phase].tolist())
            qpos_errors.extend(selected_qpos_delta)
            qvel_errors.extend(selected_qvel_delta)

            arrays = {
                "decision_frames": np.asarray(decision_frames, dtype=np.int32),
                "decision_observations": np.asarray(decision_observations, dtype=np.float32),
                "decision_sim_states": np.asarray(decision_sim_states, dtype=np.float64),
                "decision_qpos": np.asarray(decision_qpos, dtype=np.float64),
                "decision_qvel": np.asarray(decision_qvel, dtype=np.float64),
                "candidate_chunks": np.asarray(candidate_chunks, dtype=np.float32),
                "branch_next_observations": np.asarray(successor_observations, dtype=np.float32),
                "candidate_q_values": np.asarray(value_q, dtype=np.float32),
                "candidate_t_hat": np.asarray(t_hat, dtype=np.float32),
                "selected_candidate": np.asarray(selected_candidate, dtype=np.int8),
                "branch_success": np.asarray(branch_success, dtype=np.bool_),
                "branch_executed_steps": np.asarray(branch_step_counts, dtype=np.int8),
                "main_executed_steps": np.asarray(main_step_counts, dtype=np.int8),
                "selected_qpos_max_abs_diff": np.asarray(selected_qpos_delta, dtype=np.float64),
                "selected_qvel_max_abs_diff": np.asarray(selected_qvel_delta, dtype=np.float64),
                "decision_phase": np.asarray(labels, dtype="U10"),
                "frame_observations": np.asarray(frame_observations, dtype=np.float32),
            }
            episode_path = output / f"episode_{episode_idx:02d}.npz"
            np.savez_compressed(
                episode_path,
                **arrays,
                success=np.asarray(bool(info.get("success", 0)), dtype=np.bool_),
                success_frame=np.asarray(length if info.get("success", 0) else -1, dtype=np.int32),
                length=np.asarray(length, dtype=np.int32),
                settling_frame=np.asarray(-1 if settling_frame is None else settling_frame, dtype=np.int32),
                first_move_frame=np.asarray(-1 if first_move is None else first_move, dtype=np.int32),
            )

            row = {
                "reset_seed": episode_idx,
                "success": bool(info.get("success", 0)),
                "success_frame": int(length if info.get("success", 0) else -1),
                "length": int(length),
                "decision_count": int(decision),
                "settling_frame": settling_frame,
                "first_move_frame": first_move,
                "rollout_npz": str(episode_path.relative_to(ROOT)),
            }
            episode_rows.append(row)
            if variant == "o2":
                paired_agreement_rows.append(_prefix_choice_agreement(OUT / "rollouts/o1", episode_idx, arrays))
            print(
                f"{variant.upper()} seed={episode_idx:02d} success={int(row['success'])} "
                f"length={length} decisions={decision} first_move={first_move}",
                flush=True,
            )
            del arrays, frame_observations, observation
            gc.collect()

        successes = [row["success"] for row in episode_rows]
        successful_lengths = [row["length"] for row in episode_rows if row["success"]]
        phase_summary = {phase: _stats(values) for phase, values in spread_by_phase.items()}
        total_decisions = sum(len(values) for values in spread_by_phase.values())
        wide_decisions = sum(sum(value >= 5.0 for value in spread_by_phase[phase]) for phase in spread_by_phase)
        result = {
            "schema_version": "robomimic_v20t_oracle_lookahead_v1",
            "variant": variant.upper(),
            "task": "square-mh-low_dim",
            "actor_run": str(P1_RUN.relative_to(ROOT)),
            "actor_checkpoint_step": 300_000,
            "critic_run": str(critic_run.relative_to(ROOT)),
            "critic_checkpoint_step": 300_000,
            "critic_target": "graph" if variant == "o1" else "G0",
            "episodes": EPISODES,
            "successes": int(sum(successes)),
            "success_rate": float(np.mean(successes)),
            "success_episode_length_p50": float(np.percentile(successful_lengths, 50)) if successful_lengths else None,
            "candidate_count": N_CANDIDATES,
            "candidate_noise": "PRNGKey(0) folded with (reset_seed, decision), first four of a 32-noise batch",
            "value_noise": "candidate-state value uses an independent folded stream; same four noise vectors for all four successors",
            "value_definition": "mean over four actor proposal values; each q is mean(sigmoid(two action_critic heads))",
            "selection": "argmax Vhat(successor after candidate chunk)",
            "phase_definition": "v2.0g settling_movement_nodes(enabled=True): settling pose span <3 mm/<3 degrees over five frames; first later five-transition displacement >=5 mm",
            "phase_decision_count": int(total_decisions),
            "range_t_hat_frames": {
                "all": _stats([v for values in spread_by_phase.values() for v in values]),
                "pre_move": phase_summary["pre_move"],
                "post_move": phase_summary["post_move"],
                "fraction_at_least_5_frames": float(wide_decisions / total_decisions) if total_decisions else None,
                "at_least_5_frames_by_phase": {
                    phase: (float(np.mean(np.asarray(values) >= 5.0)) if values else None)
                    for phase, values in spread_by_phase.items()
                },
            },
            "branch_candidate_successes": int(branch_success_count),
            "branch_candidate_evaluations": int(branch_evaluations),
            "determinism": {
                "qpos_selected_branch_vs_main_max_abs": _stats(qpos_errors),
                "qvel_selected_branch_vs_main_max_abs": _stats(qvel_errors),
            },
            "paired_choice_agreement_with_o1": paired_agreement_rows if variant == "o2" else None,
            "paired_choice_agreement_summary": None,
            "reset_seeds": list(range(EPISODES)),
            "episode_results": episode_rows,
        }
        if variant == "o2":
            total_same = sum(row["same_state_decisions"] for row in paired_agreement_rows)
            total_agreed = sum(row["same_choice_decisions"] for row in paired_agreement_rows)
            result["paired_choice_agreement_summary"] = {
                "state_tolerance_max_abs": COMMON_STATE_ATOL,
                "same_state_decisions": int(total_same),
                "same_choice_decisions": int(total_agreed),
                "agreement": (total_agreed / total_same) if total_same else None,
                "first_divergence_decision_p10_p50_p90": _stats([
                    row["first_state_divergence_decision"]
                    for row in paired_agreement_rows
                    if row["first_state_divergence_decision"] is not None
                ]),
            }
        output.mkdir(parents=True, exist_ok=True)
        summary_path = output / "summary.json"
        summary_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        if variant == "o2":
            # The requested p99/max determinism figures cover both rollouts.
            # Read each episode NPZ serially so rollout arrays are never accumulated.
            for rollout_name in ("o1", "o2"):
                rollout_dir = OUT / "rollouts" / rollout_name
                prior_summary_path = rollout_dir / "summary.json"
                prior_summary = json.loads(prior_summary_path.read_text(encoding="utf-8"))
                prior_summary["determinism_p99_max"] = _determinism_extremes(rollout_dir)
                prior_summary_path.write_text(
                    json.dumps(prior_summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
        print(json.dumps({k: v for k, v in result.items() if k not in {"episode_results", "paired_choice_agreement_with_o1"}}, indent=2, sort_keys=True), flush=True)
        return result
    finally:
        _close_env(branch_env)
        _close_env(main_env)
        del actor, critic, actor_view, actor_dataset, data
        if variant == "o1":
            del critic_view, critic_dataset
        gc.collect()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("o1", "o2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.variant, args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
