"""Run the specified policies using the v2.1ig environment workers."""
from __future__ import annotations

import numpy as np
import jax

import v21gf_data as data
import v21gf_learning as learning
import v21oc_oracle_continuous_adv as oc

WORKERS = 10
TASK_DONE_HOOK = None


def evaluate(round_id, mode, step, directory, *, collect=False, collect_seed_start=None,
             goal_projection=None, inverse_predictor_override=None,
             flow_predictor_override=None, inverse_z_ranges=None,
             inverse_input_builder=None):
    neighborhood = data.Neighborhood(round_id)
    stats = neighborhood.stats
    inverse = (learning.inverse_predictor(round_id, clip=goal_projection is None)
               if inverse_predictor_override is None else inverse_predictor_override)
    flow = ((learning.flow_predictor(round_id, step, int(mode))
             if flow_predictor_override is None else flow_predictor_override)
            if mode != "planner" else None)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "episodes.jsonl"
    rows = oc._jsonl_read(path)
    try:
        name = directory.relative_to(data.OUT).as_posix()
    except ValueError:
        name = directory.as_posix()
    start_seed = ((int(collect_seed_start) if collect_seed_start is not None else
                   2000 + 50 * (round_id - 1 if data.TASK == "can" else round_id))
                  if collect else 1000)
    seeds = set(range(start_seed, start_seed + 50))
    completed = {row["seed"] for row in rows}
    tasks = [{"kind": "eval", "eval_id": name, "seed": seed, "max_frames": 400,
              "capture_trajectory": True, "raw_observation": True,
              "include_last_action": data.TASK == "can"}
             for seed in sorted(seeds - completed)]
    launched = len(tasks)
    pool = oc.WorkerPool(WORKERS) if tasks else None
    try:
        for task in tasks:
            pool.tasks.put(task)
        while tasks:
            message = pool.messages.get(timeout=180)
            kind, worker, payload = message[:3]
            if kind == "action_request":
                _, _, request, _, seed, decision, frame, obs, previous = message[:9]
                previous_action = message[9] if len(message) > 9 else None
                try:
                    choose_kwargs = {"previous_action": previous_action,
                                     "goal_projection": goal_projection}
                    if inverse_z_ranges is not None:
                        choose_kwargs["inverse_z_ranges"] = inverse_z_ranges
                    if inverse_input_builder is not None:
                        choose_kwargs["inverse_input_builder"] = inverse_input_builder
                    action, detail = choose(neighborhood, inverse, flow, mode, obs, previous,
                                            stats, seed, decision, frame, **choose_kwargs)
                    pool.replies[worker].put((request, "ok", action, detail))
                except Exception as exc:
                    pool.replies[worker].put((request, "error", str(exc)))
                    raise
            elif kind == "task_done":
                seed = payload["seed"]
                phase_diagnostics = None
                if TASK_DONE_HOOK is not None:
                    phase_diagnostics = TASK_DONE_HOOK(payload, mode, round_id, directory)
                if collect:
                    trajectory_dir = directory / "trajectories"
                    trajectory_dir.mkdir(exist_ok=True)
                    target = trajectory_dir / f"{seed}.npz"
                    temporary = target.with_suffix(".tmp")
                    with temporary.open("wb") as handle:
                        np.savez(handle, observations=payload["observations"],
                                 executed_actions=payload["executed_actions"], length=payload["length"],
                                 success=payload["success"],
                                 success_frame=payload["length"] if payload["success"] else -1)
                    temporary.replace(target)
                row = {key: payload[key] for key in ("seed", "success", "length", "decision_count", "decisions")}
                row["success_frame"] = row["length"] if row["success"] else None
                if phase_diagnostics is not None:
                    row["phase_diagnostics"] = phase_diagnostics
                oc._jsonl_append(path, row)
                rows.append(row)
                tasks.pop()
                print(f"{name} episode={len(rows)}/50 seed={seed} success={int(row['success'])}", flush=True)
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(payload)
    finally:
        if pool is not None:
            pool.close()
    if len(rows) != 50 or {row["seed"] for row in rows} != seeds:
        raise RuntimeError(f"episode records do not match the prescribed seeds: {name}")
    lengths = [row["length"] for row in rows if row["success"]]
    decisions = [decision for row in rows for decision in row["decisions"]]
    empty = sum(row["eligible"] == 0 for row in decisions)
    result = {"episodes": len(rows), "new_episodes": launched, "successes": len(lengths),
              "success_rate": len(lengths) / len(rows), "success_length_p50": float(np.median(lengths)) if lengths else None,
              "env_steps": sum(row["length"] for row in rows), "decisions": len(decisions),
              "empty": empty, "empty_rate": empty / len(decisions),
              "eligible_p50": float(np.median([row["eligible"] for row in decisions])),
              "velocity_ratio_p50": float(np.median([row["velocity_ratio"] for row in decisions])),
              "workers": WORKERS, "devices": [str(d) for d in jax.devices()]}
    data.write_json(directory / "summary.json", result)
    return result


def choose(neighborhood, inverse, flow, mode, observation, previous, stats, seed, decision, frame,
           previous_action=None, goal_projection=None, inverse_z_ranges=None):
    raw = data.state(observation, previous)
    norm = (raw - stats["mu_s"]) / stats["sigma_s"]
    rows, dist, energy, eligible = neighborhood.candidates(norm)
    phase_closed = None
    if data.TASK == "can":
        phase_closed = np.asarray([previous_action is not None and float(previous_action[6]) > 0.0])
    delta = norm - neighborhood.norm[rows[0]]
    norm2 = float(delta @ delta)
    fraction = float(delta[23:] @ delta[23:] / norm2) if norm2 else 0.0
    selected_row = None
    if mode == "1":
        target = flow(norm, seed, decision)[0]
    elif not eligible.any():
        scores = stats["kappa"] * dist + neighborhood.cost[rows]
        selected_row = int(rows[np.lexsort((rows, dist, scores))[0]])
        target = neighborhood.normalized_goals(raw, [selected_row], phase_closed=phase_closed)[0]
    else:
        rows, energy, dist = rows[eligible], energy[eligible], dist[eligible]
        targets = neighborhood.normalized_goals(np.broadcast_to(raw, (len(rows),37)), rows+5,
                                                phase_closed=np.repeat(phase_closed, len(rows)) if phase_closed is not None else None)
        if mode == "planner":
            index = np.lexsort((rows, dist, energy))[0]
            selected_row = int(rows[index] + 5)
            target = targets[index]
        else:
            samples = flow(norm, seed, decision)
            scores = energy[None,:] + stats["kappa_z"] * np.linalg.norm(
                samples[:,None,:] - targets[None,:,:], axis=-1)
            target = samples[np.argmin(scores.min(axis=1))]
    action = inverse(np.r_[norm, target][None])[0]
    detail = {"frame": frame, "eligible": int(eligible.sum()), "velocity_ratio": fraction,
              "target_row": selected_row}
    if inverse_z_ranges is not None:
        from v21gf_multihorizon import action_diagnostics
        detail.update(action_diagnostics(target, action, inverse_z_ranges, 8, 1))
        action = np.clip(action, -1.0, 1.0)
        if mode == "planner":
            q_onew = neighborhood.query_new(observation)
            detail["d_step"] = float(stats["kappa"] * np.linalg.norm(
                np.asarray(q_onew, dtype=np.float64) -
                np.asarray(neighborhood.new_norm[selected_row], dtype=np.float64)))
    if goal_projection is not None:
        saturation = np.abs(action.reshape(5, 7)) > 1.0
        detail["g_theta_saturation_by_arm"] = [float(np.mean(saturation))]
        action = np.clip(action, -1.0, 1.0)
    return np.asarray(action, dtype=np.float32), detail
