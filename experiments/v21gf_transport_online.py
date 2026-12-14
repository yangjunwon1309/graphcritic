"""Parallel Transport policy evaluation and atomic online collection."""
import numpy as np
from pathlib import Path

from v21gf_candidates import planner_decide, query_candidates
from v21gf_phase import phase_sequence
from v21gf_task import TRANSPORT, goal, raw_state
from v21gf_transport import OFFLINE_ROWS, OUT, WORKERS, load, sha, table_for, write
import v21gf_transport_data as data
from v21gf_transport_learning import inverse_predictor, shared_flow


def collection_dir(round_id):
    return OUT / f"round_{round_id}/collection"


def choose_inputs(observation, previous, stats):
    return data.state_from_observations(observation, previous, stats)


def normalize_goal(raw_goal, stats, goal_projection=None):
    if goal_projection is None:
        return data.normalize(raw_goal, stats, "z"), None
    return goal_projection.project_raw(raw_goal, stats)


def eval_policy(round_id, mode, step=None, *, collect_round=None, goal_projection=None,
                output_dir=None, inverse_predictor_override=None,
                flow_predictor_override=None, inverse_z_ranges=None,
                inverse_input_builder=None, flow_output_parser=None):
    from v21gf_transport_env import worker
    from v21oc_oracle_continuous_adv import WorkerPool, _jsonl_append, _jsonl_read

    collection = collect_round is not None
    name = "P" if mode == "planner" else f"flow_{step}"
    directory = (Path(output_dir) if output_dir is not None else
                 (collection_dir(collect_round) if collection else OUT / "eval" / f"round_{round_id}" / name))
    directory.mkdir(parents=True, exist_ok=True)
    episodes = _jsonl_read(directory / "episodes.jsonl")
    start = 1000 if not collection else 2000+50*(collect_round-1)
    seeds = list(range(start, start+50))
    remaining = sorted(set(seeds) - {e["seed"] for e in episodes})
    stats = load(OUT / "constants.json")
    predict = (inverse_predictor(round_id, clip=goal_projection is None)
               if inverse_predictor_override is None else inverse_predictor_override)
    flow = ((shared_flow().flow_predictor(round_id, step, 1)
             if flow_predictor_override is None else flow_predictor_override)
            if mode == "flow" else None)
    folder = data.graph_dir(round_id)
    table = table_for(round_id) if mode == "planner" else None
    raw = data.array(folder, "observations") if table is not None else None
    neighbor_rows = data.array(folder, "neighbor_normalized") if table is not None else None
    offset, groups = ([data.array(folder, k) for k in ("offsets", "skill")] if table is not None else (None, None))
    histories = {seed: (np.empty((0, 14)), [False, False]) for seed in remaining}
    measure_flow = mode == "flow" and round_id == 0 and not collection
    pool = WorkerPool(WORKERS, target=worker, schema=(TRANSPORT.horizon, TRANSPORT.action_dim, TRANSPORT.obs_dim)) if remaining else None
    memory = []
    try:
        for seed in remaining:
            pool.tasks.put({"seed": seed, "collect": collection})
        while len(episodes) < 50:
            kind, wid, payload = pool.messages.get(timeout=180.)
            if kind == "action_request":
                req, seed, decision, frame, observation, previous, commands = payload
                tail, closed = histories[seed]
                if commands:
                    last = np.asarray(commands)
                    closed = [bool(phase_sequence(np.r_[last[:, i], 0.], preceding=tail[:, i],
                                                  initial=closed[arm])[-1])
                              for arm, i in enumerate((6, 13))]
                    histories[seed] = (last[-4:], closed)
                ns = choose_inputs(observation, previous, stats)
                detail = {"phase": closed, "frame": frame, "decision": decision}
                flow_kbar = None
                if mode == "planner":
                    q = data.normalize(raw_state(TRANSPORT, observation).astype(np.float32), stats, "T")
                    query = query_candidates(q, table, stats["tau_T"], table.kappa).row(0)
                    choice, target = planner_decide(query, table)
                    z, refs, distance, world_modes = goal(
                        TRANSPORT, observation, raw[target], closed, reference_distance=0.10)
                    nz, projection_info = normalize_goal(z, stats, goal_projection)
                    ids = table.cand_index[query.idx16]
                    selected = target if choice == "return" else target - 5
                    group = data.GROUPS[int(groups[np.searchsorted(offset, selected, side="right")-1])]
                    detail.update({"mode": choice, "target": target, "idx16": ids.tolist(),
                                   "E": query.E_size, "nearest": query.nearest_dist,
                                   "N16_online_fraction": float(np.mean(ids >= OFFLINE_ROWS)),
                                   "E_online_fraction": float(np.mean(ids[query.in_E] >= OFFLINE_ROWS)) if query.E_size else None,
                                   "objects": refs.tolist(), "object_distance": distance.tolist(),
                                   "world_modes": world_modes.tolist(), "quality": group})
                    detail["query"] = q.tolist()
                    if inverse_input_builder is not None:
                        selected_positions = np.flatnonzero(ids == selected)
                        if len(selected_positions) != 1:
                            raise RuntimeError(f"selected candidate row {selected} is not unique in idx16")
                        selected_distance = float(query.dist16[int(selected_positions[0])])
                        detail.update({"selected_candidate_row": int(selected),
                                       "selected_distance16": selected_distance,
                                       "d_step": float(stats["kappa_T"] * selected_distance)})
                    elif inverse_predictor_override is not None:
                        detail["d_step"] = float(stats["kappa_T"] * np.linalg.norm(
                            q.astype(np.float64) - neighbor_rows[target].astype(np.float64)))
                else:
                    if measure_flow:
                        detail["query"] = data.normalize(
                            raw_state(TRANSPORT, observation).astype(np.float32), stats, "T").tolist()
                    flow_output = flow(ns, seed, decision)[0]
                    if flow_output_parser is None:
                        nz = flow_output
                    else:
                        nz, flow_kbar = flow_output_parser(flow_output, detail)
                    if goal_projection is not None:
                        nz, projection_info = goal_projection.project_normalized(nz, stats)
                    else:
                        projection_info = None
                inverse_input = (np.concatenate((ns, nz)) if inverse_input_builder is None else
                                 inverse_input_builder(ns, nz,
                                                       "planner" if mode == "planner" else "flow",
                                                       detail, flow_kbar))
                raw_action = predict(np.asarray(inverse_input, dtype=np.float32)[None])[0]
                if inverse_input_builder is not None and commands:
                    previous_gripper = np.sign(np.asarray(commands[-1], dtype=np.float64)[[6, 13]])
                    current_gripper = np.sign(np.asarray(raw_action).reshape(5, 14)[0, [6, 13]])
                    detail["previous_decision_gripper_sign_changed_by_arm"] = (
                        previous_gripper != current_gripper).tolist()
                elif inverse_input_builder is not None:
                    detail["previous_decision_gripper_sign_changed_by_arm"] = [None, None]
                if inverse_predictor_override is not None:
                    from v21gf_multihorizon import action_diagnostics
                    detail.update(action_diagnostics(nz, raw_action, inverse_z_ranges, 8, 2))
                    chunk = np.clip(raw_action.reshape(5, 14), -1.0, 1.0)
                elif goal_projection is None:
                    chunk = raw_action.reshape(5, 14)
                else:
                    saturation = np.abs(raw_action.reshape(5, 14)) > 1.0
                    chunk = np.clip(raw_action.reshape(5, 14), -1.0, 1.0)
                    detail.update(projection_info)
                    detail["g_theta_saturation_by_arm"] = [
                        float(np.mean(saturation[:, :7])), float(np.mean(saturation[:, 7:14]))]
                pool.replies[wid].put((req, chunk, detail))
            elif kind == "task_done":
                if collection:
                    observations, actions, body = payload.pop("trajectory")
                    path = directory / f"{payload['seed']}.npz"
                    with path.with_suffix(".tmp").open("wb") as stream:
                        np.savez(stream, observations=observations, executed_actions=actions, body_quaternions=body)
                    path.with_suffix(".tmp").replace(path)
                _jsonl_append(directory / "episodes.jsonl", payload)
                episodes.append(payload)
                print(f"{name} episode {len(episodes)}/50 seed={payload['seed']} success={int(payload['success'])}", flush=True)
            elif kind in ("task_error", "worker_error"):
                raise RuntimeError(payload)
    finally:
        if pool is not None:
            memory = pool.close()
    if sorted(e["seed"] for e in episodes) != seeds:
        raise RuntimeError(f"Invalid episodes in {directory}")
    result = summarize(episodes, mode)
    result["worker_memory"] = memory
    if mode == "planner":
        decisions = [d for episode in episodes for d in episode["decisions"]]
        object_ids = np.asarray([d["objects"] for d in decisions], dtype=np.int64)
        object_distance = np.asarray([d["object_distance"] for d in decisions], dtype=np.float64)
        world_modes = np.asarray([d["world_modes"] for d in decisions], dtype=bool)
        object_mode_fraction = []
        object_mode_selection = []
        for arm_index in range(len(TRANSPORT.arms)):
            object_mask = ~world_modes[:, arm_index]
            object_mode_fraction.append(float(np.mean(object_mask)))
            denom = max(1, int(object_mask.sum()))
            object_mode_selection.append({o.name: float(np.count_nonzero(
                object_mask & (object_ids[:, arm_index] == oi))/denom)
                for oi, o in enumerate(TRANSPORT.objects)})
        result["M3_3"] = {
            "world_mode_fraction_by_arm": np.mean(world_modes, axis=0).tolist(),
            "object_mode_fraction_by_arm": object_mode_fraction,
            "object_mode_selection_fraction_by_arm": object_mode_selection,
            "reference_distance_p50_p90_by_arm": np.percentile(object_distance, [50, 90], axis=0).tolist(),
            "decisions": len(decisions),
        }
        check = []
        for e in sorted(episodes, key=lambda ep: ep["seed"]):
            check.extend((d["query"], d) for d in e["decisions"])
            if len(check) >= 200:
                break
        t2 = {"decisions": min(200, len(check)), "idx16": 0, "mode": 0, "target": 0}
        if check:
            batch = query_candidates(np.asarray([q for q, _ in check[:200]]), table, stats["tau_T"], table.kappa)
            for i, (_, recorded) in enumerate(check[:200]):
                detail = batch.row(i)
                choice, target = planner_decide(detail, table)
                t2["idx16"] += int(table.cand_index[detail.idx16].tolist() != recorded["idx16"])
                t2["mode"] += int(choice != recorded["mode"])
                t2["target"] += int(target != recorded["target"])
        t3 = sum(d["nearest"] <= stats["tau_T"] and d["mode"] == "return"
                 for e in episodes for d in e["decisions"])
        phase = np.sum([e["phase_mismatches"] for e in episodes if e["seed"] < 1005], axis=0)
        result.update(T2=t2, T3=t3, phase_execution_check=phase.tolist(), tau_T=stats["tau_T"])
        if (any(t2[key] for key in ("idx16", "mode", "target")) or t3 or np.any(phase) or t2["decisions"] != 200):
            raise RuntimeError(f"P consistency check failed: {t2}, {t3}, {phase}")
    if measure_flow:
        diagnostic_table = table_for(0)
        query_rows = np.asarray([d["query"] for e in episodes for d in e["decisions"]], dtype=np.float32)
        sizes = []
        for start in range(0, len(query_rows), 4096):
            # Compute the report metric after the graph-free policy finishes.
            sizes.extend(query_candidates(query_rows[start:start+4096], diagnostic_table,
                                          stats["tau_T"], stats["kappa_T"]).E_size.tolist())
        result["E_diagnostic"] = {"empty_fraction": float(np.mean(np.asarray(sizes) == 0)),
                                  "E_p50": float(np.median(sizes))}
    write(directory / "summary.json", result)
    return result


def summarize(episodes, mode):
    lengths = [e["length"] for e in episodes if e["success"]]
    decisions = [d for e in episodes for d in e["decisions"]]
    result = {"episodes": len(episodes), "successes": len(lengths), "success_rate": len(lengths)/len(episodes),
              "success_length_p50": float(np.median(lengths)) if lengths else None,
              "env_steps": sum(e["length"] for e in episodes), "workers": WORKERS, "decisions": len(decisions),
              "D3": {"phase_transitions_p50_p90": np.percentile([e["phase_transitions"] for e in episodes], [50, 90], axis=0).tolist(),
                     "chunk_sign_change_fraction": np.mean([
                         e["chunk_sign_change_fraction"] if "chunk_sign_change_fraction" in e else
                         np.mean([d["sign_change"] for d in e["decisions"]], axis=0)
                         for e in episodes], axis=0).tolist()},
              "progress": {}}
    for success in (True, False):
        subset = [e["progress"] for e in episodes if e["success"] == success]
        result["progress"]["success" if success else "failure"] = {"episodes": len(subset),
            "rates": np.mean(subset, axis=0).tolist() if subset else None}
    if mode == "planner":
        has_E = [d for d in decisions if d["E"]]
        result["D1"] = {"decisions": len(decisions), "fraction_E": len(has_E)/len(decisions),
            "E_p50": float(np.median([d["E"] for d in decisions])),
            "return_fraction": sum(d["mode"] == "return" for d in decisions)/len(decisions),
            "nearest_p50": float(np.median([d["nearest"] for d in decisions])),
            "N16_online_fraction": float(np.mean([d["N16_online_fraction"] for d in decisions])),
            "E_online_fraction": float(np.mean([d["E_online_fraction"] for d in has_E])) if has_E else None,
            "selected_quality_fraction": {g: sum(d["quality"] == g for d in decisions)/len(decisions) for g in data.GROUPS}}
        result["D5"] = {"reference_fraction": [{o.name: sum(d["objects"][a] == j for d in decisions)/len(decisions)
            for j, o in enumerate(TRANSPORT.objects)} for a in range(2)],
            "distance_p50_p90": np.percentile([d["object_distance"] for d in decisions], [50, 90], axis=0).tolist()}
    return result


def collect_atomic(round_id):
    import shutil
    import time
    from v21oc_oracle_continuous_adv import _jsonl_append

    folder = collection_dir(round_id)
    start_seed = 2000 + 50*(round_id-1)
    step = 100000 + 20000*(round_id-1)
    flow = shared_flow().flow_path(round_id-1, step)
    pre = {"seed_list": list(range(start_seed, start_seed+50)), "flow_sha256": sha(flow), "flow_step": step}
    if (folder / "meta_post.json").is_file() and load(folder / "meta_pre.json") == pre:
        return {**load(folder / "summary.json"), "meta_pre": pre, "meta_post": load(folder / "meta_post.json")}
    for attempt in range(1, 4):
        shutil.rmtree(folder, ignore_errors=True)
        write(folder / "meta_pre.json", pre)
        try:
            result = eval_policy(round_id-1, "flow", step, collect_round=round_id)
            post = {"episodes": result["episodes"], "success_count": result["successes"],
                    "env_step_sum": result["env_steps"], "retries": attempt-1}
            write(folder / "meta_post.json", post)
            return {**result, "meta_pre": pre, "meta_post": post}
        except Exception as exc:
            _jsonl_append(OUT / "logs/collection_retries.jsonl",
                          {"round": round_id, "attempt": attempt, "error": repr(exc), "timestamp": time.time()})
            if attempt == 3:
                raise
