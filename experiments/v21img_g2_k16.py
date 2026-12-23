#!/usr/bin/env python3
"""DIRECT v2.1img-g2 labels and teacher evaluation using the v21pm K=16 rule."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "third_party/dqc"),
                str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql")]
OUT = ROOT / "outputs/robomimic/v21img"
FINAL = OUT / "graph_g2/final"
K16 = OUT / "graph_g2/final_k16"
TASK = "sqwo"
SEEDS = tuple(range(1000, 1050))
HORIZON = 400


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _load_context(task: str = TASK):
    import numpy as np
    import v21pm_cs as pm
    from v21gf_candidates import build_candidate_table

    data, _learning, cfg, stats = pm._configure(task)
    source_graph = cfg["source"] / "graph"
    final_graph = FINAL / task / "graph"
    raw = pm.np_load(source_graph / "states.npy")
    normalized = pm.np_load(source_graph / "normalized.npy")
    offsets = np.asarray(pm.np_load(source_graph / "offsets.npy"), dtype=np.int64)
    phi_rows = np.load(final_graph / "phi_rows.npy", mmap_mode="r", allow_pickle=False)
    cost_records = np.load(final_graph / "cost_rows.npy", mmap_mode="r", allow_pickle=False)
    row_cost = np.asarray(cost_records["cost"], dtype=np.float64)
    with np.load(final_graph / "tau_kappa.npz", allow_pickle=False) as saved:
        tau, kappa = float(saved["tau"]), float(saved["kappa"])
    constants = dict(pm._read_json(pm._full_e_constants_path(task)))
    constants["tau"] = tau
    constants["kappa"] = kappa
    episodes = pm._offset_meta(offsets)
    table = build_candidate_table(phi_rows, episodes, row_cost, offline_rows=len(phi_rows))
    table.kappa = kappa
    return {"pm": pm, "data": data, "cfg": cfg, "stats": stats, "constants": constants,
            "raw": raw, "normalized": normalized, "offsets": offsets, "phi_rows": phi_rows,
            "row_cost": row_cost, "table": table, "graph": final_graph}


def _make_teacher_batch_k16(task, states_norm, rows, *, phi_query, stats, constants, table, graph_obs,
                            phases, zhat, mprev, allow_replacement, use_full_E, rng=None,
                            candidate_radius=None, diagnostic_rows=None):
    import numpy as np
    import v21pf_flow as pf
    from v21pm_cs import EPS, K, RHO, SOLVE_K, SOLVE_SIGMA, _cfg, data_goal, np_load
    from v21gf_candidates import query_candidates
    source = _cfg(task)["source"]
    graph = source / "graph"
    offsets = np_load(graph / "offsets.npy")
    if candidate_radius is not None:
        if candidate_radius not in ("short", "full"):
            raise ValueError(f"unknown candidate_radius: {candidate_radius}")
        use_full_E = candidate_radius == "full"
    s = np.asarray(states_norm, dtype=np.float32)
    n = len(s)
    q = np.asarray(phi_query, dtype=np.float32)
    queried = query_candidates(q, table, constants["tau"], constants["kappa"])
    E = np.asarray(queried.in_E, dtype=bool)
    E_size = E.sum(axis=1)
    short = E & (constants["kappa"] * queried.dist16 <= 5.0)
    source_mask = E if use_full_E else short
    selected_count = source_mask.sum(axis=1)
    if allow_replacement and candidate_radius == "full":
        # Full-E uses the nearest N16 candidate when E is empty, as specified.
        eligible = np.ones(n, dtype=np.int16)
    else:
        eligible = E_size if (allow_replacement and not use_full_E) else selected_count
    valid = eligible > 0
    result = {"states": s.astype(np.float32), "zhat": np.asarray(zhat, np.float32),
              "mprev": np.asarray(mprev, np.uint8), "valid": valid,
              "goals": np.zeros((n, 17, 8), dtype=np.float32),
              "weights": np.zeros((n, 17), dtype=np.float32),
              "energy": np.full((n, 17), np.inf, dtype=np.float32),
              "map_slot": np.zeros(n, dtype=bool), "E_size": E_size.astype(np.int16),
              "short_size": short.sum(axis=1).astype(np.int16),
              "nearest_replacement": np.zeros(n, dtype=bool), "solver_fallback": np.zeros(n, dtype=bool),
              "weight_map": np.zeros(n, dtype=np.float32), "rho": np.full(n, RHO, dtype=np.float32),
              "best_motion": np.zeros((n, 8), dtype=np.float32)}
    local = np.flatnonzero(valid)
    if not len(local):
        return result
    candidate_mask = source_mask[local].copy()
    nearest_only = ~candidate_mask.any(axis=1)
    if allow_replacement:
        candidate_mask[nearest_only, 0] = True
    elif nearest_only.any():
        raise RuntimeError("full-E labels have an empty source set")
    result["nearest_replacement"][local] = nearest_only
    positions = queried.idx16[local]
    successor = table.cand_succ_index[positions]
    active_row, active_slot = np.nonzero(candidate_mask)
    active_rows = local[active_row]
    target_rows = successor[active_row, active_slot]
    phase_active = None if phases is None else np.asarray(phases, dtype=bool)[active_rows]
    curr_raw = np.asarray(s[active_rows, :23], dtype=np.float64) * np.asarray(stats["sigma_s"][:23]) + np.asarray(stats["mu_s"][:23])
    target_raw = np.asarray(graph_obs[target_rows, :23], dtype=np.float64)
    raw_z = data_goal(task, curr_raw, target_raw, phase_active)
    z = ((raw_z - np.asarray(stats["mu_z"], np.float64)) / np.asarray(stats["sigma_z"], np.float64)).astype(np.float32)
    zbar = np.zeros((len(local), K, 8), dtype=np.float32)
    zbar[active_row, active_slot] = z
    features = np.asarray(table.cand_onew[positions], dtype=np.float64)
    delta_t = features - q[local, None, :].astype(np.float64)
    delta_t[~candidate_mask] = 0.0
    delta_z = zbar.astype(np.float64) - np.asarray(zhat, np.float64)[local, None, :]
    delta_z[~candidate_mask] = 0.0
    G_T = np.einsum("bpd,bqd->bpq", delta_t, delta_t, optimize=True)
    G_Z = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
    both = ~candidate_mask[:, :, None] & ~candidate_mask[:, None, :]
    G_T[both] = 0.0
    G_Z[both] = 0.0
    lin = 5.0 + np.asarray(table.cand_C_succ[positions], dtype=np.float64)
    lin[~candidate_mask] = 0.0
    pf._enable_pd_x64()
    lam, _objective, _iters, _conv, fallback, _pg = pf.solve_pd(
        G_T, G_Z, lin, np.asarray(mprev, dtype=np.float64)[local], candidate_mask,
        kappa_t=float(constants["kappa"]), kappa_z=float(constants["kappa_z"]),
        rho=RHO, eps=EPS, sigma=SOLVE_SIGMA, K_use=SOLVE_K, batch_size=pf.SOLVE_BATCH)
    lam = np.asarray(lam, dtype=np.float64)
    diag_t = np.maximum(np.diagonal(G_T, axis1=1, axis2=2), 0.0)
    diag_z = np.maximum(np.diagonal(G_Z, axis1=1, axis2=2), 0.0)
    E_node = lin + constants["kappa"] * np.sqrt(diag_t) + \
        np.asarray(mprev, np.float64)[local, None] * constants["kappa_z"] * np.sqrt(diag_z)
    E_node[~candidate_mask] = np.inf
    mix_t = np.maximum(np.einsum("bi,bij,bj->b", lam, G_T, lam, optimize=True), 0.0)
    mix_z = np.maximum(np.einsum("bi,bij,bj->b", lam, G_Z, lam, optimize=True), 0.0)
    E_map_raw = np.einsum("bi,bi->b", lam, lin, optimize=True) + constants["kappa"] * np.sqrt(mix_t) + \
        np.asarray(mprev, np.float64)[local] * constants["kappa_z"] * np.sqrt(mix_z)
    map_slot = np.max(lam, axis=1) < 0.999
    all_energy = np.full((len(local), 17), np.inf, dtype=np.float64)
    all_energy[:, :16] = E_node
    all_energy[map_slot, 16] = E_map_raw[map_slot]
    minimum = np.min(all_energy, axis=1)
    weights = np.exp(-(all_energy - minimum[:, None]))
    weights[~np.isfinite(all_energy)] = 0.0
    weights /= weights.sum(axis=1, keepdims=True)
    mix_goal = np.einsum("bi,bid->bd", lam, zbar.astype(np.float64), optimize=True)
    goals = np.zeros((len(local), 17, 8), dtype=np.float32)
    goals[:, :16] = zbar
    goals[map_slot, 16] = mix_goal[map_slot].astype(np.float32)
    best = np.argmax(weights, axis=1)
    result["goals"][local] = goals
    result["weights"][local] = weights.astype(np.float32)
    result["energy"][local] = all_energy.astype(np.float32)
    result["map_slot"][local] = map_slot
    result["weight_map"][local] = weights[:, 16]
    result["solver_fallback"][local] = fallback
    result["best_motion"][local] = goals[np.arange(len(local)), best]
    if diagnostic_rows is not None:
        diag_rows = np.asarray(diagnostic_rows, dtype=np.int64).reshape(-1)
        if len(diag_rows) != n:
            raise ValueError(f"diagnostic row count {len(diag_rows)} != batch {n}")
        row_demo = np.searchsorted(offsets, diag_rows, side="right") - 1
        successor_demo = np.searchsorted(offsets, successor, side="right") - 1
        local_best = best
        best_candidate = np.minimum(local_best, K - 1)
        batch_ix = np.arange(len(local))
        candidate_C = np.asarray(table.cand_C_succ[positions], dtype=np.float64)
        best_kappa_d = float(constants["kappa"]) * np.asarray(queried.dist16[local, best_candidate], dtype=np.float64)
        best_target_C = candidate_C[batch_ix, best_candidate]
        chosen_demo = successor_demo[batch_ix, best_candidate]
        map_chosen = local_best == K
        if map_chosen.any():
            best_kappa_d[map_chosen] = float(constants["kappa"]) * np.sqrt(mix_t[map_chosen])
            best_target_C[map_chosen] = np.einsum("bi,bi->b", lam[map_chosen], candidate_C[map_chosen])
            dominant = np.argmax(lam[map_chosen], axis=1)
            chosen_demo[map_chosen] = successor_demo[map_chosen, dominant]
        all_cost = np_load(graph / "cost_steps_v.npy")
        self_cost = np.asarray(all_cost[diag_rows[local] + 5], dtype=np.float64)
        result["radius_diagnostics"] = {
            "candidate_count": selected_count.astype(np.int16),
            "valid_rows": local.astype(np.int64),
            "nearest_replacement_rows": nearest_only.astype(bool),
            "map_slot": map_slot.astype(bool),
            "weight_map": weights[:, 16].astype(np.float64),
            "best_kappa_d": best_kappa_d,
            "C_gain": self_cost - best_target_C,
            "other_demo": chosen_demo != row_demo[local],
        }
    return result


def _offline_zhat(context):
    import numpy as np
    pm, stats, raw, offsets = context["pm"], context["stats"], context["raw"], context["offsets"]
    output = np.zeros((len(raw), 8), dtype=np.float32)
    previous = np.zeros(len(raw), dtype=np.uint8)
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo), int(hi)
        current = np.arange(lo + 5, hi, dtype=np.int64)
        if not len(current):
            continue
        raw_z = pm.data_goal(TASK, np.asarray(raw[current - 5], dtype=np.float64),
                             np.asarray(raw[current], dtype=np.float64), None)
        output[current] = ((raw_z - np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])).astype(np.float32)
        previous[current] = 1
    return output, previous


def make_labels() -> dict:
    import numpy as np
    from v21gf_candidates import query_candidates

    started = time.perf_counter()
    context = _load_context()
    out = K16 / TASK / "labels"
    out.mkdir(parents=True, exist_ok=True)
    goals_path, weights_path = out / "goals.npy", out / "weights.npy"
    candidate_path, map_path = out / "candidate_count.npy", out / "map_slot.npy"
    summary_path = out / "summary.json"
    marker_path = out / "labels.done.json"
    inputs = [context["graph"] / "phi_rows.npy", context["graph"] / "cost_rows.npy",
              context["graph"] / "tau_kappa.npz", context["cfg"]["source"] / "graph" / "states.npy",
              context["cfg"]["source"] / "graph" / "normalized.npy",
              context["pm"]._full_e_constants_path(TASK)]
    outputs = [goals_path, weights_path, candidate_path, map_path, summary_path]
    config = {"candidate_rule": "v21pm_cs full-E, all valid rows, nearest 16, current row included",
              "tau": context["constants"]["tau"], "kappa": context["constants"]["kappa"],
              "kappa_z_source": str(context["pm"]._full_e_constants_path(TASK)),
              "zhat": "v21ab teacher_policy data_goal(previous decision observation, current observation); 5 rows",
              "candidate_count": 16, "goal_slots": 65}
    if marker_path.is_file():
        marker = _read_json(marker_path)
        if marker.get("config") != config or marker.get("inputs_sha256") != {str(p): _sha(p) for p in inputs}:
            raise RuntimeError(f"k16 labels done marker input/config mismatch: {marker_path}")
        for path in outputs:
            if not path.is_file() or marker.get("outputs_sha256", {}).get(str(path)) != _sha(path):
                raise RuntimeError(f"k16 labels done marker output mismatch: {path}")
        return marker["summary"]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise RuntimeError(f"refusing to overwrite incomplete k16 label outputs: {existing}")

    n = len(context["raw"])
    zhat, mprev = _offline_zhat(context)
    goals = np.lib.format.open_memmap(goals_path, mode="w+", dtype="float32", shape=(n, 65, 8))
    weights = np.lib.format.open_memmap(weights_path, mode="w+", dtype="float32", shape=(n, 65))
    candidate_count = np.lib.format.open_memmap(candidate_path, mode="w+", dtype="int16", shape=(n,))
    map_slot = np.lib.format.open_memmap(map_path, mode="w+", dtype="bool", shape=(n,))
    movement, other_mass, candidate_sizes, own_in_k16 = [], [], [], []
    rows_trial = np.searchsorted(context["offsets"][1:], np.arange(n), side="right")
    pf = __import__("v21pf_flow")
    pf.SOLVE_BATCH = 1024
    for lo in range(0, n, 512):
        hi = min(n, lo + 512)
        row_ids = np.arange(lo, hi, dtype=np.int64)
        phi = np.asarray(context["phi_rows"][lo:hi], dtype=np.float32)
        result = _make_teacher_batch_k16(TASK, context["normalized"][lo:hi], row_ids,
            phi_query=phi, stats=context["stats"], constants=context["constants"], table=context["table"],
            graph_obs=context["raw"], phases=None, zhat=zhat[lo:hi], mprev=mprev[lo:hi],
            allow_replacement=True, use_full_E=True, candidate_radius="full")
        batch_goals = np.zeros((hi - lo, 65, 8), dtype=np.float32)
        batch_weights = np.zeros((hi - lo, 65), dtype=np.float32)
        batch_goals[:, :16] = result["goals"][:, :16]
        batch_goals[:, 64] = result["goals"][:, 16]
        batch_weights[:, :16] = result["weights"][:, :16]
        batch_weights[:, 64] = result["weights"][:, 16]
        goals[lo:hi] = batch_goals
        weights[lo:hi] = batch_weights
        candidate_count[lo:hi] = result["E_size"]
        map_slot[lo:hi] = result["map_slot"]
        selected = np.where(result["map_slot"], 16, np.argmin(result["energy"][:, :16], axis=1))
        target = result["goals"][np.arange(hi - lo), selected]
        target_raw = target.astype(np.float64) * np.asarray(context["stats"]["sigma_z"], dtype=np.float64) + \
            np.asarray(context["stats"]["mu_z"], dtype=np.float64)
        movement.extend((np.linalg.norm(target_raw[:, :3], axis=1) * 1000.0).tolist())
        query = query_candidates(phi, context["table"], context["constants"]["tau"], context["constants"]["kappa"])
        candidate_rows = context["table"].cand_index[query.idx16]
        candidate_trial = np.searchsorted(context["offsets"][1:], candidate_rows, side="right")
        other = candidate_trial != rows_trial[lo:hi, None]
        effective = np.asarray(query.in_E, dtype=bool).copy()
        empty = ~effective.any(axis=1)
        effective[empty, 0] = True
        other_mass.extend((batch_weights[:, :16] * other * effective).sum(axis=1).tolist())
        candidate_sizes.extend(result["E_size"].astype(np.int64).tolist())
        own_in_k16.extend(((candidate_rows == row_ids[:, None]).any(axis=1)).astype(float).tolist())
        if (lo // 512) % 12 == 0 or hi == n:
            print(f"k16 labels rows={hi}/{n}", flush=True)
    for array in (goals, weights, candidate_count, map_slot):
        array.flush()
    del goals, weights, candidate_count, map_slot
    summary = {"rows": int(n), "tau": context["constants"]["tau"], "kappa": context["constants"]["kappa"],
        "kappa_z": context["constants"]["kappa_z"],
        "candidate_count_p50_p90": [float(x) for x in np.percentile(candidate_sizes, (50, 90))],
        "nearest_replacement_fraction": float(np.mean(np.asarray(candidate_sizes) == 0)),
        "map_slot_fraction": float(np.mean(np.load(map_path, mmap_mode="r", allow_pickle=False))),
        "other_trial_weight_mean": float(np.mean(other_mass)),
        "target_translation_mm_p50_p90": [float(x) for x in np.percentile(movement, (50, 90))],
        "own_row_in_nearest16_fraction": float(np.mean(own_in_k16)),
        "wall_time_s": time.perf_counter() - started}
    _write_json(summary_path, summary)
    marker = {"config": config, "inputs_sha256": {str(p): _sha(p) for p in inputs},
              "outputs_sha256": {str(path): _sha(path) for path in outputs}, "summary": summary}
    _write_json(marker_path, marker)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def _run_eval(kind: str) -> dict:
    import numpy as np
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import v21ab
    import v21rc as rc
    import v21oc_oracle_continuous_adv as oc
    import v21pm_cs as pm
    import v21img_sim as image_sim
    from scipy.spatial.transform import Rotation

    if kind not in ("pose", "phi"):
        raise ValueError(kind)
    started = time.perf_counter()
    out = K16 / TASK / ("eval_pose_teacher" if kind == "pose" else "eval_phi_teacher")
    out.mkdir(parents=True, exist_ok=True)
    episode_path, summary_path = out / "episodes.jsonl", out / "summary.json"
    marker_path = out / "eval.done.json"
    if marker_path.is_file():
        marker = _read_json(marker_path)
        if marker.get("summary", {}).get("seeds") != list(SEEDS):
            raise RuntimeError(f"incomplete teacher eval marker: {marker_path}")
        return marker["summary"]

    existing = {}
    if episode_path.is_file():
        for line in episode_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[int(row["seed"])] = row
        if any(seed not in SEEDS for seed in existing):
            raise RuntimeError(f"unexpected seed in {episode_path}")
    todo = [seed for seed in SEEDS if seed not in existing]
    os.environ["V21RC_TASK"] = TASK
    os.environ["V21GF_CAN_DATA_PATH"] = str(pm._cfg(TASK)["subset"])
    os.environ["V21RC_IMAGE_INPUTS"] = "1"
    # v21rc disables CUDA in the worker; keep the explicit EGL device selection
    # so robosuite does not parse the now-empty CUDA_VISIBLE_DEVICES string.
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    workers = int(os.environ.get("V21IMG_K16_WORKERS", "1"))
    if kind == "pose":
        ctx_pose = v21ab.context(TASK)
        pose_policy = v21ab.teacher_policy(TASK, ctx_pose)
        rpc = None
    else:
        context = _load_context()
        import v21pf_flow as pf
        pf.SOLVE_BATCH = 1
        rpc = image_sim._rpc_start(TASK, "teacher", image_sim.EMB_DEFAULT, image_sim.LEARN_DEFAULT,
                                   grid=2, graph_dir=context["graph"])
        inverse = image_sim._inverse_predictor(TASK)
        decision_previous = {}

    pool = oc.WorkerPool(workers, target=rc._rc_worker_main)
    try:
        for seed in todo:
            pool.tasks.put({"kind": "eval", "eval_id": out.relative_to(OUT).as_posix(), "seed": int(seed),
                "max_frames": HORIZON, "capture_trajectory": True, "raw_observation": True,
                "include_last_action": True, "include_policy_inputs": True,
                "truth_path": str(out / "sim_truth" / f"seed_{seed}.json")})
        remaining = len(todo)
        while remaining:
            message = pool.messages.get(timeout=600.0)
            kind_msg, wid, payload = message[:3]
            if kind_msg == "action_request":
                _, _, req, _eval_id, seed, decision, frame, obs, previous, last_action, images, prop = message
                obs = np.asarray(obs, dtype=np.float64)
                previous = None if previous is None else np.asarray(previous, dtype=np.float64)
                if kind == "pose":
                    action, detail = pose_policy(observation=obs, previous=previous, seed=seed,
                        decision=decision, frame=frame, previous_action=last_action)
                    detail = {**detail, "teacher": "v21ab_pose", "proprio_dim": int(np.asarray(prop).size)}
                    action = np.asarray(action, dtype=np.float32).reshape(5, 7)
                else:
                    state = context["data"].state(obs, previous)
                    state_norm = ((state - np.asarray(context["stats"]["mu_s"])) /
                                  np.asarray(context["stats"]["sigma_s"])).astype(np.float32)
                    image_batch = np.asarray(images, dtype=np.uint8)[None]
                    _phi_header, phi_values = rpc.request(image_batch, op="phi_features")
                    phi = np.asarray(phi_values[0], dtype=np.float32)
                    prior = decision_previous.get(int(seed))
                    if prior is None:
                        zhat, mprev = np.zeros((1, 8), dtype=np.float32), np.zeros(1, dtype=np.uint8)
                    else:
                        zraw = pm.data_goal(TASK, prior[None, :], obs[None, :], None)
                        zhat = ((zraw - np.asarray(context["stats"]["mu_z"])) /
                                np.asarray(context["stats"]["sigma_z"])).astype(np.float32)
                        mprev = np.ones(1, dtype=np.uint8)
                    result = _make_teacher_batch_k16(TASK, state_norm[None], np.zeros(1, dtype=np.int64),
                        phi_query=phi, stats=context["stats"], constants=context["constants"],
                        table=context["table"], graph_obs=context["raw"], phases=None, zhat=zhat,
                        mprev=mprev, allow_replacement=True, use_full_E=True, candidate_radius="full")
                    chosen = 16 if bool(result["map_slot"][0]) else int(np.argmin(result["energy"][0, :16]))
                    zbar = np.asarray(result["goals"][0, chosen], dtype=np.float32)
                    p = obs[:3].astype(np.float64)
                    R = Rotation.from_quat(obs[3:7]).as_matrix()
                    proprio = np.asarray(prop, dtype=np.float32).reshape(1, -1)
                    if proprio.shape[1] != 25:
                        raise ValueError(f"runtime proprio shape {proprio.shape}, expected [1,25]")
                    condition = np.concatenate((state_norm[np.r_[0:9, 23:31]], zbar)).astype(np.float32)[None]
                    action = np.asarray(inverse(condition)[0], dtype=np.float32).reshape(5, 7)
                    decision_previous[int(seed)] = obs.copy()
                    detail = {"teacher": "phi_v21pm_k16", "candidate_count": int(result["E_size"][0]),
                        "map_slot": bool(result["map_slot"][0]), "mprev": int(mprev[0]),
                        "last_action_present": last_action is not None, "p": p.tolist(), "R": R.tolist(),
                        "zbar": zbar.tolist()}
                pool.replies[wid].put((req, "ok", np.asarray(action, dtype=np.float32).reshape(35), detail))
            elif kind_msg == "task_done":
                result = payload
                truth_path = Path(result["truth_path"])
                truth = _read_json(truth_path)
                row = {key: result[key] for key in ("seed", "success", "length", "decision_count", "last_info_success")}
                row["grasp_ever"] = any(bool(item.get("grasp_true")) for item in truth.get("decisions", []))
                row["truth_path"] = str(truth_path)
                row["decisions"] = result.get("decisions", [])
                with episode_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                existing[int(row["seed"])] = row
                remaining -= 1
                print(f"k16/{kind} episode={len(existing)}/50 seed={row['seed']} success={int(row['success'])}", flush=True)
            elif kind_msg in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
        memory = pool.close()
        pool = None
    finally:
        if pool is not None:
            pool.close()
        if kind == "phi":
            rpc.close()
    episodes = [existing[seed] for seed in SEEDS]
    success_lengths = [int(row["length"]) for row in episodes if row["success"]]
    summary = {"teacher": kind, "episodes": len(episodes), "seeds": list(SEEDS),
        "successes": len(success_lengths), "success_rate": len(success_lengths) / len(episodes),
        "success_length_p50": float(np.median(success_lengths)) if success_lengths else None,
        "success_length_p90": float(np.percentile(success_lengths, 90)) if success_lengths else None,
        "grasp_ever_count": int(sum(bool(row.get("grasp_ever")) for row in episodes)),
        "workers": workers, "worker_memory": memory, "wall_time_s": time.perf_counter() - started}
    _write_json(summary_path, summary)
    _write_json(marker_path, {"summary": summary})
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("labels", "eval-pose", "eval-phi"))
    args = parser.parse_args()
    if args.stage == "labels":
        make_labels()
    elif args.stage == "eval-pose":
        _run_eval("pose")
    else:
        _run_eval("phi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
