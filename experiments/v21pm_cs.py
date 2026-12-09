#!/usr/bin/env python3
"""Can/Square adaptation of the v2.1pm P_lambda flow experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "third_party/dqc"),
                str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql")]

TASKS = ("canwo", "canwb", "sqwo", "sqwb")
TASK_CONFIG = {
    "canwo": {
        "source": ROOT / "outputs/robomimic/can_mh/v21gf_can2/wo20",
        "reported_source": ROOT / "outputs/robomimic/can_mh/v21gf_can/wo20",
        "subset": ROOT / "outputs/robomimic/can_mh/v21/data/gsr_subset.hdf5",
        "cost": ROOT / "outputs/robomimic/can_mh/v21b/graph/cost_steps.npy",
        "feature": "can", "task": "can", "phase": "previous_action",
        "horizon": 400,
    },
    "canwb": {
        "source": ROOT / "outputs/robomimic/can_mh/v21gf_can4/wb20",
        "reported_source": ROOT / "outputs/robomimic/can_mh/v21gf_can/wb20",
        "subset": ROOT / "outputs/robomimic/can_mh/v21wb/data/wb_subset.hdf5",
        "cost": ROOT / "outputs/robomimic/can_mh/v21wb/graph/cost_steps.npy",
        "feature": "can", "task": "can", "phase": "hysteresis",
        "horizon": 400,
    },
    "sqwo": {
        "source": ROOT / "outputs/robomimic/square_mh/v21gf_o",
        "reported_source": ROOT / "outputs/robomimic/square_mh/v21gf_o",
        "subset": ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5",
        "cost": ROOT / "outputs/robomimic/square_mh/v21b/graph/cost_steps.npy",
        "feature": "square", "task": "square", "phase": "observation",
        "horizon": 400,
    },
    "sqwb": {
        "source": ROOT / "outputs/robomimic/square_mh/v21gf_wb",
        "reported_source": ROOT / "outputs/robomimic/square_mh/v21gf_wb",
        "subset": ROOT / "outputs/robomimic/square_mh/v21wb/data/wb_subset.hdf5",
        "cost": ROOT / "outputs/robomimic/square_mh/v21wb/graph/cost_steps.npy",
        "feature": "square", "task": "square", "phase": "observation",
        "horizon": 400,
    },
}
BASE = ROOT / "outputs/robomimic/v21pm_cs"
FULL_E_BASE = ROOT / "outputs/robomimic/v21pm_cs/canwo_fullE"
FULL_E_REPORT = ROOT / "docs/reports/v2.1pm_cs_fullE.md"
FULL_CAMPAIGN_REPORT = ROOT / "docs/reports/v2.1pm_cs_full.md"
PROGRESS = ROOT / "docs/reports/v2.1pm_cs_progress.md"
REPORT = ROOT / "docs/reports/v2.1pm_cs.md"
LEGACY_FLOW_STAGE = "CS_canwo_E_previous_flow_s1"
PATH_DIAG_STAGE = "CS_canwo_compare_paths"
LEGACY_CANWO_FLOW = ROOT / "outputs/robomimic/can_mh/v21gf_can/wo20/flow/ema_100000.msgpack"
LEGACY_CANWO_FLOW_SHA = "f10fe428cbefc5ad958010d6bd14e79ffabce7836519676a99a405e56ddd67a8"
NVAR = 3
K = 16
SOLVE_K = 60
SOLVE_SIGMA = 0.1
RHO = 0.01
EPS = 1e-6
FLOW_STEPS = 10
FLOW_TOTAL = 300_000
FLOW_CHECKPOINTS = tuple(range(50_000, 300_001, 50_000))
FLOW_BATCH = 256


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _task_dir(task: str) -> Path:
    return BASE / task


def _full_e_dir(task: str) -> Path:
    return BASE / f"{task}_fullE"


def _full_e_constants_path(task: str) -> Path:
    # Can WO full-E reused the already-created CS constants; its setup was not rerun.
    return _task_dir(task) / "pf_constants.json" if task == "canwo" else _full_e_dir(task) / "pf_constants.json"


def _cfg(task: str):
    if task not in TASK_CONFIG:
        raise ValueError(f"unknown task {task}")
    return TASK_CONFIG[task]


def _configure(task: str):
    import v21gf_data as data
    import v21gf_learning as learning
    cfg = _cfg(task)
    source = cfg["source"]
    graph = source / "graph"
    stats = _read_json(source / "constants.json")
    data.OUT = source
    data.ROWS = len(np_load(graph / "states.npy"))
    data.TASK = cfg["task"]
    learning.data = data
    if cfg["phase"] == "hysteresis":
        phase_file = source / "phase/data_closed.npy"
        phase_array = np_load(phase_file)
        def phase_closed(rows, offsets=None, actions=None):
            ids = np.asarray(rows, dtype=np.int64).reshape(-1)
            return np.asarray(phase_array[ids], dtype=bool)
        data.phase_closed_for_rows = phase_closed
    return data, learning, cfg, stats


def np_load(path: Path):
    import numpy as np
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _phase_rows(task: str, data, rows, offsets, actions):
    import numpy as np
    cfg = _cfg(task)
    ids = np.asarray(rows, dtype=np.int64).reshape(-1)
    if cfg["phase"] == "observation":
        return None
    if cfg["phase"] == "hysteresis":
        return np.asarray(np_load(cfg["source"] / "phase/data_closed.npy")[ids], dtype=bool)
    return data.phase_closed_for_rows(ids, offsets, actions)


def _features(task: str, source: Path, stats, raw_obs):
    import numpy as np
    from v21gf_can2_geometry import raw_new
    if _cfg(task)["feature"] == "can":
        values = raw_new(np.asarray(raw_obs, dtype=np.float64))
        return ((values - np.asarray(stats["mu_new"], dtype=np.float64)) /
                np.asarray(stats["sigma_new"], dtype=np.float64)).astype(np.float32)
    obs_mean = np.asarray(stats["obs_mean"], dtype=np.float64)
    obs_std = np.asarray(stats["obs_std"], dtype=np.float64)
    return ((np.asarray(raw_obs, dtype=np.float64) - obs_mean) / obs_std).astype(np.float32)


def _source_hashes(task: str):
    cfg = _cfg(task)
    source = cfg["source"]
    graph = source / "graph"
    names = [cfg["subset"], cfg["cost"], source / "constants.json", graph / "states.npy",
             graph / "actions.npy", graph / "offsets.npy", graph / "normalized.npy",
             source / "flow/training_state.msgpack", *(source / f"inverse/seed_{i}.msgpack" for i in range(5))]
    if cfg["feature"] == "can":
        names.append(graph / "neighbor_normalized.npy")
    else:
        names.append(source / "normalized23.npy")
    if cfg["phase"] == "hysteresis":
        names.append(source / "phase/data_closed.npy")
    if task == "canwb":
        names.append(source / "candidates/round_0/table.npz")
    missing = [str(p) for p in names if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(json.dumps({"task": task, "missing": missing}, ensure_ascii=False))
    return {str(p): _sha(p) for p in names}


def _offset_meta(offsets):
    import numpy as np
    offsets = np.asarray(offsets, dtype=np.int64)
    lengths = np.diff(offsets)
    demo = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
    frame = np.arange(int(offsets[-1]), dtype=np.int64) - np.repeat(offsets[:-1], lengths)
    return np.column_stack((demo, frame, np.repeat(lengths, lengths)))


def _candidate_table(task, data, stats):
    import numpy as np
    from v21gf_candidates import build_candidate_table, load_candidate_table
    cfg = _cfg(task)
    source = cfg["source"]
    if task == "canwb":
        table = load_candidate_table(source / "candidates/round_0/table.npz")
    else:
        graph = data.graph_dir(0)
        feature_path = graph / "neighbor_normalized.npy" if cfg["feature"] == "can" else source / "normalized23.npy"
        feature = np_load(feature_path)
        offsets = np_load(graph / "offsets.npy")
        cost = np_load(graph / "cost_steps_v.npy")
        table = build_candidate_table(feature, _offset_meta(offsets), cost, offline_rows=len(feature))
    table.kappa = float(stats.get("kappa_new", stats.get("kappa")))
    return table


def _query_feature(task, source, stats, state_norm):
    import numpy as np
    if _cfg(task)["feature"] == "can":
        from v21gf_can2_geometry import raw_new
        raw = np.asarray(state_norm, dtype=np.float64)[:23] * np.asarray(stats["sigma_s"][:23]) + np.asarray(stats["mu_s"][:23])
        value = raw_new(raw)
        return ((value - np.asarray(stats["mu_new"])) / np.asarray(stats["sigma_new"])).astype(np.float32)
    raw = np.asarray(state_norm, dtype=np.float64)[:23] * np.asarray(stats["sigma_s"][:23]) + np.asarray(stats["mu_s"][:23])
    return ((raw - np.asarray(stats["obs_mean"])) / np.asarray(stats["obs_std"])).astype(np.float32)


def _perturbed_state(task, states_norm, stats, rng, scale):
    import numpy as np
    x = np.asarray(states_norm, dtype=np.float32).copy()
    if _cfg(task)["feature"] == "can":
        x[:, :23] += rng.normal(0.0, scale, size=x[:, :23].shape).astype(np.float32)
    else:
        raw = x[:, :23].astype(np.float64) * np.asarray(stats["sigma_s"][:23]) + np.asarray(stats["mu_s"][:23])
        o = (raw - np.asarray(stats["obs_mean"])) / np.asarray(stats["obs_std"])
        o += rng.normal(0.0, scale, size=o.shape)
        raw = o * np.asarray(stats["obs_std"]) + np.asarray(stats["obs_mean"])
        x[:, :23] = ((raw - np.asarray(stats["mu_s"][:23])) /
                     np.asarray(stats["sigma_s"][:23])).astype(np.float32)
    return x


def _calibrate_perturb_scale(task, data, stats, table, graph_obs, offsets, actions, kappa):
    import numpy as np
    from v21gf_candidates import query_candidates
    pair_rows = data.pair_rows(offsets)
    sample_rows = np.random.default_rng(0).choice(len(graph_obs), size=min(10_000, len(graph_obs)), replace=False)
    noise = np.random.default_rng(1).normal(size=(len(sample_rows), 23))
    base_s = np.asarray(np_load(data.graph_dir(0) / "normalized.npy")[sample_rows], dtype=np.float32)
    start = float(stats.get("perturb_scale", stats.get("sigma_p")))
    scale = start
    history = []
    # The v2.1gf task-specific perturbation is defined in Can sbar or Square observation space.
    base_feature = _features(task, _cfg(task)["source"], stats, np.asarray(graph_obs[sample_rows, :23]))
    for _ in range(6):
        if _cfg(task)["feature"] == "can":
            varied = base_s.copy()
            varied[:, :23] += (noise * scale).astype(np.float32)
            raw = varied[:, :23].astype(np.float64) * np.asarray(stats["sigma_s"][:23]) + np.asarray(stats["mu_s"][:23])
            from v21gf_can2_geometry import raw_new
            feat = (raw_new(raw) - np.asarray(stats["mu_new"])) / np.asarray(stats["sigma_new"])
        else:
            feat = base_feature.astype(np.float64) + noise * scale
        displacement = np.linalg.norm(np.asarray(feat, dtype=np.float64) - base_feature.astype(np.float64), axis=1)
        value = float(np.median(float(kappa) * displacement))
        history.append({"scale": scale, "median_kappa_feature_distance": value})
        if abs(value - 5.0) <= 0.1:
            break
        if value <= 0:
            break
        scale *= 5.0 / value
    return float(scale), history


def setup(task, *, output_dir=None):
    import numpy as np
    import v21gf_data as data
    import v21pf_flow as pf
    data, _learning, cfg, stats = _configure(task)
    hashes = _source_hashes(task)
    graph = data.graph_dir(0)
    states = np_load(graph / "states.npy")
    raw = states[:, :23]
    offsets, actions = np_load(graph / "offsets.npy"), np_load(graph / "actions.npy")
    cost = np_load(graph / "cost_steps_v.npy")
    if len(states) != len(cost) or int(offsets[-1]) != len(states):
        raise RuntimeError(f"state/cost/offset rows: {len(states)}/{len(cost)}/{offsets[-1]}")
    table = _candidate_table(task, data, stats)
    tau = float(stats.get("tau_new", stats.get("tau_s")))
    kappa = float(stats.get("kappa_new", stats.get("kappa")))
    # Fit the same v2.1pm κ_z from all in-demo five-step transitions.
    pair = data.pair_rows(offsets)
    phase = _phase_rows(task, data, pair, offsets, actions)
    pair_z = data.goal(raw[pair], raw[pair + 5], phase_closed=phase)
    z0 = data.goal(raw[pair], raw[pair], phase_closed=phase)
    delta = (np.asarray(pair_z, np.float64) - np.asarray(z0, np.float64)) / np.asarray(stats["sigma_z"], np.float64)
    norms = np.linalg.norm(delta, axis=1)
    finite = np.isfinite(norms) & (norms > 0)
    kappa_z = float(np.median(5.0 / norms[finite]))
    graph_obs = raw
    perturb_scale, perturb_history = _calibrate_perturb_scale(task, data, stats, table, graph_obs,
                                                               offsets, actions, kappa)
    constants = {"task": task, "tau": tau, "kappa": kappa, "kappa_z": kappa_z,
                 "rho": RHO, "epsilon": EPS, "K": SOLVE_K, "centering_sigma": SOLVE_SIGMA,
                 "perturb_scale": perturb_scale, "perturb_calibration": perturb_history,
                 "perturb_target_step": 5.0, "perturb_sample_rows": int(len(sample_rows := np.random.default_rng(0).choice(len(raw), size=min(10_000,len(raw)), replace=False))),
                 "source_hashes": hashes, "source": str(cfg["source"]),
                 "reported_source": str(cfg["reported_source"]), "candidate_rows": len(table),
                 "data_rows": len(states), "demo_count": len(offsets)-1,
                 "phase_rule": cfg["phase"], "horizon": cfg["horizon"]}
    out = Path(output_dir) if output_dir is not None else _task_dir(task)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "pf_constants.json", constants)
    summary = {"task": task, "source_hashes": hashes, "constants": constants,
               "row_count": len(states), "finite_cost_rows": int(np.isfinite(cost).sum()),
               "candidate_rows": len(table), "completed": True}
    _write_json(out / "setup.json", summary)
    return summary


def _make_teacher_batch(task, states_norm, rows, *, stats, constants, table, graph_obs,
                        phases, zhat, mprev, allow_replacement, use_full_E, rng=None,
                        candidate_radius=None, diagnostic_rows=None):
    import numpy as np
    import v21pf_flow as pf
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
    q = np.stack([_query_feature(task, source, stats, row) for row in s]).astype(np.float32)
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


def data_goal(task, current, target, phase):
    import v21gf_data as data
    data.TASK = _cfg(task)["task"]
    return data.goal(current, target, phase_closed=phase)


def labels(task, candidate_radius="short", *, output_dir=None, constants_path=None,
           compare_short=False, include_full_diagnostics=False):
    import numpy as np
    import v21gf_data as data
    data, _learning, cfg, stats = _configure(task)
    constants = _read_json(constants_path or (_task_dir(task) / "pf_constants.json"))
    graph = data.graph_dir(0)
    raw = np_load(graph / "states.npy")
    normalized = np_load(graph / "normalized.npy")
    offsets, actions = np_load(graph / "offsets.npy"), np_load(graph / "actions.npy")
    phases_all = _phase_rows(task, data, np.arange(len(raw)), offsets, actions)
    table = _candidate_table(task, data, stats)
    n = len(raw)
    pair_rows = data.pair_rows(offsets)
    has_prev = pair_rows - 5 >= offsets[np.searchsorted(offsets, pair_rows, side="right") - 1]
    previous_rows = np.maximum(pair_rows - 5, 0)
    prior_phase = None if phases_all is None else phases_all[previous_rows]
    current_raw = np.asarray(raw[pair_rows, :23], dtype=np.float64)
    previous_raw = np.asarray(raw[previous_rows, :23], dtype=np.float64)
    zhat_raw = data_goal(task, previous_raw, current_raw, prior_phase)
    zhat = ((zhat_raw - np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])).astype(np.float32)
    zhat[~has_prev] = 0.0
    m = has_prev.astype(np.uint8)
    row_to_pair = np.full(n, -1, dtype=np.int64)
    row_to_pair[pair_rows] = np.arange(len(pair_rows))
    out = Path(output_dir) if output_dir is not None else _task_dir(task) / "labels"
    out.mkdir(parents=True, exist_ok=True)
    shape = (NVAR * n,)
    arrays = {
        "states": np.lib.format.open_memmap(out / "states.npy", mode="w+", dtype="float32", shape=(3*n, 37)),
        "zhat": np.lib.format.open_memmap(out / "zhat.npy", mode="w+", dtype="float32", shape=(3*n, 8)),
        "mprev": np.lib.format.open_memmap(out / "mprev.npy", mode="w+", dtype="uint8", shape=shape),
        "valid": np.lib.format.open_memmap(out / "valid.npy", mode="w+", dtype="bool", shape=shape),
        "goals": np.lib.format.open_memmap(out / "goals.npy", mode="w+", dtype="float32", shape=(3*n, 17, 8)),
        "weights": np.lib.format.open_memmap(out / "weights.npy", mode="w+", dtype="float32", shape=(3*n, 17)),
        "energy": np.lib.format.open_memmap(out / "energy.npy", mode="w+", dtype="float32", shape=(3*n, 17)),
        "source_ids": np.lib.format.open_memmap(out / "source_ids.npy", mode="w+", dtype="int32", shape=(3*n, 2)),
    }
    for arr in arrays.values():
        arr[...] = 0
    arrays["energy"][...] = np.inf
    rng1, rng2 = np.random.default_rng(0), np.random.default_rng(0)
    rng2.normal(0.0, constants["perturb_scale"], size=(n, 23))
    metrics = []
    radius_stats = {"short": {k: [] for k in ("candidate_count", "valid_rows", "nearest_replacement_rows", "map_slot",
        "weight_map", "best_kappa_d", "C_gain", "other_demo")},
        "full": {k: [] for k in ("candidate_count", "valid_rows", "nearest_replacement_rows", "map_slot",
        "weight_map", "best_kappa_d", "C_gain", "other_demo")}}
    for variant in range(3):
        started = time.perf_counter()
        rng = None if variant == 0 else (rng1 if variant == 1 else rng2)
        total = {"valid": 0, "E_empty": 0, "E_s_empty": 0, "nearest_replacement": 0,
                 "map_count": 0, "map_weight": [], "seconds": 0.0}
        for lo in range(0, len(pair_rows), 1024):
            hi = min(lo + 1024, len(pair_rows))
            ids = pair_rows[lo:hi]
            x = np.asarray(normalized[ids], dtype=np.float32).copy()
            if rng is not None:
                x = _perturbed_state(task, x, stats, rng, constants["perturb_scale"])
            pair_index = np.arange(lo, hi)
            zhat_batch, m_batch = zhat[lo:hi], m[lo:hi]
            phase_batch = None if phases_all is None else phases_all[ids]
            need_radius_diag = variant == 0 and (compare_short or include_full_diagnostics)
            teacher = _make_teacher_batch(task, x, ids, stats=stats, constants=constants,
                table=table, graph_obs=raw, phases=phase_batch, zhat=zhat_batch, mprev=m_batch,
                allow_replacement=True, use_full_E=(candidate_radius == "full"),
                candidate_radius=candidate_radius,
                diagnostic_rows=ids if need_radius_diag else None)
            if compare_short and variant == 0:
                short_teacher = _make_teacher_batch(task, x, ids, stats=stats, constants=constants,
                    table=table, graph_obs=raw, phases=phase_batch, zhat=zhat_batch, mprev=m_batch,
                    allow_replacement=True, use_full_E=False, candidate_radius="short", diagnostic_rows=ids)
                for name, source_teacher in (("short", short_teacher), ("full", teacher)):
                    diag = source_teacher["radius_diagnostics"]
                    for key, value in diag.items():
                        radius_stats[name][key].append(np.asarray(value))
            elif include_full_diagnostics and variant == 0:
                diag = teacher["radius_diagnostics"]
                for key, value in diag.items():
                    radius_stats["full"][key].append(np.asarray(value))
            target_index = variant*n + ids
            arrays["states"][target_index] = x
            arrays["zhat"][target_index] = zhat_batch
            arrays["mprev"][target_index] = m_batch
            arrays["valid"][target_index] = teacher["valid"]
            arrays["goals"][target_index] = teacher["goals"]
            arrays["weights"][target_index] = teacher["weights"]
            arrays["energy"][target_index] = teacher["energy"]
            arrays["source_ids"][target_index, 0] = ids
            arrays["source_ids"][target_index, 1] = variant
            total["valid"] += int(teacher["valid"].sum())
            total["E_empty"] += int(np.count_nonzero(teacher["E_size"] == 0))
            total["E_s_empty"] += int(np.count_nonzero((teacher["E_size"] > 0) & (teacher["short_size"] == 0)))
            total["nearest_replacement"] += int(teacher["nearest_replacement"].sum())
            valid_map = teacher["valid"]
            total["map_count"] += int(np.count_nonzero(teacher["map_slot"] & teacher["valid"]))
            if valid_map.any():
                total["map_weight"].extend(teacher["weight_map"][valid_map].tolist())
            print(f"CS_{task}_labels variant={variant} rows={hi}/{len(pair_rows)}", flush=True)
        total["seconds"] = time.perf_counter() - started
        total["rows"] = int(len(pair_rows))
        total["valid_fraction"] = total["valid"] / max(1, len(pair_rows))
        total["E_empty_fraction"] = total["E_empty"] / max(1, len(pair_rows))
        total["E_s_empty_fraction"] = total["E_s_empty"] / max(1, len(pair_rows))
        total["nearest_replacement_fraction"] = total["nearest_replacement"] / max(1, len(pair_rows))
        total["MAP_slot_fraction"] = total["map_count"] / max(1, total["valid"])
        total["w_MAP_p50"] = float(np.percentile(total["map_weight"], 50)) if total["map_weight"] else None
        del total["map_weight"]
        metrics.append(total)
    for arr in arrays.values():
        arr.flush()
    summary = {"task": task, "rows_per_variant": len(pair_rows), "variants": metrics,
               "valid_total": int(np.count_nonzero(arrays["valid"])), "arrays": {k: str(out/f"{k}.npy") for k in arrays},
               "completed": True}
    if compare_short or include_full_diagnostics:
        def radius_summary(values):
            import numpy as np
            joined = {key: np.concatenate(parts) if parts else np.zeros((0,)) for key, parts in values.items()}
            finite_gain = joined["C_gain"][np.isfinite(joined["C_gain"])]
            if not len(finite_gain):
                gain_p50 = gain_p90 = None
            else:
                gain_p50 = float(np.percentile(finite_gain, 50))
                gain_p90 = float(np.percentile(finite_gain, 90))
            candidate_rows = joined["candidate_count"]
            valid_count = len(joined["valid_rows"])
            valid_fraction = (float(metrics[0]["valid_fraction"]) if values is radius_stats["full"] else
                float(_read_json(BASE / task / "labels/summary.json")["variants"][0]["valid_fraction"]))
            return {"rows": int(len(joined["candidate_count"])),
                "valid_fraction": valid_fraction,
                "valid_rows": valid_count,
                "nearest_replacement_fraction": float(np.mean(joined["nearest_replacement_rows"])),
                "candidate_count_p50": float(np.percentile(candidate_rows, 50)),
                "MAP_slot_fraction": float(np.mean(joined["map_slot"])),
                "w_MAP_p50": float(np.percentile(joined["weight_map"], 50)),
                "max_weight_goal_kappa_d_p50_p90": [float(np.percentile(joined["best_kappa_d"], 50)),
                    float(np.percentile(joined["best_kappa_d"], 90))],
                "C_gain_p50_p90": [gain_p50, gain_p90],
                "C_gain_positive_fraction": float(np.mean(finite_gain > 0)),
                "max_weight_goal_other_demo_fraction": float(np.mean(joined["other_demo"]))}
        if compare_short:
            summary["radius_comparison"] = {name: radius_summary(values) for name, values in radius_stats.items()}
        if include_full_diagnostics:
            summary["candidate_radius_diagnostics"] = radius_summary(radius_stats["full"])
    _write_json(out / "summary.json", summary)
    return summary


def _flow_model(condition_dim: int = 46):
    import jax
    import jax.numpy as jnp
    from utils.networks import ActorAdaLNZeroVectorField
    model = ActorAdaLNZeroVectorField(hidden_dim=512, action_dim=8)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, condition_dim), jnp.float32),
                          actions=jnp.zeros((1, 8), jnp.float32),
                          times=jnp.zeros((1, 1), jnp.float32))["params"]
    return model, template


def _save_tree(path, tree):
    import flax.serialization as serial
    import jax
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(serial.to_bytes(jax.device_get(tree)))
    tmp.replace(path)
    return _sha(path)


def _fit_flow(task, round_id=0, *, output_dir=None):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr
    task_out = Path(output_dir) if output_dir is not None else _task_dir(task)
    labels_dir = task_out / ("labels" if round_id == 0 else f"online/round_{round_id}/labels")
    arrays = {key: np_load(labels_dir / f"{key}.npy") for key in ("states", "zhat", "mprev", "goals", "weights", "valid")}
    valid_rows = np.flatnonzero(arrays["valid"])
    if not len(valid_rows):
        raise RuntimeError(f"no valid training rows: {labels_dir}")
    output = task_out / ("flow" if round_id == 0 else f"online/round_{round_id}/flow")
    output.mkdir(parents=True, exist_ok=True)
    model, params = _flow_model()
    optimizer = optax.scale_by_adam()
    ema, opt_state, key = params, optimizer.init(params), jax.random.PRNGKey(0)
    previous_count = 0
    if round_id:
        previous_count = 300_000 + 20_000 * (round_id - 1)
        prior = task_out / ("flow/training_state.msgpack" if round_id == 1 else
                            f"online/round_{round_id-1}/flow/training_state.msgpack")
        import flax.serialization as serial
        params, ema, opt_state, key = serial.from_bytes((params, ema, opt_state, key), prior.read_bytes())
    total_steps = 300_000 if round_id == 0 else 20_000
    @jax.jit
    def update(params, ema, opt_state, key, step, cond, goal):
        key, kt, ke = jax.random.split(key, 3)
        t = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal.shape)
        mixed = (1.0 - t) * noise + t * goal
        def objective(p):
            pred = model.apply({"params": p}, cond, actions=mixed, times=t)
            return jnp.mean((pred - (goal - noise)) ** 2)
        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(step, total_steps=FLOW_TOTAL) if round_id == 0 else \
            actor_warmup_cosine_lr(step, peak_lr=3e-5, warmup_steps=500, total_steps=20_000)
        params = optax.apply_updates(params, jax.tree.map(lambda v: -lr*v, updates))
        decay = DQCAgent.ema_decay(step + previous_count)
        ema = jax.tree.map(lambda old, new: decay*old + (1.0-decay)*new, ema, params)
        return params, ema, opt_state, key, loss
    rng = np.random.default_rng(0 if round_id == 0 else round_id)
    history, checkpoint_hashes = [], {}
    for step in range(total_steps):
        selected = rng.choice(valid_rows, size=FLOW_BATCH, replace=True)
        cdf = np.cumsum(np.asarray(arrays["weights"][selected], dtype=np.float64), axis=1)
        draws = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slot = np.count_nonzero(cdf <= draws, axis=1)
        goals = np.asarray(arrays["goals"][selected, slot], dtype=np.float32)
        cond = np.concatenate((np.asarray(arrays["states"][selected], np.float32),
            np.asarray(arrays["mprev"][selected, None] * arrays["zhat"][selected], np.float32),
            np.asarray(arrays["mprev"][selected, None], np.float32)), axis=1)
        params, ema, opt_state, key, loss = update(params, ema, opt_state, key, np.int32(step),
            jnp.asarray(cond), jnp.asarray(goals))
        done = step + 1
        if done % 10_000 == 0:
            value = float(loss)
            history.append({"step": done + previous_count, "mse": value})
            print(f"CS_{task}_flow step={done}/{total_steps} mse={value:.8g}", flush=True)
        if round_id == 0 and done in FLOW_CHECKPOINTS:
            checkpoint_hashes[str(done)] = _save_tree(output / f"ema_{done}.msgpack", ema)
        if round_id and done == total_steps:
            checkpoint_hashes[str(done + previous_count)] = _save_tree(output / f"ema_{done+previous_count}.msgpack", ema)
    state_sha = _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    summary = {"task": task, "round": round_id, "steps": total_steps, "global_step": previous_count + total_steps,
        "training_rows": int(len(valid_rows)), "mse_every_10000": history, "checkpoints": checkpoint_hashes,
        "training_state_sha256": state_sha, "devices": [str(d) for d in jax.devices()], "completed": True}
    _write_json(output / "summary.json", summary)
    return summary


def _flow_predictor(flow_dir: Path, step: int, condition_dim: int = 46):
    import numpy as np
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    model, template = _flow_model(condition_dim)
    params = serial.from_bytes(template, (flow_dir / f"ema_{step}.msgpack").read_bytes())
    @jax.jit
    def sample(condition, key):
        key = jax.random.split(key, 1)[0]
        z0 = jax.random.normal(key, (8,), dtype=jnp.float32)
        def body(i, z):
            t = jnp.full((1, 1), i / FLOW_STEPS, jnp.float32)
            v = model.apply({"params": params}, condition[None, :], actions=z[None, :], times=t)[0]
            return z + v / FLOW_STEPS
        return jax.lax.fori_loop(0, FLOW_STEPS, body, z0)
    def predict(condition, seed, decision):
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
        return np.asarray(sample(jnp.asarray(condition, jnp.float32), key), np.float32)[None, :]
    return predict


def _runtime_neighborhood(task, data, stats, constants, table):
    import numpy as np
    from v21gf_candidates import query_candidates
    cfg = _cfg(task)
    source, graph = cfg["source"], data.graph_dir(0)
    raw = np_load(graph / "states.npy")
    norm = np_load(graph / "normalized.npy")
    cost = np_load(graph / "cost_steps_v.npy")
    offsets = np_load(graph / "offsets.npy")
    class Neighborhood:
        def __init__(self, round_id):
            self.raw, self.norm, self.cost, self.offsets = raw, norm, cost, offsets
            self.stats = {k: np.asarray(v) if isinstance(v, list) else v for k, v in stats.items()}
            self.table = table
            self.new_norm = np_load(graph / "neighbor_normalized.npy") if cfg["feature"] == "can" else np_load(source / "normalized23.npy")
        def query_feature(self, observation):
            if cfg["feature"] == "can":
                from v21gf_can2_geometry import raw_new
                value = raw_new(np.asarray(observation, np.float64)[:23])
                return ((value - np.asarray(stats["mu_new"])) / np.asarray(stats["sigma_new"])).astype(np.float32)
            value = (np.asarray(observation, np.float64)[:23] - np.asarray(stats["obs_mean"])) / np.asarray(stats["obs_std"])
            return value.astype(np.float32)
        def candidates(self, observation):
            return query_candidates(self.query_feature(observation), table,
                                    constants["tau"], constants["kappa"]).row(0)
        def normalized_goals(self, state_rows, target_rows, phase_closed=None):
            return (data.goal(state_rows, raw[np.asarray(target_rows, dtype=np.int64)], phase_closed=phase_closed)
                    - np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])
    return Neighborhood


def _online_choose(task, previous_cache, phase_cache, flow_predictor, inverse, stats, constants, table,
                   flow_state_only: bool = False):
    import numpy as np
    import v21gf_data as data
    from v21gf_phase import phase_sequence
    cfg = _cfg(task)
    source = cfg["source"]
    def choose(neighborhood, _inverse, _flow, mode, observation, previous, stats_arg,
               seed, decision, frame, previous_action=None, **kwargs):
        seed = int(seed)
        if cfg["phase"] == "hysteresis":
            tracker = phase_cache.get(seed)
            if frame == 0 or tracker is None:
                tracker = {"commands": [], "pending": None}
            if tracker["pending"] is not None:
                tracker["commands"].extend(float(v) for v in tracker["pending"])
                tracker["pending"] = None
            phase_closed = bool(phase_sequence(np.asarray(tracker["commands"] + [0.0], np.float64))[-1])
        elif cfg["phase"] == "previous_action":
            phase_closed = bool(previous_action is not None and float(previous_action[6]) > 0.0)
            tracker = None
        else:
            phase_closed, tracker = None, None
        state_raw = data.state(observation, previous)
        state_norm = ((state_raw - np.asarray(stats["mu_s"])) / np.asarray(stats["sigma_s"])).astype(np.float32)
        prev = previous_cache.get(seed)
        m = int(prev is not None)
        if m:
            prior_obs, prior_phase = prev
            phase_arg = None if cfg["phase"] == "observation" else np.asarray([prior_phase], dtype=bool)
            raw_z = data.goal(prior_obs[None, :], np.asarray(observation, dtype=np.float64)[None, :], phase_closed=phase_arg)[0]
            zhat = ((raw_z - np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])).astype(np.float32)
        else:
            zhat = np.zeros(8, dtype=np.float32)
        cond = np.concatenate((state_norm, m * zhat, np.asarray([m], np.float32))).astype(np.float32)
        flow_cond = state_norm if flow_state_only else cond
        zbar = flow_predictor(flow_cond, seed, int(decision))[0]
        action = np.asarray(inverse(np.r_[state_norm, zbar][None, :])[0], dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        if tracker is not None:
            tracker["pending"] = action.reshape(5, 7)[:, 6].astype(np.float64).copy()
            phase_cache[seed] = tracker
        previous_cache[seed] = (np.asarray(observation, dtype=np.float64).copy(), phase_closed)
        result = neighborhood.candidates(observation)
        detail = {"frame": int(frame), "decision": int(decision), "phase_closed": phase_closed,
                  "m": m, "coherence": float(np.linalg.norm(zbar - zhat)) if m else None,
                  "eligible": int(result.E_size), "E_size": int(result.E_size),
                  "nearest_dist": float(result.nearest_dist), "zbar": zbar.astype(float).tolist()}
        return action, detail
    return choose


def _eval_dispatch(task, step, seed_name, collect_round=None, *, flow_override=None,
                   flow_condition_dim=46, flow_state_only=False, output_root=None,
                   constants_path=None):
    import numpy as np
    import v21gf_data as data
    import v21gf_learning as learning
    import v21oc_oracle_continuous_adv as oc
    data, learning, cfg, stats = _configure(task)
    constants = _read_json(constants_path or (_task_dir(task) / "pf_constants.json"))
    table = _candidate_table(task, data, stats)
    data.Neighborhood = _runtime_neighborhood(task, data, stats, constants, table)
    neighborhood = data.Neighborhood(0)
    prev_cache, phase_cache = {}, {}
    if collect_round == 1:
        flow_dir = _task_dir(task) / "flow"
        flow_step = 300_000
    elif collect_round == 2:
        flow_dir = _task_dir(task) / "online/round_1/flow"
        flow_step = 320_000
    else:
        flow_dir = _task_dir(task) / "flow"
        flow_step = int(step)
    if flow_override is not None:
        flow_dir, flow_step = flow_override
    flow = _flow_predictor(flow_dir, flow_step, condition_dim=flow_condition_dim)
    inverse = learning.inverse_predictor(0, clip=True)
    choose = _online_choose(task, prev_cache, phase_cache, flow, inverse, stats, constants, table,
                            flow_state_only=flow_state_only)
    workers = 10
    os.environ["V21GF_CAN_DATA_PATH"] = str(cfg["subset"])
    os.environ["V21GF_CAN_DATASET"] = "wo20" if task == "canwo" else "wb20"
    out = Path(seed_name)
    is_collect = collect_round is not None
    out.mkdir(parents=True,exist_ok=True)
    episodes_path=out/"episodes.jsonl"
    episodes=oc._jsonl_read(episodes_path)
    seed_start=(2000+50*(collect_round-1)) if is_collect else (0 if str(seed_name).endswith("_s0") else 1000)
    seed_ids=tuple(range(seed_start,seed_start+50))
    if any(int(ep.get("seed",-1)) not in seed_ids for ep in episodes):
        raise RuntimeError(f"unexpected seed in {episodes_path}")
    done={int(ep["seed"]) for ep in episodes}
    relative_root = Path(output_root) if output_root is not None else _task_dir(task)
    tasks=[{"kind":"eval","eval_id":out.relative_to(relative_root).as_posix(),"seed":seed,
            "max_frames":400,"capture_trajectory":True,"raw_observation":True,
            "include_last_action":cfg["task"]=="can"} for seed in seed_ids if seed not in done]
    pool=oc.WorkerPool(workers) if tasks else None
    started=time.perf_counter();worker_memory=[]
    try:
        for one in tasks: pool.tasks.put(one)
        pending=len(tasks)
        while pending:
            message=pool.messages.get(timeout=180.0)
            kind,wid,payload=message[:3]
            if kind=="action_request":
                _,_,request,_eval_id,seed,decision,frame,obs,previous=message[:9]
                previous_action=message[9] if len(message)>9 else None
                try:
                    action,detail=choose(neighborhood,inverse,flow,"1",obs,previous,stats,seed,decision,frame,
                                         previous_action=previous_action)
                    pool.replies[wid].put((request,"ok",action,detail))
                except Exception as exc:
                    pool.replies[wid].put((request,"error",str(exc)))
                    raise
            elif kind=="task_done":
                result=payload
                if is_collect:
                    trajectory_dir=out/"trajectories";trajectory_dir.mkdir(exist_ok=True)
                    target=trajectory_dir/f"{int(result['seed'])}.npz";temporary=target.with_suffix(".tmp")
                    with temporary.open("wb") as handle:
                        np.savez(handle,observations=result["observations"],executed_actions=result["executed_actions"],
                                 length=result["length"],success=result["success"],
                                 success_frame=result["length"] if result["success"] else -1)
                    temporary.replace(target)
                row={key:result[key] for key in ("seed","success","length","decision_count","decisions")}
                row["success_frame"]=row["length"] if row["success"] else None
                oc._jsonl_append(episodes_path,row);episodes.append(row);pending-=1
                print(f"{out.name} episode={len(episodes)}/50 seed={row['seed']} success={int(row['success'])}",flush=True)
            elif kind in ("worker_error","task_error"):
                raise RuntimeError(json.dumps(payload,ensure_ascii=False))
    finally:
        if pool is not None:worker_memory=pool.close()
    episodes=sorted(episodes,key=lambda x:int(x["seed"]))
    if len(episodes)!=50 or [int(e["seed"]) for e in episodes]!=list(seed_ids):
        raise RuntimeError(f"episode/seed verification failed at {out}: {len(episodes)}")
    lengths=[int(e["length"]) for e in episodes if e["success"]]
    decisions=[d for e in episodes for d in e.get("decisions",[])]
    wall_seconds=time.perf_counter()-started
    result={"episodes":len(episodes),"new_episodes":len(tasks),"successes":len(lengths),
        "success_rate":len(lengths)/len(episodes),"success_length_p50":float(np.median(lengths)) if lengths else None,
        "env_steps":sum(int(e["length"]) for e in episodes),"decisions":len(decisions),
        "empty":sum(int(d.get("eligible",0))==0 for d in decisions),
        "empty_rate":sum(int(d.get("eligible",0))==0 for d in decisions)/max(1,len(decisions)),
        "eligible_p50":float(np.median([d.get("eligible",0) for d in decisions])) if decisions else None,
        "coherence_p50":float(np.median([d["coherence"] for d in decisions if d.get("coherence") is not None])) if any(d.get("coherence") is not None for d in decisions) else None,
        "gripper_sign_change_fraction":float(np.mean([bool(d.get("chunk_gripper_sign_changed",False)) for d in decisions])) if decisions else None,
        "workers":workers,"worker_memory":worker_memory,"checkpoint":flow_step,
        "flow_sha256":_sha(flow_dir/f"ema_{flow_step}.msgpack"),
        "inverse_sha256":[_sha(cfg["source"]/f"inverse/seed_{i}.msgpack") for i in range(5)],
        "wall_time_seconds":wall_seconds,"episodes_per_second":len(tasks)/wall_seconds if wall_seconds else None,
        "seed_ids":list(seed_ids),"completed":True}
    _write_json(out/"summary.json",result)
    return result


def collect(task, round_id):
    out = _task_dir(task) / f"online/round_{round_id}/collection"
    result = _eval_dispatch(task, 300_000 + (round_id-1)*20_000, out, collect_round=round_id)
    return result


def _collect_full_e(stage):
    import re
    match = re.fullmatch(r"CSF_(canwo|canwb|sqwo|sqwb)_collect_([12])", stage)
    if match is None:
        raise ValueError(f"invalid full-E collection stage: {stage}")
    task, round_text = match.group(1), match.group(2)
    round_id = int(round_text)
    out = _full_e_dir(task) / f"online/round_{round_id}/collection"
    if round_id == 1:
        flow_override = (_full_e_dir(task) / "flow", 300_000)
    else:
        flow_override = (_full_e_dir(task) / "online/round_1/flow", 320_000)
    return _eval_dispatch(task, 300_000 + (round_id-1)*20_000, out,
        collect_round=round_id, flow_override=flow_override,
        output_root=_full_e_dir(task), constants_path=_full_e_constants_path(task))


def _collection_decision_records(task, episode_dir, table, stats, constants):
    import numpy as np
    import v21gf_data as data
    from v21gf_candidates import query_candidates
    episodes = [json.loads(line) for line in (episode_dir / "episodes.jsonl").read_text().splitlines() if line.strip()]
    out_records, summary = [], {"failed_episodes": 0, "departure_points": 0, "crossing_states": 0}
    source = _cfg(task)["source"]
    graph = source / "graph"
    offsets, actions = np_load(graph / "offsets.npy"), np_load(graph / "actions.npy")
    for ep in episodes:
        if ep.get("success"):
            continue
        summary["failed_episodes"] += 1
        trajectory_path = episode_dir / "trajectories" / f"{int(ep['seed'])}.npz"
        with np.load(trajectory_path, allow_pickle=False) as tr:
            obs = np.asarray(tr["observations"], dtype=np.float64)
        decisions = ep.get("decisions", [])
        flags = []
        for d in decisions:
            frame = int(d["frame"])
            feature = _features(task, source, stats, obs[frame:frame+1, :23])
            res = query_candidates(feature, table, constants["tau"], constants["kappa"]).row(0)
            flags.append(bool(res.E_size > 0))
        departures = [i for i, inside in enumerate(flags) if inside and not any(flags[i+1:min(i+4,len(flags))])]
        summary["departure_points"] += len(departures)
        selected = set()
        for departure in departures:
            for i in range(max(0, departure-3), departure+1):
                if flags[i]: selected.add(i)
        for i in sorted(selected):
            d = decisions[i]
            frame = int(d["frame"])
            current = obs[frame, :23]
            prev_frame = max(frame-1, 0)
            current_state = data.state(current, obs[prev_frame, :23] if frame else None)
            sbar = ((current_state - np.asarray(stats["mu_s"])) / np.asarray(stats["sigma_s"])).astype(np.float32)
            decision = int(d.get("decision", i))
            m = int(decision > 0)
            if m:
                prior = obs[max(0, frame-5), :23]
                pp = decisions[i-1] if i else d
                phase = (None if _cfg(task)["phase"] == "observation" else np.asarray([pp.get("phase_closed", False)]))
                zz = data.goal(prior[None, :], current[None, :], phase_closed=phase)[0]
                zhat = ((zz-np.asarray(stats["mu_z"]))/np.asarray(stats["sigma_z"])).astype(np.float32)
            else:
                zhat = np.zeros(8,np.float32)
            phase_current = None if _cfg(task)["phase"] == "observation" else np.asarray([d.get("phase_closed", False)])
            out_records.append({"seed": int(ep["seed"]), "decision": decision, "frame": frame,
                "state": sbar, "zhat": zhat, "mprev": m, "phase": phase_current})
    summary["crossing_states"] = len(out_records)
    return out_records, summary


def _record_teacher_batch(task, records, stats, constants, table, graph_obs, variant=0,
                          allow_replacement=False, use_full_E=True):
    import numpy as np
    if not records:
        return {key: np.zeros((0,)) for key in ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "map_slot", "best_motion", "E_size", "short_size", "weight_map", "solver_fallback", "nearest_replacement", "rho")}
    states = np.stack([r["state"] for r in records]).astype(np.float32)
    zhat = np.stack([r["zhat"] for r in records]).astype(np.float32)
    m = np.asarray([r["mprev"] for r in records], np.uint8)
    phase = None if _cfg(task)["phase"] == "observation" else np.asarray([bool(r["phase"][0]) for r in records])
    return _make_teacher_batch(task, states, np.arange(len(records)), stats=stats, constants=constants,
        table=table, graph_obs=graph_obs, phases=phase, zhat=zhat, mprev=m,
        allow_replacement=allow_replacement, use_full_E=use_full_E)


def _cx_perturb(task, records, stats, constants, variant, round_id):
    import numpy as np
    rng = np.random.default_rng([int(round_id), int(variant)])
    if not records:
        return []
    states = np.stack([r["state"] for r in records])
    moved = _perturbed_state(task, states, stats, rng, constants["perturb_scale"])
    return [{**r, "state": moved[i]} for i, r in enumerate(records)]


def _cosine(a, b):
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    den = np.linalg.norm(a, axis=1)*np.linalg.norm(b,axis=1)
    out = np.zeros(len(a),np.float64); good=den>0
    out[good]=np.sum(a[good]*b[good],axis=1)/den[good]
    return np.clip(out,-1,1)


def _clip_raw_goals(values, stats, pmax, rmax):
    import numpy as np
    z = np.asarray(values, np.float64) * np.asarray(stats["sigma_z"]) + np.asarray(stats["mu_z"])
    result = z.copy()
    for start, limit in ((0,pmax),(3,rmax)):
        norm=np.linalg.norm(result[...,start:start+3],axis=-1,keepdims=True)
        result[...,start:start+3] *= np.minimum(1.0, limit/np.maximum(norm,1e-12))
    return ((result-np.asarray(stats["mu_z"]))/np.asarray(stats["sigma_z"])).astype(np.float32)


def _clip_labeled_goals(labeled, stats, pmax, rmax):
    import numpy as np
    result = dict(labeled)
    normalized = np.asarray(labeled["goals"], dtype=np.float64)
    raw = normalized * np.asarray(stats["sigma_z"], dtype=np.float64) + np.asarray(stats["mu_z"], dtype=np.float64)
    clipped = raw.copy()
    for start, limit in ((0, pmax), (3, rmax)):
        norm = np.linalg.norm(clipped[..., start:start+3], axis=-1, keepdims=True)
        clipped[..., start:start+3] *= np.minimum(1.0, float(limit) / np.maximum(norm, 1e-12))
    result["goals"] = ((clipped - np.asarray(stats["mu_z"], dtype=np.float64)) /
                       np.asarray(stats["sigma_z"], dtype=np.float64)).astype(np.float32)
    weights = np.asarray(labeled["weights"], dtype=np.float64)
    slots = np.argmax(weights, axis=1)
    result["best_motion"] = clipped[np.arange(len(slots)), slots, :6].astype(np.float32)
    return result


def crossing_labels(task, round_id, *, output_dir=None, constants_path=None):
    import numpy as np
    import v21gf_data as data
    data, _learning, cfg, stats = _configure(task)
    constants = _read_json(constants_path or (_task_dir(task)/"pf_constants.json"))
    source, graph = cfg["source"], cfg["source"] / "graph"
    table = _candidate_table(task,data,stats)
    raw = np_load(graph/"states.npy")
    root = Path(output_dir) if output_dir is not None else _task_dir(task)
    collect_dir = root/f"online/round_{round_id}/collection"
    started=time.perf_counter()
    records, summary = _collection_decision_records(task,collect_dir,table,stats,constants)
    base = _record_teacher_batch(task,records,stats,constants,table,raw,allow_replacement=False,use_full_E=True)
    map_valid=np.asarray(base["valid"],bool)&np.asarray(base["map_slot"],bool)
    map_values=np.asarray(base["goals"][map_valid,16],np.float64)*np.asarray(stats["sigma_z"])+np.asarray(stats["mu_z"])
    pmax=float(np.percentile(np.linalg.norm(map_values[:,:3],axis=1),90)) if len(map_values) else 0.0
    rmax=float(np.percentile(np.linalg.norm(map_values[:,3:6],axis=1),90)) if len(map_values) else 0.0
    clipped_base=_clip_labeled_goals(base,stats,pmax,rmax)
    base=clipped_base
    perturbed, cosine_rows = [], []
    for variant in range(1,5):
        changed=_cx_perturb(task,records,stats,constants,variant,round_id)
        lbl=_record_teacher_batch(task,changed,stats,constants,table,raw,allow_replacement=False,use_full_E=True)
        lbl=_clip_labeled_goals(lbl,stats,pmax,rmax)
        cosine=_cosine(clipped_base["best_motion"],lbl["best_motion"])
        cosine[~lbl["valid"]]=0.0
        cosine_rows.append(cosine)
        perturbed.append((changed,lbl))
    mean_cos=np.mean(np.stack(cosine_rows),axis=0) if records else np.empty(0)
    accepted=np.asarray(base["valid"],bool)&np.logical_and.reduce([np.asarray(x[1]["valid"],bool) for x in perturbed])&(mean_cos>=0.8)
    idx=np.flatnonzero(accepted)
    output_path=root/f"online/round_{round_id}/labels"
    output_path.mkdir(parents=True,exist_ok=True)
    output={key:[] for key in ("states","zhat","mprev","goals","weights","energy","source_ids","rho")}
    map_weight=[]
    map_slot_rows=[]
    def append(rlist,lbl,source_variant):
        for i in range(len(rlist)):
            if not lbl["valid"][i]: continue
            output["states"].append(lbl["states"][i]);output["zhat"].append(lbl["zhat"][i]);output["mprev"].append(lbl["mprev"][i])
            output["goals"].append(lbl["goals"][i]);output["weights"].append(lbl["weights"][i]);output["energy"].append(lbl["energy"][i])
            output["source_ids"].append([rlist[i]["seed"],rlist[i]["frame"],rlist[i]["decision"],source_variant])
            output["rho"].append(float(lbl["rho"][i]));map_weight.append(float(lbl["weight_map"][i]))
            map_slot_rows.append(bool(lbl["map_slot"][i]))
    append([records[i] for i in idx],{k:np.asarray(v)[idx] if isinstance(v,np.ndarray) and len(v)==len(records) else v for k,v in base.items()},0)
    for variant,(changed,lbl) in enumerate(perturbed,1):
        append([changed[i] for i in idx],{k:np.asarray(v)[idx] if isinstance(v,np.ndarray) and len(v)==len(records) else v for k,v in lbl.items()},variant)
    passed_records=[records[i] for i in idx]
    for variant in range(5,13):
        changed=_cx_perturb(task,passed_records,stats,constants,variant,round_id)
        lbl=_record_teacher_batch(task,changed,stats,constants,table,raw,allow_replacement=False,use_full_E=True)
        lbl=_clip_labeled_goals(lbl,stats,pmax,rmax)
        append(changed,lbl,variant)
    count=len(output["states"])
    arrays={
        "states":np.asarray(output["states"],np.float32).reshape((-1,37)),
        "zhat":np.asarray(output["zhat"],np.float32).reshape((-1,8)),
        "mprev":np.asarray(output["mprev"],np.uint8).reshape((-1,)),
        "valid":np.ones(count,dtype=bool),
        "goals":np.asarray(output["goals"],np.float32).reshape((-1,17,8)),
        "weights":np.asarray(output["weights"],np.float32).reshape((-1,17)),
        "energy":np.asarray(output["energy"],np.float32).reshape((-1,17)),
        "source_ids":np.asarray(output["source_ids"],np.int32).reshape((-1,4)),
        "rho":np.asarray(output["rho"],np.float32).reshape((-1,)),
    }
    for key,value in arrays.items(): np.save(output_path/f"{key}.npy",value,allow_pickle=False)
    summary.update({"crossing_states":len(records),"accepted_states":int(accepted.sum()),"training_rows":count,
        "valid_count":int(base["valid"].sum()),"empty_E":int(np.count_nonzero(base["E_size"]==0)),
        "empty_short":int(np.count_nonzero((base["E_size"]>0)&(base["short_size"]==0))),
        "perturbation_cosine_p10_p50_p90":np.percentile(mean_cos,[10,50,90]).tolist() if len(mean_cos) else None,
        "perturbation_accepted":int(accepted.sum()),"P_max":pmax,"R_max":rmax,
        "map_slot_fraction":float(np.mean(map_slot_rows)) if map_slot_rows else None,
        "seconds":time.perf_counter()-started,"arrays":{k:str(output_path/f"{k}.npy") for k in arrays},"completed":True})
    _write_json(output_path/"summary.json",summary)
    return summary


def finetune(task, round_id, *, output_dir=None):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import optax
    import flax.serialization as serial
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr
    task_out=Path(output_dir) if output_dir is not None else _task_dir(task)
    offline_dir=task_out/"labels"
    online_dirs=[task_out/f"online/round_{r}/labels" for r in range(1,round_id+1)]
    off={k:np_load(offline_dir/f"{k}.npy") for k in ("states","zhat","mprev","goals","weights","valid")}
    off_rows=np.flatnonzero(off["valid"])
    ons=[{k:np_load(d/f"{k}.npy") for k in ("states","zhat","mprev","goals","weights","valid")} for d in online_dirs]
    on_rows=[np.flatnonzero(x["valid"]) for x in ons]
    total_on=sum(len(x) for x in on_rows)
    f=min(.25,50*total_on/(256*20_000)); n_on=max(1,int(round(256*f))); n_off=256-n_on
    previous_dir=task_out/"flow" if round_id==1 else task_out/f"online/round_{round_id-1}/flow"
    previous_step=300_000+20_000*(round_id-1)
    model,template=_flow_model()
    # Restore against optimizer/key templates from the fixed flow architecture.
    optimizer=optax.scale_by_adam()
    params0=template; opt0=optimizer.init(params0); key0=jax.random.PRNGKey(0)
    params,ema,opt_state,key=serial.from_bytes((params0,params0,opt0,key0),(previous_dir/"training_state.msgpack").read_bytes())
    @jax.jit
    def update(params,ema,opt_state,key,step,cond,goal):
        key,kt,ke=jax.random.split(key,3);t=DQCAgent.sample_adaln_flow_times(kt,256)
        noise=jax.random.normal(ke,goal.shape);mixed=(1-t)*noise+t*goal
        def objective(p):return jnp.mean((model.apply({"params":p},cond,actions=mixed,times=t)-(goal-noise))**2)
        loss,grad=jax.value_and_grad(objective)(params);updates,opt_state=optimizer.update(grad,opt_state,params)
        lr=actor_warmup_cosine_lr(step,peak_lr=3e-5,warmup_steps=500,total_steps=20_000)
        params=optax.apply_updates(params,jax.tree.map(lambda v:-lr*v,updates))
        decay=DQCAgent.ema_decay(step+previous_step)
        ema=jax.tree.map(lambda a,b:decay*a+(1-decay)*b,ema,params)
        return params,ema,opt_state,key,loss
    rng=np.random.default_rng(round_id);history=[];start=time.perf_counter()
    def get_rows(group,ix):
        cond=np.concatenate((np.asarray(group["states"][ix],np.float32),
            np.asarray(group["mprev"][ix,None]*group["zhat"][ix],np.float32),
            np.asarray(group["mprev"][ix,None],np.float32)),axis=1)
        return cond,np.asarray(group["weights"][ix],np.float32),np.asarray(group["goals"][ix],np.float32)
    for local in range(20_000):
        off_selected=rng.choice(off_rows,size=n_off,replace=True)
        cond_o,weights_o,goals_o=get_rows(off,off_selected)
        if n_on:
            pick=rng.integers(0,total_on,n_on)
            boundaries=np.cumsum([len(a) for a in on_rows])
            group_ids=np.searchsorted(boundaries,pick,side="right")
            cond_on=np.empty((n_on,46),dtype=np.float32)
            weights_on=np.empty((n_on,17),dtype=np.float32)
            goals_on=np.empty((n_on,17,8),dtype=np.float32)
            for group_i,group in enumerate(ons):
                positions=np.flatnonzero(group_ids==group_i)
                if not len(positions):continue
                start_i=0 if group_i==0 else int(boundaries[group_i-1])
                idx=on_rows[group_i][pick[positions]-start_i]
                cond_on[positions]=np.concatenate((np.asarray(group["states"][idx],np.float32),
                    np.asarray(group["mprev"][idx,None]*group["zhat"][idx],np.float32),
                    np.asarray(group["mprev"][idx,None],np.float32)),axis=1)
                weights_on[positions]=np.asarray(group["weights"][idx],np.float32)
                goals_on[positions]=np.asarray(group["goals"][idx],np.float32)
        cond=np.concatenate((cond_o,cond_on),axis=0)
        all_weights=np.concatenate((weights_o,weights_on),axis=0)
        all_goals=np.concatenate((goals_o,goals_on),axis=0)
        cdf=np.cumsum(all_weights.astype(np.float64),axis=1)
        draw=rng.random(256)[:,None]*cdf[:,-1:]
        slot=np.count_nonzero(cdf<=draw,axis=1)
        goal=np.asarray(all_goals[np.arange(256),slot],np.float32)
        params,ema,opt_state,key,loss=update(params,ema,opt_state,key,np.int32(local),jnp.asarray(cond),jnp.asarray(goal))
        done=local+1
        if done%5000==0:
            record={"step":done,"mse":float(loss)};history.append(record);print(f"CS_{task}_F_{round_id} {done}/20000 mse={record['mse']:.8g}",flush=True)
    out=task_out/f"online/round_{round_id}/flow";out.mkdir(parents=True,exist_ok=True)
    ckpt=previous_step+20_000
    digest=_save_tree(out/f"ema_{ckpt}.msgpack",ema);state_sha=_save_tree(out/"training_state.msgpack",(params,ema,opt_state,key))
    summary={"task":task,"round":round_id,"steps":20000,"N_on":total_on,"f":f,"n_on":n_on,
        "actual_online_fraction":n_on/256,"mean_online_row_repetitions":20_000*n_on/max(total_on,1),
        "offline_rows":len(off_rows),"checkpoint":ckpt,"checkpoint_sha256":digest,
        "training_state_sha256":state_sha,"mse_every_5000":history,"seconds":time.perf_counter()-start,
        "devices":[str(d) for d in jax.devices()],"completed":True}
    _write_json(out/"summary.json",summary);return summary


def _eval_one(task, stage):
    import re
    task_out=_task_dir(task)
    if stage.startswith("CS_") and "_E_off_" in stage:
        match=re.search(r"_E_off_(\d+)_(s0|s1)$",stage);step=int(match.group(1));seedset=match.group(2)
        seed_ids=tuple(range(0,50)) if seedset=="s0" else tuple(range(1000,1050))
        directory=task_out/f"eval/off_{step}_{seedset}"
        summary=_eval_dispatch(task,step,directory,collect_round=None)
        summary["seed_range"]=[seed_ids[0],seed_ids[-1]]
    else:
        match=re.search(r"CS_(canwo|canwb|sqwo|sqwb)_E_r([12])_(s0|s1)$",stage)
        round_id=int(match.group(2)); seedset=match.group(3)
        flow_step=300_000+20_000*round_id
        seed_ids=tuple(range(0,50)) if seedset=="s0" else tuple(range(1000,1050))
        directory=task_out/f"online/round_{round_id}/eval_{seedset}"
        summary=_eval_dispatch(task,flow_step,directory,collect_round=None)
        summary["seed_range"]=[seed_ids[0],seed_ids[-1]]
    _write_json(directory/"summary.json",summary)
    _append_progress(task,stage,seed_ids,summary)
    return summary


def _eval_full_e_one(stage):
    import re
    match = re.fullmatch(r"CSF_(canwo|canwb|sqwo|sqwb)_E_off_(\d+)_(s0|s1)", stage)
    if match is None:
        raise ValueError(f"invalid full-E evaluation stage: {stage}")
    task, step, seedset = match.group(1), int(match.group(2)), match.group(3)
    seed_ids = tuple(range(0, 50)) if seedset == "s0" else tuple(range(1000, 1050))
    root = _full_e_dir(task)
    directory = root / f"eval/off_{step}_{seedset}"
    summary = _eval_dispatch(task, step, directory, collect_round=None,
        flow_override=(root / "flow", step), flow_condition_dim=46,
        flow_state_only=False, output_root=root, constants_path=_full_e_constants_path(task))
    summary.update({"task": task, "candidate_radius": "full", "seed_range": [seed_ids[0], seed_ids[-1]],
                    "completed": True})
    _write_json(directory / "summary.json", summary)
    _append_full_progress(task, stage, seed_ids, summary)
    return summary


def _eval_full_e_online_one(stage):
    import re
    match = re.fullmatch(r"CSF_(canwo|canwb|sqwo|sqwb)_E_r([12])_(s0|s1)", stage)
    if match is None:
        raise ValueError(f"invalid full-E online evaluation stage: {stage}")
    task, round_text, seedset = match.groups()
    round_id = int(round_text)
    flow_step = 300_000 + 20_000 * round_id
    seed_ids = tuple(range(0, 50)) if seedset == "s0" else tuple(range(1000, 1050))
    root = _full_e_dir(task)
    directory = root / f"online/round_{round_id}/eval_{seedset}"
    summary = _eval_dispatch(task, flow_step, directory, collect_round=None,
        flow_override=(root / f"online/round_{round_id}/flow", flow_step),
        flow_condition_dim=46, flow_state_only=False, output_root=root,
        constants_path=_full_e_constants_path(task))
    summary.update({"task": task, "round": round_id, "seed_range": [seed_ids[0], seed_ids[-1]],
                    "completed": True})
    _write_json(directory / "summary.json", summary)
    _append_full_progress(task, stage, seed_ids, summary)
    return summary


def _sqwo_full_e_diagnostic():
    """Compare the immutable v2.1gf-o label/flow artifacts with Square WO full-E."""
    import collections
    import numpy as np
    import v21pf_flow as pf
    from v21gf_candidates import query_candidates
    from v21gf_o_run import Neighborhood as OldNeighborhood

    task = "sqwo"
    cfg = _cfg(task)
    source = cfg["source"]
    root = _full_e_dir(task)
    old_labels = source / "labels"
    new_labels = root / "labels"
    old_flow = source / "flow" / "ema_100000.msgpack"
    new_flow_150 = root / "flow" / "ema_150000.msgpack"
    new_flow_300 = root / "flow" / "ema_300000.msgpack"
    old_report = ROOT / "docs/reports/v2.1gf_o_online.md"
    current_report = ROOT / "docs/reports/v2.1pm_cs_full.md"
    paths = {
        "old_report": old_report,
        "current_report": current_report,
        "old_constants": source / "constants.json",
        "old_label_summary": old_labels / "summary.json",
        "old_label_states": old_labels / "states.npy",
        "old_label_indices": old_labels / "indices.npy",
        "old_label_weights": old_labels / "weights.npy",
        "old_label_goals": old_labels / "goals.npy",
        "old_flow_ema_100000": old_flow,
        "current_constants": _full_e_constants_path(task),
        "current_label_summary": new_labels / "summary.json",
        "current_label_states": new_labels / "states.npy",
        "current_label_weights": new_labels / "weights.npy",
        "current_label_goals": new_labels / "goals.npy",
        "current_label_energy": new_labels / "energy.npy",
        "current_label_source_ids": new_labels / "source_ids.npy",
        "current_label_valid": new_labels / "valid.npy",
        "current_label_zhat": new_labels / "zhat.npy",
        "current_label_mprev": new_labels / "mprev.npy",
        "current_flow_ema_150000": new_flow_150,
        "current_flow_ema_300000": new_flow_300,
        "source_graph_offsets": source / "graph" / "offsets.npy",
        "source_graph_cost": source / "graph" / "cost_steps_v.npy",
        "source_graph_states": source / "graph" / "states.npy",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(json.dumps({"missing": missing}, ensure_ascii=False))
    input_hashes = {key: _sha(path) for key, path in paths.items()}
    data, _learning, _cfg_value, stats = _configure(task)
    old_stats = _read_json(paths["old_constants"])
    constants = _read_json(paths["current_constants"])
    old_label_meta = _read_json(paths["old_label_summary"])
    new_label_meta = _read_json(paths["current_label_summary"])

    old_states_mm = np_load(paths["old_label_states"])
    old_indices_mm = np_load(paths["old_label_indices"])
    old_weights_mm = np_load(paths["old_label_weights"])
    old_goals_mm = np_load(paths["old_label_goals"])
    new_states_mm = np_load(paths["current_label_states"])
    new_weights_mm = np_load(paths["current_label_weights"])
    new_goals_mm = np_load(paths["current_label_goals"])
    new_source_ids_mm = np_load(paths["current_label_source_ids"])
    new_valid_mm = np_load(paths["current_label_valid"])
    new_zhat_mm = np_load(paths["current_label_zhat"])
    new_mprev_mm = np_load(paths["current_label_mprev"])
    old_count = int(old_label_meta["counts"][0])
    new_variant_mask = np.asarray(new_valid_mm, dtype=bool) & (new_source_ids_mm[:, 1] == 0)
    new_storage_rows = np.flatnonzero(new_variant_mask)
    new_data_rows = np.asarray(new_source_ids_mm[new_storage_rows, 0], dtype=np.int64)

    # Old labels are compacted after dropping rows with no eligible source. Match
    # the stored normalized state to the current labels' source row id.
    new_state_lookup = collections.defaultdict(collections.deque)
    for storage, row_id in zip(new_storage_rows, new_data_rows):
        new_state_lookup[np.asarray(new_states_mm[storage], dtype=np.float32).tobytes()].append(
            (int(row_id), int(storage)))
    old_match_rows, new_match_rows = [], []
    matched_data_rows = []
    used_new_storage = set()
    for old_row in range(old_count):
        key = np.asarray(old_states_mm[old_row], dtype=np.float32).tobytes()
        queue = new_state_lookup.get(key)
        if not queue:
            continue
        while queue and queue[0][1] in used_new_storage:
            queue.popleft()
        if not queue:
            continue
        data_row, storage = queue.popleft()
        old_match_rows.append(old_row)
        new_match_rows.append(storage)
        matched_data_rows.append(data_row)
        used_new_storage.add(storage)
    old_match_rows = np.asarray(old_match_rows, dtype=np.int64)
    new_match_rows = np.asarray(new_match_rows, dtype=np.int64)
    matched_data_rows = np.asarray(matched_data_rows, dtype=np.int64)
    if not len(old_match_rows):
        raise RuntimeError("no exact common Square WO label rows")

    old_states = np.asarray(old_states_mm[old_match_rows], dtype=np.float32)
    old_indices = np.asarray(old_indices_mm[old_match_rows], dtype=np.int32)
    old_weights = np.asarray(old_weights_mm[old_match_rows], dtype=np.float64)
    old_goals = np.asarray(old_goals_mm[old_match_rows], dtype=np.float64)
    new_states = np.asarray(new_states_mm[new_match_rows], dtype=np.float32)
    new_weights = np.asarray(new_weights_mm[new_match_rows], dtype=np.float64)
    new_goals = np.asarray(new_goals_mm[new_match_rows], dtype=np.float64)
    new_zhat = np.asarray(new_zhat_mm[new_match_rows], dtype=np.float64)
    new_mprev = np.asarray(new_mprev_mm[new_match_rows], dtype=np.float64)
    n_common = len(matched_data_rows)

    def percentile_summary(values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        values = values[np.isfinite(values)]
        if not len(values):
            return {"p50": None, "p90": None}
        return {"p50": float(np.percentile(values, 50)),
                "p90": float(np.percentile(values, 90))}

    def distribution(weights, goals, candidate_slots):
        mass = np.asarray(weights, dtype=np.float64)
        targets = np.asarray(goals, dtype=np.float64)
        ess = 1.0 / np.maximum(np.sum(mass * mass, axis=1), np.finfo(np.float64).tiny)
        average = np.einsum("ij,ijk->ik", mass, targets, optimize=True)
        raw = average * np.asarray(stats["sigma_z"], dtype=np.float64) + np.asarray(stats["mu_z"], dtype=np.float64)
        return {
            "candidate_count_p50": float(np.percentile(candidate_slots, 50)),
            "weight_ess_p50": float(np.percentile(ess, 50)),
            "max_weight_p50": float(np.percentile(np.max(mass, axis=1), 50)),
            "weighted_mean_target_raw_position_norm_mm": percentile_summary(np.linalg.norm(raw[:, :3], axis=1) * 1000.0),
            "weighted_mean_target_raw_rotation_norm_deg": percentile_summary(np.linalg.norm(raw[:, 3:6], axis=1) * (180.0 / np.pi)),
            "weighted_mean_target_standardized": average,
        }

    old_valid = old_weights.sum(axis=1) > 0
    new_valid = new_weights.sum(axis=1) > 0
    old_top_slot = np.argmax(old_weights, axis=1)
    old_top_source = old_indices[np.arange(n_common), old_top_slot]
    old_top_node = old_top_source + 5
    old_wavg = np.einsum("ij,ijk->ik", old_weights, old_goals, optimize=True)
    new_wavg = np.einsum("ij,ijk->ik", new_weights, new_goals, optimize=True)

    # Recreate only the query distances and MAP energy decomposition; saved labels
    # remain read-only and are the source of all label weights and goals.
    old_neighborhood = OldNeighborhood(0)
    old_distances = np.empty((n_common, 16), dtype=np.float64)
    old_query_rows = np.empty((n_common, 16), dtype=np.int64)
    for lo in range(0, n_common, 2048):
        hi = min(lo + 2048, n_common)
        qrows, dists, _energy, _eligible = old_neighborhood.candidates(old_states[lo:hi])
        old_query_rows[lo:hi] = qrows
        old_distances[lo:hi] = dists
    old_candidate_active = old_indices >= 0
    old_query_match = (old_query_rows[old_candidate_active] == old_indices[old_candidate_active])
    old_top_distance = old_distances[np.arange(n_common), old_top_slot]
    old_kd = float(old_stats["kappa"]) * old_top_distance

    table = _candidate_table(task, data, stats)
    graph = data.graph_dir(0)
    offsets = np_load(graph / "offsets.npy")
    cost = np_load(graph / "cost_steps_v.npy")
    current_constants = constants
    current_top_slot = np.argmax(new_weights, axis=1)
    current_top_node = np.empty(n_common, dtype=np.int64)
    current_kd = np.empty(n_common, dtype=np.float64)
    energy_cost = np.empty(n_common, dtype=np.float64)
    energy_motion = np.empty(n_common, dtype=np.float64)
    energy_coherence = np.empty(n_common, dtype=np.float64)
    candidate_counts = np.empty(n_common, dtype=np.int64)
    map_rows_total = 0
    solver_fallbacks = 0
    pf._enable_pd_x64()
    for lo in range(0, n_common, 1024):
        hi = min(lo + 1024, n_common)
        s = new_states[lo:hi]
        q = np.stack([_query_feature(task, source, stats, row) for row in s]).astype(np.float32)
        queried = query_candidates(q, table, float(current_constants["tau"]), float(current_constants["kappa"]))
        positions = np.asarray(queried.idx16, dtype=np.int64)
        successors = np.asarray(table.cand_succ_index[positions], dtype=np.int64)
        mask = np.asarray(queried.in_E, dtype=bool)
        empty = ~mask.any(axis=1)
        mask[empty, 0] = True
        candidate_counts[lo:hi] = mask.sum(axis=1)
        slots = current_top_slot[lo:hi]
        rows_ix = np.arange(hi - lo)
        candidate_slot = np.minimum(slots, 15)
        current_top_node[lo:hi] = successors[rows_ix, candidate_slot]
        selected_delta_t = np.asarray(table.cand_onew[positions[rows_ix, candidate_slot]], dtype=np.float64) - q[rows_ix].astype(np.float64)
        current_kd[lo:hi] = float(current_constants["kappa"]) * np.linalg.norm(selected_delta_t, axis=1)
        lin = 5.0 + np.asarray(table.cand_C_succ[positions], dtype=np.float64)
        selected_z = new_goals[lo + rows_ix, candidate_slot, :]
        energy_cost[lo:hi] = lin[rows_ix, candidate_slot]
        energy_motion[lo:hi] = current_kd[lo:hi]
        energy_coherence[lo:hi] = new_mprev[lo:hi] * float(current_constants["kappa_z"]) * \
            np.linalg.norm(selected_z - new_zhat[lo:hi], axis=1)
        map_local = np.flatnonzero(slots == 16)
        if len(map_local):
            map_rows_total += len(map_local)
            local_positions = positions[map_local]
            local_mask = mask[map_local]
            delta_t = np.asarray(table.cand_onew[local_positions], dtype=np.float64) - q[map_local, None, :].astype(np.float64)
            delta_z = new_goals[lo + map_local, :16, :] - new_zhat[lo + map_local, None, :]
            delta_t[~local_mask] = 0.0
            delta_z[~local_mask] = 0.0
            g_t = np.einsum("bpd,bqd->bpq", delta_t, delta_t, optimize=True)
            g_z = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
            g_t[~local_mask[:, :, None] & ~local_mask[:, None, :]] = 0.0
            g_z[~local_mask[:, :, None] & ~local_mask[:, None, :]] = 0.0
            local_lin = lin[map_local].copy()
            local_lin[~local_mask] = 0.0
            lam, _obj, _iters, _converged, fallback, _pg = pf.solve_pd(
                g_t, g_z, local_lin, new_mprev[lo + map_local], local_mask,
                kappa_t=float(current_constants["kappa"]),
                kappa_z=float(current_constants["kappa_z"]),
                rho=float(current_constants["rho"]), eps=float(current_constants["epsilon"]),
                sigma=float(current_constants["centering_sigma"]), K_use=int(current_constants["K"]),
                batch_size=int(pf.SOLVE_BATCH))
            lam = np.asarray(lam, dtype=np.float64)
            solver_fallbacks += int(np.count_nonzero(fallback))
            map_mix_t = np.maximum(np.einsum("bi,bij,bj->b", lam, g_t, lam, optimize=True), 0.0)
            map_mix_z = np.maximum(np.einsum("bi,bij,bj->b", lam, g_z, lam, optimize=True), 0.0)
            global_rows = lo + map_local
            energy_cost[global_rows] = np.einsum("bi,bi->b", lam, local_lin, optimize=True)
            energy_motion[global_rows] = float(current_constants["kappa"]) * np.sqrt(map_mix_t)
            energy_coherence[global_rows] = new_mprev[global_rows] * float(current_constants["kappa_z"]) * np.sqrt(map_mix_z)
            dominant = np.argmax(lam, axis=1)
            current_top_node[global_rows] = successors[map_local, dominant]

    old_cgain = np.asarray(cost[matched_data_rows + 5], dtype=np.float64) - np.asarray(cost[old_top_node], dtype=np.float64)
    new_cgain = np.asarray(cost[matched_data_rows + 5], dtype=np.float64) - np.asarray(cost[current_top_node], dtype=np.float64)
    demo_of = lambda row: np.searchsorted(offsets, np.asarray(row, dtype=np.int64), side="right") - 1
    old_other_demo = demo_of(old_top_node) != demo_of(matched_data_rows)
    new_other_demo = demo_of(current_top_node) != demo_of(matched_data_rows)
    old_distribution = distribution(old_weights, old_goals, old_candidate_active.sum(axis=1))
    new_distribution = distribution(new_weights, new_goals, candidate_counts)
    label_comparison = {
        "old_v21gf_o": {
            "valid_fraction_on_common_rows": float(np.mean(old_valid)),
            **{k: v for k, v in old_distribution.items() if k != "weighted_mean_target_standardized"},
            "max_weight_goal_kappa_d_p50_p90": percentile_summary(old_kd),
            "C_gain_p50_p90": percentile_summary(old_cgain),
            "C_gain_positive_fraction": float(np.mean(old_cgain > 0.0)),
            "other_demo_fraction": float(np.mean(old_other_demo)),
        },
        "current_full_E": {
            "valid_fraction_on_common_rows": float(np.mean(new_valid)),
            **{k: v for k, v in new_distribution.items() if k != "weighted_mean_target_standardized"},
            "max_weight_goal_kappa_d_p50_p90": percentile_summary(current_kd),
            "C_gain_p50_p90": percentile_summary(new_cgain),
            "C_gain_positive_fraction": float(np.mean(new_cgain > 0.0)),
            "other_demo_fraction": float(np.mean(new_other_demo)),
            "MAP_slot_fraction": float(np.mean(new_weights[:, 16] > 0.0)),
            "w_MAP_p50": float(np.percentile(new_weights[:, 16], 50)),
            "max_weight_slot_energy_components_p50": {
                "c_j_5_plus_C": float(np.percentile(energy_cost, 50)),
                "kappa_d_j": float(np.percentile(energy_motion, 50)),
                "m_kappa_z_norm_z_minus_zhat": float(np.percentile(energy_coherence, 50)),
            },
            "map_max_weight_rows_solved": int(map_rows_total),
            "map_solver_fallback_rows": int(solver_fallbacks),
        },
        "paired_rows": {
            "old_variant0_rows": old_count,
            "current_variant0_valid_rows": int(len(new_storage_rows)),
            "common_exact_state_rows": int(n_common),
            "paired_rows_valid_old": int(np.count_nonzero(old_valid)),
            "paired_rows_valid_current": int(np.count_nonzero(new_valid)),
            "old_rows_unmatched": int(old_count - n_common),
            "current_rows_unmatched": int(len(new_storage_rows) - n_common),
            "same_max_weight_goal_node_fraction": float(np.mean(old_top_node == current_top_node)),
            "weighted_mean_goal_standardized_L2_p50_p90": percentile_summary(
                np.linalg.norm(old_distribution["weighted_mean_target_standardized"] -
                               new_distribution["weighted_mean_target_standardized"], axis=1)),
            "old_query_candidate_row_match_fraction": float(np.mean(old_query_match)) if len(old_query_match) else None,
        },
    }

    # One fixed row sample; the row id itself is the flow decision-key fold-in.
    flow_row_ids = np.random.default_rng(0).choice(matched_data_rows, size=min(2000, n_common), replace=False)
    current_storage_by_row = {int(row): int(storage) for row, storage in zip(new_data_rows, new_storage_rows)}
    sample_storage = np.asarray([current_storage_by_row[int(row)] for row in flow_row_ids], dtype=np.int64)
    sample_states = np.asarray(new_states_mm[sample_storage], dtype=np.float32)
    sample_zhat = np.asarray(new_zhat_mm[sample_storage], dtype=np.float32)
    sample_mprev = np.asarray(new_mprev_mm[sample_storage], dtype=np.float32)
    sample_conditions_full = np.concatenate((sample_states, sample_mprev[:, None] * sample_zhat,
                                             sample_mprev[:, None]), axis=1).astype(np.float32)

    def sample_flow(flow_dir, step, condition_dim, conditions):
        predictor = _flow_predictor(Path(flow_dir), int(step), condition_dim=int(condition_dim))
        result = np.empty((len(flow_row_ids), 8), dtype=np.float32)
        for i, (condition, row_id) in enumerate(zip(conditions, flow_row_ids)):
            result[i] = predictor(condition, 0, int(row_id))[0]
        return result

    old_samples = sample_flow(source / "flow", 100_000, 37, sample_states)
    current_150_samples = sample_flow(root / "flow", 150_000, 46, sample_conditions_full)
    current_300_samples = sample_flow(root / "flow", 300_000, 46, sample_conditions_full)
    sample_current_indices = np.asarray([np.flatnonzero(matched_data_rows == int(row))[0]
                                         for row in flow_row_ids], dtype=np.int64)
    old_avg_sample = old_wavg[sample_current_indices]
    new_avg_sample = new_wavg[sample_current_indices]

    def raw_sample_norms(samples):
        raw = np.asarray(samples, dtype=np.float64) * np.asarray(stats["sigma_z"], dtype=np.float64) + \
              np.asarray(stats["mu_z"], dtype=np.float64)
        return {
            "position_norm_mm": percentile_summary(np.linalg.norm(raw[:, :3], axis=1) * 1000.0),
            "rotation_norm_deg": percentile_summary(np.linalg.norm(raw[:, 3:6], axis=1) * (180.0 / np.pi)),
        }

    diag_dir = root / "diag"
    diag_dir.mkdir(parents=True, exist_ok=True)
    np.save(diag_dir / "flow_sample_rows.npy", flow_row_ids, allow_pickle=False)
    np.savez_compressed(diag_dir / "flow_samples.npz", row_ids=flow_row_ids,
        old_100k=old_samples, current_150k=current_150_samples, current_300k=current_300_samples,
        old_label_weighted_mean=old_avg_sample, current_label_weighted_mean=new_avg_sample)
    old_report_text = old_report.read_text(encoding="utf-8")
    old_100k_reference = "36/50 (0.72)" if "| flow 100k | 36 | 0.72 |" in old_report_text else None
    summary = {
        "stage": "DSQ_diag", "completed": True,
        "input_paths": {key: str(path) for key, path in paths.items()},
        "input_sha256": input_hashes,
        "report_reference": {
            "user_prompt_old_peak": "44/50 (88%), seed 1000–1049",
            "v2_1gf_o_online_report_flow_100k_row": old_100k_reference,
            "v2_1gf_o_report_path": str(old_report),
            "old_flow_checkpoint": "flow/ema_100000.msgpack",
        },
        "old_label_rule": {
            "code_location": "experiments/v21gf_o_run.py:108-167, relabel",
            "candidate_set": "nearest 16 source rows with finite C(j+5); retain d<=tau_s; rows with empty E are omitted",
            "energy": "5 + C(j+5) + kappa*d",
            "temperature_steps": 1.0,
            "zhat_term": False, "MAP_slot": False,
            "perturbation_variants": ["original", "Gaussian perturbation 1", "Gaussian perturbation 2"],
            "flow_condition_dim": 37,
        },
        "current_label_rule": {
            "code_location": "experiments/v21pm_cs.py:316-453, _make_teacher_batch; labels",
            "candidate_set": "nearest 16; E={d<=tau}; if E is empty, use nearest candidate",
            "candidate_energy": "5 + C(j+5) + kappa*d + m*kappa_z*||z_j-zhat||",
            "MAP_energy": "sum(lambda*(5+C)) + kappa*sqrt(lambda^T G_T lambda) + m*kappa_z*sqrt(lambda^T G_Z lambda)",
            "temperature_steps": 1.0, "zhat_term": True,
            "MAP_slot": True, "perturbation_variants": 3,
            "flow_condition_dim": 46,
        },
        "label_comparison": label_comparison,
        "flow_comparison": {
            "sample_rows": int(len(flow_row_ids)),
            "sample_seed": 0,
            "decision_key": "fold_in(fold_in(PRNGKey(0), seed=0), row_id)",
            "condition_dimensions": {"old_100k": 37, "current_150k": 46, "current_300k": 46},
            "old_vs_current_300k_standardized_z_L2_p50_p90": percentile_summary(np.linalg.norm(old_samples-current_300_samples, axis=1)),
            "old_vs_current_150k_standardized_z_L2_p50_p90": percentile_summary(np.linalg.norm(old_samples-current_150_samples, axis=1)),
            "sample_to_weighted_mean_target_standardized_z_L2_p50_p90": {
                "old_100k_to_old_label": percentile_summary(np.linalg.norm(old_samples-old_avg_sample, axis=1)),
                "old_100k_to_current_label": percentile_summary(np.linalg.norm(old_samples-new_avg_sample, axis=1)),
                "current_300k_to_current_label": percentile_summary(np.linalg.norm(current_300_samples-new_avg_sample, axis=1)),
                "current_300k_to_old_label": percentile_summary(np.linalg.norm(current_300_samples-old_avg_sample, axis=1)),
            },
            "raw_goal_sample_norms": {
                "old_100k": raw_sample_norms(old_samples),
                "current_150k": raw_sample_norms(current_150_samples),
                "current_300k": raw_sample_norms(current_300_samples),
            },
        },
        "artifact_paths": {"flow_sample_rows": str(diag_dir/"flow_sample_rows.npy"),
                           "flow_samples": str(diag_dir/"flow_samples.npz")},
    }
    _write_json(diag_dir / "summary.json", summary)
    return summary


def _sqwo_eval_old_one(stage):
    import re
    match = re.fullmatch(r"DSQ_eval_old_(s0|s1)", stage)
    if match is None:
        raise ValueError(f"invalid old-flow evaluation stage: {stage}")
    seedset = match.group(1)
    flow_dir = _cfg("sqwo")["source"] / "flow"
    output = _full_e_dir("sqwo") / f"eval_old_{seedset}"
    seed_ids = tuple(range(0, 50)) if seedset == "s0" else tuple(range(1000, 1050))
    summary = _eval_dispatch("sqwo", 100_000, output, flow_override=(flow_dir, 100_000),
        flow_condition_dim=37, flow_state_only=True, output_root=_full_e_dir("sqwo"),
        constants_path=_full_e_constants_path("sqwo"))
    summary.update({"stage": stage, "task": "sqwo", "flow_source": "v2.1gf-o",
                    "flow_condition_dim": 37, "flow_state_only": True,
                    "seed_range": [seed_ids[0], seed_ids[-1]], "completed": True})
    _write_json(output / "summary.json", summary)
    return summary


def _append_full_progress(task, name, seeds, summary):
    successes = int(summary.get("successes", 0))
    length = summary.get("success_length_p50")
    line = f"[{task}, {name}, seed {seeds[0]}–{seeds[-1]}] 성공 {successes}/50 (성공 길이 p50 {length})"
    progress = ROOT / "docs/reports/v2.1pm_cs_full_progress.md"
    progress.parent.mkdir(parents=True, exist_ok=True)
    with progress.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)
    return line


def _eval_previous_canwo_flow():
    import numpy as np
    task = "canwo"
    if not LEGACY_CANWO_FLOW.is_file():
        raise FileNotFoundError(LEGACY_CANWO_FLOW)
    digest = _sha(LEGACY_CANWO_FLOW)
    if digest != LEGACY_CANWO_FLOW_SHA:
        raise RuntimeError(f"legacy flow sha256 mismatch: {digest}")
    output = _task_dir(task) / "diagnostics/previous_flow_s1"
    summary = _eval_dispatch(task, 100_000, output, collect_round=None,
        flow_override=(LEGACY_CANWO_FLOW.parent, 100_000), flow_condition_dim=37,
        flow_state_only=True)
    summary.update({"task": task, "checkpoint_step": 100_000,
        "flow_path": str(LEGACY_CANWO_FLOW), "flow_sha256": digest,
        "flow_input": "sbar only", "flow_input_dim": 37,
        "evaluation_seeds": [1000, 1049], "episodes": 50,
        "completed": True})
    _write_json(output / "summary.json", summary)
    _append_progress(task, LEGACY_FLOW_STAGE, tuple(range(1000, 1050)), summary)
    return summary


def _compare_canwo_paths():
    import numpy as np
    import v21gf_data as data
    from v21gf_can2_geometry import raw_new

    _configure("canwo")
    old_source = TASK_CONFIG["canwo"]["reported_source"]
    new_source = TASK_CONFIG["canwo"]["source"]
    old_constants_path = old_source / "constants.json"
    new_constants_path = new_source / "constants.json"
    old_constants, new_constants = _read_json(old_constants_path), _read_json(new_constants_path)
    old_graph, new_graph = old_source / "graph", new_source / "graph"
    old_states, new_states = np_load(old_graph / "states.npy"), np_load(new_graph / "states.npy")
    old_offsets, new_offsets = np_load(old_graph / "offsets.npy"), np_load(new_graph / "offsets.npy")
    old_actions, new_actions = np_load(old_graph / "actions.npy"), np_load(new_graph / "actions.npy")
    if old_states.shape != new_states.shape or not np.array_equal(old_offsets, new_offsets):
        raise RuntimeError("legacy and CS Can WO graph row layouts differ")

    data.TASK = "can"
    pair_rows = data.pair_rows(new_offsets)[:1000]
    demos = np.searchsorted(new_offsets, pair_rows, side="right") - 1
    prior_rows = np.maximum(pair_rows - 1, new_offsets[demos])
    old_state_raw = data.state(np.asarray(old_states[pair_rows, :23]),
                               np.asarray(old_states[prior_rows, :23]))
    new_state_raw = data.state(np.asarray(new_states[pair_rows, :23]),
                               np.asarray(new_states[prior_rows, :23]))
    old_sbar = (old_state_raw - np.asarray(old_constants["mu_s"])) / np.asarray(old_constants["sigma_s"])
    new_sbar = (new_state_raw - np.asarray(new_constants["mu_s"])) / np.asarray(new_constants["sigma_s"])

    old_phase = data.phase_closed_for_rows(pair_rows, old_offsets, old_actions)
    new_phase = data.phase_closed_for_rows(pair_rows, new_offsets, new_actions)
    old_raw_z = data.goal(np.asarray(old_states[pair_rows, :23]),
                          np.asarray(old_states[pair_rows + 5, :23]), phase_closed=old_phase)
    new_raw_z = data.goal(np.asarray(new_states[pair_rows, :23]),
                          np.asarray(new_states[pair_rows + 5, :23]), phase_closed=new_phase)
    old_zbar = (old_raw_z - np.asarray(old_constants["mu_z"])) / np.asarray(old_constants["sigma_z"])
    new_zbar = (new_raw_z - np.asarray(new_constants["mu_z"])) / np.asarray(new_constants["sigma_z"])

    offsets = new_offsets
    demos = np.searchsorted(offsets, pair_rows, side="right") - 1
    has_previous = pair_rows - 5 >= offsets[demos]
    previous_rows = np.maximum(pair_rows - 5, offsets[demos])
    prior_phase = data.phase_closed_for_rows(previous_rows, offsets, new_actions)
    zhat_raw = data.goal(np.asarray(new_states[previous_rows, :23]),
                         np.asarray(new_states[pair_rows, :23]), phase_closed=prior_phase)
    zhat = (zhat_raw - np.asarray(new_constants["mu_z"])) / np.asarray(new_constants["sigma_z"])
    zhat[~has_previous] = 0.0
    current_condition = np.concatenate((new_sbar.astype(np.float32),
        (zhat * has_previous[:, None]).astype(np.float32),
        has_previous[:, None].astype(np.float32)), axis=1)

    old_flow = _flow_predictor(LEGACY_CANWO_FLOW.parent, 100_000, condition_dim=37)
    current_flow_path = _task_dir("canwo") / "flow/ema_300000.msgpack"
    current_flow = _flow_predictor(current_flow_path.parent, 300_000, condition_dim=46)
    old_predictions, current_predictions = [], []
    for ix in range(len(pair_rows)):
        old_predictions.append(old_flow(new_sbar[ix].astype(np.float32), 0, ix)[0])
        current_predictions.append(current_flow(current_condition[ix], 0, ix)[0])
    old_predictions = np.asarray(old_predictions, dtype=np.float64)
    current_predictions = np.asarray(current_predictions, dtype=np.float64)
    row_diffs = np.linalg.norm(old_predictions - current_predictions, axis=1)

    inverse_hashes = {}
    for seed in range(5):
        old_path = old_source / f"inverse/seed_{seed}.msgpack"
        new_path = new_source / f"inverse/seed_{seed}.msgpack"
        old_hash, new_hash = _sha(old_path), _sha(new_path)
        inverse_hashes[str(seed)] = {"old_path": str(old_path), "old_sha256": old_hash,
            "current_path": str(new_path), "current_sha256": new_hash,
            "match": old_hash == new_hash}
    old_constants_sha, new_constants_sha = _sha(old_constants_path), _sha(new_constants_path)
    current_flow_sha = _sha(current_flow_path)
    result = {
        "completed": True, "task": "canwo", "rows_compared": int(len(pair_rows)),
        "constants": {"previous_report_path": str(old_constants_path),
            "previous_report_sha256": "4ab6cd383c5a9c29b00560fde87f4ddea86a92d2589ecc8dae74cf81fe950032",
            "current_path": str(new_constants_path), "current_sha256": new_constants_sha,
            "matches_sha256": old_constants_sha == new_constants_sha,
            "mu_s_sigma_s_mu_z_sigma_z_max_abs_diff": {
                key: float(np.max(np.abs(np.asarray(old_constants[key]) - np.asarray(new_constants[key]))))
                for key in ("mu_s", "sigma_s", "mu_z", "sigma_z")}},
        "inverse_g_theta": inverse_hashes,
        "definitions": {"sbar": "v21gf_data.state(current_obs, previous_env_frame_obs), then (s-mu_s)/sigma_s; 37 dims; velocity is 1-step",
            "observation_feature": "v21gf_can2_geometry.raw_new(raw_obs[:23]); 23 dims",
            "goal_function": "v21gf_data.goal", "offline_phase_function": "v21gf_data.phase_closed_for_rows",
            "runtime_phase": "_online_choose: previous_action[6] > 0", "phase_rule": "previous_action"},
        "state_goal_max_abs_diff": {"sbar": float(np.max(np.abs(old_sbar-new_sbar))),
            "zbar": float(np.max(np.abs(old_zbar-new_zbar)))},
        "flow_prediction_comparison": {"old_path": str(LEGACY_CANWO_FLOW),
            "old_sha256": _sha(LEGACY_CANWO_FLOW), "old_condition_dim": 37,
            "current_path": str(current_flow_path), "current_sha256": current_flow_sha,
            "current_condition_dim": 46,
            "mean_row_l2_zbar_difference": float(np.mean(row_diffs)),
            "mean_absolute_component_difference": float(np.mean(np.abs(old_predictions-current_predictions)))},
        "current_sbar_shape": list(new_sbar.shape), "current_zbar_shape": list(new_zbar.shape),
        "current_ō_new_shape": list(np.asarray(raw_new(np.asarray(new_states[pair_rows, :23]))).shape),
        "source_code": {"previous_v21gf_data_sha256": "0c7767c55e179921f7cffadadd97f0673953c3e1fc2f2cc251eb3682468359cd",
            "current_v21gf_data_sha256": _sha(ROOT / "experiments/v21gf_data.py"),
            "relevant_state_goal_functions_unchanged_since_b769ee3": True}}
    out = _task_dir("canwo") / "diagnostics/path_comparison.json"
    _write_json(out, result)
    return result


def _append_progress(task, name, seeds, summary):
    successes=int(summary.get("successes",0));length=summary.get("success_length_p50")
    line=f"[{task}, {name}, seed {seeds[0]}–{seeds[-1]}] 성공 {successes}/50 (성공 길이 p50 {length})"
    PROGRESS.parent.mkdir(parents=True,exist_ok=True)
    with PROGRESS.open("a",encoding="utf-8") as handle:handle.write(line+"\n")
    print(line,flush=True)
    if task == "canwo" and name == "CS_canwo_E_r2_s1":
        root = _task_dir(task)
        completed = []
        for p in root.joinpath("logs").glob("*.resources.json"):
            try:
                obj = _read_json(p)
                if obj.get("status") == "completed": completed.append(float(obj.get("wall_seconds", 0.0)))
            except Exception:
                continue
        elapsed = sum(completed) + float(summary.get("wall_time_seconds", 0.0))
        remaining = 3.0 * elapsed
        estimate = (f"[estimate after canwo] measured task wall={elapsed:.1f}s; "
                    f"projected remaining for canwb/sqwo/sqwb={remaining:.1f}s "
                    f"(each at canwo task elapsed)")
        with PROGRESS.open("a",encoding="utf-8") as handle:handle.write(estimate+"\n")
        print(estimate,flush=True)
    return line


def _stage_plan():
    stages=[]
    for task in TASKS:
        stages += [f"CS_{task}_setup",f"CS_{task}_labels",f"CS_{task}_flow"]
        for step in FLOW_CHECKPOINTS:
            for seed_name in ("s0","s1"):stages.append(f"CS_{task}_E_off_{step}_{seed_name}")
        for round_id in (1,2):
            stages.append(f"CS_{task}_collect_{round_id}")
            stages.append(f"CS_{task}_CX_L_{round_id}")
            stages.append(f"CS_{task}_F_{round_id}")
            for seed_name in ("s0","s1"):stages.append(f"CS_{task}_E_r{round_id}_{seed_name}")
    stages.append("CS_report")
    return stages


def _full_e_stage_plan():
    stages = ["CSF_canwo_labels", "CSF_canwo_flow"]
    for step in FLOW_CHECKPOINTS:
        for seed_name in ("s0", "s1"):
            stages.append(f"CSF_canwo_E_off_{step}_{seed_name}")
    def add_online(task):
        for round_id in (1, 2):
            stages.append(f"CSF_{task}_collect_{round_id}")
            stages.append(f"CSF_{task}_CX_L_{round_id}")
            stages.append(f"CSF_{task}_F_{round_id}")
            for seed_name in ("s0", "s1"):
                stages.append(f"CSF_{task}_E_r{round_id}_{seed_name}")
    add_online("canwo")
    for task in ("canwb", "sqwo", "sqwb"):
        stages.extend((f"CSF_{task}_setup", f"CSF_{task}_labels", f"CSF_{task}_flow"))
        for step in FLOW_CHECKPOINTS:
            for seed_name in ("s0", "s1"):
                stages.append(f"CSF_{task}_E_off_{step}_{seed_name}")
        add_online(task)
    stages.append("CSF_report")
    stages.extend(("DSQ_diag", "DSQ_eval_old_s0", "DSQ_eval_old_s1"))
    return stages


def _stage_root(stage):
    if stage.startswith("DSQ_"):
        return _full_e_dir("sqwo")
    if stage == "CSF_report":
        return BASE
    if stage.startswith("CSF_"):
        task = stage.split("_")[1]
        return _full_e_dir(task)
    if stage == "CS_report":
        return BASE
    return _task_dir(stage.split("_")[1])


def _stage_output(stage):
    if stage == "DSQ_diag":return _full_e_dir("sqwo")/"diag/summary.json"
    if stage in ("DSQ_eval_old_s0", "DSQ_eval_old_s1"):
        return _full_e_dir("sqwo")/f"eval_old_{stage.rsplit('_',1)[1]}/summary.json"
    if stage == "CSF_report":return FULL_CAMPAIGN_REPORT
    if stage.startswith("CSF_"):
        import re
        match = re.fullmatch(r"CSF_(canwo|canwb|sqwo|sqwb)_(.+)", stage)
        if match is None: raise ValueError(stage)
        task, suffix = match.groups()
        root = _full_e_dir(task)
        if suffix == "setup": return root/"setup.json"
        if suffix == "labels": return root/"labels/summary.json"
        if suffix == "flow": return root/"flow/summary.json"
        m=re.fullmatch(r"E_off_(\d+)_(s[01])",suffix)
        if m: return root/f"eval/off_{m.group(1)}_{m.group(2)}/summary.json"
        m=re.fullmatch(r"collect_([12])",suffix)
        if m: return root/f"online/round_{m.group(1)}/collection/summary.json"
        m=re.fullmatch(r"CX_L_([12])",suffix)
        if m: return root/f"online/round_{m.group(1)}/labels/summary.json"
        m=re.fullmatch(r"F_([12])",suffix)
        if m: return root/f"online/round_{m.group(1)}/flow/summary.json"
        m=re.fullmatch(r"E_r([12])_(s[01])",suffix)
        if m: return root/f"online/round_{m.group(1)}/eval_{m.group(2)}/summary.json"
        raise ValueError(stage)
    if stage=="CS_report":return REPORT
    if stage == LEGACY_FLOW_STAGE:
        return _task_dir("canwo") / "diagnostics/previous_flow_s1/summary.json"
    if stage == PATH_DIAG_STAGE:
        return _task_dir("canwo") / "diagnostics/path_comparison.json"
    parts=stage.split("_")
    task=parts[1]
    root=_task_dir(task)
    if stage.endswith("_setup"):return root/"setup.json"
    if stage.endswith("_labels"):return root/"labels/summary.json"
    if stage.endswith("_flow"):return root/"flow/summary.json"
    if "_E_off_" in stage:
        import re
        m=re.search(r"_E_off_(\d+)_(s\d)$",stage);return root/f"eval/off_{m.group(1)}_{m.group(2)}/summary.json"
    if "_collect_" in stage:
        r=int(parts[-1]);return root/f"online/round_{r}/collection/summary.json"
    if "_CX_L_" in stage:return root/f"online/round_{parts[-1]}/labels/summary.json"
    if "_F_" in stage:return root/f"online/round_{parts[-1]}/flow/summary.json"
    if "_E_r" in stage:
        r=stage.split("_E_r",1)[1][0];seed=stage[-2:];return root/f"online/round_{r}/eval_{seed}/summary.json"
    raise ValueError(stage)


def _completed(stage):
    result=_stage_root(stage)/"logs"/f"{stage}.result.json" if stage not in ("CS_report","CSF_report") else None
    output=_stage_output(stage)
    if not output.exists():return False
    if stage in ("CS_report","CSF_report"):return True
    if result is None or not result.exists():return False
    try:return _read_json(result).get("status")=="completed"
    except Exception:return False


class MemoryLimitExceeded(RuntimeError):
    pass


class TreeMemoryWatch:
    def __init__(self, stage, memory_max):
        self.stage = str(stage)
        self.memory_max = int(memory_max)
        self.threshold = int(self.memory_max * 0.8)
        self.peak_pss = 0
        self.peak_rss = 0
        self.exceeded = False
        self.stop_event = threading.Event()
        self.thread = None

    def _sample(self):
        import psutil
        try:
            root = psutil.Process(os.getpid())
            processes = [root, *root.children(recursive=True)]
        except psutil.Error:
            processes = []
        pss = rss = 0
        for process in processes:
            try:
                info = process.memory_full_info()
                pss += int(getattr(info, "pss", info.rss))
                rss += int(info.rss)
            except psutil.Error:
                continue
        self.peak_pss = max(self.peak_pss, pss)
        self.peak_rss = max(self.peak_rss, rss)
        if pss > self.threshold and not self.exceeded:
            self.exceeded = True
            log_dir = _stage_root(self.stage) / "logs"
            _write_json(log_dir /
                        f"{self.stage}.memory_abort.json", {
                "stage": self.stage, "MemoryMax_bytes": self.memory_max,
                "threshold_bytes": self.threshold, "pss_bytes": pss, "rss_bytes": rss,
                "time_unix": time.time(), "action": "SIGUSR1"})
            os.kill(os.getpid(), signal.SIGUSR1)

    def start(self):
        if self.memory_max <= 0:
            return
        def loop():
            while not self.stop_event.is_set():
                self._sample()
                self.stop_event.wait(1.0)
        self.thread = threading.Thread(target=loop, name="v21pm-cs-memory-watch", daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
            self._sample()
        return {"maximum_pss_bytes": self.peak_pss, "maximum_rss_bytes": self.peak_rss,
                "threshold_bytes": self.threshold, "exceeded": self.exceeded}


def _handle_memory_signal(_signum, _frame):
    raise MemoryLimitExceeded("process-tree PSS crossed 80% of MemoryMax")


def _dispatch(stage):
    if stage == "DSQ_diag":return _sqwo_full_e_diagnostic()
    if stage.startswith("DSQ_eval_old_"):return _sqwo_eval_old_one(stage)
    if stage == "CSF_canwo_labels":
        return labels("canwo", "full", output_dir=FULL_E_BASE/"labels",
            constants_path=BASE/"canwo/pf_constants.json", compare_short=True)
    if stage == "CSF_canwo_flow":
        return _fit_flow("canwo", 0, output_dir=FULL_E_BASE)
    if stage == "CSF_report":
        return create_full_campaign_report()
    if stage.startswith("CSF_"):
        parts = stage.split("_", 2)
        task, suffix = parts[1], parts[2]
        root = _full_e_dir(task)
        if suffix == "setup":
            return setup(task, output_dir=root)
        if suffix == "labels":
            return labels(task, "full", output_dir=root/"labels",
                constants_path=_full_e_constants_path(task), include_full_diagnostics=True)
        if suffix == "flow":
            return _fit_flow(task, 0, output_dir=root)
        if suffix.startswith("E_off_"):
            return _eval_full_e_one(stage)
        if suffix.startswith("collect_"):
            return _collect_full_e(stage)
        if suffix.startswith("CX_L_"):
            round_id=int(suffix.rsplit("_",1)[1])
            return crossing_labels(task, round_id, output_dir=root,
                constants_path=_full_e_constants_path(task))
        if suffix.startswith("F_"):
            round_id=int(suffix.rsplit("_",1)[1])
            return finetune(task, round_id, output_dir=root)
        if suffix.startswith("E_r"):
            return _eval_full_e_online_one(stage)
        raise ValueError(f"unknown full-E stage: {stage}")
    if stage=="CS_report":return create_report()
    if stage == LEGACY_FLOW_STAGE:return _eval_previous_canwo_flow()
    if stage == PATH_DIAG_STAGE:return _compare_canwo_paths()
    task=stage.split("_")[1]
    if stage.endswith("_setup"):return setup(task)
    if stage.endswith("_labels"):return labels(task)
    if stage.endswith("_flow"):return _fit_flow(task,0)
    if "_E_off_" in stage:return _eval_one(task,stage)
    if "_collect_" in stage:return collect(task,int(stage.rsplit("_",1)[1]))
    if "_CX_L_" in stage:return crossing_labels(task,int(stage.rsplit("_",1)[1]))
    if "_F_" in stage:return finetune(task,int(stage.rsplit("_",1)[1]))
    if "_E_r" in stage:return _eval_one(task,stage)
    raise ValueError(f"unknown stage: {stage}")


def _run_stage(stage):
    import traceback
    out=_stage_root(stage)
    logs=out/"logs";logs.mkdir(parents=True,exist_ok=True)
    result_path=logs/f"{stage}.result.json"
    resource_path=logs/f"{stage}.resources.json"
    if _completed(stage):
        print(json.dumps({"stage":stage,"status":"completed","skipped":True},ensure_ascii=False),flush=True)
        return 0
    if result_path.is_file():
        previous=logs/f"{stage}.result.previous.{time.strftime('%Y%m%d%H%M%S')}.json"
        result_path.replace(previous)
    started=time.perf_counter()
    memory_max=int(os.environ.get("V21PM_CS_MEMORY_MAX","0"))
    watcher=TreeMemoryWatch(stage,memory_max)
    old_handler=signal.signal(signal.SIGUSR1,_handle_memory_signal)
    watcher.start()
    try:
        value=_dispatch(stage)
        memory=watcher.close()
        result={"stage":stage,"status":"completed","wall_seconds":time.perf_counter()-started,
                "value":value,"completed_at":time.time(),"memory":memory,
                "MemoryMax_bytes":memory_max,"workers":int(os.environ.get("V21PM_CS_WORKERS","1"))}
        _write_json(result_path,result)
        _write_json(resource_path,{"stage":stage,"status":"completed","wall_seconds":result["wall_seconds"],
            "MemoryMax_bytes":memory_max,"workers":result["workers"],**memory})
        if stage == "CS_report":
            _finalize_report_resource_table()
        elif stage == "CSF_report":
            _finalize_campaign_report_resource_table()
        print(json.dumps({"stage":stage,"status":"completed","wall_seconds":result["wall_seconds"]},ensure_ascii=False),flush=True)
        return 0
    except BaseException as exc:
        memory=watcher.close()
        result={"stage":stage,"status":"failed","wall_seconds":time.perf_counter()-started,
                "error_type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc(),
                "memory":memory,"MemoryMax_bytes":memory_max}
        _write_json(result_path,result)
        _write_json(resource_path,{"stage":stage,"status":"failed","wall_seconds":result["wall_seconds"],
            "MemoryMax_bytes":memory_max,**memory})
        print(json.dumps(result,ensure_ascii=False),file=sys.stderr,flush=True)
        return 1
    finally:
        signal.signal(signal.SIGUSR1,old_handler)


def _resource_table_markdown():
    lines=["| 단계 | MemoryMax (bytes) | W | wall (s) | episode/s | max PSS (bytes) | max RSS (bytes) | 종료 코드 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    entries=[]
    for task in (*TASKS, "report"):
        log_dir=(_task_dir(task)/"logs") if task != "report" else BASE/"logs"
        if not log_dir.is_dir(): continue
        for p in log_dir.glob("*.resources.json"):
            try: item=_read_json(p)
            except Exception: continue
            if item.get("status") not in ("completed","failed"): continue
            stage=item.get("stage",p.name.removesuffix(".resources.json"))
            result_path=log_dir/f"{stage}.result.json"
            result=_read_json(result_path) if result_path.is_file() else {}
            value=result.get("value",{}) if isinstance(result.get("value",{}),dict) else {}
            lines.append(f"| {stage} | {item.get('MemoryMax_bytes','—')} | {item.get('workers','—')} | {item.get('wall_seconds','—')} | {value.get('episodes_per_second','—')} | {item.get('maximum_pss_bytes','—')} | {item.get('maximum_rss_bytes','—')} | {0 if item.get('status')=='completed' else 1} |")
            entries.append(stage)
    if not entries: lines.append("| — | — | — | — | — | — | — | — |")
    return lines


def _full_e_resource_table_markdown():
    lines=["| 단계 | MemoryMax (bytes) | W | wall (s) | episode/s | max PSS (bytes) | max RSS (bytes) | 종료 코드 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    log_dir=FULL_E_BASE/"logs"
    if not log_dir.is_dir():
        return lines+["| — | — | — | — | — | — | — | — |"]
    entries=[]
    for p in sorted(log_dir.glob("*.resources.json")):
        try: item=_read_json(p)
        except Exception: continue
        if item.get("status") not in ("completed","failed"): continue
        stage=item.get("stage",p.name.removesuffix(".resources.json"))
        result_path=log_dir/f"{stage}.result.json"
        result=_read_json(result_path) if result_path.is_file() else {}
        value=result.get("value",{}) if isinstance(result.get("value",{}),dict) else {}
        lines.append(f"| {stage} | {item.get('MemoryMax_bytes','—')} | {item.get('workers','—')} | {item.get('wall_seconds','—')} | {value.get('episodes_per_second','—')} | {item.get('maximum_pss_bytes','—')} | {item.get('maximum_rss_bytes','—')} | {0 if item.get('status')=='completed' else 1} |")
        entries.append(stage)
    if not entries: lines.append("| — | — | — | — | — | — | — | — |")
    return lines


def _finalize_full_e_report_resource_table():
    text=FULL_E_REPORT.read_text(encoding="utf-8")
    marker="<!-- CSF_RESOURCE_TABLE -->"
    if marker in text:
        text=text.replace(marker,"\n".join(_full_e_resource_table_markdown()))
        FULL_E_REPORT.write_text(text,encoding="utf-8")


def _campaign_resource_table_markdown():
    lines=["| 단계 | MemoryMax (bytes) | W | wall (s) | episode/s | max PSS (bytes) | max RSS (bytes) | 종료 코드 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    entries=[]
    for task in TASKS:
        log_dir=_full_e_dir(task)/"logs"
        if not log_dir.is_dir(): continue
        for p in sorted(log_dir.glob("*.resources.json")):
            try: item=_read_json(p)
            except Exception: continue
            if item.get("status") not in ("completed","failed"): continue
            stage=item.get("stage",p.name.removesuffix(".resources.json"))
            result_path=log_dir/f"{stage}.result.json"
            result=_read_json(result_path) if result_path.is_file() else {}
            value=result.get("value",{}) if isinstance(result.get("value",{}),dict) else {}
            lines.append(f"| {stage} | {item.get('MemoryMax_bytes','—')} | {item.get('workers','—')} | {item.get('wall_seconds','—')} | {value.get('episodes_per_second','—')} | {item.get('maximum_pss_bytes','—')} | {item.get('maximum_rss_bytes','—')} | {0 if item.get('status')=='completed' else 1} |")
            entries.append(stage)
    report_logs=BASE/"logs"
    if report_logs.is_dir():
        for p in sorted(report_logs.glob("CSF_report*.resources.json")):
            try: item=_read_json(p)
            except Exception: continue
            if item.get("status") not in ("completed","failed"): continue
            stage=item.get("stage",p.name.removesuffix(".resources.json"))
            lines.append(f"| {stage} | {item.get('MemoryMax_bytes','—')} | {item.get('workers','—')} | {item.get('wall_seconds','—')} | — | {item.get('maximum_pss_bytes','—')} | {item.get('maximum_rss_bytes','—')} | {0 if item.get('status')=='completed' else 1} |")
            entries.append(stage)
    if not entries: lines.append("| — | — | — | — | — | — | — | — |")
    return lines


def _finalize_campaign_report_resource_table():
    text=FULL_CAMPAIGN_REPORT.read_text(encoding="utf-8")
    marker="<!-- CSF_CAMPAIGN_RESOURCE_TABLE -->"
    if marker in text:
        text=text.replace(marker,"\n".join(_campaign_resource_table_markdown()))
        FULL_CAMPAIGN_REPORT.write_text(text,encoding="utf-8")


def _finalize_report_resource_table():
    text=REPORT.read_text(encoding="utf-8")
    marker="<!-- CS_RESOURCE_TABLE -->"
    if marker in text:
        text=text.replace(marker,"\n".join(_resource_table_markdown()))
        REPORT.write_text(text,encoding="utf-8")


def create_report():
    import numpy as np
    import subprocess
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    source_refs={
        "canwo":{"offline":"46/50 (92%)","online":"42/50 (84%)","files":"docs/reports/v2.1gf_can_online.md; docs/reports/v2.1gf_can2_online.md"},
        "canwb":{"offline":"38/50 (76%)","online":"48/50 (96%)","files":"docs/reports/v2.1gf_can_online.md; docs/reports/v2.1gf_can4_wb20_online.md"},
        "sqwo":{"offline":"44/50 (88%)","online":"42/50 (84%)","files":"docs/reports/v2.1gf_o_online.md"},
        "sqwb":{"offline":"45/50 (90%)","online":"49/50 (98%)","files":"docs/reports/v2.1gf_wb_online.md"},
    }
    def read_summary(path): return _read_json(path) if path.is_file() else {}
    lines=["# Graph Critic v2.1pm-cs", "", "## 1. 요약 표", "",
      "| 데이터 | 오프라인 100k–300k 평균 (%/100) | 오프라인 최고 (step, %/100) | 온라인 π₁ (%/100) | 온라인 π₂ (%/100) | v2.1gf 오프라인 최고 | v2.1gf 온라인 마지막 | 출처 파일 |",
      "|---|---:|---:|---:|---:|---:|---:|---|"]
    commit_lines=subprocess.run(["git","log","--format=%h %s","origin/v2.1oc..HEAD"],cwd=ROOT,text=True,capture_output=True,check=False).stdout.splitlines()
    for task in TASKS:
        root=_task_dir(task);off=[]
        for step in FLOW_CHECKPOINTS[1:]:
            a=read_summary(root/f"eval/off_{step}_s0/summary.json");b=read_summary(root/f"eval/off_{step}_s1/summary.json")
            if a and b: off.append((step,int(a.get("successes",0))+int(b.get("successes",0))))
        avg=float(np.mean([count for _,count in off])) if len(off)==5 else None
        best=max(off,key=lambda item:(item[1],item[0])) if off else (None,None)
        online=[]
        for r in (1,2):
            a=read_summary(root/f"online/round_{r}/eval_s0/summary.json");b=read_summary(root/f"online/round_{r}/eval_s1/summary.json")
            online.append(int(a.get("successes",0))+int(b.get("successes",0)) if a and b else None)
        ref=source_refs[task]
        lines.append(f"| {task} | {avg if avg is not None else '—'} | {best[1] if best[1] is not None else '—'} ({best[0]}) | {online[0] if online[0] is not None else '—'} | {online[1] if online[1] is not None else '—'} | {ref['offline']} | {ref['online']} | {ref['files']} |")
        lines += ["",f"### {task}: 재사용 입력 경로와 해시","",f"source=`{_cfg(task)['source']}`; reported source=`{_cfg(task)['reported_source']}`; subset=`{_cfg(task)['subset']}`; cost=`{_cfg(task)['cost']}`."]
        setup=read_summary(root/"setup.json")
        lines.append("SHA-256: `"+json.dumps(setup.get("source_hashes",{}),ensure_ascii=False,sort_keys=True)+"`")
        lines += ["",f"### {task}: offline checkpoints","",
          "| checkpoint | s0 /50 (p50) | s1 /50 (p50) | 합산 /100 |","|---:|---:|---:|---:|"]
        for step in FLOW_CHECKPOINTS:
            cells=[];count=0;complete=True
            for seedset in ("s0","s1"):
                sm=read_summary(root/f"eval/off_{step}_{seedset}/summary.json")
                if not sm:complete=False;cells.append("—");continue
                successes=int(sm.get("successes",0));count+=successes
                cells.append(f"{successes}/50 ({sm.get('success_length_p50')})")
            lines.append(f"| {step} | {cells[0]} | {cells[1]} | {count if complete else '—'}/100 |")
        constants=setup.get("constants",{});labels=read_summary(root/"labels/summary.json");flow=read_summary(root/"flow/summary.json")
        lines += ["",f"### {task}: constants, labels, flow","",
          f"τ={constants.get('tau')}; κ={constants.get('kappa')}; κ_z={constants.get('kappa_z')}; ρ={constants.get('rho')}; ε={constants.get('epsilon')}; K={constants.get('K')}; σ={constants.get('centering_sigma')}; perturb_scale={constants.get('perturb_scale')}; calibration={json.dumps(constants.get('perturb_calibration'),ensure_ascii=False)}.",
          f"labels variants={json.dumps(labels.get('variants'),ensure_ascii=False)}.",
          f"offline flow MSE={json.dumps(flow.get('mse_every_10000'),ensure_ascii=False)}.",
          "",f"### {task}: online","",
          "| round | 수집 성공/50 | 실패 에피소드 | 이탈 지점 | 교차 상태 | 통과 | 학습 행 | N_on | f | 실제 온라인 비율 | 평균 반복 | P_max | R_max | π_r 평가 성공 /100 |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in (1,2):
            col=read_summary(root/f"online/round_{r}/collection/summary.json");cx=read_summary(root/f"online/round_{r}/labels/summary.json");ft=read_summary(root/f"online/round_{r}/flow/summary.json")
            a=read_summary(root/f"online/round_{r}/eval_s0/summary.json");b=read_summary(root/f"online/round_{r}/eval_s1/summary.json")
            ev=(int(a.get("successes",0))+int(b.get("successes",0))) if a and b else None
            lines.append(f"| {r} | {col.get('successes','—')}/50 | {cx.get('failed_episodes','—')} | {cx.get('departure_points','—')} | {cx.get('crossing_states','—')} | {cx.get('accepted_states','—')} | {cx.get('training_rows','—')} | {ft.get('N_on','—')} | {ft.get('f','—')} | {ft.get('actual_online_fraction','—')} | {ft.get('mean_online_row_repetitions','—')} | {cx.get('P_max','—')} | {cx.get('R_max','—')} | {ev if ev is not None else '—'}/100 |")
        lines += ["",f"### {task}: decision diagnostics","",
          "| stage | empty E fraction | |E| p50 | coherence p50 | gripper sign changes | episodes/s |","|---|---:|---:|---:|---:|---:|"]
        diagnostics=[]
        for step in FLOW_CHECKPOINTS:
            for seedset in ("s0","s1"):diagnostics.append((f"offline {step} {seedset}",root/f"eval/off_{step}_{seedset}/summary.json"))
        for r in (1,2):
            diagnostics.append((f"collect {r}",root/f"online/round_{r}/collection/summary.json"))
            for seedset in ("s0","s1"):diagnostics.append((f"online {r} {seedset}",root/f"online/round_{r}/eval_{seedset}/summary.json"))
        for label,path in diagnostics:
            sm=read_summary(path)
            if sm: lines.append(f"| {label} | {sm.get('empty_rate','—')} | {sm.get('eligible_p50','—')} | {sm.get('coherence_p50','—')} | {sm.get('gripper_sign_change_fraction','—')} | {sm.get('episodes_per_second','—')} |")
    lines += ["", "## 자원 (각 단계; /usr/bin/time -v 상세는 attempt log)", "", "<!-- CS_RESOURCE_TABLE -->", "",
      "## 커밋 목록", ""]
    lines.extend([f"- `{entry}`" for entry in commit_lines] or ["- 구현 커밋이 아직 기록되지 않음"])
    lines.append("- `Report v2.1pm-cs` (이 보고서 커밋)")
    lines += ["", "## push 명령", "", "push는 실행하지 않았다.",
      "```bash", "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc", "```", ""]
    REPORT.write_text("\n".join(lines),encoding="utf-8")
    return {"report":str(REPORT),"completed":True}


def create_full_e_report():
    import numpy as np
    import subprocess
    FULL_E_REPORT.parent.mkdir(parents=True, exist_ok=True)
    def read_summary(path):
        return _read_json(path) if path.is_file() else {}
    short_counts={50_000:41,100_000:40,150_000:38,200_000:44,250_000:35,300_000:42}
    full_rows=[]
    for step in FLOW_CHECKPOINTS:
        s0=read_summary(FULL_E_BASE/f"eval/off_{step}_s0/summary.json")
        s1=read_summary(FULL_E_BASE/f"eval/off_{step}_s1/summary.json")
        full_rows.append((step,s0,s1))
    avg_values=[int(a.get("successes",0))+int(b.get("successes",0)) for step,a,b in full_rows[1:] if a and b]
    avg=float(np.mean(avg_values)) if len(avg_values)==5 else None
    short_avg=float(np.mean([short_counts[s] for s in FLOW_CHECKPOINTS[1:]]))
    short_best=max(((s,short_counts[s]) for s in FLOW_CHECKPOINTS[1:]),key=lambda x:(x[1],x[0]))
    best=max(((step,int(a.get("successes",0))+int(b.get("successes",0)))
              for step,a,b in full_rows[1:] if a and b),key=lambda x:(x[1],x[0]),default=(None,None))
    labels=read_summary(FULL_E_BASE/"labels/summary.json")
    flow=read_summary(FULL_E_BASE/"flow/summary.json")
    resources=subprocess.run(["git","log","--format=%h %s","-1"],cwd=ROOT,text=True,capture_output=True,check=False).stdout.strip()
    lines=["# Graph Critic v2.1pm-cs Can WO20 full-E 확인", "",
        "## 1. 평가 결과", "",
        "| checkpoint | short 합산 /100 | full s0 /50 (p50) | full s1 /50 (p50) | full 합산 /100 |",
        "|---:|---:|---:|---:|---:|"]
    for step,s0,s1 in full_rows:
        complete=bool(s0 and s1)
        total=int(s0.get("successes",0))+int(s1.get("successes",0)) if complete else None
        lines.append(f"| {step} | {short_counts[step]} | {s0.get('successes','—')}/50 ({s0.get('success_length_p50','—')}) | {s1.get('successes','—')}/50 ({s1.get('success_length_p50','—')}) | {total if total is not None else '—'}/100 |")
    lines += [f"| 100k–300k 평균 | {short_avg:.1f} | — | — | {avg if avg is not None else '—'} |",
        f"| 최고 (100k–300k) | {short_best[1]} ({short_best[0]}) | — | — | {best[1] if best[1] is not None else '—'}/100 ({best[0]}) |",
        "", "참고: v2.1gf-can flow, seed 1000–1049: 41/50, 성공 길이 p50=146.",
        "", "## 2. 라벨 후보 반경 비교 (variant 0)", "",
        "| 후보 반경 | valid 비율 | 최근접 대체 비율 | 후보 수 p50 | MAP 슬롯 비율 | w_MAP p50 | 최대 가중 목표 κd p50 | p90 | C 이득 p50 | p90 | C 이득 > 0 비율 | 다른 시연 행 비율 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    comparison=labels.get("radius_comparison",{})
    for name,label in (("short","short"),("full","full")):
        m=comparison.get(name,{})
        kd=m.get("max_weight_goal_kappa_d_p50_p90",[None,None]);gain=m.get("C_gain_p50_p90",[None,None])
        lines.append(f"| {label} | {m.get('valid_fraction','—')} | {m.get('nearest_replacement_fraction','—')} | {m.get('candidate_count_p50','—')} | {m.get('MAP_slot_fraction','—')} | {m.get('w_MAP_p50','—')} | {kd[0] if len(kd)>0 else '—'} | {kd[1] if len(kd)>1 else '—'} | {gain[0] if len(gain)>0 else '—'} | {gain[1] if len(gain)>1 else '—'} | {m.get('C_gain_positive_fraction','—')} | {m.get('max_weight_goal_other_demo_fraction','—')} |")
    lines += ["", "## 3. Flow MSE", "", "| step | MSE |", "|---:|---:|"]
    for item in flow.get("mse_every_10000",[]):
        lines.append(f"| {item.get('step')} | {item.get('mse')} |")
    lines += ["", f"devices={json.dumps(flow.get('devices',[]),ensure_ascii=False)}; checkpoint sha256={json.dumps(flow.get('checkpoints',{}),sort_keys=True)}.",
        "", "## 4. 단계별 자원", "", "<!-- CSF_RESOURCE_TABLE -->", "",
        "## 5. 산출물 및 커밋", "", f"산출물: `{FULL_E_BASE}`.",
        f"코드 커밋: `{resources}`.", "보고서 커밋: 이 보고서를 포함하는 커밋.",
        "", "## push 명령", "", "push는 실행하지 않았다.",
        "```bash", "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc", "```", ""]
    FULL_E_REPORT.write_text("\n".join(lines),encoding="utf-8")
    return {"report":str(FULL_E_REPORT),"completed":True}


def create_full_campaign_report():
    import json as json_module
    import subprocess
    import numpy as np
    FULL_CAMPAIGN_REPORT.parent.mkdir(parents=True, exist_ok=True)
    def read_summary(path):
        return _read_json(path) if Path(path).is_file() else {}
    def pct_count(count, denom=100):
        return "—" if count is None else f"{count}/{denom} ({100.0*count/denom:.1f}%)"
    def full_root(task):
        return _full_e_dir(task)
    source_refs={
        "canwo":{"offline":"46/50 (92%)","online":"42/50 (84%)",
            "files":"docs/reports/v2.1gf_can_online.md; docs/reports/v2.1gf_can2_online.md"},
        "canwb":{"offline":"38/50 (76%)","online":"48/50 (96%)",
            "files":"docs/reports/v2.1gf_can_online.md; docs/reports/v2.1gf_can4_wb20_online.md"},
        "sqwo":{"offline":"44/50 (88%)","online":"42/50 (84%)",
            "files":"docs/reports/v2.1gf_o_online.md"},
        "sqwb":{"offline":"45/50 (90%)","online":"49/50 (98%)",
            "files":"docs/reports/v2.1gf_wb_online.md"},
    }
    lines=["# Graph Critic v2.1pm-cs full-E — Can WO/ WB, Square WO/WB", "",
      "## 1. 요약", "",
      "| 데이터 | 오프라인 100k–300k 평균 | 오프라인 최고 (step) | 온라인 π₁ /100 | 온라인 π₂ /100 | 기존 v2.1gf 오프라인 최고 | 기존 온라인 마지막 | 기존 출처 |",
      "|---|---:|---:|---:|---:|---:|---:|---|"]
    for task in TASKS:
        root=full_root(task)
        offline=[]
        for step in FLOW_CHECKPOINTS[1:]:
            s0=read_summary(root/f"eval/off_{step}_s0/summary.json")
            s1=read_summary(root/f"eval/off_{step}_s1/summary.json")
            if s0 and s1: offline.append((step,int(s0.get("successes",0))+int(s1.get("successes",0))))
        off_avg=float(np.mean([v for _,v in offline])) if len(offline)==5 else None
        off_best=max(offline,key=lambda x:(x[1],x[0])) if offline else (None,None)
        online=[]
        for round_id in (1,2):
            s0=read_summary(root/f"online/round_{round_id}/eval_s0/summary.json")
            s1=read_summary(root/f"online/round_{round_id}/eval_s1/summary.json")
            online.append(int(s0.get("successes",0))+int(s1.get("successes",0)) if s0 and s1 else None)
        ref=source_refs[task]
        lines.append(f"| {task} | {off_avg:.1f}% | {pct_count(off_best[1])} ({off_best[0]}) | {pct_count(online[0])} | {pct_count(online[1])} | {ref['offline']} | {ref['online']} | {ref['files']} |"
            if off_avg is not None else
            f"| {task} | — | — | {pct_count(online[0])} | {pct_count(online[1])} | {ref['offline']} | {ref['online']} | {ref['files']} |")
    for task in TASKS:
        root=full_root(task)
        lines += ["",f"## 2. {task}: checkpoint별 평가", "",
            "| checkpoint | s0 /50 (p50) | s1 /50 (p50) | 합산 /100 |",
            "|---:|---:|---:|---:|"]
        for step in FLOW_CHECKPOINTS:
            s0=read_summary(root/f"eval/off_{step}_s0/summary.json")
            s1=read_summary(root/f"eval/off_{step}_s1/summary.json")
            total=int(s0.get("successes",0))+int(s1.get("successes",0)) if s0 and s1 else None
            lines.append(f"| {step} | {s0.get('successes','—')}/50 ({s0.get('success_length_p50','—')}) | {s1.get('successes','—')}/50 ({s1.get('success_length_p50','—')}) | {pct_count(total)} |")
        setup_path=(_task_dir(task)/"setup.json") if task=="canwo" else root/"setup.json"
        setup=read_summary(setup_path); constants=setup.get("constants",{})
        label_summary=read_summary(root/"labels/summary.json")
        if task=="canwo":
            label_metrics=label_summary.get("radius_comparison",{}).get("full",{})
        else:
            label_metrics=label_summary.get("candidate_radius_diagnostics",{})
        kappa_d=label_metrics.get("max_weight_goal_kappa_d_p50_p90",[None,None])
        gain=label_metrics.get("C_gain_p50_p90",[None,None])
        lines += ["",f"### {task}: 상수와 라벨", "",
            f"τ={constants.get('tau')}; κ={constants.get('kappa')}; κ_z={constants.get('kappa_z')}; perturb_scale={constants.get('perturb_scale')}; perturb_calibration={json_module.dumps(constants.get('perturb_calibration'),ensure_ascii=False)}.",
            "",
            "| valid 비율 | 최근접 대체 비율 | 후보 수 p50 | MAP 슬롯 비율 | w_MAP p50 | 최대 가중 목표 κd p50 | C 이득 p50 | 다른 시연 행 비율 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        lines.append(f"| {label_metrics.get('valid_fraction','—')} | {label_metrics.get('nearest_replacement_fraction','—')} | {label_metrics.get('candidate_count_p50','—')} | {label_metrics.get('MAP_slot_fraction','—')} | {label_metrics.get('w_MAP_p50','—')} | {kappa_d[0] if kappa_d else '—'} | {gain[0] if gain else '—'} | {label_metrics.get('max_weight_goal_other_demo_fraction','—')} |")
        flow=read_summary(root/"flow/summary.json")
        lines += ["",f"Flow devices={json_module.dumps(flow.get('devices',[]))}; checkpoint sha256={json_module.dumps(flow.get('checkpoints',{}),sort_keys=True)}.",
            "Flow MSE(step:value): `"+json_module.dumps(flow.get("mse_every_10000",[]),separators=(",",":"))+"`.",
            "",f"### {task}: 온라인 라운드", "",
            "| round | 수집 성공/50 | 실패 에피소드 | 이탈 지점 | 교차 상태 | 통과 | 학습 행 | N_on | f | 실제 온라인 비율 | 평균 반복 | P_max | R_max | 평가 /100 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for round_id in (1,2):
            collection=read_summary(root/f"online/round_{round_id}/collection/summary.json")
            crossing=read_summary(root/f"online/round_{round_id}/labels/summary.json")
            finetune=read_summary(root/f"online/round_{round_id}/flow/summary.json")
            s0=read_summary(root/f"online/round_{round_id}/eval_s0/summary.json")
            s1=read_summary(root/f"online/round_{round_id}/eval_s1/summary.json")
            total=int(s0.get("successes",0))+int(s1.get("successes",0)) if s0 and s1 else None
            lines.append(f"| {round_id} | {collection.get('successes','—')}/50 | {crossing.get('failed_episodes','—')} | {crossing.get('departure_points','—')} | {crossing.get('crossing_states','—')} | {crossing.get('accepted_states','—')} | {crossing.get('training_rows','—')} | {finetune.get('N_on','—')} | {finetune.get('f','—')} | {finetune.get('actual_online_fraction','—')} | {finetune.get('mean_online_row_repetitions','—')} | {crossing.get('P_max','—')} | {crossing.get('R_max','—')} | {pct_count(total)} |")
        lines += ["",f"### {task}: 결정 진단", "",
            "| stage | empty E 비율 | |E| p50 | coherence p50 | gripper sign change | episodes/s |",
            "|---|---:|---:|---:|---:|---:|"]
        for step in FLOW_CHECKPOINTS:
            for seedset in ("s0","s1"):
                sm=read_summary(root/f"eval/off_{step}_{seedset}/summary.json")
                if sm: lines.append(f"| offline {step} {seedset} | {sm.get('empty_rate','—')} | {sm.get('eligible_p50','—')} | {sm.get('coherence_p50','—')} | {sm.get('gripper_sign_change_fraction','—')} | {sm.get('episodes_per_second','—')} |")
        for round_id in (1,2):
            for kind,seedset in (("collection","collect"),("eval_s0","s0"),("eval_s1","s1")):
                sm=read_summary(root/f"online/round_{round_id}/{kind}/summary.json")
                if sm: lines.append(f"| round {round_id} {seedset} | {sm.get('empty_rate','—')} | {sm.get('eligible_p50','—')} | {sm.get('coherence_p50','—')} | {sm.get('gripper_sign_change_fraction','—')} | {sm.get('episodes_per_second','—')} |")
    commits=subprocess.run(["git","log","--format=%h %s","origin/v2.1oc..HEAD"],cwd=ROOT,text=True,capture_output=True,check=False).stdout.splitlines()
    lines += ["", "## 3. 단계별 자원", "", "<!-- CSF_CAMPAIGN_RESOURCE_TABLE -->", "",
        "## 4. 커밋 목록", ""]
    lines.extend([f"- `{line}`" for line in commits] or ["- 코드 변경 없음"])
    lines.append("- 보고서 커밋: 이 보고서를 포함하는 커밋.")
    lines += ["", "## push 명령", "", "push는 실행하지 않았다.",
        "```bash", "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc", "```", ""]
    FULL_CAMPAIGN_REPORT.write_text("\n".join(lines),encoding="utf-8")
    return {"report":str(FULL_CAMPAIGN_REPORT),"completed":True}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",nargs="?")
    parser.add_argument("--task",choices=TASKS)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--dry-run-full-e",action="store_true")
    parser.add_argument("--list-stages",action="store_true")
    parser.add_argument("--list-full-e-stages",action="store_true")
    parser.add_argument("--is-completed",action="store_true")
    args=parser.parse_args()
    if args.list_full_e_stages:
        for stage in _full_e_stage_plan(): print(stage)
        return 0
    if args.dry_run_full_e:
        for stage in _stage_plan():
            if stage == "CS_report":
                continue
            if _completed(stage):
                print(f"{stage}: 완료(건너뜀)")
            else:
                print(f"{stage}: 건너뜀(대체됨: full)")
        for stage in _full_e_stage_plan():
            status="완료(건너뜀)" if _completed(stage) else "실행"
            print(f"{stage}: {status}")
        return 0
    if args.list_stages:
        for stage in _stage_plan(): print(stage)
        return 0
    if args.dry_run:
        for stage in _stage_plan(): print(f"{stage}: 실행")
        return 0
    if args.is_completed:
        if not args.stage: parser.error("--is-completed requires a stage")
        return 0 if _completed(args.stage) else 1
    if not args.stage: parser.error("stage is required")
    if args.stage not in _stage_plan() and args.stage not in _full_e_stage_plan() and args.stage not in (LEGACY_FLOW_STAGE, PATH_DIAG_STAGE):
        raise SystemExit(f"unknown stage {args.stage}")
    return _run_stage(args.stage)


if __name__=="__main__":raise SystemExit(main())
