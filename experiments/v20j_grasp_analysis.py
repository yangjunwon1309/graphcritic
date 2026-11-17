#!/usr/bin/env python3
"""v2.0j observational analysis of early gripper closure on Square MH."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import psutil
from scipy.spatial import cKDTree

from graphcritic.envs.robomimic import load_robomimic_mh

OUT = ROOT / "outputs/robomimic/square_mh/v20j"
ROLLOUTS = ROOT / "outputs/robomimic/square_mh/v20i/rollouts"
GRAPH_EVAL = ROOT / "outputs/robomimic/square_mh/v20i/eval/graph_step_250000.json"
CLOSE_OPENING = 0.06
ACTION_DIM = 7
HORIZON = 5
N_CANDIDATES = 32


class ProcessTreeRSSWatch:
    """One-second RSS monitor over the Python process and its descendants."""

    def __init__(self, stage: str, cap: int, abort_json: Path, interval: float = 1.0):
        self.stage = stage
        self.cap = int(cap)
        self.threshold = int(cap * 0.8)
        self.abort_json = Path(abort_json)
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self.max_rss_bytes = 0
        self.abort_record = None
        self._stop = threading.Event()
        self._abort = threading.Event()
        self._thread = None
        self._state_count = 0
        self._queue_size = 0

    def set_counts(self, *, state_count=None, queue_size=None):
        if state_count is not None:
            self._state_count = int(state_count)
        if queue_size is not None:
            self._queue_size = int(queue_size)

    def _tree_rss(self):
        try:
            processes = [self.process, *self.process.children(recursive=True)]
        except psutil.Error:
            processes = [self.process]
        total = 0
        for process in processes:
            try:
                total += int(process.memory_info().rss)
            except psutil.Error:
                continue
        return total

    def __enter__(self):
        self.max_rss_bytes = self._tree_rss()
        self._thread = threading.Thread(target=self._poll, name="v20j-rss-watch", daemon=True)
        self._thread.start()
        return self

    def _poll(self):
        while not self._stop.wait(self.interval):
            rss = self._tree_rss()
            self.max_rss_bytes = max(self.max_rss_bytes, rss)
            if rss > self.threshold:
                self.abort_record = {
                    "stage": self.stage, "rss_bytes": rss,
                    "threshold_bytes": self.threshold, "memory_cap_bytes": self.cap,
                    "state_count": self._state_count, "queue_size": self._queue_size,
                    "timestamp_unix": time.time(), "status": "aborted_rss_over_80_percent_of_cap",
                }
                self.abort_json.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.abort_json.with_suffix(self.abort_json.suffix + ".tmp")
                tmp.write_text(json.dumps(self.abort_record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                tmp.replace(self.abort_json)
                self._abort.set()
                os.kill(os.getpid(), signal.SIGTERM)
                return

    def check(self):
        self.max_rss_bytes = max(self.max_rss_bytes, self._tree_rss())
        if self._abort.is_set():
            raise MemoryError(f"{self.stage}: process-tree RSS exceeded 80% of MemoryMax")

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 0.5)


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _quantile(values, qs=(0.1, 0.5, 0.9)):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    return [float(v) for v in np.quantile(a, qs)] if len(a) else None


def _yaw_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrapped_angle(a, b):
    return np.arctan2(np.sin(np.asarray(a) - np.asarray(b)), np.cos(np.asarray(a) - np.asarray(b)))


def _relative_features(obs: np.ndarray) -> np.ndarray:
    # The v2.0f contract stores hand-relative position at obs[9:12] and
    # relative quaternion (xyzw) at obs[12:16].
    return np.column_stack((np.asarray(obs)[..., 9:12], _yaw_xyzw(np.asarray(obs)[..., 12:16])))


def _infer_close_sign(data) -> dict:
    opening = data.observations[:, 7] - data.observations[:, 8]
    next_opening = data.next_observations[:, 7] - data.next_observations[:, 8]
    delta = next_opening - opening
    action = data.actions[:, 6].astype(np.float64)
    corr = float(np.corrcoef(action, delta)[0, 1]) if np.std(action) and np.std(delta) else 0.0
    pos = delta[action > 0]
    neg = delta[action < 0]
    # A negative correlation means positive action values close the fingers.
    close_sign = 1 if corr < 0 else -1
    if abs(corr) < 1e-8:
        close_sign = 1 if (np.mean(pos) if len(pos) else math.inf) < (np.mean(neg) if len(neg) else math.inf) else -1
    return {
        "close_sign": int(close_sign),
        "definition": "closing command iff close_sign * action[6] > 0; onset is first such transition after a non-closing transition",
        "action6_opening_delta_pearson_r": corr,
        "mean_opening_delta_when_action6_positive": float(np.mean(pos)) if len(pos) else None,
        "mean_opening_delta_when_action6_negative": float(np.mean(neg)) if len(neg) else None,
        "action6_positive_transition_count": int(np.count_nonzero(action > 0)),
        "action6_negative_transition_count": int(np.count_nonzero(action < 0)),
        "opening_delta_positive_action_p10_p50_p90": _quantile(pos),
        "opening_delta_negative_action_p10_p50_p90": _quantile(neg),
    }


def _close_start(actions: np.ndarray, close_sign: int) -> int | None:
    close = close_sign * np.asarray(actions)[:, 6] > 0.0
    hits = np.flatnonzero(close & ~np.r_[False, close[:-1]])
    return int(hits[0]) if len(hits) else None


def _rollout_root(method: str, n: int) -> Path:
    if method == "graph":
        return ROLLOUTS / "graph_checkpoint_step_250000" / f"N{n:02d}"
    return ROLLOUTS / "td_mean_step_250000" / f"N{n:02d}"


def stage_a2(watch: ProcessTreeRSSWatch) -> dict:
    """Build data LOO baseline and summarize all three sets of recorded rollouts."""
    data = load_robomimic_mh("square")
    sign = _infer_close_sign(data)
    close_sign = sign["close_sign"]
    close_rows = []
    demo_closes = {}
    for demo_id, (offset, length) in enumerate(zip(data.demo_offsets[:-1], data.demo_lengths)):
        lo, hi = int(offset), int(offset + length)
        local = _close_start(data.actions[lo:hi], close_sign)
        demo_closes[demo_id] = local
        if local is not None:
            close_rows.append(np.asarray(data.observations[lo + local], dtype=np.float64))
    if len(close_rows) < 6:
        raise RuntimeError(f"too few dataset closing states for 5-NN baseline: {len(close_rows)}")
    close_obs = np.asarray(close_rows)
    raw = _relative_features(close_obs)
    mean = np.mean(raw, axis=0)
    scale = np.std(raw, axis=0, ddof=1)
    scale[scale < 1e-8] = 1.0
    standardized = (raw - mean) / scale
    tree = cKDTree(standardized)
    loo_dist, loo_index = tree.query(standardized, k=6)
    loo_5nn = np.asarray([
        np.mean([distance for distance, neighbor in zip(distances, neighbors) if int(neighbor) != row][:5])
        for row, (distances, neighbors) in enumerate(zip(loo_dist, loo_index))
    ], dtype=np.float64)
    sorted_loo = np.sort(loo_5nn)

    conditions = (("graph", 1), ("graph", 32), ("td", 32))
    summaries = {}
    compact_rows = []
    for method, n in conditions:
        path = _rollout_root(method, n)
        eval_path = ROOT / f"outputs/robomimic/square_mh/v20i/eval/{method}_step_250000.json"
        eval_doc = json.loads(eval_path.read_text(encoding="utf-8"))
        episode_lookup = {int(r["reset_seed"]): r for r in eval_doc["by_n"][str(n)]["episode_results"]}
        grouped = {"success": [], "failure": []}
        never_closed = 0
        for seed in range(50):
            file = path / f"seed_{seed:02d}.npz"
            with np.load(file, allow_pickle=False) as z:
                obs = np.asarray(z["observations"], dtype=np.float64)
                actions = np.asarray(z["actions"], dtype=np.float64)
                success = bool(episode_lookup[seed]["success"])
                close = _close_start(actions, close_sign)
                if close is None or close >= len(obs):
                    never_closed += 1
                    continue
                feature = _relative_features(obs[close:close + 1])
                standardized_rollout = (feature - mean) / scale
                distances, _ = tree.query(standardized_rollout, k=5)
                distance = float(np.mean(distances))
                percentile = 100.0 * float(np.searchsorted(sorted_loo, distance, side="right")) / len(sorted_loo)
                world_delta = obs[close, 16:19] - obs[close, 0:3]
                row = {
                    "seed": seed,
                    "success": success,
                    "close_start_step": close,
                    "distance_to_demo_5nn": distance,
                    "data_loo_distance_percentile": percentile,
                    "eef_object_world_distance_m": float(np.linalg.norm(world_delta)),
                }
                grouped["success" if success else "failure"].append(row)
                compact_rows.append({"condition": f"{method}_N{n}", **row})
            watch.set_counts(state_count=seed + 1, queue_size=0)
            watch.check()
            gc.collect()
        method_key = f"{method}_N{n}"
        summaries[method_key] = {
            "episodes": 50,
            "success_episodes": len(grouped["success"]),
            "failure_episodes": len(grouped["failure"]),
            "never_started_closing": never_closed,
            "by_outcome": {},
        }
        for outcome, rows in grouped.items():
            summaries[method_key]["by_outcome"][outcome] = {
                "n": len(rows),
                "distance_p50_p90": _quantile([r["distance_to_demo_5nn"] for r in rows], (0.5, 0.9)),
                "distance_percentile_over_95_fraction": (
                    float(np.mean([r["data_loo_distance_percentile"] > 95.0 for r in rows])) if rows else None
                ),
                "close_start_step_p50": float(np.median([r["close_start_step"] for r in rows])) if rows else None,
                "eef_object_world_distance_m_p50": float(np.median([r["eef_object_world_distance_m"] for r in rows])) if rows else None,
                "rows": rows,
            }
    output = {
        "schema_version": "robomimic_v20j_a2_v1",
        "task": "square",
        "closed_opening_threshold": CLOSE_OPENING,
        "gripper_command_calibration": sign,
        "dataset": {
            "dataset_id": data.dataset_id,
            "demo_count": len(data.demo_names),
            "closing_demo_count": len(close_rows),
            "close_start_frames_p10_p50_p90": _quantile([v for v in demo_closes.values() if v is not None]),
            "feature_definition": "obs[9:12] plus yaw(obs[12:16]), standardized by dataset closing-state mean and sample SD",
            "feature_mean": mean.tolist(),
            "feature_sample_sd": scale.tolist(),
            "leave_one_out_5nn_mean_distance_p10_p50_p90": _quantile(loo_5nn),
            "leave_one_out_5nn_distances": loo_5nn.tolist(),
        },
        "conditions": summaries,
    }
    _write(OUT / "a2_out_of_distribution.json", output)
    del data, close_obs, raw, standardized, tree, loo_dist, loo_5nn
    gc.collect()
    return output


def _arc_length(roll: dict, start: int, horizon: int = HORIZON) -> float | None:
    obs = roll["observations"]
    nxt = roll["next_observations"]
    end = min(start + horizon, len(obs))
    if start < 0 or end <= start:
        return None
    points = np.concatenate((obs[start:start + 1, 0:3], nxt[start:end, 0:3]), axis=0)
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def _chunk_info(chunk: np.ndarray, close_sign: int) -> dict:
    shaped = np.asarray(chunk, dtype=np.float64).reshape(HORIZON, ACTION_DIM)
    closing = close_sign * shaped[:, 6] > 0.0
    closing_steps = np.flatnonzero(closing)
    return {
        "action6_mean": float(np.mean(shaped[:, 6])),
        "closing_command_steps": int(len(closing_steps)),
        "first_closing_command_offset": int(closing_steps[0]) if len(closing_steps) else None,
        "eef_translation_action_norm_sum": float(np.sum(np.linalg.norm(shaped[:, :3], axis=1))),
    }


def stage_a1(watch: ProcessTreeRSSWatch) -> dict:
    a2 = json.loads((OUT / "a2_out_of_distribution.json").read_text(encoding="utf-8"))
    close_sign = int(a2["gripper_command_calibration"]["close_sign"])
    graph_eval = json.loads(GRAPH_EVAL.read_text(encoding="utf-8"))
    pairs = graph_eval["paired_N1_success_N32_failure_first_phase_divergence"]
    offsets = np.arange(-10, 21, dtype=np.int32)
    curve_rows = {"graph_N1": [], "graph_N32": []}
    divergence_rows = []
    for index, pair in enumerate(pairs):
        seed = int(pair["reset_seed"])
        # Both evaluations start from the same reset observation.  The first
        # decision is therefore the only guaranteed same-state comparison in
        # these independently executed N=1 and N=32 rollouts.  Later
        # phase-label divergence is a consequence of already different
        # trajectories and must not be used as the candidate-choice split.
        files = {
            "graph_N1": _rollout_root("graph", 1) / f"seed_{seed:02d}.npz",
            "graph_N32": _rollout_root("graph", 32) / f"seed_{seed:02d}.npz",
        }
        # NPZ files are opened one at a time.  Retain only the requested
        # state/action traces and the first decision summaries in memory.
        with np.load(files["graph_N1"], allow_pickle=False) as z:
            n1_initial = np.asarray(z["initial_observation"], dtype=np.float32).copy()
            n1_rel_norm = np.linalg.norm(np.asarray(z["observations"][:, 9:12], dtype=np.float32), axis=1)
            n1_rel_yaw = np.asarray([_yaw_xyzw(q) for q in z["observations"][:, 12:16]], dtype=np.float64)
            n1_next_eef = np.asarray(z["next_observations"][:, :3], dtype=np.float32).copy()
            n1_eef = np.asarray(z["observations"][:, :3], dtype=np.float32).copy()
            n1_selected = np.asarray(z["selected_chunks"][0], dtype=np.float32).copy()
            n1_start = int(z["decision_start_steps"][0])
            if n1_start != 0:
                raise RuntimeError(f"N=1 first decision does not start at reset for seed {seed}")
        with np.load(files["graph_N32"], allow_pickle=False) as z:
            n32_initial = np.asarray(z["initial_observation"], dtype=np.float32).copy()
            n32_rel_norm = np.linalg.norm(np.asarray(z["observations"][:, 9:12], dtype=np.float32), axis=1)
            n32_rel_yaw = np.asarray([_yaw_xyzw(q) for q in z["observations"][:, 12:16]], dtype=np.float64)
            n32_next_eef = np.asarray(z["next_observations"][:, :3], dtype=np.float32).copy()
            n32_eef = np.asarray(z["observations"][:, :3], dtype=np.float32).copy()
            n32_chunks = np.asarray(z["candidate_chunks"][0], dtype=np.float32).copy()
            scores = np.asarray(z["candidate_scores"][0], dtype=np.float32).copy()
            q_heads = np.asarray(z["candidate_q_heads"][0], dtype=np.float32).copy()
            n32_start = int(z["decision_start_steps"][0])
            n32_selected = np.asarray(z["selected_chunks"][0], dtype=np.float32).copy()
        if n32_start != 0:
            raise RuntimeError(f"N=32 first decision does not start at reset for seed {seed}")
        state_equal = bool(np.allclose(n1_initial, n32_initial, atol=1e-6, rtol=0))
        if not state_equal:
            raise RuntimeError(f"paired reset observations differ for seed {seed}")
        chosen_index = int(np.argmax(scores))
        selected_flat = n32_chunks[chosen_index].reshape(-1)
        candidate0_flat = n32_chunks[0].reshape(-1)
        n1_selected_flat = n1_selected.reshape(-1)
        n1_candidate_error = float(np.max(np.abs(n1_selected_flat - candidate0_flat)))
        n1_candidate_matches = bool(np.allclose(n1_selected_flat, candidate0_flat, atol=1e-6, rtol=0))
        n1_candidate_matches_batch_tolerance = bool(np.allclose(n1_selected_flat, candidate0_flat, atol=1e-3, rtol=0))
        q32 = q_heads
        disagreement_chosen = float(abs(q32[0, chosen_index] - q32[1, chosen_index]))
        disagreement_zero = float(abs(q32[0, 0] - q32[1, 0]))
        rel_records = {}
        for label, norm_trace, yaw_trace in (
            ("graph_N1", n1_rel_norm, n1_rel_yaw),
            ("graph_N32", n32_rel_norm, n32_rel_yaw),
        ):
            norm_curve, yaw_curve = [], []
            for delta in offsets:
                frame = int(delta)
                if frame < 0 or frame >= len(norm_trace):
                    norm_curve.append(None)
                    yaw_curve.append(None)
                else:
                    norm_curve.append(float(norm_trace[frame]))
                    yaw_curve.append(float(yaw_trace[frame]))
            curve_rows[label].append({"seed": seed, "relative_position_norm_m": norm_curve,
                                      "relative_yaw_rad": yaw_curve})
            rel_records[label] = {"relative_position_norm_m": norm_curve, "relative_yaw_rad": yaw_curve}
        def eef_arc(pos: np.ndarray, next_pos: np.ndarray) -> float:
            points = np.concatenate((pos[:1], next_pos[:HORIZON]), axis=0)
            return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))

        n1_arc = eef_arc(n1_eef, n1_next_eef)
        n32_arc = eef_arc(n32_eef, n32_next_eef)
        phase_pair = next(p for p in pairs if int(p["reset_seed"]) == seed)
        divergence_rows.append({
            "seed": seed,
            "same_state_choice_divergence_step": 0,
            "paired_reset_observations_equal": state_equal,
            "paired_reset_observation_max_abs_difference": float(np.max(np.abs(n1_initial - n32_initial))),
            "v20i_first_phase_divergence_step": int(phase_pair["first_divergence_step"]),
            "N1_phase_at_v20i_divergence": phase_pair["N1_phase"],
            "N32_phase_at_v20i_divergence": phase_pair["N32_phase"],
            "N1_selected_chunk_matches_N32_candidate0": n1_candidate_matches,
            "N1_selected_chunk_matches_N32_candidate0_at_1e-3": n1_candidate_matches_batch_tolerance,
            "N1_selected_vs_candidate0_max_abs_action_difference": n1_candidate_error,
            "N32_selected_candidate_index": chosen_index,
            "N32_selected_candidate_minus_candidate0_score": float(scores[chosen_index] - scores[0]),
            "N32_selected_candidate": _chunk_info(selected_flat, close_sign),
            "candidate0": _chunk_info(candidate0_flat, close_sign),
            "N1_executed_chunk": _chunk_info(n1_selected_flat, close_sign),
            "N32_selected_chunk_eef_path_m": n32_arc,
            "N1_executed_chunk_eef_path_m_proxy_for_candidate0_m": n1_arc,
            "N32_selected_candidate_head_disagreement": disagreement_chosen,
            "candidate0_head_disagreement": disagreement_zero,
            "relative_state_window": rel_records,
        })
        del n1_rel_norm, n1_rel_yaw, n32_rel_norm, n32_rel_yaw
        del n1_next_eef, n1_eef, n32_next_eef, n32_eef
        watch.set_counts(state_count=index + 1, queue_size=0)
        watch.check()
        gc.collect()
    curve_summary = {}
    for label, rows in curve_rows.items():
        for name in ("relative_position_norm_m", "relative_yaw_rad"):
            curve_summary[label] = curve_summary.get(label, {})
            curve_summary[label][name] = []
            for i, delta in enumerate(offsets):
                vals = [r[name][i] for r in rows if r[name][i] is not None]
                curve_summary[label][name].append({
                    "offset_steps": int(delta), "n": len(vals),
                    "mean": float(np.mean(vals)) if vals else None,
                    "p50": float(np.median(vals)) if vals else None,
                })
    output = {
        "schema_version": "robomimic_v20j_a1_v2",
        "paired_seed_count": len(pairs),
        "gripper_close_sign": close_sign,
        "candidate_rule": "At the shared reset state (decision 0), compare N32 argmax candidate against candidate 0, generated from the same folded noise key as the N1 proposal. Later rollout states are not used as same-state choice points.",
        "eef_path_note": "N32 selected and N1 executed EEF path lengths are observed in their respective rollouts from the equal reset state; N1 path is a proxy for candidate 0 because batched actor inference differs numerically by a small amount.",
        "state_equality_check": {
            "paired_reset_observation_max_abs_difference_p50_p90": _quantile([r["paired_reset_observation_max_abs_difference"] for r in divergence_rows], (0.5, 0.9)),
            "paired_reset_observation_match_count": int(sum(r["paired_reset_observations_equal"] for r in divergence_rows)),
            "paired_N1_candidate0_match_count": int(sum(r["N1_selected_chunk_matches_N32_candidate0"] for r in divergence_rows)),
            "paired_N1_candidate0_match_count_at_1e-3": int(sum(r["N1_selected_chunk_matches_N32_candidate0_at_1e-3"] for r in divergence_rows)),
            "N1_candidate0_max_abs_action_difference_p50_p90": _quantile([r["N1_selected_vs_candidate0_max_abs_action_difference"] for r in divergence_rows], (0.5, 0.9)),
            "N32_selected_nonzero_candidate_count": int(sum(r["N32_selected_candidate_index"] != 0 for r in divergence_rows)),
        },
        "relative_state_curves_mean": curve_summary,
        "paired_seeds": divergence_rows,
    }
    _write(OUT / "a1_divergence.json", output)
    return output


def _checkpoint(task: str, method: str) -> tuple[Path, Path]:
    if method == "graph":
        run = ROOT / "outputs/robomimic/square_mh/v20g/runs/QC_graph/seed0/qc/v20g-square-qc-graph-v1-s0/square-mh-low_dim/sd00020261117_002805"
    else:
        run = ROOT / "outputs/robomimic/square_mh/v20g/runs/QC_td/seed0/qc/v20g-square-qc-td-s0/square-mh-low_dim/sd00020261116_213202"
    return run, run / "params_250000.pkl"


def _load_agent(method: str, run_override: Path | None = None, checkpoint_override: Path | None = None):
    qc = ROOT / "third_party/qc"
    if str(qc) not in sys.path:
        sys.path.insert(0, str(qc))
    import jax
    import jax.numpy as jnp
    from ml_collections import ConfigDict
    from agents import agents
    from envs.env_utils import make_env_and_datasets
    from utils.flax_utils import restore_agent_with_file

    default_run, default_checkpoint = _checkpoint("square", method)
    run = Path(run_override).resolve() if run_override is not None else default_run
    checkpoint = Path(checkpoint_override).resolve() if checkpoint_override is not None else default_checkpoint
    flags = json.loads((run / "flags.json").read_text(encoding="utf-8"))
    config = ConfigDict(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    config["critic_mode"] = "graph" if method == "graph" else "td"
    env, eval_env, dataset, _ = make_env_and_datasets(flags["env_name"])
    example = dataset.sample(())
    agent = agents[config["agent_name"]].create(0, example["observations"], example["actions"], config)
    agent = restore_agent_with_file(agent, checkpoint)
    return jax, jnp, agent, env, eval_env, dataset, example, flags, config


def _critic_scores(jax, agent, obs: np.ndarray, flat_actions: np.ndarray, method: str):
    import jax.numpy as jnp
    obs_batch = jnp.broadcast_to(jnp.asarray(obs, dtype=jnp.float32), (len(flat_actions), len(obs)))
    actions = jnp.asarray(flat_actions, dtype=jnp.float32)
    qs = agent.network.select("critic")(obs_batch, actions=actions)
    if method == "graph":
        scores = -jnp.max(jax.nn.softplus(qs), axis=0)
    else:
        scores = jnp.mean(qs, axis=0)
    return np.asarray(jax.device_get(scores)).reshape(-1), np.asarray(jax.device_get(qs))


def stage_a3(method: str, watch: ProcessTreeRSSWatch, *, run_override: Path | None = None,
             checkpoint_override: Path | None = None, output_override: Path | None = None,
             checkpoint_step: int = 250000) -> dict:
    data = load_robomimic_mh("square")
    sign = _infer_close_sign(data)
    close_sign = int(sign["close_sign"])
    graph_path = ROOT / "outputs/robomimic/square_mh/v20g/graphs/v1/graph_arrays.npz"
    with np.load(graph_path, allow_pickle=False) as graph:
        costs = np.asarray(graph["cost_steps"], dtype=np.float32).copy()
    if len(costs) != len(data.actions):
        raise ValueError("graph cost rows are not aligned with Square QC dataset rows")
    # C transition is the first-close action row minus the immediately
    # preceding action row. These are the two adjacent state costs.
    dcost = []
    states_by_k = {1: [], 2: [], 3: []}
    for demo_id, (offset, length) in enumerate(zip(data.demo_offsets[:-1], data.demo_lengths)):
        lo, hi = int(offset), int(offset + length)
        local_close = _close_start(data.actions[lo:hi], close_sign)
        if local_close is None:
            continue
        global_close = lo + local_close
        if global_close > lo and global_close < hi:
            before, after = float(costs[global_close - 1]), float(costs[global_close])
            if np.isfinite(before) and np.isfinite(after):
                dcost.append(after - before)
        for k in (1, 2, 3):
            state = local_close - k * HORIZON
            if state < 0 or state + HORIZON > int(length):
                continue
            states_by_k[k].append((demo_id, state, lo + state, local_close))

    jax, jnp, agent, env, eval_env, dataset, example, flags, config = _load_agent(
        method, run_override=run_override, checkpoint_override=checkpoint_override
    )
    action_dim = int(example["actions"].shape[-1])
    if action_dim != ACTION_DIM:
        raise ValueError(f"unexpected action dimension {action_dim}")
    by_k = {}
    try:
        for k in (1, 2, 3):
            rows = []
            for index, (demo_id, state, global_state, local_close) in enumerate(states_by_k[k]):
                obs = np.asarray(data.observations[global_state], dtype=np.float32)
                demo_offset = int(data.demo_offsets[demo_id])
                data_chunk = np.asarray(data.actions[global_state:global_state + HORIZON], dtype=np.float32).copy()
                cf_chunk = data_chunk.copy()
                cf_chunk[:, 6] = float(close_sign)
                key = jax.random.PRNGKey(2020)
                key = jax.random.fold_in(key, int(demo_id))
                key = jax.random.fold_in(key, int(k))
                noise = jax.random.normal(key, (N_CANDIDATES, int(flags["horizon_length"]) * action_dim))
                obs_batch = jnp.broadcast_to(jnp.asarray(obs), (N_CANDIDATES, *obs.shape))
                actor_chunks = jnp.clip(agent.compute_flow_actions(obs_batch, noise), -1.0, 1.0)
                actor_chunks_np = np.asarray(jax.device_get(actor_chunks), dtype=np.float32)
                flat = np.concatenate((data_chunk.reshape(1, -1), cf_chunk.reshape(1, -1), actor_chunks_np), axis=0)
                scores, q_heads = _critic_scores(jax, agent, obs, flat, method)
                candidate_close = np.any(close_sign * actor_chunks_np.reshape(N_CANDIDATES, HORIZON, action_dim)[:, :, 6] > 0.0, axis=1)
                winner = int(np.argmax(scores[2:]))
                rows.append({
                    "demo_id": demo_id,
                    "demo_name": data.demo_names[demo_id],
                    "state_frame": state,
                    "data_score": float(scores[0]),
                    "early_close_counterfactual_score": float(scores[1]),
                    "early_close_minus_data_score": float(scores[1] - scores[0]),
                    "counterfactual_scored_better": bool(scores[1] > scores[0]),
                    "bc_candidate_count_with_close": int(np.count_nonzero(candidate_close)),
                    "bc_candidate_close_fraction": float(np.mean(candidate_close)),
                    "critic_selected_candidate_index": winner,
                    "critic_selected_candidate_closes": bool(candidate_close[winner]),
                    "critic_selected_candidate_head_disagreement": float(abs(q_heads[0, winner + 2] - q_heads[1, winner + 2])),
                })
                del actor_chunks, actor_chunks_np, obs_batch, noise, flat, scores, q_heads
                if index % 10 == 0:
                    watch.set_counts(state_count=index + 1, queue_size=0)
                    watch.check()
                gc.collect()
            diffs = [r["early_close_minus_data_score"] for r in rows]
            by_k[str(k)] = {
                "states": len(rows),
                "counterfactual_better_fraction": float(np.mean([r["counterfactual_scored_better"] for r in rows])) if rows else None,
                "counterfactual_minus_data_score_p50": float(np.median(diffs)) if diffs else None,
                "bc_candidate_close_fraction_mean": float(np.mean([r["bc_candidate_close_fraction"] for r in rows])) if rows else None,
                "critic_selected_candidate_close_fraction": float(np.mean([r["critic_selected_candidate_closes"] for r in rows])) if rows else None,
                "per_state": rows,
            }
    finally:
        for candidate in (eval_env, env):
            close = getattr(candidate, "close", None)
            if callable(close):
                close()
        del agent, dataset
        gc.collect()
    output = {
        "schema_version": "robomimic_v20j_a3_v1",
        "method": method,
        "checkpoint_step": int(checkpoint_step),
        "checkpoint": str(checkpoint_override.resolve() if checkpoint_override else _checkpoint("square", method)[1]),
        "critic_score_rule": "graph=-max(softplus(Q heads)); TD=mean(Q heads)",
        "close_sign": close_sign,
        "candidate_seed": 2020,
        "data_graph_cost_delta_definition": "C(first closing action row) - C(previous row)",
        "data_graph_cost_delta_p10_p50_p90": _quantile(dcost),
        "data_graph_cost_delta_count": len(dcost),
        "by_chunks_before_close": by_k,
    }
    output_path = Path(output_override) if output_override is not None else OUT / f"a3_{method}.json"
    _write(output_path, output)
    del data, costs
    gc.collect()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("a2", "a1", "a3"))
    parser.add_argument("--method", choices=("graph", "td"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-step", type=int, default=250000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "a3" and args.method is None:
        parser.error("A3 requires --method graph or --method td")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessTreeRSSWatch(f"v20j-{args.stage}-{args.method or 'all'}", args.memory_cap_bytes, args.abort_json) as watch:
        if args.stage == "a2":
            result = stage_a2(watch)
        elif args.stage == "a1":
            result = stage_a1(watch)
        else:
            result = stage_a3(args.method, watch, run_override=args.run_dir,
                              checkpoint_override=args.checkpoint, output_override=args.output,
                              checkpoint_step=args.checkpoint_step)
        watch.check()
    print(json.dumps({"stage": args.stage, "method": args.method, "output": str(OUT),
                      "watchdog_max_rss_bytes": watch.max_rss_bytes,
                      "summary_keys": list(result.keys())}, indent=2), flush=True)


if __name__ == "__main__":
    main()
