#!/usr/bin/env python3
"""Tool Hang graph-selection rule ablation using the v2.1t-th-gc-eval pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

from experiments import v21t_th_gc_eval as base


ROOT = base.ROOT
BASE_EVAL = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th_gc/eval"
OUT = BASE_EVAL / "ablation"
BASE_FINAL_JSONL = BASE_EVAL / "final/episodes.jsonl"
STEPS = (200_000, 250_000, 300_000)
SEEDS = tuple(range(1000, 1050))
RULES = ("R1", "R2", "R3")
TAU_EXPECTED = 3.7492295503616346
COUNT = 32
M = 8


def _write(path: Path, value) -> None:
    base._write(path, value)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _episode_summary(rows: list[dict]) -> dict:
    import numpy as np

    t700 = [int(row["t_star"]) for row in rows
            if row.get("t_star") is not None and int(row["t_star"]) <= 700]
    t1000 = [row for row in rows if bool(row.get("success"))]
    return {
        "episodes": len(rows),
        "successes_700": len(t700),
        "success_700_rate": len(t700) / len(rows) if rows else None,
        "success_700_t_star_p50": float(np.median(t700)) if t700 else None,
        "successes_1000": len(t1000),
        "success_1000_rate": len(t1000) / len(rows) if rows else None,
    }


def _baseline_rows() -> dict:
    rows = _read_jsonl(BASE_FINAL_JSONL)
    by_id: dict[str, list[dict]] = {}
    for row in rows:
        by_id.setdefault(str(row["eval_id"]), []).append(row)
    baseline = {}
    expected_rates = {
        ("GSR", 200_000): 28, ("GSR", 250_000): 34, ("GSR", 300_000): 28,
        ("GC", 200_000): 26, ("GC", 250_000): 18, ("GC", 300_000): 28,
    }
    for condition, prefix in (("GSR", "FINAL-GSR"), ("GC", "FINAL-GC-N32")):
        for step in STEPS:
            eval_id = f"{prefix}-{step}"
            selected = by_id.get(eval_id, [])
            if (len(selected) != len(SEEDS)
                    or {int(row["seed"]) for row in selected} != set(SEEDS)):
                raise RuntimeError(f"existing final baseline is incomplete for {eval_id}: {len(selected)}")
            metrics = _episode_summary(selected)
            if metrics["successes_700"] != expected_rates[(condition, step)]:
                raise RuntimeError(f"existing final baseline count mismatch for {eval_id}: {metrics}")
            baseline[f"{condition}-{step}"] = {
                "eval_id": eval_id, "step": step, **metrics,
                "source_jsonl": str(BASE_FINAL_JSONL),
            }
    return baseline


def _g0() -> dict:
    import numpy as np

    if __import__("subprocess").run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "e1c1e95", "HEAD"],
            check=False).returncode != 0:
        raise RuntimeError("root does not contain required e1c1e95 Tool Hang evaluation ancestor")
    for name in ("g1.json", "p1.json"):
        gate_path = BASE_EVAL / name
        if not gate_path.is_file() or not json.loads(gate_path.read_text()).get("passed"):
            raise RuntimeError(f"existing {name} is missing or did not pass; this ablation does not rerun it")
    calib_source = BASE_EVAL / "calib.json"
    if not calib_source.is_file():
        raise FileNotFoundError(calib_source)
    calib = json.loads(calib_source.read_text())
    if (not calib.get("passed") or float(calib.get("tau", -1.0)) != TAU_EXPECTED
            or int(calib.get("search_observation_dim", -1)) != 30
            or tuple(calib.get("used_dimensions", [])) != base.SEARCH_DIMENSIONS):
        raise RuntimeError(f"calibration mismatch: {calib}")
    OUT.mkdir(parents=True, exist_ok=True)
    calib_out = OUT / "calib.json"
    if calib_out.exists():
        if calib_out.read_bytes() != calib_source.read_bytes():
            raise RuntimeError(f"existing ablation calibration differs from source: {calib_out}")
    else:
        shutil.copy2(calib_source, calib_out)
    base.EVAL = OUT
    base.CACHE_ROOT = BASE_EVAL / "cache"
    result = base._g0()
    result["required_e1c1e95_ancestor"] = True
    result["existing_g1_p1"] = {name.removesuffix(".json"): {"path": str(BASE_EVAL / name),
                                  "passed": True, "rerun": False}
                                for name in ("g1.json", "p1.json")}
    result["calibration_source"] = str(calib_source)
    result["calibration_copy"] = str(calib_out)
    result["calibration_tau"] = float(calib["tau"])
    result["calibration_search_dimensions"] = [int(value) for value in calib["used_dimensions"]]
    result["baseline_final_jsonl"] = _baseline_rows()
    result["checkpoint_steps_used"] = list(STEPS)
    result["checkpoint_sha256"] = {str(step): base.CHECKPOINT_HASHES[step] for step in STEPS}
    result["critic_checkpoint_step"] = 300_000
    result["candidate_count"] = COUNT
    result["passed"] = bool(result.get("passed"))
    _write(OUT / "g0.json", result)
    return result


def _p0() -> dict:
    base.EVAL = OUT
    base.CACHE_ROOT = BASE_EVAL / "cache"
    code = base._p0()
    if code != 0:
        raise RuntimeError(f"v2.1t-th-gc-eval P0 failed with status {code}")
    result = json.loads((OUT / "p0.json").read_text())
    if not result.get("passed") or int(result.get("W", 0)) < 1:
        raise RuntimeError(f"invalid P0 result: {result}")
    return result


def _ablation_actor_action(actor_info: dict, observation, seed: int, decision: int, *,
                           eval_id: str, support_context: dict | None, policy_states: dict):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.special import expit

    if support_context is None:
        raise RuntimeError("ablation actor requires Tool Hang support context")
    started = time.perf_counter()
    agent = actor_info["agent"]
    rule = str(actor_info["ablation_rule"])
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
    _, _, score_device, _, proposal_device = agent.sample_actions_with_scores_and_proposals(
        jnp.asarray(observation, dtype=jnp.float32), goals=None, seed=key,
        best_of_n_override=COUNT,
    )
    scores = np.asarray(jax.device_get(score_device), dtype=np.float32).reshape(COUNT)
    proposals = np.asarray(jax.device_get(proposal_device), dtype=np.float32).reshape(COUNT, base.FULL_DIM)
    support, _ = base._candidate_support(
        observation, proposals, n=COUNT, search=support_context["search"],
        action_std=support_context["action_std"],
    )
    support = np.asarray(support, dtype=np.float64).reshape(COUNT)
    vprime = expit(scores.astype(np.float64)) - np.maximum(
        0.0, support - float(support_context["tau"]))
    if not (np.all(np.isfinite(scores)) and np.all(np.isfinite(support))
            and np.all(np.isfinite(vprime))):
        raise RuntimeError("nonfinite candidate score, u, or V-prime")

    state_key = (str(eval_id), int(seed))
    previous = policy_states.get(state_key)
    losses = None
    if previous is not None:
        candidates = proposals[:, :11 * base.ACTION_DIM].astype(np.float64).reshape(COUNT, 11, base.ACTION_DIM)
        previous_suffix = np.asarray(previous, dtype=np.float64)[
            5 * base.ACTION_DIM:16 * base.ACTION_DIM].reshape(11, base.ACTION_DIM)
        weights = np.power(0.5, np.arange(11, dtype=np.float64))
        losses = np.sum(weights[None, :, None] * (candidates - previous_suffix[None, :, :]) ** 2,
                        axis=(1, 2))

    argmax_s = int(np.argmax(scores))
    score_order = np.argsort(-scores, kind="stable")
    score_rank = np.empty(COUNT, dtype=np.int64)
    score_rank[score_order] = np.arange(1, COUNT + 1, dtype=np.int64)
    inside = np.flatnonzero(support <= float(support_context["tau"]))
    no_tau_candidate = len(inside) == 0
    first_override = False
    fallback_used = False
    if rule == "R1":
        selected = argmax_s
        route = "argmax_s"
    elif rule == "R2":
        top8 = np.argsort(-vprime, kind="stable")[:M]
        eligible = [int(index) for index in top8 if support[index] <= float(support_context["tau"])]
        if eligible:
            selected = eligible[0]
            route = "top8_tau_argmax_vprime"
        else:
            selected = int(np.argmax(vprime))
            route = "fallback_global_argmax_vprime"
            fallback_used = True
    elif rule == "R3":
        if int(decision) == 0:
            selected = 0
            route = "first_decision_index_0"
            first_override = True
        elif len(inside):
            if losses is None:
                raise RuntimeError("R3 requires continuation loss after the first decision")
            selected = min((int(index) for index in inside), key=lambda index: (float(losses[index]), index))
            route = "tau_minimum_L_B"
        else:
            selected = int(np.argmin(support))
            route = "fallback_minimum_u"
            fallback_used = True
    else:
        raise ValueError(f"unknown ablation rule {rule!r}")

    policy_states[state_key] = proposals[selected].copy()
    selected_loss = None if losses is None else float(losses[selected])
    selection = {
        "decision": int(decision), "rule": rule,
        "candidate_s": scores.astype(np.float64).tolist(),
        "candidate_u": support.tolist(), "candidate_vprime": vprime.tolist(),
        "candidate_L_B": None if losses is None else losses.tolist(),
        "selected_index": int(selected), "selected_s": float(scores[selected]),
        "selected_u": float(support[selected]),
        "selected_vprime": float(vprime[selected]), "selected_L_B": selected_loss,
        "argmax_s_index": argmax_s, "selected_differs_from_argmax_s": bool(selected != argmax_s),
        "selected_s_rank": int(score_rank[selected]),
        "no_candidate_within_tau": bool(no_tau_candidate),
        "fallback_used": bool(fallback_used), "first_decision_index0_override": first_override,
        "selection_route": route, "tau": float(support_context["tau"]),
    }
    return np.clip(proposals[selected, :base.PREFIX_DIM], -1.0, 1.0), time.perf_counter() - started, selection


def _run_ablation() -> dict:
    import numpy as np

    base.EVAL = OUT
    base.CACHE_ROOT = BASE_EVAL / "cache"
    for gate in ("g0.json", "p0.json"):
        path = OUT / gate
        if not path.is_file() or not json.loads(path.read_text()).get("passed"):
            raise RuntimeError(f"required ablation gate missing or failed: {path}")
    for gate in ("g1.json", "p1.json"):
        path = BASE_EVAL / gate
        if not path.is_file() or not json.loads(path.read_text()).get("passed"):
            raise RuntimeError(f"required prior gate missing or failed: {path}")
    p0 = json.loads((OUT / "p0.json").read_text())
    workers = int(p0["W"])
    if workers < 1:
        raise RuntimeError(f"invalid P0 W: {workers}")
    jsonl = OUT / "episodes.jsonl"
    existing_rows = _read_jsonl(jsonl) if jsonl.exists() else []
    existing = {(str(row["eval_id"]), int(row["seed"])) for row in existing_rows}
    if len(existing) != len(existing_rows):
        raise RuntimeError("ablation JSONL contains duplicate episode keys")
    specs = []
    for rule in RULES:
        for step in STEPS:
            eval_id = f"{rule}-{step}"
            specs.append({"condition": "GC", "run": "GRAPH", "step": step,
                          "eval_id": eval_id, "checkpoint_sha256": base.CHECKPOINT_HASHES[step],
                          "n": COUNT, "rule": rule})
    expected = {(spec["eval_id"], seed) for spec in specs for seed in SEEDS}
    extra = existing - expected
    if extra:
        raise RuntimeError(f"ablation JSONL contains unexpected records: {sorted(extra)[:5]}")
    started = time.perf_counter()
    agents = base._load_agents(specs, gpu_stage="ablation")
    for spec in specs:
        agents[spec["eval_id"]]["ablation_rule"] = spec["rule"]
    support = base._load_support_context()
    tasks = []
    for spec in specs:
        for seed in SEEDS:
            key = (spec["eval_id"], seed)
            if key in existing:
                continue
            tasks.append({"eval_id": spec["eval_id"], "condition": "GC", "run": "GRAPH",
                          "selection_rule": spec["rule"], "step": int(spec["step"]),
                          "n": COUNT, "m": M, "seed": int(seed), "W": workers,
                          "checkpoint_sha256": spec["checkpoint_sha256"],
                          "critic_checkpoint_step": 300_000,
                          "critic_sha256": agents[spec["eval_id"]]["critic_sha256"]})

    old_actor_action = base._actor_action
    base._actor_action = _ablation_actor_action
    try:
        def persist(row: dict) -> None:
            row.pop("action_trace", None)
            row.pop("final_integration_state", None)
            _append_jsonl(jsonl, row)

        results, worker_memory, inference = base._run_tasks(
            agents, tasks, workers, result_callback=persist, support_context=support)
    finally:
        base._actor_action = old_actor_action
    final_rows = _read_jsonl(jsonl)
    got = {(str(row["eval_id"]), int(row["seed"])) for row in final_rows}
    if got != expected:
        raise RuntimeError(f"ablation JSONL keys mismatch: got {len(got)}, expected {len(expected)}")
    if any(len(row.get("selection_trace", [])) != int(row["decision_count"]) for row in final_rows):
        raise RuntimeError("selection trace and decision count differ")
    metrics = base._stage_metrics("ablation", started, len(results), inference, workers, worker_memory,
                                 {"expected_episodes": len(expected),
                                  "resumed_episodes": len(expected) - len(results),
                                  "jsonl": str(jsonl), "rules": list(RULES),
                                  "checkpoint_steps": list(STEPS), "candidate_count": COUNT,
                                  "critic_checkpoint_step": 300_000})
    _write(OUT / "resources.json", metrics)
    summary = {
        "passed": True, "episodes": len(final_rows), "expected_episodes": len(expected),
        "resumed_episodes": len(expected) - len(results), "workers": workers,
        "rules": list(RULES), "checkpoint_steps": list(STEPS),
        "episodes_jsonl": str(jsonl), "resources": str(OUT / "resources.json"),
    }
    _write(OUT / "ablation.json", summary)
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)
    return summary


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g0", "p0", "ablation"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "g0":
        result = _g0()
    elif args.stage == "p0":
        result = _p0()
    else:
        result = _run_ablation()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result.get("passed", True) else 4


if __name__ == "__main__":
    raise SystemExit(main())
