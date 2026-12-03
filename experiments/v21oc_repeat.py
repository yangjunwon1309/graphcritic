#!/usr/bin/env python3
"""Repeated continuation rollouts for v2.1oc oracle decisions."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time

import v21oc_oracle_continuous_adv as base

ROOT = base.ROOT
OUT = base.OUT
DEST = OUT / "diag_repeat"
TARGET_T = (0, 50, 100, 150)
REPEATS = (1, 2, 3)
WORKERS = 10
EXPECTED_CRITIC = "3b0b264947a1c333c0b71b650563d4b9eae7ce097c2b6e6b97ff24d38185feaa"


def _check_start(cap: int) -> tuple[dict, list[dict]]:
    import numpy as np

    if cap != base._read_cap():
        raise RuntimeError("memory cap disagreement")
    if base._sha256(base.RUN / "params_100000.pkl") != base.ACTOR_SHA[100_000]:
        raise RuntimeError("100k actor checkpoint SHA mismatch")
    g0 = base._require_passed(OUT / "gates/g0.json", "existing G0")
    if g0.get("state", {}).get("root_branch") != "v2.1oc":
        raise RuntimeError("G0 root branch mismatch")
    g4 = base._require_passed(OUT / "gates/g4_100000.json", "existing G4 100k")
    if g4.get("evaluation_critic_tree_sha256") != EXPECTED_CRITIC:
        raise RuntimeError(f"existing critic SHA mismatch: {g4}")
    for rel in ("diag/baseline_100k/episodes", "diag/oracle/episodes", "diag/oracle/decisions.jsonl"):
        if not (OUT / rel).exists():
            raise FileNotFoundError(f"v2.1oc input missing: {rel}")
    formula = base._source_workers(cap)
    if not formula["passed"] or int(formula["W"]) != WORKERS:
        raise RuntimeError(f"v2.1oc W must remain {WORKERS}: {formula}")
    decisions = base._jsonl_read(OUT / "diag/oracle/decisions.jsonl")
    targeted = sorted((r for r in decisions if int(r["t"]) in TARGET_T),
                      key=lambda r: (int(r["seed"]), int(r["decision"])))
    counts = {t: sum(int(r["t"]) == t for r in targeted) for t in TARGET_T}
    if len(targeted) != 116 or counts != {0: 29, 50: 29, 100: 29, 150: 29}:
        raise RuntimeError(f"target decision count mismatch: total={len(targeted)}, by_t={counts}")
    if len({int(r["seed"]) for r in targeted}) != 29:
        raise RuntimeError("target failed episode count mismatch")
    return formula, targeted


def _load_repeat_context():
    import numpy as np

    # Keep task-local preprocessing caches below diag_repeat/.
    original_out = base.OUT
    base.OUT = DEST
    try:
        fields, data = base._load_fields()
    finally:
        base.OUT = original_out
    context = base._make_template(base._load_flags(), fields)
    support = base._support_context(np.asarray(data.demo_offsets, dtype=np.int64))
    return fields, data, context, support


def _r0_records(decisions: list[dict]) -> dict[tuple[int, int], list[dict]]:
    cache: dict[int, list[dict]] = {}
    result: dict[tuple[int, int], list[dict]] = {}
    for decision in decisions:
        seed, idx = int(decision["seed"]), int(decision["decision"])
        if seed not in cache:
            cache[seed] = base._jsonl_read(OUT / f"diag/oracle/episodes/seed_{seed}.jsonl")
        rows = sorted((r for r in cache[seed] if int(r["decision"]) == idx),
                     key=lambda r: int(r["candidate"]))
        if len(rows) != base.N or [int(r["candidate"]) for r in rows] != list(range(base.N)):
            raise RuntimeError(f"r=0 candidate rows incomplete for {seed}:{idx}: {len(rows)}")
        for candidate, row in enumerate(rows):
            expected = base._continuation_seed(seed, idx, candidate)
            if int(row["continuation_seed"]) != expected:
                raise RuntimeError(f"r=0 seed mismatch for {seed}:{idx}:{candidate}")
        result[(seed, idx)] = rows
    return result


def _make_tasks(decisions: list[dict], repeat_index: int, prefix: str) -> list[dict]:
    import numpy as np

    tasks = []
    for decision in decisions:
        seed, idx, t = int(decision["seed"]), int(decision["decision"]), int(decision["t"])
        with np.load(OUT / f"diag/baseline_100k/episodes/seed_{seed}.npz", allow_pickle=False) as z:
            if int(z["env_t"][idx]) != t:
                raise RuntimeError(f"baseline frame mismatch for {seed}:{idx}")
            state = np.asarray(z["sim_state"][idx], dtype=np.float64).copy()
            prefixes = np.asarray(z["execution_chunks"][idx], dtype=np.float32)
            proposals = np.asarray(z["proposals"][idx], dtype=np.float32)
            if prefixes.shape != (base.N, 5, 7) or proposals.shape != (base.N, 112):
                raise RuntimeError(f"candidate shape mismatch for {seed}:{idx}")
            for candidate in range(base.N):
                old_seed = base._continuation_seed(seed, idx, candidate)
                tasks.append({
                    "kind": "oracle", "eval_id": f"{prefix}-r{repeat_index}-{seed}-{idx}-{candidate}",
                    "episode_seed": seed, "seed": seed, "decision": idx, "decision_index": idx,
                    "t": t, "candidate": candidate, "repeat_index": repeat_index,
                    "continuation_seed": old_seed + repeat_index,
                    "initial_previous": proposals[candidate].tolist(),
                    "first_actions": prefixes[candidate].tolist(), "sim_state": state.copy(),
                    "chosen": candidate == int(decision["selected_index"]),
                })
    return tasks


def _run_and_persist(tasks: list[dict], actor: dict, support: dict, out_path: Path,
                     formula: dict) -> tuple[list[dict], float, float, list[dict]]:
    if not tasks:
        return [], 0.0, 0.0, []
    complete = {(int(r["seed"]), int(r["decision"]), int(r["r"]))
                for r in base._jsonl_read(out_path)}
    remaining = [t for t in tasks if (int(t["seed"]), int(t["decision"]), int(t["repeat_index"])) not in complete]
    if not remaining:
        return [], 0.0, 0.0, []
    actor_by_id = {t["eval_id"]: actor for t in remaining}
    pool = base.WorkerPool(WORKERS)
    groups: dict[tuple[int, int, int], dict[int, dict]] = {}

    def persist_result(row: dict) -> None:
        key = (int(row["seed"]), int(row["decision_index"]), int(row["repeat_index"]))
        group = groups.setdefault(key, {})
        group[int(row["candidate"])] = row
        if len(group) == base.N:
            ordered = [group[i] for i in range(base.N)]
            base._jsonl_append(out_path, {
                "seed": key[0], "decision": key[1], "t": int(ordered[0]["t"]), "r": key[2],
                "candidate_count": len(ordered),
                "candidate_success": [bool(x["success"]) for x in ordered],
                "candidate_success_step": [x.get("success_step") for x in ordered],
                "continuation_seeds": [int(x["continuation_seed"]) for x in ordered],
            })
            del groups[key]

    try:
        results, inference, wall = pool.run(remaining, actor_by_id, support, continuous=False,
                                             callback=persist_result)
    finally:
        memory = pool.close()
    if groups:
        raise RuntimeError(f"incomplete decision groups: {sorted(groups)}")
    return results, inference, wall, memory


def stage_r0_replay() -> None:
    import jax

    cap = base._read_cap()
    formula, _ = _check_start(cap)
    if (DEST / "r0_reproduction.json").exists():
        raise FileExistsError("r=0 reproduction already exists; refusing an extra replay")
    source = base._jsonl_read(OUT / "diag/oracle/decisions.jsonl")
    first = sorted(source, key=lambda r: (int(r["seed"]), int(r["decision"])))[0]
    old_rows = _r0_records([first])[(int(first["seed"]), int(first["decision"]))]
    tasks = _make_tasks([first], 0, "oracle-r0-check")
    fields, data, context, support = _load_repeat_context()
    actor = base._load_agent(context, 100_000)
    if actor["critic_tree_sha256"] != EXPECTED_CRITIC:
        raise RuntimeError(f"actual critic SHA mismatch: {actor['critic_tree_sha256']}")
    pool = base.WorkerPool(WORKERS)
    actor_by_id = {t["eval_id"]: actor for t in tasks}
    rows: list[dict] = []
    started = time.perf_counter()
    try:
        results, inference, wall = pool.run(tasks, actor_by_id, support, continuous=False,
                                            callback=rows.append)
    finally:
        memory = pool.close()
    rows.sort(key=lambda r: int(r["candidate"]))
    if len(rows) != base.N:
        raise RuntimeError(f"r=0 replay incomplete: {len(rows)}/{base.N}")
    matches = []
    for old, new in zip(old_rows, rows):
        matches.append({
            "candidate": int(old["candidate"]), "expected_success": bool(old["success"]),
            "observed_success": bool(new["success"]), "expected_success_step": old.get("success_step"),
            "observed_success_step": new.get("success_step"),
            "match": bool(old["success"] == new["success"] and old.get("success_step") == new.get("success_step")),
            "continuation_seed": int(old["continuation_seed"]),
        })
    record = {"seed": int(first["seed"]), "decision": int(first["decision"]), "t": int(first["t"]),
              "candidate_count": len(matches), "matched_candidates": sum(int(r["match"]) for r in matches),
              "matches": matches, "actor_sha256": actor["checkpoint_sha256"],
              "critic_tree_sha256": actor["critic_tree_sha256"]}
    base._json_write(DEST / "r0_reproduction.json", record)
    metrics = base._stage_metrics("r0_replay", started, len(results), len(tasks), inference, wall,
                                  memory, WORKERS)
    metrics.update({"rollouts_per_second": len(results) / wall if wall else None,
                    "worker_formula": formula, "source_seed": record["seed"],
                    "source_decision": record["decision"], "source_t": record["t"]})
    base._json_write(DEST / "logs/r0_replay.core_resources.json", metrics)
    print(json.dumps({"reproduction": record, "resources": metrics}, indent=2), flush=True)
    del fields, data, context, support, actor
    jax.clear_caches()


def _continuous_choice(decision: dict, z, support: dict) -> int:
    import numpy as np

    idx = int(decision["decision"])
    proposals = np.asarray(z["proposals"][idx], dtype=np.float64)
    rows = np.asarray(z["support_rows"][idx], dtype=np.int64)
    _, advantage, _, _, _ = base._project_candidates(
        proposals[:, :35], np.asarray(support["chunks"][rows], dtype=np.float64),
        support["action_std"], np.asarray(support["advantages"][rows], dtype=np.float64))
    previous = np.asarray(z["previous_proposal"][idx], dtype=np.float64)
    if np.all(np.isnan(previous)):
        previous = None
    choice, _, _ = base._select(z["vprime"][idx], z["u"][idx], z["nearest_A"][idx],
                                advantage, proposals, previous, continuous=True)
    return int(choice)


def _summarize(targeted: list[dict], r0: dict, repeats: list[dict]) -> dict:
    import numpy as np

    repeat_by_key = {(int(r["seed"]), int(r["decision"]), int(r["r"])): r for r in repeats}
    if len(repeat_by_key) != len(repeats):
        raise RuntimeError("duplicate decision-repeat rows")
    fields, data, context, support = _load_repeat_context()
    selections = {}
    for decision in targeted:
        seed, idx = int(decision["seed"]), int(decision["decision"])
        with np.load(OUT / f"diag/baseline_100k/episodes/seed_{seed}.npz", allow_pickle=False) as z:
            i = idx
            vprime = np.asarray(z["vprime"][i], dtype=np.float64)
            u = np.asarray(z["u"][i], dtype=np.float64)
            critic_score = vprime + np.maximum(0.0, u - base.TAU)
            selections[(seed, idx)] = {
                "existing_rule": int(decision["selected_index"]),
                "continuous_advantage": _continuous_choice(decision, z, support),
                "argmax_vprime": int(np.argmax(vprime)),
                "critic_argmax": int(np.argmax(critic_score)),
            }
    groups = {"overall": targeted}
    groups.update({str(t): [r for r in targeted if int(r["t"]) == t] for t in TARGET_T})
    result = {"target_decisions": len(targeted), "candidate_count": base.N,
              "repeat_indices": list(REPEATS), "by_group": {}}
    for name, decisions in groups.items():
        distribution = [0, 0, 0, 0, 0]
        r0_good_runs, r0_bad_runs, all_runs = [], [], []
        tied_best_means, all_candidates_means = [], []
        rule_means = {key: [] for key in ("existing_rule", "continuous_advantage", "argmax_vprime",
                                          "critic_argmax", "candidate_mean")}
        for decision in decisions:
            seed, idx = int(decision["seed"]), int(decision["decision"])
            original = [bool(x["success"]) for x in r0[(seed, idx)]]
            repeated = {r: repeat_by_key[(seed, idx, r)]["candidate_success"] for r in REPEATS}
            for i in range(base.N):
                successes = [original[i], bool(repeated[1][i]), bool(repeated[2][i]), bool(repeated[3][i])]
                distribution[sum(successes)] += 1
                all_runs.extend(successes[1:])
                (r0_good_runs if original[i] else r0_bad_runs).extend(successes[1:])
            scores01 = np.asarray(original, dtype=np.int8) + np.asarray(repeated[1], dtype=np.int8)
            tied = np.flatnonzero(scores01 == np.max(scores01))
            tied_best_means.append(float(np.mean([repeated[r][int(i)] for i in tied for r in (2, 3)])))
            all_candidates_means.append(float(np.mean([repeated[r][i] for i in range(base.N) for r in (2, 3)])))
            for rule, candidate in selections[(seed, idx)].items():
                rule_means[rule].append(float(np.mean([original[candidate], repeated[1][candidate],
                                                        repeated[2][candidate], repeated[3][candidate]])))
            rule_means["candidate_mean"].append(float(np.mean(
                [original[i] for i in range(base.N)] +
                [repeated[r][i] for r in REPEATS for i in range(base.N)])))
        result["by_group"][name] = {
            "decision_count": len(decisions), "candidate_count": len(decisions) * base.N,
            "success_count_distribution_0_to_4": distribution,
            "consistency": {
                "r0_success_candidates_r1_to_r3_success_rate": float(np.mean(r0_good_runs)) if r0_good_runs else None,
                "r0_failure_candidates_r1_to_r3_success_rate": float(np.mean(r0_bad_runs)) if r0_bad_runs else None,
                "all_candidates_r1_to_r3_success_rate": float(np.mean(all_runs)) if all_runs else None,
            },
            "split_choice_r2_r3_success_rate_mean_by_decision": float(np.mean(tied_best_means)) if tied_best_means else None,
            "all_32_r2_r3_success_rate_mean_by_decision": float(np.mean(all_candidates_means)) if all_candidates_means else None,
            "rule_selected_four_repeat_success_rate_mean": {
                key: float(np.mean(values)) if values else None for key, values in rule_means.items()
            },
        }
    del fields, data, context, support
    return result


def stage_repeat() -> None:
    import jax

    cap = base._read_cap()
    formula, targeted = _check_start(cap)
    if not (DEST / "r0_reproduction.json").is_file():
        raise FileNotFoundError("r=0 reproduction stage must run first")
    r0 = _r0_records(targeted)
    out_path = DEST / "repeats/decisions.jsonl"
    existing = base._jsonl_read(out_path)
    completed = {(int(r["seed"]), int(r["decision"]), int(r["r"])) for r in existing}
    required = {(int(row["seed"]), int(row["decision"]), r) for row in targeted for r in REPEATS}
    missing = [row for row in targeted for r in REPEATS if (int(row["seed"]), int(row["decision"]), r) not in completed]
    tasks = []
    for r in REPEATS:
        missing_at_r = [row for row in targeted if (int(row["seed"]), int(row["decision"]), r) not in completed]
        tasks.extend(_make_tasks(missing_at_r, r, "oracle-repeat"))
    if len(tasks) != len(missing) * base.N:
        raise RuntimeError("repeat rollout task count mismatch")
    fields, data, context, support = _load_repeat_context()
    actor = base._load_agent(context, 100_000)
    if actor["critic_tree_sha256"] != EXPECTED_CRITIC:
        raise RuntimeError(f"actual critic SHA mismatch: {actor['critic_tree_sha256']}")
    started = time.perf_counter()
    results, inference, wall, memory = _run_and_persist(tasks, actor, support, out_path, formula)
    records = base._jsonl_read(out_path)
    keys = {(int(r["seed"]), int(r["decision"]), int(r["r"])) for r in records}
    if len(keys) != len(records) or not required.issubset(keys):
        raise RuntimeError(f"repeat stage incomplete/duplicate: {len(required & keys)}/{len(required)}")
    del fields, data, context, support, actor
    jax.clear_caches()
    gc.collect()
    summary = _summarize(targeted, r0, records)
    base._json_write(DEST / "summary.json", summary)
    metrics = base._stage_metrics("repeat", started, len(results), len(tasks), inference, wall,
                                  memory, WORKERS)
    metrics.update({"rollouts_per_second": len(results) / wall if wall else None,
                    "expected_rollouts": 11136, "completed_this_run": len(results),
                    "total_completed_rollouts": len(required) * base.N,
                    "worker_formula": formula})
    base._json_write(DEST / "logs/repeat.core_resources.json", metrics)
    print(json.dumps({"summary": summary, "resources": metrics}, indent=2), flush=True)
    jax.clear_caches()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("r0-replay", "repeat"))
    stage = parser.parse_args().stage
    if stage == "r0-replay":
        stage_r0_replay()
    else:
        stage_repeat()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
