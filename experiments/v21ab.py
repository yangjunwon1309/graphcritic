#!/usr/bin/env python3
"""DIRECT v2.1ab: Can/Square label ablation (next-state BC, node only, MAP only, MAP teacher)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "third_party/dqc"),
                str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql")]
import numpy as np
import v21pm_cs as base
import v21rc as rc

OUT = ROOT / "outputs/robomimic/v21ab"
RC_OUT = ROOT / "outputs/robomimic/v21rc"
REPORT = ROOT / "docs/reports/v2.1ab_label_ablation.md"
rc.OUT = OUT                       # 메모리 감시 기록(logs/*.memory_abort.json)을 v21ab 아래에 쓴다
TASKS = ("canwo", "canwb", "sqwo", "sqwb")
VARIANTS = ("map", "node", "bc")   # MAP만 / MAP만 제거 / 다음 상태 BC
STEPS = (100_000, 150_000, 200_000, 250_000, 300_000)
SEEDSETS = ("s0", "s1")            # s0 = seed 0-49, s1 = seed 1000-1049


# ---------------------------------------------------------------- 라벨
def map_target(goals, energy):
    """MAP 목표. 해가 후보 하나와 같은 행(MAP 슬롯 없음)은 에너지가 가장 낮은 후보."""
    goals, energy = np.asarray(goals), np.asarray(energy, dtype=np.float64)
    slot = np.where(np.isfinite(energy[:, 16]), 16, np.argmin(energy[:, :16], axis=1))
    return goals[np.arange(len(goals)), slot]


def node_weights(energy):
    """MAP 슬롯을 뺀 가중치: w_j = exp(-(E_j - min E)) / sum, 후보 노드만."""
    node = np.asarray(energy, dtype=np.float64)[:, :16]
    best = node.min(axis=1, keepdims=True)
    weights = np.exp(-(node - np.where(np.isfinite(best), best, 0.0)))
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-300)


def own_target(task, states_norm, rows, phases, stats, raw):
    """자기 시연의 5 step 뒤 상태. 라벨 생성과 같은 좌표식(base.data_goal)과 정규화를 쓴다."""
    current = (np.asarray(states_norm[:, :23], np.float64) * np.asarray(stats["sigma_s"][:23])
               + np.asarray(stats["mu_s"][:23]))
    target = np.asarray(raw[rows + 5, :23], dtype=np.float64)
    phase = None if phases is None else np.asarray(phases, dtype=bool)[rows]
    value = base.data_goal(task, current, target, phase)
    return ((value - np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])).astype(np.float32)


def teacher_batch(task, ctx, state_norm, zhat, m, phase):
    """라벨과 같은 함수로 목표를 계산한다. 반환: MAP 목표 z (정규화 좌표)."""
    count = len(state_norm)
    out = base._make_teacher_batch(
        task, state_norm, np.zeros(count, np.int64), stats=ctx["stats"], constants=ctx["constants"],
        table=ctx["table"], graph_obs=ctx["raw"], phases=phase, zhat=zhat, mprev=m,
        allow_replacement=True, use_full_E=True, candidate_radius="full")
    return map_target(out["goals"], out["energy"])


def context(task):
    data, learning, cfg, stats = base._configure(task)
    constants = base._read_json(base._full_e_constants_path(task))
    table = base._candidate_table(task, data, stats)
    graph = data.graph_dir(0)
    return {"data": data, "learning": learning, "cfg": cfg, "stats": stats, "constants": constants,
            "table": table, "raw": base.np_load(graph / "states.npy"), "graph": graph}


def make_labels(task):
    import v21pf_flow as pf
    root = OUT / task
    full = root / "full/labels"
    base.labels(task, "full", output_dir=full, constants_path=base._full_e_constants_path(task),
                include_full_diagnostics=True)
    ctx = context(task)
    data, stats, raw = ctx["data"], ctx["stats"], ctx["raw"]
    offsets, actions = base.np_load(ctx["graph"] / "offsets.npy"), base.np_load(ctx["graph"] / "actions.npy")
    phases = base._phase_rows(task, data, np.arange(len(raw)), offsets, actions)
    src = {k: base.np_load(full / f"{k}.npy") for k in
           ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source_ids")}
    total, n = len(src["valid"]), len(raw)
    shapes = {"map": 1, "node": 16, "bc": 1}
    arrays = {}
    for variant, slots in shapes.items():
        folder = root / variant / "labels"
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("states", "zhat", "mprev", "valid"):
            link = folder / f"{name}.npy"
            link.unlink(missing_ok=True)
            link.symlink_to(os.path.relpath(full / f"{name}.npy", folder))
        arrays[variant] = {
            "goals": np.lib.format.open_memmap(folder / "goals.npy", mode="w+", dtype="float32", shape=(total, slots, 8)),
            "weights": np.lib.format.open_memmap(folder / "weights.npy", mode="w+", dtype="float32", shape=(total, slots))}
    valid = np.flatnonzero(src["valid"])
    own_present, distance = [], {"map": [], "node": [], "final": []}
    own_mass = {"node": [], "final": []}
    for lo in range(0, len(valid), 4096):
        at = valid[lo:lo + 4096]
        rows = np.asarray(src["source_ids"][at, 0], dtype=np.int64)
        goals, energy = np.asarray(src["goals"][at]), np.asarray(src["energy"][at])
        own = own_target(task, np.asarray(src["states"][at]), rows, phases, stats, raw)
        mapped, weights = map_target(goals, energy), node_weights(energy)
        arrays["map"]["goals"][at, 0], arrays["map"]["weights"][at, 0] = mapped, 1.0
        arrays["bc"]["goals"][at, 0], arrays["bc"]["weights"][at, 0] = own, 1.0
        arrays["node"]["goals"][at], arrays["node"]["weights"][at] = goals[:, :16], weights
        first = at < n                                       # 섭동 없는 사본만 비교에 쓴다
        gap = np.linalg.norm(goals[first] - own[first, None], axis=2)          # [B,17]
        final = np.asarray(src["weights"][at], np.float64)[first]
        is_own = (gap[:, :16] < 1e-3) & np.isfinite(energy[first, :16])
        own_present.append(is_own.any(axis=1))
        own_mass["final"].append((final[:, :16] * is_own).sum(axis=1))
        own_mass["node"].append((weights[first] * is_own).sum(axis=1))
        distance["final"].append((final * gap).sum(axis=1))
        distance["node"].append((weights[first] * gap[:, :16]).sum(axis=1))
        distance["map"].append(np.linalg.norm(mapped[first] - own[first], axis=1))
    for group in arrays.values():
        for array in group.values():
            array.flush()
    # 실행 경로(배치 1)와 라벨 경로(배치 1024)의 MAP 목표가 같은지 기록한다.
    pf.SOLVE_BATCH = 1
    probe = np.random.default_rng(0).choice(valid[valid < n], size=64, replace=False)
    worst = 0.0
    for i in probe:
        phase = None if phases is None else phases[[i]]
        z = teacher_batch(task, ctx, np.asarray(src["states"][[i]]), np.asarray(src["zhat"][[i]]),
                          np.asarray(src["mprev"][[i]]), phase)
        worst = max(worst, float(np.abs(z[0] - arrays["map"]["goals"][i, 0]).max()))
    present = float(np.concatenate(own_present).mean())
    pct = lambda parts: [float(v) for v in np.percentile(np.concatenate(parts), (50, 90))]
    summary = {"task": task, "rows": int(total), "valid": int(len(valid)),
               "own_successor_in_candidates": present,
               "own_successor_weight_mean": {k: float(np.concatenate(v).mean()) for k, v in own_mass.items()},
               "distance_to_own_successor_p50_p90": {k: pct(v) for k, v in distance.items()},
               "teacher_vs_label_max_abs": worst,
               "full": base._read_json(full / "summary.json"), "completed": present >= 0.95}
    base._write_json(root / "labels_summary.json", summary)
    if present < 0.95:             # 좌표나 행 대응이 어긋났다는 뜻이므로 학습으로 가지 않는다
        raise RuntimeError(f"{task}: own successor found in only {present:.3f} of rows")
    return summary


# ---------------------------------------------------------------- 평가
def flow_policy(task, ctx, variant, step):
    flow = base._flow_predictor(OUT / task / variant / "flow", int(step), condition_dim=46)
    inverse = ctx["learning"].inverse_predictor(0, clip=True)
    policy = base._online_choose(task, {}, {}, flow, inverse, ctx["stats"], ctx["constants"], ctx["table"])
    neighborhood = base._runtime_neighborhood(task, ctx["data"], ctx["stats"], ctx["constants"], ctx["table"])(0)
    return lambda **kw: policy(neighborhood=neighborhood, _inverse=inverse, _flow=flow, mode="1",
                               stats_arg=ctx["stats"], **kw)


def teacher_policy(task, ctx):
    """base._online_choose와 같은 순서. flow 출력 대신 결정마다 MAP 목표를 푼다."""
    import v21pf_flow as pf
    from v21gf_phase import phase_sequence
    pf._enable_pd_x64()
    pf.SOLVE_BATCH = 1             # 기본값 8192는 1건을 8192건으로 채워 풀어 매우 느리다
    data, stats, rule = ctx["data"], ctx["stats"], ctx["cfg"]["phase"]
    inverse = ctx["learning"].inverse_predictor(0, clip=True)
    neighborhood = base._runtime_neighborhood(task, data, stats, ctx["constants"], ctx["table"])(0)
    previous_cache, phase_cache = {}, {}

    def choose(*, observation, previous, seed, decision, frame, previous_action=None):
        seed, tracker = int(seed), None
        if rule == "hysteresis":
            tracker = phase_cache.get(seed)
            if frame == 0 or tracker is None:
                tracker = {"commands": [], "pending": None}
            if tracker["pending"] is not None:
                tracker["commands"].extend(float(v) for v in tracker["pending"])
                tracker["pending"] = None
            closed = bool(phase_sequence(np.asarray(tracker["commands"] + [0.0], np.float64))[-1])
        elif rule == "previous_action":
            closed = bool(previous_action is not None and float(previous_action[6]) > 0.0)
        else:
            closed = None
        state = data.state(observation, previous)
        state_norm = ((state - np.asarray(stats["mu_s"])) / np.asarray(stats["sigma_s"])).astype(np.float32)
        before = previous_cache.get(seed)
        m = int(before is not None)
        zhat = np.zeros(8, dtype=np.float32)
        if m:
            old_obs, old_phase = before
            phase_arg = None if closed is None else np.asarray([old_phase], dtype=bool)
            z = data.goal(old_obs[None], np.asarray(observation, np.float64)[None], phase_closed=phase_arg)[0]
            zhat = ((z - np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])).astype(np.float32)
        zbar = teacher_batch(task, ctx, state_norm[None], zhat[None], np.asarray([m], np.uint8),
                             None if closed is None else np.asarray([closed], dtype=bool))[0]
        action = np.clip(np.asarray(inverse(np.r_[state_norm, zbar][None])[0], np.float32), -1.0, 1.0)
        if tracker is not None:
            tracker["pending"] = action.reshape(5, 7)[:, 6].astype(np.float64).copy()
            phase_cache[seed] = tracker
        previous_cache[seed] = (np.asarray(observation, dtype=np.float64).copy(), closed)
        near = neighborhood.candidates(observation)
        return action, {"frame": int(frame), "decision": int(decision), "phase_closed": closed, "m": m,
                        "coherence": float(np.linalg.norm(zbar - zhat)) if m else None,
                        "eligible": int(near.E_size), "E_size": int(near.E_size),
                        "nearest_dist": float(near.nearest_dist), "zbar": zbar.astype(float).tolist()}
    return choose


def evaluate(task, variant, step, seed_name):
    """v21rc._eval_one의 base 경로와 같은 평가. 정책만 바꾼다."""
    import v21oc_oracle_continuous_adv as oc
    out = eval_dir(task, variant, step, seed_name)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    np.random.seed(0)
    import v21gf_data
    base.np_load = v21gf_data.load = rc._shared_mmap
    ctx = context(task)
    policy = teacher_policy(task, ctx) if variant == "teacher" else flow_policy(task, ctx, variant, step)
    rc._prepare_task_environment(task, ctx["cfg"])
    seeds, path = rc.SEEDSETS[seed_name], out / "episodes.jsonl"
    done = {int(e["seed"]): e for e in rc._jsonl_read(path)}
    todo = [s for s in seeds if s not in done]
    workers = int(os.environ["V21AB_WORKERS"])
    pool = oc.WorkerPool(workers, target=rc._rc_worker_main) if todo else None
    try:
        for seed in todo:
            pool.tasks.put({"kind": "eval", "eval_id": out.relative_to(OUT).as_posix(), "seed": int(seed),
                            "max_frames": rc.HORIZON, "capture_trajectory": True, "raw_observation": True,
                            "include_last_action": task == "canwo",
                            "truth_path": str(out / "sim_truth" / f"seed_{seed}.json")})
        while len(done) < len(seeds):
            message = pool.messages.get(timeout=180.0)
            kind, wid, payload = message[:3]
            if kind == "action_request":
                _, _, request, _, seed, decision, frame, obs, previous = message[:9]
                action, detail = policy(observation=obs, previous=previous, seed=seed, decision=decision,
                                        frame=frame, previous_action=message[9] if len(message) > 9 else None)
                pool.replies[wid].put((request, "ok", np.asarray(action, np.float32).reshape(35), detail))
            elif kind == "task_done":
                row = {k: payload[k] for k in ("seed", "success", "length", "decision_count", "decisions")}
                rc._jsonl_append(path, row)
                done[int(row["seed"])] = row
                print(f"{task} {variant} {step} {seed_name} {len(done)}/50 seed={row['seed']} success={int(row['success'])}", flush=True)
            elif kind in ("worker_error", "task_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
    finally:
        if pool is not None:
            pool.close()
    lengths = [int(done[s]["length"]) for s in seeds if done[s]["success"]]
    result = {"task": task, "variant": variant, "step": int(step), "seed_name": seed_name, "episodes": len(seeds),
              "successes": len(lengths), "success_length_p50": float(np.median(lengths)) if lengths else None,
              "workers": workers, "wall_seconds": time.perf_counter() - started, "completed": True}
    base._write_json(out / "summary.json", result)
    with (OUT / "progress.md").open("a", encoding="utf-8") as handle:
        handle.write(f"[{task} {variant} {step} {seed_name}] 성공 {len(lengths)}/50 ({result['success_length_p50']})\n")
    return result


# ---------------------------------------------------------------- 단계
def eval_dir(task, variant, step, seed_name):
    return OUT / task / variant / "eval" / f"{int(step)}_{seed_name}"


def stages():
    rows = [("labels", t) for t in TASKS]
    rows += [("eval", t, "teacher", 0, s) for t in TASKS for s in SEEDSETS]
    for variant in VARIANTS:
        for task in TASKS:
            rows.append(("flow", task, variant))
            rows += [("eval", task, variant, step, s) for step in STEPS for s in SEEDSETS]
    return rows + [("report",)]


def output_of(stage):
    kind, args = stage[0], stage[1:]
    if kind == "labels":
        return OUT / args[0] / "labels_summary.json"
    if kind == "flow":
        return OUT / args[0] / args[1] / "flow/summary.json"
    if kind == "eval":
        return eval_dir(*args) / "summary.json"
    return None                                    # report는 매번 다시 만든다


def completed(stage):
    path = output_of(stage)
    return path is not None and path.is_file() and base._read_json(path).get("completed") is True


def main():
    command, args = sys.argv[1], sys.argv[2:]
    if command == "list":                          # "완료/실행 <단계 인자>" 한 줄씩
        for stage in stages():
            print("완료" if completed(stage) else "실행", *stage)
        return
    if command != "report":
        import jax
        if jax.devices()[0].platform != "gpu":
            raise SystemExit("jax에 GPU가 없습니다")
    name = "_".join([command, *args])
    watch = rc.ProcessTreeMemoryWatch(name, int(os.environ["V21AB_MEMORY_MAX"]))
    watch.start()
    try:
        if command == "labels":
            make_labels(args[0])
        elif command == "flow":
            base._fit_flow(args[0], 0, output_dir=OUT / args[0] / args[1])
        elif command == "eval":
            evaluate(args[0], args[1], int(args[2]), args[3])
        elif command == "report":
            import v21ab_report
            v21ab_report.write(REPORT)
        else:
            raise SystemExit(2)
    finally:
        base._write_json(OUT / "logs" / f"{name}.memory.json", watch.close())


if __name__ == "__main__":
    main()
