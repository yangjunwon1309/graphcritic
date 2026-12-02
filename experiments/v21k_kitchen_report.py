#!/usr/bin/env python3
"""Assemble the numeric-only v2.1k Kitchen partial report from gate outputs."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/kitchen/v21k/partial"
TRAIN = OUT / "train_graph"
EVAL = OUT / "eval"
REPORT = ROOT / "docs/reports/v2.1k_kitchen_bc_graph.md"
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
GOALS = ("microwave", "kettle", "light switch", "slide cabinet")


def read(path):
    return json.loads(Path(path).read_text())


def fmt(value, digits=6):
    if value is None: return "—"
    if isinstance(value, str): return value
    if isinstance(value, bool): return "통과" if value else "실패"
    if isinstance(value, int): return f"{value:,}"
    if not math.isfinite(float(value)): return "inf" if value > 0 else "-inf" if value < 0 else "—"
    return f"{float(value):.{digits}f}"


def mean(values):
    vals = [float(x) for x in values if x is not None]
    return sum(vals) / len(vals) if vals else None


def quantile(values, qs=(.1, .5, .9, .99)):
    import numpy as np
    a = np.asarray(values, dtype=np.float64)
    return [float(x) for x in np.quantile(a, qs)] if len(a) else [None] * len(qs)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def screen_summary() -> dict:
    selection = read(EVAL / "screen/selection.json")
    return selection


def final_summary() -> dict:
    rows = read_jsonl(EVAL / "final/episodes.jsonl")
    selection = screen_summary()["selected_steps"]
    result = {}
    for condition in ("BC", "GSR", "GC"):
        per_step = []
        for step in selection[condition]:
            eid = f"FINAL-{condition}-{step}"
            matched = [r for r in rows if r["eval_id"] == eid]
            if len(matched) != 50:
                raise RuntimeError(f"final records incomplete for {eid}: {len(matched)}")
            record = {"condition": condition, "step": int(step), "episodes": 50,
                      "normalized_score_mean": mean([r["normalized_score"] for r in matched]),
                      "success_rate": mean([int(r["success"]) for r in matched]),
                      "normalized_score_280_mean": mean([r["normalized_score_280"] for r in matched]),
                      "success_280_rate": mean([int(r["success_280"]) for r in matched]),
                      "goal_completion_rates": {
                          goal: mean([int(r["goal_first_frames"].get(goal) is not None) for r in matched])
                          for goal in GOALS}}
            per_step.append(record)
        best = max(per_step, key=lambda row: (row["normalized_score_mean"], row["step"]))
        result[condition] = {"checkpoints": per_step,
                             "top3_mean_normalized_score": mean([x["normalized_score_mean"] for x in per_step]),
                             "top3_mean_success_rate": mean([x["success_rate"] for x in per_step]),
                             "top3_mean_normalized_score_280": mean([x["normalized_score_280_mean"] for x in per_step]),
                             "top3_mean_goal_completion_rates": {
                                 goal: mean([x["goal_completion_rates"][goal] for x in per_step])
                                 for goal in GOALS},
                             "best": best}
    return result


def selection_metrics(rows):
    traces = [trace for row in rows if row.get("condition") == "GC"
              for trace in row.get("selection_trace", [])]
    if not traces:
        return {"decisions": 0}
    stages = {key: sum(trace.get("stage") == key for trace in traces) for key in "abcd"}
    selected_u = [float(t["selected_u"]) for t in traces]
    selected_a = [float(t["selected_A"]) for t in traces]
    return {"decisions": len(traces), "stage_counts": stages,
            "argmax_vprime_difference_fraction": mean([int(t["selected_differs_from_argmax"]) for t in traces]),
            "selected_A_mean": mean(selected_a), "selected_A_zero_fraction": mean([int(x == 0.0) for x in selected_a]),
            "selected_u_mean": mean(selected_u),
            "selected_u_p10_p50_p90_p99": quantile(selected_u),
            "selected_u_top10pct_fraction": mean([int(t["selected_u_top10pct"]) for t in traces])}


def time_v(path):
    text = Path(path).read_text(errors="replace") if Path(path).is_file() else ""
    elapsed = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(.+)", text)
    status = re.search(r"Exit status:\s*(\d+)", text)
    return (elapsed.group(1).strip() if elapsed else None,
            int(status.group(1)) if status else None)


def elapsed_seconds(value):
    if value is None:
        return None
    parts = [float(part) for part in value.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return float(parts[0])


def resource_rows():
    names = ("g0", "convert", "prepare", "g1", "build", "b0", "train-bc", "train-graph",
             "e0", "calib", "p0", "p1", "screen", "select", "final")
    result = []
    for name in names:
        metrics_path = OUT / "logs" / f"{name}.memory.json"
        if not metrics_path.is_file():
            result.append({"stage": name})
            continue
        watch = read(metrics_path)
        elapsed, timerc = time_v(OUT / "logs" / f"{name}.time-v.txt")
        detail_path = {"e0": EVAL / "e0.json", "calib": EVAL / "calib.json", "p0": EVAL / "p0.json",
                       "p1": EVAL / "p1.json", "screen": EVAL / "screen/resources.json",
                       "final": EVAL / "final/resources.json"}.get(name)
        detail = read(detail_path) if detail_path and detail_path.is_file() else {}
        worker_pss = detail.get("max_worker_pss_bytes")
        if name == "p1":
            worker_pss = max([m.get("max_pss_bytes", 0) for m in
                              detail.get("sequential_worker_memory", []) + detail.get("parallel_worker_memory", [])] or [0])
        result.append({"stage": name, "memory_max_bytes": watch.get("memory_cap_bytes"),
                       "W": detail.get("W"),
                       "wall_seconds": detail.get("wall_seconds", elapsed_seconds(elapsed)),
                       "episodes_per_second": detail.get("episodes_per_second"),
                       "inference_occupancy": detail.get("inference_occupancy"),
                       "max_process_tree_pss_bytes": watch.get("max_process_tree_pss_bytes"),
                       "max_process_tree_rss_bytes": watch.get("max_process_tree_rss_bytes_record_only"),
                       "max_worker_pss_bytes": worker_pss,
                       "exit_code": watch.get("exit_code", timerc)})
    return result


def retry_resource_rows():
    result = []
    for name in ("g0", "build", "e0"):
        base = OUT / "logs" / "intermediate" / f"{name}_attempt1"
        metrics_path = base / f"{name}.memory.json"
        if not metrics_path.is_file():
            continue
        watch = read(metrics_path)
        elapsed, timerc = time_v(base / f"{name}.time-v.txt")
        result.append({"stage": f"{name} attempt 1", "memory_max_bytes": watch.get("memory_cap_bytes"),
                       "wall_seconds": elapsed_seconds(elapsed),
                       "max_process_tree_pss_bytes": watch.get("max_process_tree_pss_bytes"),
                       "max_process_tree_rss_bytes": watch.get("max_process_tree_rss_bytes_record_only"),
                       "exit_code": watch.get("exit_code", timerc)})
    return result


def main():
    import numpy as np
    g0 = read(TRAIN / "g0.json")
    prepare = read(TRAIN / "prepare.json")
    g1 = read(TRAIN / "g1.json")
    build = read(TRAIN / "build.json")
    g2 = read(TRAIN / "g2.json")
    g3 = read(TRAIN / "g3.json")
    b0 = read(TRAIN / "b0.json")
    bc = read(TRAIN / "bc_training.json")
    graph = read(TRAIN / "graph_training.json")
    e0 = read(EVAL / "e0.json")
    calib = read(EVAL / "calib.json")
    p0 = read(EVAL / "p0.json")
    p1 = read(EVAL / "p1.json")
    screen = screen_summary()
    final = final_summary()
    screen_rows = read_jsonl(EVAL / "screen/episodes.jsonl")
    final_rows = read_jsonl(EVAL / "final/episodes.jsonl")
    status = {"G0": g0["passed"], "G1": g1["passed"], "G2": g2["passed"], "G3": g3["passed"],
              "B0": b0["passed"], "E0": e0["passed"], "P0": p0["passed"], "P1": p1["passed"]}
    if not all(status.values()): raise RuntimeError(f"report blocked by failed gates: {status}")
    report = ["# Graph Critic v2.1k Kitchen partial — BC·GRAPH 학습과 BC·GSR·Graph Critic 평가", "",
              "## 1. 동기화와 게이트", "",
              "| 항목 | 값 |", "|---|---:|",
              f"| 브랜치 | `{g0['repositories']['root']['branch']}` |",
              f"| G0 root HEAD | `{g0['repositories']['root']['head']}` |",
              f"| QC HEAD | `{g0['submodule_pointers']['third_party/qc']['head']}` |",
              f"| FQL HEAD | `{g0['submodule_pointers']['third_party/fql']['head']}` |",
              f"| DQC HEAD | `{g0['submodule_pointers']['third_party/dqc']['head']}` |",
              f"| Git clean G0 | {fmt(g0['passed'])} |",
              f"| 데이터 SHA256 | `{g0['dataset']['sha256']}` |",
              f"| 데이터 episode / step | {fmt(g0['dataset']['episodes'])} / {fmt(g0['dataset']['steps'])} |",
              f"| EDA graph nodes / goal nodes / edges | {fmt(g0['eda_graph']['node_count'])} / {fmt(g0['eda_graph']['goal_nodes'])} / {fmt(g0['eda_graph']['edge_count'])} |",
              f"| EDA finite C nodes | {fmt(g0['eda_graph']['finite_C_node_count'])} / 31,690 |",
              f"| bench pixi.lock 동일 | {fmt(g0['bench_lock_matches_origin_quasi_develop'])} |",
              "", "| Gate | 결과 | 주요 수치 |", "|---|---:|---|",
              f"| G0 | {fmt(g0['passed'])} | hash, 621 demos, 156,560 steps, graph 31,690 / 62 / 1,546,280 |",
              f"| G1 | {fmt(g1['passed'])} | goal demos {fmt(g1['goal_episode_count'])}; dropped rows {fmt(g1['dropped_postgoal_rows'])}; critic excluded {fmt(g1['critic_loss_rows_excluded_incomplete_demo_tail'])}; direct starts {fmt(g1['k_le_5_direct_target_start_rows'])}; target error {fmt(g1['direct_target_gamma_pow_max_abs_error'])} |",
              f"| G2 | {fmt(g2['passed'])} | goal rows C≤C0 {fmt(g2['goal_rows_C_le_C0'])}; finite C nodes {fmt(g2['finite_C_nodes'])}/{fmt(g2['total_C_nodes'])} |",
              f"| G3 | {fmt(g3['passed'])} | rows {fmt(g3['weight_rows'])}; zero fraction {fmt(g3['zero_weight_fraction'])}; NaN {fmt(g3['nan_rows'])}; negative {fmt(g3['negative_rows'])} |",
              f"| B0 | {fmt(b0['passed'])} | actor [20,144]; critic {b0['critic_head_output_shapes'].get('GRAPH')}; external weight error {fmt(b0['external_weight_alignment']['GRAPH']['first_batch_max_abs_error'])} |",
              f"| E0 | {fmt(e0['passed'])} | horizon {fmt(e0['ready']['horizon'])}; observation {e0['reset_observation_shape']}; first observation max abs difference {fmt(e0['first_observation_max_abs_difference'])} |",
              f"| P0 | {fmt(p0['passed'])} | P_main {fmt(p0['P_main_bytes'])}; P_w {fmt(p0['P_w_bytes'])}; physical cores {fmt(p0['physical_cores'])}; W {fmt(p0['W'])}; MemoryMax {fmt(p0['memory_cap_bytes'])} |",
              f"| P1 | {fmt(p1['passed'])} | W {fmt(p1['W'])}; comparisons {fmt(len(p1['comparisons']))}; failed {fmt(sum(not x['passed'] for x in p1['comparisons']))} |",
              "", "## 2. 데이터와 규약", "",
              "| 항목 | 값 |", "|---|---:|",
              f"| 원본 rows | {fmt(prepare['dataset_rows'])} |",
              f"| goal episodes | {fmt(prepare['goal_episode_count'])} |",
              f"| goal frame 이후 버린 rows | {fmt(prepare['dropped_postgoal_rows'])} |",
              f"| critic loss에서 제외 rows | {fmt(build['critic_loss_excluded_rows'])} |",
              f"| 유한 C rows / fraction | {fmt(build['finite_cost_rows'])} / {fmt(build['finite_cost_row_fraction'])} |",
              f"| 흡수 goal protocol goal demos | {fmt(prepare['goal_episode_count'])} |",
              "", "## 3. GSR 가중치와 τ", "",
              "| 항목 | 값 |", "|---|---:|",
              f"| β1 / β2 / α / M / K | {fmt(2.0)} / {fmt(0.25)} / {fmt(1.0)} / 16 / 16 |",
              f"| GSR weight p10 / p50 / p90 | {' / '.join(fmt(x) for x in build['G3'].get('weight_p10_p50_p90', []))} |",
              f"| weight 0 fraction | {fmt(build['G3']['zero_weight_fraction'])} |",
              f"| ESS | {fmt(build['G3']['ess'])} |",
              f"| τ | {fmt(calib['tau'])} |",
              f"| self-u p50 / p90 / p99 | {fmt(calib['self_u_p50'])} / {fmt(calib['self_u_p90'])} / {fmt(calib['self_u_p99'])} |",
              "", "## 4. 학습과 checkpoint SHA256", "",
              "| Run | Wall seconds | Evaluation calls | Checkpoint step | SHA256 |", "|---|---:|---:|---:|---|"]
    for record in (bc, graph):
        for checkpoint in record["checkpoints"]:
            report.append(f"| {record['run']} | {fmt(record['wall_seconds'])} | {fmt(record['training_evaluation_calls'])} | {fmt(checkpoint['step'])} | `{checkpoint['sha256']}` |")
    report += ["", "## 5. 선별 stage", "",
               "| 조건 | Checkpoint | 정규화 점수 mean | 성공률 | 280 step 점수 mean | 선택 상위 3 |",
               "|---|---:|---:|---:|---:|---:|"]
    for condition in ("BC", "GSR", "GC"):
        rows = screen["conditions"][condition]["checkpoints"]
        for row in rows:
            report.append(f"| {condition} | {fmt(row['step'])} | {fmt(row['normalized_score_mean'])} | {fmt(row['success_rate'])} | {fmt(row['normalized_score_280_mean'])} | {fmt(row['selected'])} |")
        report.append(f"| {condition} | 6개 평균 | {fmt(mean([r['normalized_score_mean'] for r in rows]))} | {fmt(mean([r['success_rate'] for r in rows]))} | {fmt(mean([r['normalized_score_280_mean'] for r in rows]))} | — |")
        late = [r for r in rows if int(r["step"]) >= 100_000]
        report.append(f"| {condition} | 100k–300k 평균 | {fmt(mean([r['normalized_score_mean'] for r in late]))} | {fmt(mean([r['success_rate'] for r in late]))} | {fmt(mean([r['normalized_score_280_mean'] for r in late]))} | — |")
        best = max(rows, key=lambda r: (r["normalized_score_mean"], r["step"]))
        report.append(f"| {condition} | 최고 {fmt(best['step'])} | {fmt(best['normalized_score_mean'])} | {fmt(best['success_rate'])} | {fmt(best['normalized_score_280_mean'])} | — |")
    report += ["", "## 6. 최종 stage", "",
               "| 조건 | Checkpoint | 정규화 점수 mean | 성공률 | 280 step 점수 mean | 280 step 성공률 | microwave | kettle | light switch | slide cabinet |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for condition in ("BC", "GSR", "GC"):
        for row in final[condition]["checkpoints"]:
            goals = row["goal_completion_rates"]
            report.append(f"| {condition} | {fmt(row['step'])} | {fmt(row['normalized_score_mean'])} | {fmt(row['success_rate'])} | {fmt(row['normalized_score_280_mean'])} | {fmt(row['success_280_rate'])} | "
                          + " | ".join(fmt(goals[g]) for g in GOALS) + " |")
        best = final[condition]["best"]
        top3_goals = final[condition]["top3_mean_goal_completion_rates"]
        report.append(f"| {condition} | 상위 3 평균 | {fmt(final[condition]['top3_mean_normalized_score'])} | {fmt(final[condition]['top3_mean_success_rate'])} | {fmt(final[condition]['top3_mean_normalized_score_280'])} | — | "
                      + " | ".join(fmt(top3_goals[g]) for g in GOALS) + " |")
        report.append(f"| {condition} | 최고 {fmt(best['step'])} | {fmt(best['normalized_score_mean'])} | {fmt(best['success_rate'])} | {fmt(best['normalized_score_280_mean'])} | {fmt(best['success_280_rate'])} | "
                      + " | ".join(fmt(best['goal_completion_rates'][g]) for g in GOALS) + " |")
    report += ["", "## 7. Graph Critic 선택 지표", ""]
    for stage, rows in (("선별", screen_rows), ("최종", final_rows)):
        metrics = selection_metrics(rows)
        stages = metrics.get("stage_counts", {})
        p = metrics.get("selected_u_p10_p50_p90_p99", [None] * 4)
        report += [f"### {stage}", "",
                   "| 결정 수 | a | b | c | d | argmax V′와 다름 | 선택 A 평균 | 선택 A=0 | 선택 u 평균 | u p10 | u p50 | u p90 | u p99 | u 상위 10% |",
                   "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                   f"| {fmt(metrics.get('decisions'))} | {fmt(stages.get('a'))} | {fmt(stages.get('b'))} | {fmt(stages.get('c'))} | {fmt(stages.get('d'))} | {fmt(metrics.get('argmax_vprime_difference_fraction'))} | {fmt(metrics.get('selected_A_mean'))} | {fmt(metrics.get('selected_A_zero_fraction'))} | {fmt(metrics.get('selected_u_mean'))} | {' | '.join(fmt(x) for x in p)} | {fmt(metrics.get('selected_u_top10pct_fraction'))} |", ""]
    report += ["## 8. 단계별 자원", "",
               "| Stage | MemoryMax bytes | W | Wall seconds | Episodes/s | Inference occupancy | Max PSS bytes | Max RSS bytes (기록) | Worker max PSS bytes | Exit code |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in resource_rows():
        report.append("| " + " | ".join(fmt(row.get(key)) for key in (
            "stage", "memory_max_bytes", "W", "wall_seconds", "episodes_per_second", "inference_occupancy",
            "max_process_tree_pss_bytes", "max_process_tree_rss_bytes", "max_worker_pss_bytes", "exit_code")) + " |")
    retries = retry_resource_rows()
    if retries:
        report += ["", "### 보존된 재시도 stage", "",
                   "| Stage | MemoryMax bytes | Wall seconds | Max PSS bytes | Max RSS bytes (기록) | Exit code |",
                   "|---|---:|---:|---:|---:|---:|"]
        for row in retries:
            report.append("| " + " | ".join(fmt(row.get(key)) for key in (
                "stage", "memory_max_bytes", "wall_seconds", "max_process_tree_pss_bytes",
                "max_process_tree_rss_bytes", "exit_code")) + " |")
    code_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    root_commits = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "--reverse", "--format=%H%x09%s", "origin/quasi_develop..HEAD"],
        text=True).splitlines()
    qc_status = subprocess.check_output(["git", "-C", str(ROOT / "third_party/qc"), "status", "--short"], text=True).strip()
    fql_status = subprocess.check_output(["git", "-C", str(ROOT / "third_party/fql"), "status", "--short"], text=True).strip()
    dqc_status = subprocess.check_output(["git", "-C", str(ROOT / "third_party/dqc"), "status", "--short"], text=True).strip()
    report += ["", "## 9. 산출물과 커밋", "",
               f"| 산출물 | `{OUT.relative_to(ROOT)}` |",
               f"| 코드 HEAD (보고서 생성 시점) | `{code_head}` |",
               f"| QC 변경 | {'변경 없음' if not qc_status else qc_status} |",
               f"| FQL 변경 | {'변경 없음' if not fql_status else fql_status} |",
               f"| DQC 변경 | {'변경 없음' if not dqc_status else dqc_status} |",
               "", "### Root 커밋 목록 (보고서 커밋 전)", "",
               "| Hash | 제목 |", "|---|---|"]
    for line in root_commits:
        commit_hash, subject = line.split("\t", 1)
        report.append(f"| `{commit_hash}` | {subject} |")
    report += ["", "보고서 파일은 아래 root push 명령의 커밋으로 추가됩니다. 커밋 후 명령의 `git log` 출력에 표시됩니다.",
               "", "## push 명령", "",
               "submodule 커밋: QC 변경 없음, FQL 변경 없음, DQC 변경 없음. Root 커밋은 위 표와 보고서 커밋입니다.", "",
               "```bash",
               "cd /home/yjw/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic",
               "cd /home/yjw/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master",
               "cd /home/yjw/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic",
               "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1k",
               "```", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(str(REPORT))


if __name__ == "__main__":
    main()
