"""v2.1ab 보고서: 수치만 쓴다."""
import json
from pathlib import Path

import numpy as np
import v21ab as ab
import v21pm_cs as base
import v21rc as rc

NAMES = {"canwo": "Can WO20", "canwb": "Can WB20", "sqwo": "Square WO50", "sqwb": "Square WB50"}
ROWS = (("bc", "다음 상태 BC"), ("node", "MAP만 제거 (노드)"), ("map", "MAP만"), ("direct", "DIRECT 최종 (노드 + MAP)"))
# 기존 보고서 값 (다시 실행하지 않는다)
ACTION_BC = {"canwo": "56.0 (217.0)", "canwb": "53.3 (206.7)", "sqwo": "24.0 (287.2)", "sqwb": "41.3 (232.2)"}
OLD_TEACHER = {"canwo": "88 (115.5)", "canwb": "94 (104)", "sqwo": "80 (156)", "sqwb": "80 (120)"}


def folder(task, variant, step, seeds):
    if variant == "direct":                       # v2.1rc가 데스크탑에서 다시 평가한 최종 정책
        return ab.RC_OUT / task / "base" / f"off_{step}_{seeds}"
    return ab.eval_dir(task, variant, step, seeds)


def episodes(task, variant, step):
    rows = []
    for seeds in ab.SEEDSETS:
        where = folder(task, variant, step, seeds)
        for ep in rc._jsonl_read(where / "episodes.jsonl"):
            truth = json.loads((where / "sim_truth" / f"seed_{ep['seed']}.json").read_text())["decisions"]
            rows.append((ep, truth))
    return rows


def score(rows):
    lengths = [ep["length"] for ep, _ in rows if ep["success"]]
    return 100 * len(lengths) / len(rows), float(np.median(lengths)) if lengths else float("nan")


def phases(rows):
    """에피소드 비율(%): 한 번이라도 잡음, 잡은 에피소드 중 성공, 잡은 뒤 놓침."""
    held = [[bool(t["grasp_true"]) for t in truth] for _, truth in rows]
    grasped = [any(h) for h in held]
    success = [bool(ep["success"]) for ep, _ in rows]
    dropped = [any(h[i - 1] and not h[i] and any(v > 0 for v in truth[i]["gripper_command"])
                   for i in range(1, len(h))) for h, (_, truth) in zip(held, rows)]
    count = max(1, sum(grasped))
    return (100 * sum(grasped) / len(rows), 100 * sum(g and s for g, s in zip(grasped, success)) / count,
            100 * sum(dropped) / count)


def write(path: Path):
    line, header = [], "| 정책 | " + " | ".join(NAMES[t] for t in ab.TASKS) + " |"
    rule = "|---|" + "---:|" * len(ab.TASKS)
    data = {(t, v, s): episodes(t, v, s) for t in ab.TASKS for v, _ in ROWS for s in ab.STEPS}
    teacher = {t: episodes(t, "teacher", 0) for t in ab.TASKS}
    line += ["# DIRECT v2.1ab — Can·Square 라벨 절제", "", "## 1. 성공률 % (성공 길이 p50)", "",
             "flow 정책은 100k–300k checkpoint 5개 평균, checkpoint마다 seed 0–49와 1000–1049 합산 100 에피소드. "
             "길이는 checkpoint별 p50의 평균. MAP 교사는 100 에피소드 1회.", "", header, rule]
    for variant, name in ROWS:
        cells = []
        for t in ab.TASKS:
            values = [score(data[t, variant, s]) for s in ab.STEPS]
            top = int(np.argmax([v[0] for v in values]))
            cells.append(f"{np.mean([v[0] for v in values]):.1f} ({np.nanmean([v[1] for v in values]):.1f}), "
                         f"최고 {values[top][0]:.0f} @{ab.STEPS[top] // 1000}k")
        line.append(f"| {name} | " + " | ".join(cells) + " |")
    line.append("| MAP 교사 직접 실행 | " + " | ".join("{:.0f} ({:.1f})".format(*score(teacher[t])) for t in ab.TASKS) + " |")
    line += ["", "참조 (기존 보고서 값, 평가 규칙이 다름)", "", header, rule,
             "| 행동 BC, 상위 checkpoint 3개 × 50 에피소드 평균 (v2.1e, v2.1wb) | " + " | ".join(ACTION_BC[t] for t in ab.TASKS) + " |",
             "| 이전 교사: 노드 최소 비용, 움직임 항 없음, 50 에피소드 (v2.1gf) | " + " | ".join(OLD_TEACHER[t] for t in ab.TASKS) + " |"]
    line += ["", "## 2. checkpoint별 성공 /100 (성공 길이 p50)", "",
             "| 데이터 | 정책 | " + " | ".join(f"{s // 1000}k" for s in ab.STEPS) + " |", "|---|---|" + "---:|" * len(ab.STEPS)]
    for t in ab.TASKS:
        for variant, name in ROWS:
            line.append(f"| {NAMES[t]} | {name} | " + " | ".join("{:.0f} ({:.1f})".format(*score(data[t, variant, s])) for s in ab.STEPS) + " |")
    line += ["", "## 3. 단계별 비율 % (sim 참값, flow는 checkpoint 5개 합산 500 에피소드, 교사는 100)", "",
             "| 데이터 | 정책 | 한 번이라도 잡음 | 잡은 에피소드 중 성공 | 잡은 뒤 놓침 |", "|---|---|---:|---:|---:|"]
    for t in ab.TASKS:
        for variant, name in (*ROWS, ("teacher", "MAP 교사")):
            rows = teacher[t] if variant == "teacher" else [r for s in ab.STEPS for r in data[t, variant, s]]
            line.append(f"| {NAMES[t]} | {name} | " + " | ".join(f"{v:.1f}" for v in phases(rows)) + " |")
    line += ["", "## 4. 라벨 (섭동 없는 사본)", "",
             "| 데이터 | 유효 행 | MAP 슬롯 비율 | 자기 다음 상태의 가중치: 최종 / 노드 | 자기 다음 상태까지 거리 p50 / p90: MAP만 | 노드 | 최종 | 교사–라벨 최대 차이 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t in ab.TASKS:
        s = base._read_json(ab.OUT / t / "labels_summary.json")
        own, gap = s["own_successor_weight_mean"], s["distance_to_own_successor_p50_p90"]
        cell = lambda k: f"{gap[k][0]:.3f} / {gap[k][1]:.3f}"
        slot = s["full"]["candidate_radius_diagnostics"]["MAP_slot_fraction"]
        line.append(f"| {NAMES[t]} | {s['valid']} | {slot:.4f} | {own['final']:.3f} / {own['node']:.3f} | {cell('map')} | {cell('node')} | {cell('final')} | {s['teacher_vs_label_max_abs']:.2e} |")
    line += ["", "거리는 정규화한 목표 좌표(8차원)의 유클리드 거리.", "", "## 5. 단계별 자원", "", "```",
             (ab.OUT / "logs/stages.txt").read_text().rstrip(), "```", ""]
    path.write_text("\n".join(line), encoding="utf-8")
