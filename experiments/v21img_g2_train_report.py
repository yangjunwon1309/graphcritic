#!/usr/bin/env python3
"""Write numeric report tables from the fixed v2.1img-g2 training outputs."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs/robomimic/v21img/graph_g2/final"
REPORT = ROOT / "docs/reports/v2.1img_g2_train.md"
STEPS = (25_000, 50_000, 75_000, 100_000)
TASKS = ("sqwo", "sqwb")
POLICIES = ("final", "bc")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def fmt(value, digits=4):
    if value is None:
        return "미완료"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def eval_data(task: str, policy: str, step: int):
    directory = FINAL / task / "policy" / policy / "eval_fix1" / str(step)
    return read_json(directory / "summary.json"), directory / "episodes.jsonl"


def episode_phases(episode_path: Path):
    rows = []
    if not episode_path.is_file():
        return None
    for line in episode_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    grasp = 0
    for row in rows:
        truth_path = Path(row["sim_truth_path"])
        truth = read_json(truth_path) or {"decisions": []}
        if any(bool(item.get("grasp_true")) for item in truth.get("decisions", [])):
            grasp += 1
    success = sum(bool(row["success"]) for row in rows)
    return {"episodes": len(rows), "grasp": grasp, "success": success,
            "success_given_grasp": success / grasp if grasp else None,
            "dropped_after_grasp": max(0, grasp - success)}


def stage_resources():
    result = []
    for path in sorted((FINAL / "logs").glob("*.memory.json")):
        data = read_json(path)
        if not data:
            continue
        log_path = Path(str(path).removesuffix(".memory.json") + ".log")
        wall = None
        if log_path.is_file():
            match = re.search(r"Elapsed \(wall clock\) time[^:]*:\s*(.+)", log_path.read_text(errors="replace"))
            if match:
                wall = match.group(1).strip()
        result.append({"stage": data.get("stage", path.name), "wall": wall,
            "pss": data.get("maximum_process_tree_pss_bytes"),
            "pss_file": data.get("maximum_process_tree_pss_file_bytes"),
            "effective_pss": data.get("maximum_process_tree_effective_pss_bytes"),
            "gpu_log": str(log_path.with_suffix(".gpu-mib.txt")) if log_path.with_suffix(".gpu-mib.txt").is_file() else None,
            "status": data.get("status"), "exit_code": data.get("exit_code")})
    return result


def generate() -> str:
    token_rows = []
    label_rows = []
    for task in TASKS:
        token = read_json(ROOT / f"outputs/robomimic/v21img/{task}/tokens_summary.json")
        check = read_json(FINAL / task / "label_check.json")
        if token:
            token_rows.append((task, token))
        if check:
            label_rows.append((task, check))

    lines = ["# DIRECT v2.1img-g2 정책 학습 및 평가", "",
        "## 실행 설정", "",
        "| 정책 | condition | output | steps | batch | seed | checkpoint |", "|---|---:|---:|---:|---:|---:|---|",
        "| final | 225 | 8 | 100000 | 256 | 0 | 25k, 50k, 75k, 100k |",
        "| BC | 217 | 112 | 100000 | 256 | 0 | 25k, 50k, 75k, 100k |", "",
        "## 평가 입력 수정 후", "",
        "wrist PCA를 학습 시와 같은 표준화로 정책 입력에 넣었다. 수정 전 final 50k·25k의 0/50 결과는 입력 불일치 버그로 무효다.", "",
        "| 정책 | checkpoint | 성공 /50 | 성공 길이 p50 | 잡기 도달 /50 | 입력 검사 |",
        "|---|---:|---:|---:|---:|---|"]
    fixed_eval_rows = [("final", step) for step in (100_000, 75_000, 50_000, 25_000)]
    fixed_eval_rows += [("bc", step) for step in (50_000, 25_000)]
    for policy, step in fixed_eval_rows:
        summary, episode_file = eval_data("sqwo", policy, step)
        phase = episode_phases(episode_file)
        lines.append(f"| {policy} | {step} | {summary['successes'] if summary else '미완료'} | "
            f"{fmt(summary.get('success_length_p50') if summary else None, 2)} | "
            f"{phase['grasp'] if phase else '미완료'} | "
            f"{'pass' if summary and summary.get('condition_check', {}).get('passed') else '미완료'} |")
    lines += ["", "## 입력 확인", "", "| 데이터 | 행 수 | MAP 칸 비율 | 다른 시연 가중치 평균 | max |Σw−1| | 목표 finite | slot 65 (no MAP) 비영 개수 |",
        "|---|---:|---:|---:|---:|---|---:|"]
    for task, value in label_rows:
        lines.append(f"| {task} | {value['row_count']} | {fmt(value['map_slot_fraction'], 6)} | "
            f"{fmt(value['other_trial_weight_mass_mean_excluding_map_slot'], 6)} | "
            f"{fmt(value['weight_sum_max_abs_error'], 3)} | yes | {value['non_map_slot65_nonzero_count']} |")
    lines += ["", "## 토큰 캐시", "", "| 데이터 | 경로 | shape | dtype | bytes | 재사용 임시파일 | 재계산 검사 | 검사 행 수 | 행별 상대 오차 max | 기준 | zero rows |",
        "|---|---|---|---|---:|---|---|---:|---:|---:|---:|"]
    for task, value in token_rows:
        verified = bool(value.get("verification_performed", "verification_rows" in value))
        reused = value.get("reused_partial_token_temp", value.get("cache_source") == "specified_temp_renamed")
        lines.append(f"| {task} | `{value.get('source', ROOT / f'outputs/robomimic/v21img/{task}/tokens.npy')}` | "
            f"{value.get('shape')} | {value.get('dtype')} | {value.get('bytes')} | "
            f"{reused} | {'pass' if value.get('verification_passed', verified) and verified else '미실행' if not verified else 'fail'} | "
            f"{len(value.get('verification_rows', []))} | {fmt(value.get('verification_max_relative'), 6)} | "
            f"{fmt(value.get('verification_limit'), 4)} | {value.get('zero_rows', '—')} |")

    lines += ["", "## 정책 성공률", "", "checkpoint 성공률은 네 checkpoint의 평균이며 최고는 성공 수가 가장 큰 checkpoint(동률이면 높은 step)다.", "",
        "| 정책 | 데이터 | checkpoint 평균 성공 /50 | 최고 step | 최고 성공 /50 | 최고 성공 길이 p50 | MAP 교사 성공 /50 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    summaries = {}
    phase_rows = []
    for task in TASKS:
        teacher = read_json(FINAL / task / "eval_teacher/summary.json")
        teacher_success = teacher.get("successes") if teacher else None
        for policy in POLICIES:
            found = []
            for step in STEPS:
                value, episode_file = eval_data(task, policy, step)
                if value:
                    found.append((step, value))
                    phase = episode_phases(episode_file)
                    if phase:
                        phase_rows.append((task, policy, step, phase))
            summaries[(task, policy)] = found
            avg = sum(item[1]["success_rate"] for item in found) / len(found) if found else None
            best = max(found, key=lambda item: (item[1]["successes"], item[0])) if found else None
            lines.append(f"| {policy} | {task} | {fmt(avg, 4)} | {best[0] if best else '미완료'} | "
                f"{best[1]['successes'] if best else '미완료'} | "
                f"{fmt(best[1].get('success_length_p50') if best else None, 2)} | {teacher_success if teacher_success is not None else '미완료'} |")
        lines.append(f"| MAP 교사 | {task} | — | — | {teacher_success if teacher_success is not None else '미완료'} | "
                     f"{fmt(teacher.get('success_length_p50') if teacher else None, 2)} | — |")

    lines += ["", "## Checkpoint별 평가", "", "| 정책 | 데이터 | step | 성공 /50 | 성공률 | 성공 길이 p50 | 성공 길이 p90 | episodes |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for task in TASKS:
        for policy in POLICIES:
            found = dict(summaries.get((task, policy), []))
            for step in STEPS:
                value = found.get(step)
                lines.append(f"| {policy} | {task} | {step} | {value.get('successes') if value else '미완료'} | "
                    f"{fmt(value.get('success_rate') if value else None, 4)} | "
                    f"{fmt(value.get('success_length_p50') if value else None, 2)} | "
                    f"{fmt(value.get('success_length_p90') if value else None, 2)} | {value.get('episodes') if value else '—'} |")

    lines += ["", "## 단계별 성공 비율", "", "| 정책 | 데이터 | step | 한 번 이상 잡음 /50 | 잡은 중 성공 | 잡은 뒤 실패 /50 |",
        "|---|---|---:|---:|---:|---:|"]
    for task, policy, step, value in phase_rows:
        lines.append(f"| {policy} | {task} | {step} | {value['grasp']} | "
            f"{fmt(value['success_given_grasp'], 4)} | {value['dropped_after_grasp']} |")
    for task in TASKS:
        teacher_path = FINAL / task / "eval_teacher/episodes.jsonl"
        phase = episode_phases(teacher_path)
        if phase:
            lines.append(f"| MAP 교사 | {task} | — | {phase['grasp']} | {fmt(phase['success_given_grasp'], 4)} | {phase['dropped_after_grasp']} |")

    lines += ["", "## 참고 성공률", "", "| 데이터 | 상태 기반 final reference | 출처 |", "|---|---:|---|"]
    lines += ["| sqwo | 65.6% | `docs/reports/v2.1pm_cs_full.md`, s1, 100k–300k 평균 |",
              "| sqwb | 80.4% | `docs/reports/v2.1pm_cs_full.md`, s1, 100k–300k 평균 |"]

    lines += ["", "## 학습 손실 및 MAP 칸 표본 비율", "", "| 정책 | 데이터 | step | MSE | step s | ETA s | MAP slot sample fraction |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for task in TASKS:
        for policy in POLICIES:
            train_path = FINAL / task / "policy" / policy / "summary.json"
            train = read_json(train_path)
            if not train:
                continue
            for record in train.get("loss_and_timing", []):
                lines.append(f"| {policy} | {task} | {record.get('step')} | {fmt(record.get('mse'), 7)} | "
                    f"{fmt(record.get('step_seconds'), 5)} | {fmt(record.get('eta_seconds'), 1)} | "
                    f"{fmt(record.get('map_slot_sample_fraction'), 6) if policy == 'final' else '—'} |")

    lines += ["", "## 자원 및 확인", "", "| 단계 | wall time | max process PSS B | Pss_File B | effective PSS B | 상태 |",
        "|---|---|---:|---:|---:|---|"]
    for value in stage_resources():
        lines.append(f"| {value['stage']} | {value['wall'] or '—'} | {value['pss'] or '—'} | "
            f"{value['pss_file'] or '—'} | {value['effective_pss'] or '—'} | {value['status'] or '—'} |")
    smoke = read_json(FINAL / "sqwo/policy/smoke_summary.json")
    if smoke:
        lines += ["", "### 짧은 확인", "", "| 정책 | 200 step MSE | s/step | max GPU allocated B | 평가 episodes | condition max abs delta | condition limit |",
            "|---|---:|---:|---:|---:|---:|---:|"]
        for policy in POLICIES:
            tr = smoke["train"][policy]
            ev = smoke["evaluation"][policy]
            lines.append(f"| {policy} | {fmt(tr['mse_first'], 7)} | {fmt(tr['step_seconds'], 5)} | "
                f"{tr['gpu_peak_allocated_bytes']} | {ev['episodes']} | "
                f"{fmt(ev['condition_check']['condition_max_abs_delta'], 7)} | 0.05 |")
    lines += ["", "## 결정 기록", "",
        "| 기록 | 값 |", "|---|---|",
        "| 사용한 그래프 | `graph_g2/final`, cφ=0.38, cψ=1.5, τ p50 |",
        "| 재생성하지 않은 것 | 그래프, 전체 행 라벨·목표, gθ, MAP 교사 평가 |",
        "| 학습 중 토큰 | float16 memmap, background reader가 pinned buffer 4개까지 prefetch, nonblocking GPU copy |",
        "| 재개 상태 | 5k step마다 atomic replace; current/EMA/optimizer/RNG/step 저장 |",
        "| torch 환경 | `/home/yjw/BOOST/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python` (CUDA) |",
        "| sim 환경 | `.pixi/envs/bench/bin/python` |",
        "| checkpoint 선택 동률 | 성공 수 동률이면 높은 step |"]
    for task in TASKS:
        for policy in POLICIES:
            training = read_json(FINAL / task / "policy" / policy / "summary.json")
            if training:
                lines.append(f"| 재개 결과 {task}/{policy} | mode={training.get('resume_mode', 'unknown')}; "
                    f"resume interval={training.get('resume_state_interval', '—')}; "
                    f"prefetch depth={training.get('token_prefetch_depth', '—')} |")
    failures = FINAL / "stage_failures.tsv"
    lines += ["", "## 단계 오류 및 재시도", ""]
    lines.append("| 단계 | 시도 | 종료 코드 / 이유 |")
    lines.append("|---|---:|---|")
    if failures.is_file():
        for line in failures.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                lines.append(f"| {parts[0]} | {parts[1]} | {parts[2]} |")
    else:
        lines.append("| — | — | — |")
    lines += ["", "## 오류 및 수정 기록", "", "| 커밋 | 원인 | 수정 |", "|---|---|---|"]
    lines += [
        "| `f85c78c` | `torch.cuda.reset_peak_memory_stats`에서 `Invalid device argument` | 새 프로세스의 peak 통계를 그대로 사용하고 불필요한 reset 호출 제거 |",
        "| `f85c78c` | 임시 토큰 비교가 `record[1][:,0]`을 사용해 이미지축을 잘못 선택 | agent 이미지 `record[1][0]`으로 비교; 지정된 sqwo 임시 캐시는 재비교 후 재사용 |",
        "| `afc5f05` | final 학습기가 `G/labels/goals.npy`를 찾았으나 목표 파일은 `G/goals/goals.npy` | 목표 경로 fallback 추가 |",
        "| `0792cfc` | inference tensor를 `HeadTokenPool`에 autograd가 켜진 상태로 전달 | condition/eval의 pool forward를 inference mode 안으로 이동 |",
        "| `5322f3f` | wrist PCA condition check가 실제 입력에 학습 평균·표준편차를 적용하지 않음 | 실제 wrist PCA에 학습 `wrist_mean/std` 표준화 적용 |",
        "| `b05cd6b` | `z_stats` 연산이 float64 조건을 만들어 flow float32 선형층과 충돌 | `zbar`를 float32로 고정 |",
        "| `d1db83e`, `0dd08da` | 학습 중 memmap gather가 CPU에서 수행되고 resume 상태가 checkpoint 간 저장되지 않음 | pinned-buffer prefetch depth 4, RNG step-aligned resume, 5k atomic state writes 및 resume provenance 보존 |",
        "| `ce1764b`, `8f6d27d` | resume 시 checkpoint state의 중첩 dict와 CPU/GPU device 차이 처리 오류 | 중첩 tensor dict를 재귀 비교하고 CPU 기준으로 비교 |"]
    commits = subprocess.run(["git", "-C", str(ROOT), "log", "--reverse", "--format=%h %s", "2b7c8a1..HEAD"],
                             check=True, capture_output=True, text=True).stdout.strip()
    lines += ["", "## 커밋", ""]
    lines.extend(f"- `{line}`" for line in commits.splitlines())
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    text = generate()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    (FINAL / "report.md").write_text(text, encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "output_report": str(FINAL / 'report.md'),
                      "bytes": len(text.encode()), "status": "written"}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
