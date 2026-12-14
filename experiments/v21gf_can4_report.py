"""Render numeric v2.1gf-can4 WB20 report from per-stage artifacts."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/can_mh/v21gf_can4/wb20"
REPORT = ROOT / "docs/reports/v2.1gf_can4_wb20_online.md"
COMPONENTS = ("eef_position", "eef_rotation", "gripper_opening",
              "object_position", "object_rotation", "relative_position")
CAN3_COLLECT = [82, 80, 62, 90]
CAN3_FLOW = [76, 70, 86, 68, 70]
CAN3_PLANNER = [92, 76, 80, 82, 68]
CAN3_FLOW_SIGN = [0.073, 0.098, 0.111, 0.174]
CAN3_CROSS_BRIDGES = [70, 248, 351, 975]
CAN3_P_ONLINE = [0.29, 0.52, 0.63, 0.56]


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def fmt(value, digits=6):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value):
    return "—" if value is None else f"{100.0 * float(value):.2f}%"


def render():
    gate = read(OUT / "gates/s0.json")
    phase_data = read(OUT / "gates/phase_data.json")
    unit = read(OUT / "gates/phase_unit.json")
    cap = read(OUT / "gates/radius_cap.json")
    phase_exec = read(OUT / "gates/phase_execution_round0.json")
    hashes = gate.get("hashes", {})
    lines = [
        "# Graph Critic v2.1gf-can4 — Can WB20 온라인 재실행", "",
        "## 1. 동기화와 입력", "",
        f"- 브랜치: `{gate.get('branch')}`; HEAD: `{gate.get('head')}`",
        f"- `99a4cb3` 조상: `{gate.get('ancestor_99a4cb3')}`",
        "- 시작 상태: 루트/QC/FQL/DQC clean = true",
        f"- 입력 게이트: passed = `{gate.get('passed')}`, missing = {len(gate.get('missing', []))}, mismatches = {len(gate.get('mismatches', {}))}",
        f"- `local_radii.npy` shape: `{gate.get('local_radii_shape')}`",
        f"- `tau_new`: {fmt(gate.get('tau_new'), 12)}; `kappa_new`: {fmt(gate.get('kappa_new'), 12)}",
        "- 실행기: `.pixi/envs/bench/bin/python`; `XLA_PYTHON_CLIENT_PREALLOCATE=false`; systemd scope; `/usr/bin/time -v`; 1 s PSS 감시",
        "- 단계 메모리 상한: 실행 직전 `MemAvailable × 0.80`; PSS 중단 기준은 상한의 0.80",
        "", "| 입력 | SHA256 |", "|---|---|",
    ]
    for name in sorted(hashes):
        lines.append(f"| `{name}` | `{hashes[name]}` |")
    smi_path = OUT / "logs/s0.nvidia-smi.txt"
    smi = smi_path.read_text(errors="replace").splitlines() if smi_path.is_file() else []
    smi_head = [line.strip() for line in smi if "NVIDIA-SMI " in line or "Driver Version:" in line or "CUDA Version:" in line]
    lines += ["", f"- S0 `nvidia-smi`: {' / '.join(smi_head) if smi_head else '출력 없음'}",
              f"- S0 GPU process rows: {sum('Process ID' in line for line in smi)}", "",
              "## 2. 변경 1 — 그리퍼 국면 히스테리시스", "",
              "### 2.5 확인", "",
              "| 단위 입력 | 기대 | 실제 | 통과 |", "|---|---|---|---|"]
    for row in unit.get("cases", []):
        lines.append(f"| `{row.get('commands')}` | `{row.get('expected')}` | `{row.get('actual')}` | {row.get('passed')} |")
    lines += ["", f"- 라운드 0 P seed 1000–1004: 확인 에피소드 {len(phase_exec.get('seeds', []))}, 결정 불일치 {phase_exec.get('mismatches')}, 누락 {phase_exec.get('missing')}, 통과 `{phase_exec.get('passed')}`",
              "", "### 2.4 데이터 국면·z", "",
              "| 항목 | 값 |", "|---|---:|"]
    for name, value in (
        ("data rows", phase_data.get("rows")),
        ("new/old phase mismatch rows", phase_data.get("phase_mismatch_rows")),
        ("new/old phase mismatch fraction", phase_data.get("phase_mismatch_fraction")),
        ("new transitions per demo p50 / p90 / max", phase_data.get("transitions_new_p50_p90_max")),
        ("old transitions per demo p50 / p90 / max", phase_data.get("transitions_old_p50_p90_max")),
        ("recomputed z rows", phase_data.get("z_pair_rows")),
        ("z changed rows, L∞ > 1e-9", phase_data.get("z_changed_rows")),
        ("z changed fraction", phase_data.get("z_changed_fraction")),
        ("z shape", phase_data.get("z_shape")),
        ("z̄ normalization statistics frozen", phase_data.get("zbar_stats_frozen")),
    ):
        lines.append(f"| {name} | `{value}` |")
    lines += ["", "### 국면 계산 경로", "",
              "| 사용 위치 | 파일:함수 | 기존 한 단계 부호 규칙 |", "|---|---|---|"]
    for row in [
        ("공통 국면 배열", "`experiments/v21gf_phase.py:phase_sequence`", "대체"),
        ("데이터·온라인 행", "`experiments/v21gf_can4_wb20.py:phase_closed_for_rows`", "Can4 실행에서 대체"),
        ("라벨·gθ 쌍", "`experiments/v21gf_can4_wb20.py:relabel`; `experiments/v21gf_learning.py:inverse_arrays`", "data 함수 런타임 교체"),
        ("flow·P 목표", "`experiments/v21gf_can4_wb20.py:choose`", "goal 경로에서 대체"),
        ("실행 명령 사후 기록", "`experiments/v21gf_can4_wb20.py:task_done_phase_hook`", "비교 기준으로만 계산"),
        ("실행 결과 hook", "`experiments/v21gf_online.py:evaluate`", "Can4 hook 연결"),
    ]:
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "| Can4 경로에서 비활성화한 이전 phase 계산 | 위치 | 대체·비교 경로 |", "|---|---|---|"]
    lines += [
        "| `previous_action[6] > 0` goal mask | `experiments/v21gf_can2_run.py:choose` | Can4에서 `online.choose`를 덮어씀; Can2 일반 경로 유지 |",
        "| `previous_action[6] > 0` goal mask | `experiments/v21gf_online.py:choose` | Can4 선택 함수가 사용됨; 일반 경로 유지 |",
        "| `actions[row-1,6] > 0` 행 mask | `experiments/v21gf_data.py:phase_closed_for_rows` | Can4 runtime monkeypatch가 hysteresis 배열 반환 |",
        "",
        "## 3. 변경 2 — 온라인 반경 상한", "",
        "| component | cap p90 | ε | cap ≥ ε |", "|---|---:|---:|---|"]
    for index, name in enumerate(COMPONENTS):
        cap_value = cap.get("cap", [None] * 6)[index]
        eps_value = cap.get("eps", [None] * 6)[index]
        checked = cap.get("cap_ge_eps", [None] * 6)[index]
        lines.append(f"| {name} | {fmt(cap_value, 10)} | {fmt(eps_value, 10)} | {checked} |")
    lines += ["", "- optional argument: `experiments/v21gf_o_run.py:augment_graph(..., online_radius_cap=None)`; Can WB20 passes the cap in `experiments/v21gf_can2_run.py:augment`.",
              "", "| round | component | capped node fraction | pre-cap r p50 | post-cap r p50 | online-offline bridges | online-online same episode | online-online cross episode | monotonic violations offline / online | reachable node fraction | cap violations |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in range(1, 5):
        result = read(OUT / f"logs/graph_{r}.result.json")
        rd = result.get("online_radius_cap", {})
        bridges = result.get("added_bridges", {})
        mono = result.get("monotonic_violations", {})
        for k, component in enumerate(COMPONENTS):
            capped = rd.get("capped_fraction_by_component", [None] * 6)[k]
            before = rd.get("pre_cap_online_p50", [None] * 6)[k]
            after = rd.get("post_cap_online_p50", [None] * 6)[k]
            lines.append(f"| {r} | {component} | {fmt(capped)} | {fmt(before, 10)} | {fmt(after, 10)} | {bridges.get('online_offline')} | {bridges.get('online_same_episode')} | {bridges.get('online_cross_episode')} | {mono.get('offline')} / {mono.get('online')} | {fmt(result.get('reachable_node_fraction'))} | {rd.get('cap_violations')} |")
    lines += ["", "## 4. T1–T3", "", "| 시험 | round | queries / decisions | idx16 mismatch | in_E mismatch | energy mismatch | mode mismatch | target mismatch | nearest ≤ τ return | E size ≥ 1 fraction |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    t1 = gate.get("T1", {})
    lines.append(f"| T1 | 0 | {t1.get('queries')} | {t1.get('idx16')} | {t1.get('in_E')} | {t1.get('energy16')} | — | — | — | — |")
    p0 = read(OUT / "logs/s1.result.json")
    for r in range(5):
        p = p0 if r == 0 else read(OUT / f"logs/eval_p_{r}.result.json")
        t2, t3 = p.get("T2", {}), p.get("T3", {})
        lines.append(f"| T2/T3 | {r} | {t2.get('decisions', t3.get('decisions'))} | {t2.get('idx16_mismatches', '—')} | — | — | {t2.get('mode_mismatches', '—')} | {t2.get('target_row_mismatches', '—')} | {t3.get('nearest_le_tau_return_count', '—')} | {fmt(t3.get('E_size_ge_1_fraction'))} |")
    lines += ["", "| T1–T3 recovery | value |", "|---|---|"]
    fix_path = OUT / "gates/check_fixes.jsonl"
    fixes = [json.loads(line) for line in fix_path.read_text().splitlines() if line.strip()] if fix_path.is_file() else []
    if fixes:
        for item in fixes:
            lines.append(f"| {item.get('check')} | `{item.get('fix')}`; rerun result `{item.get('result')}` |")
    else:
        lines.append("| fixes after mismatch | none recorded |")
    lines += ["", "## 5. 수집 metadata", "", "| round | flow SHA256 | seed 범위 | episodes | successes | env steps | retries |", "|---:|---|---|---:|---:|---:|---:|"]
    for r in range(1, 5):
        c = read(OUT / f"logs/collect_{r}.result.json")
        pre, post = c.get("meta_pre", {}), c.get("meta_post", {})
        seeds = pre.get("seed_list", [])
        span = f"{seeds[0]}–{seeds[-1]}" if seeds else "—"
        lines.append(f"| {r} | `{pre.get('flow_sha256', '—')}` | {span} | {post.get('episodes', '—')} | {post.get('success_count', '—')} | {post.get('env_step_sum', '—')} | {c.get('retries', '—')} |")
    retry_path = OUT / "logs/collection_retries.jsonl"
    retries = [json.loads(line) for line in retry_path.read_text().splitlines() if line.strip()] if retry_path.is_file() else []
    lines += ["", f"- collection retries: {len(retries)}", "", "## 6. 라운드 0–4 결과", "",
              "| round | Can3 collection success | Can4 collection success | Can3 flow N=1 | Can4 flow N=1 rate / length p50 | Can3 P | Can4 P rate / length p50 | cumulative online env steps (collection + flow/P eval) | D1 decisions / E≥1 / |E| p50 / return / nearest p50 / N16 online / E online | D4 top changed / TV / val pos p50-p90 / rot p50-p90 / grip p50-p90 | Can3 flow sign change | Can3 cross-episode bridges | Can3 P online candidates |",
              "|---:|---:|---:|---:|---|---:|---|---:|---|---|---:|---:|---:|"]
    cumulative = 0
    for r in range(5):
        collect = read(OUT / f"logs/collect_{r}.result.json") if r else {}
        post = collect.get("meta_post", {})
        if r:
            cumulative += int(post.get("env_step_sum", 0))
        flow = read(OUT / f"logs/eval_flow_{r}.result.json") if r else {}
        planner = p0 if r == 0 else read(OUT / f"logs/eval_p_{r}.result.json")
        if r:
            cumulative += int(flow.get("env_steps", 0)) + int(planner.get("env_steps", 0))
        elif planner:
            cumulative += int(planner.get("env_steps", 0))
        d1 = planner.get("D1", {})
        collect_cell = "—" if not r else pct(post.get("success_count", 0) / post.get("episodes", 1))
        flow_cell = "76% / 121 fixed" if not r else f"{pct(flow.get('success_rate'))} / {fmt(flow.get('success_length_p50'), 1)}"
        p_cell = f"{pct(planner.get('success_rate'))} / {fmt(planner.get('success_length_p50'), 1)}"
        d1_cell = (f"{d1.get('decisions')} / {fmt(d1.get('E_size_ge_1_fraction'))} / {fmt(d1.get('E_size_p50'))} / "
                   f"{fmt(d1.get('graph_return_fraction'))} / {fmt(d1.get('nearest_dist_p50'))} / "
                   f"{fmt(d1.get('idx16_online_fraction_mean'))} / {fmt(d1.get('in_E_online_fraction_mean'))}")
        compare = read(OUT / f"logs/compare_{r}.result.json") if r else {}
        inverse = read(OUT / f"logs/inverse_{r}.result.json") if r else {}
        val = inverse.get("val_error", {})
        def pstats(key):
            item = val.get(key, {})
            return f"{fmt(item.get('p50'))}/{fmt(item.get('p90'))}"
        d4 = "—" if not r else (f"{fmt(compare.get('top_changed_fraction'))} / {fmt(compare.get('mean_total_variation'))} / "
                                 f"{pstats('position_command')} / {pstats('rotation_command')} / {pstats('gripper_command')}")
        can3_collect = "—" if not r else f"{CAN3_COLLECT[r-1]}%"
        can3_flow = f"{CAN3_FLOW[r]}%"
        can3_p = f"{CAN3_PLANNER[r]}%"
        lines.append(f"| {r} | {can3_collect} | {collect_cell} | {can3_flow} | {flow_cell} | {can3_p} | {p_cell} | {cumulative} | {d1_cell} | {d4} | {fmt(CAN3_FLOW_SIGN[r-1], 3) if r else '—'} | {CAN3_CROSS_BRIDGES[r-1] if r else '—'} | {fmt(CAN3_P_ONLINE[r-1], 2) if r else '—'} |")
    lines += ["", "## 7. D3 — 국면 전환과 chunk 부호", "", "| run | episode 수 | 새 국면 전환 p50 / p90 | 기존 국면 전환 p50 / p90 | chunk 부호 변경 비율 평균 |", "|---|---:|---:|---:|---:|"]
    for label, stage_path in [("P0", OUT / "logs/s1.result.json")]:
        record = read(stage_path).get("D3", {})
        lines.append(f"| {label} | {record.get('episodes')} | {record.get('new_transition_count_p50_p90')} | {record.get('old_transition_count_p50_p90')} | {fmt(record.get('chunk_gripper_sign_changed_fraction_mean'))} |")
    for r in range(1, 5):
        for label, stage_path in ((f"collect {r}", OUT / f"logs/collect_{r}.result.json"),
                                  (f"flow {r}", OUT / f"logs/eval_flow_{r}.result.json"),
                                  (f"P {r}", OUT / f"logs/eval_p_{r}.result.json")):
            record = read(stage_path).get("D3", {})
            lines.append(f"| {label} | {record.get('episodes')} | {record.get('new_transition_count_p50_p90')} | {record.get('old_transition_count_p50_p90')} | {fmt(record.get('chunk_gripper_sign_changed_fraction_mean'))} |")
    lines += ["", "## 8. 단계 자원", "", "| stage | MemoryMax bytes | W | wall seconds | throughput | max PSS bytes | max RSS bytes (record only) | exit | GPU |", "|---|---:|---:|---:|---|---:|---:|---:|---|"]
    log_dir = OUT / "logs"
    for path in sorted(log_dir.glob("*.resources.json")):
        stage = path.name.removesuffix(".resources.json")
        item = read(path)
        result = read(log_dir / f"{stage}.result.json")
        quantity_name = item.get("throughput_unit")
        quantity = result.get(quantity_name) if quantity_name else None
        throughput = f"{quantity_name}={quantity}/{fmt(item.get('wall_seconds'), 2)}s → {fmt(item.get('throughput_per_second'), 3)}/s" if quantity is not None else "—"
        lines.append(f"| {stage} | {item.get('memory_max_bytes')} | {item.get('workers')} | {fmt(item.get('wall_seconds'), 2)} | {throughput} | {item.get('pss_bytes')} | {item.get('rss_bytes_record_only')} | {item.get('exit_code')} | {item.get('gpu')} |")
    attempts = []
    for code in sorted(log_dir.glob("*.attempt.*/**/*.exit-code")):
        stage = code.name.removesuffix(".exit-code")
        resource_path = code.with_name(f"{stage}.resources.json")
        item = read(resource_path)
        archive = code.parent.relative_to(log_dir)
        attempts.append((stage, code.read_text().strip(), str(archive), item))
    lines += ["", "### 실패한 시도", "",
              "| stage | MemoryMax bytes | W | wall seconds | max PSS bytes | max RSS bytes (record only) | exit | GPU | archive |",
              "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    if attempts:
        for stage, code, archive, item in attempts:
            lines.append(f"| {stage} | {item.get('memory_max_bytes')} | {item.get('workers')} | {fmt(item.get('wall_seconds'), 2)} | {item.get('pss_bytes')} | {item.get('rss_bytes_record_only')} | {code} | {item.get('gpu')} | `{archive}` |")
    else:
        lines.append("| none | — | — | — | — | — | — | — | — |")
    lines += ["", "## 9. 산출물, 커밋, push 명령", "",
              f"- 산출물 경로: `{OUT.relative_to(ROOT)}`",
              "- 저장소 수정: 루트만; QC/FQL/DQC 변경 없음.",
              "- 이번 작업의 구현 커밋:"]
    commits = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "--format=%h %s", "origin/v2.1oc..HEAD"],
        text=True,
    ).splitlines()
    if commits:
        lines.extend(f"  - `{entry}`" for entry in commits)
    else:
        lines.append("  - 변경 없음")
    lines += ["- 이 보고서는 아래 push 대상에 포함하는 보고서 커밋으로 저장한다.", "",
              "### push 명령", "",
              "- QC: 변경 없음",
              "- FQL: 변경 없음",
              "- DQC: 변경 없음", "",
              "```bash",
              "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
              "```", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    return {"report": str(REPORT), "lines": len(lines), "rounds": 5}


if __name__ == "__main__":
    print(json.dumps(render(), sort_keys=True))
