#!/usr/bin/env python3
"""Render the numeric v2.1gf-can3 WB20 report from stage artifacts."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/can_mh/v21gf_can3/wb20"
REPORT = ROOT / "docs/reports/v2.1gf_can3_wb20_online.md"
WORKERS = 10


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def f(value, digits=6):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def resource_rows():
    logs = OUT / "logs"
    rows = []
    for path in sorted(logs.glob("*.resources.json")):
        stage = path.name.removesuffix(".resources.json")
        data = read(path)
        new_episodes = None
        result = read(logs / f"{stage}.result.json")
        if result:
            new_episodes = result.get("new_episodes", result.get("episodes"))
        throughput = data.get("throughput_per_second")
        unit = data.get("throughput_unit")
        if stage == "s1" and new_episodes == 0:
            throughput, unit = None, None
        rows.append((stage, data, throughput, unit))
    return rows


def render():
    gate = read(OUT / "gates/s0.json")
    s0 = read(OUT / "logs/s0.result.json")
    p_results = {0: read(OUT / "logs/s1.result.json")}
    for r in range(1, 5):
        p_results[r] = read(OUT / f"logs/eval_p_{r}.result.json")
    flow_results = {r: read(OUT / f"logs/eval_flow_{r}.result.json") for r in range(1, 5)}
    collect_results = {r: read(OUT / f"logs/collect_{r}.result.json") for r in range(1, 5)}
    graph_results = {r: read(OUT / f"logs/graph_{r}.result.json") for r in range(1, 5)}
    inverse_results = {r: read(OUT / f"logs/inverse_{r}.result.json") for r in range(1, 5)}
    compare_results = {r: read(OUT / f"logs/compare_{r}.result.json") for r in range(1, 5)}
    lines = [
        "# Graph Critic v2.1gf-can3 — Can WB20 온라인 재실행",
        "",
        "## 1. 동기화와 입력",
        "",
        f"- 날짜: 2026-12-05",
        f"- 브랜치: {gate.get('branch')}",
        f"- 입력 게이트 HEAD: {gate.get('head')}",
        f"- `0531c5f` 조상 여부: {gate.get('ancestor_0531c5f')}",
        f"- 네 저장소 시작 상태: clean = true",
        f"- 입력 게이트: passed = {gate.get('passed')}, missing = {len(gate.get('missing', []))}, mismatches = {len(gate.get('mismatches', {}))}",
        "- 실행기: `.pixi/envs/bench/bin/python`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, systemd scope, `/usr/bin/time -v`, 1 s PSS 감시",
        "- 단계별 `MemoryMax`: `MemAvailable × 0.80` (6절)",
        f"- `tau_new`: {f(gate.get('tau_new'), 12)}",
        f"- `kappa_new`: {f(gate.get('kappa_new'), 12)}",
        "- submodule:",
    ]
    for value in gate.get("submodules", []):
        lines.append(f"  - `{value.strip()}`")
    lines += ["", "| 입력 | 경로 | SHA256 |", "|---|---|---|"]
    paths = {
        "subset": "outputs/robomimic/can_mh/v21wb/data/wb_subset.hdf5",
        "offline_cost": "outputs/robomimic/can_mh/v21wb/graph/cost_steps.npy",
        "source_flow_100k": "outputs/robomimic/can_mh/v21gf_can/wb20/flow/ema_100000.msgpack",
        "source_training_state": "outputs/robomimic/can_mh/v21gf_can/wb20/flow/training_state.msgpack",
        "source_constants": "outputs/robomimic/can_mh/v21gf_can/wb20/constants.json",
        "source_states": "outputs/robomimic/can_mh/v21gf_can/wb20/graph/states.npy",
        "can2_constants": "outputs/robomimic/can_mh/v21gf_can2/wb20/constants.json",
        "can2_geometry": "outputs/robomimic/can_mh/v21gf_can2/wb20/geometry/geometry.json",
    }
    for seed in range(5):
        paths[f"source_inverse_seed_{seed}"] = f"outputs/robomimic/can_mh/v21gf_can/wb20/inverse/seed_{seed}.msgpack"
    hashes = gate.get("hashes", {})
    for key in sorted(hashes):
        if key.startswith("can2_graph_"):
            path = f"outputs/robomimic/can_mh/v21gf_can2/wb20/graph/{key.removeprefix('can2_graph_')}"
        elif key.startswith("can2_round0_label_"):
            path = f"outputs/robomimic/can_mh/v21gf_can2/wb20/labels/{key.removeprefix('can2_round0_label_')}"
        else:
            path = paths.get(key, key)
        lines.append(f"| `{key}` | `{path}` | `{hashes[key]}` |")
    smi_path = OUT / "logs/s0.nvidia-smi.txt"
    smi = smi_path.read_text().splitlines() if smi_path.is_file() else []
    smi_summary = " / ".join(line.strip() for line in smi if "NVIDIA-SMI " in line or "Driver Version:" in line or "CUDA Version:" in line)
    gpu_processes = [line.strip() for line in smi if "/usr/lib/xorg/Xorg" in line]
    lines += [
        "",
        f"- S0 `nvidia-smi`: {smi_summary}",
        f"- GPU process row: {'; '.join(gpu_processes) if gpu_processes else 'none listed'}",
        f"- S0 candidate table: rows {gate.get('candidate_table', {}).get('rows')}, candidates {gate.get('candidate_table', {}).get('candidate_rows')}, SHA256 `{gate.get('candidate_table', {}).get('sha256')}`",
        "",
        "## 2. 후보 경로와 T1–T3",
        "",
        "| 호출 | 파일:함수 |",
        "|---|---|",
        "| 후보 질의 구현 | `experiments/v21gf_candidates.py:query_candidates` |",
        "| 후보 테이블 | `experiments/v21gf_candidates.py:build_candidate_table` |",
        "| 라벨 질의 | `experiments/v21gf_can3_wb20.py:label_query`, `relabel` |",
        "| P 질의 | `experiments/v21gf_can3_wb20.py:CandidateNeighborhood.query`, `choose` |",
        "| P 목표 선택 및 그래프 복귀 | `experiments/v21gf_can3_wb20.py:choose`, `planner_decide` |",
        "| D1 | `experiments/v21gf_can3_wb20.py:d1_from_episodes` (저장 Result 사용) |",
        "| Can2 경로 접속 | `experiments/v21gf_can2_run.py:Neighborhood.candidates`, `choose`, `relabel` |",
        "",
        "| 시험 | round | 질의/결정 | idx16 불일치 | in_E 불일치 | energy16 불일치 | mode 불일치 | target_row 불일치 | `nearest≤τ && return` | `E_size≥1` 비율 | row sample SHA256 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    t1 = gate.get("T1", {})
    lines.append(f"| T1 | 0 | {t1.get('queries')} | {t1.get('idx16')} | {t1.get('in_E')} | {t1.get('energy16')} | — | — | — | — | `{t1.get('selected_rows_sha256')}` |")
    for r in range(5):
        p = p_results[r]
        t2, t3 = p.get("T2", {}), p.get("T3", {})
        lines.append(f"| T2/T3 | {r} | {t2.get('decisions', t3.get('decisions'))} | {t2.get('idx16_mismatches', '—')} | — | — | {t2.get('mode_mismatches', '—')} | {t2.get('target_row_mismatches', '—')} | {t3.get('nearest_le_tau_return_count', '—')} | {f(t3.get('E_size_ge_1_fraction'))} | — |")
    lines += [
        "",
        "| 수정/기록 | 값 |",
        "|---|---|",
        "| GPU 거리 계산 | 4,096 질의 외부 청크, 128 질의 타일 |",
        "| 첫 `label_2` 시도 | exit 1, GPU allocation request 4.02 GiB |",
        "| `label_2` 재실행 | exit 0, rows 133,947, goal path max 0 |",
        "| S1 초기 사후처리 | `fallback` 누락 KeyError, 50개 에피소드 JSONL 보존 |",
        "| S1 호환 처리 | 저장 `mode`로 `fallback` 판정, 재평가 에피소드 0 |",
        "",
        "## 3. 수집 `meta_pre` / `meta_post`",
        "",
        "| round | flow 경로 | flow SHA256 | seed 범위 | episodes | successes | env step sum | retry |",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for r in range(1, 5):
        c = collect_results[r]
        pre, post = c.get("meta_pre", {}), c.get("meta_post", {})
        seeds = pre.get("seed_list", [])
        seed_range = f"{seeds[0]}–{seeds[-1]}" if seeds else "—"
        lines.append(f"| {r} | `{pre.get('flow_path', '—')}` | `{pre.get('flow_sha256', '—')}` | {seed_range} | {post.get('episodes', '—')} | {post.get('success_count', '—')} | {post.get('env_step_sum', '—')} | {c.get('retries', post.get('retry_count_before_success', '—'))} |")
    lines += [
        "",
        "| collection retry | count | reason |",
        "|---|---:|---|",
    ]
    retry_path = OUT / "logs/collection_retries.jsonl"
    retry_rows = [json.loads(x) for x in retry_path.read_text().splitlines() if x.strip()] if retry_path.exists() else []
    if retry_rows:
        for row in retry_rows:
            lines.append(f"| round {row.get('round')} | {row.get('retry')} | `{row.get('reason')}` |")
    else:
        lines.append("| all rounds | 0 | — |")
    lines += [
        "",
        "## 4. 라운드 0–4 결과",
        "",
        "| round | collection success | flow N=1 success / success length p50 | P success / success length p50 | cumulative collection env steps | D1 E≥1 | D1 |E| p50 | D1 return | nearest p50 | N16 online | E online | Can2 flow Δ pp |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    collected_cumulative = 0
    can2_flow = [76, 66, 72, 72, 74]
    for r in range(5):
        p = p_results[r]
        d1 = p.get("D1", p.get("episode_diagnostics", {}).get("D1", {}))
        if r == 0:
            collection_rate = "—"
            flow_cell = "76% / 121 (reference)"
            flow_rate = 76
        else:
            c = collect_results[r]
            post = c.get("meta_post", {})
            collection_rate = f"{f(100*post.get('success_count', 0)/max(post.get('episodes', 1), 1), 1)}%"
            flow = flow_results[r]
            flow_cell = f"{f(100*flow.get('success_rate', 0), 1)}% / {f(flow.get('success_length_p50'), 1)}"
            flow_rate = 100*flow.get("success_rate", 0)
            collected_cumulative += int(post.get("env_step_sum", 0))
        if r == 0:
            cumulative = 0
        else:
            cumulative = collected_cumulative
        delta = flow_rate - can2_flow[r]
        pcell = f"{f(100*p.get('success_rate', 0), 1)}% / {f(p.get('success_length_p50'), 1)}"
        lines.append(f"| {r} | {collection_rate} | {flow_cell} | {pcell} | {cumulative} | {f(p.get('T3', {}).get('E_size_ge_1_fraction'))} | {f(d1.get('E_size_p50'))} | {f(d1.get('graph_return_fraction'))} | {f(d1.get('nearest_dist_p50'))} | {f(d1.get('idx16_online_fraction_mean'))} | {f(d1.get('in_E_online_fraction_mean'))} | {delta:+.1f} |")
    lines += [
        "",
        "| 참조값 | round 0 | round 1 | round 2 | round 3 | round 4 |",
        "|---|---:|---:|---:|---:|---:|",
        "| v2.1gf-can flow N=1 success (%) | 76 | 70 | 62 | 58 | 58 |",
        "| v2.1gf-can P success (%) | 84 | 64 | 52 | 64 | 44 |",
        "| v2.1gf-can2 flow N=1 success (%) | 76 | 66 | 72 | 72 | 74 |",
        "| v2.1gf-can2 collection success (%) | — | 82 | 74 | 66 | 82 |",
        "| v2.1gf-can2 P success (%) | — | 0 (참조 제외) | 0 (참조 제외) | 0 (참조 제외) | 0 (참조 제외) |",
        "",
        "| round | time edges | online–offline bridges | same-episode online bridges | cross-episode online bridges | reachable fraction | monotonic offline / online | online `r_k` p50 (k=1…6) | offline `r_k` p50 (k=1…6) |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in range(1, 5):
        g = graph_results[r]
        b = g.get("added_bridges", {})
        rad = g.get("radii_p50", {})
        mono = g.get("monotonic_violations", {})
        lines.append(f"| {r} | {g.get('added_time_edges')} | {b.get('online_offline')} | {b.get('online_same_episode')} | {b.get('online_cross_episode')} | {f(g.get('reachable_node_fraction'))} | {mono.get('offline')} / {mono.get('online')} | `{json.dumps(rad.get('online_p50', []), separators=(',', ':'))}` | `{json.dumps(rad.get('offline_p50', []), separators=(',', ':'))}` |")
    lines += [
        "",
        "| round | new nodes | cumulative online env steps | D4 top candidate changed fraction | D4 mean total variation | inverse position command p50 / p90 | inverse rotation command p50 / p90 | inverse gripper command p50 / p90 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cumulative_nodes = 0
    for r in range(1, 5):
        g, comp, inv = graph_results[r], compare_results[r], inverse_results[r]
        cumulative_nodes += int(g.get("new_nodes", 0))
        errors = inv.get("val_error", {})
        def pair(name):
            item = errors.get(name, {})
            return f"{f(item.get('p50'))} / {f(item.get('p90'))}"
        lines.append(f"| {r} | {g.get('new_nodes')} | {g.get('online_steps')} | {f(comp.get('top_changed_fraction'))} | {f(comp.get('mean_total_variation'))} | {pair('position_command')} | {pair('rotation_command')} | {pair('gripper_command')} |")
    lines += [
        "",
        "## 5. D3 국면 / chunk 부호",
        "",
        "| round | phase | episodes | phase transitions p50 | phase transitions p90 | chunk sign changed fraction |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in range(5):
        groups = []
        if r > 0:
            groups.append(("collection", collect_results[r]))
            groups.append(("flow N=1", flow_results[r]))
        groups.append(("P", p_results[r]))
        for name, result in groups:
            diag = result.get("episode_diagnostics", {})
            vals = diag.get("phase_transitions_per_episode_p50_p90", [None, None])
            lines.append(f"| {r} | {name} | {diag.get('episodes', result.get('episodes', '—'))} | {f(vals[0])} | {f(vals[1])} | {f(diag.get('chunk_gripper_sign_changed_fraction'))} |")
    lines += [
        "",
        "## 6. 자원과 종료 상태",
        "",
        "| stage | MemoryMax (bytes) | W | wall (s) | throughput | max PSS (bytes) | max RSS record-only (bytes) | GPU | exit |",
        "|---|---:|---:|---:|---|---:|---:|---|---:|",
    ]
    for stage, data, throughput, unit in resource_rows():
        rate = f"{f(throughput, 3)} {unit}/s" if throughput is not None and unit else "—"
        lines.append(f"| {stage} | {data.get('memory_max_bytes')} | {data.get('workers')} | {f(data.get('wall_seconds'), 2)} | {rate} | {data.get('pss_bytes')} | {data.get('rss_bytes_record_only')} | {data.get('gpu')} | {data.get('exit_code')} |")
    lines += [
        "",
        "| failed attempt | MemoryMax (bytes) | W | wall (s) | max PSS (bytes) | max RSS record-only (bytes) | GPU | exit | reason |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    failed = []
    for path in sorted((OUT / "logs").glob("*.attempt.*/**/*.resources.json")):
        data = read(path)
        if int(data.get("exit_code", 0)) == 0:
            continue
        stage = path.name.removesuffix(".resources.json")
        if "label_2" in path.as_posix():
            reason = "JAX RESOURCE_EXHAUSTED, 4.02 GiB request"
        elif "/s1.attempt." in path.as_posix():
            reason = "S1 postprocess: `fallback` key absent"
        else:
            reason = "stage exit 1"
        failed.append((path, data, stage, reason))
    for path, data, stage, reason in failed:
        w = WORKERS if stage == "s1" else data.get("workers")
        lines.append(f"| {path.parent.name}/{stage} | {data.get('memory_max_bytes')} | {w} | {f(data.get('wall_seconds'), 2)} | {data.get('pss_bytes')} | {data.get('rss_bytes_record_only')} | {data.get('gpu')} | {data.get('exit_code')} | {reason} |")
    lines += [
        "",
        "## 7. 커밋 목록",
        "",
        "| hash | subject |",
        "|---|---|",
    ]
    commits = subprocess.run(["git", "log", "origin/v2.1oc..HEAD", "--format=%h %s"],
                             cwd=ROOT, text=True, check=True, capture_output=True).stdout.splitlines()
    for commit in commits:
        sha, _, subject = commit.partition(" ")
        lines.append(f"| `{sha}` | {subject} |")
    lines += [
        "",
        "### push 명령",
        "",
        "- QC: 변경 없음",
        "- FQL: 변경 없음",
        "- DQC: 변경 없음",
        "- 루트 push 대상은 `origin/v2.1oc..HEAD` 기준 위 commit 목록과 보고서 커밋이다.",
        "",
        "```bash",
        "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
        "```",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    return {"report": str(REPORT), "lines": len(lines), "resource_rows": len(resource_rows()),
            "input_hashes": len(hashes), "commits_before_report": len(commits)}


def main():
    print(json.dumps(render(), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
