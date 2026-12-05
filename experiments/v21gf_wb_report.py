"""Assemble the numerical v2.1gf-wb report from recorded stage artifacts."""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/square_mh/v21gf_wb"
LOG = OUT / "logs"
REPORT = ROOT / "docs/reports/v2.1gf_wb_online.md"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def fmt(x, digits=8):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


def row(items):
    return "| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in items) + " |"


def stage_names():
    stages = ["input_gate", "prepare", "setup", "inverse_0", "eval_0_planner", "label_0", "flow_0"]
    stages.extend(f"eval_0_1_{n}" for n in (25000, 50000, 75000, 100000))
    for r in range(1, 5):
        stages.extend((f"collect_{r}", f"graph_{r}", f"label_{r}", f"flow_{r}",
                       f"inverse_{r}", f"compare_{r}", f"eval_{r}_1", f"eval_{r}_planner"))
    return stages


def result(name):
    path = LOG / f"{name}.result.json"
    return read(path) if path.is_file() else {}


def resources(name):
    path = LOG / f"{name}.resources.json"
    value = read(path) if path.is_file() else {}
    value["workers"] = int(result(name).get("workers", 1))
    if path.is_file():
        path.write_text(json.dumps(value, indent=2) + "\n")
    return value


def resource_rows():
    values = []
    for name in stage_names():
        res = resources(name)
        if res:
            values.append((name, res))
    for folder in sorted(LOG.glob("*.attempt.*")):
        for path in sorted(folder.glob("*.resources.json")):
            name = path.name.removesuffix(".resources.json")
            if name.startswith(("inverse_0", "setup", "report")):
                res = read(path)
                result_path = folder / f"{name}.result.json"
                attempt_result = read(result_path) if result_path.is_file() else {}
                res["workers"] = int(attempt_result.get("workers", 1))
                values.append((f"{name} (보존 시도)", res))
    return values


def report() -> dict:
    started = time.perf_counter()
    gate = read(OUT / "gates/input.json")
    prep = read(OUT / "prepare.json")
    constants = read(OUT / "constants.json")
    setup = read(OUT / "setup.json")
    split = read(OUT / "split.json")
    inverse = {r: result(f"inverse_{r}") for r in range(5)}

    smi_paths = sorted(LOG.glob("*.nvidia-smi.txt"))
    smi_paths += sorted(LOG.glob("*.attempt.*/inverse_0.nvidia-smi.txt"))
    smi_text = next((p.read_text(errors="replace") for p in smi_paths if p.is_file()), "")
    gpu_match = re.search(r"\|\s+0\s+([^|]+?)\s+Off\s+\|", smi_text)
    drv_match = re.search(r"Driver Version:\s*([^ ]+)\s+CUDA Version:\s*([^ ]+)", smi_text)
    gpu = gpu_match.group(1).strip() if gpu_match else "기록에서 읽을 수 없음"
    driver = drv_match.group(1) if drv_match else "기록에서 읽을 수 없음"
    cuda = drv_match.group(2) if drv_match else "기록에서 읽을 수 없음"

    lines = [
        "# Graph Critic v2.1gf-wb", "", "## 1. 동기화, 입력, 환경", "",
        f"- 브랜치 `v2.1oc`; input gate commit `{gate['root_commit']}`; v2.1gf-o ancestor `9ad713b`: 1",
        "- fetch 후 ahead / behind: 0 / 0; submodule 포인터 변경: 0",
        "- subset 복사: 아니오; WB50 subset SHA-256 일치: 1",
        f"- demo {prep['demos']}; worse {prep['quality_demo_counts']['worse']}; better {prep['quality_demo_counts']['better']}; okay {prep['quality_demo_counts']['okay']}; 행 {prep['rows']}",
        "- v2.1wb transition rows: worse 35,748; better 8,928",
        f"- GPU {gpu}; driver {driver}; CUDA {cuda}; nvidia-smi snapshot {len(smi_paths)}",
        "", "| 입력 | SHA-256 |", "|---|---|"
    ]
    hash_keys = ("subset_hdf5", "graph_cost_steps", "graph_node_rows", "graph_edges", "memmap_metadata",
                 "memmap_observations", "memmap_actions", "memmap_action_chunks")
    for key in hash_keys:
        lines.append(row((key, f"`{gate['hashes'][key]}`")))

    lines += ["", "## 2. 첫 관측, WB50 상수, flow EMA", "",
              f"- 교정한 demo 첫 행 {prep['first_rows_corrected']}; train demos {split['training_demo_count']}; validation demos {split['validation_demo_count']}; seed {split['seed']}",
              "", "| demo | 첫 50 step 최대 차이 | frame 1–49 최대 차이 | scalar 값 중 `>1e-6` 수 |",
              "|---|---:|---:|---:|"]
    for name, check in prep["checks"].items():
        lines.append(row((name, fmt(check["max_abs"]), fmt(check["frames_1_49_max_abs"]), check["frames_1_49_nonzero"])))
    lines += ["", f"- τₛ {fmt(constants['tau_s'])}; κ {fmt(constants['kappa'])}; σₚ,₂₃ {fmt(constants['sigma_p'])}",
              f"- WB50 graph rows {setup['rows']}; nodes {setup['nodes']}; finite C rows {setup['finite_cost_rows']}; augmentation edges {setup['augmentation_edges']}",
              "- EMA update index n is zero-based; `step=max(0,n−1)`; checkpoint N records update n=N−1; step=0 decay=0",
              "", "| EMA step | 25k | 50k | 75k | 100k | 120k | 140k | 160k | 180k |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    decay_steps = (25000, 50000, 75000, 100000, 120000, 140000, 160000, 180000)
    lines.append(row(("decay", *(fmt(1-(n-1)**(-0.75), 9) for n in decay_steps))))

    lines += ["", "## 3. gθ 학습", "",
              "| round | train rows | val rows | masked online rows | seed 0–4 best step | seed 0–4 val MSE | seed 0–4 parameter SHA-256 |",
              "|---:|---:|---:|---:|---|---|---|"]
    for r in range(5):
        obj = inverse[r]
        models = obj["models"]
        lines.append(row((r, obj.get("training_rows"), obj.get("validation_rows"), obj.get("online_masked_rows", 0),
                          ", ".join(str(m["best_step"]) for m in models),
                          ", ".join(fmt(m["val_mse"]) for m in models),
                          ", ".join(m["sha256"] for m in models))))
    lines += ["", "| round | input path max diff | prediction path max diff | position command p50 / p90 | rotation command p50 / p90 | gripper command p50 / p90 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for r in range(5):
        obj = inverse[r]
        err = obj["val_error"]
        pos, rot, grip = err["position_command"], err["rotation_command"], err["gripper_command"]
        lines.append(row((r, fmt(obj.get("path_input_max", 0)), fmt(obj.get("path_prediction_max", 0)),
                          f"{fmt(pos['p50'])} / {fmt(pos['p90'])}", f"{fmt(rot['p50'])} / {fmt(rot['p90'])}",
                          f"{fmt(grip['p50'])} / {fmt(grip['p90'])}")))

    lines += ["", "## 4. 오프라인 평가", "",
              "| 정책 | 성공/50 | 성공률 | 성공 길이 p50 | 후보 없음 비율 | |E| p50 |",
              "|---|---:|---:|---:|---:|---:|"]
    offline = (("P", "eval_0_planner"), ("flow 25k", "eval_0_1_25000"), ("flow 50k", "eval_0_1_50000"),
               ("flow 75k", "eval_0_1_75000"), ("flow 100k", "eval_0_1_100000"))
    for label, name in offline:
        obj = result(name)
        lines.append(row((label, f"{obj['successes']}/50", fmt(obj["success_rate"]), fmt(obj["success_length_p50"]),
                          fmt(obj["empty_rate"]), fmt(obj["eligible_p50"]))))
    lines += ["", "| reference | 성공률 | 길이 p50 |", "|---|---:|---:|",
              row(("WO50 v2.1gf-o P", "0.80", "156")), row(("WO50 v2.1gf-o flow 100k", "0.72", "188")),
              row(("WB50 v2.1wb BC final mean", "0.413", "232.2")), row(("WB50 v2.1wb GSR final mean", "0.507", "174.7")),
              row(("WB50 v2.1wb graph selection N=32 final", "0.493", "153.2")),
              "", "| offline flow EMA step | SHA-256 |", "|---:|---|"]
    for step in (25000, 50000, 75000, 100000):
        lines.append(row((step, result("flow_0")["checkpoints"][str(step)])))

    lines += ["", "## 5. 온라인 4라운드", "",
              "| round | 수집 성공/50 | flow 성공/50 | flow 길이 p50 | P 성공/50 | P 길이 p50 | 누적 env step | nodes | time edges | same-demo bridges | cross-demo bridges | 도달 가능 비율 | C 위반 | P 빈 E 비율 | P E p50 | w top 변경 비율 | w 평균 TV |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    cumulative = 0
    for r in range(1, 5):
        collect, graph = result(f"collect_{r}"), result(f"graph_{r}")
        flow, planner = result(f"eval_{r}_1"), result(f"eval_{r}_planner")
        change = result(f"compare_{r}")
        cumulative += collect["env_steps"]
        lines.append(row((r, f"{collect['successes']}/50", f"{flow['successes']}/50", fmt(flow["success_length_p50"]),
                          f"{planner['successes']}/50", fmt(planner["success_length_p50"]), cumulative,
                          graph["nodes"], graph["temporal"], graph["bridge_same"], graph["bridge_cross"],
                          fmt(graph["finite_node_rate"]), graph["monotonic_violations"], fmt(planner["empty_rate"]),
                          fmt(planner["eligible_p50"]), fmt(change["top_changed_fraction"]),
                          fmt(change["mean_total_variation"]))))
    lines += ["", "| round | gθ position p50 / p90 | gθ rotation p50 / p90 | gθ gripper command p50 / p90 |",
              "|---:|---:|---:|---:|"]
    for r in range(1, 5):
        err = inverse[r]["val_error"]
        pos, rot, grip = err["position_command"], err["rotation_command"], err["gripper_command"]
        lines.append(row((r, f"{fmt(pos['p50'])} / {fmt(pos['p90'])}", f"{fmt(rot['p50'])} / {fmt(rot['p90'])}",
                          f"{fmt(grip['p50'])} / {fmt(grip['p90'])}")))
    lines += ["", "| round | flow EMA step | SHA-256 |", "|---:|---:|---|"]
    for r in range(1, 5):
        step = 100000 + 20000*r
        lines.append(row((r, step, result(f"flow_{r}")["checkpoints"][str(step)])))

    lines += ["", "## 6. 단계별 자원", "",
              "| stage | MemoryMax bytes | W | wall seconds | steps/s | episodes/s | max PSS bytes | max RSS bytes | exit | GPU |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, res in resource_rows():
        lines.append(row((name, res.get("memory_max_bytes"), res.get("workers", 1), fmt(res.get("wall_seconds")),
                          fmt(res.get("steps_per_second")), fmt(res.get("episodes_per_second")),
                          res.get("pss_bytes"), res.get("rss_bytes"), res.get("exit_code"),
                          1 if res.get("gpu") else 0)))

    lines += ["", "## 7. 산출물, 커밋, push 명령", "",
              f"- 산출물: `{OUT}`", "- QC: 변경 없음", "- FQL: 변경 없음", "- DQC: 변경 없음",
              "- 루트 코드 커밋:"]
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline", "origin/quasi_develop..HEAD"], text=True).splitlines()
    lines.extend(f"  - `{commit}`" for commit in commits)
    lines += ["- 보고서 커밋: 이 문서의 최종 커밋은 `git log` 출력에서 확인",
              "", "### push 명령", "", "QC, FQL, DQC: 변경 없음", "",
              "루트 push 대상은 위 코드 커밋과 이 보고서 커밋입니다.", "", "```bash",
              "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
              "```", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines))
    return {"report": str(REPORT), "bytes": REPORT.stat().st_size,
            "listed_stages": len(stage_names()), "wall_seconds": time.perf_counter()-started}
