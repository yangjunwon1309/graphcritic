"""Render the numerical v2.1gf report from saved stage records."""

import v21gf_data as data


def metric(value):
    return "—" if value is None else format(value, ".8g") if isinstance(value, float) else str(value)


def row(*values):
    return "| " + " | ".join(map(metric, values)) + " |"


def stage(name):
    return data.read_json(data.OUT / "logs" / f"{name}.result.json")


def resource(name):
    return data.read_json(data.OUT / "logs" / f"{name}.resources.json")


def report():
    inputs, s1 = stage("gate"), stage("s1")
    old = data.read_json(data.iq.GRAPH / "gates.json")["G3"]
    lines = ["# Graph Critic v2.1gf", "", "## 1. 동기화와 입력", "",
             f"- 동기화 후 HEAD `{inputs['root']}`", f"- v2.1ig 조상 `{inputs['ancestor']}`"]
    lines += [f"- `{value.strip()}`" for value in inputs["submodules"]]
    lines += [f"- {name} SHA-256 `{hash_value}`" for name, hash_value in inputs["hashes"].items()]
    lines += ["- 데모 150개, 학습 135개, 검증 15개",
              "- 관측 23차원과 속도 14차원, 쿼터니언 xyzw, OSC world, output_max 0.05 / 0.5",
              "", "## 2. 좌표와 거리", "",
              f"- (a) 상태 경로 최대 절대 차이 {s1['path_a_max']:.8g}"]
    for demo, values in s1["path_b"].items():
        lines.append(f"- (b) 첫 50 step `{demo}` 최대 절대 차이 {max(values):.8g}")
    lines += ["", "| (c) 국면 | 쌍 | 위치 차이 p50 (m) | p90 | 회전 차이 p50 (rad) | p90 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, values in s1["path_c"].items():
        lines.append(row(key, values["count"], *values["position_m"], *values["rotation_rad"]))
    lines += ["", "| 라운드 | (d) inverse 입력 최대 차이 | 예측 최대 차이 | flow 좌표 최대 차이 |",
              "|---:|---:|---:|---:|"]
    for r in range(5):
        g, f = stage(f"inverse_{r}"), stage(f"flow_{r}")
        lines.append(row(r, g["path_input_max"], g["path_prediction_max"], f["path_max"]))
    lines += ["", *[f"- {key} = {val:.14g}" for key,val in s1["constants"].items()],
              "", "## 3. 그래프", "",
              "| 버전 | 시연 내 브릿지 | 시연 간 브릿지 | C < C0 노드 비율 | 행 단위 비용 차이 p50 | p90 | 그래프 초 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    unmodified = old["pair_scan"]
    new = s1["graph"]
    lines.append(row("v2.1b", unmodified["accepted_same_demo_nonadjacent"], unmodified["accepted_cross_demo"],
                     old["graph_costs"]["C_less_C0_node_fraction"], 0, 0, None))
    lines.append(row("v2.1gf", new["bridge_same"], new["bridge_cross"], new["shortened_node_rate"],
                     *new["absolute_cost_difference_p50_p90"], new["wall_seconds"]))
    lines += ["", "## 4. inverse gθ", "", "| 라운드 | seed | best step | 최종 step | val MSE | SHA-256 |",
              "|---:|---:|---:|---:|---:|---|"]
    for r in range(5):
        for model in stage(f"inverse_{r}")["models"]:
            lines.append(row(r, model["seed"], model["best_step"], model["steps"], model["val_mse"], model["sha256"]))
    lines += ["", "| 라운드 | 위치 오차 p50 | p90 | 회전 p50 | p90 | 그리퍼 p50 | p90 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    lines.append(row("v2.1iq", .050, .163, None, None, None, None))
    for r in range(5):
        errors = stage(f"inverse_{r}")["val_error"]
        lines.append(row(r, *(errors[f"{group}_command"][p] for group in ("position", "rotation", "gripper")
                               for p in ("p50", "p90"))))
    lines += ["", "## 5. 오프라인 평가", "",
              "| 정책 | 성공률 | 성공 길이 p50 | 복귀 또는 빈 E 비율 | E 크기 p50 | 속도 거리 비율 p50 |",
              "|---|---:|---:|---:|---:|---:|"]
    previous = data.ROOT / "docs/reports/v2.1ig_online.md"
    baseline_a = {}
    if previous.is_file():
        for line in previous.read_text().splitlines():
            values = [cell.strip() for cell in line.strip("|").split("|")]
            if len(values) > 6 and values[0].isdigit() and values[1] == "A":
                baseline_a[int(values[0])] = tuple(float(values[k]) for k in (3,4,6))
    for step, ratio in zip((100000,200000,300000), (.4,.32,.24)):
        lines.append(row(f"기존 {step//1000}k", ratio, None, None, None, None))
        lines.append(row(f"A {step//1000}k", *(baseline_a.get(step, ("없음", None, None))), None, None))
    def evaluation_line(label, value):
        return row(label, value["success_rate"], value["success_length_p50"], value["empty_rate"],
                   value["eligible_p50"] if label.startswith("A′") else None, value["velocity_ratio_p50"])

    lines.append(evaluation_line("A′", stage("eval_0_planner")))
    for n in (1,32):
        for step in (25000,50000,75000,100000):
            lines.append(evaluation_line(f"flow N={n}, {step//1000}k", stage(f"eval_0_{n}_{step}")))
    lines += ["", "| 라운드 | EMA step | SHA-256 |", "|---:|---:|---|"]
    for r in range(5):
        for step, digest in stage(f"flow_{r}")["checkpoints"].items():
            lines.append(row(r, step, digest))
    lines += ["", "## 6. 온라인 평가", "",
              "| 라운드 | 수집 성공률 | N=1 성공률 | 길이 p50 | N=32 성공률 | 길이 p50 | 누적 step | 노드 | 브릿지 내 | 브릿지 간 | 시간 간선 | 도달 비율 | 그래프 초 | 라벨 초 | flow 초 | inverse 초 |",
              "|" + "---:|" * 16]
    for r in range(5):
        step = 100_000 + r*20_000
        one, many = (stage(f"eval_{r}_{n}_{step}") for n in (1,32))
        graph = stage(f"graph_{r}") if r else new
        lines.append(row(r, stage(f"collect_{r}")["success_rate"] if r else None, one["success_rate"],
                         one["success_length_p50"], many["success_rate"], many["success_length_p50"],
                         graph["online_steps"], graph["nodes"], graph["bridge_same"], graph["bridge_cross"],
                         graph["temporal"], graph["finite_node_rate"], graph["wall_seconds"],
                         resource(f"label_{r}")["wall_seconds"], resource(f"flow_{r}")["wall_seconds"],
                         resource(f"inverse_{r}")["wall_seconds"]))
    lines += ["", "| 증강 정책 | 성공률 | 성공 길이 p50 | 복귀 비율 | E 크기 p50 | 속도 거리 비율 p50 |",
              "|---|---:|---:|---:|---:|---:|", evaluation_line("A′", stage("eval_4_planner")),
              "", "| 라운드 | N=1 빈 E 비율 | N=32 복귀 비율 | N=1 속도 거리 비율 p50 | N=32 속도 거리 비율 p50 |",
              "|---:|---:|---:|---:|---:|"]
    for r in range(1,5):
        step = 100_000 + r*20_000
        one, many = (stage(f"eval_{r}_{n}_{step}") for n in (1,32))
        lines.append(row(r, one["empty_rate"], many["empty_rate"], one["velocity_ratio_p50"], many["velocity_ratio_p50"]))
    lines += ["", "## 7. 실행 자원", "",
              "| 단계 | MemoryMax (B) | W | 초 | 학습 step/s | 에피소드/s | 최대 PSS (B) | 최대 RSS (B) | 종료 코드 | GPU |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    paths = sorted((data.OUT / "logs").glob("*.resources.json"), key=lambda p: p.stat().st_mtime)
    gpu_logs = []
    for path in paths:
        name = path.name.removesuffix(".resources.json")
        if name == "report":
            continue
        r = resource(name)
        lines.append(row(name, r["memory_max_bytes"], r["workers"], r["wall_seconds"], r["steps_per_second"],
                         r["episodes_per_second"], r["pss_bytes"], r["rss_bytes"], r["exit_code"], int(r["gpu"])))
        if r["gpu"]:
            gpu_logs.append(f"`logs/{name}.nvidia-smi.txt`")
    if gpu_logs:
        gpu_text = (data.OUT / "logs/flow_0.nvidia-smi.txt").read_text()
        header = next(line.strip("| ").strip() for line in gpu_text.splitlines() if "NVIDIA-SMI" in line)
        lines += ["", f"- {header}", f"- {' '.join(gpu_logs)}"]
    lines += ["", "## 8. 산출물과 커밋", "", f"- `{data.OUT.relative_to(data.ROOT)}/`",
              "- 보고서 커밋 직전 `origin/quasi_develop..HEAD`",
              *[f"- `{item}`" for item in data.git("log", "--oneline", "origin/quasi_develop..HEAD").splitlines()],
              "", "## push 명령", "", "- QC — 변경 없음", "- FQL — 변경 없음", "- DQC — 변경 없음",
              "", "```bash",
              "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
              "```", ""]
    (data.ROOT / "docs/reports/v2.1gf_graph_flow.md").write_text("\n".join(lines))
