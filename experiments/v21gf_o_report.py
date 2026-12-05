"""Write the v2.1gf-o numerical report from the recorded stages."""
import h5py
import numpy as np
import v21gf_data as gf
import v21iq_inverse as iq
import v21oc_oracle_continuous_adv as oc

OUT = gf.ROOT / "outputs/robomimic/square_mh/v21gf_o"
LOGS = OUT / "logs"


def read(stage):
    return gf.read_json(LOGS / f"{stage}.result.json")


def row(*values):
    return "| " + " | ".join("—" if x is None else f"{x:.9g}" if isinstance(x, (float, np.floating)) else str(x)
                                for x in values) + " |"


def checks():
    corrected = gf.load(OUT / "states.npy")
    offsets = gf.array(gf.OUT / "graph", "offsets")
    demos = gf.read_json(gf.OUT / "graph/demos.json")["names"]
    env = oc._make_light_env()
    result = {}
    try:
        with h5py.File(iq.DATA, "r") as h5:
            for demo in ("demo_50", "demo_51", "demo_52"):
                index = demos.index(demo)
                env.reset(options={"seed": 0})
                observations = np.asarray([oc._reset_saved_state(env, state, t)
                                           for t, state in enumerate(h5[f"data/{demo}/states"][:50])])
                error = np.abs(observations[:, 9:16] - corrected[offsets[index]:offsets[index]+50, 9:16])
                # Float equality exposes all residual values; the tolerance count is also reported.
                result[demo] = {"max": float(error.max()), "frames_nonzero": int(np.count_nonzero(np.any(error[1:] > 0, axis=1))),
                                "frames_over_1e_6": int(np.count_nonzero(np.any(error[1:] > 1e-6, axis=1))),
                                "after_first_max": float(error[1:].max())}
    finally:
        env.close()
    gf.write_json(OUT / "frame_check.json", result)
    return result


def report():
    prep, check = gf.read_json(OUT / "prepare.json"), checks()
    lines = ["# Graph Critic v2.1gf-o", "", "## 1. 입력과 환경", "",
             "- branch `v2.1oc`, 선행 커밋 `d2ac7c1`",
             "- subset SHA-256 `52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515`",
             "- v2.1b cost SHA-256 `f5a9b9ebae77be817cd798911048eeeb83c250f052793bce93d6ae457d6ce9e5`",
             "- 관측 통계 SHA-256 `d83572d0a3572532f1a94aa7f72db061aec45cd6f7764eab0adc2b45f5bdb5c0`",
             f"- 수정 행 {prep['first_rows_corrected']} / {prep['rows']}",
             "", "## 2. 관측 수정과 상수", "",
             "| demo | 첫 50 frame 최대 차이 | 1–49 차이 frame 수 | 1–49 차이 > 1e-6 frame 수 | 1–49 최대 차이 |",
             "|---|---:|---:|---:|---:|"]
    for name, x in check.items():
        lines.append(row(name, x["max"], x["frames_nonzero"], x["frames_over_1e_6"], x["after_first_max"]))
    lines += ["", f"- σₚ,₂₃ = {prep['sigma_p23']:.15g}",
              "- τₛ = 2.65390673041908, κ = 9.47469329300703",
              "- EMA decay: step = max(0, n−1), decay = clip(1−(1+step)^(-0.75), 0, 0.9999), step=0이면 0",
              "", "## 3. 오프라인 평가", "",
              "| 정책 | 성공/50 | 성공률 | 성공 길이 p50 | 후보 없음 비율 | E 크기 p50 |",
              "|---|---:|---:|---:|---:|---:|",
              row("D7 참조", 37, .74, 161, .148006785, 16)]
    for title, stage in [("P", "eval_0_planner")] + [(f"flow {step//1000}k",f"eval_0_1_{step}")
                          for step in (25000, 50000, 75000, 100000)]:
        r = read(stage)
        lines.append(row(title, r["successes"], r["success_rate"], r["success_length_p50"], r["empty_rate"], r["eligible_p50"]))
    lines += ["", "| 라운드 | EMA step | SHA-256 |", "|---:|---:|---|"]
    for rnd in range(5):
        for step, digest in read(f"flow_{rnd}")["checkpoints"].items():
            lines.append(row(rnd, step, f"`{digest}`"))
    lines += ["", "## 4. 온라인 라운드", "",
              "| 라운드 | 수집 성공률 | flow 성공률 | 길이 p50 | P 성공률 | 길이 p50 | 누적 env step | 노드 | 시간 간선 | 시연 내 브릿지 | 시연 간 브릿지 | 도달 가능 비율 | C 위반 | P 빈 E 비율 | P E p50 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    baseline = gf.read_json(iq.GRAPH / "gates.json")
    for rnd in range(5):
        flow = read("eval_0_1_100000" if rnd == 0 else f"eval_{rnd}_1")
        planner = read("eval_0_planner" if rnd == 0 else f"eval_{rnd}_planner")
        if rnd:
            graph = read(f"graph_{rnd}")
            collection = read(f"collect_{rnd}")["success_rate"]
            values = (graph["online_steps"], graph["nodes"], graph["temporal"], graph["bridge_same"],
                      graph["bridge_cross"], graph["finite_node_rate"], graph["monotonic_violations"])
        else:
            graph = baseline["G3"]
            nodes = baseline["node_count"]
            values = (0, nodes, nodes-150, graph["pair_scan"]["accepted_same_demo_nonadjacent"],
                      graph["pair_scan"]["accepted_cross_demo"], graph["graph_costs"]["finite_node_fraction"], 0)
            collection = None
        lines.append(row(rnd, collection, flow["success_rate"], flow["success_length_p50"],
                         planner["success_rate"], planner["success_length_p50"], *values,
                         planner["empty_rate"], planner["eligible_p50"]))
    lines += ["", "| 라운드 | 공통 상태 | 최대 가중치 후보 변경 비율 | 평균 total variation |",
              "|---:|---:|---:|---:|"]
    for rnd in range(1,5):
        r = read(f"compare_{rnd}")
        lines.append(row(rnd, r["common_unique_states"], r["top_changed_fraction"], r["mean_total_variation"]))
    lines += ["", "| 라운드 | 검증 위치 p50 | p90 | 그리퍼 p50 | p90 |",
              "|---:|---:|---:|---:|---:|"]
    base = gf.read_json(gf.ROOT / "outputs/robomimic/square_mh/v21gf/logs/inverse_0.result.json")
    for rnd in range(5):
        r = base if rnd == 0 else read(f"inverse_{rnd}")
        e = r["val_error"]
        lines.append(row(rnd, e["position_command"]["p50"], e["position_command"]["p90"],
                         e["gripper_command"]["p50"], e["gripper_command"]["p90"]))
    lines += ["", "## 5. 실행 자원", "",
              "| 단계 | MemoryMax bytes | W | wall 초 | step/s | episode/s | 최대 PSS bytes | 최대 RSS bytes | 종료 | GPU |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    stages = ["prepare", "setup", "eval_0_planner", "label_0", "flow_0"] + [
        f"eval_0_1_{s}" for s in (25000,50000,75000,100000)]
    for rnd in range(1,5):
        stages += [f"{s}_{rnd}" for s in ("collect","graph","label","compare","flow","inverse")]
        stages += [f"eval_{rnd}_1",f"eval_{rnd}_planner"]
    for stage in stages:
        r = gf.read_json(LOGS / f"{stage}.resources.json")
        lines.append(row(stage, r["memory_max_bytes"], r["workers"], r["wall_seconds"], r["steps_per_second"],
                         r["episodes_per_second"], r["pss_bytes"], r["rss_bytes"], r["exit_code"], int(r["gpu"])))
    nvidia = (LOGS / "flow_0.nvidia-smi.txt").read_text()
    header = next(line.strip("| ") for line in nvidia.splitlines() if "NVIDIA-SMI" in line)
    lines += ["", f"- {header}", "- GPU 단계별 기록 `outputs/robomimic/square_mh/v21gf_o/logs/*.nvidia-smi.txt`",
              "- 2라운드 그래프의 온라인 반경 고정 시도와 이후 산출물 보존 `intermediate/online_radii_attempt1/`",
              "", "## 6. 산출물과 커밋", "", f"- `{OUT.relative_to(gf.ROOT)}/`",
              "- 보고서 커밋 직전 `origin/quasi_develop..HEAD`"]
    lines += [f"- `{line}`" for line in gf.git("log", "--oneline", "origin/quasi_develop..HEAD").splitlines()]
    lines += ["", "## push 명령", "", "- QC — 변경 없음", "- FQL — 변경 없음", "- DQC — 변경 없음", "",
              "```bash", "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
              "```", ""]
    (gf.ROOT / "docs/reports/v2.1gf_o_online.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report()
