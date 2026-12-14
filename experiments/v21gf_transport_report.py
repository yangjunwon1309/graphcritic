"""Render the numeric Transport MH 300 report from completed stage records."""
import json

from v21gf_transport import OUT, ROOT, git, load


def num(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.8g}"
    if isinstance(value, list):
        return " / ".join(map(num, value))
    return str(value)


def pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def section(lines, title):
    lines.extend(("", f"## {title}", ""))


def table(lines, headings, rows):
    lines.append("| " + " | ".join(h.replace("|", "\\|") for h in headings) + " |")
    lines.append("|" + "|".join("---" for _ in headings) + "|")
    lines.extend("| " + " | ".join(num(v).replace("|", "\\|") for v in row) + " |" for row in rows)


def render():
    from agents.dqc import DQCAgent
    from v21gf_transport_graph import COMPONENT_SPEC

    logs = OUT / "logs"
    def stage(name):
        return load(logs / f"{name}.result.json")

    gate, coord, s = load(OUT / "gates/input.json"), stage("coordinates"), stage("states")
    graph, constants, t1 = stage("offline_graph"), load(OUT / "constants.json"), stage("table_0")
    comparison = load(ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/graph/graph_report.json")
    inverse = {r: stage(f"inverse_{r}") for r in range(5)}
    flow_train = {r: stage(f"flow_train_{r}") for r in range(5)}
    labels = {r: stage(f"label_{r}") for r in range(5)}
    planner = {r: stage(f"p_{r}") for r in range(5)}
    flow = {(0, step): stage(f"flow_eval_0_{step}") for step in (25000, 50000, 75000, 100000)}
    flow.update({(r, 100000+20000*r): stage(f"flow_eval_{r}_{100000+20000*r}") for r in range(1, 5)})
    collect = {r: stage(f"collect_{r}") for r in range(1, 5)}
    augmentation = {r: stage(f"graph_{r}") for r in range(1, 5)}
    compare = {r: stage(f"compare_{r}") for r in range(1, 5)}
    lines = ["# Graph Critic v2.1gf-tr — Transport MH 300 offline → online"]
    section(lines, "1. 동기화와 입력")
    lines += [f"- 시작 브랜치 `{gate['branch']}`, 입력 확인 HEAD `{gate['head']}`, origin `{gate['compared_origin']}`",
              "- 시작 시 4개 저장소 clean, `133b228` 조상 확인",
              f"- 입력 통과 `{gate['passed']}`, 비교 그래프 복사 `{gate['copied_comparison']}`, demo / 행 / 관측 / 행동 {num(gate['shape'])}"]
    lines += [f"- `{v.strip()}`" for v in gate["submodules"]]
    table(lines, ("입력", "SHA256"), ((f"`{p}`", f"`{h}`") for p,h in sorted(gate["inputs"].items())))
    smi = logs / "calibration.nvidia-smi.txt"
    if smi.exists():
        lines += ["", "```text", smi.read_text().rstrip(), "```"]

    section(lines, "2. S0 좌표·상태·회귀")
    table(lines, ("팔", "비교", "xyzw 최대 차이", "wxyz 최대 차이"),
          ((arm, test, values["xyzw"], values["wxyz"])
           for arm, tests in coord["arm_max"].items() for test, values in tests.items()))
    lines.append("")
    table(lines, ("물체", "xyzw 최대 차이", "wxyz 최대 차이"),
          ((o, v["xyzw"], v["wxyz"]) for o,v in coord["object_max"].items()))
    lines += ["", "- 상태량: HDF5 `robot0_eef_quat_site`·`robot1_eef_quat_site` (xyzw); 오프라인 그래프: 기존 `eef_quat` (xyzw).",
              "- lid_handle 기준: `lid_handle_geom_ids[0]`의 xmat.",
              f"- 관측 순서: `{coord['evaluation_obs_keys']}`; 로봇 순서: `{coord['robots']}`; 행동 차원: {num(coord['robot_action_dims'])}.",
              f"- OSC: `{coord['controllers']['body_parts']['right']}`",
              f"- bin 위치 표준편차: {num(coord['bin_std'])}",
              f"- raw_T 차원별 최대 차이: {num(coord['raw_T_max'])}",
              "- frame별 상대 센서와 회전 차이: `gates/coordinates.json`.",
              f"- Can 회귀: `{s['regression']['can']}`; Square 회귀: `{s['regression']['square']}`.",
              f"- 국면 단위 시험: {sum(c['passed'] for c in s['regression']['phase_unit']['cases'])}/{len(s['regression']['phase_unit']['cases'])}; "
              f"P 라운드 0 seed 1000–1004, 팔별 불일치 {num(planner[0]['phase_execution_check'])}.",
              f"- 정규화 실패 행 수: `{s['state']['normalization_bad']}`; 평가 입력 최대 차이: {num(s['state']['state_path_max'])}.",
              f"- 데이터 팔별 전환 p50 / p90 / 최대: `{s['state']['phase_transitions_p50_p90_max']}`.",
              f"- 기준 물체 비율 / 거리 p50·p90 / 10 cm 초과 비율: `{s['state']['reference_fraction']}` / "
              f"`{s['state']['reference_distance_p50_p90']}` / `{s['state']['reference_distance_gt_10cm']}`.",
              "- ō_T, s̄, z̄ 차원별 평균과 표준편차: `constants.json`."]
    lines.append("")
    table(lines, ("쌍", "world 최대 차이", "EE 기준 최대 차이"), (
        (name, max(c["relative"][i]["world_max"] for c in coord["saved_frames"]),
         max(c["relative"][i]["eef_max"] for c in coord["saved_frames"]))
        for i,name in enumerate(("robot0 payload", "robot0 lid_handle", "robot1 payload", "robot1 trash"))))

    section(lines, "3. 오프라인 그래프")
    table(lines, ("그래프", "노드", "동일 demo", "다른 demo", "C < C0 비율", "단축량 p50/p90"),
          (("v2.1t-mh-gc", 39283, 1769, 0, comparison["C_less_C0_node_fraction"],
            comparison["shortening_p50_p90_frames"]),
           ("v2.1gf-tr", graph["nodes"], graph["same"], graph["cross"], graph["shorter_rate"],
            graph["shortening_p50_p90"])))
    lines.extend(("", f"- 행 C 차이 p50·p90·최대: {num(graph['row_difference_p50_p90_max'])}",
                  f"- `cost_steps.npy` SHA256: `{graph['cost_sha256']}`",
                  f"- 500 노드 검사: `{graph['accuracy_500']}`; ρ 최대 {num(graph['rho_max'])}; "
                  f"행 C ≤ C0 {graph['row_c_le_c0']}; 유한 노드 {graph['finite_nodes']}/{graph['nodes']}.", ""))
    table(lines, ("성분", "cap p90", "ε", "cap ≥ ε"),
          ((name, cap, eps, cap >= eps) for name, cap, eps in
           zip(COMPONENT_SPEC["names"], graph["cap"], graph["epsilon"])))

    section(lines, "4. 상수와 학습")
    lines.extend((f"- τ_T {num(constants['tau_T'])}, κ_T {num(constants['kappa_T'])}, σ_p {num(constants['sigma_p'])}, 분모 제외 {constants['kappa_excluded']}.",
                  f"- EMA: inv_gamma 1, power 0.75, max 0.9999; step 25k·50k·75k·100k "
                  f"`{[float(DQCAgent.ema_decay(i-1)) for i in (25000, 50000, 75000, 100000)]}`.",
                  f"- train/val demo {s['state']['train_demos']}/{s['state']['val_demos']}.", ""))
    table(lines, ("라운드", "seed", "best step", "실행 step", "val MSE", "SHA256"), (
        (r, m["seed"], m["best_step"], m["steps"], m["val_mse"], f"`{m['sha256']}`")
        for r,i in inverse.items() for m in i["models"]))
    lines.append("")
    table(lines, ("라운드", "gθ 입력 최대 차이", "gθ 출력 최대 차이", "flow 최대 차이", "flow step", "EMA SHA256"),
          ((r, inverse[r]["path_input_max"], inverse[r]["path_prediction_max"], f["path_max"], step, f"`{h}`")
           for r,f in flow_train.items() for step,h in f["checkpoints"].items()))

    lines.append("")
    table(lines, ("라운드", "원본 라벨", "섭동 1 라벨", "섭동 2 라벨", "합계"),
          ((r, *values["counts"], values["rows"]) for r, values in labels.items()))

    section(lines, "5. 오프라인 평가")
    def offline_row(name, item, d):
        return name, pct(item["success_rate"]), item["success_length_p50"], d["empty_fraction"], d["E_p50"]
    table(lines, ("조건", "성공률", "성공 길이 p50", "빈 E 비율", "E 크기 p50"), [
        offline_row("P", planner[0], {"empty_fraction": planner[0]["D1"]["return_fraction"],
                                      "E_p50": planner[0]["D1"]["E_p50"]}),
        *[offline_row(f"flow N=1 {step//1000}k", flow[0,step], flow[0,step]["E_diagnostic"])
          for step in (25000, 50000, 75000, 100000)],
        ("BC, 3 seed 평균", "43.6%", 594.9, None, None),
        ("GSR, 3 seed 평균", "42.0%", 463.2, None, None),
        ("그래프 선택 N=32, 3 seed 평균", "40.0%", 397.6, None, None)])

    section(lines, "6. 온라인 라운드")
    online_eval_steps = {r: sum(planner[i]["env_steps"] + flow[i,100000+20000*i]["env_steps"]
                                for i in range(1, r+1)) for r in range(5)}
    table(lines, ("라운드", "수집 성공률", "flow 성공률 / 성공 길이 p50", "P 성공률 / 성공 길이 p50",
                  "누적 수집 env step", "누적 온라인 env step (수집+평가)", "노드", "가중치 1위 변경 비율", "가중치 평균 TV"), (
        (r, pct(collect[r]["success_rate"]) if r else None,
         f"{pct(flow[r,100000+20000*r]['success_rate'])} / {num(flow[r,100000+20000*r]['success_length_p50'])}",
         f"{pct(planner[r]['success_rate'])} / {num(planner[r]['success_length_p50'])}",
         augmentation[r]["online_env_steps"] if r else 0,
         augmentation[r]["online_env_steps"] + online_eval_steps[r] if r else 0,
         augmentation[r]["nodes"] if r else graph["nodes"],
         compare[r]["top_changed_fraction"] if r else None, compare[r]["mean_total_variation"] if r else None)
        for r in range(5)))
    lines.append("")
    d1_fields = ("decisions", "fraction_E", "E_p50", "return_fraction", "nearest_p50",
                 "N16_online_fraction", "E_online_fraction")
    table(lines, ("라운드", *d1_fields, *planner[0]["D1"]["selected_quality_fraction"].keys()),
          ((r, *(item["D1"][k] for k in d1_fields), *item["D1"]["selected_quality_fraction"].values())
           for r,item in planner.items()))
    lines.append("")
    table(lines, ("라운드", "온라인–오프라인", "온라인 동일", "온라인 서로 다른", "단조 위반 오프라인/온라인",
                  "도달 가능 비율", "cap 위반"),
          ((r, x["bridges"]["online_offline"], x["bridges"]["online_same_episode"], x["bridges"]["online_cross_episode"],
            [x["monotonic_violations"]["offline"], x["monotonic_violations"]["online"]],
            x["reachable_node_fraction"], x["cap_violations"]) for r,x in augmentation.items()))
    lines.append("")
    table(lines, ("라운드", "성분", "상한 적용 비율", "반경 전 p50", "반경 후 p50"),
          ((r, name, item["capped_fraction_by_component"][i], item["pre_cap_online_p50"][i],
            item["post_cap_online_p50"][i]) for r,item in augmentation.items()
           for i,name in enumerate(COMPONENT_SPEC["names"])))
    lines.append("")
    table(lines, ("라운드", "팔", "위치 p50/p90", "회전 p50/p90", "그리퍼 p50/p90"),
          ((r, arm, *([values[k]["p50"], values[k]["p90"]] for k in
                      ("position_command", "rotation_command", "gripper_command")))
           for r,i in inverse.items() for arm,values in i["val_error"].items()))

    section(lines, "7. 국면·기준 물체·진행 단계")
    evaluations = [(f"P {r}", x, OUT / f"eval/round_{r}/P") for r,x in planner.items()] + [
        (f"flow {r}/{step//1000}k", x, OUT / f"eval/round_{r}/flow_{step}") for (r,step),x in flow.items()] + [
        (f"수집 {r}", x, OUT / f"round_{r}/collection") for r,x in collect.items()]
    phase_rows = []
    for name, item, directory in evaluations:
        episodes = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
        for a, arm in enumerate(("robot0", "robot1")):
            fractions = [sum(d["sign_change"][a] for d in e["decisions"]) / len(e["decisions"]) for e in episodes]
            phase_rows.append((name, arm, [q[a] for q in item["D3"]["phase_transitions_p50_p90"]],
                               sum(fractions) / len(fractions)))
    table(lines, ("평가", "팔", "국면 전환 p50 / p90", "chunk 부호 변경 비율"), phase_rows)
    lines.append("")
    table(lines, ("P 라운드", "팔", "payload", "trash", "lid_handle", "거리 p50/p90"),
          ((r, arm, *(x["D5"]["reference_fraction"][a][o] for o in ("payload", "trash", "lid_handle")),
            [v[a] for v in x["D5"]["distance_p50_p90"]])
           for r,x in planner.items() for a,arm in enumerate(("robot0", "robot1"))))
    lines.append("")
    table(lines, ("평가", "결과", "에피소드", "lid 이동", "payload 접근", "payload bin", "trash bin"),
          ((name, label, x["episodes"], *(x["rates"] or [None]*4))
           for name, item, _ in evaluations for label,x in item["progress"].items()))

    section(lines, "8. 일치 시험과 수집 메타데이터")
    table(lines, ("T1", "질의 수", "idx 불일치", "E 불일치", "energy 불일치"),
          ((label, values["queries"], values["idx16"], values["in_E"], values["energy16"])
           for label, values in (("Transport", t1["T1"]), ("Can WB20", t1["Can_T1"]))))
    lines.append("")
    table(lines, ("P 라운드", "T2 결정 수", "idx 불일치", "mode 불일치", "target 불일치", "T3 복귀 수"),
          ((r, x["T2"]["decisions"], x["T2"]["idx16"], x["T2"]["mode"], x["T2"]["target"], x["T3"])
           for r,x in planner.items()))
    lines.append("")
    table(lines, ("수집", "flow SHA256", "seed 범위", "에피소드", "성공", "환경 step", "재시도"), (
        (r, f"`{c['meta_pre']['flow_sha256']}`", f"{c['meta_pre']['seed_list'][0]}–{c['meta_pre']['seed_list'][-1]}",
         c["meta_post"]["episodes"], c["meta_post"]["success_count"], c["meta_post"]["env_step_sum"],
         c["meta_post"]["retries"]) for r,c in collect.items()))
    correction_path = OUT / "gates/corrections.json"
    corrections = load(correction_path) if correction_path.exists() else []
    lines.extend(("", "- `v21gf_transport_data.py:offline_data` — 3개 품질 그룹으로 읽다가 StopIteration (exit 1) — 6개 그룹으로 수정."))
    lines.extend(f"- {entry}" for entry in corrections)

    section(lines, "9. 일반화된 호출")
    table(lines, ("파일과 함수", "변경"), (
        ("v21gf_task.py:raw_state, velocity, goal", "팔·물체·쌍별 상태와 세계 OSC 목표"),
        ("v21gf_candidates.py:build_candidate_table, query_candidates", "테이블 차원, Transport 전수 shortlist 정밀도"),
        ("v21gf_o_run.py:augment_graph", "선택적 TaskSpec; Can·Square 기본 호출 유지"),
        ("v21gf_learning.py:flow_model, flow_predictor", "119/16 설정; 기본 37/8"),
        ("v21iq_inverse.py:_model_factory", "선택적 출력 70; 기본 35"),
        ("v21oc_oracle_continuous_adv.py:WorkerPool", "선택적 worker와 schema; 기존 기본값 유지"),
        ("v21gf_can4_wb20.py:phase_unit_checks", "선택적 기록 경로; Can4 기본값 유지"),
    ))
    lines += ["", "- 기존 Can·Square 실행의 `state`, `goal`, `raw_new` 호출 경로 유지."]

    section(lines, "10. 단계 자원")
    headings = ("단계", "MemoryMax bytes", "W", "wall s", "처리량", "PSS bytes", "RSS bytes", "exit", "GPU")
    def resource_row(path):
        r = load(path)
        unit = r["throughput_unit"]
        throughput = f"{num(r['throughput_per_second'])} {unit}/s" if unit else None
        return (str(path.relative_to(logs)).removesuffix(".resources.json"), r["memory_max_bytes"], r["workers"],
                r["wall_seconds"], throughput, r["pss_bytes"], r["rss_bytes_record_only"], r["exit_code"], r["gpu"])
    table(lines, headings, (resource_row(p) for p in sorted(logs.glob("*.resources.json")) if load(p)["exit_code"] == 0))
    lines.extend(("", "### 실패한 시도", ""))
    table(lines, headings, (resource_row(p) for p in sorted(logs.rglob("*.resources.json")) if load(p)["exit_code"] != 0))

    section(lines, "11. 산출물과 커밋")
    lines.append(f"- `{OUT.relative_to(ROOT)}`")
    lines.extend(f"- `{commit}`" for commit in git("log", "--oneline", "origin/v2.1oc..HEAD").splitlines())
    section(lines, "push 명령")
    lines.extend(("- QC: 변경 없음", "- FQL: 변경 없음", "- DQC: 변경 없음", "", "```bash",
                  "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
                  "```", ""))
    path = ROOT / "docs/reports/v2.1gf_transport_mh_online.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"report": str(path), "lines": len(lines)}
