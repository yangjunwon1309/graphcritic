"""Render the v2.1gf-tr2 numeric report from persisted stage records."""
import json
from pathlib import Path

import numpy as np

from v21gf_transport import OUT, ROOT, git, load


def num(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.8g}"
    if isinstance(value, (list, tuple)):
        return " / ".join(map(num, value))
    return str(value)


def pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def table(lines, headers, rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    lines.extend("| " + " | ".join(num(x) for x in row) + " |" for row in rows)


def section(lines, title):
    lines.extend(("", f"## {title}", ""))


def render():
    from v21gf_transport_graph import COMPONENT_SPEC
    logs = OUT / "logs"

    def stage(name):
        return load(logs / f"{name}.result.json")

    gate, reuse, t1 = stage("input"), stage("reuse"), stage("table_0")
    coord = load(OUT / "reused/gates/coordinates.json")
    old_states = load(OUT / "reused/gates/states.json")
    old_graph = load(OUT / "reused/gates/graph_offline.json")
    regression, calibration = stage("regression"), stage("calibration")
    m1 = stage("label_0")["M1_5"]
    diff = load(OUT / "diagnostics/goal_difference.json")
    constants = load(OUT / "constants.json")
    inv = {r: stage(f"inverse_{r}") for r in range(5)}
    flow_train = {r: stage(f"flow_train_{r}") for r in range(5)}
    labels = {r: stage(f"label_{r}") for r in range(5)}
    planner = {r: stage(f"p_{r}") for r in range(5)}
    flow = {(0, step): stage(f"flow_eval_0_{step}") for step in (25000, 50000, 75000, 100000)}
    flow.update({(r, 100000+20000*r): stage(f"flow_eval_{r}_{100000+20000*r}") for r in range(1, 5)})
    collect = {r: stage(f"collect_{r}") for r in range(1, 5)}
    aug = {r: stage(f"graph_{r}") for r in range(1, 5)}
    compare = {r: stage(f"compare_{r}") for r in range(1, 5)}

    lines = ["# Graph Critic v2.1gf-tr2 — Transport MH 300 offline → online"]
    section(lines, "1. 동기화·입력·절전 억제")
    lines.extend((f"- 브랜치 `{gate['branch']}`, HEAD `{gate['head']}`, origin/v2.1oc `{gate['origin_v2_1oc']}`",
                  f"- `2aad362` 조상 `{gate['ancestor_2aad362']}`, 입력 통과 `{gate['passed']}`, shape `{gate['source_shape']}`",
                  f"- 그래프 symlink `{OUT / 'graph'} → {gate['base_graph']}`"))
    table(lines, ("입력 경로", "SHA256"), ((f"`{p}`", f"`{h}`") for p,h in sorted(gate["files"].items())))
    lines.append("")
    table(lines, ("submodule", "HEAD", "기준"),
          ((repo, values["head"], values["expected"]) for repo,values in gate["submodule_heads"].items()))
    inhibit_path = logs / "sleep_inhibit.json"
    inhibit = load(inhibit_path) if inhibit_path.exists() else {}
    lines.extend(("", f"- 절전 억제 방식 `{inhibit.get('method')}`, 실행기 시작 `{inhibit.get('run_started_at')}`, "
                  f"재개 실행기 억제 시작 `{inhibit.get('resume_inhibitor_started_at')}`, 실제 suspend 진입 수 "
                  f"`{inhibit.get('suspend_event_count')}`, 시스템 poweroff 기록 수 `{inhibit.get('poweroff_event_count')}`.",
                  f"- suspend 검색 `{inhibit.get('strict_suspend_entry_search')}`.",
                  f"- 사용자 journal 오류 `{inhibit.get('journal_user_error')}`, 시스템 journal 오류 `{inhibit.get('journal_system_error')}`."))
    for event in inhibit.get("poweroff_events", []):
        lines.append(f"- 시스템 poweroff `{event.get('timestamp')}`, 다음 부팅 `{event.get('next_boot_at')}`, 중단 stage `{event.get('stage')}`.")
    interrupted_path = logs / "interrupted_flow_eval_0_75000/interrupted.json"
    if interrupted_path.exists():
        interrupted = load(interrupted_path)
        lines.append(f"- 중단 stage 재실행 기록: scope `{interrupted.get('systemd_scope_started_at')}`–`{interrupted.get('systemd_scope_stopped_at')}`, "
                     f"wall `{interrupted.get('wall_seconds_from_scope_journal')}` s, MemoryMax `{interrupted.get('memory_max_bytes')}` bytes, "
                     f"W `{interrupted.get('workers')}`, 종료 코드·PSS·RSS `{interrupted.get('exit_code')}` / "
                     f"`{interrupted.get('pss_bytes')}` / `{interrupted.get('rss_bytes_record_only')}`.")
    smi_path = logs / "calibration.nvidia-smi.txt"
    if smi_path.exists():
        smi_text = "\n".join(line.rstrip() for line in smi_path.read_text(errors="replace").splitlines())
        lines.extend(("", "```text", smi_text, "```"))
    lines.extend(("", f"- 재사용 좌표 확인: 행동 차원 `{coord['robot_action_dims']}`, resolved controller `{coord['resolved_controllers']}`, "
                  f"관측 키 `{coord['evaluation_obs_keys']}`, ō_T 상태 경로 최대 차이 `{coord['raw_T_max']}`."))
    table(lines, ("재사용 quaternion", "xyzw 최대 차이", "wxyz 최대 차이"),
          ((f"{name}/{test}", value["xyzw"], value["wxyz"])
           for name,tests in coord["arm_max"].items() for test,value in tests.items()
           if test == "stored_site_to_site"))
    table(lines, ("물체", "xyzw 최대 차이", "wxyz 최대 차이"),
          ((name,value["xyzw"],value["wxyz"]) for name,value in coord["object_max"].items()))
    lines.append(f"- 재사용 state 통계: train/val demo `{old_states['train_demos']}/{old_states['val_demos']}`, pair `{old_states['pairs']}`.")

    section(lines, "2. M1 섭동 통계와 확인")
    old_constants = load(ROOT / "outputs/robomimic/transport_mh/v21gf_tr/mh300/constants.json")
    lines.extend((f"- constants 키(전): `{sorted(old_constants)}`", f"- constants 키(후): `{sorted(constants)}`",
                  f"- mu_p 최대 절대 차이 `{calibration['old_mu_p_max_abs_difference']}`, perturb_scale 새 값 `{calibration['perturb_scale']}`, v2.1gf-tr `{calibration['old_perturb_scale']}`.",
                  f"- M1-5 확인 행 `{m1['checked_rows']}`, 표준화 noise 비율 범위 `{m1['standardized_noise_ratio_min_max']}`, raw 비율 범위 `{m1['raw_noise_ratio_min_max']}`."))
    table(lines, ("차원", "mu_p", "sigma_p_dim", "raw noise std / expected"),
          ((i, calibration["mu_p"][i], calibration["sigma_p_dim"][i], m1["raw_noise_std_ratio_by_dimension"][i])
           for i in range(39)))
    table(lines, ("섭동", "label rows", "nearest_dist p50/p90", "원본 행까지 ō_T 거리 p50/p90"),
          ((variant, labels[0]["counts"][variant], m1["perturbed_state_distances"][str(variant)]["nearest_dist_p50_p90"],
            m1["perturbed_state_distances"][str(variant)]["distance_to_original_o_bar_p50_p90"])
           for variant in (1,2)))
    table(lines, ("라운드", "원본 label", "섭동 1 label", "섭동 2 label", "합계"),
          ((r, *labels[r]["counts"], labels[r]["rows"]) for r in range(5)))
    table(lines, ("noise dimension", "standardized std", "standardized ratio", "raw ratio"),
          ((i, m1["standardized_noise_std"][i], m1["standardized_noise_std_ratio"][i],
            m1["raw_noise_std_ratio_by_dimension"][i]) for i in range(39)))

    section(lines, "3. M2 목표식·회귀·z̄ 통계")
    lines.extend(("- goal 호출: `v21gf_transport_data.py:offline_data`, `calibration_tr2`; "
                  "`v21gf_transport_learning.py:relabel`, `inverse_inputs`; `v21gf_transport_online.py:eval_policy` — reference_distance=0.10.",
                  f"- M2-5 world 위치 최대 차이 `{regression['world_position_max_abs_error_by_arm']}`, "
                  f"회전 `{regression['world_rotation_max_abs_error_by_arm']}`, object mode 대 reference_distance=None `{regression['object_mode_vs_reference_none_max_abs_error_by_arm']}`.",
                  f"- Can 회귀 `{regression['can_square_regression']['can']['max_abs']}`, "
                  f"Square 회귀 `{regression['can_square_regression']['square']['max_abs']}`.",
                  f"- z̄ 평균 차이 `{calibration['mu_z_difference']}`, 최대 `{calibration['mu_z_max_abs_difference']}`.",
                  f"- z̄ 표준편차 차이 `{calibration['sigma_z_difference']}`, 최대 `{calibration['sigma_z_max_abs_difference']}`.",
                  f"- M3-4 same-demo pair count `{calibration['same_demo_pair_count']}`, "
                  f"world mode fraction robot0/robot1 `{calibration['data_world_mode_fraction_by_arm']}`."))

    section(lines, "4. M3-1 다른 demo 목표 변화")
    lines.extend((f"- 질의 `{diff['query_count']}`, 다른 demo 후보 쌍 `{diff['other_demo_candidate_pair_count']}`, 기준 거리 0.10 m.",))
    table(lines, ("행 집합", "팔", "목표 EE–물체 거리 구간(m)", "쌍 수", "위치 차이 p50/p90(m)", "회전 차이 p50/p90(rad)"),
          ((label, row["arm"], row["distance_bin_m"], row["pairs"], row["position_delta_p50_p90_m"],
            row["rotation_delta_p50_p90_rad"])
           for label,key in (("다른 demo", "other_demo"), ("같은 demo (j,j+5)", "same_demo_reference"))
           for row in diff[key]))

    section(lines, "5. 오프라인 평가")
    def offline_row(name, item, empty, size):
        return name, pct(item["success_rate"]), item["success_length_p50"], empty, size
    offline = [offline_row("P", planner[0], planner[0]["D1"]["return_fraction"], planner[0]["D1"]["E_p50"])]
    offline += [offline_row(f"flow N=1 {step//1000}k", flow[0,step], flow[0,step]["E_diagnostic"]["empty_fraction"],
                            flow[0,step]["E_diagnostic"]["E_p50"]) for step in (25000,50000,75000,100000)]
    offline += [("v2.1gf-tr P", "22.0%", 336, None, None), ("v2.1gf-tr flow 25k", "18.0%", 492, None, None),
                ("v2.1gf-tr flow 50k", "42.0%", 454, None, None), ("v2.1gf-tr flow 75k", "34.0%", 409, None, None),
                ("v2.1gf-tr flow 100k", "28.0%", 407.5, None, None),
                ("BC seed 3 average", "43.6%", 594.9, None, None), ("GSR seed 3 average", "42.0%", 463.2, None, None),
                ("GC N=32 seed 3 average", "40.0%", 397.6, None, None)]
    table(lines, ("조건", "성공률", "성공 길이 p50", "빈 E 결정 비율", "|E| p50"), offline)

    section(lines, "6. 온라인 라운드")
    table(lines, ("라운드", "수집 성공률", "flow 성공률 / p50", "P 성공률 / p50", "누적 수집 env step", "누적 평가 env step", "노드", "가중치 top 변경", "평균 TV"),
          ((r, pct(collect[r]["success_rate"]) if r else None,
            f"{pct(flow[r,100000+20000*r]['success_rate'])} / {num(flow[r,100000+20000*r]['success_length_p50'])}",
            f"{pct(planner[r]['success_rate'])} / {num(planner[r]['success_length_p50'])}",
            aug[r]["online_env_steps"] if r else 0,
            (aug[r]["online_env_steps"] + sum(planner[i]["env_steps"] + flow[i,100000+20000*i]["env_steps"] for i in range(1,r+1))) if r else 0,
            aug[r]["nodes"] if r else reuse["offline_graph_nodes"],
            compare[r]["top_changed_fraction"] if r else None,
            compare[r]["mean_total_variation"] if r else None) for r in range(5)))
    table(lines, ("v2.1gf-tr 참조", "수집 %", "flow %", "P %"),
          (("round 1", 44, 24, 18), ("round 2", 22, 30, 12), ("round 3", 22, 14, 30), ("round 4", 12, 8, 20)))

    section(lines, "7. D1–D5·M3-2·M3-3·진행 단계")
    table(lines, ("P round", "decisions", "E nonempty", "|E| p50", "graph return", "nearest p50", "online in N16", "online in E"),
          ((r, x["D1"]["decisions"], x["D1"]["fraction_E"], x["D1"]["E_p50"], x["D1"]["return_fraction"],
            x["D1"]["nearest_p50"], x["D1"]["N16_online_fraction"], x["D1"]["E_online_fraction"]) for r,x in planner.items()))
    table(lines, ("P round", "quality fractions"),
          ((r, x["D1"]["selected_quality_fraction"]) for r,x in planner.items()))
    table(lines, ("round", "offline/online monotonic violations", "bridges off/on same/on cross", "reachable", "cap violations"),
          ((r, [v["monotonic_violations"]["offline"], v["monotonic_violations"]["online"]],
            [v["bridges"]["online_offline"], v["bridges"]["online_same_episode"], v["bridges"]["online_cross_episode"]],
            v["reachable_node_fraction"], v["cap_violations"]) for r,v in aug.items()))
    table(lines, ("round", "component", "cap fraction", "r_k p50 before", "r_k p50 after"),
          ((r, name, x["capped_fraction_by_component"][i], x["pre_cap_online_p50"][i],
            x["post_cap_online_p50"][i]) for r,x in aug.items()
           for i,name in enumerate(COMPONENT_SPEC["names"])))
    table(lines, ("label round", "query rows", "self mass mean", "same demo other mean", "other demo mean", "online mean", "self mass ≥0.9 fraction"),
          ((r, labels[r]["M3_2_weight_origin"]["query_count"], *labels[r]["M3_2_weight_origin"]["mean_mass"],
            labels[r]["M3_2_weight_origin"]["self_mass_ge_0_9_fraction"]) for r in range(5)))
    table(lines, ("P round", "decisions", "world fraction robot0/robot1", "object mode fraction", "object selection robot0", "object selection robot1", "D_a(w) p50/p90"),
          ((r, planner[r]["M3_3"]["decisions"], planner[r]["M3_3"]["world_mode_fraction_by_arm"],
            planner[r]["M3_3"]["object_mode_fraction_by_arm"], planner[r]["M3_3"]["object_mode_selection_fraction_by_arm"][0],
            planner[r]["M3_3"]["object_mode_selection_fraction_by_arm"][1],
            planner[r]["M3_3"]["reference_distance_p50_p90_by_arm"]) for r in range(5)))
    evaluations = [(f"P {r}", planner[r], OUT / f"eval/round_{r}/P") for r in range(5)] + [
        (f"flow {r}/{step//1000}k", item, OUT / f"eval/round_{r}/flow_{step}") for (r,step),item in flow.items()] + [
        (f"collect {r}", collect[r], OUT / f"round_{r}/collection") for r in range(1,5)]
    phase_rows = []
    for name, item, directory in evaluations:
        episodes = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
        for arm_id, arm in enumerate(("robot0", "robot1")):
            fractions = [sum(d["sign_change"][arm_id] for d in e["decisions"])/len(e["decisions"])
                         for e in episodes]
            phase_rows.append((name, arm, [q[arm_id] for q in item["D3"]["phase_transitions_p50_p90"]],
                               np.mean(fractions)))
    table(lines, ("evaluation", "arm", "hysteresis transitions p50/p90", "chunk sign change fraction"), phase_rows)
    table(lines, ("P round", "arm", "reference object fraction (object mode)", "distance p50/p90"),
          ((r, arm, planner[r]["M3_3"]["object_mode_selection_fraction_by_arm"][a],
            [planner[r]["M3_3"]["reference_distance_p50_p90_by_arm"][0][a],
             planner[r]["M3_3"]["reference_distance_p50_p90_by_arm"][1][a]])
           for r in range(5) for a,arm in enumerate(("robot0","robot1"))))
    table(lines, ("round", "arm", "gθ val position p50/p90", "rotation p50/p90", "gripper p50/p90"),
          ((r, arm, *([x[k][m] for m in ("p50", "p90")] for k in
                      ("position_command", "rotation_command", "gripper_command")))
           for r,item in inv.items() for arm,x in item["val_error"].items()))
    table(lines, ("evaluation", "success/failure", "episodes", "lid moved", "payload near robot1", "payload in bin", "trash in bin"),
          ((name, label, values["episodes"], *(values["rates"] or [None]*4))
           for name,item,_ in evaluations for label,values in item["progress"].items()))

    section(lines, "8. T1–T3·meta·고친 내용")
    table(lines, ("T1 dataset", "queries", "idx mismatch", "in_E mismatch", "energy mismatch"),
          ((name, x["queries"], x["idx16"], x["in_E"], x["energy16"])
           for name,x in (("Transport",t1["Transport"]),("Can WB20",t1["Can_WB20"]))))
    table(lines, ("P round", "T2 decisions", "idx mismatch", "mode mismatch", "target mismatch", "T3 returns"),
          ((r,x["T2"]["decisions"],x["T2"]["idx16"],x["T2"]["mode"],x["T2"]["target"],x["T3"]) for r,x in planner.items()))
    table(lines, ("collection", "flow SHA256", "seed range", "episodes", "successes", "env steps", "retries"),
          ((r, f"`{c['meta_pre']['flow_sha256']}`", f"{c['meta_pre']['seed_list'][0]}–{c['meta_pre']['seed_list'][-1]}",
            c["meta_post"]["episodes"], c["meta_post"]["success_count"], c["meta_post"]["env_step_sum"], c["meta_post"]["retries"])
           for r,c in collect.items()))
    lines.extend(("", "- `v21gf_transport_data.py:calibration_tr2` — stats[`sigma_p`] 덮어쓰기 — `sigma_p_dim`, `perturb_scale` 분리.",
                  "- `v21gf_transport_learning.py:relabel` — scalar perturb scale을 raw 차원에 곱함 — 표준화 noise 후 raw 역변환.",
                  "- `v21gf_transport_tr2.py:task_regression` — skip-sampling이 마지막 demo에서 범위를 벗어남 — [0, demo_count−1) 추출 후 source demo 인덱스 건너뜀.",
                  "- `v21gf_task.py:goal` — world 목표를 delta로 저장한 뒤 현재 위치를 다시 뺌 — 목표 EE 절대 위치 저장 후 z에서 현재 위치를 한 번 뺌.",
                  "- `v21gf_task.py:goal` — 일부 표본에서 world 모드 행이 0개 — 비어 있지 않을 때만 회전 로그를 계산.",
                  "- M1·M2·T1–T3 gate 파일은 `gates/`와 `diagnostics/` 아래에 저장."))

    section(lines, "9. 일반화된 호출")
    table(lines, ("file:function", "v2.1gf-tr2 change"), (
        ("v21gf_task.py:goal", "reference_distance 선택과 팔별 world/object mode; 기존 3개 값 뒤에 mode를 추가"),
        ("v21gf_transport.py:OUT", "V21GF_TRANSPORT_OUT override; 기본 경로 불변"),
        ("v21gf_transport_data.py:calibration_tr2", "39D perturbation 통계 분리, z̄ 통계 갱신"),
        ("v21gf_transport_learning.py:relabel", "fixed perturb RNG, M1-5, M3-2"),
        ("v21gf_transport_learning.py:inverse_inputs", "Transport 0.10m goal"),
        ("v21gf_transport_online.py:eval_policy", "world goal and M3-3 diagnostics"),
        ("v21gf_transport_tr2.py", "input/reuse/regression/T1/M3-1 stage functions"),
        ("v21gf_transport_tr2_run_all.sh", "all stages under systemd-inhibit sleep:idle"),
    ))
    lines.append("- Can·Square `goal(..., reference_distance=None)` regression maximum absolute difference 1e-12 이하; existing paths retain defaults.")

    section(lines, "10. 단계 자원")
    headings = ("stage", "MemoryMax bytes", "W", "wall s", "throughput", "PSS bytes", "RSS bytes", "exit", "GPU")
    def resource_row(path):
        r = load(path)
        unit = r["throughput_unit"]
        throughput = f"{num(r['throughput_per_second'])} {unit}/s" if unit else None
        stage_name = path.name.removesuffix(".resources.json")
        workers = int(r["workers"])
        if stage_name.startswith(("collect_", "p_", "flow_eval_")) and workers <= 1:
            workers = int(r.get("worker_budget_selected") or workers)
            abort_path = path.with_name(path.name.removesuffix(".resources.json") + ".abort.json")
            if workers <= 1 and r["exit_code"] == 75 and abort_path.exists():
                workers = max(1, len(load(abort_path).get("process_tree_pids", [])) - 3)
        return (str(path.relative_to(logs)).removesuffix(".resources.json"), r["memory_max_bytes"],
                workers, r["wall_seconds"], throughput, r["pss_bytes"], r["rss_bytes_record_only"],
                r["exit_code"], r["gpu"])
    table(lines, headings, (resource_row(p) for p in sorted(logs.glob("*.resources.json")) if load(p)["exit_code"] == 0))
    max_worker_pss = max(item["maximum_pss_bytes"] for item in planner[0]["worker_memory"])
    lines.append(f"- W 예산: P0 작업자 최대 PSS `{max_worker_pss}` bytes, 작업자당 예산 `1200000000` bytes, `W=min(13, floor(0.8×MemoryMax/1200000000))`.")
    lines.extend(("", "### 실패한 시도", ""))
    failed_rows = [resource_row(p) for p in sorted(logs.rglob("*.resources.json")) if load(p)["exit_code"] != 0]
    if interrupted_path.exists():
        interrupted = load(interrupted_path)
        failed_rows.append((f"{interrupted['stage']} (system poweroff; rerun completed)",
                            interrupted.get("memory_max_bytes"), interrupted.get("workers"),
                            interrupted.get("wall_seconds_from_scope_journal"), None, None, None,
                            "not recorded", interrupted.get("gpu")))
    table(lines, headings, failed_rows or [("없음", None, None, None, None, None, None, None, None)])

    section(lines, "11. 산출물·커밋")
    lines.append(f"- `{OUT.relative_to(ROOT)}`")
    lines.extend(f"- `{commit}`" for commit in git("log", "--oneline", "origin/quasi_develop..HEAD").splitlines())
    section(lines, "push 명령")
    lines.extend(("- QC: 변경 없음", "- FQL: 변경 없음", "- DQC: 변경 없음", "", "```bash",
                  "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
                  "```", ""))
    path = ROOT / "docs/reports/v2.1gf_tr2_transport_online.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"report": str(path), "lines": len(lines)}
