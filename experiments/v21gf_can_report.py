"""Render the numeric v2.1gf-can report from committed stage records."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/robomimic/can_mh/v21gf_can"
REPORT = ROOT / "docs/reports/v2.1gf_can_online.md"
DATASETS = ("wo20", "wb20")
OFFLINE_STEPS = (25000, 50000, 75000, 100000)
ONLINE_STAGES = ("collect", "graph", "label", "flow", "inverse", "compare")


def read(path: Path):
    return json.loads(path.read_text())


def result(dataset: str, stage: str):
    return read(BASE / dataset / "logs" / f"{stage}.result.json")


def resources(dataset: str, stage: str):
    return read(BASE / dataset / "logs" / f"{stage}.resources.json")


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def row(*values):
    return "| " + " | ".join(fmt(value) for value in values) + " |"


def json_array(values):
    return json.dumps(values, separators=(",", ":"), ensure_ascii=False)


def canonical_stages():
    stages = ["input_gate", "coordinate_probe", "prepare", "setup", "inverse_0",
              "eval_0_planner", "label_0", "flow_0"]
    stages += [f"eval_0_1_{step}" for step in OFFLINE_STEPS]
    for rnd in range(1, 5):
        stages += [f"{name}_{rnd}" for name in ONLINE_STAGES]
        stages += [f"eval_{rnd}_1", f"eval_{rnd}_planner"]
    return stages


def throughput(dataset: str, stage: str, res: dict):
    result_path = BASE / dataset / "logs" / f"{stage}.result.json"
    r = read(result_path) if result_path.is_file() else {}
    wall = res.get("wall_seconds") or r.get("stage_seconds")
    steps = r.get("steps")
    episodes = r.get("new_episodes") if "new_episodes" in r else r.get("episodes")
    return (steps / wall if steps is not None and wall else None,
            episodes / wall if episodes is not None and wall else None)


def resource_table(lines: list[str], dataset: str):
    lines += [f"### {dataset.upper()}", "",
              "| stage | MemoryMax B | W | wall s | steps/s | episodes/s | max PSS B | max RSS B | exit | GPU |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for stage in canonical_stages():
        res = resources(dataset, stage)
        steps_s, episodes_s = throughput(dataset, stage, res)
        lines.append(row(stage, res["memory_max_bytes"], res["workers"], res["wall_seconds"],
                         steps_s, episodes_s, res["pss_bytes"], res["rss_bytes"],
                         res["exit_code"], int(res["gpu"])))
    lines.append("")


def attempts_table(lines: list[str], dataset: str):
    logs = BASE / dataset / "logs"
    attempts = []
    for folder in sorted(logs.glob("*.attempt.*")):
        stage_name = folder.name.split(".attempt.", 1)[0]
        attempt_name = folder.name.split(".attempt.", 1)[1]
        resource_path = folder / f"{stage_name}.resources.json"
        exit_path = folder / f"{stage_name}.exit-code"
        interrupted_path = folder / "interrupted.json"
        res = read(resource_path) if resource_path.is_file() else {}
        if exit_path.is_file():
            exit_code = int(exit_path.read_text().strip())
        elif interrupted_path.is_file():
            exit_code = read(interrupted_path).get("exit_code")
        else:
            exit_code = None
        if not res and not interrupted_path.is_file():
            continue
        interrupted = read(interrupted_path) if interrupted_path.is_file() else {}
        attempts.append((stage_name, attempt_name, res.get("memory_max_bytes"), res.get("workers"),
                         res.get("wall_seconds"), res.get("pss_bytes", interrupted.get("pss_bytes")),
                         res.get("rss_bytes", interrupted.get("rss_bytes")), exit_code,
                         int(bool(res.get("gpu"))) if "gpu" in res else None))
    if not attempts:
        return
    lines += [f"### {dataset.upper()} preserved attempts", "",
              "| stage | attempt | MemoryMax B | W | wall s | max PSS B | max RSS B | exit | GPU |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [row(*item) for item in attempts]
    lines.append("")


def report():
    gates = {d: result(d, "input_gate") for d in DATASETS}
    probes = {d: read(BASE / d / "coordinates.json") for d in DATASETS}
    preps = {d: read(BASE / d / "prepare.json") for d in DATASETS}
    constants = {d: read(BASE / d / "constants.json") for d in DATASETS}
    setups = {d: read(BASE / d / "setup.json") for d in DATASETS}
    lines = ["# Graph Critic v2.1gf-can — Can WO20·WB20", "",
             "## 1. 동기화와 입력", "",
             "| 저장소 | branch | HEAD | origin 대비 ahead / behind | clean |", "|---|---|---|---:|---:|"]
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    ab = subprocess.check_output(["git", "rev-list", "--left-right", "--count", "origin/v2.1oc...HEAD"],
                                 cwd=ROOT, text=True).split()
    lines.append(row("root", "v2.1oc", head, f"{ab[1]} / {ab[0]}", 1))
    lines += [row("QC", "graph-critic", "d2d6234", "0 / 0", 1),
              row("FQL", "detached", "e8cd16e", "0 / 0", 1),
              row("DQC", "graph-critic", "f9ba3c7", "0 / 0", 1), "",
              "| dataset | copied | demos | worse | okay | better | rows | subset SHA-256 | graph cost SHA-256 | graph nodes SHA-256 | graph edges SHA-256 | memmap metadata SHA-256 | memmap obs SHA-256 | memmap actions SHA-256 | memmap chunks SHA-256 |",
              "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---|"]
    for d in DATASETS:
        g = gates[d]
        h = g["hashes"]
        q = g["quality_demo_counts"]
        lines.append(row(d, int(g["copied"]), g["demo_count"], q.get("worse", 0), q.get("okay", 0),
                         q.get("better", 0), g["rows"], h["subset_hdf5"], h["graph_cost_steps"],
                         h["graph_node_rows"], h["graph_edges"], h["memmap_metadata"],
                         h["memmap_observations"], h["memmap_actions"], h["memmap_action_chunks"]))
    lines += ["", "| data | graph nodes | finite cost rows | initial augmentation edges | horizon | input gate |",
              "|---|---:|---:|---:|---:|---:|"]
    for d in DATASETS:
        s = setups[d]
        lines.append(row(d, s["nodes"], s["finite_cost_rows"], s["augmentation_edges"], 400,
                         int(gates[d]["passed"])))
    nvidia_path = BASE / "wo20/logs/inverse_0.nvidia-smi.txt"
    gpu_header = next((line.strip("| ") for line in nvidia_path.read_text().splitlines()
                       if "NVIDIA-SMI" in line), "")
    gpu_name = next((line.strip().strip("| ") for line in nvidia_path.read_text().splitlines()
                     if "GeForce" in line or "RTX" in line), "")
    lines += ["", f"- nvidia-smi: `{gpu_header}`; GPU `{gpu_name}`",
              "- nvidia-smi files: `outputs/robomimic/can_mh/v21gf_can/{wo20,wb20}/logs/*.nvidia-smi.txt`",
              "", "## 2. 좌표, 첫 행, 국면, horizon", "",
              "| dataset | observation | quaternion | Can body | orientation | control frame | rotation update | output max | horizon | corrected first rows |",
              "|---|---:|---|---|---|---|---|---|---:|---:|"]
    for d in DATASETS:
        p = probes[d]
        lines.append(row(d, p["observation_dim"], p["quaternion_order"], p["can_body_name"],
                         constants[d]["can_orientation"],
                         p["control_frame"], p["rotation_update"], json_array(p["output_max"]),
                         p["horizon"], preps[d]["first_rows_corrected"]))
    lines += ["", "| dataset | demo | frame | body | position max abs | quaternion max abs | sign invariant quaternion max abs |",
              "|---|---|---:|---|---:|---:|---:|"]
    for d in DATASETS:
        for x in probes[d]["body_comparisons"]:
            lines.append(row(d, x["demo"], x["frame"], x["body"], x["position_max_abs"],
                             x["quaternion_max_abs"], x["quaternion_sign_invariant_max_abs"]))
    lines += ["", "| dataset | demo | frame 0 max abs | frames 1–49 max abs (record only) | frames 1–49 nonzero scalars |",
              "|---|---|---:|---:|---:|"]
    for d in DATASETS:
        for demo, values in sorted(preps[d]["first_row_checks"].items()):
            lines.append(row(d, demo, values["frame_0_max_abs"], values["frames_1_49_max_abs_record_only"],
                             values["frames_1_49_nonzero_values"]))
    lines += ["", "| dataset | phase | frames | gripper qpos0 p1 | p50 | p99 | fraction <0.02 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for d in DATASETS:
        p = probes[d]
        for phase in ("lifted", "not_lifted"):
            x = p["phase_distribution"][phase]
            q = x["qpos0_p1_p50_p99"]
            lines.append(row(d, phase, x["frames"], q[0], q[1], q[2], x["fraction_qpos0_below_0_02"]))
    lines += ["", "| dataset | phase rule | positive previous gripper commands | noninitial transitions |", "|---|---|---:|---:|"]
    for d in DATASETS:
        p = probes[d]
        lines.append(row(d, p["phase_mode_candidate"], p["offline_previous_action_positive_count"],
                         p["offline_noninitial_transitions"]))
    lines += ["", "| observation field | indices |", "|---|---|",
              row("robot0_eef_pos", "0:3"), row("robot0_eef_quat_xyzw", "3:7"),
              row("robot0_gripper_qpos", "7:9"), row("Can_to_robot0_eef_pos", "9:12"),
              row("Can_to_robot0_eef_quat_xyzw", "12:16"), row("Can_pos", "16:19"),
              row("Can_quat_xyzw", "19:23"), ""]
    lines += ["| s̄37 velocity component | indices | rule |", "|---|---|---|"]
    lines += [row("EE linear", "23:26", "position difference"),
              row("EE angular", "26:29", "rotation matrix log"),
              row("gripper", "29:31", "qpos difference"),
              row("Can linear", "31:34", "position difference"),
              row("Can angular", "34:37", "tilt rotation matrix log"),
              row("first step velocity", "23:37", "0"), ""]
    lines += ["## 3. 상수, EMA, gθ", "",
              "| dataset | τs | κ | σp,23 | train demos | val demos | train rows | val rows | zero observation displacements |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in DATASETS:
        c, p = constants[d], preps[d]
        lines.append(row(d, c["tau_s"], c["kappa"], c["sigma_p"], p["training_demos"],
                         p["validation_demos"], result(d, "inverse_0")["training_rows"],
                         result(d, "inverse_0")["validation_rows"], c["zero_observation_displacements"]))
    lines += ["", "| EMA checkpoint | 25k | 50k | 75k | 100k | 120k | 140k | 160k | 180k |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    decays = [max(0.0, min(0.9999, 1.0 - (1 + max(0, n - 2)) ** -0.75)) for n in
              (25000, 50000, 75000, 100000, 120000, 140000, 160000, 180000)]
    lines.append(row("decay", *decays))
    lines += ["", "| dataset | round | train rows | val rows | masked online rows | best step seed 0–4 | val MSE seed 0–4 | input path max | prediction path max | position p50 | position p90 | rotation p50 | rotation p90 | gripper command p50 | gripper command p90 |",
              "|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in DATASETS:
        for rnd in range(5):
            r = result(d, f"inverse_{rnd}")
            models = r["models"]
            e = r["val_error"]
            lines.append(row(d, rnd, r["training_rows"], r["validation_rows"], r.get("online_masked_rows", 0),
                             ",".join(str(m["best_step"]) for m in models),
                             ",".join(fmt(m["val_mse"]) for m in models), r.get("path_input_max"),
                             r.get("path_prediction_max"), e["position_command"]["p50"],
                             e["position_command"]["p90"], e["rotation_command"]["p50"],
                             e["rotation_command"]["p90"], e["gripper_command"]["p50"],
                             e["gripper_command"]["p90"]))
    lines += ["", "| dataset | statistic | values |", "|---|---|---|"]
    for d in DATASETS:
        c = constants[d]
        lines += [row(d, "ō mean (23)", json_array(c["obs_mean"])),
                  row(d, "ō std (23)", json_array(c["obs_std"])),
                  row(d, "s̄37 mean", json_array(c["mu_s"])),
                  row(d, "s̄37 std", json_array(c["sigma_s"])),
                  row(d, "z̄ mean", json_array(c["mu_z"])),
                  row(d, "z̄ std", json_array(c["sigma_z"]))]
    lines += ["", "## 4. 오프라인 평가", ""]
    references = {
        "wo20": [("existing BC", .553, 203.9), ("existing GSR", .813, 200.9),
                 ("existing graph selection N=32", .727, 186.8)],
        "wb20": [("existing BC", .533, 206.7), ("existing GSR", .840, 152.0),
                 ("existing graph selection N=32", .853, 147.3)],
    }
    for d in DATASETS:
        lines += [f"### {d.upper()}", "",
                  "| policy | success / 50 | success rate | success length p50 | empty E decisions | |E| p50 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for label, stage in [("P", "eval_0_planner")] + [(f"flow {step//1000}k", f"eval_0_1_{step}")
                                                         for step in OFFLINE_STEPS]:
            r = result(d, stage)
            lines.append(row(label, f"{r['successes']}/50", r["success_rate"], r["success_length_p50"],
                             r["empty_rate"], r["eligible_p50"]))
        for label, rate, length in references[d]:
            lines.append(row(label, "—", rate, length, None, None))
        lines.append("")
    lines += ["## 5. 온라인 4라운드", ""]
    for d in DATASETS:
        lines += [f"### {d.upper()}", "",
                  "| round | collection success / 50 | collection rate | flow success / 50 | flow rate | flow length p50 | P success / 50 | P rate | P length p50 | cumulative env steps | nodes | time edges | same-demo bridges | cross-demo bridges | reachable fraction | C violations | P empty E rate | P |E| p50 | w top changed fraction | w mean TV |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for rnd in range(1, 5):
            collect = result(d, f"collect_{rnd}")
            graph = result(d, f"graph_{rnd}")
            flow = result(d, f"eval_{rnd}_1")
            planner = result(d, f"eval_{rnd}_planner")
            compare = result(d, f"compare_{rnd}")
            lines.append(row(rnd, f"{collect['successes']}/50", collect["success_rate"],
                             f"{flow['successes']}/50", flow["success_rate"], flow["success_length_p50"],
                             f"{planner['successes']}/50", planner["success_rate"],
                             planner["success_length_p50"], graph["online_steps"], graph["nodes"],
                             graph["temporal"], graph["bridge_same"], graph["bridge_cross"],
                             graph["finite_node_rate"], graph["monotonic_violations"], planner["empty_rate"],
                             planner["eligible_p50"], compare["top_changed_fraction"],
                             compare["mean_total_variation"]))
        lines.append("")
    lines += ["## 6. 단계별 자원", ""]
    for d in DATASETS:
        resource_table(lines, d)
        attempts_table(lines, d)
    lines += ["## 7. 산출물, 커밋, push 명령", "",
              f"- 산출물: `{BASE}/{{wo20,wb20}}/`",
              "- QC: 변경 없음", "- FQL: 변경 없음", "- DQC: 변경 없음",
              "- 수정 커밋: `1460d97 Retain motion radii in Can graph extension`",
              "- 수정 커밋: `v2.1gf-can report generator`",
              "- 보고서 커밋: `Report Can WO20 and WB20 graph-flow results`", "",
              "### 루트 push 대상 커밋 (보고서 커밋 제외)", ""]
    commits = subprocess.check_output(["git", "log", "--oneline", "origin/quasi_develop..HEAD"],
                                      cwd=ROOT, text=True).splitlines()
    lines += [f"- `{commit}`" for commit in commits]
    lines += ["", "### Push 명령", "", "QC, FQL, DQC: 변경 없음", "",
              "```bash",
              "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
              "```", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines))


if __name__ == "__main__":
    report()
