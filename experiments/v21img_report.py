#!/usr/bin/env python3
"""Numeric-only reports for the DIRECT v2.1img Square experiment."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/yjw/graphcritic")
OUT = ROOT / "outputs/robomimic/v21img"
DOCS = ROOT / "docs/reports"
TASKS = ("sqwo", "sqwb")
CHECKPOINTS = (25000, 50000, 75000, 100000)


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (float, int)):
        return f"{value:.6g}" if isinstance(value, float) else str(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt(x) for x in value)
    return str(value)


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_fmt(x) for x in row) + " |" for row in rows)
    return "\n".join(lines)


def _summary(task, name):
    return _json(OUT / task / name / "summary.json")


def _episode_rows(task, stage):
    path = OUT / task / stage / "episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted(rows, key=lambda row: row["seed"])


def _time_record(stage):
    path = OUT / "logs" / f"{stage}.time-v.txt"
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    match = re.search(r"Elapsed \(wall clock\) time .*?: ([^\n]+)", text)
    peak = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    memory_path = OUT / "logs" / f"{stage}.memory.json"
    memory = _json(memory_path) if memory_path.is_file() else {}
    return {
        "stage": stage,
        "wall": match.group(1).strip() if match else None,
        "max_rss_kib": int(peak.group(1)) if peak else None,
        "max_pss_bytes": memory.get("maximum_process_tree_pss_bytes"),
        "max_file_pss_bytes": memory.get("maximum_process_tree_pss_file_bytes"),
        "max_effective_pss_bytes": memory.get("maximum_process_tree_effective_pss_bytes"),
        "MemoryMax_bytes": memory.get("memory_cap_bytes"),
        "status": memory.get("status"),
    }


def _stage_names(kind):
    stages = ["input_gate"]
    if kind == "final":
        stages.append("report_mid")
    for task in TASKS:
        if kind == "mid":
            stages += [f"{task}_{name}" for name in ("embed", "graph", "labels", "goals", "gtheta", "eval_teacher")]
        else:
            stages += [f"{task}_{name}" for name in ("embed", "graph", "labels", "goals", "gtheta", "eval_teacher",
                "tokens", "train_final", "train_bc")]
            stages += [f"{task}_eval_{policy}_{step}" for policy in ("final", "bc") for step in CHECKPOINTS]
            stages += [f"{task}_cleanup"]
    return stages


def _input_list(kind):
    paths = [OUT / "input_gate.done.json"]
    for task in TASKS:
        if kind == "mid":
            names = ("embed", "graph", "labels", "goals", "gtheta", "eval_teacher")
        else:
            names = ("embed", "graph", "labels", "goals", "gtheta", "eval_teacher", "tokens", "train_final", "train_bc")
        for name in names:
            if name in ("graph", "labels", "goals", "gtheta"):
                paths.append(OUT / task / name / f"{name}.done.json")
            elif name in ("train_final", "train_bc"):
                policy = name.removeprefix("train_")
                paths.append(OUT / task / policy / f"{name}.done.json")
            else:
                paths.append(OUT / task / f"{name}.done.json")
        if kind == "final":
            paths.extend(OUT / task / f"eval_{policy}_{step}.done.json"
                         for policy in ("final", "bc") for step in CHECKPOINTS)
            paths.append(OUT / task / "cleanup.done.json")
    if kind == "final":
        paths.append(OUT / "report_mid.done.json")
    paths.extend(OUT / "logs" / f"{stage}.{suffix}" for stage in _stage_names(kind)
                 for suffix in ("time-v.txt", "memory.json"))
    return paths


def _mid_report():
    lines = ["# DIRECT v2.1img — Square 이미지 그래프와 MAP 교사", "",
        "| Dataset | 행 | 시연 | subset SHA-256 |", "|---|---:|---:|---|"]
    gate = _json(OUT / "input_gate.json")
    for task in TASKS:
        record = gate["datasets"][task]
        lines.append(f"| {task} | {record['state_shape'][0]} | {record['demo_count']} | `{record['subset_sha256']}` |")
    lines.extend(["", "## 입력 확인", "",
        _table(["항목", "값"], [["통과", gate["passed"]], ["가용 공간(bytes)", gate["disk_free_bytes"]],
            ["G1 commit", gate["G1_commit"]], ["G1 worktree clean", not bool(gate["G1_worktree_status"])],
            ["submodule 개수", len(gate["submodule_status"])]]), ""])
    lines += ["## 그래프·라벨·목표·gθ", ""]
    for task in TASKS:
        graph = _summary(task, "graph")
        labels = _summary(task, "labels")
        goals = _summary(task, "goals")
        theta = _summary(task, "gtheta")
        teacher = _summary(task, "eval_teacher")
        lines += [f"### {task}", "", _table(["지표", "값"], [
            ["graph nodes", graph["node_count"]], ["bridges", graph["bridge_count"]],
            ["same-demo bridges", graph["same_demo_bridge_count"]], ["cross-demo bridges", graph["cross_demo_bridge_count"]],
            ["cross-trial node fraction", graph["cross_trial_bridge_node_fraction"]], ["cψ", graph["c_psi"]],
            ["cψ candidates (value/count/fraction)", json.dumps(graph["c_psi_candidates"], separators=(",", ":"))],
            ["first rejection counts", graph["first_rejection_counts"]], ["ρ limiting counts", graph["rho_limiting_counts"]],
            ["τ / κ / κz", [graph["tau"], graph["kappa"], graph["kappa_z"]]],
            ["align low-std dims / effective rank", [graph["align_head"]["low_std_dimensions"], graph["align_head"]["effective_rank"]]],
            ["align dimension std p10/p50/p90", graph["align_head"]["std_p10_p50_p90"]],
            ["graph hard checks", graph["hard_checks"]],
            ["label candidate count p50/p90", labels["candidate_count_p50_p90"]],
            ["label MAP slot fraction", labels["map_slot_fraction"]],
            ["solver fallback / not converged", [labels["solver_fallback_count"], labels["solver_not_converged_count"]]],
            ["weighted goal translation p50/p90", goals["weighted_goal_translation_p50_p90"]],
            ["own 5-frame translation p50/p90", goals["self_5_frame_translation_p50_p90"]],
            ["gθ train/validation pairs", [theta["training_pairs"], theta["validation_pairs"]]],
            ["gθ best step / validation MSE by seed", [[m["best_step"], m["val_mse"]] for m in theta["models"]]],
            ["MAP teacher episodes / successes / rate", [teacher["episodes"], teacher["successes"], teacher["success_rate"]]],
            ["MAP teacher success length p50/p90", [teacher["success_length_p50"], teacher["success_length_p90"]]],
        ]), ""]
        episodes = _episode_rows(task, "eval_teacher")
        lines += ["| MAP teacher seed | success | length | decisions |", "|---:|---:|---:|---:|"]
        lines += [f"| {row['seed']} | {int(row['success'])} | {row['length']} | {row['decision_count']} |" for row in episodes]
        lines.append("")
    lines += ["## 자원", "", _table(["단계", "wall time", "max RSS (KiB)", "max PSS (bytes)",
        "max Pss_File (bytes)", "MemoryMax (bytes)"], [[x["stage"],x["wall"],x["max_rss_kib"],x["max_pss_bytes"],
        x["max_file_pss_bytes"],x["MemoryMax_bytes"]] for x in map(_time_record,_stage_names("mid"))]), ""]
    return "\n".join(lines)


def _final_report():
    lines = ["# DIRECT v2.1img — 이미지 기반 Square 그래프·라벨·flow", ""]
    mid = (OUT / "report_mid.md").read_text(encoding="utf-8")
    lines += [mid[mid.index("## 입력 확인"):], "## 최종 flow 학습·평가", ""]
    for task in TASKS:
        lines += [f"### {task}", ""]
        for policy in ("final", "bc"):
            training = _summary(task, policy)
            records = training["loss_and_timing"]
            mse = [float(x["mse"]) for x in records]
            best = min(records, key=lambda x: float(x["mse"]))
            lines += [f"#### {policy}", "", _table(["지표", "값"], [
                ["condition/output dim", [training["condition_dim"], training["output_dim"]]],
                ["steps / batch", [training["steps"], training["batch"]]],
                ["MSE at 1k / 100k", [records[0]["mse"], records[-1]["mse"]]],
                ["minimum logged MSE / step", [best["mse"], best["step"]]],
                ["wall time (s)", training["wall_time_s"]],
                ["GPU peak allocated / reserved (bytes)", [training["gpu_peak_allocated_bytes"], training["gpu_peak_reserved_bytes"]]],
            ]), "", _table(["checkpoint", "SHA-256"], [[step, training["checkpoint_sha256"][str(step)]] for step in CHECKPOINTS]), ""]
        eval_rows=[]
        for policy in ("final", "bc"):
            for step in CHECKPOINTS:
                evaluation=_summary(task,f"eval_{policy}_{step}")
                eval_rows.append([policy,step,evaluation["episodes"],evaluation["successes"],evaluation["success_rate"],
                    evaluation["success_length_p50"],evaluation["success_length_p90"],evaluation["workers"],
                    evaluation.get("condition_check",{}).get("condition_max_abs_delta")])
        lines += [_table(["policy","checkpoint","episodes","successes","rate","success length p50","p90","workers","condition max |Δ|"],eval_rows), ""]
        cleanup=_json(OUT/task/"cleanup_summary.json")
        lines += [_table(["tokens deleted","token bytes","token SHA-256","checkpoint readback"],
            [[cleanup["tokens_deleted"],cleanup["bytes"],cleanup["token_sha256_before_delete"],cleanup["checkpoint_readback"]]]), ""]
    lines += ["## 자원", "", _table(["단계", "wall time", "max RSS (KiB)", "max PSS (bytes)",
        "max Pss_File (bytes)", "max effective PSS (bytes)", "MemoryMax (bytes)"],
        [[x["stage"],x["wall"],x["max_rss_kib"],x["max_pss_bytes"],x["max_file_pss_bytes"],
          x["max_effective_pss_bytes"],x["MemoryMax_bytes"]] for x in map(_time_record,_stage_names("final"))]), ""]
    return "\n".join(lines)


def _report(kind):
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);DOCS.mkdir(parents=True,exist_ok=True)
    stage="report_mid" if kind=="mid" else "report_final"
    if kind=="mid":
        body=_mid_report();output=OUT/"report_mid.md";doc=DOCS/"v2.1img_graph_and_map_teacher.md"
    else:
        body=_final_report();output=OUT/"report.md";doc=DOCS/"v2.1img_image_graph.md"
    sources=_input_list(kind)
    config={"kind":kind,"numeric_only":True,"datasets":list(TASKS),"checkpoints":list(CHECKPOINTS)}
    marker=OUT/f"{stage}.done.json"
    import hashlib
    sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if marker.is_file():
        saved=_json(marker)
        expected={str(path):sha(path) for path in sources}
        if saved.get("inputs_sha256")!=expected or saved.get("config")!=config:
            raise RuntimeError(f"completed report input/config differs: {marker}")
        for path in (output,doc):
            if not path.is_file() or saved.get("outputs_sha256",{}).get(str(path))!=sha(path):
                raise RuntimeError(f"completed report output missing or changed: {path}")
        print(json.dumps({"stage":stage,"status":"skipped","document":str(doc)},sort_keys=True),flush=True)
        return
    existing = [path for path in (output, doc) if path.exists()]
    if existing:
        mismatched = [str(path) for path in existing if path.read_text(encoding="utf-8") != body + "\n"]
        missing = [str(path) for path in (output, doc) if not path.is_file()]
        if mismatched or missing:
            raise RuntimeError(
                f"partial report output exists without done marker and does not match generated report: "
                f"existing_mismatch={mismatched}, missing={missing}"
            )
    output.parent.mkdir(parents=True,exist_ok=True);doc.parent.mkdir(parents=True,exist_ok=True)
    for path in (output,doc):
        if path.is_file():
            continue
        temporary=path.with_name(f".{path.name}.{__import__('os').getpid()}.tmp")
        temporary.write_text(body+"\n",encoding="utf-8")
        temporary.replace(path)
    value={"stage":stage,"inputs_sha256":{str(path):sha(path) for path in sources},"config":config,
        "outputs_sha256":{str(output):sha(output),str(doc):sha(doc)},"summary":{"document":str(doc),"bytes":doc.stat().st_size},
        "wall_time_s":time.perf_counter()-started}
    temp=marker.with_suffix(".tmp");temp.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n",encoding="utf-8");temp.replace(marker)
    print(json.dumps({"stage":stage,"document":str(doc),"bytes":doc.stat().st_size},sort_keys=True),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("command",choices=("input-gate","mid","final"));args=parser.parse_args()
    if args.command=="input-gate":
        import v21img_sim
        v21img_sim.input_gate()
    else:_report(args.command)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
