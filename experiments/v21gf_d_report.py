"""Numerical report for the v2.1gf-d planner diagnostics."""
from v21gf_d_planner import BLOCKS, OUT, REPORTS, STATES, VARIANTS
import v21gf_data as gf


def row(*cells):
    return "| " + " | ".join("—" if c is None else f"{c:.9g}" if isinstance(c, float) else str(c)
                            for c in cells) + " |"


def result(stage):
    return gf.read_json(OUT / "logs" / f"{stage}.result.json")


def report():
    gate, path = result("gate"), result("path")
    lines = ["# Graph Critic v2.1gf-d", "", "## 1. 동기화와 입력", "",
             f"- 동기화 시 `origin/v2.1oc` `{gate['origin']}`",
             f"- 실행 HEAD `{gate['head']}`",
             f"- v2.1gf 구현 조상 `{gate['ancestor']}`"]
    lines += [f"- `{entry.strip()}`" for entry in gate["submodules"]]
    lines += ["", "| 입력 | SHA-256 |", "|---|---|"]
    lines += [row(f"`{name}`", f"`{digest}`") for name, digest in gate["hashes"].items()]
    lines += [row("critic 300k tree", f"`{gate['critic_tree_sha256']}`"),
              "", "## 2. reset_to 경로 확인", "",
              "| 차원 | 성분 | demo_50 최대 절대 차이 | demo_51 | demo_52 |", "|---:|---|---:|---:|---:|"]
    demos = tuple(path["per_demo"])
    names = [f"{group}.{coordinate}" for group, coords in zip(STATES, BLOCKS) for coordinate in coords]
    for index, name in enumerate(names):
        errors = [path["per_demo"][demo]["maxima"][index] for demo in demos]
        if max(errors) > 1e-3:
            lines.append(row(index, name, *errors))
    lines += ["", "| 데모 | 최대 차이 frame (0 기준) | 성분 | env | 데이터 | 최대 절대 차이 |",
              "|---|---:|---|---:|---:|---:|"]
    for demo, values in path["per_demo"].items():
        idx = values["argmax_dimension"]
        lines.append(row(demo, values["argmax_frame"], names[idx], *values["values"], values["maxima"][idx]))
    lines += ["", "| 쿼터니언 (xyzw) | demo_50 부호 무관 최대 L2 | demo_51 | demo_52 | w < 0 행 | 전체 행 | 비율 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for label, count in path["w_negative"].items():
        maxim = [path["per_demo"][demo]["quat_sign_invariant_l2"][label] for demo in demos]
        lines.append(row(label, *maxim, count, path["rows"], count/path["rows"]))
    lines += ["", "## 3. 이웃 공간 상수", "",
              f"- 23차원 κ = {path['kappa23']:.15g}", f"- 23차원 τₛ = {path['tau23']:.15g}",
              f"- 23차원 거리 0 쌍 {path['zero_distance_pairs']}",
              "", "## 4. 평가", "",
              "- D0–D7의 최근접 16개는 동일 demo의 j+5가 존재하는 행에서 찾았다.",
              "- 기존 A는 최근접 16개를 먼저 찾고 동일 demo의 j+5 조건을 적용했다.",
              "", "| 변형 | 요소 | 성공/50 | 성공률 | 성공 길이 p50 | 빈 E 비율 | E 크기 p50 | 그래프 복귀 비율 | actor fallback 비율 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|",
              row("A 100k", "참조", 33, .66, 143, .224, None, None, .224),
              row("A′ v2.1gf", "참조", 24, .48, 216, .270, 16, .270, None)]
    for variant, switches in VARIANTS.items():
        stats = result(variant)
        lines.append(row(variant, " + ".join(switches) or "—", stats["successes"],
                         stats["successes"]/stats["episodes"], stats["success_length_p50"],
                         stats["empty"]/stats["decisions"], stats["eligible_p50"],
                         stats["modes"]["recovery"]/stats["decisions"],
                         stats["modes"]["fallback"]/stats["decisions"]))
    lines += ["", "## 5. 실행 자원", "",
              "| 단계 | MemoryMax (B) | W | 초 | 에피소드/s | 최대 PSS (B) | 최대 RSS (B) | 종료 코드 | GPU |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for stage in ("gate", "path", *VARIANTS):
        r = gf.read_json(OUT / "logs" / f"{stage}.resources.json")
        lines.append(row(stage, r["memory_max_bytes"], r["workers"], r["wall_seconds"], r["episodes_per_second"],
                         r["pss_bytes"], r["rss_bytes"], r["exit_code"], int(r["gpu"])))
    gpu_header = next(line.strip("| ") for line in (OUT / "logs/D0.nvidia-smi.txt").read_text().splitlines()
                      if "NVIDIA-SMI" in line)
    lines += ["", f"- {gpu_header}", "- " + " ".join(f"`logs/{s}.nvidia-smi.txt`" for s in VARIANTS),
              "", "## 6. 산출물과 커밋", "", f"- `{OUT.relative_to(gf.ROOT)}/`",
              "- 보고서 커밋 직전 `origin/quasi_develop..HEAD`"]
    lines += [f"- `{item}`" for item in gf.git("log", "--oneline", "origin/quasi_develop..HEAD").splitlines()]
    lines += ["", "## push 명령", "", "- QC — 변경 없음", "- FQL — 변경 없음", "- DQC — 변경 없음",
              "", "```bash",
              "cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push -u origin v2.1oc",
              "```", ""]
    (REPORTS / "v2.1gf_d_planner_diag.md").write_text("\n".join(lines))
