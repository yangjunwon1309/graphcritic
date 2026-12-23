#!/usr/bin/env python3
"""Resume-safe helpers for training policies from the fixed v2.1img-g2 graph."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/v21img"
FINAL = OUT / "graph_g2/final"
EMB_DEFAULT = Path("/home/yjw/BOOST/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python")
LEARN = ROOT / "experiments/v21img_learn.py"
sys.path.insert(0, str(ROOT / "experiments"))


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def labels_check(task: str) -> dict:
    import numpy as np
    graph_root = FINAL / task
    label_dir = graph_root / "labels"
    weights = np.load(label_dir / "weights.npy", mmap_mode="r", allow_pickle=False)
    goals = np.load(graph_root / "goals/goals.npy", mmap_mode="r", allow_pickle=False)
    map_slot = np.load(label_dir / "map_slot.npy", mmap_mode="r", allow_pickle=False)
    candidate_ids = np.load(label_dir / "candidate_ids.npy", mmap_mode="r", allow_pickle=False)
    candidate_count = np.load(label_dir / "candidate_count.npy", mmap_mode="r", allow_pickle=False)
    with np.load(graph_root / "graph/nodes.npz", allow_pickle=False) as data:
        node_trial = np.asarray(data["trial"], dtype=np.int64)
    offsets = np.asarray(np.load(
        ROOT / ("outputs/robomimic/square_mh/v21gf_o/graph/offsets.npy" if task == "sqwo"
                else "outputs/robomimic/square_mh/v21gf_wb/graph/offsets.npy"),
        mmap_mode="r", allow_pickle=False), dtype=np.int64)
    n = len(weights)
    row_trial = np.searchsorted(offsets[1:], np.arange(n, dtype=np.int64), side="right")
    sums = np.asarray(weights.sum(axis=1), dtype=np.float64)
    if weights.shape != (n, 65) or goals.shape != (n, 65, 8) or map_slot.shape != (n,):
        raise RuntimeError(f"{task} label/goal shape mismatch: {weights.shape}/{goals.shape}/{map_slot.shape}")
    if not (np.isfinite(weights).all() and np.isfinite(goals).all()):
        raise RuntimeError(f"{task} labels or goals contain non-finite values")
    max_sum_error = float(np.max(np.abs(sums - 1.0)))
    if max_sum_error > 1e-6:
        raise RuntimeError(f"{task} row weight sum error {max_sum_error}")
    if np.any(np.asarray(weights[~map_slot.astype(bool), 64]) != 0):
        raise RuntimeError(f"{task} non-MAP rows have weight in slot 65")
    other_mass = np.zeros(n, dtype=np.float64)
    for row in range(n):
        count = int(candidate_count[row])
        ids = np.asarray(candidate_ids[row, :count], dtype=np.int64)
        if count < 1 or np.any(ids < 0) or np.any(ids >= len(node_trial)):
            raise RuntimeError(f"{task} invalid candidate ids at row {row}")
        other = node_trial[ids] != row_trial[row]
        other_mass[row] = np.asarray(weights[row, :count], dtype=np.float64)[other].sum()
    expected_rows = 48765 if task == "sqwo" else 44676
    expected_map = 0.3204 if task == "sqwo" else 0.3305
    expected_other = 0.4424 if task == "sqwo" else 0.4522
    result = {"task": task, "row_count": n, "weight_shape": list(weights.shape),
        "goal_shape": list(goals.shape), "map_slot_fraction": float(map_slot.mean()),
        "other_trial_weight_mass_mean_excluding_map_slot": float(other_mass.mean()),
        "weight_sum_max_abs_error": max_sum_error, "all_goals_finite": True,
        "non_map_slot65_nonzero_count": 0,
        "passed": n == expected_rows and abs(float(map_slot.mean()) - expected_map) < 5e-5
            and abs(float(other_mass.mean()) - expected_other) < 5e-5}
    if not result["passed"]:
        raise RuntimeError(f"{task} labels differ from expected final graph values: {result}")
    _write_json(graph_root / "label_check.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def _token_paths(task: str):
    import v21img_sim as sim
    root = OUT / task
    outputs = [root / "tokens.npy", root / "tokens_summary.json"]
    inputs = sim._input_paths(task) + [root / f"{name}.npy" for name in
        ("pooled_agent", "pooled_wrist", "proprio", "hand_p", "hand_R", "grip_q")]
    config = {"shape": [len(sim._load_source(task)[0]), 196, 768], "dtype": "float16",
        "input": "agentview render, frozen Theia-base forward_feature", "batch": 64,
        "verification_rows": 16, "verification_metric": "per-row L2 relative error",
        "verification_limit": 0.05, "g1_commit": "391ececf7d68724519dd80883a307f0fee21f419"}
    return sim, root, inputs, config, outputs


def tokens(task: str, emb: Path, learn: Path = LEARN, *, verify: bool = True) -> dict:
    import numpy as np
    sim, root, inputs, config, outputs = _token_paths(task)
    if not verify:
        config = dict(config, verification_rows=0, verification_metric="not run", verification_limit=None)
    cached = sim._marker(root, "tokens", inputs, config, outputs)
    if cached is not None:
        return cached["summary"]
    n = int(config["shape"][0])
    expected_bytes = 128 + n * 196 * 768 * 2
    candidates = [root / "tokens.npy", *sorted(root.glob(".tokens.*.npy.tmp"))]
    candidate = None
    for path in candidates:
        if not path.is_file():
            continue
        try:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.shape != (n, 196, 768) or arr.dtype != np.float16 or path.stat().st_size != expected_bytes:
                continue
            zero_rows = 0
            for lo in range(0, n, 512):
                chunk = np.asarray(arr[lo:lo + 512])
                zero_rows += int(np.count_nonzero(np.max(np.abs(chunk), axis=(1, 2)) == 0))
            if zero_rows == 0:
                candidate = path
                break
        except (OSError, ValueError):
            continue
    if candidate is None:
        # The sim helper creates a uniquely named temporary cache and uses the 16-row relative check.
        return sim.tokens(task, emb, learn, verify=verify)

    if not verify:
        # New sqwb cache: the user explicitly requested no post-render recomputation.
        return sim.tokens(task, emb, learn, verify=False)

    check_rows = np.linspace(0, n - 1, 16, dtype=np.int64)
    records = list(sim._rendered_rows(task, check_rows, include_wrist=False))
    if [int(row) for row, *_ in records] != check_rows.tolist():
        raise RuntimeError(f"{task} token verification render order mismatch")
    images = np.stack([record[1][0] for record in records]).astype(np.uint8, copy=False)
    rpc = sim._rpc_start(task, "tokens", emb, learn)
    try:
        _, values = rpc.request(images)
        recomputed = np.asarray(values[0], dtype=np.float32)
        saved = np.asarray(np.load(candidate, mmap_mode="r", allow_pickle=False)[check_rows], dtype=np.float32)
        relative = np.linalg.norm(recomputed - saved, axis=(1, 2)) / np.maximum(
            np.linalg.norm(saved, axis=(1, 2)), 1e-12)
    finally:
        rpc.close()
    max_relative = float(relative.max())
    if not np.all(relative <= 0.05):
        print(json.dumps({"task": task, "candidate": str(candidate), "relative_errors": relative.tolist(),
                          "passed": False}, sort_keys=True), flush=True)
        return sim.tokens(task, emb, learn)
    out = root / "tokens.npy"
    if candidate != out:
        if out.exists():
            raise RuntimeError(f"refusing to replace existing token cache after validation: {out}")
        os.replace(candidate, out)
    summary = {"task": task, "shape": [n, 196, 768], "dtype": "float16", "bytes": out.stat().st_size,
        "source": str(candidate), "reused_partial_token_temp": candidate != out,
        "verification_rows": check_rows.tolist(), "verification_relative_errors": relative.tolist(),
        "verification_max_relative": max_relative, "verification_limit": 0.05,
        "zero_rows": 0, "wall_time_s": None}
    _write_json(root / "tokens_summary.json", summary)
    sim._finish(root, "tokens", inputs, config, outputs, summary, time.perf_counter())
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def reuse_sqwo_temp(emb: Path, learn: Path = LEARN) -> dict:
    """Verify the specified existing cache, then rename it into the training path."""
    import numpy as np
    import v21img_sim as sim
    task = "sqwo"
    _, root, inputs, config, outputs = _token_paths(task)
    candidate = root / ".tokens.31296.npy.tmp"
    target = root / "tokens.npy"
    summary_path = root / "tokens_summary.json"
    if not candidate.is_file():
        if target.is_file() and summary_path.is_file():
            summary = _json(summary_path)
            if summary.get("cache_source") == "specified_temp_renamed":
                print(json.dumps({"task": task, "status": "already_reused", "summary": summary},
                                 sort_keys=True), flush=True)
                return summary
        raise FileNotFoundError(candidate)
    n = int(sim._load_source(task)[0].shape[0])
    expected_bytes = 128 + n * 196 * 768 * 2
    arr = np.load(candidate, mmap_mode="r", allow_pickle=False)
    if arr.shape != (n, 196, 768) or arr.dtype != np.float16 or candidate.stat().st_size != expected_bytes:
        raise RuntimeError(f"specified sqwo token cache has invalid shape/dtype/size: {arr.shape}/{arr.dtype}/{candidate.stat().st_size}")
    last_row_all_zero = bool(np.all(arr[-1] == 0))
    if last_row_all_zero:
        del arr
        print(json.dumps({"task": task, "candidate": str(candidate), "last_row_all_zero": True,
                          "action": "regenerate"}, sort_keys=True), flush=True)
        return sim.tokens(task, emb, learn, verify=True)

    check_rows = np.linspace(0, n - 1, 16, dtype=np.int64)
    records = list(sim._rendered_rows(task, check_rows, include_wrist=False))
    if [int(row) for row, *_ in records] != check_rows.tolist():
        raise RuntimeError("sqwo token verification render order mismatch")
    images = np.stack([record[1][0] for record in records]).astype(np.uint8, copy=False)
    rpc = sim._rpc_start(task, "tokens", emb, learn)
    try:
        _, values = rpc.request(images)
        recomputed = np.asarray(values[0], dtype=np.float32)
    finally:
        rpc.close()
    saved = np.asarray(arr[check_rows], dtype=np.float32)
    relative = np.linalg.norm(recomputed - saved, axis=(1, 2)) / np.maximum(
        np.linalg.norm(saved, axis=(1, 2)), 1e-12)
    del arr
    max_relative = float(relative.max())
    # The cache is kept unless its final row is entirely zero, per the user's instruction.
    started = time.perf_counter()
    os.replace(candidate, target)
    summary = {"task": task, "shape": [n, 196, 768], "dtype": "float16", "bytes": target.stat().st_size,
        "cache_source": "specified_temp_renamed", "source": str(candidate),
        "last_row_all_zero": False, "verification_rows": check_rows.tolist(),
        "verification_relative_errors": relative.tolist(), "verification_max_relative": max_relative,
        "verification_limit": 0.05, "verification_performed": True,
        "verification_passed": bool(np.all(relative <= 0.05)), "wall_time_s": time.perf_counter() - started}
    _write_json(summary_path, summary)
    sim._finish(root, "tokens", inputs, config, outputs, summary, started)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def smoke_summary() -> dict:
    root = FINAL / "sqwo/policy/_smoke"
    result = {"task": "sqwo", "train": {}, "evaluation": {}, "passed": True}
    for policy in ("final", "bc"):
        train_path = root / policy / "summary.json"
        eval_path = root / policy / "eval/200/summary.json"
        if not train_path.is_file() or not eval_path.is_file():
            raise RuntimeError(f"missing smoke output for {policy}")
        trained = _json(train_path)
        evaluated = _json(eval_path)
        check = evaluated.get("condition_check")
        if not check or not check.get("passed") or check.get("condition_max_abs_delta", 1.0) > 0.05:
            raise RuntimeError(f"{policy} smoke input consistency failed: {check}")
        if int(evaluated.get("episodes", 0)) != 1:
            raise RuntimeError(f"{policy} smoke expected one episode: {evaluated}")
        result["train"][policy] = {"steps": trained["steps"], "mse_first": trained["loss_and_timing"][0]["mse"],
            "step_seconds": trained["loss_and_timing"][0]["step_seconds"],
            "gpu_peak_allocated_bytes": trained["gpu_peak_allocated_bytes"]}
        result["evaluation"][policy] = {"episodes": evaluated["episodes"], "condition_check": check,
            "success": evaluated["successes"], "wall_time_s": evaluated["wall_time_s"]}
    result_path = FINAL / "sqwo/policy/smoke_summary.json"
    _write_json(result_path, result)
    shutil.rmtree(root)
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    check = subs.add_parser("labels-check")
    check.add_argument("task", choices=("sqwo", "sqwb"))
    token = subs.add_parser("tokens")
    token.add_argument("task", choices=("sqwo", "sqwb"))
    token.add_argument("--emb", type=Path, default=EMB_DEFAULT)
    token.add_argument("--learn", type=Path, default=LEARN)
    token.add_argument("--no-verify", action="store_true")
    reuse = subs.add_parser("reuse-sqwo-temp")
    reuse.add_argument("--emb", type=Path, default=EMB_DEFAULT)
    reuse.add_argument("--learn", type=Path, default=LEARN)
    subs.add_parser("smoke-summary")
    args = parser.parse_args()
    if args.command == "labels-check":
        labels_check(args.task)
    elif args.command == "tokens":
        tokens(args.task, args.emb, args.learn, verify=not args.no_verify)
    elif args.command == "reuse-sqwo-temp":
        reuse_sqwo_temp(args.emb, args.learn)
    elif args.command == "smoke-summary":
        smoke_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
