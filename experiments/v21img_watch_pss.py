#!/usr/bin/env python3
"""One-second process-tree memory watchdog for the v2.1img stages."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil


def _rollup(pid: int) -> tuple[int, int, int]:
    pss = rss = pss_file = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("Pss:"):
                    pss = int(line.split()[1]) * 1024
                elif line.startswith("Pss_File:"):
                    pss_file = int(line.split()[1]) * 1024
                elif line.startswith("Rss:"):
                    rss = int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return pss, pss_file, rss


def _tree(root: psutil.Process) -> tuple[int, int, int, list[int]]:
    try:
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        procs = [root]
    pss = pss_file = rss = 0
    pids = []
    for process in procs:
        try:
            p, pf, r = _rollup(process.pid)
            pss += p
            pss_file += pf
            rss += r
            if p or pf or r:
                pids.append(process.pid)
        except psutil.Error:
            continue
    return pss, pss_file, rss, pids


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("--file-map-adjusted", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    cap = int(args.memory_cap_bytes)
    threshold = int(cap * 0.8)
    child = subprocess.Popen(command, start_new_session=True)
    # Include this watcher plus the timed command and its descendants in the PSS tree.
    process = psutil.Process(os.getpid())
    maximum_pss = maximum_file = maximum_effective = maximum_rss = samples = 0
    aborted = False
    while child.poll() is None:
        pss, pss_file, rss, pids = _tree(process)
        effective = max(0, pss - pss_file) if args.file_map_adjusted else pss
        maximum_pss = max(maximum_pss, pss)
        maximum_file = max(maximum_file, pss_file)
        maximum_effective = max(maximum_effective, effective)
        maximum_rss = max(maximum_rss, rss)
        samples += 1
        if effective > threshold:
            aborted = True
            _write(args.abort_json, {"stage": args.stage, "pss_bytes": pss,
                "pss_file_bytes": pss_file, "effective_pss_bytes": effective,
                "memory_cap_bytes": cap, "threshold_bytes": threshold,
                "file_map_adjusted": args.file_map_adjusted, "pids": pids,
                "timestamp_unix": time.time(), "status": "aborted_pss_over_threshold",
                "command": command})
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            break
        time.sleep(1.0)
    pss, pss_file, rss, _ = _tree(process)
    effective = max(0, pss - pss_file) if args.file_map_adjusted else pss
    maximum_pss = max(maximum_pss, pss)
    maximum_file = max(maximum_file, pss_file)
    maximum_effective = max(maximum_effective, effective)
    maximum_rss = max(maximum_rss, rss)
    samples += 1
    code = int(child.returncode if child.returncode is not None else child.wait())
    _write(args.metrics_json, {"stage": args.stage, "memory_cap_bytes": cap,
        "threshold_80_percent_bytes": threshold, "sample_interval_seconds": 1,
        "sample_count": samples, "file_map_adjusted": args.file_map_adjusted,
        "maximum_process_tree_pss_bytes": maximum_pss,
        "maximum_process_tree_pss_file_bytes": maximum_file,
        "maximum_process_tree_effective_pss_bytes": maximum_effective,
        "maximum_process_tree_rss_bytes_record_only": maximum_rss,
        "status": "aborted_pss_over_threshold" if aborted else "completed",
        "exit_code": 75 if aborted else code, "command": command})
    return 75 if aborted else code


if __name__ == "__main__":
    raise SystemExit(main())
