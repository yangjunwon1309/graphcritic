#!/usr/bin/env python3
"""One-second process-tree PSS watchdog; also records recursive RSS."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import psutil
import signal
import subprocess
import sys
import time


def _memory(pid: int) -> tuple[int, int]:
    pss = rss = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="ascii") as source:
            for line in source:
                if line.startswith("Pss:"):
                    pss = int(line.split()[1]) * 1024
                elif line.startswith("Rss:"):
                    rss = int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return pss, rss


def _tree_memory(root: psutil.Process) -> tuple[int, int, list[int]]:
    procs = [root]
    try:
        procs.extend(root.children(recursive=True))
    except psutil.Error:
        pass
    pss = rss = 0
    pids = []
    for process in procs:
        try:
            pid = process.pid
            one_pss, one_rss = _memory(pid)
            pss += one_pss
            rss += one_rss
            if one_pss or one_rss:
                pids.append(pid)
        except psutil.Error:
            continue
    return pss, rss, pids


def _atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    threshold = int(args.memory_cap_bytes * 0.8)
    child = subprocess.Popen(command, start_new_session=True)
    process = psutil.Process(child.pid)
    max_pss = max_rss = samples = 0
    threshold_hit = False
    while child.poll() is None:
        pss, rss, pids = _tree_memory(process)
        max_pss, max_rss = max(max_pss, pss), max(max_rss, rss)
        samples += 1
        if pss > threshold:
            threshold_hit = True
            _atomic_write(args.abort_json, {
                "stage": args.stage, "pss_bytes": pss, "pss_gib": pss / (1024 ** 3),
                "max_pss_bytes_seen": max_pss, "rss_bytes_record_only": rss,
                "memory_cap_bytes": args.memory_cap_bytes, "threshold_bytes": threshold,
                "sample_seconds": 1, "sample_count": samples, "process_tree_pids": pids,
                "timestamp_unix": time.time(), "status": "aborted_pss_over_80_percent_of_cap",
                "command": command,
            })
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
    pss, rss, pids = _tree_memory(process)
    max_pss, max_rss = max(max_pss, pss), max(max_rss, rss)
    samples += 1
    code = int(child.returncode if child.returncode is not None else child.wait())
    record = {
        "stage": args.stage, "memory_cap_bytes": args.memory_cap_bytes,
        "threshold_80_percent_bytes": threshold, "sample_interval_seconds": 1,
        "sample_count": samples, "max_process_tree_pss_bytes": max_pss,
        "max_process_tree_rss_bytes_record_only": max_rss,
        "status": "aborted_pss_over_80_percent_of_cap" if threshold_hit else "completed",
        "exit_code": 75 if threshold_hit else code, "command": command,
    }
    _atomic_write(args.metrics_json, record)
    return 75 if threshold_hit else code


if __name__ == "__main__":
    raise SystemExit(main())
