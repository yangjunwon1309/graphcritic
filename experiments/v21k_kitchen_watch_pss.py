#!/usr/bin/env python3
"""One-second process-tree PSS watcher; records RSS and stops above 80% cap."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import psutil
import signal
import subprocess
import time


def _tree_memory(root: psutil.Process) -> tuple[int, int, list[int]]:
    processes = [root]
    try:
        processes.extend(root.children(recursive=True))
    except psutil.Error:
        pass
    pss = rss = 0
    pids = []
    for process in processes:
        try:
            memory = process.memory_full_info()
            pss += int(memory.pss)
            rss += int(memory.rss)
            pids.append(process.pid)
        except psutil.Error:
            continue
    return pss, rss, pids


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--memory-cap-bytes", required=True, type=int)
    parser.add_argument("--abort-json", required=True, type=Path)
    parser.add_argument("--metrics-json", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("command required after --")
    threshold = int(args.memory_cap_bytes * 0.8)
    child = subprocess.Popen(command, start_new_session=True)
    root = psutil.Process(os.getpid())
    max_pss = max_rss = samples = 0
    aborted = False
    while child.poll() is None:
        pss, rss, _ = _tree_memory(root)
        max_pss, max_rss = max(max_pss, pss), max(max_rss, rss)
        samples += 1
        if pss > threshold:
            aborted = True
            _write(args.abort_json, {
                "stage": args.stage, "status": "aborted_pss_over_80_percent_of_cap",
                "pss_bytes": pss, "rss_bytes_record_only": rss,
                "memory_cap_bytes": args.memory_cap_bytes, "threshold_bytes": threshold,
                "sample_interval_seconds": 1, "sample_count": samples,
                "process_tree_pids": _tree_memory(root)[2], "command": command,
                "timestamp_unix": time.time(),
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
    pss, rss, _ = _tree_memory(root)
    max_pss, max_rss = max(max_pss, pss), max(max_rss, rss)
    samples += 1
    code = int(child.returncode if child.returncode is not None else child.wait())
    result = {"stage": args.stage, "memory_cap_bytes": args.memory_cap_bytes,
              "threshold_80_percent_bytes": threshold, "sample_interval_seconds": 1,
              "sample_count": samples, "max_process_tree_pss_bytes": max_pss,
              "max_process_tree_rss_bytes_record_only": max_rss,
              "status": "aborted_pss_over_80_percent_of_cap" if aborted else "completed",
              "exit_code": 75 if aborted else code, "command": command}
    _write(args.metrics_json, result)
    return 75 if aborted else code


if __name__ == "__main__":
    raise SystemExit(main())
