#!/usr/bin/env python3
"""Run one scoped stage and sample recursive process-tree PSS/RSS each second."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--memory-cap-bytes", required=True, type=int)
    parser.add_argument("--resource-json", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    threshold = int(args.memory_cap_bytes * 0.80)
    started = time.monotonic()
    child = subprocess.Popen(command, start_new_session=True)
    root = psutil.Process(child.pid)
    max_pss = max_rss = 0
    abort_pss = None
    aborted = False
    while child.poll() is None:
        try:
            processes = [root, *root.children(recursive=True)]
            live = [process for process in processes if process.is_running()]
            pss = sum(int(process.memory_full_info().pss) for process in live)
            rss = sum(int(process.memory_info().rss) for process in live)
        except psutil.Error:
            pss = rss = 0
        max_pss, max_rss = max(max_pss, pss), max(max_rss, rss)
        if pss > threshold:
            aborted = True
            abort_pss = pss
            record = {
                "stage": args.stage,
                "status": "aborted_pss_over_80_percent_of_cap",
                "current_pss_bytes": pss,
                "max_pss_bytes": max_pss,
                "max_rss_bytes": max_rss,
                "memory_max_bytes": args.memory_cap_bytes,
                "threshold_bytes": threshold,
                "timestamp_unix": time.time(),
            }
            args.resource_json.parent.mkdir(parents=True, exist_ok=True)
            args.resource_json.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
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
    code = int(child.wait())
    if aborted:
        code = 75
    record = {
        "stage": args.stage,
        "status": "aborted" if aborted else "completed",
        "memory_max_bytes": args.memory_cap_bytes,
        "threshold_bytes": threshold,
        "max_process_tree_pss_bytes": max_pss,
        "max_process_tree_rss_bytes": max_rss,
        "abort_pss_bytes": abort_pss,
        "wall_seconds": time.monotonic() - started,
        "exit_code": code,
        "sample_interval_seconds": 1,
    }
    args.resource_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.resource_json.with_suffix(args.resource_json.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.resource_json)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
