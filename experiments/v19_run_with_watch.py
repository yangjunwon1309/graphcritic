#!/usr/bin/env python3
"""Run one v1.9 subprocess with a 1-second recursive RSS watchdog."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    parser.add_argument("--rss-json", type=Path,
                        help="write the maximum recursive subprocess-tree RSS on completion")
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
    max_rss = 0
    max_rss_timestamp = None
    while child.poll() is None:
        try:
            tree = [process, *process.children(recursive=True)]
            rss = sum(int(proc.memory_info().rss) for proc in tree if proc.is_running())
        except psutil.Error:
            rss = 0
        if rss > max_rss:
            max_rss = rss
            max_rss_timestamp = time.time()
        if rss > threshold:
            record = {
                "stage": args.stage,
                "rss_bytes": int(rss),
                "rss_gib": float(rss / (1024 ** 3)),
                "max_rss_bytes_seen": int(max_rss),
                "memory_cap_bytes": int(args.memory_cap_bytes),
                "threshold_bytes": threshold,
                "state_count": None,
                "queue_size": None,
                "timestamp_unix": time.time(),
                "status": "aborted_rss_over_80_percent_of_cap",
                "command": command,
            }
            args.abort_json.parent.mkdir(parents=True, exist_ok=True)
            temp = args.abort_json.with_suffix(args.abort_json.suffix + ".tmp")
            temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            temp.replace(args.abort_json)
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            return 75
        time.sleep(1.0)
    if args.rss_json is not None:
        record = {
            "stage": args.stage,
            "maximum_scope_rss_bytes": int(max_rss),
            "maximum_scope_rss_gib": float(max_rss / (1024 ** 3)),
            "memory_cap_bytes": int(args.memory_cap_bytes),
            "abort_threshold_bytes": threshold,
            "maximum_sample_timestamp_unix": max_rss_timestamp,
            "status": "completed",
            "exit_code": int(child.returncode),
        }
        args.rss_json.parent.mkdir(parents=True, exist_ok=True)
        temp = args.rss_json.with_suffix(args.rss_json.suffix + ".tmp")
        temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        temp.replace(args.rss_json)
    return int(child.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
