#!/usr/bin/env python3
"""Compute per-stage MemoryMax as 80 percent of current MemAvailable."""
import argparse
import json
from pathlib import Path
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path)
    parser.add_argument("--print-cap", action="store_true")
    args = parser.parse_args()
    values = {}
    with Path("/proc/meminfo").open(encoding="utf-8") as stream:
        for line in stream:
            key, raw = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(raw.strip().split()[0]) * 1024
    cap = int(values["MemAvailable"] * 0.80)
    record = {
        "timestamp_unix": time.time(),
        "total_bytes": values["MemTotal"],
        "available_bytes": values["MemAvailable"],
        "memory_max_bytes": cap,
        "rule": "80% of MemAvailable",
    }
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        with args.record.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    print(cap if args.print_cap else json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
