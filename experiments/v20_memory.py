#!/usr/bin/env python3
"""Record host memory and calculate the per-stage v2.0 MemoryMax."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


GIB = 1024 ** 3
CAP_GIB = 12


def snapshot() -> dict:
    values = {}
    with Path("/proc/meminfo").open(encoding="utf-8") as source:
        for line in source:
            name, value = line.split(":", 1)
            if name in {"MemTotal", "MemAvailable"}:
                values[name] = int(value.strip().split()[0]) * 1024
    total = values["MemTotal"]
    available = values["MemAvailable"]
    cap = min(int(available * 0.40), CAP_GIB * GIB)
    return {
        "timestamp_unix": time.time(),
        "total_bytes": total,
        "available_bytes": available,
        "total_gib": total / GIB,
        "available_gib": available / GIB,
        "memory_max_bytes": cap,
        "memory_max_gib": cap / GIB,
        "rule": "min(40% of MemAvailable, 12 GiB)",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="append the snapshot to this JSONL file")
    parser.add_argument("--print-cap", action="store_true", help="print only MemoryMax bytes")
    args = parser.parse_args()
    record = snapshot()
    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        with args.record.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    if args.print_cap:
        print(record["memory_max_bytes"])
    else:
        print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
