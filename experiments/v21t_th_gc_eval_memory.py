#!/usr/bin/env python3
"""Record available host memory and calculate the v2.1t-th-gc-eval stage cap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


GIB = 1024 ** 3


def snapshot() -> dict:
    values = {}
    with Path("/proc/meminfo").open(encoding="utf-8") as source:
        for line in source:
            name, value = line.split(":", 1)
            if name in {"MemTotal", "MemAvailable"}:
                values[name] = int(value.strip().split()[0]) * 1024
    total = values["MemTotal"]
    available = values["MemAvailable"]
    cap = int(available * 0.80)
    return {
        "timestamp_unix": time.time(),
        "total_bytes": total,
        "available_bytes": available,
        "total_gib": total / GIB,
        "available_gib": available / GIB,
        "memory_max_bytes": cap,
        "memory_max_gib": cap / GIB,
        "rule": "80% of MemAvailable",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--print-cap", action="store_true")
    args = parser.parse_args()
    result = snapshot()
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        with args.record.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, sort_keys=True) + "\n")
    print(result["memory_max_bytes"] if args.print_cap else json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
