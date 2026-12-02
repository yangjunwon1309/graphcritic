#!/usr/bin/env python3
"""Compute a per-stage Kitchen scope cap as 80% of current MemAvailable."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def snapshot() -> dict:
    values = {}
    with Path("/proc/meminfo").open(encoding="ascii") as source:
        for line in source:
            name, value = line.split(":", 1)
            if name in {"MemTotal", "MemAvailable"}:
                values[name] = int(value.strip().split()[0]) * 1024
    total, available = values["MemTotal"], values["MemAvailable"]
    return {"timestamp_unix": time.time(), "total_bytes": total,
            "available_bytes": available, "memory_max_bytes": int(available * 0.8),
            "rule": "80% of MemAvailable"}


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
