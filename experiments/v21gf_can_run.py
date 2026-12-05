#!/usr/bin/env python3
"""v2.1gf-can dataset/stage entry point."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]

from v21gf_can_probe import input_gate, coordinate_probe


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: v21gf_can_run.py {wo20|wb20} {stage}")
    dataset, stage = sys.argv[1:]
    if dataset not in ("wo20", "wb20"):
        raise SystemExit("dataset must be wo20 or wb20")
    if stage == "input_gate":
        input_gate()
    elif stage == "coordinate_probe":
        import json
        print(json.dumps(coordinate_probe(), indent=2), flush=True)
    else:
        raise SystemExit(f"stage not implemented yet: {stage}")


if __name__ == "__main__":
    main()
