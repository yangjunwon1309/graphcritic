#!/usr/bin/env python3
"""v2.1d AdaLN-Zero 512 actor gates; DQC implementation remains unchanged."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import v21c_actor_bc as v21c


WIDTHS = (512, 512, 512, 512)
EXPECTED_PARAMS = 3_966_064
EXPECTED_A2 = {
    "can": {"rows": 33_802, "padded_steps": 14_400},
    "square": {"rows": 48_015, "padded_steps": 18_000},
}


def _config_512(actor_type: str):
    config = _BASE_CONFIG(actor_type)
    config.actor_hidden_dims = WIDTHS
    return config


_BASE_CONFIG = v21c._config
v21c._config = _config_512


def run_gates(out: Path) -> dict:
    result = {"actor_hidden_dims": list(WIDTHS), "expected_parameter_count": EXPECTED_PARAMS,
              "tasks": {}, "passed": False}
    for task in ("can", "square"):
        task_result = v21c._gate_task(task, out)
        count = int(task_result["parameter_counts"]["v21c_adaln_zero"])
        task_result["W1"] = {"parameter_count": count, "expected": EXPECTED_PARAMS,
                             "passed": count == EXPECTED_PARAMS}
        a2 = task_result["A2"]
        expected = EXPECTED_A2[task]
        a2["expected_first_five_valid_training_rows"] = expected["rows"]
        a2["expected_padded_steps"] = expected["padded_steps"]
        a2["passed"] = bool(
            a2["passed"]
            and a2["first_five_valid_policy_rows"] == expected["rows"]
            and a2["padded_steps"] == expected["padded_steps"]
        )
        result["tasks"][task] = task_result
        task_gates = ["G0", "W1", "A1", "A2", "A3", "A4", "A5", "A6"]
        task_result["passed"] = all(bool(task_result[g]["passed"]) for g in task_gates)
    result["passed"] = all(item["passed"] for item in result["tasks"].values())
    out.mkdir(parents=True, exist_ok=True)
    (out / "gates.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/robomimic/v21d")
    args = parser.parse_args()
    result = run_gates(args.output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0 if result["passed"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
