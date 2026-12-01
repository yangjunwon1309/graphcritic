#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
OUT=$ROOT/outputs/robomimic/square_mh/v2.1.1b
PY=$ROOT/.pixi/envs/bench/bin/python
QC=$ROOT/third_party/qc
FQL=$ROOT/third_party/fql
DQC=$ROOT/third_party/dqc

if [[ $# -lt 4 ]]; then
  echo "usage: $0 STAGE cpu|gpu -- COMMAND [ARGS...]" >&2
  exit 2
fi
STAGE=$1
DEVICE=$2
shift 2
[[ ${1:-} == -- ]] || { echo "expected -- before command" >&2; exit 2; }
shift
[[ $DEVICE == cpu || $DEVICE == gpu ]] || { echo "device must be cpu or gpu" >&2; exit 2; }

if [[ $STAGE == *_rev7 ]]; then
  STAGE_OUT=$OUT/rev7
else
  STAGE_OUT=$OUT
fi

for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.1.1b stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done

mkdir -p "$STAGE_OUT/logs"
for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do git -C "$REPO" status -sb; done \
  > "$STAGE_OUT/logs/${STAGE}.clean-start.txt"

GPU_LOG=$STAGE_OUT/logs/${STAGE}.gpu-processes.csv
if [[ $DEVICE == gpu ]]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$GPU_LOG"
  if [[ $(wc -l < "$GPU_LOG") -gt 1 ]]; then
    echo "GPU process list is not empty before $STAGE:" >&2
    cat "$GPU_LOG" >&2
    exit 4
  fi
else
  printf 'not_a_gpu_stage\n' > "$GPU_LOG"
fi

CAP=$("$PY" "$ROOT/experiments/v20_memory.py" \
  --record "$STAGE_OUT/logs/memory_caps.jsonl" --print-cap)
ABORT=$STAGE_OUT/logs/${STAGE}.memory-abort.json
RSS_JSON=$STAGE_OUT/logs/${STAGE}.scope-rss.json
TIME_LOG=$STAGE_OUT/logs/${STAGE}.time.log
EXIT_LOG=$STAGE_OUT/logs/${STAGE}.exit-code
RESOURCE_LOG=$STAGE_OUT/logs/${STAGE}.resources.json
if [[ $DEVICE == gpu ]]; then
  JAX_PLATFORM=cuda
else
  JAX_PLATFORM=cpu
fi
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env \
    V20_MEMORY_CAP_BYTES="$CAP" V20_ABORT_JSON="$ABORT" \
    MUJOCO_GL=egl JAX_PLATFORMS="$JAX_PLATFORM" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH="$ROOT:$QC:$DQC:$FQL" GRAPHCRITIC_ROOT="$ROOT" \
    "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
      --stage "v211b-$STAGE" --memory-cap-bytes "$CAP" --abort-json "$ABORT" \
      --rss-json "$RSS_JSON" -- "$@" \
  > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$EXIT_LOG"
"$PY" - "$CAP" "$STATUS" "$TIME_LOG" "$RESOURCE_LOG" "$STAGE" <<'PY'
import json
import re
import sys
from pathlib import Path

cap, status, log_path, output_path, stage = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
text = log_path.read_text(errors="replace")
rss_match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
wall_match = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([^\n]+)", text)
scope_path = output_path.with_name(output_path.name.replace(".resources.json", ".scope-rss.json"))
scope = json.loads(scope_path.read_text()) if scope_path.is_file() else {}
abort_path = output_path.with_name(output_path.name.replace(".resources.json", ".memory-abort.json"))
if not scope and abort_path.is_file():
    abort = json.loads(abort_path.read_text())
    scope = {"maximum_scope_rss_bytes": abort.get("max_rss_bytes_seen"),
             "maximum_scope_rss_gib": abort.get("max_rss_bytes_seen", 0) / (1024 ** 3)}
record = {
    "memory_max_bytes": cap,
    "memory_max_gib": cap / (1024 ** 3),
    "wall_time": wall_match.group(1).strip() if wall_match else None,
    "maximum_rss_kib": int(rss_match.group(1)) if rss_match else None,
    "maximum_rss_bytes": int(rss_match.group(1)) * 1024 if rss_match else None,
    "maximum_scope_rss_bytes": scope.get("maximum_scope_rss_bytes"),
    "maximum_scope_rss_gib": scope.get("maximum_scope_rss_gib"),
    "exit_code": status,
    "watchdog_abort_json": str(abort_path),
}
output_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
if stage == "p0_rev7":
    p0_path = output_path.parent.parent / "gates/p0_rev7.json"
    if p0_path.is_file():
        p0 = json.loads(p0_path.read_text())
        scope_rss = record.get("maximum_scope_rss_bytes")
        p0["scope_rss_bytes"] = scope_rss
        p0["scope_within_70_percent"] = (scope_rss is not None and scope_rss <= 0.70 * cap)
        p0["scope_limit_bytes"] = int(0.70 * cap)
        before = int(p0["workers"])
        if scope_rss is not None and scope_rss > 0.70 * cap:
            worker_rss = max(int(p0["single_worker_max_rss_bytes"]), 1)
            parent_rss = int(p0["parent_rss_bytes_after_probe"])
            safe_workers = max(1, int((0.70 * cap - parent_rss) // worker_rss))
            p0["workers"] = min(before, safe_workers)
        p0["workers_before_scope_check"] = before
        p0["scope_reduced_workers"] = int(p0["workers"]) < before
        p0["projected_scope_after_scope_check_bytes"] = int(
            p0["parent_rss_bytes_after_probe"]
            + p0["workers"] * p0["single_worker_max_rss_bytes"])
        p0_path.write_text(json.dumps(p0, indent=2, sort_keys=True) + "\n")
PY
exit "$STATUS"
