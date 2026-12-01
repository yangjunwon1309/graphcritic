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

for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.1.1b stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done

mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do git -C "$REPO" status -sb; done \
  > "$OUT/logs/${STAGE}.clean-start.txt"

GPU_LOG=$OUT/logs/${STAGE}.gpu-processes.csv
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
  --record "$OUT/logs/memory_caps.jsonl" --print-cap)
ABORT=$OUT/logs/${STAGE}.memory-abort.json
TIME_LOG=$OUT/logs/${STAGE}.time.log
EXIT_LOG=$OUT/logs/${STAGE}.exit-code
RESOURCE_LOG=$OUT/logs/${STAGE}.resources.json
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
      --stage "v211b-$STAGE" --memory-cap-bytes "$CAP" --abort-json "$ABORT" -- "$@" \
  > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$EXIT_LOG"
"$PY" - "$CAP" "$STATUS" "$TIME_LOG" "$RESOURCE_LOG" <<'PY'
import json
import re
import sys
from pathlib import Path

cap, status, log_path, output_path = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
text = log_path.read_text(errors="replace")
rss_match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
wall_match = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([^\n]+)", text)
record = {
    "memory_max_bytes": cap,
    "memory_max_gib": cap / (1024 ** 3),
    "wall_time": wall_match.group(1).strip() if wall_match else None,
    "maximum_rss_kib": int(rss_match.group(1)) if rss_match else None,
    "maximum_rss_bytes": int(rss_match.group(1)) * 1024 if rss_match else None,
    "exit_code": status,
    "watchdog_abort_json": str(output_path.with_name(output_path.name.replace(".resources.json", ".memory-abort.json"))),
}
output_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
PY
exit "$STATUS"
