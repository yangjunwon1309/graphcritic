#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
PY=$ROOT/.pixi/envs/bench/bin/python
CORE=$ROOT/experiments/v21s2_seed2.py
WATCH=$ROOT/experiments/v21s2_watch_pss.py
MEMORY=$ROOT/experiments/v21s2_memory.py
if [[ $# -lt 3 ]]; then
  echo "usage: $0 STAGE SETTING {gpu|cpu} [stage args...]" >&2
  exit 2
fi
STAGE=$1
SETTING=$2
GPU=$3
shift 3
CONDITION=
ARGS=("$@")
for ((I=0; I<${#ARGS[@]}; I++)); do
  case "${ARGS[I]}" in
    --condition=*) CONDITION=${ARGS[I]#--condition=} ;;
    --condition) if ((I + 1 < ${#ARGS[@]})); then CONDITION=${ARGS[I+1]}; fi ;;
  esac
done
LOG_TAG=$STAGE
if [[ -n "$CONDITION" ]]; then LOG_TAG="${STAGE}-${CONDITION,,}"; fi
case "$SETTING" in
  square_wo50) OUT=$ROOT/outputs/robomimic/square_mh/v21s2/wo50 ;;
  transport_mh300) OUT=$ROOT/outputs/robomimic/transport_mh/v21s2/mh300 ;;
  *) echo "unknown setting: $SETTING" >&2; exit 2 ;;
esac
[[ "$GPU" == gpu || "$GPU" == cpu ]] || { echo "GPU mode must be gpu or cpu" >&2; exit 2; }

for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
[[ $(git -C "$ROOT" branch --show-current) == v2.1s2 ]] || { echo "root is not on v2.1s2" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || { echo "QC pin mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]] || { echo "FQL pin mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || { echo "DQC pin mismatch" >&2; exit 3; }

mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/${LOG_TAG}.clean-start.txt"
free -b > "$OUT/logs/${LOG_TAG}.free-before.txt"
CAP=$("$PY" "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
printf '%s\n' "$CAP" > "$OUT/logs/${LOG_TAG}.memory-cap-bytes"
ABORT=$OUT/logs/${LOG_TAG}.memory-abort.json
METRICS=$OUT/logs/${LOG_TAG}.memory.json
TIME_LOG=$OUT/logs/${LOG_TAG}.time-v.txt
GPU_LOG=$OUT/logs/${LOG_TAG}.gpu-before.csv
if [[ "$GPU" == gpu ]]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$GPU_LOG"
  if [[ $(tail -n +2 "$GPU_LOG" | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
    echo "GPU compute process detected; refusing $STAGE/$SETTING" >&2
    cat "$GPU_LOG" >&2
    exit 5
  fi
else
  printf 'GPU stage: no\n' > "$GPU_LOG"
fi
case "$GPU" in gpu) PLATFORMS=cuda ;; cpu) PLATFORMS=cpu ;; esac
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$PLATFORMS" MUJOCO_GL=egl \
    GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
    V21S2_MEMORY_CAP_BYTES="$CAP" GRAPHCRITIC_ROOT="$ROOT" \
    "$PY" "$WATCH" --stage "${STAGE}-${SETTING}" --memory-cap-bytes "$CAP" \
      --abort-json "$ABORT" --metrics-json "$METRICS" -- \
      /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$PLATFORMS" MUJOCO_GL=egl \
        GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
        V21S2_MEMORY_CAP_BYTES="$CAP" "$PY" "$CORE" "$STAGE" --setting "$SETTING" \
          --seed 2 --output-root "$ROOT/outputs/robomimic" "$@" \
  > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/${LOG_TAG}.exit-code"
"$PY" - "$OUT" "$LOG_TAG" "$METRICS" "$CAP" "$STATUS" <<'PY'
import json,os,sys
from pathlib import Path
out=Path(sys.argv[1]); stage=sys.argv[2]; metric=Path(sys.argv[3]); cap=int(sys.argv[4]); status=int(sys.argv[5])
watch=json.loads(metric.read_text()) if metric.is_file() else {}
row={"stage":stage,"memory_cap_bytes":cap,"watcher_exit_code":status,
     "max_process_tree_pss_bytes":watch.get("max_process_tree_pss_bytes"),
     "max_process_tree_rss_bytes_record_only":watch.get("max_process_tree_rss_bytes_record_only"),
     "watcher_status":watch.get("status")}
path=out/"logs"/f"{stage}.resources.json"; path.write_text(json.dumps(row,indent=2,sort_keys=True)+"\n")
PY
if [[ $STATUS -ne 0 ]]; then cat "$TIME_LOG" >&2; exit "$STATUS"; fi
cat "$TIME_LOG"
