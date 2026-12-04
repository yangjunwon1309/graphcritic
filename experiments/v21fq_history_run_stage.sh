#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
PY=$ROOT/.pixi/envs/bench/bin/python
CORE=$ROOT/experiments/v21fq_history.py
WATCH=$ROOT/experiments/v21oc_watch_pss.py
MEMORY=$ROOT/experiments/v21oc_memory.py
if [[ $# -lt 2 ]]; then
  echo "usage: $0 STAGE {gpu|cpu} CLI_STAGE [stage args...]" >&2
  exit 2
fi
STAGE=$1
MODE=$2
shift 2
[[ "$MODE" == gpu || "$MODE" == cpu ]] || { echo "mode must be gpu or cpu" >&2; exit 2; }
CLI_STAGE=${1:?CLI_STAGE is required}
shift
OUT=$ROOT/outputs/robomimic/square_mh/v21oc/learned_arrival_history
LOGS=$OUT/logs

for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
[[ $(git -C "$ROOT" branch --show-current) == v2.1oc ]] || { echo "root is not on v2.1oc" >&2; exit 3; }
[[ $(git -C "$ROOT" rev-parse HEAD:third_party/qc) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || { echo "QC root pointer mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT" rev-parse HEAD:third_party/fql) == e8cd16eb490332924dfa2492097219f181765933 ]] || { echo "FQL root pointer mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT" rev-parse HEAD:third_party/dqc) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || { echo "DQC root pointer mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || { echo "QC pin mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]] || { echo "FQL pin mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || { echo "DQC pin mismatch" >&2; exit 3; }

mkdir -p "$LOGS"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  git -C "$REPO" status -sb
done > "$LOGS/${STAGE}.clean-start.txt"
free -b > "$LOGS/${STAGE}.free-before.txt"
CAP=$($PY "$MEMORY" --record "$LOGS/memory_caps.jsonl" --print-cap)
printf '%s\n' "$CAP" > "$LOGS/${STAGE}.memory-cap-bytes"
ABORT=$LOGS/${STAGE}.memory-abort.json
METRICS=$LOGS/${STAGE}.memory.json
TIME_LOG=$LOGS/${STAGE}.time-v.txt
GPU_LOG=$LOGS/${STAGE}.nvidia-smi.txt
GPU_USED=no
PLATFORMS=cpu
if [[ "$MODE" == gpu ]]; then
  if nvidia-smi > "$GPU_LOG" 2>&1; then
    NSMI_CODE=0
    PLATFORMS=cuda
    GPU_USED=yes
  else
    NSMI_CODE=$?
    printf '\nNVIDIA-SMI_FAILED; stage configured for CPU.\n' >> "$GPU_LOG"
    PLATFORMS=cpu
    GPU_USED=no
  fi
else
  NSMI_CODE=NA
  printf 'GPU stage: no\n' > "$GPU_LOG"
fi
printf '%s\n' "$GPU_USED" > "$LOGS/${STAGE}.gpu-used.txt"
printf '%s\n' "$NSMI_CODE" > "$LOGS/${STAGE}.nvidia-smi-exit-code"
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$PLATFORMS" \
    GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
    V21OC_MEMORY_CAP_BYTES="$CAP" \
    "$PY" "$WATCH" --stage "$STAGE" --memory-cap-bytes "$CAP" \
      --abort-json "$ABORT" --metrics-json "$METRICS" -- \
      /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$PLATFORMS" \
        GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
        V21OC_MEMORY_CAP_BYTES="$CAP" "$PY" "$CORE" "$CLI_STAGE" "$@" \
  > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$LOGS/${STAGE}.exit-code"
"$PY" - "$ROOT" "$OUT" "$STAGE" "$METRICS" "$CAP" "$STATUS" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); out=Path(sys.argv[2]); stage=sys.argv[3]; metric=Path(sys.argv[4]); cap=int(sys.argv[5]); status=int(sys.argv[6])
watch=json.loads(metric.read_text()) if metric.is_file() else {}
row={"stage":stage,"memory_cap_bytes":cap,"watcher_exit_code":status,
     "max_process_tree_pss_bytes":watch.get("max_process_tree_pss_bytes"),
     "max_process_tree_rss_bytes_record_only":watch.get("max_process_tree_rss_bytes_record_only"),
     "watcher_status":watch.get("status")}
(out/"logs"/f"{stage}.resources.json").write_text(json.dumps(row,indent=2,sort_keys=True)+"\n")
if stage == "report":
    report=root / "docs/reports/v2.1fq_history.md"
    if report.is_file() and metric.is_file():
        lines=report.read_text().splitlines()
        wall=None
        time_path=out/"logs"/f"{stage}.time-v.txt"
        if time_path.is_file():
            for line in time_path.read_text(errors="replace").splitlines():
                if line.strip().startswith("Elapsed (wall clock) time"):
                    raw=line.strip().rsplit(": ",1)[1].strip(); parts=raw.split(":")
                    wall=float(parts[-1])+(float(parts[-2])*60 if len(parts)>1 else 0)+(float(parts[-3])*3600 if len(parts)>2 else 0)
        updated=[]
        for line in lines:
            if line.startswith("| report | "):
                line=(f"| report | {cap} | {wall if wall is not None else 'n/a'} | "
                      f"{watch.get('max_process_tree_pss_bytes','n/a')} | "
                      f"{watch.get('max_process_tree_rss_bytes_record_only','n/a')} | no | {status} |")
            updated.append(line)
        report.write_text("\n".join(updated)+"\n")
PY
if [[ $STATUS -ne 0 ]]; then cat "$TIME_LOG" >&2; exit "$STATUS"; fi
cat "$TIME_LOG"
