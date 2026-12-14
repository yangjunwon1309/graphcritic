#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
PY=$ROOT/.pixi/envs/bench/bin/python
CORE=$ROOT/experiments/v21ig_online.py
WATCH=$ROOT/experiments/v21oc_watch_pss.py
MEMORY=$ROOT/experiments/v21oc_memory.py
OUT=$ROOT/outputs/robomimic/square_mh/v21oc/inverse_online

if [[ $# -lt 2 ]]; then
  echo "usage: $0 STAGE {auto|cpu} [core args...]" >&2
  exit 2
fi
STAGE=$1
GPU_MODE=$2
shift 2
[[ "$GPU_MODE" == auto || "$GPU_MODE" == cpu ]] || { echo "GPU mode must be auto or cpu" >&2; exit 2; }

CORE_STAGE=$STAGE
CORE_ARGS=("$@")
if [[ "$STAGE" =~ ^eval_[AB]_(100000|200000|300000)$ ]]; then
  RULE=${STAGE#eval_}; RULE=${RULE%_*}
  STEP=${STAGE##*_}
  CORE_STAGE=evaluate
  CORE_ARGS=(--rule "$RULE" --step "$STEP")
fi

for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
[[ $(git -C "$ROOT" branch --show-current) == v2.1oc ]] || { echo "root is not on v2.1oc" >&2; exit 3; }
[[ $(git -C "$ROOT" rev-parse HEAD:third_party/dqc) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || { echo "DQC root pointer mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || { echo "QC pin mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]] || { echo "FQL pin mismatch"; exit 3; }
[[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || { echo "DQC pin mismatch"; exit 3; }

mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/${STAGE}.clean-start.txt"
free -b > "$OUT/logs/${STAGE}.free-before.txt"
CAP=$($PY "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
printf '%s\n' "$CAP" > "$OUT/logs/${STAGE}.memory-cap-bytes"
ABORT=$OUT/logs/${STAGE}.memory-abort.json
METRICS=$OUT/logs/${STAGE}.memory.json
TIME_LOG=$OUT/logs/${STAGE}.time-v.txt
GPU_LOG=$OUT/logs/${STAGE}.nvidia-smi.txt
PLATFORMS=cpu
GPU_USED=false
if [[ "$GPU_MODE" == auto ]]; then
  if nvidia-smi > "$GPU_LOG" 2>&1; then
    PLATFORMS=cuda
    GPU_USED=true
  else
    PLATFORMS=cpu
    GPU_USED=false
  fi
else
  printf 'GPU not requested for stage %s\n' "$STAGE" > "$GPU_LOG"
fi
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$PLATFORMS" MUJOCO_GL=egl \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
    V21OC_MEMORY_CAP_BYTES="$CAP" \
    "$PY" "$WATCH" --stage "$STAGE" --memory-cap-bytes "$CAP" \
      --abort-json "$ABORT" --metrics-json "$METRICS" -- \
      /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$PLATFORMS" MUJOCO_GL=egl \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
        V21OC_MEMORY_CAP_BYTES="$CAP" "$PY" "$CORE" "$CORE_STAGE" "${CORE_ARGS[@]}" \
  > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/${STAGE}.exit-code"
"$PY" - "$OUT" "$STAGE" "$METRICS" "$CAP" "$STATUS" "$GPU_USED" <<'PY'
import json,re,sys
from pathlib import Path
out=Path(sys.argv[1]); stage=sys.argv[2]; metric=Path(sys.argv[3]); cap=int(sys.argv[4]); status=int(sys.argv[5]); gpu=sys.argv[6].lower()=='true'
watch=json.loads(metric.read_text()) if metric.is_file() else {}
time_path=out/'logs'/f'{stage}.time-v.txt'
elapsed=None; rss_time=None
if time_path.is_file():
    text=time_path.read_text(errors='replace')
    m=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([^\n]+)',text)
    if m:
        pieces=m.group(1).split(':')
        try: elapsed=sum(float(part)*60**(len(pieces)-i-1) for i,part in enumerate(pieces))
        except ValueError: pass
    m=re.search(r'Maximum resident set size \(kbytes\): (\d+)',text)
    if m: rss_time=int(m.group(1))*1024
row={'stage':stage,'memory_cap_bytes':cap,'workers':10 if stage.startswith('eval_') else 1,
     'watcher_exit_code':status,'max_process_tree_pss_bytes':watch.get('max_process_tree_pss_bytes'),
     'max_process_tree_rss_bytes_record_only':watch.get('max_process_tree_rss_bytes_record_only'),
     'time_v_max_rss_bytes':rss_time,'watcher_status':watch.get('status'),
     'wall_seconds':elapsed,'gpu':gpu,'nvidia_smi_exit_code':0 if gpu else None,'exit_code':status}
if stage.startswith('eval_'):
    rule=stage.split('_')[1]; step=stage.split('_')[2]
    summary=out/rule/step/'summary.json'
    if summary.is_file():
        result=json.loads(summary.read_text())
        row['episodes_per_second']=50.0/elapsed if elapsed else result.get('episodes_per_second')
        row['workers']=result.get('workers',10)
(out/'logs'/f'{stage}.resources.json').write_text(json.dumps(row,indent=2,sort_keys=True)+'\n')
PY
if [[ $STATUS -ne 0 ]]; then cat "$TIME_LOG" >&2; exit "$STATUS"; fi
cat "$TIME_LOG"
