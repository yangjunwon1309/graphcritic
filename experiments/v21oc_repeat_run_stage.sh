#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
PY=$ROOT/.pixi/envs/bench/bin/python
CORE=$ROOT/experiments/v21oc_repeat.py
WATCH=$ROOT/experiments/v21oc_watch_pss.py
MEMORY=$ROOT/experiments/v21oc_memory.py
OUT=$ROOT/outputs/robomimic/square_mh/v21oc/diag_repeat

if [[ $# -ne 2 ]]; then
  echo "usage: $0 {r0-replay|repeat-r1} gpu" >&2
  exit 2
fi
STAGE=$1
GPU=$2
[[ "$STAGE" == r0-replay || "$STAGE" == repeat-r1 ]] || { echo "invalid stage" >&2; exit 2; }
[[ "$GPU" == gpu ]] || { echo "v2.1oc-r stages require GPU actor inference" >&2; exit 2; }

for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
[[ $(git -C "$ROOT" branch --show-current) == v2.1oc ]] || { echo "root is not on v2.1oc" >&2; exit 3; }
[[ $(git -C "$ROOT" rev-parse HEAD:third_party/dqc) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || { echo "DQC pin mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || { echo "QC pin mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]] || { echo "FQL pin mismatch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || { echo "DQC pin mismatch" >&2; exit 3; }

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
GPU_LOG=$OUT/logs/${STAGE}.gpu-before.csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$GPU_LOG"
if [[ $(tail -n +2 "$GPU_LOG" | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
  echo "GPU compute process detected; refusing $STAGE" >&2
  cat "$GPU_LOG" >&2
  exit 5
fi

# Keep W identical to v2.1oc and stop if the freshly computed cap cannot support it.
CAP_VALUE=$CAP "$PY" - "$ROOT/outputs/robomimic/square_mh/v21s2/wo50/gates/p0.json" \
  > "$OUT/logs/${STAGE}.worker-formula.txt" <<'PY'
import json, math, os, psutil, sys
p=json.load(open(sys.argv[1]))
physical=psutil.cpu_count(logical=False)
fit=math.floor((0.7*int(os.environ['CAP_VALUE'])-int(p['P_main_bytes']))/int(p['P_w_bytes']))
w=min(int(physical)-2,fit)
if not p.get('passed') or w != 10:
    raise SystemExit(f"current MemoryMax supports W={w}; required v2.1oc W=10")
print(f"fixed_workers={w}; physical_cores={physical}; formula_fit={fit}")
PY

set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  env PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl \
    GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
    V21OC_MEMORY_CAP_BYTES="$CAP" \
    "$PY" "$WATCH" --stage "$STAGE" --memory-cap-bytes "$CAP" \
      --abort-json "$ABORT" --metrics-json "$METRICS" -- \
      /usr/bin/time -v env PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl \
        GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
        V21OC_MEMORY_CAP_BYTES="$CAP" "$PY" "$CORE" "$STAGE" \
  > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/${STAGE}.exit-code"
"$PY" - "$OUT" "$STAGE" "$METRICS" "$CAP" "$STATUS" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); stage=sys.argv[2]; metric=Path(sys.argv[3]); cap=int(sys.argv[4]); status=int(sys.argv[5])
watch=json.loads(metric.read_text()) if metric.is_file() else {}
row={"stage":stage,"memory_cap_bytes":cap,"watcher_exit_code":status,
     "max_process_tree_pss_bytes":watch.get("max_process_tree_pss_bytes"),
     "max_process_tree_rss_bytes_record_only":watch.get("max_process_tree_rss_bytes_record_only"),
     "watcher_status":watch.get("status")}
(out/"logs"/f"{stage}.resources.json").write_text(json.dumps(row,indent=2,sort_keys=True)+"\n")
PY
if [[ $STATUS -ne 0 ]]; then cat "$TIME_LOG" >&2; exit "$STATUS"; fi
cat "$TIME_LOG"
