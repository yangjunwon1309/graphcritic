#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
PY=$ROOT/.pixi/envs/bench/bin/python
CORE=$ROOT/experiments/v21oc_qvariants.py
WATCH=$ROOT/experiments/v21oc_watch_pss.py
MEMORY=$ROOT/experiments/v21oc_memory.py
OUT=$ROOT/outputs/robomimic/square_mh/v21oc/diag_repeat/qvariants
if [[ $# -lt 1 || $# -gt 2 ]]; then echo "usage: $0 offline | online {100000|200000|300000}" >&2; exit 2; fi
STAGE=$1
case "$STAGE" in
  offline) [[ $# -eq 1 ]] || exit 2; ARGS=(offline); ID=offline;;
  online) [[ $# -eq 2 ]] || exit 2; [[ "$2" == 100000 || "$2" == 200000 || "$2" == 300000 ]] || exit 2; ARGS=(online "$2"); ID="online-$2";;
  *) echo "invalid stage" >&2; exit 2;;
esac
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then echo "dirty worktree blocks stage: $REPO" >&2; git -C "$REPO" status -sb >&2; exit 3; fi
done
[[ $(git -C "$ROOT" branch --show-current) == v2.1oc ]] || { echo "wrong root branch" >&2; exit 3; }
[[ $(git -C "$ROOT" rev-parse HEAD:third_party/dqc) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || exit 3
[[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || exit 3
[[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]] || exit 3
[[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || exit 3
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do git -C "$REPO" status -sb; done > "$OUT/logs/$ID.clean-start.txt"
free -b > "$OUT/logs/$ID.free-before.txt"
CAP=$($PY "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
printf '%s\n' "$CAP" > "$OUT/logs/$ID.memory-cap-bytes"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$OUT/logs/$ID.gpu-before.csv"
if [[ $(tail -n +2 "$OUT/logs/$ID.gpu-before.csv" | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then echo "GPU process detected" >&2; cat "$OUT/logs/$ID.gpu-before.csv" >&2; exit 5; fi
ABORT=$OUT/logs/$ID.memory-abort.json
METRICS=$OUT/logs/$ID.memory.json
TIME_LOG=$OUT/logs/$ID.time-v.txt
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  env PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl \
    GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" V21OC_MEMORY_CAP_BYTES="$CAP" \
    "$PY" "$WATCH" --stage "$ID" --memory-cap-bytes "$CAP" --abort-json "$ABORT" --metrics-json "$METRICS" -- \
      /usr/bin/time -v env PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl \
        GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" V21OC_MEMORY_CAP_BYTES="$CAP" \
        "$PY" "$CORE" "${ARGS[@]}" > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/$ID.exit-code"
"$PY" - "$OUT" "$ID" "$METRICS" "$CAP" "$STATUS" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); stage=sys.argv[2]; metric=Path(sys.argv[3]); cap=int(sys.argv[4]); code=int(sys.argv[5]); watch=json.loads(metric.read_text()) if metric.is_file() else {}
row={"stage":stage,"memory_cap_bytes":cap,"exit_code":code,"max_process_tree_pss_bytes":watch.get("max_process_tree_pss_bytes"),"max_process_tree_rss_bytes_record_only":watch.get("max_process_tree_rss_bytes_record_only"),"watcher_status":watch.get("status")}
(out/"logs"/f"{stage}.resources.json").write_text(json.dumps(row,indent=2,sort_keys=True)+"\n")
PY
if [[ $STATUS -ne 0 ]]; then cat "$TIME_LOG" >&2; exit "$STATUS"; fi
cat "$TIME_LOG"
