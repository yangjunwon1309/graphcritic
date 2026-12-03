#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
PY=$ROOT/.pixi/envs/bench/bin/python
CORE=$ROOT/experiments/v21gq_graph_q_diag.py
WATCH=$ROOT/experiments/v21oc_watch_pss.py
MEM=$ROOT/experiments/v21oc_memory.py
OUT=$ROOT/outputs/robomimic/square_mh/v21oc/graph_q
[[ $# == 1 ]] || { echo "usage: $0 prepare|s0|score|tables" >&2; exit 2; }
STAGE=$1
case "$STAGE" in prepare|s0|score|tables|render) ;; *) exit 2;; esac
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  [[ -z $(git -C "$REPO" status --porcelain) ]] || { echo "dirty worktree: $REPO" >&2; git -C "$REPO" status -sb >&2; exit 3; }
done
[[ $(git -C "$ROOT" branch --show-current) == v2.1oc ]] || exit 3
[[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || exit 3
[[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]] || exit 3
[[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || exit 3
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do git -C "$REPO" status -sb; done > "$OUT/logs/$STAGE.clean-start.txt"
free -b > "$OUT/logs/$STAGE.free-before.txt"
CAP=$($PY "$MEM" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
printf '%s\n' "$CAP" > "$OUT/logs/$STAGE.memory-cap-bytes"
nvidia-smi > "$OUT/logs/$STAGE.gpu-before.txt"
if [[ "$STAGE" == score ]]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$OUT/logs/$STAGE.compute-apps.csv"
  [[ $(tail -n +2 "$OUT/logs/$STAGE.compute-apps.csv" | sed '/^[[:space:]]*$/d' | wc -l) -eq 0 ]] || { cat "$OUT/logs/$STAGE.compute-apps.csv" >&2; exit 5; }
fi
ABORT=$OUT/logs/$STAGE.memory-abort.json
METRICS=$OUT/logs/$STAGE.memory.json
TIMELOG=$OUT/logs/$STAGE.time-v.txt
if [[ "$STAGE" == score ]]; then PLATFORM=cuda; else PLATFORM=cpu; fi
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  env PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$PLATFORM" MUJOCO_GL=egl \
    GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" V21OC_MEMORY_CAP_BYTES="$CAP" \
    "$PY" "$WATCH" --stage "$STAGE" --memory-cap-bytes "$CAP" --abort-json "$ABORT" --metrics-json "$METRICS" -- \
      /usr/bin/time -v env PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$PLATFORM" MUJOCO_GL=egl \
        GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" V21OC_MEMORY_CAP_BYTES="$CAP" \
        "$PY" "$CORE" "$STAGE" > "$TIMELOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/$STAGE.exit-code"
"$PY" - "$OUT" "$STAGE" "$METRICS" "$CAP" "$STATUS" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); stage=sys.argv[2]; p=Path(sys.argv[3]); cap=int(sys.argv[4]); status=int(sys.argv[5]); watch=json.loads(p.read_text()) if p.exists() else {}
(out/'logs'/f'{stage}.resources.json').write_text(json.dumps({'stage':stage,'memory_cap_bytes':cap,'exit_code':status,'max_process_tree_pss_bytes':watch.get('max_process_tree_pss_bytes'),'max_process_tree_rss_bytes_record_only':watch.get('max_process_tree_rss_bytes_record_only'),'watcher_status':watch.get('status')},indent=2,sort_keys=True)+'\n')
PY
if [[ $STATUS -ne 0 ]]; then cat "$TIMELOG" >&2; exit "$STATUS"; fi
cat "$TIMELOG"
