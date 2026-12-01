#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/transport_mh/v21t_mh/eval
WATCH=$ROOT/experiments/v21t_mh_watch_pss.py
MEMORY=$ROOT/experiments/v21t_mh_memory.py
EVAL_SCRIPT=$ROOT/experiments/v21t_mh_eval.py

usage() { echo "usage: $0 {g0|l0|p0|p1|screen|select|final}" >&2; exit 2; }
[[ $# -ge 1 ]] || usage
STAGE=$1; shift

assert_clean() {
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
      echo "dirty worktree blocks stage: $REPO" >&2
      git -C "$REPO" status -sb >&2
      return 3
    fi
  done
  [[ $(git -C "$ROOT" branch --show-current) == v2.1t-mh ]] || {
    echo "root branch is not v2.1t-mh" >&2; return 3;
  }
}

run_scope() {
  local scope_name=$1 eval_stage=$2 gpu=$3; shift 3
  assert_clean
  mkdir -p "$OUT/logs"
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    git -C "$REPO" status -sb
  done > "$OUT/logs/${scope_name}.clean-start.txt"
  free -b > "$OUT/logs/${scope_name}.free-before.txt"
  # Recompute the 80% of MemAvailable cap immediately before every scope.
  local cap
  cap=$("$PY" "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  local abort="$OUT/logs/${scope_name}.memory-abort.json"
  local metrics="$OUT/logs/${scope_name}.memory.json"
  local time_log="$OUT/logs/${scope_name}.time-v.txt"
  local gpu_log="$OUT/logs/${scope_name}.gpu-before.csv"
  if [[ $gpu == 1 ]]; then
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$gpu_log"
    if [[ $(tail -n +2 "$gpu_log" | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
      echo "GPU compute process detected; refusing $scope_name" >&2
      cat "$gpu_log" >&2
      return 5
    fi
  else
    printf 'GPU stage: no\n' > "$gpu_log"
  fi
  set +e
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl \
    GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql" \
    V21T_MEMORY_CAP_BYTES="$cap" \
    "$PY" "$WATCH" --stage "$scope_name" --memory-cap-bytes "$cap" \
      --abort-json "$abort" --metrics-json "$metrics" -- \
      /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl \
        GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql" \
        V21T_MEMORY_CAP_BYTES="$cap" \
        "$PY" "$EVAL_SCRIPT" "$eval_stage" "$@" \
    > "$time_log" 2>&1
  local status=$?
  set -e
  printf '%s\n' "$status" > "$OUT/logs/${scope_name}.exit-code"
  if [[ $status -ne 0 ]]; then cat "$time_log" >&2; return "$status"; fi
  local resource_target=""
  case "$eval_stage" in
    p0) resource_target="$OUT/p0.json" ;;
    screen|final) resource_target="$OUT/$eval_stage/resources.json" ;;
  esac
  if [[ -n $resource_target && -f $resource_target ]]; then
    "$PY" - "$metrics" "$resource_target" <<'PY'
import json,os,sys
watch=json.load(open(sys.argv[1])); row=json.load(open(sys.argv[2]))
row["max_total_pss_bytes"]=int(watch["max_process_tree_pss_bytes"])
row["max_total_rss_bytes_record_only"]=int(watch["max_process_tree_rss_bytes_record_only"])
row["watch_exit_code"]=int(watch["exit_code"])
row["memory_cap_bytes"]=int(watch["memory_cap_bytes"])
tmp=sys.argv[2]+".tmp"; open(tmp,"w").write(json.dumps(row,indent=2,sort_keys=True)+"\n"); os.replace(tmp,sys.argv[2])
PY
  fi
  printf '%s\n' "$metrics"
}

case "$STAGE" in
  g0)
    run_scope g0 g0 0
    ;;
  l0)
    [[ -f "$OUT/g0.json" ]] || { echo "G0 output missing" >&2; exit 4; }
    run_scope l0 l0 0
    ;;
  p0)
    [[ -f "$OUT/g0.json" && -f "$OUT/l0.json" ]] || { echo "G0 or L0 output missing" >&2; exit 4; }
    "$PY" - "$OUT/g0.json" <<'PY'
import json,sys
if not json.load(open(sys.argv[1])).get("passed"): raise SystemExit(4)
PY
    run_scope p0 p0 1
    "$PY" - "$OUT/p0.json" <<'PY'
import json,sys
row=json.load(open(sys.argv[1])); raise SystemExit(0 if row.get("passed") else 4)
PY
    ;;
  p1)
    [[ -f "$OUT/p0.json" ]] || { echo "P0 output missing" >&2; exit 4; }
    read -r W < <("$PY" - "$OUT/p0.json" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1]))["W"]))
PY
)
    [[ $W -ge 1 ]] || { echo "P0 selected invalid W=$W" >&2; exit 4; }
    attempt=1
    while (( attempt <= 4 )); do
      run_scope "p1-attempt${attempt}" p1 1 --attempt "$attempt" --workers "$W"
      watch="$OUT/logs/p1-attempt${attempt}.memory.json"
      result="$OUT/p1/attempt${attempt}.json"
      "$PY" - "$watch" "$result" <<'PY'
import json,sys,os
w=json.load(open(sys.argv[1])); p=json.load(open(sys.argv[2]))
p["max_total_pss_bytes"]=int(w["max_process_tree_pss_bytes"])
p["max_total_rss_bytes_record_only"]=int(w["max_process_tree_rss_bytes_record_only"])
p["watch_exit_code"]=int(w["exit_code"]); p["watch_status"]=w["status"]
tmp=sys.argv[2]+".tmp"; open(tmp,"w").write(json.dumps(p,indent=2,sort_keys=True)+"\n"); os.replace(tmp,sys.argv[2])
if not p["comparison_passed"] or w["exit_code"] != 0: raise SystemExit(4)
PY
      cap=$("$PY" - "$watch" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))["memory_cap_bytes"])
PY
)
      total_pss=$("$PY" - "$watch" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))["max_process_tree_pss_bytes"])
PY
)
      if (( total_pss * 10 <= cap * 7 )); then
        "$PY" - "$result" "$OUT/p1/final.json" <<'PY'
import json,os,sys
x=json.load(open(sys.argv[1])); x["passed"]=True
tmp=sys.argv[2]+".tmp"; open(tmp,"w").write(json.dumps(x,indent=2,sort_keys=True)+"\n"); os.replace(tmp,sys.argv[2])
PY
        exit 0
      fi
      if (( attempt >= 4 || W <= 1 )); then
        echo "P1 maximum PSS exceeded 70% of MemoryMax after retry limit: PSS=$total_pss cap=$cap W=$W" >&2
        exit 4
      fi
      W=$((W - 1))
      attempt=$((attempt + 1))
    done
    ;;
  screen)
    [[ -f "$OUT/p1/final.json" ]] || { echo "passing P1 output missing" >&2; exit 4; }
    "$PY" - "$OUT/p1/final.json" <<'PY'
import json,sys
if not json.load(open(sys.argv[1])).get("passed"): raise SystemExit(4)
PY
    W=$("$PY" - "$OUT/p1/final.json" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1]))["workers"]))
PY
)
    run_scope screen screen 1 --workers "$W"
    ;;
  select)
    [[ -f "$OUT/screen/resources.json" ]] || { echo "screen stage output missing" >&2; exit 4; }
    run_scope select select 0
    ;;
  final)
    [[ -f "$OUT/screen/selection.json" && -f "$OUT/p1/final.json" ]] || { echo "screen selection or passing P1 output missing" >&2; exit 4; }
    W=$("$PY" - "$OUT/p1/final.json" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1]))["workers"]))
PY
)
    run_scope final final 1 --workers "$W"
    ;;
  *) usage ;;
esac
