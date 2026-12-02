#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/transport_mh/v21t_mh_gc/eval
WATCH=$ROOT/experiments/v21t_mh_gc_watch_pss.py
MEMORY=$ROOT/experiments/v21t_mh_gc_memory.py
EVAL_SCRIPT=$ROOT/experiments/v21t_mh_gc_eval.py

usage() { echo "usage: $0 {g0|g1|g2|g3|calib|p0|p1|screen|select|final}" >&2; exit 2; }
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
  [[ $(git -C "$ROOT" branch --show-current) == v2.1t-mh-gc-eval ]] || {
    echo "root branch is not v2.1t-mh-gc-eval" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || {
    echo "DQC must remain at f9ba3c7" >&2; return 3;
  }
}

require_passed() {
  local file=$1
  [[ -f "$file" ]] || { echo "required gate output missing: $file" >&2; return 4; }
  "$PY" - "$file" <<'PY'
import json,sys
row=json.load(open(sys.argv[1]))
raise SystemExit(0 if row.get("passed") else 4)
PY
}

run_scope() {
  local scope_name=$1 eval_stage=$2 gpu=$3; shift 3
  assert_clean
  mkdir -p "$OUT/logs"
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    git -C "$REPO" status -sb
  done > "$OUT/logs/${scope_name}.clean-start.txt"
  free -b > "$OUT/logs/${scope_name}.free-before.txt"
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
    p1) resource_target="$OUT/p1.json" ;;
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
  g0) run_scope g0 g0 0 ;;
  g1)
    require_passed "$OUT/g0.json"
    run_scope g1 g1 1
    require_passed "$OUT/g1.json"
    ;;
  g2)
    require_passed "$OUT/g1.json"
    run_scope g2 g2 1
    require_passed "$OUT/g2.json"
    ;;
  g3)
    require_passed "$OUT/g2.json"
    run_scope g3 g3 0
    require_passed "$OUT/g3.json"
    ;;
  calib)
    require_passed "$OUT/g3.json"
    run_scope calib calib 1
    require_passed "$OUT/calib.json"
    ;;
  p0)
    for gate in g0 g1 g2 g3 calib; do require_passed "$OUT/$gate.json"; done
    run_scope p0 p0 1
    require_passed "$OUT/p0.json"
    ;;
  p1)
    require_passed "$OUT/p0.json"
    W=$("$PY" - "$OUT/p0.json" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1]))["W"]))
PY
)
    [[ $W -ge 1 ]] || { echo "P0 selected invalid W=$W" >&2; exit 4; }
    run_scope p1 p1 1 --workers "$W"
    require_passed "$OUT/p1.json"
    ;;
  screen)
    require_passed "$OUT/p1.json"
    W=$("$PY" - "$OUT/p0.json" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1]))["W"]))
PY
)
    run_scope screen screen 1 --workers "$W"
    ;;
  select)
    [[ -f "$OUT/screen/resources.json" ]] || { echo "screen stage output missing" >&2; exit 4; }
    run_scope select select 0
    ;;
  final)
    require_passed "$OUT/p1.json"
    [[ -f "$OUT/screen/selection.json" ]] || { echo "screen selection missing" >&2; exit 4; }
    W=$("$PY" - "$OUT/p0.json" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1]))["W"]))
PY
)
    run_scope final final 1 --workers "$W"
    ;;
  *) usage ;;
esac
