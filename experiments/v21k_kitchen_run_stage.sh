#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
OUT=$ROOT/outputs/kitchen/v21k/partial
TRAIN=$OUT/train_graph
EVAL=$OUT/eval
PY=$ROOT/.pixi/envs/bench/bin/python
KITCHEN_PY=$ROOT/experiments/kitchen_env/.pixi/envs/default/bin/python
WATCH=$ROOT/experiments/v21k_kitchen_watch_pss.py
MEMORY=$ROOT/experiments/v21k_kitchen_memory.py
TRAIN_SCRIPT=$ROOT/experiments/v21k_kitchen_bc_graph.py
EVAL_SCRIPT=$ROOT/experiments/v21k_kitchen_eval.py
DATA_SCRIPT=$ROOT/experiments/v21k_kitchen_data.py
REPORT_SCRIPT=$ROOT/experiments/v21k_kitchen_report.py

[[ $# -ge 1 ]] || { echo "usage: $0 {g0|convert|prepare|g1|build|b0|train-bc|train-graph|e0|calib|p0|p1|screen|select|final|report}" >&2; exit 2; }
STAGE=$1

assert_clean() {
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
      echo "dirty worktree blocks stage: $REPO" >&2
      git -C "$REPO" status -sb >&2
      return 3
    fi
  done
  [[ $(git -C "$ROOT" branch --show-current) == v2.1k ]] || { echo "root branch is not v2.1k" >&2; return 3; }
  [[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]]
  [[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]]
  [[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]]
}

require_passed() {
  local path=$1
  [[ -f $path ]] || { echo "required gate output missing: $path" >&2; return 4; }
  "$PY" - "$path" <<'PY'
import json,sys
row=json.load(open(sys.argv[1]))
raise SystemExit(0 if row.get("passed") else 4)
PY
}

run_scope() {
  local name=$1 gpu=$2 python=$3 script=$4 action=$5
  shift 5
  assert_clean
  mkdir -p "$OUT/logs"
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    git -C "$REPO" status -sb
  done > "$OUT/logs/${name}.clean-start.txt"
  free -b > "$OUT/logs/${name}.free-before.txt"
  local cap
  cap=$("$PY" "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  local gpu_log="$OUT/logs/${name}.gpu-before.csv"
  if [[ $gpu == 1 ]]; then
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$gpu_log"
    if [[ $(tail -n +2 "$gpu_log" | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
      echo "GPU compute process detected; refusing $name" >&2
      cat "$gpu_log" >&2
      return 5
    fi
  else
    printf 'GPU stage: no\n' > "$gpu_log"
  fi
  local abort="$OUT/logs/${name}.memory-abort.json"
  local metrics="$OUT/logs/${name}.memory.json"
  local time_log="$OUT/logs/${name}.time-v.txt"
  local jax_backend=cpu
  [[ $gpu == 1 ]] && jax_backend=cuda
  set +e
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$jax_backend" MUJOCO_GL=egl \
      GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
      V21K_MEMORY_CAP_BYTES="$cap" V21K_OUT="$OUT" \
      "$PY" "$WATCH" --stage "$name" --memory-cap-bytes "$cap" \
        --abort-json "$abort" --metrics-json "$metrics" -- \
        /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$jax_backend" MUJOCO_GL=egl \
          GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
          V21K_MEMORY_CAP_BYTES="$cap" V21K_OUT="$OUT" \
          "$python" "$script" "$action" "$@" > "$time_log" 2>&1
  local status=$?
  set -e
  printf '%s\n' "$status" > "$OUT/logs/${name}.exit-code"
  if [[ $status -ne 0 ]]; then cat "$time_log" >&2; return "$status"; fi
  local resource_target=""
  case "$action" in
    e0) resource_target="$EVAL/e0.json" ;;
    calib) resource_target="$EVAL/calib.json" ;;
    p0) resource_target="$EVAL/p0.json" ;;
    p1) resource_target="$EVAL/p1.json" ;;
    screen|final) resource_target="$EVAL/$action/resources.json" ;;
    train) resource_target="$TRAIN/${1,,}_training.json" ;;
  esac
  if [[ -n $resource_target && -f $resource_target ]]; then
    "$PY" - "$metrics" "$resource_target" "$status" <<'PY'
import json,os,sys
watch=json.load(open(sys.argv[1])); row=json.load(open(sys.argv[2]))
row["scope_max_pss_bytes"]=int(watch["max_process_tree_pss_bytes"])
row["scope_max_rss_bytes_record_only"]=int(watch["max_process_tree_rss_bytes_record_only"])
row["scope_memory_max_bytes"]=int(watch["memory_cap_bytes"])
row["scope_exit_code"]=int(sys.argv[3])
tmp=sys.argv[2]+".tmp"; open(tmp,"w").write(json.dumps(row,indent=2,sort_keys=True)+"\n"); os.replace(tmp,sys.argv[2])
PY
  fi
  printf '%s\n' "$metrics"
}

case "$STAGE" in
  g0) run_scope g0 0 "$PY" "$TRAIN_SCRIPT" g0 ;;
  convert) require_passed "$TRAIN/g0.json"; run_scope convert 0 "$KITCHEN_PY" "$DATA_SCRIPT" convert ;;
  prepare) require_passed "$TRAIN/g0.json"; run_scope prepare 0 "$PY" "$TRAIN_SCRIPT" prepare ;;
  g1) require_passed "$TRAIN/prepare.json"; run_scope g1 0 "$PY" "$TRAIN_SCRIPT" g1 ;;
  build) require_passed "$TRAIN/g1.json"; run_scope build 0 "$PY" "$TRAIN_SCRIPT" build ;;
  b0) require_passed "$TRAIN/g2.json"; require_passed "$TRAIN/g3.json"; run_scope b0 1 "$PY" "$TRAIN_SCRIPT" b0 ;;
  train-bc) require_passed "$TRAIN/b0.json"; run_scope train-bc 1 "$PY" "$TRAIN_SCRIPT" train BC ;;
  train-graph) require_passed "$TRAIN/bc_training.json"; require_passed "$TRAIN/b0.json"; run_scope train-graph 1 "$PY" "$TRAIN_SCRIPT" train GRAPH ;;
  e0) require_passed "$TRAIN/graph_training.json"; run_scope e0 0 "$PY" "$EVAL_SCRIPT" e0 ;;
  calib) require_passed "$EVAL/e0.json"; run_scope calib 1 "$PY" "$EVAL_SCRIPT" calib ;;
  p0) require_passed "$EVAL/calib.json"; run_scope p0 1 "$PY" "$EVAL_SCRIPT" p0 ;;
  p1) require_passed "$EVAL/p0.json"; W=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["W"])' "$EVAL/p0.json"); run_scope p1 1 "$PY" "$EVAL_SCRIPT" p1 --workers "$W" ;;
  screen) require_passed "$EVAL/p1.json"; W=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["W"])' "$EVAL/p0.json"); run_scope screen 1 "$PY" "$EVAL_SCRIPT" screen --workers "$W" ;;
  select) require_passed "$EVAL/screen/resources.json"; run_scope select 0 "$PY" "$EVAL_SCRIPT" select ;;
  final) require_passed "$EVAL/screen/selection.json"; W=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["W"])' "$EVAL/p0.json"); run_scope final 1 "$PY" "$EVAL_SCRIPT" final --workers "$W" ;;
  report) require_passed "$EVAL/final/resources.json"; run_scope report 0 "$PY" "$REPORT_SCRIPT" report ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
