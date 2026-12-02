#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
BASE_EVAL=$ROOT/outputs/robomimic/tool_hang_ph/v21t_th_gc/eval
OUT=$BASE_EVAL/ablation
CACHE=$BASE_EVAL/cache
WATCH=$ROOT/experiments/v21t_th_gc_eval_watch_pss.py
MEMORY=$ROOT/experiments/v21t_th_gc_eval_memory.py
SCRIPT=$ROOT/experiments/v21t_th_select_ablation.py

usage() { echo "usage: $0 {g0|p0|ablation}" >&2; exit 2; }
[[ $# -eq 1 ]] || usage
STAGE=$1

assert_clean() {
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
      echo "dirty worktree blocks stage: $REPO" >&2
      git -C "$REPO" status -sb >&2
      return 3
    fi
  done
  [[ $(git -C "$ROOT" branch --show-current) == v2.1t-th-gc-eval ]] || {
    echo "root branch is not v2.1t-th-gc-eval" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || {
    echo "DQC must remain at f9ba3c7" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || {
    echo "QC pointer mismatch" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]] || {
    echo "FQL pointer mismatch" >&2; return 3;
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
  local gpu=$1; shift
  assert_clean
  mkdir -p "$OUT/logs"
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    git -C "$REPO" status -sb
  done > "$OUT/logs/${STAGE}.clean-start.txt"
  free -b > "$OUT/logs/${STAGE}.free-before.txt"
  local cap
  cap=$("$PY" "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  local abort="$OUT/logs/${STAGE}.memory-abort.json"
  local metrics="$OUT/logs/${STAGE}.memory.json"
  local time_log="$OUT/logs/${STAGE}.time-v.txt"
  local gpu_log="$OUT/logs/${STAGE}.gpu-before.csv"
  local platform=cpu
  if [[ $gpu == 1 ]]; then
    platform=cuda
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$gpu_log"
    if [[ $(tail -n +2 "$gpu_log" | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
      echo "GPU compute process detected; refusing $STAGE" >&2
      cat "$gpu_log" >&2
      return 5
    fi
  else
    printf 'GPU stage: no\n' > "$gpu_log"
  fi
  set +e
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env XLA_PYTHON_CLIENT_PREALLOCATE=false "JAX_PLATFORMS=$platform" MUJOCO_GL=egl \
    GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql" \
    V21T_MEMORY_CAP_BYTES="$cap" V21T_TH_GC_EVAL_DIR="$OUT" V21T_TH_GC_CACHE_DIR="$CACHE" \
    "$PY" "$WATCH" --stage "$STAGE" --memory-cap-bytes "$cap" \
      --abort-json "$abort" --metrics-json "$metrics" -- \
      /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false "JAX_PLATFORMS=$platform" MUJOCO_GL=egl \
        GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql" \
        V21T_MEMORY_CAP_BYTES="$cap" V21T_TH_GC_EVAL_DIR="$OUT" V21T_TH_GC_CACHE_DIR="$CACHE" \
        "$PY" "$SCRIPT" "$STAGE" \
    > "$time_log" 2>&1
  local status=$?
  set -e
  printf '%s\n' "$status" > "$OUT/logs/${STAGE}.exit-code"
  if [[ $status -ne 0 ]]; then cat "$time_log" >&2; return "$status"; fi
  local resource_target=""
  case "$STAGE" in
    p0) resource_target="$OUT/p0.json" ;;
    ablation) resource_target="$OUT/resources.json" ;;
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
  g0) run_scope 0 ;;
  p0)
    require_passed "$OUT/g0.json"
    require_passed "$BASE_EVAL/g1.json"
    require_passed "$BASE_EVAL/p1.json"
    run_scope 1
    require_passed "$OUT/p0.json"
    ;;
  ablation)
    require_passed "$OUT/g0.json"
    require_passed "$OUT/p0.json"
    require_passed "$BASE_EVAL/g1.json"
    require_passed "$BASE_EVAL/p1.json"
    run_scope 1
    require_passed "$OUT/ablation.json"
    ;;
  *) usage ;;
esac
