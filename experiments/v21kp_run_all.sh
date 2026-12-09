#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
OUT=$ROOT/outputs/kitchen/v21kp
PY=$ROOT/.pixi/envs/bench/bin/python
WATCH=$ROOT/experiments/v21k_kitchen_watch_pss.py
MEMORY=$ROOT/experiments/v21k_kitchen_memory.py
SCRIPT=$ROOT/experiments/v21kp.py
STAGES=(KP_data KP_inverse KP_labels KP_flow \
  KP_E_off_50k_s1 KP_E_off_100k_s1 KP_E_off_150k_s1 KP_E_off_200k_s1 KP_E_off_250k_s1 KP_E_off_300k_s1 \
  KP_E_off_300k_s2 KP_collect_1 KP_CX_L_1 KP_F_1 KP_E_r1_s1 KP_E_r1_s2 \
  KP_collect_2 KP_CX_L_2 KP_F_2 KP_E_r2_s1 KP_E_r2_s2 KP_report \
  KP_E_screen_off_50k KP_E_screen_off_100k KP_E_screen_off_150k KP_E_screen_off_200k \
  KP_E_screen_off_250k KP_E_screen_off_300k KP_E_screen_r1 KP_E_screen_r2 KP_screen_report \
  KB_train KB_E_full_s0 KB_E_full_s1 KB_E_noB_s0 KB_E_noB_s1 KB_report)

if [[ ${1:-} == --dry-run ]]; then MODE=dry
elif [[ $# -eq 0 ]]; then MODE=run
else echo "usage: $0 [--dry-run]" >&2; exit 2; fi

assert_repositories() {
  [[ $(git -C "$ROOT" branch --show-current) == v2.1oc ]] || { echo "root branch must be v2.1oc" >&2; return 3; }
  [[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]]
  [[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]]
  [[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]]
  for REPO in "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    [[ -z $(git -C "$REPO" status --porcelain) ]] || { git -C "$REPO" status -sb >&2; return 3; }
  done
  if [[ $MODE == dry ]]; then
    : # The prescribed dry-run happens before the implementation commit.
  elif [[ ! -d "$OUT" ]]; then
    [[ -z $(git -C "$ROOT" status --porcelain) ]] || { git -C "$ROOT" status -sb >&2; return 3; }
  else
    git -C "$ROOT" diff --quiet -- experiments/v21kp.py experiments/v21kp_run_all.sh || {
      echo "v2.1kp source edits must be committed before running stages" >&2; return 3; }
  fi
}

stage_done() {
  "$PY" - "$SCRIPT" "$1" <<'PY'
import importlib.util,json,sys
from pathlib import Path
source=Path(sys.argv[1]);stage=sys.argv[2]
spec=importlib.util.spec_from_file_location("v21kp_stage_check",source)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
result=mod.RUN_LOGS/f"{stage}.result.json"
if not result.is_file():raise SystemExit(1)
try:row=json.loads(result.read_text())
except Exception:raise SystemExit(1)
artifact=mod._stage_artifact(stage)
raise SystemExit(0 if row.get("status")=="completed" and artifact.exists() else 1)
PY
}

run_stage() {
  local stage=$1
  mkdir -p "$OUT/logs" "$OUT/run_logs"
  assert_repositories
  if stage_done "$stage"; then echo "$stage: 완료(건너뜀)"; return 0; fi
  if [[ $MODE == dry ]]; then echo "$stage: 실행"; return 0; fi
  local cap gpu=0 backend=cpu gpu_file="$OUT/logs/${stage}.gpu-before.csv"
  cap=$("$PY" "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >"$gpu_file" 2>"$OUT/logs/${stage}.nvidia-smi.err"; then
    local count
    count=$(tail -n +2 "$gpu_file" | sed '/^[[:space:]]*$/d' | wc -l)
    if [[ $count -ne 0 ]]; then echo "GPU compute process detected before $stage" >&2; cat "$gpu_file" >&2; return 5; fi
    gpu=1; backend=cuda
  fi
  free -b >"$OUT/logs/${stage}.free-before.txt"
  local abort="$OUT/logs/${stage}.memory-abort.json" metrics="$OUT/run_logs/${stage}.watch.json" time_log="$OUT/logs/${stage}.time-v.txt"
  local status=0
  set +e
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$backend" MUJOCO_GL=egl \
      GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
      V21K_MEMORY_CAP_BYTES="$cap" \
      "$PY" "$WATCH" --stage "$stage" --memory-cap-bytes "$cap" \
        --abort-json "$abort" --metrics-json "$metrics" -- \
        /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS="$backend" MUJOCO_GL=egl \
          GRAPHCRITIC_ROOT="$ROOT" PYTHONPATH="$ROOT:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
          V21K_MEMORY_CAP_BYTES="$cap" "$PY" "$SCRIPT" "$stage" >"$time_log" 2>&1
  status=$?
  set -e
  printf '%s\n' "$status" >"$OUT/logs/${stage}.exit-code"
  if [[ $status -ne 0 ]]; then
    "$PY" - "$OUT/run_logs/${stage}.result.json" "$stage" "$status" "$cap" "$gpu" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(json.dumps({"stage":sys.argv[2],"status":"failed","exit_code":int(sys.argv[3]),"memory_cap_bytes":int(sys.argv[4]),"gpu":bool(int(sys.argv[5]))},indent=2)+"\n")
PY
    cat "$time_log" >&2; return "$status"
  fi
  "$PY" - "$OUT/run_logs/${stage}.result.json" "$stage" "$cap" "$gpu" "$metrics" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
watch=json.loads(Path(sys.argv[5]).read_text())
p.write_text(json.dumps({"stage":sys.argv[2],"status":"completed","memory_cap_bytes":int(sys.argv[3]),"gpu":bool(int(sys.argv[4])),"watch":watch},indent=2,sort_keys=True)+"\n")
PY
  stage_done "$stage" || { echo "stage artifact/status incomplete: $stage" >&2; return 6; }
  echo "$stage: 완료"
}

assert_repositories
for STAGE in "${STAGES[@]}"; do run_stage "$STAGE"; done
