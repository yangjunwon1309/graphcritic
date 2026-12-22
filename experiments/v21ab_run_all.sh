#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.pixi/envs/bench/bin/python"
DRIVER="$ROOT/experiments/v21ab.py"
OUT="$ROOT/outputs/robomimic/v21ab"
cd "$ROOT"
if [[ "${1:-}" == "--dry-run" ]]; then exec "$PY" "$DRIVER" list; fi
mkdir -p "$OUT/logs"
exec 9>"$OUT/logs/pipeline.lock"
flock -n 9 || { echo "이미 실행 중"; exit 4; }

run_stage() {   # $1 = W, 나머지 = 단계 인자
  local workers="$1"; shift
  local name; name="$(IFS=_; echo "$*")"
  local log="$OUT/logs/$name.w$workers.log" apps avail cap
  nvidia-smi >"$OUT/logs/$name.nvidia-smi.txt" 2>&1 || { echo "nvidia-smi 실패"; return 76; }
  apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
  [[ -z "$apps" ]] || { echo "다른 GPU 프로세스: $apps"; return 77; }
  avail="$(awk '/^MemAvailable:/ {printf "%.0f", $2 * 1024}' /proc/meminfo)"
  cap=$((avail * 40 / 100)); ((cap > 12884901888)) && cap=12884901888
  rm -f "$OUT/logs/$name.memory_abort.json"
  systemd-run --user --scope -p "MemoryMax=$cap" -- /usr/bin/time -v \
    env XLA_PYTHON_CLIENT_PREALLOCATE=false MALLOC_ARENA_MAX=1 V21AB_MEMORY_MAX="$cap" V21AB_WORKERS="$workers" \
    "$PY" "$DRIVER" "$@" >>"$log" 2>&1
  local rc=$?
  echo "$name W=$workers MemoryMax=$cap exit=$rc" | tee -a "$OUT/logs/stages.txt"
  return $rc
}

while read -r state kind rest; do
  read -ra args <<<"$rest"
  [[ "$state" == "완료" ]] && continue
  workers=1
  [[ "$kind" == "eval" ]] && workers="$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["workers"])' \
    "$ROOT/outputs/robomimic/v21rc/${args[0]}/w_select.json")"
  while :; do
    run_stage "$workers" "$kind" "${args[@]}" </dev/null; code=$?
    ((code == 0)) && break
    name="$(IFS=_; echo "$kind ${args[*]}" | tr ' ' _)"
    # 메모리 상한 때문에 멈춘 평가만 W를 하나 줄여 이어서 한다. 그 밖의 실패는 여기서 멈춘다.
    if [[ "$kind" == "eval" && -s "$OUT/logs/$name.memory_abort.json" ]] && ((workers > 1)); then
      workers=$((workers - 1)); continue
    fi
    echo "멈춤: $kind ${args[*]} (exit $code)"; exit "$code"
  done
done < <("$PY" "$DRIVER" list)
