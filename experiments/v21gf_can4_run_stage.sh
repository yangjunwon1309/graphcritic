#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/can_mh/v21gf_can4/wb20
stage=${1:?stage required}
mode=${2:-gpu}
[[ "$stage" =~ ^[a-z0-9_]+$ && ( "$mode" == gpu || "$mode" == cpu ) ]]
for repo in . third_party/qc third_party/fql third_party/dqc; do
    if [[ -n $(git -C "$repo" status --porcelain) ]]; then
        echo "Dirty repository: $repo" >&2
        exit 3
    fi
done
[[ $(git branch --show-current) == v2.1oc ]]
git merge-base --is-ancestor 99a4cb3 HEAD
[[ -z $(git submodule status | awk '/^[+-U]/') ]]
if [[ "$stage" == s0 ]]; then
    [[ "$OUT" == "$ROOT/outputs/robomimic/can_mh/v21gf_can4/wb20" ]]
    archive=""
    if [[ -d "$OUT/logs" ]] && { [[ -f "$OUT/logs/s0.exit-code" ]] || compgen -G "$OUT/logs/s0.attempt.*" >/dev/null; }; then
        archive=$(mktemp -d "${TMPDIR:-/tmp}/v21gf-can4-s0.XXXXXX")
        shopt -s nullglob
        old_attempt_files=("$OUT"/logs/s0.* "$OUT"/logs/s0.attempt.*)
        for item in "${old_attempt_files[@]}"; do
            cp -a -- "$item" "$archive/"
        done
        shopt -u nullglob
    fi
    rm -rf -- "$OUT"
fi
LOG=$OUT/logs
mkdir -p "$LOG"
if [[ -n "${archive:-}" ]]; then
    attempt=1
    while [[ -e "$LOG/s0.attempt.$attempt" ]]; do ((attempt+=1)); done
    mkdir -p "$LOG/s0.attempt.$attempt"
    shopt -s nullglob
    for item in "$archive"/*; do mv -- "$item" "$LOG/s0.attempt.$attempt/"; done
    shopt -u nullglob
    rmdir "$archive"
fi
exec 9>"$LOG/stage.lock"
flock -n 9
cap=$("$PY" experiments/v21oc_memory.py --record "$LOG/memory_caps.jsonl" --print-cap)
prefix=$LOG/$stage
if [[ -f "$prefix.exit-code" && "$stage" != report ]]; then
    old_attempt=$(mktemp -d "$LOG/$stage.attempt.XXXX")
    for file in "$prefix".{exit-code,watch.json,abort.json,time.txt,resources.json,result.json,nvidia-smi.txt,commit}; do
        [[ ! -f "$file" ]] || mv -- "$file" "$old_attempt/"
    done
fi
platform=cpu
if [[ "$mode" == gpu ]]; then
    if ! nvidia-smi > "$prefix.nvidia-smi.txt" 2>&1; then
        printf '%s\n' 1 > "$prefix.exit-code"
        echo "nvidia-smi failed; GPU is required for this stage" > "$prefix.log"
        exit 1
    fi
    platform=cuda
fi
git rev-parse HEAD > "$prefix.commit"
set +e
systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env PYTHONPATH="$ROOT:$ROOT/experiments:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql" \
    JAX_PLATFORMS="$platform" XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" experiments/v21oc_watch_pss.py --stage "$stage" --memory-cap-bytes "$cap" \
        --abort-json "$prefix.abort.json" --metrics-json "$prefix.watch.json" -- \
        /usr/bin/time -v -o "$prefix.time.txt" "$PY" experiments/v21gf_can4_wb20.py "$stage" \
    > "$prefix.log" 2>&1
status=$?
set -e
"$PY" - "$prefix" "$status" "$cap" "$platform" <<'PY'
import json, re, sys
from pathlib import Path
prefix, status, cap, platform = sys.argv[1:]
def read(ext):
    path = Path(prefix + ext)
    return json.loads(path.read_text()) if path.is_file() else {}
watch = read(".watch.json")
result = read(".result.json")
time_file = Path(prefix + ".time.txt")
wall = None
if time_file.is_file():
    match = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", time_file.read_text())
    if match:
        wall = 0.0
        for part in match[1].split(":"):
            wall = wall * 60 + float(part)
quantity_name = next((key for key in ("episodes", "collected_episodes", "steps", "rows", "nodes")
                      if result.get(key) is not None), None)
quantity = result.get(quantity_name) if quantity_name else None
throughput = (float(quantity) / wall if quantity is not None and wall else None)
metrics = {"memory_max_bytes": int(cap), "workers": int(result.get("workers", 1)),
           "wall_seconds": wall, "throughput_unit": quantity_name,
           "throughput_per_second": throughput,
           "pss_bytes": watch.get("max_process_tree_pss_bytes"),
           "rss_bytes_record_only": watch.get("max_process_tree_rss_bytes_record_only"),
           "gpu": platform == "cuda", "platform": platform, "exit_code": int(status)}
Path(prefix + ".resources.json").write_text(json.dumps(metrics, indent=2) + "\n")
PY
printf '%s\n' "$status" > "$prefix.exit-code"
if (( status != 0 )); then tail -80 "$prefix.log" >&2; fi
exit "$status"
