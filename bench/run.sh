#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-"$root/work/benchmark"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [[ -e "$out/block-0/exact.log" ]]; then
    echo "Choose a new benchmark output directory to preserve existing measurements." >&2; exit 2
fi
python3 "$root/bench/tasks.py" "$out"
(cd "$out" && python3 "$root/bench/grade.py" check)
(cd "$root" && sha256sum -c predictor/SHA256SUMS)
export PREDICTOR_FILE="$root/predictor/predictor.bin"
monitor=
stop_monitor() {
    if [[ -n "$monitor" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        monitor=
    fi
}
trap stop_monitor EXIT
orders=('exact forced8 drop10 drop20' 'exact drop10 drop20 forced8')
for b in 0 1; do
    cd "$out/block-$b"
    raw="$PWD/reference.f32"
    for mode in ${orders[b]}; do
        nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=timestamp,memory.used \
            --format=csv,noheader,nounits -lms 500 >"$mode-vram.csv" &
        monitor=$!
        "$root/scripts/route.sh" "$mode" "$root/work/build/bin/inkling-eval" \
            "$root/work/model/dense.gguf" "$mode" "$raw" >"$mode.log" 2>&1
        stop_monitor
        python3 "$root/bench/grade.py" "$mode"
        echo "Finished block $b $mode"
    done
    unlink "$raw"
done
python3 "$root/bench/metrics.py" --run "$out" --write "$out/per-task.json"
