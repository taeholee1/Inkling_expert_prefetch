#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mode=${1:?usage: route.sh MODE COMMAND [ARGS...]}; shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || { echo "Select one CUDA device." >&2; exit 2; }
export INKLING_NATIVE_LAYOUT=${INKLING_NATIVE_LAYOUT:-"$root/work/model/experts.layout"}
unset INKLING_ROUTE_MODE INKLING_PREFETCH_WEIGHTS
case "$mode" in
    exact) ;;
    advisory|forced8|drop10|drop20)
        export INKLING_PREFETCH_WEIGHTS="${PREDICTOR_FILE:-$root/predictor/predictor.bin}"
        if [[ $mode != advisory ]]; then export INKLING_ROUTE_MODE="$mode"; fi ;;
    *) echo "Choose exact, advisory, forced8, drop10, or drop20." >&2; exit 2;;
esac
export LD_LIBRARY_PATH="$root/work/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$@"
