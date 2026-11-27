#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
exec "$root/scripts/route.sh" "${1:-drop20}" "$root/work/build/bin/llama-server" \
    -m "$root/work/model/dense.gguf" --alias inkling --host 127.0.0.1 --port "${PORT:-8080}" \
    -np 1 -c "${CONTEXT:-131072}" -b 512 -ub "${UBATCH:-128}" -ngl 99 \
    -ctk f16 -ctv f16 -fa on -fit off --no-context-shift --no-mmproj -cram 0 \
    -ot '^token_embd\.weight$=CUDA0' -t 8 -tb 12
