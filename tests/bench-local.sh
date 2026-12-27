#!/usr/bin/env bash
# Run from the project root, with no other GPU jobs running.
set -euo pipefail
model=${1:?Usage: tests/bench-local.sh MODEL_DIR}
server=${SERVER:-./build/d2s-server}
bench() {
    "$server" bench "$model" --ctx 4096 --loops 2 --batch 1 --decode-steps 128 "$@"
}
baseline() {
    bench --weight-quant bf16 --kv-quant bf16 --no-int8-prefill
}
for round in 1 2 3; do
    echo "Round $round"
    if ((round == 2)); then
        bench
        baseline
    else
        baseline
        bench
    fi
done
