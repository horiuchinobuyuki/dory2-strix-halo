#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Set MODEL to the BF16 checkpoint directory}"
out=$(mktemp -d "${TMPDIR:-/tmp}/d2s-adapters.XXXXXXXX")
echo "Adapter directory: $out"
common=(-m "$MODEL" --bs 1 --seq 128 --loops 2 --rank 8 --alpha 16)
./build/d2s-gradcheck
./build/d2s-train -m "$MODEL" --mode gradcheck --bs 1 --seq 64 --rank 8 --alpha 16
./build/d2s-train "${common[@]}" --mode train-sft --data tests/training/sft.jsonl --steps 2 --save-lora "$out/sft"
./build/d2s-train "${common[@]}" --mode train-sft --data tests/training/sft.jsonl --pack --kl-beta 0.01 --steps 3 --lr-sched constant --save-lora "$out/kl"
./build/d2s-train "${common[@]}" --mode train-dpo --data tests/training/dpo.jsonl --precompute-ref --steps 3 --lr-sched constant --save-lora "$out/dpo"
for kind in sft kl dpo; do
    test -s "$out/$kind/adapter_model.safetensors"
    test -s "$out/$kind/adapter_config.json"
done
