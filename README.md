# d2s · Dory 2.0 on AMD Strix Halo

[日本語](README.ja.md) · [Benchmarks](BENCHMARKS.md) · [NVIDIA CUDA (d2c)](https://github.com/horiuchinobuyuki/dory2-cuda)

**d2s** is a C++20/HIP inference and LoRA fine-tuning engine for [NVIDIA Nemotron Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) on AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S, `gfx1151`). `d2s-server` provides a CLI and a continuous-batching OpenAI-compatible HTTP API, and `d2s-train` fine-tunes LoRA adapters (SFT, KL-regularized SFT and DPO). Neither requires a Python runtime.

Dory 2.0 runs a shared recurrent block K times per token (`K=1..4`). By default, d2s applies a Hadamard transform and quantizes weights to 5 bits in memory on load (`Q5H`, 5.25 bits per quantized weight including scales) with an 8-bit `last_loop` KV cache (`Q8`) and INT8 prefill matrix multiplications, leaving the BF16 checkpoint directory unchanged.

![d2s speed and accuracy benchmarks](benchmarks/overview.svg)

- **Single-request and concurrent speed** (Radeon 8060S, `gfx1151`): At K=2, default `d2s Q5H` decodes at **59.58 tok/s** with **1,380 ms** TTFT (**1.99×** decode and **5.2× lower** TTFT than `llama.cpp Q5_K_M`, **3.24×** decode and **3.4× lower** TTFT than `vLLM BF16`; `d2s BF16` also decodes **1.34×** faster than `vLLM BF16` and **1.68×** faster than `llama.cpp BF16`). Continuous batching scales aggregate output throughput to **130.99 tok/s** at concurrency 32 (**81.48 tok/s** under mixed `K=1..4` requests at concurrency 8), and radix prefix caching reduces warm 16K split-K TTFT to **276–311 ms** (**15.3–19.8×**).
- **Verified parity and multi-seed accuracy**: On the 60-question cross-engine check (40 JCommonsenseQA + 20 GSM8K), all three BF16 engines produce identical greedy correctness (**52/60**, **86.7%**) and both 5-bit engines score **53/60** (**88.3%**), while Thinking JNLI balanced accuracy falls within **54.5–59.3%** across engines. In expanded `d2s Q5H` evaluations across `K=1..4`, accuracy rises from **74.8% to 87.8%** on 400 short questions, **67.1% to 71.9%** across 480 Thinking JNLI responses per K, and **53.3% to 58.6%** F1 on 200 LongBench questions.

## Performance at K=2

Median of three single requests on one GMKtec EVO-X2 (Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, ROCm 7.1) with 4,096 input and 256 greedy output tokens, sorted by end-to-end completion time. BF16 configurations use BF16 `per_loop` KV caches; quantized configurations use 8-bit `last_loop` KV caches.

| Engine and weights | KV cache | TTFT | Decode | End to end | 60-Q (greedy / sampling) | JNLI Thinking (32-Q) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| d2s Q5H (default) | Q8 `last_loop` | **1,380 ms** | **59.58 tok/s** | **5.66 s** | **53/60** / 49/60 | 18/32 (56.6%) |
| d2s BF16 | BF16 `per_loop` | 1,764 ms | 24.69 tok/s | 12.09 s | 52/60 / 50/60 | 20/32 (57.4%) |
| llama.cpp Q5_K_M | Q8_0 `last_loop` | 7,186 ms | 29.98 tok/s | 15.78 s | **53/60** / **51/60** | **21/32 (59.3%)** |
| vLLM BF16¹ | BF16 `per_loop` | 4,754 ms | 18.40 tok/s | 18.62 s | 52/60 / 49/60 | 20/32 (54.5%) |
| llama.cpp BF16 | BF16 `per_loop` | 6,753 ms | 14.70 tok/s | 24.21 s | 52/60 / 50/60 | **21/32** (56.4%) |

¹ ROCm `vLLM 0.36.0+rocm101` with the Dory 2 patch ([PR #69214](https://github.com/vllm-project/vllm/pull/69214)) rejects generic `--quantization` flags on this checkpoint, so vLLM is measured in BF16. Percentages in the JNLI column show balanced accuracy across the three labels; a gap of a few questions on 60-Q or 32-Q single draws does not separate engine accuracy. See [expanded evaluations, concurrency scaling, prefix caching, speculative decoding and reproduction](BENCHMARKS.md).

## Long-prompt loop schedules

Split-K prefill (`--prefill-loops`) runs the prompt prefix up to the final 256 tokens with fewer recurrent passes, then runs those final 256 tokens and decoding at the request’s target `K` (keeping the default Q5H weights and Q8 `last_loop` KV cache). Because prefix KV entries are written after `K_prefix` passes and are not recomputed later, **the right schedule depends on your workload—benchmark `K=2`, `K=1→4`, `K=2→4` and `K=4` on representative prompts before choosing**:

- **`K=2` throughout (default)**: Fastest decode (**55.3 tok/s** at 16K, **5.95 s** TTFT) and **56.29%** greedy F1 on 200 LongBench questions.
- **`K=2→4` (`--loops 4 --prefill-loops 2`)**: Cuts 16K TTFT by **38%** vs uniform K=4 (**9.83 s → 6.07 s**, **34.7 tok/s** decode) while keeping 200-question greedy F1 at **56.87%** (vs **58.62%** at uniform K=4; 95% paired bootstrap CI `[−4.09, +0.26]`).
- **`K=1→4` (`--loops 4 --prefill-loops 1`)**: Cuts 16K TTFT by **57%** (**4.18 s**) with **54.35%** greedy F1 (**55.40%** sampled)—effective when low cold TTFT matters more than multi-hop prefix refinement.

With radix prefix caching enabled, warm 16K shared-prefix TTFT drops to **311 ms** (`K=2→4`, **19.8×**) or **276 ms** (`K=1→4`, **15.3×**) ([details](BENCHMARKS.md#long-context)). After [building d2s](#build) and [downloading the model](#cli), configure Split-K on `d2s-server` as follows (set `--prefill-loops 1` or `2`, and pass `--loops 4` or `"num_loops": 4` per API request):

```sh
./build/d2s-server serve "$MODEL" --ctx 65536 --max-seqs 4 \
  --weight-quant q5h --kv-quant q8 --kv-mode last_loop \
  --loops 4 --prefill-loops 2 --prefill-tail-tokens 256
```

Prompts of 256 tokens or fewer run at K=4 throughout, and shared prefixes ahead of the final 256 tokens are cached across requests. For tighter KV memory budgets on very long contexts, pass `--kv-quant q4h` (4-bit Hadamard-rotated KV cache). Adding `--kv-top-blocks 64` with `q4h` enables approximate block-sparse decode attention, which disables prefix caching and can alter output text.

## Build

Tested on Linux x86-64 (Ubuntu 26.04.1) with ROCm 7.1 and an AMD Ryzen AI Max+ 395 (`gfx1151`). Requires the HIP compiler, `hipBLASLt` development files, a C++20 compiler, CMake 3.24+ and Ninja.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DD2S_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

## CLI

Download the BF16 checkpoint with the Hugging Face CLI or set `MODEL` to an existing local directory.

```sh
export MODEL="$HOME/models/dory2-bf16"
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir "$MODEL"
./build/d2s-server generate "$MODEL" --prompt 'What is the capital of Japan?' --max-tokens 32
```

## OpenAI-compatible API

> **Experimental. Never expose this inference server to the internet.** It binds to `127.0.0.1` without authentication or TLS. Do not forward the port or use a tunnel.

```sh
./build/d2s-server serve "$MODEL"
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NVIDIA-Nemotron-Labs-Dory2.0-4B","messages":[{"role":"user","content":"What is 2 + 2?"}],"num_loops":2,"max_tokens":32}'
```

Chat requests accept `num_loops` (1–4, mixed per request within continuous batches), `enable_thinking`, `lora_adapter` and `stream` for SSE streaming. Other endpoints include `GET /v1/models`, `POST /v1/completions` and `GET /health`. The HTTP server rejects requests with an `Origin` header. Concurrent prefill chunking and `--loop-draft` can shift near-tie token selections relative to isolated serial runs; see [output agreement notes](BENCHMARKS.md#throughput-by-concurrency).

## LoRA fine-tuning

> **Experimental.** Training spans more combinations of sequence lengths, packing, loss functions, gradient accumulation and multi-node synchronization than we have tested, and bugs may remain. Run `tests/training/smoke.sh`, inspect loss progression on a short run and compare held-out outputs before starting a long job.

`d2s-train` freezes the BF16 base weights and updates LoRA adapters using supervised fine-tuning (`train-sft`, with optional `--kl-beta` KL regularization against the base model and `--pack` document-masked sequence packing) or direct preference optimization (`train-dpo`, where `--bs` counts chosen/rejected pairs). Saved directories use Hugging Face PEFT format (`adapter_model.safetensors` + `adapter_config.json`) and load directly into `d2s-server --lora NAME=DIR`.

[SFT JSONL examples](tests/training/sft.jsonl) accept `messages` or `prompt` and `completion` (computing loss on assistant responses by default); [DPO JSONL examples](tests/training/dpo.jsonl) pair a `prompt` with `chosen` and `rejected`:

```sh
mkdir -p output
./build/d2s-train -m "$MODEL" --mode train-sft --data tests/training/sft.jsonl \
  --loops 2 --rank 16 --alpha 32 --bs 1 --seq 1024 --steps 10 --save-lora output/sft

./build/d2s-train -m "$MODEL" --mode train-dpo --data tests/training/dpo.jsonl --precompute-ref \
  --loops 2 --rank 16 --alpha 32 --bs 1 --seq 1024 --steps 10 --dpo-beta 0.1 --save-lora output/dpo

./build/d2s-server serve "$MODEL" --lora sft=output/sft --lora dpo=output/dpo
```

Pass `"lora_adapter": "sft"` or `"dpo"` per API request to select an adapter at runtime. `--resume-lora` restores adapter weights only (optimizer state and dataset position restart). Two-node data-parallel training (`--dp-rank 0|1 --dp-host <rank0-ipv4>`) communicates over unencrypted, unauthenticated TCP (default `127.0.0.1:29500`); use it only on an isolated private link and keep training ports off the internet.

## Options

| Option | Default | Purpose |
| --- | --- | --- |
| `--weight-quant` | `q5h` | Weight format (`q5h`, `q5h_hq`, `q8`, `bf16`) |
| `--kv-quant` | `q8` | KV cache format (`q8`, `q4h`, `bf16`) |
| `--kv-mode` | `last_loop` | Keep the final loop’s KV cache, or use `per_loop` for independent caches |
| `--ctx` | `16384` | Maximum tokens per sequence in `serve`, including output (`4096` in `generate`) |
| `--max-seqs` | `16` | Concurrent sequence slots for `serve` (fixed at 1 for `generate`) |
| `--loops` | `2` | Default loop count (`1..4`; overridden per API request by `num_loops`) |
| `--prefill-loops` | off (`0`) | Split-K loop count for prompt tokens ahead of `--prefill-tail-tokens` (`256`) |
| `--no-prefix-cache` | off | Disable the 2,048 MiB radix prefix cache in `serve` (`generate` uses `--prefix-cache`) |
| `--prompt-lookup` | off | 3-gram prompt-lookup speculative decoding |
| `--loop-draft` | off | Self-speculative decoding with K=1 draft steps (leave off for strict output reproducibility) |
| `--kv-top-blocks` | off (`0`) | Approximate block-sparse decode attention (requires `--kv-quant q4h`; disables prefix cache) |

During single-request 4,096-token K=2 runs on the Radeon 8060S, device-wide Linux `mem_info_vram_used` peaked at **8.02 GiB** with default `Q5H + Q8` settings and **10.53 GiB** with BF16 weights and a BF16 `per_loop` KV cache (this counter reflects unified memory accounted as VRAM across the device, including driver reservations).

## Local checks

Run on an idle GPU as each script starts temporary local processes.

```sh
tests/bench-local.sh "$MODEL"
tests/smoke-http.sh "$MODEL"
MODEL="$MODEL" bash tests/training/smoke.sh
```

## License

[MIT](LICENSE). Model weights and evaluation datasets are distributed separately under their respective license terms.
