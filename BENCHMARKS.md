# d2s benchmarks

[日本語](BENCHMARKS.ja.md) · [README](README.md)

Each engine runs on a single GMKtec EVO-X2 (AMD Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, Ubuntu 26.04.1, ROCm / HIP 7.1). All speed and cross-engine comparisons ran sequentially on one machine; a second identical unit ran part of the extended multi-seed quality evaluations, with every request executing on a single GPU.

![d2s speed and accuracy benchmarks](benchmarks/overview.svg)

## Long context

**At 16,384 input tokens, running the prompt prefix at K=2 instead of K=4 cut TTFT by 38% (9.83 s to 6.07 s), while prefix K=1 cut TTFT by 57% (to 4.18 s).** Keeping the final 256 prompt tokens and decoding at K=4 gave **56.87%** greedy F1 on 200 LongBench questions at `K=2→4` (95% paired bootstrap CI `[−4.09, +0.26]` vs **58.62%** at uniform K=4) and **54.35%** at `K=1→4` (**55.40%** under sampling).

All rows use Q5H weights and a Q8 KV cache in `last_loop` mode. Prefix K applies to all but the final 256 prompt tokens; tail K applies to those tokens and decoding.

| Prefix K | Tail & decode K | TTFT 4K (ms) | 4K (tok/s) | TTFT 16K (ms) | 16K (tok/s) | 200-Q EM | Greedy F1 | Δ vs K=4 (95% CI) | Sampled F1 (2×) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | **869** | **86.94** | **4,029** | **79.69** | 66/200 (33.0%) | 53.26% | −5.36 [−10.09, −0.77] | 52.29% |
| 2 | 2 | 1,365 | 60.50 | 5,949 | 55.30 | 73/200 (36.5%) | 56.29% | −2.33 [−5.33, +0.62] | 55.58% |
| 3 | 3 | 1,815 | 46.18 | 7,879 | 42.79 | 73/200 (36.5%) | 57.51% | −1.11 [−2.92, +0.34] | 56.24% |
| 4 | 4 | 2,258 | 37.55 | 9,829 | 34.60 | **75/200 (37.5%)** | **58.62%** | — | **58.09%** |
| 1 | 4 | 1,051 | 37.45 | 4,177 | 34.83 | 69/200 (34.5%) | 54.35% | −4.27 [−7.67, −1.05] | 55.40% |
| 2 | 4 | 1,468 | 37.43 | 6,065 | 34.68 | 72/200 (36.0%) | 56.87% | −1.75 [−4.09, +0.26] | 56.49% |

Because prefix KV entries are written after `Prefix K` recurrent passes and are not recomputed during the K=4 tail, tasks requiring multi-hop retrieval across long documents benefit more from `K=2→4` or `K=4` than single-pass extraction or cached-prefix workloads; benchmark candidate schedules on your own prompts.

The timing inputs contain 4,096 or 16,384 synthetic color-word tokens with prefix caching off. Quality scores cover 100 HotpotQA and 100 Qasper questions from LongBench (Thinking off, concurrency 8, 4,096-token output limit), evaluated once with greedy decoding and twice with sampling (`temperature=1.0, top_p=0.95`). Exact match and token F1 take the best reference score after normalizing case, punctuation, articles and whitespace; 95% confidence intervals use 10,000 paired bootstrap resamples over question IDs.

[Timing trials](benchmarks/speed.csv) · [200-question & multi-seed scores](benchmarks/depth.csv) · [Per-seed summary](benchmarks/depth-summary.csv) · [Initial 100-question subset](benchmarks/long.csv)

<details>
<summary>Per-dataset LongBench breakdown (200 questions and initial 100-question subset)</summary>

| Prefix → tail & decode | HotpotQA 100 (greedy F1) | Qasper 100 (greedy F1) | 200-Q Exact match | Initial 100-Q greedy F1 | Initial 100-Q Δ vs K=4 (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 → 1 | 63.40% | 43.12% | 66/200 | 52.06% | −4.13 [−11.08, +2.74] |
| 2 → 2 | 65.77% | 46.81% | 73/200 | 55.33% | −0.85 [−5.75, +4.01] |
| 3 → 3 | 67.29% | 47.73% | 73/200 | 54.89% | −1.30 [−4.14, +1.02] |
| 4 → 4 | **68.32%** | **48.92%** | **75/200** | **56.18%** | — |
| 1 → 4 | 62.75% | 45.94% | 69/200 | 52.73% | −3.45 [−8.90, +1.76] |
| 2 → 4 | 67.69% | 46.04% | 72/200 | 55.26% | −0.92 [−2.92, +0.72] |

The initial 100-question subset ([long.csv](benchmarks/long.csv), 50 HotpotQA + 50 Qasper, 1,908–17,572 input tokens, all 600 responses finishing before the 4,096-token limit) is contained within the 200-question evaluation; do not sum the two tables.

</details>

## Engine comparison at K=2

With BF16 weights and `per_loop` KV caches at 4,096 input tokens, `d2s BF16` cut TTFT by **63%** relative to `vLLM BF16` (1,764 ms vs 4,754 ms) and **74%** relative to `llama.cpp BF16` (6,753 ms), while decoding **1.34×** and **1.68×** faster. With 5-bit weights and 8-bit `last_loop` KV caches, default `d2s Q5H` decoded **1.99×** faster than `llama.cpp Q5_K_M` with **5.2× lower** TTFT, finishing 256 tokens in **5.66 s** vs **15.78 s**.

| Engine | Weights | KV cache | TTFT | Decode | End to end | Device peak |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| d2s | Q5H (default) | Q8 `last_loop` | **1,380 ms** | **59.58 tok/s** | **5.66 s** | 8.02 GiB |
| d2s | BF16 | BF16 `per_loop` | 1,764 ms | 24.69 tok/s | 12.09 s | 10.53 GiB |
| llama.cpp | Q5_K_M | Q8_0 `last_loop` | 7,186 ms | 29.98 tok/s | 15.78 s | **3.43 GiB** |
| vLLM | BF16 | BF16 `per_loop` | 4,754 ms | 18.40 tok/s | 18.62 s | 45.35 GiB |
| llama.cpp | BF16 | BF16 `per_loop` | 6,753 ms | 14.70 tok/s | 24.21 s | 7.78 GiB |

- All rows run sequentially on the same Radeon 8060S GPU. `per_loop` keeps an independent KV cache per loop; `last_loop` retains only the final loop’s keys and values.
- Timings are medians of three single requests to `/v1/completions` after warmup, generating 256 greedy tokens from seeded color-word sequences (startup and model load excluded). TTFT ends at the first nonempty text chunk; decode throughput divides 255 by the first-to-last text interval.
- Prefix caching, speculative decoding, W4A4 prefill and LoRA are disabled (`d2s Q5H` uses its default INT8 prefill GEMMs).
- `Device peak` is the highest Linux `mem_info_vram_used` reading sampled every 200 ms. On unified-memory Strix Halo systems, this device-wide counter includes driver and allocator reservations (such as vLLM’s KV pool preallocation) and does not measure a process’s minimum requirement.
- We applied the [Dory 2 patch (PR #69214)](https://github.com/vllm-project/vllm/pull/69214) to `vLLM 0.36.0+rocm101` (using Triton paged attention on `gfx1151`; generic `--quantization` flags are rejected by this patched loader) and built [llama.cpp with HIP](https://github.com/shan18/llama.cpp/commit/957aeb2e512bf105175ef5992d61d4e1842c9755), quantizing the official BF16 GGUF to `Q5_K_M`. [Timing CSV](benchmarks/engines.csv)

## Cross-engine accuracy and K=1..4 scaling

### Cross-engine parity check at K=2

We verified cross-engine agreement on 60 Thinking-off questions (40 JCommonsenseQA multiple-choice + 20 GSM8K final-number questions, concurrency 8, 4,096-token limit, one greedy run and one sampled draw at `temperature=1.0, top_p=0.95`) and 32 Thinking JNLI questions (one sampled draw per question, 8,192-token limit including `<think>` reasoning, scoring A/B/C after reasoning removal; missing answers count as incorrect).

With BF16 and greedy decoding, `d2s`, `vLLM` and `llama.cpp` answered the **exact same 52 questions correctly and the same 8 incorrectly**. On the 32-question JNLI check (7 entailment A, 7 contradiction B, 18 neutral C; predicting C throughout scores 18/32, and one A or B question shifts class recall by 14.3 percentage points), balanced accuracy ranged from **54.50% to 59.26%**.

| Configuration | 60-Q Greedy | 60-Q Sampling | JNLI Correct | JNLI A / B / C | JNLI Balanced | JNLI at limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d2s Q5H + Q8 | **53/60 (88.3%)** | 49/60 (81.7%)¹ | 18/32 | 5/7 · 3/7 · 10/18 | 56.61% | 7 |
| d2s BF16 | 52/60 (86.7%) | 50/60 (83.3%) | 20/32 | 5/7 · 2/7 · 13/18 | 57.41% | 2 |
| llama.cpp Q5_K_M + Q8_0 | **53/60 (88.3%)** | **51/60 (85.0%)** | **21/32** | 4/7 · 3/7 · 14/18 | **59.26%** | 3 |
| vLLM BF16 | 52/60 (86.7%) | 49/60 (81.7%) | 20/32 | 4/7 · 2/7 · 14/18 | 54.50% | 5 |
| llama.cpp BF16 | 52/60 (86.7%) | 50/60 (83.3%) | **21/32** | 5/7 · 1/7 · 15/18 | 56.35% | **1** |

¹ One sampled `d2s Q5H` GSM8K response reached the 4,096-token limit and counted as incorrect. [Greedy CSV](benchmarks/greedy.csv) · [Sampling CSV](benchmarks/sampling.csv) · [JNLI CSV](benchmarks/jnli.csv)

### Expanded d2s Q5H evaluation across K=1..4

To measure loop scaling beyond the small cross-engine spot check, we evaluated `d2s Q5H` (`Q8` KV, `last_loop`) on 400 Thinking-off questions (200 JCommonsenseQA + 200 GSM8K, one greedy and one sampled run per question) and 160 Thinking JNLI questions across three complete random seeds (480 responses per K, 8,192-token limit). Increasing K from 1 to 3–4 raised 400-question greedy accuracy from **74.75% to 87.75%**, raised JNLI accuracy from **67.08% to 71.88%**, and shortened mean JNLI Thinking output from **4,156 to 2,503 tokens** (cutting 8K-limit truncations from 54 to 12–14).

| K | JCQA 200 (greedy / sampled) | GSM8K 200 (greedy / sampled) | 400-Q Total (greedy / sampled) | JNLI 480 (Thinking) | JNLI Balanced | JNLI Mean tokens / limit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 138 / 123 (69.0% / 61.5%) | 161 / 157 (80.5% / 78.5%) | 74.75% / 70.00% | 322/480 (67.08%) | 63.14% | 4,156.1 / 54 |
| 2 | 158 / 152 (79.0% / 76.0%) | 182 / 181 (91.0% / **90.5%**) | 85.00% / 83.25% | 334/480 (69.58%) | 67.27% | 3,218.9 / 27 |
| 3 | 163 / 153 (81.5% / 76.5%) | 185 / 181 (92.5% / **90.5%**) | 87.00% / 83.50% | **345/480 (71.88%)** | **69.05%** | 2,593.7 / **12** |
| 4 | **165 / 155 (82.5% / 77.5%)** | **186 / 181 (93.0% / 90.5%)** | **87.75% / 84.00%** | 344/480 (71.67%) | 68.87% | **2,503.3** / 14 |

### AIME Thinking check

On a 10-question Thinking check (5 AIME 2025 + 5 AIME 2026, `temperature=1.0, top_p=0.95`, 32,768-token budget covering reasoning and final integer answer), both `d2s BF16` (`per_loop`) and `d2s Q5H` (`last_loop`) scored **2/5** on AIME 2025 and **4/5** on AIME 2026 (**6/10** total, with 4/10 responses hitting the 32,768-token limit before emitting a final answer). Across `K=1..4` on the same 10 questions, `d2s Q5H` scored **7, 6, 6 and 7** correct; raising the K=2 limit to 65,536 tokens (at concurrency 5 instead of 10) reduced truncations from 4 to 1 while keeping 6/10 correct. With 5 questions per year (20 percentage points per question), this check verifies long Thinking rollouts rather than ranking quantizers against official full-set scores.

[AIME BF16 CSV](benchmarks/aime-bf16.csv) · [AIME Q5H CSV](benchmarks/aime-q5h.csv) · [Depth summary CSV](benchmarks/depth-summary.csv)

## Throughput by concurrency

`d2s-server` ran with 32 sequence slots (`Q5H`, Q8 `last_loop`, `K=2`; prefix caching, speculative decoding and LoRA disabled). `C` concurrent clients cycled through four 4,096-token prompts, generating 256 greedy tokens per request and submitting the next request immediately on completion (`8 Mixed-K` cycled `K=1..4` across requests).

![d2s concurrency throughput and TTFT latency](benchmarks/scaling.svg)

| Clients (C) | Requests | Aggregate output (tok/s) | Median / P95 TTFT (ms) | Median / P95 TPOT (ms) | Exact text matches |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 45.07 | **1,384 / 1,386** | **16.8 / 17.0** | 4/4 |
| 2 | 4 | 56.70 | 2,121 / 2,833 | 27.1 / 29.8 | 3/4 |
| 4 | 8 | 81.81 | 2,904 / 5,755 | 37.7 / 43.2 | 5/8 |
| 8 | 16 | 105.05 | 2,942 / 11,652 | 64.5 / 70.1 | 8/16 |
| 16 | 32 | 122.86 | 2,948 / 22,091 | 117.6 / 122.9 | 16/32 |
| 32 | 64 | **130.99** | 3,026 / 43,348 | 227.1 / 231.1 | 32/64 |
| 8 (Mixed K=1..4) | 16 | 81.48 | 4,038 / 13,672 | 81.8 / 93.6 | 13/16 |

`Aggregate output` divides total generated tokens by total wall time including prefill and queueing; TPOT divides each request’s first-to-last text interval by 255 (nearest-rank P95 equals the maximum on small groups).

**Prefill chunk size and concurrent output agreement.** Under ordinary EOS handling at `C=8`, `8/16` fixed-K responses and `12/16` Mixed-K responses matched isolated `C=1` text byte-for-byte. By default, `d2s-server` switches its prefill chunk size from `4096` when idle to `2048` while another sequence is decoding so decode latency stays bounded. Fixing `--prefill-chunk 4096 --idle-prefill-chunk 4096` produced **16/16** exact matches for both fixed K=2 and Mixed `K=1..4` on the four tested prompts ([natural.json](benchmarks/serving/natural.json)).

## Split-K prefix caching

We sent each of three 16,384-token prompts twice at concurrency 1 (`Q5H`, Q8 `last_loop`, final 256 prompt tokens and 128 decoded tokens at K=4). Each warm request reused 16,064 cached prefix tokens and produced text identical to the cold run.

| Schedule | Cold TTFT (median) | Warm TTFT (median) | Speedup | Exact text matches |
| --- | ---: | ---: | ---: | ---: |
| `K=1 → 4` | **4,229.8 ms** | **276.4 ms** | 15.3× | **3/3** |
| `K=2 → 4` | 6,160.3 ms | 311.2 ms | **19.8×** | **3/3** |

## Speculative decoding

Both `--prompt-lookup` and `--loop-draft` default to off. We generated 128 greedy tokens at concurrency 1 (`Q5H`, Q8 `last_loop`) across four short prompts: code (14 input tokens), JSON (396), math (23) and QA (20). `Aggregate speedup` divides summed baseline elapsed time across the four prompts by summed speculative elapsed time; `Natural-EOS matches` repeats each prompt twice without streaming and with normal EOS termination enabled.

| Option | K | Aggregate speedup | Median decode | Draft acceptance | Code / JSON / Math / QA | Fixed-len matches | Natural-EOS matches |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `--loop-draft` | 2 | **1.21×** | **77.0 tok/s** | 401/415 (96.6%) | 1.28× / 1.23× / 1.27× / 1.10× | 3/4 | 6/8 |
| `--loop-draft` | 4 | **1.46×** | 61.8 tok/s | 394/445 (88.5%) | 1.62× / 1.54× / 1.60× / 1.16× | 3/4 | 6/8 |
| `--prompt-lookup` | 2 | 1.17× | 61.8 tok/s | 111/321 (34.6%) | 0.99× / **2.82×** / 0.91× / 1.00× | **4/4** | **8/8** |
| `--prompt-lookup` | 4 | 1.15× | 37.1 tok/s | 113/398 (28.4%) | 0.99× / **2.81×** / 0.91× / 0.94× | **4/4** | **8/8** |

Multi-token verification in `--loop-draft` differed from single-token greedy rollout on the QA prompt at both K=2 and K=4, whereas `--prompt-lookup` matched on all **16/16** natural-EOS runs (`8/8` at K=2 and `8/8` at K=4) and accelerated structured JSON output by **2.8×**. Leave `--loop-draft` disabled when exact output reproducibility is required. [Serving records](benchmarks/serving/)

## Reproduction

Validate all committed CSVs, print every summary number in this document, and regenerate both SVG figures from the repository root using only the Python 3.12+ standard library (run without `-O` so assertions execute; no GPU or model files needed):

```sh
python3 benchmarks/verify.py
python3 benchmarks/summarize.py
python3 benchmarks/aggregate.py
python3 benchmarks/serve_summary.py
python3 benchmarks/score_night.py
python3 benchmarks/plot.py
python3 benchmarks/scaling.py
```

<details>
<summary>Dataset preparation and d2s speed, serving and extended K commands</summary>

Build `d2s` with HIP as shown in the [README](README.md#build) and point `MODEL` at the [official BF16 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be). Run in an external working directory so raw prompts, reference answers and generated text stay outside the repository (`benchmarks/run.py` binds a temporary `d2s-server` to `127.0.0.1:38472` and skips already-completed items on restart; verify on Linux that `card0` is the Radeon 8060S before using `mem_info_vram_used` numbers):

```sh
export ROOT="$PWD" B="$PWD/benchmarks"
mkdir -p "$HOME/d2s-bench" && cd "$HOME/d2s-bench"
ln -s "$ROOT" src
ln -s "$MODEL" model
python3.12 -m venv scoring
scoring/bin/pip install pyarrow==27.0.0
scoring/bin/python "$B/acquire.py"
scoring/bin/python "$B/prepare.py"
scoring/bin/python "$B/run.py" verify

# Single-GPU d2s speed, 100-Q LongBench, AIME and 32-Q JNLI
scoring/bin/python "$B/run.py" speed long aime-bf16 aime-q5h
scoring/bin/python "$B/score.py" speed long aime-bf16 aime-q5h
scoring/bin/python "$B/jnli.py" d2s-bf16 d2s-q5h

# Concurrency, split-K prefix cache, speculative decoding and natural-EOS recheck
scoring/bin/python "$B/serving.py"
scoring/bin/python "$B/recheck.py"
scoring/bin/python "$B/serve_summary.py" report

# Extended K=1..4 multi-seed study (create STOP_NIGHT in the working dir for a clean boundary exit)
scoring/bin/python "$B/night.py" short
scoring/bin/python "$B/night.py" long
scoring/bin/python "$B/score_night.py"
```

[versions.json](benchmarks/versions.json) pins upstream dataset revisions; [samples.json](benchmarks/samples.json) and [night-samples.json](benchmarks/night-samples.json) pin prompt SHA-256 hashes (ordered by `SHA-256("dory2-v1/{task}/{split}/{id}")`, excluding LongBench prompts above 85,000 characters). In `depth-summary.csv`, config `14` / `24` denotes prefix `K=1` / `2` with tail and decode `K=4`, suffix `0..9` denotes the sampling seed index, and `greedy` uses `-1`.

</details>

<details>
<summary>llama.cpp (HIP) and vLLM (ROCm) builds and cross-engine evaluation</summary>

In the same external working directory (`$HOME/d2s-bench`), download [NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) as `dory.gguf`, build `llama.cpp` with HIP (`gfx1151`), quantize a `Q5_K_M` copy, and set up ROCm `vLLM 0.36.0+rocm101` with the Dory 2 patch ([setup-vllm.sh](benchmarks/setup-vllm.sh) targets Ubuntu 26.04 with Python 3.14):

```sh
echo '9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17  dory.gguf' | sha256sum -c -
git clone https://github.com/shan18/llama.cpp llama
git -C llama checkout --detach 957aeb2e512bf105175ef5992d61d4e1842c9755
cmake -S llama -B llama/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build llama/build -j 4 --target llama-server llama-quantize
llama/build/bin/llama-quantize dory.gguf dory-q5.gguf Q5_K_M

bash "$B/setup-vllm.sh"
export PYTHONPATH="$PWD/overlay" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
scoring/bin/python "$B/run.py" engines greedy sampling
scoring/bin/python "$B/jnli.py"
scoring/bin/python "$B/jnli.py" score
scoring/bin/python "$B/score.py"
```

</details>

<details>
<summary>Dataset attribution</summary>

Prompts and reference answers are fetched from upstream repositories under their respective terms: [JGLUE](https://github.com/yahoojapan/JGLUE), [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [LongBench](https://huggingface.co/datasets/THUDM/LongBench), [AIME 2025](https://huggingface.co/datasets/math-ai/aime25) and [AIME 2026](https://huggingface.co/datasets/math-ai/aime26) (see [versions.json](benchmarks/versions.json) for exact commit hashes). Committed CSVs store only question IDs, hashes, seeds, token counts and scores (plus A/B/C class labels for JNLI).

</details>
