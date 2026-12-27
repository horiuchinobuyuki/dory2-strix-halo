# d2s · Dory 2.0 on AMD Strix Halo

[English](README.md) · [ベンチマーク](BENCHMARKS.ja.md) · [NVIDIA CUDA 版 (d2c)](https://github.com/horiuchinobuyuki/dory2-cuda/blob/main/README.ja.md)

**d2s** は AMD Strix Halo（Ryzen AI Max+ 395 / Radeon 8060S、`gfx1151`）向けの [NVIDIA Nemotron Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) 用 C++20/HIP 推論・LoRA 学習エンジンです。`d2s-server` は CLI 生成と Continuous Batching 対応の OpenAI 互換 HTTP API を提供し、`d2s-train` は LoRA アダプターの学習（SFT、KL 正則化付き SFT、DPO）を行います。どちらも実行時に Python ランタイムを必要としません。

Dory 2.0 はモデル中央の共有ブロックをトークンごとに K 回（`K=1..4`）反復適用します。d2s は既定でロード時にメモリ上でアダマール変換付きの5ビット重み量子化（`Q5H`、スケール込み 5.25 bit/weight）を行い、8ビット `last_loop` KV キャッシュ（`Q8`）と INT8 プレフィル行列積を使用します（元の BF16 チェックポイントは変更しません）。

![d2s の速度と精度ベンチマーク](benchmarks/overview.svg)

- **単発・高並列の推論速度**（Radeon 8060S、`gfx1151`）: K=2 の既定構成（`d2s Q5H`）で **59.58 tok/s・TTFT 1,380 ms**（`llama.cpp Q5_K_M` 比でデコード **1.99倍**・TTFT **5.2倍高速**、`vLLM BF16` 比でデコード **3.24倍**・TTFT **3.4倍高速**。BF16 同士でも `d2s BF16` は `vLLM BF16` の **1.34倍**、`llama.cpp BF16` の **1.68倍**）。Continuous Batching により32並列で総出力 **130.99 tok/s**（`K=1..4` 混在の8並列で **81.48 tok/s**）まで伸び、プレフィックスキャッシュにより 16K Split-K の2回目以降の TTFT は **276〜311 ms**（**15.3〜19.8倍**）に短縮します。
- **エンジン間一致と複数シード精度検証**: エンジン横断の60問（JCommonsenseQA 40問 + GSM8K 20問）の貪欲デコードでは、BF16 の3エンジンすべてが全60問で正誤まで一致（**52/60問**、**86.7%**）し、5ビット量子化の2エンジンもともに **53/60問**（**88.3%**）、Thinking 有効の JNLI 均衡正解率も **54.5〜59.3%** に収まりました。さらに `d2s Q5H` の `K=1..4` 拡張評価では、短文400問で **74.8% → 87.8%**、Thinking JNLI（各 K 480回答）で **67.1% → 71.9%**、LongBench 200問の F1 で **53.3% → 58.6%** と K に応じた改善を確認しています。

## K=2 での推論性能

GMKtec EVO-X2（Ryzen AI Max+ 395、Radeon 8060S `gfx1151`、ROCm 7.1）1台で、入力 4,096・出力 256 トークン（貪欲デコード）の単一リクエストを3回測定した中央値です（完了時間の短い順）。BF16 構成は BF16 `per_loop` KV キャッシュ、量子化構成は8ビット `last_loop` KV キャッシュを使用しています。

| エンジンと重み | KV キャッシュ | TTFT | デコード | 完了時間 | 短文60問（貪欲 / サンプリング） | JNLI Thinking（32問） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| d2s Q5H（既定） | Q8 `last_loop` | **1,380 ms** | **59.58 tok/s** | **5.66 s** | **53/60** / 49/60 | 18/32 (56.6%) |
| d2s BF16 | BF16 `per_loop` | 1,764 ms | 24.69 tok/s | 12.09 s | 52/60 / 50/60 | 20/32 (57.4%) |
| llama.cpp Q5_K_M | Q8_0 `last_loop` | 7,186 ms | 29.98 tok/s | 15.78 s | **53/60** / **51/60** | **21/32 (59.3%)** |
| vLLM BF16¹ | BF16 `per_loop` | 4,754 ms | 18.40 tok/s | 18.62 s | 52/60 / 49/60 | 20/32 (54.5%) |
| llama.cpp BF16 | BF16 `per_loop` | 6,753 ms | 14.70 tok/s | 24.21 s | 52/60 / 50/60 | **21/32** (56.4%) |

¹ Dory 2 対応パッチ（[PR #69214](https://github.com/vllm-project/vllm/pull/69214)）を適用した ROCm 版 `vLLM 0.36.0+rocm101` は汎用 `--quantization` 指定を受け付けないため BF16 で測定しています。JNLI 列の括弧内は3クラスの均衡正解率です。60問・32問の単回サンプリングにおける数問の差は乱数変動の範囲内です。[拡張精度評価・並列スケーリング・プレフィックスキャッシュ・投機的デコード・再現手順の詳細](BENCHMARKS.ja.md)

## 長文のループ設定

Split-K プレフィル（`--prefill-loops`）は、入力の末尾256トークンより前の区間を少ないループ回数で処理し、末尾256トークンとデコードを指定の `K` で実行します（重みと KV キャッシュは既定の Q5H と Q8 `last_loop`）。先頭区間の Attention KV は `K_prefix` 周時点の表現で固定され後から再計算されないため、**最適な設定は用途（単発の要約・抽出か多段検索か、入力長、キャッシュヒット率）によって異なります。実運用前に手元のプロンプトで `K=2`・`K=1→4`・`K=2→4`・`K=4` を比較測定して選んでください**:

- **全区間 `K=2`（既定）**: デコードが高速（16K で **55.3 tok/s**、TTFT **5.95 秒**）で、LongBench 200問の貪欲 F1 は **56.29%**。
- **`K=2→4`（`--loops 4 --prefill-loops 2`）**: 全区間 K=4 に比べて 16K TTFT を **38% 短縮**（**9.83 秒 → 6.07 秒**、デコード **34.7 tok/s**）しつつ、200問の貪欲 F1 は **56.87%**（全区間 K=4 の **58.62%** に対し対応あり95%信頼区間 `[−4.09, +0.26]`）。
- **`K=1→4`（`--loops 4 --prefill-loops 1`）**: 16K TTFT を **57% 短縮**（**4.18 秒**）。200問 F1 は貪欲 **54.35%**（サンプリング **55.40%**）で、本文の多段検索よりも初回応答速度を優先したい用途に向きます。

プレフィックスキャッシュ有効時は、共通先頭区間のヒットにより 16K TTFT が **311 ms**（`K=2→4`、**19.8倍**）および **276 ms**（`K=1→4`、**15.3倍**）まで短縮します（[詳細](BENCHMARKS.ja.md#長文のプレフィルとデコード)）。[ビルド](#ビルド)と[モデルの取得](#cli)を済ませたら、`d2s-server` で以下のように Split-K を指定できます（`--prefill-loops` に `1` または `2` を選び、`--loops 4` またはリクエストごとの `"num_loops": 4` を組み合わせます）。

```sh
./build/d2s-server serve "$MODEL" --ctx 65536 --max-seqs 4 \
  --weight-quant q5h --kv-quant q8 --kv-mode last_loop \
  --loops 4 --prefill-loops 2 --prefill-tail-tokens 256
```

入力が256トークン以下なら全区間が K=4 になり、末尾256トークンより前の共通部分はプレフィックスキャッシュで再利用されます。さらに長いコンテキストで KV メモリを抑える場合は `--kv-quant q4h`（アダマール回転付き4ビット KV キャッシュ）を指定できます。`q4h` と `--kv-top-blocks 64` を併用するとデコード時に近似ブロックスパースアテンションが有効になります（プレフィックスキャッシュは無効になり、出力が変化する場合があります）。

## ビルド

Linux x86-64（Ubuntu 26.04.1）、ROCm 7.1、AMD Ryzen AI Max+ 395（`gfx1151`）で動作確認しています。HIP コンパイラ、`hipBLASLt` の開発用ファイル、C++20 コンパイラ、CMake 3.24 以上、Ninja が必要です。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DD2S_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

## CLI

Hugging Face CLI で BF16 チェックポイントを取得します。手元にある場合は `MODEL` にそのディレクトリを指定してください。

```sh
export MODEL="$HOME/models/dory2-bf16"
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir "$MODEL"
./build/d2s-server generate "$MODEL" --prompt '日本の首都を一言で教えてください。' --max-tokens 32
```

## OpenAI 互換 API

> **実験用です。インターネットには公開しないでください。** この推論サーバーは `127.0.0.1` のみで待ち受け、認証と TLS はありません。ポート転送やトンネル経由の公開も避けてください。

```sh
./build/d2s-server serve "$MODEL"
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NVIDIA-Nemotron-Labs-Dory2.0-4B","messages":[{"role":"user","content":"日本の首都は？"}],"num_loops":2,"max_tokens":32}'
```

チャットではリクエストごとに `num_loops`（1〜4、連続バッチ内での混在可）、`enable_thinking`、`lora_adapter`、`stream`（SSE ストリーミング）を指定できます。`GET /v1/models`、`POST /v1/completions`、`GET /health` にも対応し、`Origin` ヘッダー付きのリクエストは拒否します。並列時のプレフィル分割や `--loop-draft` では単独実行と出力が分岐する場合があります（[出力一致の検証結果](BENCHMARKS.ja.md#同時リクエスト数とスループット)）。

## LoRA によるファインチューニング

> **実験段階の機能です。** 学習は系列長、パッキング、損失関数、勾配累積、2台間同期の組み合わせが多岐にわたり、未検出のバグが残っている可能性があります。長時間の学習を始める前に `tests/training/smoke.sh` と小規模データで損失の推移および未学習サンプルでの応答を確認してください。

`d2s-train` は BF16 のベースモデルを固定し、教師ありファインチューニング（`train-sft`。`--kl-beta` によるベースモデルとの KL 正則化や `--pack` による文書境界マスク付きパッキングに対応）または直接選好最適化（`train-dpo`。`--bs` はペア数）で LoRA アダプターを学習します。出力は `d2s-server --lora NAME=DIR` でそのまま読み込める Hugging Face PEFT 形式（`adapter_model.safetensors` + `adapter_config.json`）です。

[SFT の JSONL サンプル](tests/training/sft.jsonl)は `messages` または `prompt` と `completion`（既定ではアシスタント応答のみ損失を計算）、[DPO の JSONL サンプル](tests/training/dpo.jsonl)は `prompt`・`chosen`・`rejected` を使用します。

```sh
mkdir -p output
./build/d2s-train -m "$MODEL" --mode train-sft --data tests/training/sft.jsonl \
  --loops 2 --rank 16 --alpha 32 --bs 1 --seq 1024 --steps 10 --save-lora output/sft

./build/d2s-train -m "$MODEL" --mode train-dpo --data tests/training/dpo.jsonl --precompute-ref \
  --loops 2 --rank 16 --alpha 32 --bs 1 --seq 1024 --steps 10 --dpo-beta 0.1 --save-lora output/dpo

./build/d2s-server serve "$MODEL" --lora sft=output/sft --lora dpo=output/dpo
```

推論時はリクエスト JSON に `"lora_adapter": "sft"` または `"dpo"` を指定します。`--resume-lora` が復元するのはアダプター重みのみで、オプティマイザー状態とデータ読み取り位置は先頭から再開します。2台データ並列学習（`--dp-rank 0|1 --dp-host <rank0-ipv4>`）の TCP 通信（既定 `127.0.0.1:29500`）には認証・暗号化がないため、隔離された閉域ネットワークでのみ使用し、外部に公開しないでください。

## 主要オプション

| オプション | 既定値 | 用途 |
| --- | --- | --- |
| `--weight-quant` | `q5h` | 重み形式 (`q5h`, `q5h_hq`, `q8`, `bf16`) |
| `--kv-quant` | `q8` | KV キャッシュのデータ型 (`q8`, `q4h`, `bf16`) |
| `--kv-mode` | `last_loop` | 最終ループのみ保持。`per_loop` は各ループで独立に保持 |
| `--ctx` | `16384` | `serve` での入出力合計の最大トークン数（`generate` は `4096`） |
| `--max-seqs` | `16` | `serve` の同時処理スロット数（`generate` は1に固定） |
| `--loops` | `2` | 既定のループ回数（`1..4`。API リクエストの `num_loops` で上書き可） |
| `--prefill-loops` | 無効 (`0`) | 末尾 `--prefill-tail-tokens`（既定 `256`）より前に適用する Split-K ループ回数 |
| `--no-prefix-cache` | 無効 | `serve` の 2,048 MiB プレフィックスキャッシュを無効化（`generate` は `--prefix-cache` で有効化） |
| `--prompt-lookup` | 無効 | 入力・生成系列の 3-gram を参照する投機的デコード |
| `--loop-draft` | 無効 | K=1 をドラフトに使う自己投機的デコード（厳密な出力一致が必要な場合は無効推奨） |
| `--kv-top-blocks` | 無効 (`0`) | 近似ブロックスパースアテンション（`--kv-quant q4h` 必須・プレフィックスキャッシュ無効） |

Radeon 8060S 上での入力 4,096 トークン・K=2 単一リクエスト測定時、Linux の `mem_info_vram_used`（ドライバー予約を含むデバイス全体の統合メモリ VRAM 計上値）のピークは、既定構成（`Q5H + Q8`）で **8.02 GiB**、BF16（重み・KV ともに BF16、`per_loop`）で **10.53 GiB** でした。

## 動作確認

GPU が空いている状態で実行してください。各スクリプトは検証用のローカルプロセスを一時起動します。

```sh
tests/bench-local.sh "$MODEL"
tests/smoke-http.sh "$MODEL"
MODEL="$MODEL" bash tests/training/smoke.sh
```

## ライセンス

コードは [MIT License](LICENSE) です。モデルの重みと評価データセットはそれぞれの配布元ライセンスに従って別途提供されています。
