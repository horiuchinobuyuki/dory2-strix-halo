# d2s のベンチマーク

[English](BENCHMARKS.md) · [README](README.ja.md)

各推論エンジンは GMKtec EVO-X2（AMD Ryzen AI Max+ 395、Radeon 8060S `gfx1151`、Ubuntu 26.04.1、ROCm / HIP 7.1）1台上で実行しています。速度測定とエンジン横断比較は同一の1台で順番に起動して計測し、複数シードの拡張精度評価の一部に同型機をもう1台使用しました（1リクエストを2台に分散する構成は使っていません）。

![d2s の速度と精度ベンチマーク](benchmarks/overview.svg)

## 長文のプレフィルとデコード

**入力 16,384 トークンにおいて、プレフィルの先頭区間を K=4 から K=2 に変更すると TTFT は 38% 短縮（9.83 秒 → 6.07 秒）し、先頭 K=1 では 57% 短縮（4.18 秒）しました。** 末尾256トークンとデコードを K=4 に保った場合、LongBench 200問の貪欲デコード F1 は `K=2→4` で **56.87%**（全区間 K=4 の **58.62%** に対する対応あり95%信頼区間 `[−4.09, +0.26]`）、`K=1→4` で **54.35%**（サンプリングでは **55.40%**）でした。

全行とも重みは Q5H、KV キャッシュは Q8、保持方式は `last_loop` です。先頭 K はプレフィルの末尾256トークンを除く区間に適用し、末尾・デコード K は末尾256トークンと生成ステップに適用します。

| 先頭 K | 末尾・デコード K | TTFT 4K (ms) | 4K (tok/s) | TTFT 16K (ms) | 16K (tok/s) | 200問 完全一致 | 貪欲 F1 | K=4 との差（95% CI） | サンプリング F1（2×） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | **869** | **86.94** | **4,029** | **79.69** | 66/200 (33.0%) | 53.26% | −5.36 [−10.09, −0.77] | 52.29% |
| 2 | 2 | 1,365 | 60.50 | 5,949 | 55.30 | 73/200 (36.5%) | 56.29% | −2.33 [−5.33, +0.62] | 55.58% |
| 3 | 3 | 1,815 | 46.18 | 7,879 | 42.79 | 73/200 (36.5%) | 57.51% | −1.11 [−2.92, +0.34] | 56.24% |
| 4 | 4 | 2,258 | 37.55 | 9,829 | 34.60 | **75/200 (37.5%)** | **58.62%** | — | **58.09%** |
| 1 | 4 | 1,051 | 37.45 | 4,177 | 34.83 | 69/200 (34.5%) | 54.35% | −4.27 [−7.67, −1.05] | 55.40% |
| 2 | 4 | 1,468 | 37.43 | 6,065 | 34.68 | 72/200 (36.0%) | 56.87% | −1.75 [−4.09, +0.26] | 56.49% |

先頭区間の KV キャッシュは `先頭 K` 周時点の表現で固定され末尾の K=4 では再計算されないため、文書全体の多段検索を要するタスクと単発抽出・高キャッシュヒット率のワークロードとでは有利な設定が変わります。用途に応じたプロンプトで実測して選択してください。

速度測定にはプレフィックスキャッシュ無効で 4,096 または 16,384 トークンの色名系列を使用しました。精度評価には LongBench の HotpotQA と Qasper 各100問（Thinking 無効、最大8並列、出力上限 4,096 トークン）を使用し、貪欲デコード1回とサンプリング2回（`temperature=1.0, top_p=0.95`）について英字の大小・句読点・冠詞・空白を正規化した上で参照解答中の最高点（完全一致とトークン F1）を集計しています。95%信頼区間は問題 ID 単位の対応ありブートストラップ（10,000回復元抽出）による値です。

[速度の実測値](benchmarks/speed.csv) · [200問・複数シード採点結果](benchmarks/depth.csv) · [シード別集計](benchmarks/depth-summary.csv) · [初回100問サブセット](benchmarks/long.csv)

<details>
<summary>データセット別の内訳（HotpotQA 100問・Qasper 100問および初回100問サブセット）</summary>

| 先頭 → 末尾・デコード | HotpotQA 100問（貪欲 F1） | Qasper 100問（貪欲 F1） | 200問 完全一致 | 初回100問（貪欲 F1） | 初回100問 K=4 差（95% CI） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 → 1 | 63.40% | 43.12% | 66/200 | 52.06% | −4.13 [−11.08, +2.74] |
| 2 → 2 | 65.77% | 46.81% | 73/200 | 55.33% | −0.85 [−5.75, +4.01] |
| 3 → 3 | 67.29% | 47.73% | 73/200 | 54.89% | −1.30 [−4.14, +1.02] |
| 4 → 4 | **68.32%** | **48.92%** | **75/200** | **56.18%** | — |
| 1 → 4 | 62.75% | 45.94% | 69/200 | 52.73% | −3.45 [−8.90, +1.76] |
| 2 → 4 | 67.69% | 46.04% | 72/200 | 55.26% | −0.92 [−2.92, +0.72] |

初回100問サブセット（[long.csv](benchmarks/long.csv)、HotpotQA・Qasper 各50問、入力 1,908〜17,572 トークン、全600回答が上限 4,096 トークン未満で完了）は200問評価の前半に含まれるため、両表の数値を合算しないでください。

</details>

## K=2 での推論エンジン比較

入力 4,096 トークンの BF16・`per_loop` 比較では、`d2s BF16` は `vLLM BF16` に比べて TTFT を **63% 短縮**（1,764 ms vs 4,754 ms）・デコードを **1.34倍** 高速化し、`llama.cpp BF16`（6,753 ms）に対しては TTFT を **74% 短縮**・デコードを **1.68倍** 高速化しました。5ビット量子化重み＋8ビット `last_loop` KV キャッシュ同士では、既定の `d2s Q5H` が `llama.cpp Q5_K_M` の **1.99倍** のデコード速度・**5.2倍高速**な TTFT となり、256トークン完了時間を **15.78 秒から 5.66 秒** に短縮しました。

| エンジン | 重み | KV キャッシュ | TTFT | デコード | 完了時間 | デバイスピーク |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| d2s | Q5H（既定） | Q8 `last_loop` | **1,380 ms** | **59.58 tok/s** | **5.66 s** | 8.02 GiB |
| d2s | BF16 | BF16 `per_loop` | 1,764 ms | 24.69 tok/s | 12.09 s | 10.53 GiB |
| llama.cpp | Q5_K_M | Q8_0 `last_loop` | 7,186 ms | 29.98 tok/s | 15.78 s | **3.43 GiB** |
| vLLM | BF16 | BF16 `per_loop` | 4,754 ms | 18.40 tok/s | 18.62 s | 45.35 GiB |
| llama.cpp | BF16 | BF16 `per_loop` | 6,753 ms | 14.70 tok/s | 24.21 s | 7.78 GiB |

- すべての行は同一の Radeon 8060S GPU 上で1プロセスずつ順番に測定しています。`per_loop` はループごとに独立した KV キャッシュを持ち、`last_loop` は最終ループの KV だけを保持します。
- 速度はローカルの `/v1/completions` でウォームアップ後に単一リクエストを3回測定した中央値です（色名系列から貪欲デコードで256トークン生成。プロセス起動とモデル読み込みは除外）。TTFT は送信から最初の空でないテキスト受信まで、デコード速度は最初と最後のテキスト受信間隔で255を割った値です。
- プレフィックスキャッシュ、投機的デコード、W4A4 プレフィル、LoRA は無効です（`d2s Q5H` は既定の INT8 プレフィル行列積を使用）。
- `デバイスピーク` はリクエスト実行中に 200 ms 間隔でサンプリングした Linux `mem_info_vram_used` の最大値です。統合メモリの Strix Halo ではドライバーや KV プール事前確保（vLLM など）を含むデバイス全体の VRAM 計上値となるため、プロセスの最小必要メモリ量を表すものではありません。
- vLLM は ROCm 版 `0.36.0+rocm101` に [Dory 2 対応パッチ（PR #69214）](https://github.com/vllm-project/vllm/pull/69214)を適用した環境（`gfx1151` では Triton ページドアテンションを使用。汎用 `--quantization` 指定はローダー側で拒否）で、llama.cpp は [HIP 対応コミット](https://github.com/shan18/llama.cpp/commit/957aeb2e512bf105175ef5992d61d4e1842c9755)と公式 BF16 GGUF（および `Q5_K_M` 量子化版）で測定しています。[速度 CSV](benchmarks/engines.csv)

## エンジン間精度検証と K=1..4 スケーリング

### K=2 でのエンジン横断チェック

Thinking 無効の短文60問（JCommonsenseQA 40問の選択肢一致 + GSM8K 20問の最終数値一致、8並列、出力上限 4,096 トークン、貪欲デコード1回と `temperature=1.0, top_p=0.95` のサンプリング1回）および Thinking 有効の JNLI 32問（各問1回サンプリング、推論過程込み上限 8,192 トークン、推論除去後の A/B/C 1文字を採点し未回答は不正解）でエンジン間の整合性を検証しました。

BF16・貪欲デコードでは、`d2s`・`vLLM`・`llama.cpp` の3エンジンすべてが **同じ52問に正解し、同じ8問で不正解** となりました。JNLI 32問（含意 A: 7問、矛盾 B: 7問、中立 C: 18問。すべて C と答えると 18/32 問となり、少数クラスは1問で再現率が 14.3 ポイント変動）では、3クラス均衡正解率は **54.50〜59.26%** の範囲に収まりました。

| 構成 | 短文60問（貪欲） | 短文60問（サンプリング） | JNLI 正解数 | JNLI A / B / C | JNLI 均衡正解率 | JNLI 上限到達 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d2s Q5H + Q8 | **53/60 (88.3%)** | 49/60 (81.7%)¹ | 18/32 | 5/7 · 3/7 · 10/18 | 56.61% | 7 |
| d2s BF16 | 52/60 (86.7%) | 50/60 (83.3%) | 20/32 | 5/7 · 2/7 · 13/18 | 57.41% | 2 |
| llama.cpp Q5_K_M + Q8_0 | **53/60 (88.3%)** | **51/60 (85.0%)** | **21/32** | 4/7 · 3/7 · 14/18 | **59.26%** | 3 |
| vLLM BF16 | 52/60 (86.7%) | 49/60 (81.7%) | 20/32 | 4/7 · 2/7 · 14/18 | 54.50% | 5 |
| llama.cpp BF16 | 52/60 (86.7%) | 50/60 (83.3%) | **21/32** | 5/7 · 1/7 · 15/18 | 56.35% | **1** |

¹ `d2s Q5H` のサンプリングでは GSM8K の1問が出力上限 4,096 トークンに達して不正解となりました。[貪欲 CSV](benchmarks/greedy.csv) · [サンプリング CSV](benchmarks/sampling.csv) · [JNLI CSV](benchmarks/jnli.csv)

### d2s Q5H における K=1..4 の拡張評価

少問数のエンジン間チェックとは別に、既定の `d2s Q5H`（Q8 KV、`last_loop`）でループ回数 `K=1..4` の効果を検証するため、Thinking 無効の短文400問（JCommonsenseQA 200問 + GSM8K 200問、貪欲1回・サンプリング1回）と、Thinking 有効の JNLI 160問×完全完走3シード（各 K 480回答、出力上限 8,192 トークン）を測定しました。K を 1 から 3〜4 に増やすと、短文400問の貪欲正答率は **74.75% → 87.75%**、JNLI 正答率は **67.08% → 71.88%** に向上すると同時に、JNLI の平均 Thinking 生成長が **4,156 → 2,503 トークン** に短縮し、上限到達件数も 54 件から 12〜14 件に減少しました。

| K | JCQA 200問（貪欲 / サンプリング） | GSM8K 200問（貪欲 / サンプリング） | 400問合計（貪欲 / サンプリング） | JNLI 480回答（Thinking） | JNLI 均衡正解率 | JNLI 平均生成長 / 上限到達 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 138 / 123 (69.0% / 61.5%) | 161 / 157 (80.5% / 78.5%) | 74.75% / 70.00% | 322/480 (67.08%) | 63.14% | 4,156.1 / 54 |
| 2 | 158 / 152 (79.0% / 76.0%) | 182 / 181 (91.0% / **90.5%**) | 85.00% / 83.25% | 334/480 (69.58%) | 67.27% | 3,218.9 / 27 |
| 3 | 163 / 153 (81.5% / 76.5%) | 185 / 181 (92.5% / **90.5%**) | 87.00% / 83.50% | **345/480 (71.88%)** | **69.05%** | 2,593.7 / **12** |
| 4 | **165 / 155 (82.5% / 77.5%)** | **186 / 181 (93.0% / 90.5%)** | **87.75% / 84.00%** | 344/480 (71.67%) | 68.87% | **2,503.3** / 14 |

### Thinking 有効時の AIME 動作確認

AIME 2025（5問）・AIME 2026（5問）の計10問（Thinking 有効、`temperature=1.0, top_p=0.95`、思考込み上限 32,768 トークン、最終解答の整数を採点）では、`d2s BF16`（`per_loop`）と `d2s Q5H`（`last_loop`）のどちらも K=2 で AIME 2025 が **2/5**、AIME 2026 が **4/5**（計 **6/10**、うち 4/10 問が最終解答前に 32,768 トークン上限到達）でした。同じ10問の `d2s Q5H` における `K=1..4` の正解数は **7、6、6、7問** で、K=2 で上限を 65,536 トークン（並列数を10から5に変更）に広げると上限到達は4件から1件に減り、正解数は6問でした。各年5問（1問20ポイント）の小標本のため、公式全問スコアとの優劣比較ではなく長尺 Thinking 生成の動作確認として掲載しています。

[AIME BF16 CSV](benchmarks/aime-bf16.csv) · [AIME Q5H CSV](benchmarks/aime-q5h.csv) · [シード別集計 CSV](benchmarks/depth-summary.csv)

## 同時リクエスト数とスループット

`d2s-server` を最大32スロット（`Q5H`、Q8 `last_loop`、`K=2`、プレフィックスキャッシュ・投機的デコード・LoRA 無効）で起動し、`C` 個の並列クライアントから長さ 4,096 トークンの合成入力4種を巡回送信して各 256 トークンの貪欲デコードを測定しました（各クライアントは完了直後に次を送信。`8 (Mixed K=1..4)` はリクエストごとに `K=1..4` を巡回指定）。

![d2s の並列スループットと TTFT レイテンシ](benchmarks/scaling.svg)

| 同時接続 (C) | 件数 | 総出力スループット (tok/s) | TTFT 中央値 / P95 (ms) | TPOT 中央値 / P95 (ms) | 単独実行とのテキスト一致 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 45.07 | **1,384 / 1,386** | **16.8 / 17.0** | 4/4 |
| 2 | 4 | 56.70 | 2,121 / 2,833 | 27.1 / 29.8 | 3/4 |
| 4 | 8 | 81.81 | 2,904 / 5,755 | 37.7 / 43.2 | 5/8 |
| 8 | 16 | 105.05 | 2,942 / 11,652 | 64.5 / 70.1 | 8/16 |
| 16 | 32 | 122.86 | 2,948 / 22,091 | 117.6 / 122.9 | 16/32 |
| 32 | 64 | **130.99** | 3,026 / 43,348 | 227.1 / 231.1 | 32/64 |
| 8 (Mixed K=1..4) | 16 | 81.48 | 4,038 / 13,672 | 81.8 / 93.6 | 13/16 |

`総出力スループット` はプレフィルと待機時間を含む全経過時間で総生成トークン数を割った実時間スループット、TPOT は各応答の最初と最後のテキスト受信間隔を255で割った値です（試行数の少ない行では nearest-rank 法の P95 は最大値と一致します）。

**プレフィルチャンク長と並列時の出力一致。** 通常の EOS 終了を有効にした `C=8` の再検証では、単独実行（`C=1`）との完全一致は K=2 固定で `8/16` 件、Mixed-K で `12/16` 件でした。既定ではデコード中のスロットがある間、デコード遅延を抑えるためプレフィルのチャンク長が `4096` から `2048` に切り替わります。`--prefill-chunk 4096 --idle-prefill-chunk 4096` でチャンク長を固定した再測定では、試験した4入力すべてにおいて K=2 固定・Mixed `K=1..4` ともに **16/16 件** が単独実行と完全一致しました（[natural.json](benchmarks/serving/natural.json)）。

## Split-K とプレフィックスキャッシュ

入力 16,384 トークンのプロンプト3種をそれぞれ2回連続で送信しました（同時実行数1、`Q5H`、Q8 `last_loop`、末尾256トークンと128トークンのデコードは K=4）。2回目（Warm）は先頭 16,064 トークンをキャッシュから再利用し、全組で初回と同一の生成テキストが得られました。

| スケジュール | 初回 TTFT（中央値） | キャッシュヒット TTFT（中央値） | 高速化倍率 | 初回とのテキスト一致 |
| --- | ---: | ---: | ---: | ---: |
| `K=1 → 4` | **4,229.8 ms** | **276.4 ms** | 15.3× | **3/3** |
| `K=2 → 4` | 6,160.3 ms | 311.2 ms | **19.8×** | **3/3** |

## 投機的デコード

`--prompt-lookup` と `--loop-draft` はどちらも既定で無効です。同時実行数1（`Q5H`、Q8 `last_loop`）で4種類の短文タスク（コード 14 トークン、JSON 396、算数 23、QA 20）から各 128 トークンを貪欲デコードで生成しました。`合計速度比` は4タスク合計の所要時間比、`通常 EOS 一致` はストリーミング無効・通常の EOS 終了ありで各プロンプトを2回ずつ再測定した一致件数です。

| オプション | K | 合計速度比 | デコード中央値 | 候補トークン受理率 | コード / JSON / 算数 / QA | 固定長一致 | 通常 EOS 一致 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `--loop-draft` | 2 | **1.21×** | **77.0 tok/s** | 401/415 (96.6%) | 1.28× / 1.23× / 1.27× / 1.10× | 3/4 | 6/8 |
| `--loop-draft` | 4 | **1.46×** | 61.8 tok/s | 394/445 (88.5%) | 1.62× / 1.54× / 1.60× / 1.16× | 3/4 | 6/8 |
| `--prompt-lookup` | 2 | 1.17× | 61.8 tok/s | 111/321 (34.6%) | 0.99× / **2.82×** / 0.91× / 1.00× | **4/4** | **8/8** |
| `--prompt-lookup` | 4 | 1.15× | 37.1 tok/s | 113/398 (28.4%) | 0.99× / **2.81×** / 0.91× / 0.94× | **4/4** | **8/8** |

`--loop-draft` の複数トークン一括検証では K=2・K=4 ともに QA タスクで1トークンずつの通常デコードと系列が分岐した一方、`--prompt-lookup` は通常 EOS の全 **16/16 回**（K=2 で `8/8`、K=4 で `8/8`）で完全一致し、構造化 JSON 生成を **2.8倍** 加速しました。出力の厳密な再現性が必要な場合は `--loop-draft` を無効のまま使用してください。[サービング測定ログ](benchmarks/serving/)

## 再現手順

リポジトリ直下で Python 3.12 以降の標準ライブラリのみを使って、コミット済み全 CSV の整合性検証・本文中の全集計値の出力・SVG グラフ2枚の再生成を実行できます（アサーションを有効にするため `-O` なしで実行してください。GPU やモデルファイルは不要です）。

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
<summary>データセット準備と d2s の速度・サービング・K=1..4 拡張測定コマンド</summary>

[README の手順](README.ja.md#ビルド)に従って HIP 有効で `d2s` をビルドし、`MODEL` に [公式 BF16 チェックポイント](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be)を指定します。問題本文・正解データ・生成テキストをリポジトリ外に保つため、外部の作業ディレクトリで実行します（`benchmarks/run.py` は `127.0.0.1:38472` で一時的な `d2s-server` を起動し、再実行時は完了済み項目をスキップします。Linux の `mem_info_vram_used` を参照する場合は `card0` が Radeon 8060S であることを事前に確認してください）。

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

# d2s 単体の速度・LongBench 100問・AIME・JNLI 32問
scoring/bin/python "$B/run.py" speed long aime-bf16 aime-q5h
scoring/bin/python "$B/score.py" speed long aime-bf16 aime-q5h
scoring/bin/python "$B/jnli.py" d2s-bf16 d2s-q5h

# 並列処理・Split-K プレフィックスキャッシュ・投機的デコード・通常 EOS 再検証
scoring/bin/python "$B/serving.py"
scoring/bin/python "$B/recheck.py"
scoring/bin/python "$B/serve_summary.py" report

# K=1..4 複数シード拡張評価（作業ディレクトリに STOP_NIGHT を作成するとグループ境界で安全に停止）
scoring/bin/python "$B/night.py" short
scoring/bin/python "$B/night.py" long
scoring/bin/python "$B/score_night.py"
```

[versions.json](benchmarks/versions.json) で各データセットの取得リビジョンを、[samples.json](benchmarks/samples.json) と [night-samples.json](benchmarks/night-samples.json) で評価プロンプトの SHA-256 ハッシュを固定しています（`SHA-256("dory2-v1/{task}/{split}/{id}")` 順、LongBench は 85,000 文字超を除外）。`depth-summary.csv` の `14` / `24` は先頭 `K=1` / `2`・末尾およびデコード `K=4`、末尾の `0..9` はサンプリング反復番号、`greedy` は `-1` を表します。

</details>

<details>
<summary>llama.cpp（HIP）と vLLM（ROCm）のビルドおよびエンジン横断評価</summary>

同じ外部作業ディレクトリ（`$HOME/d2s-bench`）に [NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) を `dory.gguf` として配置し、HIP 版 `llama.cpp`（`gfx1151`）のビルドと `Q5_K_M` 量子化、および Dory 2 パッチ適用済み ROCm 版 `vLLM 0.36.0+rocm101` の環境構築（[setup-vllm.sh](benchmarks/setup-vllm.sh)、Ubuntu 26.04 / Python 3.14 向け）を行います。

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
<summary>評価データセットの出典</summary>

問題と参照解答は各配布元の条件に従って取得します: [JGLUE](https://github.com/yahoojapan/JGLUE)、[GSM8K](https://huggingface.co/datasets/openai/gsm8k)、[LongBench](https://huggingface.co/datasets/THUDM/LongBench)、[AIME 2025](https://huggingface.co/datasets/math-ai/aime25)、[AIME 2026](https://huggingface.co/datasets/math-ai/aime26)（固定コミットは [versions.json](benchmarks/versions.json) を参照）。リポジトリ内の CSV には問題 ID・ハッシュ・シード・トークン数・採点結果（JNLI は A/B/C ラベルを含む）のみを収録しています。

</details>
