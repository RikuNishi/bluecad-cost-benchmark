# 推論コスト測定結果（INFER_COST_RESULTS）

BlueCAD 推論コスト実験の検証済み結果。測定は 2026-12-14〜15 に Colab L4 で実施し、本書の数値はすべて `results/infer_cost/` の測定ファイルから再計算した。

## 要約

- 全 126 ブロック（7 条件 × 3 タスク × 2 モード × 3 反復）が complete で、per-query 行からの再計算は保存済みサマリと一致した。
- 精度・レイテンシのフロンティアはエンコーダ側にある。EG2 partial（InfoNCE）は cache 時 111 ms 前後で 0.790 / 0.784 / 0.952、SigLIP 2 partial は 15 ms 前後で 0.766 / 0.736 / 0.939。Qwen は 354〜584 ms（cache）で エンコーダを上回る精度を示さない。
- キャッシュ高速化は Task 2 のエンコーダで最大 4.31×。Qwen では vision 計算だけが省けるため Task 2 でも 約1.31× にとどまる。
- cache/nocache の精度差は最大 0.006。予測反転は BF16 のバッチ形状ノイズによる近接同点の揺れで、構造面の等価性（input_ids・grid・手動 decode と generate の一致）は 1.0 だった。
- Qwen FT は Task 1 系を改善する一方 Task 2 文字生成が崩壊し、学習準備コスト 35,112 秒を時間面で回収する損益分岐は 実用域にない（後述）。

## 1. 手法

- 条件: SigLIP 2 frozen、EmbeddingGemma 2（EG2）frozen、EG2 partial（BCE）、Qwen3-VL-8B zero-shot（ZS）、Qwen QLoRA FT を主条件とし、EG2 partial（InfoNCE）と SigLIP 2 partial を補助条件とした。
- 同一 GPU（NVIDIA L4）、batch size 1（1 クエリ）、ウォームアップ 20 クエリ除外、全 1,000 問 × 3 反復。チェックポイントは seed 0 のみ（Qwen LoRA 学習 seed は 13）。学習 seed のばらつきは本実験の対象外である。
- nocache: クエリの全画像（Task 1 系 2 枚、Task 2 は 5 枚）を 読込・前処理・エンコードして回答までを End-to-End 計測した。
- cache: 候補レンダリング 2,555 種を事前計算した。エンコーダは 候補特徴を GPU 常駐させ図面 1 枚だけをエンコードする。Qwen は候補の vision embedding（image_embeds と DeepStack 特徴）を 事前計算し、図面の vision 計算と LLM prefill 全体・decode は 毎クエリ実行する。すなわち Qwen cache が省くのは候補画像の vision tower 計算のみである。
- 指標: 全問題分母の精度、回答内精度、回答率、レイテンシ平均・P50・P95、スループット、ピーク VRAM、NVML 電力積分による J/query（gross/net）。本書の条件別値は 3 反復・3,000 クエリのプール値である。
- 累積コストは `総GPU秒(N) = 準備コスト + N × 平均レイテンシ`。準備コストは学習コスト + プール/キャッシュ構築とし、nocache では構築分を含めない。モデルロード時間は推論時間・準備コストの双方から分離して記録した。論文規約（36,366 枚抽出を含む）の準備コストは 参考値として併記する。

## 2. 検証

- 取得ファイル: `infer_cost_summary.csv` 126 行、`infer_cost_preparation.csv` 9 行、`costs.jsonl` 177 行、per_query.csv 126 件、summary.json 126 件。各 per_query.csv は 1,000 行だった。
- per-query 行から精度・回答率・レイテンシ平均/P50/P95・段階別平均を 再計算し、`infer_cost_summary.csv` と各 `summary.json` と照合した。最大絶対差は精度 1.39e-17、レイテンシ 5.68e-14 ms、段階別平均 5.68e-14 ms で、全ブロック一致した（詳細: `results/infer_cost/analysis/block_verification.csv`）。
- 126 ブロックすべて status=complete、n_items=1,000。反復間の予測は全組合せで完全一致し、測定は決定的だった。
- costs.jsonl は全 177 件中 155 件が有効、22 件が無効だった。有効内訳はエンコーダ 112 件、Qwen ZS 22 件、Qwen FT v4 21 件。最終 126 ブロックすべてにフィンガープリント一致の cost record が 1 件ずつ存在する。無効 22 件は v3 FT の 18 ブロック、キャッシュ構築 1 件、モデルロード 3 件で、分析から除外した。
- 集計 CSV `infer_cost_summary.csv` は Qwen の列集合で書かれているため、エンコーダ行では preprocess/encode/cache_lookup/head の段階平均と encoder/head revision 列が欠けている。数値自体は各 `summary.json` と per-query 行に保持されており、本書はそちらから再計算した。

### 2.1 等価性と予測反転

- Qwen 等価性チェック（150 項目/条件、構築済みキャッシュ使用）では input_ids・image_grid_thw・手動 decode と `model.generate` の一致率が ZS・FT v4 とも 1.0、logits cosine 最小は ZS 0.999192、FT 0.999077 だった。組み立て（位置・順序・DeepStack）の誤りではない。
- 本測定の cache/nocache 予測一致率（全タスク・反復込み）は ZS 0.9713、FT 0.9907。反転は cache 正解と nocache 正解がほぼ相殺し、精度差は最大 0.006 に収まった。
- ZS 等価性サンプルの反転 4 件はすべて競合マージン 0.75 以下（BF16 logit の 3 ULP 以下）で、2 件は完全同点だった。エンコーダでも反転項目のマージン中央値は全項目中央値より小さく、近接同点での BF16 バッチ形状ノイズという解釈と整合する（`results/infer_cost/analysis/flip_margins.csv`）。
- したがって cache の精度は cache 経路自体の実測値として報告し、nocache 値で置き換えない。ビット一致を強制するために nocache を 画像単位 vision 計算へ変えることは、通常の生成経路から離れるため行わなかった。

### 2.2 Qwen FT アダプタ取り違え事故と修正

- v3 本測定の Qwen FT は無効だった。ノートブックのアダプタコピーセルが、同サイズ（210,255,160 バイト）の候補から `(size, path)` の `max()` で 選んでいたため、本学習アダプタではなく 32 サンプル学習のスモークアダプタ （2 optimizer step）をコピーしていた。cost record の adapter SHA-256 `213b8274…` がスモークアダプタと一致し、本学習アダプタ `de39b613…` とは異なることで確定した。
- 無効範囲は v3 の qwen_ft 全ブロックと FT vision キャッシュのみで、ZS とエンコーダ条件には影響しない。FT の精度が ZS とほぼ同一だったことが 検出の手がかりになった。
- 修正（MEASURE_VERSION=4）: アダプタ選択を SHA-256 一致のみにし、`strict_adapter_check='error'`、対象 369 モジュール（言語 252 + vision 117）の 照合、LoRA B ノルム中央値、固定プローブ項目のマージ前後 logits 差を 測定開始前に assert するスモーク検証を追加した。v4 の FT は adapter_smoke_pass=1 で、Task 2 が 0.075 / 0.079（回答率 0.768 / 0.767）と Phase 4-2 の署名を再現した。

## 3. 結果

### 3.1 精度とレイテンシ

図はタスク別散布図（横軸対数）である。主条件は塗りつぶし、補助条件は中抜きマーカー、cache は三角、nocache は円で示した。

![Accuracy vs latency task1](../results/infer_cost/figures/accuracy_latency_task1.svg)

![Accuracy vs latency task1_dim](../results/infer_cost/figures/accuracy_latency_task1_dim.svg)

![Accuracy vs latency task2](../results/infer_cost/figures/accuracy_latency_task2.svg)

#### task1

| 条件 | モード | 精度 | 回答率 | 平均 ms | P95 ms | qps | ピーク VRAM GB | gross J/query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SigLIP 2 frozen | nocache | 0.739 | 1.000 | 21.4 | 23.5 | 46.70 | 0.80 | 0.93 |
| SigLIP 2 frozen | cache | 0.739 | 1.000 | 14.9 | 16.5 | 66.84 | 0.82 | 0.65 |
| EG2 frozen | nocache | 0.746 | 1.000 | 180.5 | 185.9 | 5.54 | 1.78 | 11.25 |
| EG2 frozen | cache | 0.747 | 1.000 | 111.9 | 117.5 | 8.94 | 2.27 | 6.62 |
| EG2 partial (BCE) | nocache | 0.775 | 1.000 | 179.6 | 185.2 | 5.57 | 1.78 | 11.23 |
| EG2 partial (BCE) | cache | 0.773 | 1.000 | 110.9 | 117.3 | 9.01 | 2.27 | 6.61 |
| EG2 partial (InfoNCE) | nocache | 0.790 | 1.000 | 179.6 | 185.2 | 5.57 | 1.78 | 11.22 |
| EG2 partial (InfoNCE) | cache | 0.790 | 1.000 | 111.0 | 118.3 | 9.01 | 2.27 | 6.61 |
| SigLIP 2 partial | nocache | 0.765 | 1.000 | 21.5 | 23.8 | 46.53 | 0.80 | 0.93 |
| SigLIP 2 partial | cache | 0.766 | 1.000 | 15.0 | 16.3 | 66.62 | 0.82 | 0.65 |
| Qwen ZS | nocache | 0.658 | 1.000 | 395.8 | 401.7 | 2.52 | 17.78 | 27.91 |
| Qwen ZS | cache | 0.656 | 1.000 | 363.6 | 386.1 | 2.75 | 17.77 | 25.46 |
| Qwen FT | nocache | 0.744 | 1.000 | 396.4 | 403.5 | 2.52 | 17.78 | 28.02 |
| Qwen FT | cache | 0.745 | 1.000 | 361.6 | 385.6 | 2.76 | 17.77 | 25.38 |

#### task1_dim

| 条件 | モード | 精度 | 回答率 | 平均 ms | P95 ms | qps | ピーク VRAM GB | gross J/query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SigLIP 2 frozen | nocache | 0.677 | 1.000 | 21.5 | 23.7 | 46.53 | 0.80 | 0.93 |
| SigLIP 2 frozen | cache | 0.677 | 1.000 | 15.1 | 16.7 | 65.94 | 0.82 | 0.65 |
| EG2 frozen | nocache | 0.665 | 1.000 | 180.9 | 186.1 | 5.53 | 1.78 | 11.27 |
| EG2 frozen | cache | 0.664 | 1.000 | 112.0 | 117.1 | 8.93 | 2.27 | 6.64 |
| EG2 partial (BCE) | nocache | 0.755 | 1.000 | 180.0 | 185.2 | 5.56 | 1.78 | 11.23 |
| EG2 partial (BCE) | cache | 0.757 | 1.000 | 111.0 | 118.6 | 9.01 | 2.27 | 6.62 |
| EG2 partial (InfoNCE) | nocache | 0.786 | 1.000 | 179.4 | 185.0 | 5.57 | 1.78 | 11.22 |
| EG2 partial (InfoNCE) | cache | 0.784 | 1.000 | 111.4 | 119.1 | 8.98 | 2.27 | 6.62 |
| SigLIP 2 partial | nocache | 0.737 | 1.000 | 21.4 | 23.6 | 46.63 | 0.80 | 0.93 |
| SigLIP 2 partial | cache | 0.736 | 1.000 | 15.1 | 16.5 | 66.04 | 0.82 | 0.65 |
| Qwen ZS | nocache | 0.636 | 1.000 | 395.7 | 400.8 | 2.52 | 17.78 | 27.89 |
| Qwen ZS | cache | 0.630 | 1.000 | 353.9 | 359.7 | 2.82 | 17.77 | 25.12 |
| Qwen FT | nocache | 0.719 | 1.000 | 395.9 | 401.3 | 2.52 | 17.78 | 28.08 |
| Qwen FT | cache | 0.724 | 1.000 | 353.9 | 359.6 | 2.82 | 17.77 | 25.13 |

#### task2

| 条件 | モード | 精度 | 回答率 | 平均 ms | P95 ms | qps | ピーク VRAM GB | gross J/query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SigLIP 2 frozen | nocache | 0.875 | 1.000 | 42.8 | 45.7 | 23.36 | 0.82 | 1.82 |
| SigLIP 2 frozen | cache | 0.876 | 1.000 | 15.0 | 16.4 | 66.68 | 0.82 | 0.64 |
| EG2 frozen | nocache | 0.855 | 1.000 | 477.9 | 490.6 | 2.09 | 2.27 | 31.11 |
| EG2 frozen | cache | 0.854 | 1.000 | 112.1 | 119.6 | 8.92 | 2.27 | 6.64 |
| EG2 partial (BCE) | nocache | 0.951 | 1.000 | 477.8 | 490.1 | 2.09 | 2.27 | 31.10 |
| EG2 partial (BCE) | cache | 0.952 | 1.000 | 110.8 | 116.9 | 9.03 | 2.27 | 6.54 |
| EG2 partial (InfoNCE) | nocache | 0.950 | 1.000 | 477.9 | 490.2 | 2.09 | 2.27 | 31.10 |
| EG2 partial (InfoNCE) | cache | 0.952 | 1.000 | 111.1 | 117.3 | 9.00 | 2.27 | 6.61 |
| SigLIP 2 partial | nocache | 0.939 | 1.000 | 42.8 | 45.7 | 23.34 | 0.82 | 1.82 |
| SigLIP 2 partial | cache | 0.939 | 1.000 | 15.0 | 16.5 | 66.54 | 0.82 | 0.64 |
| Qwen ZS | nocache | 0.321 | 0.957 | 763.0 | 769.3 | 1.30 | 18.13 | 53.88 |
| Qwen ZS | cache | 0.320 | 0.958 | 584.3 | 636.5 | 1.71 | 18.01 | 41.30 |
| Qwen FT | nocache | 0.075 | 0.768 | 764.2 | 770.5 | 1.30 | 18.13 | 53.92 |
| Qwen FT | cache | 0.079 | 0.767 | 583.0 | 629.8 | 1.71 | 18.01 | 41.19 |

Qwen cache の rep1 は候補 embedding の転送がコールドなため平均が押し上げられている（例: ZS Task 2 は rep1 605.5 ms に対し rep2–3 は 573.5–574.0 ms）。上表はプロトコルどおり 3 反復プール値であり、定常状態のレイテンシは rep2–3 が代表する。P95 も rep1 の影響を受ける。

### 3.2 キャッシュ高速化と VRAM

![Cache speedup and VRAM](../results/infer_cost/figures/cache_speedup_vram.svg)

| 条件 | タスク | 平均高速化 | 削減 % | P95 高速化 | 精度差 | VRAM nocache GB | VRAM cache GB | VRAM 差 GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SigLIP 2 frozen | task1 | 1.43 | 30.2 | 1.43 | 0.000 | 0.80 | 0.82 | 0.02 |
| SigLIP 2 frozen | task1_dim | 1.42 | 29.5 | 1.42 | 0.000 | 0.80 | 0.82 | 0.02 |
| SigLIP 2 frozen | task2 | 2.86 | 65.0 | 2.78 | 0.001 | 0.82 | 0.82 | 0.00 |
| EG2 frozen | task1 | 1.61 | 38.0 | 1.58 | 0.001 | 1.78 | 2.27 | 0.50 |
| EG2 frozen | task1_dim | 1.62 | 38.1 | 1.59 | -0.001 | 1.78 | 2.27 | 0.50 |
| EG2 frozen | task2 | 4.26 | 76.5 | 4.10 | -0.001 | 2.27 | 2.27 | 0.00 |
| EG2 partial (BCE) | task1 | 1.62 | 38.2 | 1.58 | -0.002 | 1.78 | 2.27 | 0.50 |
| EG2 partial (BCE) | task1_dim | 1.62 | 38.3 | 1.56 | 0.002 | 1.78 | 2.27 | 0.50 |
| EG2 partial (BCE) | task2 | 4.31 | 76.8 | 4.19 | 0.001 | 2.27 | 2.27 | 0.00 |
| EG2 partial (InfoNCE) | task1 | 1.62 | 38.2 | 1.56 | 0.000 | 1.78 | 2.27 | 0.50 |
| EG2 partial (InfoNCE) | task1_dim | 1.61 | 37.9 | 1.55 | -0.002 | 1.78 | 2.27 | 0.50 |
| EG2 partial (InfoNCE) | task2 | 4.30 | 76.7 | 4.18 | 0.002 | 2.27 | 2.27 | 0.00 |
| SigLIP 2 partial | task1 | 1.43 | 30.2 | 1.46 | 0.001 | 0.80 | 0.82 | 0.02 |
| SigLIP 2 partial | task1_dim | 1.42 | 29.4 | 1.43 | -0.001 | 0.80 | 0.82 | 0.02 |
| SigLIP 2 partial | task2 | 2.85 | 65.0 | 2.76 | 0.000 | 0.82 | 0.82 | 0.00 |
| Qwen ZS | task1 | 1.09 | 8.1 | 1.04 | -0.002 | 17.78 | 17.77 | -0.01 |
| Qwen ZS | task1_dim | 1.12 | 10.6 | 1.11 | -0.006 | 17.78 | 17.77 | -0.01 |
| Qwen ZS | task2 | 1.31 | 23.4 | 1.21 | -0.001 | 18.13 | 18.01 | -0.12 |
| Qwen FT | task1 | 1.10 | 8.8 | 1.05 | 0.001 | 17.78 | 17.77 | -0.01 |
| Qwen FT | task1_dim | 1.12 | 10.6 | 1.12 | 0.005 | 17.78 | 17.77 | -0.01 |
| Qwen FT | task2 | 1.31 | 23.7 | 1.22 | 0.004 | 18.13 | 18.01 | -0.12 |

エンコーダの高速化は Task 2 で大きい。候補 4 枚のエンコードが省けるためで、Task 1 系では 2 枚中 1 枚しか省けず、画像読込・前処理の固定費が残る。Qwen は vision が Task 2 で 188 ms から 32 ms へ減る一方、prefill 442 ms と decode 70 ms が支配項のため、全体では約 23% の削減にとどまる。VRAM はエンコーダ cache でプール常駐分だけ増える場合があるが、最大でも EG2 の 2.27 GB で、Qwen の 18.13 GB とは桁が違う。

### 3.3 準備コストと累積コスト

| 条件 | 学習 s | 構築 s | うち encode s | うち save s | 実運用準備（cache）s | 論文規約準備 s |
| --- | --- | --- | --- | --- | --- | --- |
| SigLIP 2 frozen | 2.2 | 20.0 | 20.0 | 0.0 | 22.2 | 288.4 |
| EG2 frozen | 2.0 | 256.7 | 256.7 | 0.0 | 258.7 | 3,630.2 |
| EG2 partial (BCE) | 6,286.7 | 254.1 | 254.1 | 0.0 | 6,540.8 | 9,965.6 |
| EG2 partial (InfoNCE) | 6,177.4 | 253.8 | 253.8 | 0.0 | 6,431.3 | 9,816.0 |
| SigLIP 2 partial | 375.4 | 20.2 | 20.2 | 0.0 | 395.7 | 674.8 |
| Qwen ZS | 0.0 | 1,124.0 | 142.7 | 981.3 | 1,124.0 | 0.0 |
| Qwen FT | 35,112.3 | 733.4 | 140.1 | 593.3 | 35,845.6 | 35,112.3 |

Qwen キャッシュ構築は 21.43 GB の safetensors 書込みが支配的で、エンコード自体は約 140 秒である。実運用準備コストには書込み込みの実測総時間を用いた。埋め込みをメモリ常駐させる運用では構築費は encode 分まで下がり、損益分岐 N も下がる（感度は `breakeven.csv` の encode-only 列）。

![Cumulative cost task1](../results/infer_cost/figures/cumulative_cost_task1.svg)

![Cumulative cost task1_dim](../results/infer_cost/figures/cumulative_cost_task1_dim.svg)

![Cumulative cost task2](../results/infer_cost/figures/cumulative_cost_task2.svg)

![Cumulative cost pooled](../results/infer_cost/figures/cumulative_cost_pooled.svg)

#### cache vs nocache の損益分岐 N

| 条件 | タスク | 損益分岐 N | encode-only 構築なら N | 1 クエリ削減 ms |
| --- | --- | --- | --- | --- |
| SigLIP 2 frozen | task1 | 3,101 | 3,099 | 6.5 |
| SigLIP 2 frozen | task1_dim | 3,162 | 3,160 | 6.3 |
| SigLIP 2 frozen | task2 | 720 | 719 | 27.8 |
| EG2 frozen | task1 | 3,742 | 3,741 | 68.6 |
| EG2 frozen | task1_dim | 3,725 | 3,725 | 68.9 |
| EG2 frozen | task2 | 702 | 702 | 365.8 |
| EG2 partial (BCE) | task1 | 3,703 | 3,703 | 68.6 |
| EG2 partial (BCE) | task1_dim | 3,683 | 3,683 | 69.0 |
| EG2 partial (BCE) | task2 | 693 | 693 | 367.0 |
| EG2 partial (InfoNCE) | task1 | 3,701 | 3,700 | 68.6 |
| EG2 partial (InfoNCE) | task1_dim | 3,734 | 3,734 | 68.0 |
| EG2 partial (InfoNCE) | task2 | 693 | 693 | 366.8 |
| SigLIP 2 partial | task1 | 3,122 | 3,120 | 6.5 |
| SigLIP 2 partial | task1_dim | 3,210 | 3,208 | 6.3 |
| SigLIP 2 partial | task2 | 728 | 728 | 27.8 |
| Qwen ZS | task1 | 34,880 | 4,428 | 32.2 |
| Qwen ZS | task1_dim | 26,882 | 3,413 | 41.8 |
| Qwen ZS | task2 | 6,290 | 799 | 178.7 |
| Qwen FT | task1 | 21,081 | 4,027 | 34.8 |
| Qwen FT | task1_dim | 17,453 | 3,334 | 42.0 |
| Qwen FT | task2 | 4,048 | 774 | 181.2 |

#### partial vs frozen、Qwen FT vs ZS の損益分岐 N

| ペア | モード | タスク | 損益分岐 N | 精度差（A-B） | 準備差 s |
| --- | --- | --- | --- | --- | --- |
| EG2 partial (BCE) vs EG2 frozen | nocache | task1 | 6,645,621 | 0.029 | 6,285 |
| EG2 partial (BCE) vs EG2 frozen | nocache | task1_dim | 6,851,869 | 0.090 | 6,285 |
| EG2 partial (BCE) vs EG2 frozen | nocache | task2 | 86,769,417 | 0.096 | 6,285 |
| EG2 partial (BCE) vs EG2 frozen | cache | task1 | 6,462,832 | 0.026 | 6,282 |
| EG2 partial (BCE) vs EG2 frozen | cache | task1_dim | 6,221,991 | 0.093 | 6,282 |
| EG2 partial (BCE) vs EG2 frozen | cache | task2 | 4,631,789 | 0.098 | 6,282 |
| EG2 partial (InfoNCE) vs EG2 frozen | nocache | task1 | 6,908,262 | 0.044 | 6,175 |
| EG2 partial (InfoNCE) vs EG2 frozen | nocache | task1_dim | 4,013,838 | 0.121 | 6,175 |
| EG2 partial (InfoNCE) vs EG2 frozen | nocache | task2 | 359,698,185 | 0.095 | 6,175 |
| EG2 partial (InfoNCE) vs EG2 frozen | cache | task1 | 7,034,087 | 0.043 | 6,173 |
| EG2 partial (InfoNCE) vs EG2 frozen | cache | task1_dim | 10,050,554 | 0.120 | 6,173 |
| EG2 partial (InfoNCE) vs EG2 frozen | cache | task2 | 6,066,983 | 0.098 | 6,173 |
| SigLIP 2 partial vs SigLIP 2 frozen | nocache | task1 | never | 0.026 | 373 |
| SigLIP 2 partial vs SigLIP 2 frozen | nocache | task1_dim | 8,369,744 | 0.060 | 373 |
| SigLIP 2 partial vs SigLIP 2 frozen | nocache | task2 | never | 0.064 | 373 |
| SigLIP 2 partial vs SigLIP 2 frozen | cache | task1 | never | 0.027 | 373 |
| SigLIP 2 partial vs SigLIP 2 frozen | cache | task1_dim | 15,698,045 | 0.059 | 373 |
| SigLIP 2 partial vs SigLIP 2 frozen | cache | task2 | never | 0.063 | 373 |
| Qwen FT vs Qwen ZS | nocache | task1 | never | 0.086 | 35,112 |
| Qwen FT vs Qwen ZS | nocache | task1_dim | never | 0.083 | 35,112 |
| Qwen FT vs Qwen ZS | nocache | task2 | never | -0.246 | 35,112 |
| Qwen FT vs Qwen ZS | cache | task1 | 17,404,869 | 0.089 | 34,722 |
| Qwen FT vs Qwen ZS | cache | task1_dim | 5,802,269,965 | 0.094 | 34,722 |
| Qwen FT vs Qwen ZS | cache | task2 | 25,657,730 | -0.241 | 34,722 |

partial 条件のレイテンシは frozen とほぼ同じため、時間だけの損益分岐は 数百万クエリ規模か存在しない。partial の価値は速度ではなく精度であり、EG2 partial は Task 2 で +0.098、SigLIP 2 partial は +0.063 の精度を ほぼ同じレイテンシで得る。Qwen FT は Task 1 系で精度を上げるが Task 2 で大きく下げ、準備差 35,112 秒を回収する時間面の分岐は実用域にない。

### 3.4 エネルギー

gross J/query を主比較とする。net はアイドル電力を差し引いた値だが、アイドル電力は条件起動ごとに測定され（Qwen ZS 29.1 W、FT 35.6 W、エンコーダ 32〜33 W）、条件間で測定条件が完全には揃わないため、net の条件間比較には注意が必要である。

| 条件 | タスク | モード | gross J/query | net J/query | idle W | 平均電力 W |
| --- | --- | --- | --- | --- | --- | --- |
| SigLIP 2 frozen | task1 | nocache | 0.93 | 0.21 | 33.5 | 43.6 |
| SigLIP 2 frozen | task1 | cache | 0.65 | 0.14 | 33.5 | 43.2 |
| SigLIP 2 frozen | task1_dim | nocache | 0.93 | 0.21 | 33.5 | 43.4 |
| SigLIP 2 frozen | task1_dim | cache | 0.65 | 0.14 | 33.5 | 43.0 |
| SigLIP 2 frozen | task2 | nocache | 1.82 | 0.38 | 33.5 | 42.4 |
| SigLIP 2 frozen | task2 | cache | 0.64 | 0.14 | 33.5 | 43.1 |
| EG2 frozen | task1 | nocache | 11.25 | 5.47 | 32.0 | 62.3 |
| EG2 frozen | task1 | cache | 6.62 | 3.03 | 32.0 | 59.1 |
| EG2 frozen | task1_dim | nocache | 11.27 | 5.48 | 32.0 | 62.3 |
| EG2 frozen | task1_dim | cache | 6.64 | 3.06 | 32.0 | 59.3 |
| EG2 frozen | task2 | nocache | 31.11 | 15.80 | 32.0 | 65.1 |
| EG2 frozen | task2 | cache | 6.64 | 3.05 | 32.0 | 59.2 |
| EG2 partial (BCE) | task1 | nocache | 11.23 | 5.27 | 33.2 | 62.5 |
| EG2 partial (BCE) | task1 | cache | 6.61 | 2.93 | 33.2 | 59.6 |
| EG2 partial (BCE) | task1_dim | nocache | 11.23 | 5.26 | 33.2 | 62.4 |
| EG2 partial (BCE) | task1_dim | cache | 6.62 | 2.94 | 33.2 | 59.6 |
| EG2 partial (BCE) | task2 | nocache | 31.10 | 15.25 | 33.2 | 65.1 |
| EG2 partial (BCE) | task2 | cache | 6.54 | 2.87 | 33.2 | 59.1 |
| EG2 partial (InfoNCE) | task1 | nocache | 11.22 | 5.26 | 33.2 | 62.5 |
| EG2 partial (InfoNCE) | task1 | cache | 6.61 | 2.92 | 33.2 | 59.5 |
| EG2 partial (InfoNCE) | task1_dim | nocache | 11.22 | 5.26 | 33.2 | 62.5 |
| EG2 partial (InfoNCE) | task1_dim | cache | 6.62 | 2.92 | 33.2 | 59.4 |
| EG2 partial (InfoNCE) | task2 | nocache | 31.10 | 15.23 | 33.2 | 65.1 |
| EG2 partial (InfoNCE) | task2 | cache | 6.61 | 2.92 | 33.2 | 59.5 |
| SigLIP 2 partial | task1 | nocache | 0.93 | 0.22 | 33.0 | 43.2 |
| SigLIP 2 partial | task1 | cache | 0.65 | 0.15 | 33.0 | 43.1 |
| SigLIP 2 partial | task1_dim | nocache | 0.93 | 0.22 | 33.0 | 43.4 |
| SigLIP 2 partial | task1_dim | cache | 0.65 | 0.15 | 33.0 | 43.0 |
| SigLIP 2 partial | task2 | nocache | 1.82 | 0.40 | 33.0 | 42.5 |
| SigLIP 2 partial | task2 | cache | 0.64 | 0.14 | 33.0 | 42.8 |
| Qwen ZS | task1 | nocache | 27.91 | 16.35 | 29.1 | 70.4 |
| Qwen ZS | task1 | cache | 25.46 | 14.86 | 29.1 | 70.0 |
| Qwen ZS | task1_dim | nocache | 27.89 | 16.34 | 29.1 | 70.3 |
| Qwen ZS | task1_dim | cache | 25.12 | 14.80 | 29.1 | 71.0 |
| Qwen ZS | task2 | nocache | 53.88 | 31.47 | 29.1 | 70.0 |
| Qwen ZS | task2 | cache | 41.30 | 24.27 | 29.1 | 70.7 |
| Qwen FT | task1 | nocache | 28.02 | 13.87 | 35.6 | 70.5 |
| Qwen FT | task1 | cache | 25.38 | 12.50 | 35.6 | 70.2 |
| Qwen FT | task1_dim | nocache | 28.08 | 13.94 | 35.6 | 70.7 |
| Qwen FT | task1_dim | cache | 25.13 | 12.52 | 35.6 | 71.0 |
| Qwen FT | task2 | nocache | 53.92 | 26.48 | 35.6 | 70.0 |
| Qwen FT | task2 | cache | 41.19 | 20.42 | 35.6 | 70.7 |

cache 時の gross は SigLIP 2 系 約 0.65 J/query、EG2 系 約 6.6 J/query、Qwen 25〜41 J/query。レイテンシ差がそのままエネルギー差になっており、モデル規模と prefill 支配が電力面でも効いている。

## 4. 考察

- **勝者は凍結エンコーダの部分更新である。** EG2 partial（InfoNCE）は 3 タスクすべてで Qwen ZS/FT を上回り、レイテンシは Qwen cache の 約 1/3〜1/5、VRAM は約 1/8、gross エネルギーは約 1/4〜1/6 である。最大のモデルや最も高価な学習が最良の実運用点を与えない、という 既存論文の結論は推論コスト軸でも保たれる。
- **SigLIP 2 partial は効率フロンティアの別解である。** 15 ms・0.65 J・0.82 GB で Task 2 0.939 を出し、準備コストも 375 秒と小さい。精度を最優先するなら EG2 partial、スループットと電力制約が厳しいなら SigLIP 2 partial が候補になる。
- **Qwen cache の限界は構造的である。** 候補が図面と同一プロンプト内に 混在するため候補 KV を再利用できず、省けるのは vision tower 計算のみである。Task 2 では prefill 442 ms が支配項で、キャッシュを入れても 584 ms かかる。さらに 21.43 GB のキャッシュファイルと転送の冷間効果が運用上の負担になる。
- **Qwen FT は実運用点として不利である。** Task 1 系の精度向上はあるが、Task 2 文字生成の崩壊（0.075）は Phase 4-2 の対照実験で示されたラベル写像の失敗であり、推論コストを払っても精度が得られない。P(Yes) 対照で示された識別信号を活かすには生成形式の再設計が要る。
- **キャッシュの損益分岐はエンコーダでは現実的である。** EG2 のプール構築 254 秒は Task 2 で約 700 クエリ、Task 1 系で約 3,700 クエリで回収できる。候補カタログが固定される実運用ではキャッシュ前提が妥当である。

## 5. 限界

- seed 0 のチェックポイントのみで、学習 seed のばらつきは評価していない。レイテンシの seed 依存性は小さいと考えられるが、精度点は seed 0 の値である。
- 単一 GPU（L4）・batch size 1 の測定である。バッチ推論や別 GPU では 相対順位が変わりうる。
- 候補プールは評価セットのレンダリング union 2,555 種であり、実運用のカタログが固定される前提の測定である。候補が頻繁に入れ替わる 運用では構築費の償却条件が変わる。
- 学習コストは既存の実測台帳から用いた（partial と Qwen FT は L4、frozen の head 学習は再生成時の記録で 2 秒前後）。準備コストのうち 学習分は本実験で再測定していない。
- 電力は GPU 全体の NVML 測定であり、ホスト CPU やストレージの電力は含まない。

## 6. 再現性

```sh
python scripts/analyze_infer_cost.py
```

出力: `results/infer_cost/analysis/`（検証・集計・損益分岐 CSV と `verification_summary.json`）、`results/infer_cost/figures/`（PNG / SVG）、本書。測定スクリプトは `scripts/measure_infer_cost.py` と `scripts/measure_infer_cost_qwen.py`、プロトコルは `docs/INFER_COST_PLAN.md` にある。
