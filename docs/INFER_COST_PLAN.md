# 推論コスト測定計画（INFER_COST_PLAN）

既存論文のコスト比較（学習込み GPU 時間）を、実運用時の推論コスト中心の
比較へ組み替えるための追加実験の測定プロトコル。実装は
`scripts/measure_infer_cost.py`（エンコーダ）と
`scripts/measure_infer_cost_qwen.py`（Qwen）、共通統計は
`src/bluecad_cost/infercost.py`、設定は `configs/infer_cost.yaml`。
実行は Colab ノートブック `colab/infer_cost_encoders.ipynb` /
`colab/infer_cost_qwen.ipynb` から行う。

## 1. 比較条件

| 条件 | モデル | 備考 |
|---|---|---|
| `siglip2_frozen` | SigLIP 2 凍結 + 共通 head | seed 0 |
| `eg2_frozen` | EmbeddingGemma 2 凍結 + 共通 head | seed 0 |
| `eg2_partial_bce` | EmbeddingGemma 2 部分更新（BCE）+ 共通 head | seed 0、再生成版 |
| `eg2_partial_infonce` | EmbeddingGemma 2 部分更新（InfoNCE）+ 共通 head | 補助条件 |
| `siglip2_partial` | SigLIP 2 部分更新 + 共通 head | 補助条件 |
| `qwen_zs` | Qwen3-VL-8B-Instruct zero-shot | 文字生成 |
| `qwen_ft` | Qwen3-VL-8B QLoRA FT（Phase 4-2 再学習） | 文字生成 |

タスクは既存の全 3 タスク（task1 / task1_dim / task2、各 1,000 問、
`data/official_items/` の公式 JSON を `itemmap` でパス書き換えのみ）。
チェックポイントは seed 0 のみ（学習 seed のばらつきは本実験の対象外）。
head の閾値は検証セットでチューニング済みの既存値を使う（再チューニング
しない）。精度の分母は全問題、Qwen は回答率も併記し、評価 ID は
`metrics.json` に保存する。

## 2. キャッシュ条件の定義

### 2.1 キャッシュなし（nocache）

クエリごとに、そのクエリの全画像（Task 1 系 2 枚、Task 2 は 5 枚）を
PIL 読込 → 前処理 → エンコード（Qwen は processor → vision tower →
prefill → decode）→ 最終回答までを End-to-End で計測する。事前計算は
一切使わない。

### 2.2 キャッシュあり（cache）

候補レンダリングは既知のカタログとして事前計算し、未知の図面入力から
回答までを計測する。

- **エンコーダ**: 候補レンダリングの特徴量を事前計算する。プール範囲は
  全 3 タスクが参照するレンダリングの union **2,555 種**
  （task1: 1,000 種、task2: 1,714 種、重なりを除いた union）。
  プール特徴テンソル（2,555 × 768、FP32、約 7.8 MB）は GPU 常駐とし、
  クエリでは図面 1 枚だけをエンコードして候補特徴を gather し、
  共通 head で判定する。
- **Qwen**: 候補レンダリングの vision embedding（`image_embeds` と
  DeepStack 特徴 3 層分）を CPU（safetensors ファイル）に事前計算する。
  クエリでは図面 1 枚だけを読み込み、図面の vision 計算を行い、候補
  embedding を GPU へ転送して `inputs_embeds` を組み立て、**LLM prefill
  全体と decode は毎クエリ実行する**。すなわち Qwen のキャッシュで
  省けるのは候補画像の vision tower 計算のみであり、prefill の
  KV 計算はキャッシュされない（候補が図面と同一プロンプト内に
  混在するため、候補単体の KV は再利用できない）。候補の
  `image_grid_thw` も事前計算に含め、候補画像の読込・processor
  前処理はクエリ時間に含めない。

## 3. 計測境界と手順

- 同一 GPU（Colab L4 を想定）、Batch Size 1（1 クエリ）。エンコーダは
  クエリ内の画像（2 枚または 5 枚）を 1 回の forward でまとめて
  エンコードする（Qwen の単一マルチ画像 forward と対応させる）。
  画像バッチ数は per-query CSV の `image_batch_size` に記録する。
- ウォームアップ 20 クエリ（先頭 20 item、集計から除外）の後、
  全 1,000 問を 3 回反復する。反復ごとに nocache → cache の順で
  ブロックを実行する。
- 各クエリで `torch.cuda.synchronize()` を前後に挟み
  `perf_counter` で E2E 時間を測る。内訳も CUDA 同期付きで記録する:
  - エンコーダ: 画像読込、前処理（processor / tokenize + 転送）、
    エンコード、キャッシュ gather（cache のみ）、head
    （pair_features + 線形 + sigmoid + 判定）、オーバーヘッド
    （合計 − 内訳合計）。
  - Qwen: 画像読込、processor、転送（入力 + 候補 embedding の
    CPU→GPU）、vision（forward hook で実測）、組み立て
    （embed_tokens + scatter + mRoPE、cache のみ）、prefill
    （LLM + lm_head）、decode（argmax + decode forward）、
    オーバーヘッド。nocache の prefill は vision を含む forward 全体
    から vision 時間を引いた値を `prefill_ms` とし、全体は
    `prefill_total_ms` に記録する。
- Qwen の生成は手動 greedy decode ループ（prefill:
  ベースモデルの forward → 最終位置の隠れ状態にのみ `lm_head`
  を適用する `logits_to_keep=1` 相当、以降 argmax ループ、
  `max_new_tokens=2000`、EOS で停止）。プロンプト・画像順・パースは
  `run_qwen_eval.py` と同一。生成トークン数と画像トークン数を記録する。
  モデルは `attn_implementation='sdpa'` を明示して読み込み、全推論
  forward は `torch.inference_mode()` 下で実行する（§3.1）。
- Qwen cache 経路の正しさは `--check-equivalence` で検証する:
  同一 item で cache 経路と nocache 経路の `input_ids`・
  `image_grid_thw`・image embedding・prefill logits・生成トークン列・
  予測を比較し、さらに手動 decode ループと `model.generate` の
  生成トークン列も比較する。`model.generate` 側も同じモデル
  （sdpa 指定込み）を共有するため、比較は修正後の経路同士で行われる。

### 3.1 Qwen のメモリ規律と L4 OOM の経緯（2026-12-14）

パイロット初回実行（`qwen_zs` task1 nocache `--limit 50`）で、
L4（実効 22.03 GiB）において prefill 経路で CUDA OOM が 3 回再現
した（失敗時 allocated 21.60 GiB、断片化ではなく実容量不足）。
Phase 4-2 の `run_qwen_eval.py`（`model.generate` 経路）は同じ L4 で
ピーク 17.74〜18.02 GB で完了しており、実装側の問題と特定した。

原因は次の 2 点の複合である:

1. **grad 有効のまま forward を実行していた**。`model.eval()` は
   autograd を止めないため、prefill・decode の各 forward が
   backward 用に活性化を保持し続け、vision tower と LLM の
   中間テンソルがクエリ内で蓄積した（`run_qwen_eval.py` は
   `torch.no_grad()` 下で生成している）。
2. **`attn_implementation` 未指定で既定の eager attention が
   使われていた**。eager は attention 行列を実体化し、vision
   attention では float32 の softmax 行列が層ごとに確保される。
   grad 有効下ではこれらが backward 用に保持され、容量を圧迫した。

修正（測定条件は不変。プロンプト・画像順・パース・
`max_new_tokens`・processor の画素数は変更していない）:

- モデル読込に `attn_implementation='sdpa'` を明示し、解決後の値を
  run metadata（`summary.json` の `attn_implementation`、cost record
  の notes、モデルロード記録）に残す。sdpa 以外に解決された場合は
  測定を拒否する。なお Phase 4-2 の `run_qwen_eval.py` は
  `attn_implementation` を指定しておらず、実行時の transformers
  バージョンも記録に残っていないため、Phase 4-2 が実際に
  eager / sdpa のどちらで動いたかは記録からは確定できない
  （今回の OOM トレースの vision attention の float32 変換は
  eager 経路を示唆するが断定はしない）。本測定では sdpa である
  ことをメタデータで確定させる。
- 全推論 forward（prefill、decode、cache 組み立て、vision 計算）を
  `torch.inference_mode()` 下で実行する。
- prefill の logits は最終位置のみ計算する（ベースモデルの
  `last_hidden_state` の最終位置に `lm_head` を適用。
  `logits_to_keep=1` と等価で、全位置分の語彙 logits を
  実体化しない）。
- クエリごとの GPU テンソル（KV cache、組み立て済み embedding、
  転送済み入力等）は使用後に明示的に解放する。`empty_cache` は
  計測区間内では呼ばず、ウォームアップ直後（計測パス開始前）に
  1 回だけ呼んで allocator のキャッシュを空にする。
- メモリ診断用に `--mem-trace` オプションを追加した（既定オフ）。
  ブロック開始時と各クエリ後の allocated / reserved を
  `mem_trace.csv` に記録し、summary の `mem_trace_growth_gb`
  （最終 − 開始の allocated）で増加が止まっていることを
  パイロットで確認する。

測定スクリプトの版は `MEASURE_VERSION = 2` とし、ブロック
フィンガープリントに attn 指定・inference_mode・
`--mem-trace` の有無を含める（v1 のブロックとは混在しない）。
v2 の nocache パイロット（パイロット A）はピーク VRAM 17.75 GB、
`mem_trace_growth` 0.0 で完了し、メモリ規律の有効性を確認した。

### 3.2 Qwen DeepStack 戻り値構造と cache 経路の不具合（2026-12-15）

v2 の等価性チェック（`--check-equivalence`）が cache 経路で
`AttributeError: 'tuple' object has no attribute 'detach'` により
例外終了した（transformers 5.24.1、L4 実機）。nocache 経路は
正常だった。

transformers 5.24.1 のソースで確定した構造は次のとおりである:

- `Qwen3VLModel.get_image_features` は
  `BaseModelOutputWithDeepstackFeatures` を返す。
  `pooler_output` は `torch.split` の結果、すなわち**画像ごとの
  テンソルの tuple** である。
- `deepstack_features` は `torch.split` を層ごとに適用した結果、
  すなわち**層が外側の list** で、各要素は画像ごとの分割
  テンソルの **tuple** である（層数 3）。
- 一方、テキストモデル（`Qwen3VLTextModel`）が
  `deepstack_visual_embeds` として期待するのは、**層ごとの
  テンソルの list**（各テンソルは画像方向に連結済み
  `[visual_seqlen, embed_dim]`）である。本体 forward も
  `[torch.cat(feat, dim=0) for feat in deepstack_image_embeds]`
  でこの形へ変換している。

v2 の `extract_image_embeds` は `deepstack_features` の要素
（分割 tuple）をテンソルとみなして列挙していたため、
`OnTheFlyCache.get` と `build_vision_cache` の
`.detach().cpu()` で落ちた。

修正（v3、測定条件は不変）:

- `extract_image_embeds` を、Tensor / tuple / list / dict /
  ModelOutput の入れ子を再帰的に正規化して「層ごとの連結
  テンソル列」へ変換するよう書き換えた。層のグルーピングを
  壊す平坦化はしない（層優先で判定し、画像優先の構造は
  転置して層優先へ揃える。両方に一致する場合は transformers
  の規約である層優先を採る）。
- 形状検証を追加した: 層数（`deepstack_visual_indexes` の
  長さ）、各層のトークン数（画像ごとの merged token 数と
  合計）、hidden 次元（テキストモデルの hidden size と
  image embedding 側との一致）。想定と違えば明示的に失敗する。
- `.detach().cpu()` の適用は `detach_cpu_tensor(s)` に統一し、
  テンソルでない値には明示的に `TypeError` を出す。
  キャッシュ保存形式は層優先の連結キー
  （`deepstack_{k}_concat`）のまま、正規化後の構造に合わせ、
  メタデータに `deepstack_layout: layer_major_concat`、
  `hidden_dim`、`measure_version` を記録する。読込時に層数と
  hidden 次元をモデルと照合する。
- 等価性チェックに DeepStack 特徴そのものの最大絶対差
  （`deepstack_max_abs_diff`）の比較を追加した。
- 正規化ロジックの単体テストを追加した（入れ子
  tuple/list/dict の偽構造、層数・トークン数・hidden 次元の
  不一致で失敗すること、tuple への `.detach()` 拒否を含む）。

測定スクリプトの版は `MEASURE_VERSION = 3` とする。ブロック
フィンガープリントに版が含まれるため、v2 のブロックとは
混在しない（v2 の nocache パイロット結果はパイロットの証拠
として有効だが、本測定は v3 で統一する）。

### 3.3 Qwen FT のアダプタ誤選択と適用検証（2026-12-15）

v3 本測定の qwen_ft 結果は無効である。nocache 精度が
0.647 / 0.640 / 0.330（回答率 1.000 / 1.000 / 0.959）で
qwen_zs の 0.658 / 0.636 / 0.321 とほぼ同一であり、Phase 4-2 の
検証済み FT 文字生成（0.744 / 0.721 / 0.075、Task 2 回答率
0.767）とは別物だった。ZS と FT の vision キャッシュも
バイト数まで完全一致していた。

原因は PEFT の読み込みではなく、ノートブックのアダプタコピー
セルの選択ミスである。旧セルは `outputs/phase4_qwen/` 配下の
`adapter/` を rglob で集め、`(size, path)` の `max()` で選んで
いた。本学習アダプタ（`qwen3vl8b_ft/adapter`）と 32 サンプル
学習のスモークアダプタ（`qwen_smoke_ft/adapter`、2 optimizer
step）は同サイズ（210,255,160 バイト）のため、同点のタイブレーク
であるパス文字列比較で `_` > `3` により `qwen_smoke_ft` が
勝ち、スモークアダプタがコピーされていた。証拠: FT 実行の
cost record に残る `adapter_sha256` は
`213b8274…` で、これはスモークアダプタの SHA-256 と一致し、
Phase 4-2 本学習アダプタの `de39b613…` とは異なる。マージ自体は
正常に走っており（adapter_load 2.63 秒・merge 0.99 秒）、
2 step 分の LoRA だけが効いた状態だった。

無効範囲: v3 の qwen_ft 全ブロック（nocache / cache）と FT
vision キャッシュ、および FT キャッシュ構築コスト。qwen_zs と
エンコーダ条件の結果には影響しない。FT キャッシュは再構築が
必要である（v4 では `measure_version` と `adapter_sha256` の
不一致で自動的に再構築される。ZS キャッシュも版不一致で
再構築されるが、内容は同一モデル由来で等価である）。

修正（v4、測定条件は不変）:

- アダプタ選択を SHA-256 の一致のみで行う。期待値
  `de39b613f678d8c8918005aa3fda10d472a7e971fb172c7840eb247e5b757bfc`
  を `configs/infer_cost.yaml` の `expected_adapter_sha256` と
  ノートブックのコピーセルに明記し、測定スクリプトは不一致なら
  測定を拒否する。コピーセルは `qwen3vl8b_ft` を含み `smoke` を
  含まない候補だけを SHA-256 で照合する（`max()` 選択は廃止）。
- PEFT 読み込みは `strict_adapter_check='error'` とし、対象
  モジュール数の照合を assert する: アダプタファイルが名指しする
  LoRA 対象モジュール（369 件、言語 252 + vision 117）と、読み込み
  後の PEFT モデルで一致したモジュール数が等しいこと。あわせて
  LoRA B ノルムの中央値が閾値（0.01、本学習アダプタの実測は
  最小 0.094 / 中央値 0.43）を超えること。
- マージ前後で固定プローブ項目（task1 先頭 item）の first-token
  logits を比較し、最大絶対差が閾値（1e-2）を超えることを
  assert する。満たさなければ測定を開始しない。
- 検証結果（`adapter_modules_expected` /
  `adapter_modules_matched` / `adapter_b_norm_median` /
  `probe_logit_max_abs_diff` / `adapter_smoke_pass`）を全ブロック
  summary とモデルロード cost record に記録する。PEFT 読み込み
  時の警告も記録する（torchao バージョン警告はアダプタ適用とは
  無関係のため記録のみ）。
- 判定ロジックは `src/bluecad_cost/infercost.py` の
  `adapter_smoke_check` に置き、単体テストで固定した。

パイロットの FT スモーク判定基準（本測定へ進む条件）:

- FT の summary で `adapter_smoke_pass = 1` であること。
- FT task1 精度が同一項目の ZS を明確に上回ること
  （Phase 4-2: FT 0.744 vs ZS 0.653）。
- FT task2 文字生成精度が 0.25 未満かつ回答率が 0.85 未満で
  あること（Phase 4-2 の署名: 0.075 / 0.767。ZS は 0.334 /
  0.96 前後）。

測定スクリプトの版は `MEASURE_VERSION = 4` とする。ブロック
フィンガープリントに版と `adapter_sha256` が含まれるため、
v3 の FT ブロックとは混在しない。

## 4. 指標

- 精度: `accuracy_all`（全問題分母）、`accuracy_answered`、回答率。
- レイテンシ: 平均・P50・P95（ms/query、線形補間パーセンタイル）。
- スループット: queries/sec = 1,000 / パスの実測合計時間
  （`pass_wall_seconds`）。
- 最大 VRAM: ブロックごとに `reset_peak_memory_stats` し、
  `max_memory_allocated` と `max_memory_reserved` を GB で記録。
  ベースライン（モデル + プール常駐分）も記録する。
- 消費電力: NVML を約 20 Hz でポーリングし、ブロック全体を台形積分
  して J/query（gross）を出す。アイドル電力（モデル読込後 5 秒測定）を
  別途記録し、差し引いた net も出す。NVML が使えなければ
  `nvidia-smi` ポーリング、それも不可なら未測定として `None` を記録し、
  推定で補完しない。

## 5. 準備コストの分離記録

推論時間とは分離して以下を実測・cost record 化する:

- モデルロード時間とロード後 VRAM（エンコーダ / processor / head の
  内訳。Qwen FT はベースロード・アダプタロード・マージ時間を分離）。
- プール構築時間: エンコーダは batch 64 で 2,555 種を抽出
  （抽出ループ + 保存）。Qwen は batch 8（設定値）で vision embedding
  を事前計算し、総トークン数とキャッシュファイルサイズを記録する。
- プールロード時間（npz 読込、Qwen は safetensors の遅延読み）。
- 凍結 2 条件については 36,366 枚 union 抽出時間（batch 64）も測る
  （論文規約の参考値。実運用のプール構築とは別物として区別する）。
- 学習コストは既存の実測値（論文 §4.2）を用いる。本実験では再測定
  しない。

累積コストは `累積 = 準備コスト（学習 + プール構築）+ n × 1 クエリ
あたり推論時間` で計算し、損益分岐点は
`src/bluecad_cost/infercost.py` の `cumulative_costs` /
`breakeven_query_count` で求める。準備コストに学習を含めるか否かは
図表ごとに明示する。

## 6. 再開可能性と成果物

- （条件, タスク, キャッシュモード, 反復）ブロックごとに
  `results/infer_cost/blocks/<条件>/<タスク>/<モード>/rep<N>/` へ
  `per_query.csv`、`predictions.jsonl`、`metrics.json`、
  `power_samples.csv`、`summary.json/csv` を即時保存する。
  再実行時は設定フィンガープリントと行数が一致する完了ブロックを
  スキップする。
- ブロックごとに `src/bluecad_cost/costlog.py` の形式で
  `results/infer_cost/costs.jsonl` へ cost record を追記する
  （kind は `infer_latency` 系）。per-query 計測は別 CSV。
- 集計は `results/infer_cost/infer_cost_summary.csv` と
  `infer_cost_preparation.csv` に出力する。

## 7. 結果

v3 本測定を実施した。qwen_zs とエンコーダ条件の結果は有効だが、
qwen_ft の結果はアダプタ誤選択のため無効である（§3.3）。
v4 で FT のみ再測定し、全 126 ブロックの検証と分析を完了した。
結果は `docs/INFER_COST_RESULTS.md`、再計算・図表生成は
`scripts/analyze_infer_cost.py`、機械可読な出力は
`results/infer_cost/analysis/` と `results/infer_cost/figures/` にある。

- [x] パイロット: エンコーダ 1 条件 × 1 タスク × 両モード × `--limit 50`
- [x] パイロット: Qwen `--check-equivalence`（input_ids / logits /
      生成トークンの一致率、手動 decode と `model.generate` の一致）。
      あわせて `--mem-trace` でクエリ後の allocated 増加が止まって
      いること（§3.1）を確認する
- [x] 本測定: 全 7 条件 × 3 タスク × 2 モード × 3 反復
      （v3。ただし qwen_ft は無効、§3.3）
- [x] パイロット v4: FT スモーク判定（§3.3 の基準:
      `adapter_smoke_pass = 1`、FT task1 > ZS、FT task2 精度
      < 0.25 かつ回答率 < 0.85）
- [x] 本測定 v4: qwen_ft 全ブロック + FT vision キャッシュ再構築
- [x] 精度 vs 推論時間の散布図（全 3 タスク、横軸対数）
- [x] キャッシュ有無の速度・VRAM 比較、累積コスト比較
- [ ] 論文本文への反映（`docs/INFER_COST_RESULTS.md` の考察を用いる）
