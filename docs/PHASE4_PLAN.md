# Phase 4 計画：部分更新の追加変種（2026-12-02 実装準備完了。4-1 は 2026-12-04 に実行済み、4-3 は 2026-12-07 に実行済み、4-2 は 2026-12-08 に実行済み）

レビュー follow-up の Phase 4（GPU 追加実験）のうち、3 変種の実装を
ローカルで用意した。実行は Colab の A100 が確保できた時点で行う
（本書の数値のうち「推定」と明記したものは未実測であり、報告値として
使ってはならない。実測は各スクリプトが results/costs.jsonl へ
コスト記録を残した実行でのみ得られる）。

## 共通条件（M5 から変えないもの）

- 学習条件は M5 と同一：共通 20,000 ペア（正負 50/50）、検証 2,000 ペア、
  実効バッチ 32 ペア（micro-batch 8 × gradient accumulation 4）、1 epoch、
  625 ステップ、seed 0、AdamW（encoder lr 1e-5、weight decay 0）、
  cosine schedule（warmup ratio 0.03）、FP32 マスター重み＋BF16 autocast。
- 変種で変えるのは、4-1 では**損失だけ**、4-3 では**対象モデルだけ**。
- 学習後の流れは M5 と同一：更新後エンコーダを保存 → 特徴を再抽出
  （BF16、36,366 画像）→ 共通 head を新規に学習 → 3 タスク評価。
  評価は学習済み head の結果であり zero-shot ではない。
- 学習スクリプトに途中チェックポイントはない。OOM やランタイム切断が
  起きると step 0 からやり直しになる（両変種共通の制約）。

基準となる M5 実測（RTX PRO 4000 Blackwell、docs/M5_RESULTS.md）：
学習 4,779 秒・ピーク VRAM 14.78 GB、特徴再抽出 3,130 秒・ピーク
6.42 GB、head 学習 2.5 秒、評価 1.7 秒。

## Phase 4-1：InfoNCE 部分更新（EG2）

### (a) 変更点

- `scripts/train_embeddinggemma_partial.py` に `--loss {bce,infonce}`
  （デフォルト `bce`＝M5 の挙動不変）と `--temperature`（デフォルト
  0.07）を追加した。設定は `configs/partial_embeddinggemma2_infonce.yaml`。
- InfoNCE の定義：micro-batch 内のペア埋め込み（L2 正規化済み）について
  logits = (d @ r.T) / temperature とし、正例ペア（label=1）を anchor
  として、自ペアの render を候補全体（micro-batch の render 8 件）から
  選ぶ cross-entropy の平均。負例ペアは anchor にならず、その render が
  候補としてのみ使われる。正例が 1 件もない micro-batch の損失は 0。
- 候補プールは micro-batch（8 ペア）単位であり、gradient accumulation
  では広がらない。これは実効バッチを M5 と同一に保つための意図的な
  制約であり、この変種の定義の一部として記録する。
- scaffold head は学習されない。代わりに検証診断はペアのコサイン
  類似度そのものをスコアとして使う（run_config.json の
  `scaffold_validation.score` に明記）。optimizer は encoder グループ
  のみになる。
- torch 側の計算は、CPU 参照実装 `src/bluecad_cost/contrastive.py`
  （numpy、本書と同時に単体テストで検証済み）と同一の式である。

### (b) 実行コマンドライン

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 scripts/train_embeddinggemma_partial.py --check-consistency 64
python3 scripts/train_embeddinggemma_partial.py \
  --scope 'last_k:0.model.vision_tower.encoder.layers:2' --seed 0 \
  --loss infonce --temperature 0.07 \
  --out-dir results/embeddinggemma2_partial_infonce
python3 scripts/extract_features.py --encoder embeddinggemma2 \
  --model-path results/embeddinggemma2_partial_infonce/encoder \
  --images manifests/images_all.jsonl \
  --out results/embeddinggemma2_partial_infonce/features/features.npz
python3 scripts/train_head.py \
  --features results/embeddinggemma2_partial_infonce/features/features.npz \
  --out results/embeddinggemma2_partial_infonce/head/head.pt
python3 scripts/eval_frozen.py \
  --features results/embeddinggemma2_partial_infonce/features/features.npz \
  --head results/embeddinggemma2_partial_infonce/head/head.pt \
  --items-dir data/official_items \
  --out-dir results/embeddinggemma2_partial_infonce
```

### (c) 想定 VRAM と所要時間（推定）

- 学習：ピーク VRAM は M5 実測 14.78 GB と同程度（推定。追加計算は
  8×8 の内積のみで無視できる規模）。所要時間も M5 実測 4,779 秒と
  同程度（推定、同 GPU 基準）。A100 では短縮が見込めるが未実測。
- 再抽出以降：M5 と同一工程のため、再抽出 3,130 秒・head 学習と評価は
  秒単位が目安（いずれも同 GPU での推定）。

### (d) T4 では回さない理由

- ピーク VRAM 14.78 GB（M5 実測）に対し T4 の総量は 15.64 GB で、
  余裕は 0.86 GB しかない。実際、2026-12-02 の Colab 試行では
  整合性チェック（batch 32 の encode で 9.09 GiB を確保）が T4 で
  OOM した。
- T4 では学習が数時間規模に伸び、途中チェックポイントがないため、
  切断や OOM のたびに全工程がやり直しになる。

### (e) 実行結果（2026-12-04、Colab L4、seed 0）

- 精度：Task 1 **0.790** / Task 1-dim **0.785** / Task 2 0.952
  （answer_rate 1.0）。BCE 版再生成（0.774 / 0.755 / 0.953）との
  McNemar では Task 1-dim のみ有意な改善（+0.030、p=0.011）。
  Task 1 は +0.016 で有意でなく（p=0.181）、Task 2 は同点。
  凍結 EG2 との比較では 3 タスクすべて有意に上回った。
- コスト実測（costs.jsonl）：学習 6,175 秒（1.715 GPU-h、ピーク
  14.79 GB）、再抽出 3,639 秒（1.011 GPU-h）、合計 2.731 GPU-h。
  (c) の推定（M5 と同程度）は L4 上でも概ね妥当だった。
- 詳細と解釈は docs/PHASE4_RESULTS.md、数値は
  results/phase4_infonce/（mcnemar_infonce.csv 含む）。

## Phase 4-2：Qwen FT 再学習と制御アブレーション

### (a) 目的と背景

- M4 で学習した QLoRA アダプタは RunPod ボリューム喪失で失われたため、
  まず M4 と同一条件で再学習する（再現の確認も兼ねる）。
- M4 FT の Task 2 は文字生成で 0.195 まで崩壊し、回答率も 0.78 に落ちた
  （ZS は 0.334 / 0.96）。一方、M7 の文字ずれ診断では FT の Task 2 の
  回答が正解の 1 文字先に 73.3 / 77.7 / 59.9%（seed 0/1/2）集中し、
  1 文字戻すと 0.733 / 0.777 / 0.599 まで回復した。つまり「選択能力の
  喪失」ではなく「文字への写像の失敗」の疑いが強い。
- 本変種は、文字生成を迂回する P(Yes) スコアリングで選択能力そのものを
  測り、崩壊が (i) 選択能力の喪失か (ii) 生成・プロンプトの不一致かを
  切り分ける。なお本書の 4-2 節は repo 内に仕様がなかったため、
  2026-12-07 に M4 の実測とレビュー指示（pairwise P(Yes) argmax 評価、
  validation-tuned threshold、train-matched image order / SYSTEM_PROMPT）
  から新たに定義した。

### (b) 変更点

- 新規スクリプト `scripts/eval_qwen_controls.py`。制御は次の 4 点：
  - **A. eval プロンプト**：`run_qwen_eval.py` の PROMPTS（system なし、
    保存順＝render 先、drawing 後）で P(Yes) を測る。
  - **B. train-matched プロンプト**：学習時と同一の SYSTEM_PROMPT +
    QUESTION、画像順も学習時と同じ（drawing 先、render 後）で P(Yes) を測る。
    公式 items は [render, drawing] の保存順のため、A と B では画像順が
    逆になる。これが意図した制御である。
  - **C. validation-tuned threshold**：検証 2,000 ペアの P(Yes) で
    閾値を決め（精度最大、同点は 0.5 に近い方）、Task 1 / 1-dim の
    テストに適用する。0.5 での精度と併記する。
  - **D. Task 2 pairwise P(Yes) argmax**：4 候補それぞれと drawing の
    ペアで P(Yes)（train-matched プロンプト）を測り argmax を取る。
    文字生成の `run_qwen_eval.py` の予測があれば文字ずれ表も出す。
- P(Yes) は Yes/No の初回生成トークンの logits に対する softmax。
  トークン ID は実行時に tokenizer から解決し（"Yes"/"No" の単一
  トークンを優先、なければ " Yes"/" No"）、run_config.json に記録する。
- 学習スクリプト `scripts/train_qwen_lora.py` と評価スクリプト
  `scripts/run_qwen_eval.py` に `--revision` を追加した（既定は従来どおり
  HfApi で HEAD を解決するが、ノートブックでは M4 のリビジョン
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` を明示して再現性を確保する）。
  `configs/qwen3vl8b_finetune.yaml` のリビジョン TODO も同値で埋めた。
- 重みは Drive バンドルに含めない。Qwen/Qwen3-VL-8B-Instruct は公開・
  非ゲート（HF API で確認済み、2026-12-07 時点で HEAD が M4 の
  リビジョンと同一、BF16 合計 17,534,247,392 バイト）でトークン不要の
  ため、Colab 内で `snapshot_download` により直接取得する。既存の
  学習・評価スクリプトも HF から直接読む設計になっている。

### (c) 実行コマンドライン

```bash
python3 scripts/build_qwen_train_jsonl.py --out-dir results/qwen3vl8b_ft
python3 scripts/train_qwen_lora.py --load-4bit --max-samples 32 \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --out results/qwen_smoke_ft/adapter   # スモークテスト（全経路確認）
python3 scripts/train_qwen_lora.py --load-4bit \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --train results/qwen3vl8b_ft/train.jsonl --val results/qwen3vl8b_ft/val.jsonl \
  --train-manifest manifests/train_pairs_20000.jsonl \
  --val-manifest manifests/val_pairs_2000.jsonl \
  --out results/qwen3vl8b_ft/adapter --seed 13
python3 scripts/run_qwen_eval.py --adapter results/qwen3vl8b_ft/adapter \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --tasks task1,task1_dim,task2 --out-dir results/qwen3vl8b_ft
python3 scripts/eval_qwen_controls.py --adapter results/qwen3vl8b_ft/adapter \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --tasks task1,task1_dim,task2 --out-dir results/qwen3vl8b_ft_controls
python3 scripts/eval_qwen_controls.py \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --tasks task1,task1_dim,task2 --out-dir results/qwen3vl8b_zs_controls
```

### (d) 想定 VRAM と所要時間（推定。M4 実測が基準）

- 学習：M4 実測は RTX 4090 で 10,979 秒（3.05 GPU-h）、ピーク VRAM
  9.2 GB（4-bit + grad ckpt）。L4 では 1.2〜1.5 倍として約 3.5〜4.5 時間
  （推定）。評価：M4 実測はピーク VRAM 17.7〜18.0 GB（BF16 ベース＋
  マージ済みアダプタ）で、L4（24 GB）には収まるが T4（15.64 GB）には
  収まらない。**T4 では回さない**。
- 制御評価：P(Yes) は 1 forward / 件で、M4 の文字生成（約 0.18 秒/件）
  と同程度のペースと見込む。検証 2,000 × 2 変種＋テスト 2,000 × 2 変種
  ＋Task 2 4,000 件で約 12,000 forward、モデル 1 件あたり約 35〜40 分
  （推定）。FT＋ZS で約 1.2 時間。文字生成評価は M4 実測で 3 タスク
  合計 621 秒。
- セッション全体（重み取得＋準備＋学習＋評価＋制御）は L4 で約 5〜6 時間
  （推定）。学習に途中チェックポイントはないため、切断時は step 0 から
  やり直しになる。アダプタは学習直後に Drive へ同期する。

### (e) 実行結果（2026-12-08 実行済み）

- L4 で実行。学習 35,112 秒（9.75 GPU-h、1,250 step、最終 loss
  0.1005、平均 train_loss 0.1385）、評価ピーク VRAM 17.74〜18.02 GB。
  セッション全体で合計 13.191 GPU-h（costs.jsonl、22 行）。
- 文字生成（再学習 FT）：Task 1 0.744 / Task 1-dim 0.721 / Task 2
  0.075（answer_rate 0.767）。M4 と同様に Task 2 は崩壊した。
- 文字ずれ表：one-past 0.887（M7 seed 0 の 0.733 より強い）、
  1 文字戻すと 0.887 まで回復。
- P(Yes) 制御：FT は Task 1 eval 0.747 / train-matched 0.815、
  Task 1-dim eval 0.728 / train-matched 0.799、Task 2 pairwise
  argmax **0.972**。ZS は Task 1 eval 0.648 / train-matched 0.659、
  Task 1-dim eval 0.638 / train-matched 0.635、Task 2 pairwise
  argmax 0.765。崩壊はデコードの問題であり、識別能力の喪失では
  ないことが同一モデル内の対比で確認できた。
- 詳細と解釈は docs/PHASE4_RESULTS.md、数値は
  results/phase4_qwen/（shift_task2.csv 含む）。

## Phase 4-3：SigLIP 2 部分更新

### (a) 変更点

- 新規スクリプト `scripts/train_siglip2_partial.py`。EG2 版の構造を
  そのまま使い、モデル読込と forward だけを SigLIP 2
  （transformers の AutoModel / AutoProcessor、`get_image_features`）
  に差し替えた。scope 選択は共通ヘルパー
  `bluecad_cost.partial`（discover_blocks / select_scope）を流用。
  設定は `configs/partial_siglip2.yaml`。
- 更新範囲：視覚エンコーダの最後の 2 ブロック＋画像側プーリング経路
  （vision post-layernorm と attention pooling head）。テキスト側は
  凍結。block list の principal 名は transformers の版により変わり
  うるため、まず `--probe` を実行して表示された名前を `--scope` に
  使う（想定形は `last_k:vision_model.encoder.layers:2`）。
- 学習可能パラメータ数の見込み：**21,264,384**（推定。base の
  hidden 768 / intermediate 3072 からのアーキテクチャ計算：
  視覚ブロック 7,087,872 × 2 + pooling head 7,087,104 +
  post-layernorm 1,536。実測は `--probe` の出力で確定する）。
- 整合性チェックの許容誤差は 2e-2（コサイン偏差）。抽出側は純 BF16
  読込、学習側は FP32 マスター＋BF16 autocast で精度条件が異なる
  ため、EG2 版の 1e-3 より緩めている。初回 GPU 実行で実測値を確認し、
  不適切なら見直す（現時点では未検証）。
- 保存したエンコーダは `extract_features.py --encoder siglip2
  --model-path <encoder dir>` でそのまま再抽出できる
  （save_pretrained 形式＋プロセッサ同梱）。

### (b) 実行コマンドライン

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 scripts/train_siglip2_partial.py --probe
python3 scripts/train_siglip2_partial.py --check-consistency 64
python3 scripts/train_siglip2_partial.py \
  --scope 'last_k:vision_model.encoder.layers:2' --seed 0 \
  --out-dir results/siglip2_partial
python3 scripts/extract_features.py --encoder siglip2 \
  --model-path results/siglip2_partial/encoder \
  --images manifests/images_all.jsonl \
  --out results/siglip2_partial/features/features.npz
python3 scripts/train_head.py \
  --features results/siglip2_partial/features/features.npz \
  --out results/siglip2_partial/head/head.pt
python3 scripts/eval_frozen.py \
  --features results/siglip2_partial/features/features.npz \
  --head results/siglip2_partial/head/head.pt \
  --items-dir data/official_items \
  --out-dir results/siglip2_partial
```

### (c) 想定 VRAM と所要時間（推定）

- 学習：ピーク VRAM は 9〜12 GB 程度（推定。視覚タワーが EG2 より
  小さく学習可能パラメータも同規模のため M5 の 14.78 GB を下回る
  見込みだが未実測。`--probe` で先に測る）。所要時間は M5 学習の
  0.5〜0.75 倍、2,400〜3,600 秒程度（推定、計算量比からの目安）。
- 再抽出：M3 の SigLIP 2 凍結抽出は RTX 4090 で 592 秒（実測）。
  部分更新後の再抽出も 600〜900 秒程度（推定）。head 学習・評価は
  M5 と同じく秒単位（推定）。

### (d) T4 では回さない理由

- VRAM の推定上は収まる可能性があるが未実測であり、まず安定した
  GPU で `--probe` の実測（VRAM・step 時間・principal 名）を確定
  させる必要がある。
- 学習＋再抽出で長時間セッションになるうえ途中チェックポイントが
  なく、T4 の速度では切断・やり直しのリスクが見合わない。A100
  （または L4）で probe → 本実行の順を守る。

### (e) 実行結果（2026-12-07、L4、seed 0）

- 精度：Task 1 **0.765** / Task 1-dim **0.734** / Task 2 **0.938**
  （answer_rate 1.0）。凍結 SigLIP 2（0.742 / 0.677 / 0.872）
  に対し Task 1-dim +0.057（p=0.0043）、Task 2 +0.066
  （p=5.3e-10）で有意に改善。Task 1 は +0.023 で有意でない
  （p=0.142）。
- EG2 部分更新 BCE 版（0.774 / 0.755 / 0.953）との比較では 3 タスク
  すべて有意差なし。InfoNCE 版（0.790 / 0.785 / 0.952）との比較
  では Task 1-dim でのみ InfoNCE が有意に優位（−0.051、
  p=0.00042）。現時点の最良は InfoNCE 版のまま。
- probe 実測：学習可能パラメータ 21,264,384（推定値と一致）、
  principal 名 `vision_model.encoder.layers`（想定形どおり）。
  **ピーク VRAM は 2.07 GB** で、(c) の見込み 9〜12 GB を大きく
  下回った。学習の台帳ピークも 2.14 GB。T4（15.64 GB）でも
  VRAM は余裕で収まる水準であり、(d) の判断は VRAM の観点では
  過剰に慎重だったことになる。
- コスト（台帳実測、L4）：学習 373.2 秒（0.104 GPU-h）、再抽出
  299.3 秒（0.083 GPU-h）、全工程合計 0.210 GPU-h。EG2 部分更新
  の学習 6,284 秒の約 1/17 と大幅に速い。
- 詳細は docs/PHASE4_RESULTS.md の 4-3 節と
  results/phase4_siglip2/mcnemar_siglip2.csv を参照。分析スクリプト
  は scripts/analyze_phase4_siglip2.py。

## 実装とテストの状況（2026-12-02）

- 実装済み：`--loss infonce` / `--temperature`（EG2 スクリプト）、
  `src/bluecad_cost/contrastive.py`、`scripts/train_siglip2_partial.py`、
  `configs/partial_embeddinggemma2_infonce.yaml`、
  `configs/partial_siglip2.yaml`。
- 単体テスト：`tests/test_phase4.py` を追加し、全 48 件通過
  （InfoNCE 参照実装の既知値検証、EG2 のデフォルト挙動が bce のまま
  であること、SigLIP 2 の scope 選択と学習可能パラメータ見込みの
  検証を含む）。torch が必要な学習ループ自体はローカルでは
  未実行であり、初回 GPU 実行時に `--probe` と
  `--check-consistency` で確認する。
- Colab ノートブック：4-1（`colab/phase4_infonce.ipynb`）と 4-3
  （`colab/phase4_siglip2_partial.ipynb`）は 2026-12-04 に作成し、
  4-2（`colab/phase4_qwen_control.ipynb`）は 2026-12-07 に作成した。
  いずれも再生成ノートブックと同じ構成（Drive マウント→部品取得・検証→
  実行→成果物の Drive 同期）で、Drive の bluecad-regen フォルダに配置済み。
