# Phase 4 計画：部分更新の追加変種（2026-12-02 実装準備完了、GPU 実行は未実施）

レビュー follow-up の Phase 4（GPU 追加実験）のうち、2 変種の実装を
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
- Colab ノートブック化はまだしない。A100 確保の見通しが立った時点で、
  再生成ノートブックと同じ構成（Drive マウント→部品取得・検証→
  実行→成果物の Drive 同期）で作る。
