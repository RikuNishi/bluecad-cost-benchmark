# REGEN Phase 1 — 凍結特徴の再生成と Phase 1-1 コサインベースライン

作成: 2026-12-02。再生成は Google Colab（A100）で `colab/regenerate_frozen_features.ipynb`
を実行し、成果物は Drive `bluecad-regen/outputs/results/`（同一名フォルダが複数あるうち
最も完全なもの）から `results/regen_frozen/` へ取得した。

## 1. 取得した成果物と検証

取得先 Drive フォルダ: `outputs/results`（id `1WWJVrmc-6Y3ZeRubC5y2ktjB9tjbiN5h`）。
他にも途中段階の `results` フォルダが4つあったが、両エンコーダの metrics / predictions /
head が揃うのはこのフォルダのみ。

| ファイル | 内容 |
|---|---|
| `siglip2/features.npz`, `embeddinggemma2/features.npz` | 凍結特徴（下記） |
| `{encoder}/head.pt` | 共通ヘッド（seed 0、検証閾値つき） |
| `{encoder}/task1|task1_dim|task2_metrics.json` | 再生成 run の metrics |
| `{encoder}/task1|task1_dim|task2_predictions.jsonl` | 予測（各1,000件） |
| `costs.jsonl` | Colab run のコスト記録（A100、抽出・学習・推論） |

### features.npz の中身（実測）

- キー: `image_ids`, `features`, `model_id`, `revision`
- 両エンコーダとも `features` は (36366, 768) float32、L2 正規化済み（ノルム≈1.0）
- SigLIP 2: snapshot `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`
- EmbeddingGemma 2: snapshot `f9972ac22e696a105c482202646979e33e4b5a1e`

### 精度の検証（metrics.json 実物 vs M3 記録）

ブラウザ経由で報告された再生成値と metrics.json 実物は**全6セル一致**した。

| エンコーダ | Task 1 | Task 1-dim | Task 2 |
|---|---:|---:|---:|
| SigLIP 2（再生成 seed 0） | 0.742 | 0.677 | 0.872 |
| SigLIP 2（M3 記録 seed 0） | 0.725 | 0.670 | 0.872 |
| EmbeddingGemma 2（再生成 seed 0） | 0.745 | 0.665 | 0.854 |
| EmbeddingGemma 2（M3 記録 seed 0） | 0.740 | 0.664 | 0.853 |

Task 2 はほぼ完全一致。Task 1 / 1-dim は +0.001〜+0.017 の範囲で再生成側が高い。
抽出条件の細部（GPU・ライブラリ版）の差によるもので、桁違いの不一致ではないため、
再生成は成功と判断する。以後の Phase 1 集計は再生成値を正とする。

## 2. Phase 1-1: ヘッドなしコサイン類似度ベースライン

スクリプト: `scripts/analyze_cosine_baseline.py`（再生成特徴に対する CPU 分析。
学習・抽出 run ではない）。結果 CSV: `results/regen_frozen/cosine_baseline.csv`。

方法:

- ペアスコアは凍結特徴そのままの cos(d, r)（ヘッド・学習なし、学習ペア数 0）。
- Task 2: 4候補の cos(d, r_k) の argmax。
- Task 1 / 1-dim: cos(d, r) >= 閾値で yes。閾値は共通ヘッドと同じ方針で、
  検証2,000ペア（`manifests/val_pairs_2000.jsonl`）の精度最大化
  （`bluecad_cost.head.best_threshold` を流用）。検証ラベルで閾値を選んでいる
  ため、この条件も「ゼロショット」とは呼ばない。
- ROC-AUC はテスト項目の cos スコアに対する rank-based AUC。

### 結果（accuracy_all、全問分母）

| エンコーダ | 条件 | Task 1 | Task 1-dim | Task 2 |
|---|---|---:|---:|---:|
| SigLIP 2 | コサイン（ヘッドなし、0 pairs） | 0.675 | 0.565 | 0.788 |
| EmbeddingGemma 2 | コサイン（ヘッドなし、0 pairs） | 0.649 | 0.545 | 0.777 |
| SigLIP 2 | 訓練済みヘッド（20,000 pairs、再生成） | 0.742 | 0.677 | 0.872 |
| EmbeddingGemma 2 | 訓練済みヘッド（20,000 pairs、再生成） | 0.745 | 0.665 | 0.854 |
| Qwen3-VL 8B | ゼロショット（M4 実測、参考） | 0.653 | 0.632 | 0.334 |

補助指標（コサイン条件）:

| エンコーダ | 閾値（検証で決定） | 検証精度 | Task 1 ROC-AUC | Task 1-dim ROC-AUC |
|---|---:|---:|---:|---:|
| SigLIP 2 | 0.7833 | 0.644 | 0.717 | 0.705 |
| EmbeddingGemma 2 | 0.8558 | 0.645 | 0.708 | 0.683 |

読み取り:

- Task 2 では、ヘッドなしコサインでも 0.78〜0.79 に達し、Qwen ゼロショット
  （0.334）を大きく上回る。ただし訓練済みヘッド（0.854〜0.872）には届かず、
  ヘッドの寄与は +0.08 程度残る。
- Task 1 のコサインは Qwen ゼロショットと同程度（0.65〜0.68）で、ヘッドが
  +0.07〜0.10 上乗せする。
- Task 1-dim のコサイン精度（0.545〜0.565）は大きく落ちるが、ROC-AUC は
  0.68〜0.71 ある。閾値は検証ペア（通常描画）で決めたものを dim 描画にも
  そのまま使う設計（全条件で同じ検証集合を使う取り決め）であり、順位づけの
  信号はあるが閾値の転移が悪い、という切り分けになる。
- CSV の `cosine_no_head` 行（train_pairs=0）が、学習曲線図の「0 pairs
  （ヘッドなし）」点としてそのまま使える。

## 3. ノートブックの版固定（副次対応）

EG2 抽出は sentence-transformers の版不整合で一度失敗した（5.7.0 / 6.0.0 では
EG2 の modules.json が要求するモジュール構成と合わない）。対策として
`colab/regenerate_frozen_features.ipynb` の依存インストールセルを変更した:

- import 可否だけでなく sentence-transformers の版数（>= 6.1）まで確認する。
- インストール時に `sentence-transformers==6.1.0` を明示固定する
  （プリインストール版が import できるだけでは不足だったため）。

変更後のノートブック（22,483 bytes、sha256
`cb332d707fe31ef93c394bce9e24ee6db8618d9453879a75fc88f65b251a7ca7`）と
`bundle_manifest.txt` の該当行は、Drive 側（同一 file id）へ差し替え済みで、
Drive 側のサイズ・MD5 がローカルと一致することを確認した。
