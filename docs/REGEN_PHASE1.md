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

## 4. Phase 1-2: 重複の交絡除去の再分析（凍結2条件、seed 0）

スクリプト: `scripts/analyze_deconfounded.py`。結果 CSV:
`results/regen_frozen/deconfounded.csv`。`docs/REVIEW_PHASE1.md` §3 で
集計CSVのみでは計算不可と記録した項目を、再生成した item 単位の予測で
実施した。

方法:

- 重複ストラタムは 2026-11-11 の診断（`scripts/analyze_review_followup.py`）
  と同じ定義で item 単位に再構成した。item の参照部品は画像パスの
  `sample_\d+`、マニフェストの参照部品は `drawing_model / render_model`。
  seed 0 の学習マニフェストと共有すれば train_overlap、検証マニフェスト
  とのみ共有すれば val_overlap、どちらとも共有しなければ clean。
  重複の意味は「自前の学習ペアと公式評価アイテムが参照部品を共有」
  であり、split リークではない。
- 検証: 再構成した層サイズは 2026-11-11 診断と全タスクで完全一致
  （Task 1 / 1-dim: train 121 / val 16 / clean 863、Task 2: 549 / 44 /
  407）。予測から再計算した精度は全6セルで metrics.json と一致した。

### 層の構成に関する構造的な発見

Task 1 / 1-dim では、**正例500件は全て clean 層**にあり、train_overlap
（121件）と val_overlap（16件）は**全件が負例**だった。したがって
train_overlap / val_overlap 層の balanced accuracy は定義できない
（感度が存在しない）。層別の pooled 精度（REVIEW_PHASE1 §3 の
train − clean）は、正例・負例の混合比の違いそのものを含む交絡した
比較だったことになる。交絡除去後の比較は、負例のみ（特異度）の
train 対 clean、正例（感度、全て clean）、および全体・clean の
balanced accuracy で行う。

### 負例のみ（特異度）の精度: train_overlap 対 clean

| タスク | 条件 | train（n=121） | clean（n=363） | easy_neg train / clean | hard_neg train / clean |
|---|---|---:|---:|---|---|
| Task 1 | SigLIP 2 | 0.678（82） | 0.678（246） | 0.679 / 0.749 | 0.677 / 0.602 |
| Task 1 | EG2 | 0.777（94） | 0.752（273） | 0.821 / 0.775 | 0.738 / 0.727 |
| Task 1-dim | SigLIP 2 | 0.455（55） | 0.441（160） | 0.554 / 0.508 | 0.369 / 0.369 |
| Task 1-dim | EG2 | 0.736（89） | 0.705（256） | 0.768 / 0.733 | 0.708 / 0.676 |

括弧内は正解数。easy_neg / hard_neg は公式 `meta.tier` による内訳
（train 層は easy 56 / hard 65、clean 層は easy 187 / hard 176）。

### 正例（感度）と balanced accuracy

正例は全て clean 層のため、感度は clean = 全体である。

| タスク | 条件 | 感度（正例 500件） | balanced（全体） | balanced（clean のみ） |
|---|---|---:|---:|---:|
| Task 1 | SigLIP 2 | 0.816（408） | 0.742 | 0.747 |
| Task 1 | EG2 | 0.740（370） | 0.745 | 0.746 |
| Task 1-dim | SigLIP 2 | 0.916（458） | 0.677 | 0.678 |
| Task 1-dim | EG2 | 0.620（310） | 0.665 | 0.663 |

全体の balanced accuracy は、テスト集合自体が正例・負例 50:50 のため
通常の精度と一致する。val_overlap 層は負例16件のみで、特異度は
Task 1 で SigLIP 2 0.375 / EG2 0.500、Task 1-dim で 0.250 / 0.625 と
件数が少なく解釈は控える。

### Task 2（正負ラベルなし、精度のみ）

| 条件 | train（n=549） | val（n=44） | clean（n=407） |
|---|---:|---:|---:|
| SigLIP 2 | 0.849（466） | 0.886（39） | 0.902（367） |
| EG2 | 0.863（474） | 0.818（36） | 0.845（344） |

### 解釈

- 凍結2条件では、負例のみに限っても train_overlap 層が clean 層を
  系統的に上回ることはない（Task 1 の SigLIP 2 は同値、EG2 は +0.025、
  Task 1-dim は +0.014 / +0.030 で、いずれも train 層 n=121 の範囲の
  小さな差）。Task 2 でも方向は条件によりまちまちである。重複による
  精度の水増しは、凍結条件については交絡除去後も認められない。
- REVIEW_PHASE1 §3 の pooled な train − clean（Task 1 で SigLIP 2
  −0.060、EG2 −0.093 等）は、train 層が負例のみで構成されるための
  見かけの差を含む。ラベル別に見れば符号・大きさとも印象が変わる。
- 参考: 2026-11-11 に報告した Qwen FT（seed 0）の Task 1 train 層
  0.975 も、同じ層構成のもとでは「負例のみの層での特異度」に相当する
  値だったことになる（seed 0 の層定義に基づく。Qwen の予測自体は
  今回再計算していない）。
- 追記（2026-12-03）: 部分更新の交絡除去も実施した
  （`docs/REGEN_PARTIAL.md` §3、`results/regen_partial/deconfounded.csv`）。
  部分更新の精度は clean 層でも train 層と同等かそれ以上で、水増しは
  認められない。Task 1 の改善は感度の改善によるもので、負例側の
  train 層では改善していない。

## 5. Phase 1-3: McNemar 検定（凍結2条件間、seed 0）

結果 CSV: `results/regen_frozen/mcnemar_frozen.csv`。SigLIP 2 と EG2 の
item 単位ペア比較。p 値は discordant ペアに対する二項検定による
exact 両側 McNemar、95% CI はペア差に対する Wald 区間である。

| タスク | 両方正解 | 両方不正解 | SigLIP のみ正解 | EG2 のみ正解 | 精度差（SigLIP − EG2） | 95% CI | exact p |
|---|---:|---:|---:|---:|---:|---|---:|
| Task 1 | 630 | 143 | 112 | 115 | −0.003 | [−0.033, +0.027] | 0.894 |
| Task 1-dim | 469 | 127 | 208 | 196 | +0.012 | [−0.027, +0.051] | 0.584 |
| Task 2 | 775 | 49 | 97 | 79 | +0.018 | [−0.008, +0.044] | 0.200 |

3タスクとも精度差は有意でなく（全て CI が 0 を含む）、凍結2条件の
差は seed 0 の範囲では誤差水準である。

追記（2026-12-03）: 部分更新 vs 凍結 EG2 の McNemar を実施した
（`docs/REGEN_PARTIAL.md` §2、`results/regen_partial/mcnemar_partial_vs_frozen.csv`）。
Task 1-dim（差 +0.090、p = 8.2e-08）と Task 2（差 +0.099、
p = 2.6e-19）では部分更新の優位が高度に有意。Task 1 は境界線上
（差 +0.029、exact p = 0.054）で、5% 水準では有意でない。
