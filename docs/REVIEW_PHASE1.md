# レビュー Phase 1 再集計（集計CSVのみ）

外部レビュー（gemini4neon）の Phase 1 のうち、リポジトリに残る集計CSV
だけで再計算できる項目を実施した。新規の推論・学習は行っていない。
実行は次で行う。

```bash
python3 scripts/analyze_review_phase1.py
```

出力先は `results/review_phase1/` である。

## 1. Qwen FT Task 2 の混同行列と文字ずれ

元データは `results/review_followup/shift_confusion.csv` とし、
正解ラベル A–D、抽出された予測文字 A–E の 4×5 行列を seed 別に
再集計した。完全な表は
`results/review_phase1/qwen_task2_confusion_by_seed.csv`、
3 seed 平均は `qwen_task2_confusion_mean3.csv` にある。

### seed 0

| 正解 | A | B | C | D | E | 合計 |
|---|---:|---:|---:|---:|---:|---:|
| A | 139 | 103 | 0 | 3 | 13 | 258 |
| B | 10 | 37 | 190 | 2 | 2 | 241 |
| C | 5 | 10 | 9 | 237 | 1 | 262 |
| D | 15 | 7 | 4 | 10 | 203 | 239 |

### seed 1

| 正解 | A | B | C | D | E | 合計 |
|---|---:|---:|---:|---:|---:|---:|
| A | 129 | 118 | 1 | 3 | 7 | 258 |
| B | 2 | 32 | 205 | 2 | 0 | 241 |
| C | 3 | 5 | 13 | 241 | 0 | 262 |
| D | 5 | 1 | 5 | 15 | 213 | 239 |

### seed 2

| 正解 | A | B | C | D | E | 合計 |
|---|---:|---:|---:|---:|---:|---:|
| A | 176 | 71 | 1 | 7 | 3 | 258 |
| B | 8 | 56 | 175 | 2 | 0 | 241 |
| C | 14 | 9 | 25 | 214 | 0 | 262 |
| D | 45 | 4 | 3 | 48 | 139 | 239 |

### 3 seed 平均（件数）

| 正解 | A | B | C | D | E | 合計 |
|---|---:|---:|---:|---:|---:|---:|
| A | 148.000 | 97.333 | 0.667 | 4.333 | 7.667 | 258 |
| B | 6.667 | 41.667 | 190.000 | 2.000 | 0.667 | 241 |
| C | 7.333 | 8.000 | 15.667 | 230.667 | 0.333 | 262 |
| D | 21.667 | 4.000 | 4.000 | 24.333 | 185.000 | 239 |

### exact / one-past / その他

| seed | exact | 一文字後ろ | 一文字前 | その他（合計） | 戻し採点（診断値） |
|---:|---:|---:|---:|---:|---:|
| 0 | 195（19.5%） | 733（73.3%） | 24（2.4%） | 72（7.2%） | 0.733 |
| 1 | 189（18.9%） | 777（77.7%） | 12（1.2%） | 34（3.4%） | 0.777 |
| 2 | 305（30.5%） | 599（59.9%） | 20（2.0%） | 96（9.6%） | 0.599 |
| 3 seed 平均 | 229.667（22.967%） | 703.000（70.300%） | 18.667（1.867%） | 67.333（6.733%） | 0.703 |

「その他」は一文字前を含む、exact でも一文字後ろでもない全件である。
exact と一文字後ろの合計は seed 0 / 1 / 2 でそれぞれ 92.8% / 96.6% /
90.4% であった。

再計算した exact、一文字後ろ、戻し採点は
`results/review_followup/shift_task2.csv` と完全に一致し、
`docs/REVIEW_FOLLOWUP.md` の一文字後ろ 73.3% / 77.7% / 59.9%、
戻し採点 0.733 / 0.777 / 0.599 とも一致した。各 seed の混同行列の
合計は 1,000 件である。

## 2. McNemar 検定：指定された集計からは計算不可

部分更新 EG2 と凍結 EG2 の pairwise な fixed / broken は、
`results/m7/error_overlap.csv` には含まれていない。同ファイルの列は
`task, seed, n_items, all_failed, only_one_failed, none_failed` であり、
`scripts/analyze_m7.py` の定義では、5 条件全体について「全条件が失敗」
「ちょうど 1 条件だけ失敗」「全条件が正解」の item 数を数えたものである。
どの条件同士が discordant かは保持されていない。

したがって、Task 1 / Task 1-dim / Task 2 の全 3 seed（計 9 組）について、
部分更新 vs 凍結 EG2 の McNemar exact p 値と精度差の 95% CI は計算
できない。`results/review_phase1/mcnemar_partial_vs_frozen.csv` には、
数値を作らず、全行を `not_computable` として理由を記録した。

（2026-12-02 追記）部分更新 vs 凍結の上記記録はそのまま未計算である。
一方、凍結2条件間（SigLIP 2 vs EG2、seed 0）の McNemar は、再生成した
item 単位の予測から計算できた。結果は `results/regen_frozen/mcnemar_frozen.csv`
と `docs/REGEN_PHASE1.md` §5 にある。部分更新との比較は部分更新の
再生成後に行う。

## 3. 重複分析：集計値で言える範囲と限界

`results/review_followup/overlap_strata.csv` から、train 層と clean 層の
精度差を再集計した。seed 別の完全な表は
`results/review_phase1/overlap_train_clean_by_seed.csv`、利用可能な seed の
平均は `overlap_train_clean_summary.csv` にある。Qwen ZS は seed 0 のみである。

### train − clean（3 seed 平均、ZS は seed 0）

| タスク | SigLIP 2 | EG2 凍結 | EG2 部分更新 | Qwen FT | Qwen ZS |
|---|---:|---:|---:|---:|---:|
| Task 1 | −0.060 | −0.093 | −0.041 | +0.238 | +0.097 |
| Task 1-dim | −0.075 | −0.004 | −0.026 | +0.256 | +0.091 |
| Task 2 | −0.017 | +0.013 | +0.003 | −0.016 | +0.010 |

集計値の範囲では、Task 1 / 1-dim の Qwen FT にだけ大きな train 層優位が
見られ、エンコーダ条件には同程度の優位は見られない。ただし、これは
ラベルを混ぜた層別精度の記述であり、交絡を除去した効果ではない。

交絡除去に必要な再計算は、この CSV からは実行できない。
`overlap_strata.csv` の列は `task, condition, seed, stratum, n, correct,
accuracy_all, expected, check` のみで、item 単位の正解ラベル、または
stratum × ラベル別の `n / correct` がない。そのため次は算出できない。

- Task 1 / 1-dim の負例（No）のみを対象とする train 層対 clean 層の比較
- Task 1-dim の負例を `easy_neg / hard_neg` に分けた比較
  （subgroup 列、または stratum × subgroup 別の件数もない）
- 正例 500 問と重複なし負例を 50:50 に再重み付けした balanced accuracy

よって、Phase 1-2 については「Qwen FT の train 層優位が正例・負例の
どちらに由来するか」および「真のリーク効果の有無」は、現在の集計CSV
だけでは確定できない。項目ごとの可否と不足情報は
`results/review_phase1/overlap_reweighting_feasibility.csv` に記録した。

（2026-12-02 追記）凍結2条件（seed 0）については、再生成した item 単位
の予測から交絡除去の再分析を実施した。結果は
`results/regen_frozen/deconfounded.csv` と `docs/REGEN_PHASE1.md` §4
にある。重要な前提として、Task 1 / 1-dim の train_overlap 層は全件が
負例（正例は全て clean 層）であり、上記の pooled な train − clean は
ラベル混合比の交絡を含む。負例のみの比較では凍結条件に系統的な
train 層優位は認められなかった。Qwen 条件と他 seed については
未実施のままである。

## 4. 検証

`results/review_phase1/validation_checks.csv` に 64 件の検証を記録した。
内訳は、混同行列・文字ずれ・重複層の合計に関する 63 件が `ok`、
McNemar 入力スキーマに関する 1 件が `not_computable` である。不一致は
なかった。重複層については、39 条件セル全てで
train + val + clean の件数・正解数が overall と一致した。
