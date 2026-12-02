# コスト集計の再構成（Phase 1-4）

外部レビュー（gemini4neon）の Phase 1-4（コスト集計の不備修正）への対応。
元の全コスト台帳 `results/costs.jsonl` は RunPod ボリューム削除で喪失して
おり、残っている記録だけで再構成した。推定・補間・GPU 間の時間換算は
一切していない。再構成表は `results/cost_reaggregated.csv`
（生成: `python3 scripts/reaggregate_costs.py`）。

## 1. 棚卸し結果

| 資産 | 状態 |
|---|---|
| `results/costs.jsonl`（全実行の台帳） | **喪失**（ボリューム上のみ） |
| `results/m6/summary/main_table.csv` / `learning_curves.csv` / `cumulative_cost.csv` | **喪失**（ボリューム上のみ。docs に転記値あり） |
| `results/m6/legacy_cost_mapping.csv`、`results/m6/costs/`（scope 別台帳） | **喪失** |
| `results/m7/cost_accuracy.csv` | 現存。ただし生成元の main_table.csv が無いため再生成は不可 |
| `results/regen_frozen/costs.jsonl`（Colab 再生成、A100、9 件） | 現存。唯一残った生台帳 |
| `results/cost_log.jsonl` | 現存するが M2 デモのダミー 1 件のみ（喪失した台帳とは別ファイル） |
| docs/M3・M4・M5_RESULTS.md の工程別コスト表、docs/M6_RESULTS.md の seed 別合計 | 現存。再構成の一次資料 |
| `scripts/summarize_m6.py` | 現存。git 上で M6 実行時（c389063）から変更なし |

### レビュー指摘の実在確認

- **main_table の空白セル**: 実ファイルは喪失のため直接確認はできないが、
  空白の存在は docs/M6_RESULTS.md・docs/M7_RESULTS.md・論文 §6 に記録
  されており、発生原因はコード上で特定できた（§2）。
- **cumulative_cost.csv の列ずれ**: 実ファイルは喪失のため検証・再現は
  **不可**。現行 `summarize_m6.py`（M6 実行時と同一版）の列定義
  （fieldnames と dict キー）は一致しており、フィクスチャ実行では
  列ずれは再現しなかった（列対応の回帰テストを追加した、§2）。
  ボリューム上の実ファイルがどのような経緯でずれたかは、一次記録が
  残っておらず判別できない。
- **`results/m7/cost_accuracy.csv` の見た目の空欄は列ずれではない**:
  `cost_reading_m7.py` の仕様どおりの出力で、コスト既知の勝者が居ない
  タスクでは `condition` が空欄になり、コスト欠落の条件名が
  `eligible_missing_cost` に入る（status は `incomplete_costs`）。

## 2. 修正した不備（summarize_m6.py）

空白セルの根本原因は集計スクリプトの帰属（attribution）方式にあった:
台帳レコードは scope 別ファイル（`results/m6/costs/**`）か手作りの
legacy mapping に run_id が載っている場合にだけ集計へ入り、載っていない
レコードは**無言で除外**されていた。M4/M5 期の seed 0 の実行
（部分更新・Qwen FT）は台帳本体に追記されたが mapping への登録が
漏れたため、main_table の `gpu_hours_seed0` が空欄になった。

修正内容（`scripts/summarize_m6.py`）:

1. `attributed_records` が帰属できなかったレコードも返すようにし、
   `summarize` が件数・GPU 時間合計・run_id 一覧を **stderr に警告**
   として出すようにした。欠落が無言で消えることはなくなる。
2. cumulative 表で想定外の scope 形式を無言で skip していた箇所も、
   run_id 付きの警告を出すようにした。
3. テスト追加（`tests/test_m6.py`）: 帰属漏れレコードがある場合に
   警告が出て、かつその時間が集計に混入しないこと;
   `cumulative_cost.csv` のヘッダ順と列ごとの値の対応（列ずれ回帰）。

なお、main_table.csv / cumulative_cost.csv 自体の再生成は、台帳と
mapping が喪失しているため**再構成不可**である。修正は再発防止であり、
過去の表の復元ではない。

## 3. 再構成したコスト表（要約）

全文は `results/cost_reaggregated.csv`（31 行）。条件 × 工程 × GPU の
内訳は以下のとおり。**GPU 時間は機種が異なれば直接比較できない**
（論文 §6 の記載どおり）。比較は同一 GPU の中でのみ行うこと。

### RTX 4090（M3 / M4、seed 0）

| 条件 | 抽出 | 学習 | 評価 | 合計 |
|---|---:|---:|---:|---:|
| SigLIP 2 凍結 | 592 秒 / 0.165 GPU-h | head 1.2 秒 | 0.8 秒 | 0.165 GPU-h |
| EG2 凍結 | 1,820 秒 / 0.506 GPU-h | head 1.1 秒 | 0.7 秒 | 0.506 GPU-h |
| Qwen ZS | — | — | 推論 633.6 秒 / 0.176 GPU-h | 0.176 GPU-h |
| Qwen FT | — | QLoRA 10,979.2 秒 / 3.0498 GPU-h | 推論 621.2 秒 / 0.1725 GPU-h | 3.222 GPU-h |

同一 GPU 内の比較: 凍結抽出は EG2 が SigLIP 2 の約 3.1 倍の時間。
Qwen FT の学習だけで凍結系の全工程の 6〜18 倍の GPU 時間がかかる。

### RTX PRO 4000 Blackwell（M5、seed 0）

| 条件 | 学習（エンコーダ） | 再抽出 | 学習（head） | 評価 | 合計 |
|---|---:|---:|---:|---:|---:|
| EG2 部分更新 | 4,779 秒 / 1.328 GPU-h | 3,130 秒 / 0.870 GPU-h | 2.5 秒 / 0.001 GPU-h | 1.7 秒 / 0.0005 GPU-h | 2.198 GPU-h（台帳の未丸め値。工程表の丸め値の単純合計は 2.200） |

### RTX PRO 4500 Blackwell（M6、seeds 1–2）

seed 別の合計のみが残っており、**工程別内訳は台帳喪失のため
再構成不可**。

| 条件 | seed 1 | seed 2 |
|---|---:|---:|
| SigLIP 2 凍結 | 0.449 | 0.449 |
| EG2 凍結 | 1.429 | 1.429 |
| EG2 部分更新 | 1.610 | 1.641 |
| Qwen FT | 5.016 | 4.908 |

（凍結系は共有の union 抽出を各 seed に全額計上する M6 の規約による。
seed 0 セルは M3/M4/M5 の実行そのものを再利用している。）

### NVIDIA A100-SXM4-80GB（Colab 再生成、seed 0、2026-12-02）

`results/regen_frozen/costs.jsonl` から直接集計した。

| 条件 | 抽出 | 学習（head） | 評価 | 備考 |
|---|---:|---:|---:|---|
| SigLIP 2 凍結 | 282.4 秒 / 0.0784 GPU-h | 2.2 秒 / 0.0006 GPU-h | 1.7 秒 / 0.0005 GPU-h | |
| EG2 凍結 | 1,310.1 秒 / 0.3639 GPU-h | 2.0 秒 / 0.0005 GPU-h | 1.7 秒 / 0.0005 GPU-h | 失敗試行 3 件（計 31.2 秒 / 0.0087 GPU-h、特徴は生成されず）を別行で記録 |

台帳全 9 件の合計は 0.453 GPU-h（失敗試行を含む）。
同一 GPU 内の比較: 抽出は EG2 が SigLIP 2 の約 4.6 倍の時間。
M3（RTX 4090）の抽出時間とは機種が違うため直接比較はしない。

## 4. M5 の不一致（2.20 GPU-h vs 1.85 時間）の精査

### 算術の確認

- 工程別レコードの合計: 4,779 + 3,130 + 2.5 + 1.7 = **7,913.2 秒
  = 2.198 GPU-h**（docs/M5_RESULTS.md の工程表より）。
- Pod 実働: 起動 2026-11-09 16:05 JST 頃 → M5_DONE 記録 17:55:47 JST
  = **6,647 秒 ≈ 1.85 時間**（docs/M5_RESULTS.md の記録より）。
- 工程合計が pod の全寿命を **約 1,266 秒（約 21 分、約 19%）上回る**。
- さらに `scripts/pod_m5_run.sh` は工程レコードに含まれない作業
  （pip install、整合性チェック、モデル読み込み）を逐次実行して
  おり、それらも pod 実働を消費する。つまり逐次実行なら実働側は
  工程合計よりさらに長くなるはずで、**計測境界の定義差では
  この不一致は説明できない**。少なくとも一方の記録が約 21 分以上
  ずれていることまでは算術で確定する。

### 判別できない理由

- 起動時刻の記録は「16:05 頃」で概数であり、課金側の裏付け
  （請求実績）も repo には残っていない（「約 $1.05」は
  1.85 時間 × $0.57/h と自己整合するが、同じ概数観測からの
  派生値で独立した証拠にはならない）。
- 台帳は全 pod（プローブ / Attempt 1 / Attempt 2）が共有する
  ボリューム上の 1 ファイルへ追記する設計で、レコード形式
  （`src/bluecad_cost/costlog.py`）に pod の識別子が無い。
  工程レコードに他 pod の記録が混入した可能性を排除も証明も
  できない。台帳自体が喪失した現在、レコードのタイムスタンプと
  pod の対応を事後に照合する手段は無い。

### 結論

**説明できない（未解消）。** 工程合計と pod 実働のどちらが誤りか
（あるいは混入があったか）を判別する一次記録が残っていない。
この結論は論文 §6 の制限事項の記載（「整合しない。…原因は
未解消である」）と一致し、矛盾しない。部分更新の平均 GPU 時間
（1.82 GPU-h）はこの不確実さを含む値として扱う。

## 5. 再構成できなかったもの（明記）

- `results/costs.jsonl` 全体の復元: **喪失のため再構成不可**。
- main_table.csv / cumulative_cost.csv / learning_curves.csv の
  再生成: 台帳と legacy mapping の喪失のため**再構成不可**
  （docs への転記値のみが残る）。
- M6 seeds 1–2 の工程別内訳: **再構成不可**（seed 別合計のみ）。
- cumulative_cost.csv の列ずれの実物検証: **喪失のため不可**
  （現行コードのフィクスチャでは再現せず、回帰テストで担保）。
