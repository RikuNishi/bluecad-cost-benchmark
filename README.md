# BlueCAD Cost Benchmark

公式機械図面ベンチマーク **Blueprint2CAD / BlueCAD-30K** 上で、モデルの精度と計算コストを
同じ問題・同じ学習条件で再計測する研究のリポジトリ。

- 研究計画（正本）: [RESEARCH_PLAN.ja.md](RESEARCH_PLAN.ja.md)
- データ配布の確認記録: [DATA_ACCESS_AUDIT.md](DATA_ACCESS_AUDIT.md)
- GPU要件の見積もり: [docs/GPU_REQUIREMENTS.md](docs/GPU_REQUIREMENTS.md)
- Codex（Plusプラン）の節約運用: [docs/CODEX_USAGE.md](docs/CODEX_USAGE.md)
- 実施マイルストーン: [docs/MILESTONES.md](docs/MILESTONES.md)
- 実行構成図（Muse / Codex / GPU環境）: [docs/ARCHITECTURE.html](docs/ARCHITECTURE.html)
- 外部レビュー（Sol）への追試: [docs/REVIEW_FOLLOWUP.md](docs/REVIEW_FOLLOWUP.md)
- 外部レビュー（gemini4neon）Phase 1 再集計: [docs/REVIEW_PHASE1.md](docs/REVIEW_PHASE1.md)
- Colab での特徴再生成計画: [docs/COLAB_REGEN_PLAN.md](docs/COLAB_REGEN_PLAN.md)

## 比較対象（最低限、実測するもの）

1. Qwen3-VL 8B（事前学習済み）
2. Qwen3-VL 8B（公式方式で Task 1 追加学習、共通 20,000 ペア）
3. SigLIP 2 凍結特徴 + 共通分類器
4. EmbeddingGemma 2 凍結特徴 + 共通分類器
5. EmbeddingGemma 2 部分更新 + 共通分類器

## 実行環境の分担

| 場所 | 役割 |
|---|---|
| Muse の VM（GPUなし） | コード作成（Codex）、データ監査、採点、集計・作図 |
| GPU環境（24GB BF16 ×1、Colab L4 / レンタル 4090 等） | 特徴抽出、Qwen 推論・追加学習の実行専用 |

GPU側では `scripts/` のエントリポイントを config 指定で実行するだけの形にし、
全 run でコストログ（GPU時間・VRAM・料金換算の材料）を `results/` に残す。

## クイックスタート

```bash
python scripts/check_env.py          # CPU/GPU・VRAM・ディスクの確認（どこでも実行可）
python -m unittest discover -s tests # 標準ライブラリのみで動くスモークテスト
```

データ本体（約24GB、gated）は `data/` に置くが git 管理しない。
取得は Hugging Face 側の同意が前提（DATA_ACCESS_AUDIT.md 参照）。

## 再現手順の要点

1. データ取得：Hugging Face `alex-novineer/blueprint2cad`（gated、CC BY 4.0）に
   同意のうえでダウンロードし、`data/` に配置する（手順は DATA_ACCESS_AUDIT.md）。
2. manifest は固定のものを使う：共通学習 20,000 ペア（seed 0）と検証 2,000 ペアは
   `manifests/` に同梱され、SHA-256 は `manifests/SHA256SUMS.txt` に記録した。
   seed 1/2 の学習 manifest は `scripts/build_seed_manifests.py` でデータから
   決定的に再生成できる（repo には同梱されていない）。
3. 実験は `scripts/` のエントリポイントを config 指定で実行する。全 run が
   `results/costs.jsonl` へコスト記録（GPU機種・実時間・GPU-h・ピークVRAM・
   バッチ・精度・件数）を追記する（AGENTS.md の契約）。
4. 採点・集計は VM 側で `scripts/score.py`、`scripts/summarize_m6.py`、
   `scripts/analyze_m7.py` 等を用い、主指標は全問分母の精度。

## 状態

- 2026-11-10: **M1–M7 完了**。3 seed 主比較（M6）と誤り分析（M7）まで実施し、
  論文草稿（`docs/paper/paper.md`、組版 PDF は Google Drive に保管）を作成した。
  結果の要約は docs/M6_RESULTS.md と docs/M7_RESULTS.md。
- 2026-11-11: 外部レビュー（Codex deep / Sol）を受け、文字ずれ診断と部品重複の
  層別分析の追試を実施し、論文を改訂した（docs/REVIEW_FOLLOWUP.md）。
  Qwen FT Task 2 の「崩壊」は信号喪失ではなくラベル対応のずれと判明した。
- 2026-12-01: 外部レビュー（gemini4neon）対応中。集計 CSV のみで可能な
  Phase 1 再集計は docs/REVIEW_PHASE1.md に記録済み。
- **一次アーティファクトの喪失**：RunPod の残高枯渇によりネットワーク
  ボリューム（bluecad-data）が削除され、ボリュームにのみ保存されていた
  一次アーティファクト（全 run の予測 JSONL、抽出済み特徴 .npz、Qwen FT
  アダプタ、完全なコスト台帳 results/costs.jsonl、M7 breakdowns.csv）は
  失われた。repo 内のドキュメント・集計 CSV・論文は無事。再生成が必要な
  分は Colab（Google AI Pro の範囲）で進めている（docs/COLAB_REGEN_PLAN.md）。
- 2026-12-01: `scripts/train_embeddinggemma_partial.py` のペア順 shuffle が
  実行 seed に連動していなかった問題を修正した。**既存の M5/M6 実行は
  すべて seed 0 固定の shuffle で行われている**（manifest 自体と
  torch/random の seed は run ごとに記録どおり）。
