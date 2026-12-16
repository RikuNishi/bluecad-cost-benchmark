#set page(
  paper: "us-letter",
  margin: (x: 1.7cm, top: 1.9cm, bottom: 2.1cm),
  columns: 2,
  numbering: "1",
  number-align: center,
)
#set text(font: "Noto Serif CJK JP", size: 9.5pt, lang: "ja")
#set par(justify: true, leading: 0.85em, first-line-indent: 1em, spacing: 0.55em)
#set heading(numbering: none)
#show heading.where(level: 1): it => block(
  above: 1.15em, below: 0.5em,
  text(size: 11.5pt, weight: "bold")[#it.body],
)
#show heading.where(level: 2): it => block(
  above: 0.95em, below: 0.4em,
  text(size: 10pt, weight: "bold")[#it.body],
)
#show heading.where(level: 3): it => block(
  above: 0.8em, below: 0.35em,
  text(size: 9.5pt, weight: "bold")[#it.body],
)
#show table.cell: set text(size: 8pt)
#set list(indent: 0.4em, body-indent: 0.7em, spacing: 0.45em)
#set enum(indent: 0.4em, body-indent: 0.7em, spacing: 0.45em)
#show figure.where(kind: table): set text(size: 8pt)
#show figure.caption: set text(size: 8.5pt)


#place(top, scope: "parent", float: true)[
  #set par(first-line-indent: 0em)
  #align(center)[#text(size: 15.5pt, weight: "bold")[Accuracy and Inference Time for CAD Drawing–Render Matching: Separating Evaluation from Training and Feature Extraction]]
  #v(0.5em)
  #align(center)[#text(size: 11pt)[Riku Imanishi（所属: TODO）]]
  #align(center)[#text(size: 8.5pt, fill: gray)[草稿 — 2026-11-10、2026-11-11 改訂（外部レビューと追加診断を反映）。本稿の数値はすべて本研究の実測値であり、文献値は文献値として区別して表記する。]]
  #v(0.7em)
  #block(inset: (x: 1.1cm))[
    #text(size: 9.5pt, weight: "bold")[Abstract]


    #par(first-line-indent: 0em)[#text(size: 9pt)[We re-measure accuracy against compute cost on the official Blueprint2CAD / BlueCAD-30K benchmark [1] under one common protocol: the same 20,000 training pairs, the same validation set, a common classifier head for encoder-based methods, and accuracy computed over all questions (unanswered questions count as wrong). Across three seeds, partial updating of a frozen embedding encoder (EmbeddingGemma 2; last two vision blocks plus image-side projection and pooling) achieves the best accuracy on all three tasks (Task 1 0.766 ± 0.003, Task 1-dim 0.759 ± 0.002, Task 2 0.950 ± 0.004) at a mean full-run cost of 1.82 GPU-hours including training, while the QLoRA condition for an 8B vision-language model (Qwen3-VL 8B) takes 4.38 GPU-hours in total and collapses on the multiple-choice task (0.230 ± 0.065). A failure taxonomy of the saved generations, extended with a letter-shift diagnostic, shows the collapse is primarily a label-mapping failure: 60–78% of the fine-tuned model's answers are exactly one letter past the ground truth — the same failure mode the benchmark paper reports for its own fine-tune — and shifting the answers back by one letter (a diagnostic only, not a score) recovers 0.60–0.78 accuracy. In addition, 14–22% of generations fall outside the A–D answer format. On the dimensioned-drawing task, the fine-tuned model is asymmetric: it answers negative items almost perfectly (0.85–0.97) while positive items drop to 0.40–0.56. Frozen encoders with the common head remain competitive at lower recorded cost (0.35–1.12 GPU-hours per run under our recording conventions, against 1.82 for the partial update and 4.38 for the QLoRA fine-tune). On the RTX 4090, Qwen processed 3,000 questions in 633.6 s before and 621.2 s after fine-tuning (seed 0). Training alone took 10,979.2 s. Encoder evaluation used cached features for both inputs. The extraction logs combine training, validation and test images, so these logs alone cannot establish end-to-end inference times for new drawings. We also disclose and quantify an overlap between our training pairs and the official evaluation items (Section 4.9). The overlap strata consist entirely of negative items, so pooled stratum comparisons are confounded by label mix; comparing negatives only, neither the frozen encoders nor the partial update show inflation (training stratum ≈ clean stratum), and on the clean stratum the partial update remains best on every task. The fine-tuned model's Task 1 accuracy is 0.718 on the clean stratum versus 0.750 overall, but its high training-stratum values are specificity on an all-negative stratum, so how much of that gap reflects memorization of trained pairs cannot be separated from its negative-side bias with the surviving records. All runs carry a measured cost record; we report GPU-hours, not estimates, and every cost claim is scoped to the hardware and accounting conventions actually used. Phase 4 follow-up experiments (seed 0 only, Section 4.10) add three results. An InfoNCE variant of the partial update significantly beats the BCE version on Task 1-dim (0.785 vs 0.755, McNemar p = 0.011) and ties on Task 2; a partial update of SigLIP 2 also beats its frozen version significantly on Task 1-dim and Task 2. A retrained Qwen fine-tune with P(Yes) control ablations shows the Task 2 collapse is a decoding problem, not a loss of selection ability: the retrained model's pairwise P(Yes) argmax reaches 0.972 on Task 2 while its letter generation scores 0.075.]]


    #par(first-line-indent: 0em)[#text(size: 9pt)[We additionally re-measure deployment inference cost on a single NVIDIA L4 (batch size 1, 20 warmup queries, three repetitions of all 1,000 items per task, seed-0 checkpoints only), comparing an end-to-end no-cache mode against a cache mode in which candidate features are precomputed (for Qwen, only vision embeddings are cached; LLM prefill still runs per query). The accuracy–latency frontier lies entirely with the encoders: the InfoNCE partial update reaches 0.790 / 0.784 / 0.952 at about 111 ms per query with caching (2.27 GB peak VRAM, 6.6 J/query), and the SigLIP 2 partial update reaches 0.766 / 0.736 / 0.939 at about 15 ms (0.82 GB, 0.65 J/query), while Qwen needs 354–584 ms and up to 18.13 GB without exceeding encoder accuracy on any task. Caching speeds up encoder Task 2 by up to 4.31× but Qwen Task 2 by only 1.31×, because prefill (442 ms) dominates once vision computation is removed. In cumulative terms, training GPU-hours become preparation cost: the encoder cache pays for itself after about 700 Task 2 queries, partial updating buys accuracy (+0.098 on Task 2 for EmbeddingGemma 2) at essentially unchanged latency rather than speed, and Qwen fine-tuning's 35,112 s of preparation is never recovered in time. Cache and no-cache predictions agree on 97.13% (zero-shot) and 99.07% (fine-tuned) of Qwen items; the flips are near-tie BF16 batch-shape noise and change accuracy by at most 0.006.]]


    #par(first-line-indent: 0em)[#text(size: 9pt)[*Keywords:* CAD, engineering drawings, benchmark, compute cost, vision-language models, failure analysis]]


  ]
]


= 1. はじめに

工学図面と CAD レンダリングの対応付けは、部品検索・設計再利用・図面のデジタル化の入口となるタスクである。Valverde ら [1] はBlueprint2CAD ベンチマークとそのデータ層 BlueCAD-30K を公開し、基盤モデルの現状を初めて体系的に測った。彼らの報告（文献値）では、凍結エンコーダによる検索は視点が既知の場合で最大 65% のRecall\@1、未知の場合で 43% にとどまり、6 つの zero-shot視覚言語モデル（VLM）の検証精度は 0.52–0.67 の範囲で（寸法条件を含む著者らの要約値）、モデル固有の Yes/No バイアスを伴う。さらに LoRA による短時間の追加学習は検証精度を数ポイント改善する一方で、そのバイアスを強めることが報告されている。

しかし実務家が次に知りたいのは「どの適応戦略が、どれだけの計算コストで、どれだけ良くなるのか」であり、この問いは元のベンチマークでは主対象ではない。手法ごとの学習量・検証集合・採点方法が揃っていなければ、精度差と費用差を同じ土俵で読むことはできない。なお [1] の v2 は、追加学習後の Task 2 精度が偶然水準まで低下すること、その失敗の形（範囲外の文字 "E" の回答、正解より一文字後ろの文字を出す傾向）、Task 1 の正例・負例別の内訳まで報告している。本稿の失敗分析はこの既報を踏まえ、共通プロトコルでの再測定として位置づける。

本稿はこの2点に答える再測定である。貢献は次の5点である。

+ *共通プロトコルによる費用対性能の主比較。* 全条件に同じ20,000 学習ペア、同じ検証集合、同じ採点（分母は全問）を適用し、全 run に GPU 時間の実測記録を付けた。3 seed の平均では、EmbeddingGemma 2 の部分更新が全タスクで最良の平均精度を示し、学習を含む実験総時間は平均 1.82 GPU 時間であった。Qwen3-VL 8B のQLoRA 条件（実験総時間 4.38 GPU 時間）は Task 1 では2位につける一方、Task 2 では最下位に崩れた。

+ *Task 2 崩壊の失敗分類と文字ずれ診断。* 保存済み生成文を共通パーサで分類し、さらに予測文字と正解文字のずれを数えた。崩壊の主因は選択能力の喪失ではなく、[1] も報告する「正解より一文字後ろを答える」ラベル対応の失敗であった（追加学習条件の60–78%）。文字を 1 つ戻す診断では精度が 0.60–0.78 まで回復する。zero-shot の失敗は形式失敗が 4% のみで質が異なる。

+ *非対称なバイアスの特定。* Task 1-dim のグループ別内訳で、追加学習モデルが否定項目では 0.85–0.97 に達する一方、肯定項目では 0.40–0.56 に落ちることを示した。[1] の「バイアスが強まる」という所見を、本稿の統制条件でも追認し、公式 tier 単位で定量化したものである。

+ *再現可能な記録一式。* 予測・メトリクス・コスト記録をrun ごとに保存し、主比較の全 39 項目（タスク × 条件 ×seed）の予測由来指標を保存済み予測から再計算で検証した（全て一致）。あわせて、本研究の学習ペアと公式評価 item の部品重複を全量照合し、層別精度まで開示する。

+ *追加実験による主結論の検証と拡張（4.10 節）。* 損失をInfoNCE に変えた部分更新、SigLIP 2 の部分更新、Qwen追加学習の再学習と P(Yes) 制御アブレーションを seed 0 で実施した。InfoNCE 版は BCE 版を Task 1-dim で有意に上回り、SigLIP 2 の部分更新も凍結版を有意に上回った。Qwen の制御実験では、再学習モデルの 4 択 pairwise argmax が0.972 に達し、Task 2 の崩壊が選択能力の喪失ではなく文字への写像の問題であることを同一モデル内の対比で確認した。

+ *実運用推論コストの同一 GPU 測定（4.11 節）。* 学習込みGPU 時間とは別に、同一 L4・batch 1 で 1 クエリあたりのレイテンシ・VRAM・エネルギーを、候補特徴の事前計算（cache）の有無で測った。精度とレイテンシのフロンティアはエンコーダ側にあり、EG2 部分更新（InfoNCE）は cache 時約 111 ms で 0.790 / 0.784 / 0.952、SigLIP 2 部分更新は約 15 ms で 0.766 / 0.736 / 0.939 に達する。Qwen は354–584 ms を要し、どのタスクでもエンコーダの精度を超えない。累積コストでは学習 GPU 時間は準備コストとなり、エンコーダのキャッシュは Task 2 で約 700 クエリで回収できる一方、Qwen 追加学習の準備 35,112 秒は時間面では回収できない。

= 2. 関連研究

*Blueprint2CAD / BlueCAD-30K [1].* Zero-to-CAD の 29,925モデルに描画パイプラインを適用し、6 視点のレンダリング、線画図面（寸法なし／あり）、表面種別メタデータを付与したデータ層と、図面–レンダ対応付けの検証・検索タスクからなるベンチマーク。本稿はその公式 item を配布どおりに用い、Task 1（線画）、Task 1-dim（寸法入り図面）、Task 2（4 択）を扱う（Task 1-dimは [1] の Task 1 + DIM 条件に当たる）。[1] の数値は文献値であり、本稿の実測値とは表を分ける。特に、[1] の凍結エンコーダの数値は検索 Recall\@1 であって、本稿の学習済み headによる検証精度とは直接比較できない。同様に [1] の VLM 数値はzero-shot 検証精度であり、本稿の zero-shot 条件（Qwen3-VL 8B単独）とはモデル集合が異なる。また [1] の凍結エンコーダ検索は10,000 部品のギャラリー（各 6 視点）に対するもので、用いるSigLIP 2 も So400m/14・384px と、本稿の base-patch16-224 より大きい。さらに [1] には Task 3（complexity probe）があるが、本稿では扱わない。

*適応戦略。* 凍結エンコーダへの軽量 head の学習、部分的なパラメータ更新、LoRA [2] / QLoRA [3] による VLM の追加学習は、いずれも現場で使われる代表的な適応手段である。本稿はこれらを新規手法としてではなく、同一条件で測る対象として扱う。エンコーダには SigLIP 2 [4] と EmbeddingGemma 2 [5]、VLM にはQwen3-VL 8B [6] を用いた。

*コストを軸にした評価。* 精度だけでなく学習・推論コストを併記する研究は増えているが、コストの定義（GPU 機種、実測か見積りか、特徴抽出を含むか）が手法ごとに異なると比較は崩れる。本稿では全 run に同一形式のコスト記録（GPU 機種、wall 時間、GPU 時間、ピーク VRAM、バッチサイズ、精度、処理件数）を義務付け、学習を除いた評価時間と、学習を含む実験総時間を区別する。さらに、同一 GPU 上で 1 クエリあたりの推論コスト（レイテンシ・VRAM・エネルギー）を測り、学習やキャッシュ構築の準備コストを含めた累積コストを算出する（4.11 節）。

= 3. 方法

== 3.1 データとタスク

公式 item JSON を配布どおりに使用し、画像パスだけを手元の配置に書き換えた（問題の組み合わせ・候補順・正解・視点は一切再生成していない）。データ監査の結果、配布split の ID 数は train 26,039 / validation 2,890 / test 1,000で、[1] v2 が記す 27,479 / 1,446 / 1,000 とは異なる（配布物と論文記載の差として記録する）。各タスクは 1,000 問で、正解分布はほぼ均等である。一方で train リストには配布データの無い4 件の ID が含まれ、shard-0000 の標本 500 部品では renders のtransforms.json が欠けていた（本稿の評価には影響しない）。

もう 1 点、学習データと評価問題の関係を開示する。公式評価item は主対象の 1,000 部品以外も負例・候補として参照しており（Task 1 系は 1,216 部品、Task 2 は 1,714 部品）、本研究の学習 manifest に現れる部品と重なる。seed 0 では Task 1 の121 問・Task 2 の 549 問が学習に使った部品を参照し、検証manifest との重なりも Task 1 で 16 問ある。したがって「評価入力は全て未見の部品」とは言えない。この重なりの影響は4.9 節で層別に示す。なお本件は、データセットが train / val に分かれているかどうかとは別の話で、こちらの学習ペアと公式の評価問題が、参照する部品のレベルで重なっているという関係である。

タスクは次の3つである。*Task 1*: 線画図面とレンダリングのペアが同一部品かどうかを Yes/No で答える。*Task 1-dim*: 寸法入り図面を用いる同形式のタスクで、item には group（simple / complex、各 500 件）と meta.tier（easy\_neg 250 件 /hard\_neg 250 件 / positive 500 件）の公式グループ情報がある。*Task 2*: 1 枚の図面に対し 4 枚の候補レンダリングから一致するものを選ぶ 4 択タスク（[1] 本文は right-view と記すが、配布JSON の画像は図面・候補とも 000.png であり、公式コードの候補順も front から始まる。本稿は配布 JSON をそのまま用い、視点名の物理的な保証はしない）。

== 3.2 共通プロトコル

#place(top, scope: "parent", float: true)[
  #align(center)[#image("figures/fig_protocol.png", width: 82%)]
  #text(size: 8.5pt)[図 1: 共通プロトコル。全条件が同じ学習ペア・同じ検証集合・同じ採点器で測られる。]
]

- 学習ペアは共通 manifest の 20,000 ペア（正例・負例 50/50）。seed s の run は seed s の manifest を使う。

- 検証は常に seed 0 の 2,000 ペア。しきい値調整にこの検証集合を使うのはエンコーダ条件の head のみで、その旨を run 記録に明記する。Qwen 条件は検証によるモデル選択を行わず、最終epoch の adapter をそのまま評価する。

- 採点の分母は全問。回答率と「回答分のみの精度」を併記し、評価した item ID を run ごとに保存する。

- seed は 3 本（0, 1, 2）。seed 0 については条件ごとの個別実験で得た既存の run を再利用し、主比較で新規に GPU を使ったのは seed 1–2 のみである。

== 3.3 条件

#place(top, scope: "parent", float: true)[
  #align(center)[#image("figures/fig_head_detail.png", width: 82%)]
  #text(size: 8.5pt)[図 2: エンコーダ条件。エンコーダは既製の事前学習モデルとして1 つの箱に省略し、本研究が設計・学習する共通ペア head を詳しく描く。部分更新では vision エンコーダ最終 2 ブロックと画像側projection / pooling が学習される。]
]

*エンコーダ条件（図 2）。* 図面とレンダリングを同じ視覚エンコーダ E で特徴量 d, r に変換し、concat [d, r, |d−r|, d⊙r]を共通のロジスティック head（Adam lr 1e-3、weight decay 1e-4、200 epoch）に入力してペアスコアを得る。Task 1 / 1-dim は検証集合で調整したしきい値で二値化し、Task 2 は 4 候補のスコアのargmax で選ぶ。この head は学習されるため、凍結条件をzero-shot とは呼ばない。

- *SigLIP 2 凍結*（google/siglip2-base-patch16-224）:E を固定し head のみ学習。

- *EmbeddingGemma 2 凍結*（google/embeddinggemma-2）: 同上。特徴抽出は BF16 のみで実施。

- *EmbeddingGemma 2 部分更新*: E の vision エンコーダ最終2 ブロックに加え、画像側の pooler・embedding projection・事前 norm を更新する（エンコーダ側の学習可能パラメータ19,273,984）。学習時は仮の head（scaffold）と共同学習し、学習後にその head は捨て、特徴を再抽出してから新規の共通head を学習する二段階である。AdamW、encoder lr 1e-5 /head lr 1e-3、cosine スケジュール、warmup 3%、実効バッチ32 ペア（micro-batch 8 × 累積 4）、1 epoch、FP32 マスタ重み + BF16 autocast。更新範囲は小規模プローブで VRAM上限（≤20 GB）から決めた。

#place(top, scope: "parent", float: true)[
  #align(center)[#image("figures/fig_lora_detail.png", width: 82%)]
  #text(size: 8.5pt)[図 3: VLM 条件。ベースモデル（Qwen3-VL の視覚エンコーダと言語モデル）は塔として省略し、追加学習条件でのみ入る LoRAアダプタ（凍結した射影 W に対する低ランクの並列経路）を拡大して描く。生成文は共通パーサで解釈され、解釈できない生成は不正解として数える。失敗分類の内訳は表 4 に示す。]
]

*VLM 条件（図 3）。* Qwen3-VL 8B Instruct を BF16・greedy・batch 1 で使う。生成文は item ごとに原文のまま保存する。画像処理については、学習時は公式 fine-tune 設定の processor（min / max pixels = 200,704 / 802,816）を用い、評価時はzero-shot が base の processor、追加学習が学習時に保存したprocessor を使う。512 × 512 への明示的なリサイズは行っておらず、実行時の実画像 grid / token 数は記録していない（[1] は入力 512 × 512 と記す。この差は制限事項に挙げる）。

- *Qwen zero-shot*（参照条件、単一ラン）: 追加学習なし。本研究では greedy で評価したが、[1] の zero-shot は vLLM の既定 sampling であり、生成設定は同一ではない。

- *Qwen QLoRA 追加学習*: 共通 20,000 ペア（Task 1 形式のYes/No ペア）で 1 epoch。LoRA rank 16、α 32、dropout 0.05、対象 369 モジュール（vision 117 / language 252）、学習可能約 52.5M パラメータ（約 0.6%）、lr 1e-4。学習 seed は13 + s。LoRA は BF16 の base に merge してから評価する。学習時の system / user prompt と画像順（図面→レンダリング）は [1] の Table 21 と公式コードに合わせた。一方、学習ペアは[1] の生成方式（各部品 2 視点の図面、silhouette 近傍からのhard negative 70%、500 ペア検証での best-loss checkpoint選択）ではなく本研究の共通 manifest（front 図面のみ、負例はランダム）であり、検証による checkpoint 選択も行わない。したがって本条件は「LoRA / QLoRA の主要設定を [1] に倣った追加学習」であって、公式再現とは呼ばない。

== 3.4 パースと失敗分類

VLM の生成文は本研究の共通パーサ（公式実装を参考にした独自scorer）で解釈する。Task 1 では最初の Yes / No を取り、Task 2 では「ANSWER: X」の形式を優先し、なければ末尾の単独文字が A–D の場合に受理する。公式実装の normalize とは細部が異なる（公式は A–Y を受理する等）ため、同一の生成文でも正誤が変わりうる。解釈できない生成は不正解として数える（分母は全問のまま）。保存済み生成文は次の 5 分類に分けた: no\_letter（文字なし）、letter\_out\_of\_range（A–D 外の単独文字）、multiple\_letters（複数の候補文字）、parsed\_but\_wrong（解釈できたが不正解）、parsed\_correct（解釈できて正解）。

== 3.5 コスト計測

全 run（特徴抽出・学習・推論）にコスト記録を付けた: GPU 機種、wall 時間、GPU 時間、ピーク VRAM、バッチサイズ、精度区分、処理件数。主比較では学習を除いた評価工程の経過時間を示す。Qwen は画像読込・前処理・生成・採点・保存と初回のモデル読込を含む。エンコーダは図面と候補の保存済み特徴を使い、特徴転送・分類器による判定・採点・保存を含む。両方式の速度比は求めない。実験予算の指標として合計 GPU 時間（GPU-h）を併記する。金額換算はレンタル単価に依存するため本文では扱わない。ただし GPU 機種はrun ごとに異なり、工程の計測境界（モデルロードの扱い等）も完全には揃っていないため、GPU 時間は「本研究の記録規約の下での wall 時間の記録」として読み、機種を揃えた厳密な効率比較とは位置づけない。条件の GPU 時間は「その条件の評価一式（学習 + 特徴抽出 + 全タスク評価）」の合計であり、凍結条件のseed 1–2 では 3 seed 共通の union 特徴抽出の全量を各条件に計上する規約とした（実験記録に明記）。これは実際に消費したGPU 時間の配賦であり、条件間で共有された抽出を seed ごとに重ねて数えている点に注意する。コスト記録の再構成（機種別の工程内訳）は 4.2 節の表 2 に示す。集計スクリプトの不備と台帳の一部喪失については 6 節に記す。

推論コストについては、学習込み GPU 時間とは別に、同一 GPU（NVIDIA L4）で 1 クエリあたりの実運用コストを測定した（4.11 節）。nocache は画像の読込から回答までの End-to-End、cache は候補特徴を事前計算した状態で未知の図面 1 枚から回答までを測る。計測は CUDA 同期付きの per-query 計測で、ウォームアップ 20 クエリを除外し、全 1,000 問を 3 反復した。電力は NVML の電力サンプリングを積分して J/query を求め、アイドル電力を引いた net と引かない gross の両方を記録した。モデルロード時間は推論時間と準備コストの双方から分離して記録した。Qwen 条件で用いたアダプタは SHA-256 で同定し、対象モジュールの照合とマージ前後の logits 差によるアダプタ効果のスモーク検証を通したものだけを測定に用いた。

== 3.6 実装と検証

実験コード・設定・manifest は公開予定のリポジトリ（bluecad-cost-benchmark）にあり、各段階の結果文書が run の一次記録である。検証では保存済み予測の全 39 項目（5 条件 ×3 タスク × 3 seed、zero-shot は seed 0 のみ）について、件数・ID 集合・保存メトリクスの再計算・主比較の報告値との一致を検証し、全て一致した。本稿の分析は再推論ではなく、この保存済み予測のみから行った。なお、この検証の対象は予測由来の指標であり、コスト記録や画像内容そのものは含まない。推論コスト測定（4.11 節）については、全 126 ブロックのper-query 行から精度・回答率・レイテンシを再計算し、保存済みサマリと一致することを確認した（最大絶対差は精度で1.4e-17、レイテンシで 5.7e-14 ms）。ただし、保存先の削除で予測の一部が失われた後の追加分析（4.1 節の McNemar 検定、4.3 節のコサインベースライン、4.9 節の交絡除去、4.10 節の Phase 4 比較）については、再生成した凍結特徴と部分更新の予測を用いた（6 節）。

= 4. 結果

== 4.1 主比較

表 1 に 3 seed の主比較を示す（seed 別の値は付録 A）。

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 1: 主比較（3 seed 平均 ± 標準偏差、accuracy\_all。回答率はTask 2 で Qwen FT 平均 0.806 / Qwen ZS 0.960、他は全て 1.0）]]
#table(columns: 5, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*実験総計 GPU-h*], align(center)[*Task 1*], align(center)[*Task 1-dim*], align(center)[*Task 2*]),
  table.hline(stroke: 0.4pt),
  [SigLIP 2 凍結], align(center)[0.354], align(center)[0.727 ± 0.002], align(center)[0.693 ± 0.020], align(center)[0.880 ± 0.007],
  [EG2 凍結], align(center)[1.121], align(center)[0.737 ± 0.005], align(center)[0.671 ± 0.007], align(center)[0.859 ± 0.011],
  [EG2 部分更新], align(center)[1.816], align(center)[*0.766 ± 0.003*], align(center)[*0.759 ± 0.002*], align(center)[*0.950 ± 0.004*],
  [Qwen FT], align(center)[4.382], align(center)[0.750 ± 0.004], align(center)[0.706 ± 0.027], align(center)[0.230 ± 0.065 †],
  [Qwen ZS（単一ラン）], align(center)[0.176], align(center)[0.653], align(center)[0.632], align(center)[0.334],
  table.hline(stroke: 0.8pt),
)

† Qwen FT の Task 2 回答率は 0.806（seed 別 0.781 / 0.780 / 0.858）。GPU-h の seed 0 値について、部分更新と Qwen FT は集計表（main\_table.csv）で空欄のため、部分更新・追加学習それぞれの個別実験の一次記録の合計（2.198 / 3.222 GPU-h）を用いた。空欄の原因は、集計スクリプト summarize\_m6.py が帰属表に載らないコスト記録を無言で除外していたことだと特定し、警告を出すよう修正した。ただし台帳自体が保存先の削除で失われており、main\_table.csv の再生成はできない。この補完は制限事項にも記す。

部分更新は全タスクで最高の平均精度である。seed 間の標準偏差も小さいが、Task 1 では SigLIP 2 凍結（±0.002）が最小である。Qwen FT はTask 1 では部分更新に次ぐ 0.750 を記録するが、Task 2 ではzero-shot（0.334）を下回る 0.230 まで崩れた。凍結条件はTask 2 でも 0.86–0.88 に達し、エンコーダ間の差は Task 1 ではEG2、Task 2 では SigLIP 2 が上回るなどタスク依存である。

凍結 2 条件の差については、再生成した seed 0 の予測でitem 単位のペア比較（McNemar 検定）も行った。精度差（SigLIP 2 − EG2）は Task 1 で −0.003（95% CI [−0.033, +0.027]、exact p = 0.894）、Task 1-dim で +0.012（CI [−0.027, +0.051]、p = 0.584）、Task 2 で +0.018（CI [−0.008, +0.044]、p = 0.200）であり、3 タスクとも有意差はなく、seed 0 の範囲では凍結エンコーダ間の差は誤差水準である。表 1 の 3 seed 平均に見えるタスク依存の優劣は、この留保のもとで読む必要がある。

部分更新についても、2026-12-03 に Colab（L4）で seed 0を再生成し、凍結 EG2 とのペア比較を行った。再生成の精度はTask 1 0.774 / Task 1-dim 0.755 / Task 2 0.953 で、M5 のseed 0 記録（0.763 / 0.760 / 0.954）と ±0.011 以内で一致した（詳細は results/regen\_partial/）。なおこれらはseed 0 単独の再生成値であり、表 1 の 3 seed 平均とは別物である。精度差（部分更新 − 凍結 EG2）は Task 1 で+0.029（95% CI [+0.001, +0.057]、exact p = 0.054）と境界線上、Task 1-dim で +0.090（CI [+0.058, +0.122]、p = 8.2e-08）、Task 2 で +0.099（CI [+0.077, +0.121]、p = 2.6e-19）と高度に有意であった。Task 1 についてはWald 区間は 0 を含まないが exact 検定は 5% 水準で有意でないため、「有意」とは言わず境界線上の改善と読む。item 単位の内訳（部分のみ正解 / 凍結のみ正解）はTask 1 で 120 / 91、Task 1-dim で 185 / 95、Task 2 で116 / 17 と、M7 の seed 0 記録（112 / 89、188 / 92、114 / 13）とよく一致し、特に Task 2 の改善がほぼ一方通行であることが再生成でも再現された。

*推論時間（主比較、seed 0）。* RTX 4090 上で Qwen3-VL 8B の評価にかかった時間は、各 1,000 問の Task 1 / 1-dim / 2 の順に、追加学習なしで 175.1 / 145.3 / 313.2 秒、QLoRA 後で176.2 / 143.6 / 301.4 秒であった。3,000 問の合計はそれぞれ633.6 秒と 621.2 秒であり、実験総時間の差はほぼ学習（10,979.2 秒）に由来する。評価時間を問題数で割ると 211.2 / 207.1 ms となるが、単発の応答遅延や学習による高速化を示すものではない。

*特徴を保存済みの場合。* 同じ 3,000 問の評価は、凍結 SigLIP 2 と凍結 EG2 で 0.8 秒と 0.7 秒（RTX 4090）、部分更新 EG2 では1.7 秒（RTX PRO 4000 Blackwell）だった。別計測の特徴抽出は学習・検証・評価の計 36,366 画像が対象で、所要時間は順に592 / 1,820 / 3,130 秒。評価画像のみの抽出時間は切り分けられず、この記録だけでは新規図面の入力から回答までの速度順位は分からない。同一 GPU での追加計測結果を 4.11 節に示す。

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/m7/figures/cost_accuracy.png", width: 82%)]
  #text(size: 8.5pt)[図 4: 精度と学習・特徴抽出・全問評価の実験総時間（Qwen ZS は単一ラン、他は 3 seed 平均 ± 標準偏差）。部分更新が左上の効率フロンティアに位置し、Qwen FT は Task 2 で右下に沈む。]
]

== 4.2 実験総時間と精度の比較

本節の GPU 時間は、学習・特徴抽出・全タスク評価を含む実験総時間である。4.11 節では同一 GPU で推論コストを測定し、運用開始までの準備コストと合わせて累積コストを比較する。

本節の読みは、本研究の記録規約（機種混在・配賦規約を含む）の下での記述的な観察であり、運用上の最適性を一般化するものではない。「最高精度から 0.01 以内」という物差しも、実務上の許容差を実証した基準ではなく、本稿での条件選定のための記述的な規則である。その規則では、Task 1（最高 0.766）でも Task 2（最高 0.950）でも部分更新だけが圏内に入る。次点との差はTask 1 で Qwen FT が 0.016、Task 2 で SigLIP 2 凍結が 0.070である。学習を伴う 4 条件の実験総時間は SigLIP 2 凍結（0.354 GPU-h）が最も小さく、精度の代償は Task 1 で −0.039、Task 2 で−0.070 にとどまる。Qwen FT は記録上の GPU 時間が最大で、Task 2 精度は最低であった。

コストの工程別内訳を機種別に表 2 に示す（残存記録からの再構成。詳細はリポジトリの docs/COST\_REAGGREGATION.md）。GPU 時間は機種が異なれば直接比較できないため、比較は同一 GPU の中でのみ意味を持つ。同一 GPU 内では、凍結特徴の抽出は EG2 が SigLIP 2 の約 3.1 倍（RTX 4090）・約 4.6 倍（A100）の時間がかかる。M6（RTX PRO 4500 Blackwell、seed 1–2）については工程別内訳がコスト台帳の喪失のため再構成できず、seed 別合計のみが残る（付録 A）。

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 2: コストの工程別内訳（seed 0、実測。工程は秒、合計は GPU-h）]]
#table(columns: 4, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*GPU*], align(center)[*条件*], align(center)[*工程別内訳（秒）*], align(center)[*合計 (GPU-h)*]),
  table.hline(stroke: 0.4pt),
  [RTX 4090], align(center)[SigLIP 2 凍結], align(center)[抽出 592 / head 学習 1.2 / 評価 0.8], align(center)[0.165],
  [RTX 4090], align(center)[EG2 凍結], align(center)[抽出 1,820 / head 学習 1.1 / 評価 0.7], align(center)[0.506],
  [RTX 4090], align(center)[Qwen ZS], align(center)[推論 633.6], align(center)[0.176],
  [RTX 4090], align(center)[Qwen FT], align(center)[学習 10,979.2 / 推論 621.2], align(center)[3.222],
  [RTX PRO 4000 Blackwell], align(center)[EG2 部分更新], align(center)[学習 4,779 / 再抽出 3,130 / head 学習 2.5 / 評価 1.7], align(center)[2.198],
  [A100-SXM4-80GB], align(center)[SigLIP 2 凍結（再生成）], align(center)[抽出 282.4 / head 学習 2.2 / 評価 1.7], align(center)[0.080],
  [A100-SXM4-80GB], align(center)[EG2 凍結（再生成）], align(center)[抽出 1,310.1 / head 学習 2.0 / 評価 1.7], align(center)[0.365],
  [NVIDIA L4], align(center)[EG2 部分更新（再生成）], align(center)[学習 6,284.4 / 整合性チェック 14.5 / 再抽出 3,679.0 / head 学習 2.2 / 評価 1.7], align(center)[2.773],
  [NVIDIA L4], align(center)[EG2 部分更新 InfoNCE（Phase 4-1）], align(center)[学習 6,175.2 / 整合性チェック 14.2 / 再抽出 3,638.6 / head 学習 2.2 / 評価 1.7], align(center)[2.731],
  [NVIDIA L4], align(center)[SigLIP 2 部分更新（Phase 4-3）], align(center)[probe 76.0 / 整合性チェック 1.5 / 学習 373.2 / 再抽出 299.3 / head 学習 2.3 / 評価 1.7], align(center)[0.210],
  [NVIDIA L4], align(center)[Qwen FT 再学習＋制御評価（Phase 4-2）], align(center)[学習 35,112.3 / 文字生成評価 2,393.0 / 制御評価 8,497 / スモーク・中断分 1,485.4], align(center)[13.191],
  table.hline(stroke: 0.8pt),
)

A100 の行は 2026-12-02 の Colab 再生成の記録であり、M3 の RTX 4090 の記録とは機種が違うため直接比較しない。EG2 再生成の失敗試行 3 件（計 31.2 秒、特徴は生成されず）は合計に含めていない。部分更新の再生成は 2026-12-03 にColab（L4）で行い、合計 2.773 GPU-h（学習 1.746、再抽出1.022、整合性チェックと head 学習・評価が 0.005）であった。学習のピーク VRAM は 14.785 GB で、T4（15.64 GB）では整合性チェックがメモリ不足で失敗したため L4 での実行となった。M5 の RTX PRO 4000 Blackwell での記録（2.198 GPU-h）より長いが、機種が違うため直接比較はしない。

Phase 4 の 3 実験も L4 で行い、表 2 の下 3 行に示す。InfoNCE 版の合計 2.731 GPU-h は BCE 版再生成（2.773 GPU-h）とほぼ同じで、損失の変更による計算時間の増加は認められない。SigLIP 2 の部分更新は合計0.210 GPU-h と小さく、学習は 373.2 秒（0.104 GPU-h）でEG2 部分更新の学習（6,284.4 秒）の約 1/17 である。Qwenの再学習と制御評価は合計 13.191 GPU-h と最も大きく、内訳には中断したとみられる最初の学習試行（1,354.6 秒）とスモークテスト（130.8 秒）、文字生成評価の再実行分を含む。L4 での本学習は 35,112.3 秒（9.753 GPU-h）で、M4 のRTX 4090 での学習（10,979.2 秒）の約 3.2 倍の時間がかかっている。機種が違うため、これらの合計も他機種の行と直接比較はしない。

== 4.3 学習曲線とヘッドなしベースライン（凍結条件）

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/m7/figures/learning_curves.png", width: 82%)]
  #text(size: 8.5pt)[図 5: 凍結条件の学習曲線（学習ペア数 vs 精度、3 seed 平均）。]
]

学習ペアを 2,000 から 20,000 に増やすと、Task 1 は SigLIP 2 が0.682 → 0.727、EG2 が 0.693 → 0.737 と伸びが鈍化するのに対し、Task 2 は SigLIP 2 が 0.812 → 0.880、EG2 が 0.794 → 0.859 と10,000 以降も伸び続ける。4.8 節で見るように、Task 2 の後半の伸びは head が迷っている item に集中している。

曲線の左端、学習ペア数 0 の点として、ヘッドなしコサイン類似度ベースラインを再生成特徴で測った（表 3）。ペアスコアは凍結特徴そのままの cos(d, r) で、Task 2 は 4 候補のargmax、Task 1 系は検証 2,000 ペアで調整した閾値で二値化する（閾値の決定に検証ラベルを使うため、この条件もzero-shot とは呼ばない。閾値は SigLIP 2 で 0.7833、EG2 で 0.8558）。Task 2 ではヘッドなしでも 0.788 / 0.777に達し、Qwen zero-shot（0.334）を大きく上回る一方、訓練済みヘッド（再生成 seed 0 で 0.872 / 0.854）には届かず、ヘッドの寄与は +0.08 程度である。Task 1 でもヘッドは +0.07〜+0.10 を上乗せする。Task 1-dim ではコサインの精度は 0.565 / 0.545 まで落ちるが、ROC-AUC は0.705 / 0.683 と順位づけの信号は残っており、通常描画の検証ペアで決めた閾値が dim 描画へ転移しないことが主因と切り分けられる。なお図 5 の曲線は 3 seed 平均で 2,000ペアから始まるため、この 0 ペア点（seed 0、再生成特徴）は図には含めず、表 3 に示す。

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 3: ヘッドなしコサインベースライン（seed 0、再生成特徴で実測）]]
#table(columns: 5, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*エンコーダ*], align(center)[*条件*], align(center)[*Task 1*], align(center)[*Task 1-dim*], align(center)[*Task 2*]),
  table.hline(stroke: 0.4pt),
  [SigLIP 2], align(center)[コサイン（ヘッドなし、0 ペア）], align(center)[0.675], align(center)[0.565], align(center)[0.788],
  [EG2], align(center)[コサイン（ヘッドなし、0 ペア）], align(center)[0.649], align(center)[0.545], align(center)[0.777],
  [SigLIP 2], align(center)[訓練済みヘッド（20,000 ペア）], align(center)[0.742], align(center)[0.677], align(center)[0.872],
  [EG2], align(center)[訓練済みヘッド（20,000 ペア）], align(center)[0.745], align(center)[0.665], align(center)[0.854],
  [Qwen3-VL 8B], align(center)[zero-shot（参照、M4 実測）], align(center)[0.653], align(center)[0.632], align(center)[0.334],
  table.hline(stroke: 0.8pt),
)

コサイン条件の ROC-AUC は Task 1 で 0.717 / 0.708、Task 1-dim で 0.705 / 0.683（SigLIP 2 / EG2 の順）。訓練済みヘッドの行は再生成 seed 0 の値であり、表 1 の3 seed 平均とは異なる。

== 4.4 Task 2 崩壊の失敗分類

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 4: Qwen Task 2 の失敗分類（1,000 件中、保存済み生成文から）]]
#table(columns: 6, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*seed*], align(center)[*範囲外の文字*], align(center)[*解釈できたが不正解*], align(center)[*解釈できて正解*], align(center)[*解釈済みの正解率*]),
  table.hline(stroke: 0.4pt),
  [FT], align(center)[0], align(center)[219], align(center)[586], align(center)[195], align(center)[0.250],
  [FT], align(center)[1], align(center)[220], align(center)[591], align(center)[189], align(center)[0.242],
  [FT], align(center)[2], align(center)[142], align(center)[553], align(center)[305], align(center)[0.355],
  [ZS], align(center)[0], align(center)[40], align(center)[626], align(center)[334], align(center)[0.348],
  table.hline(stroke: 0.8pt),
)

no\_letter と multiple\_letters は全条件・全 seed で 0 件だった。範囲外の文字は "E" のような A–D 外の単独文字である。

読み取りは3点ある。第一に、崩壊は形式だけの問題ではない。seed 0 の誤り 805 件のうち形式失敗は 219 件（27%）で、残りは解釈できたのに選択が誤っている。解釈済みに限った正解率が0.250 と 4 択の偶然水準そのものであり、seed 1 も 0.242 と同様である。ただしこれは「選択の信号が消えた」ことを意味しない。次節の文字ずれ診断が示すように、誤りの大半は正解より一文字後ろへの系統的なずれである。第二に、予測文字には偏りがある。FT は D に偏り（解釈済みの約 32%）、ZS は A・B に強く偏る（B が 44%）。第三に、seed 2 は形式失敗が 142 件に減り解釈済み正解率も 0.355 と偶然を上回るなど質的に異なるが、学習 manifest・adapter 設定・評価設定の記録に seed 間の異常は見当たらなかった（adapter 設定の差は target\_modules の並び順のみ）。seed 2 が他と異なる理由は未特定である。ZS の失敗は形式失敗 4% で大半が選択ミスであり、FT の崩壊とは別種である。

== 4.5 文字ずれ診断（Task 2）

[1] は自らの追加学習モデルについて、範囲外の "E" 回答が12.9%、正解より一文字後ろの文字を出す回答が 54.1% あったと報告し、図面自体を最初のラベル付き候補として数える挙動を示唆した（文献値）。本稿の保存済み生成文でも同じ集計を行った（表 5、全数値は results/review\_followup/）。

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 5: Qwen Task 2 の文字ずれ（1,000 件中）]]
#table(columns: 6, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*seed*], align(center)[*公式スコア*], align(center)[*一文字後ろ*], align(center)[*一文字前*], align(center)[*戻し採点（診断値）*]),
  table.hline(stroke: 0.4pt),
  [FT], align(center)[0], align(center)[0.195], align(center)[733], align(center)[24], align(center)[0.733],
  [FT], align(center)[1], align(center)[0.189], align(center)[777], align(center)[12], align(center)[0.777],
  [FT], align(center)[2], align(center)[0.305], align(center)[599], align(center)[20], align(center)[0.599],
  [ZS], align(center)[0], align(center)[0.334], align(center)[332], align(center)[99], align(center)[0.332],
  table.hline(stroke: 0.8pt),
)

本研究の追加学習条件では、全回答に占める「一文字後ろ」の割合は 73.3% / 77.7% / 59.9% と、[1] の報告よりさらに強く現れた。"E" 回答（219 / 220 / 142 件）は、正解が D のときに一文字後ろへずれた結果と一致する（混同行列はresults/review\_followup/shift\_confusion.csv）。予測文字を一律に 1 つ戻す診断採点（公式スコアではなく診断値）では、精度は 0.733 / 0.777 / 0.599 まで回復する。zero-shot では一文字後ろが 33.2% あるものの、戻し採点は 0.332 と元の0.334 と変わらず、系統的なずれとは言えない。以上から、Task 2 崩壊の主因は幾何的な対応能力の喪失ではなく、ラベル対応の失敗であると結論する。追加学習モデルは候補の選択自体は概ねできているが、文字との対応付けが 1 つずれている。

== 4.6 誤りの重なりとグループ別内訳

5 条件の予測の重なり（表は付録 C）では、全条件が失敗する共通の難問は Task 1 で 30–39 件（3–4%）、Task 2 で 6–10 件（約 1%）しかなく、失敗は条件ごとに異なる item で起きている。条件間の item 単位の変化を見ると、部分更新の Task 2 改善はほぼ一方通行である（凍結に対して直した 98–121 件 / 壊した13–24 件）。再生成 seed 0 でも直した 116 件 / 壊した 17 件と再現された（4.1 節）。対照的に Qwen FT は Task 2 で ZS に対して直した 85–157 件 / 壊した 186–233 件と純減が大きい。

Task 1-dim の公式グループ別（seed 0、表 6）では、凍結・部分更新は hard\_neg が最も難しいという共通の傾向を示し、部分更新は全グループを底上げする。一方 Qwen FT は easy\_neg 0.972 /hard\_neg 0.936 と否定側で ZS（0.708 / 0.684）を大きく上回る反面、positive は 0.396 と ZS（0.568）を大きく下回る。seed 1/2 でも同じ形で、positive は 0.558 / 0.546、否定側は0.85–0.94 の範囲にある。Yes/No 形式のペアだけでの追加学習が「No と答える」方向にモデルを寄せた結果と解釈できる。Task 1-dim の seed 間ばらつき（0.675 / 0.719 / 0.725）の主因はこの positive 側のばらつきである。

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 6: Task 1-dim グループ別精度（seed 0）]]
#table(columns: 6, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*simple*], align(center)[*complex*], align(center)[*easy\_neg*], align(center)[*hard\_neg*], align(center)[*positive*]),
  table.hline(stroke: 0.4pt),
  [SigLIP 2 凍結], align(center)[0.662], align(center)[0.678], align(center)[0.772], align(center)[0.580], align(center)[0.664],
  [EG2 凍結], align(center)[0.652], align(center)[0.676], align(center)[0.700], align(center)[0.624], align(center)[0.666],
  [EG2 部分更新], align(center)[0.748], align(center)[0.772], align(center)[0.768], align(center)[0.684], align(center)[0.794],
  [Qwen FT], align(center)[0.636], align(center)[0.714], align(center)[0.972], align(center)[0.936], align(center)[0.396],
  [Qwen ZS], align(center)[0.590], align(center)[0.674], align(center)[0.708], align(center)[0.684], align(center)[0.568],
  table.hline(stroke: 0.8pt),
)

== 4.7 seed 間のばらつきと外れ値

SigLIP 2 の Task 1-dim は seed 0（0.670）が seed 1/2（0.707 / 0.701）より低い外れ値である。seed 0 が誤った330 件の内訳は、seed 1・2 も誤る共通難問が 120 件、seed 0 だけの誤りが 138 件、片方だけが誤るものが 72 件で、少数の壊れた item ではなく広く散った誤りであり、head 全体がseed 0 で少し弱い形の外れ方だった。

== 4.8 学習曲線のフォローアップ

学習曲線用の run の保存済み予測を使い、10,000 ペア時点と 20,000ペア時点を item 単位で比べた。Task 2 の伸びは、10,000 時点でhead の上位 2 候補のスコア差（margin）が小さい半分の item にほぼ集中する: 低 margin 側では直した 38–50 件・壊れた16–35 件が動いたのに対し、高 margin 側では直した 0–5 件・壊れた 0–4 件しか動いていない。確信のある item は 10,000ペアで既に安定しており、追加データは境界付近を押し上げている。Task 1 は入れ替わりが激しい割に純増が小さく、SigLIP 2 のseed 0 では純減（直した 69 / 壊した 84、曲線の 0.740 → 0.725に対応）も見られた。

== 4.9 学習データと評価問題の重なり（層別精度）

3.1 節で開示した部品の重なりについて、各 item を「学習manifest の部品を参照する（train 層）」「検証 manifest のみ（val 層）」「どちらも参照しない（clean 層）」に分け、精度を層別に再集計した。凍結 2 条件については、2026-12-02 にColab（A100）で再生成した seed 0 の予測で item 単位の再分析を行った（層の件数は 2026-11-11 の診断と全タスクで完全一致し、再計算した全体精度は再生成の記録と全 6 項目で一致した。詳細は results/regen\_frozen/deconfounded.csv）。部分更新の予測は 2026-12-03 に Colab（L4）で再生成し、同じ定義で層別に再集計した（層の件数は 2026-11-11 の診断と全タスクで完全一致。詳細はresults/regen\_partial/deconfounded.csv）。Qwen 条件の予測は保存先の削除で失われたままであり、こちらは2026-11-11 の診断の pooled 集計（results/review\_followup/overlap\_strata.csv）が残るのみである。

再分析で判明した層の構成が、解釈を大きく変える。Task 1 /Task 1-dim では、train 層の 121 件と val 層の 16 件は*全件が負例*であり、正例 500 件は全て clean 層にある。したがって train 層の pooled 精度は特異度そのものであり、感度と特異度が混ざった clean 層の pooled 精度との差（従来行っていた train − clean の比較）は、ラベル混合比の違いを含む交絡した比較だったことになる。train 層ではbalanced accuracy も定義できない。交絡除去後の比較は、負例のみ（特異度）の train 対 clean で行う。

負例のみで比べると、凍結 2 条件では train 層が clean 層を系統的に上回ることはない。Task 1 では SigLIP 2 が train 0.678 対 clean 0.678 と同値、EG2 が 0.777 対 0.752 であり、Task 1-dim では SigLIP 2 が 0.455 対 0.441、EG2 が0.736 対 0.705 で、いずれも train 層 n = 121 の範囲の小さな差にとどまる。正例（感度）は全て clean 層にあり、Task 1 で SigLIP 2 0.816 / EG2 0.740、Task 1-dim で0.916 / 0.620 である。balanced accuracy も全体と cleanのみでほぼ一致する（Task 1 で 0.742 対 0.747、0.745 対0.746、Task 1-dim で 0.677 対 0.678、0.665 対 0.663）。すなわち、エンコーダ条件の数字が重なりで持ち上げられた形跡はないという従来の結論は、負例のみの交絡除去後も維持される。Task 2 には正負ラベルがなく、再生成 seed 0では SigLIP 2 が train 0.849 / clean 0.902、EG2 がtrain 0.863 / clean 0.845 と方向は条件により異なり、層間の差は小さい。

部分更新についても、再生成 seed 0 の予測で負例のみの交絡除去を行った。Task 1 では train 層 0.736 対 clean 層0.780、Task 1-dim では 0.744 対 0.760 と、train 層がclean 層を上回ることはなく、重複による水増しは部分更新についても認められない。Task 1 の改善は感度の改善によるものである（凍結 EG2 0.740 → 部分更新 0.788）。負例側の train 層では部分更新はむしろ凍結 EG2 を下回る（0.777 → 0.736）ため、改善が学習ペアへの接触（記憶）によるものとは言えない。Task 1-dim でも感度は 0.620 →0.764 と大きく改善し、特異度も train 層・clean 層の両方で改善した。Task 2 は 3 層でほぼ均一である（train 0.951 / val 0.955 / clean 0.956）。clean 層の pooled精度でも部分更新は全タスクで最良である（Task 1 0.784、Task 1-dim 0.762、Task 2 0.956。凍結 EG2 の clean 層は0.745 / 0.656 / 0.845、SigLIP 2 は 0.758 / 0.716 /0.902）。2026-11-11 の pooled 集計（3 seed 平均）でも同じ結論であり、再生成で裏付けられた。

Qwen 追加学習の解釈は弱めざるを得ない。2026-11-11 のpooled 集計では、Task 1 の train 層で 0.93–0.98（seed 0では 0.975）に達し、clean 層は 0.718（3 seed 平均、全体0.750）であった。しかし層の構成を踏まえると、train 層の高値は全件負例の層での特異度に相当する。Qwen FT はもともと負例側に強く（4.6 節: Task 1-dim の負例で0.85–0.97）、予測実物が失われているため、clean 層での特異度を分離して「学習したペアへの接触が全体値を押し上げた」かどうかを再計算で確かめることはできない。未見部品だけの pooled 比較では Qwen FT（0.718）はEG2 凍結（clean 0.756、同じ診断の値）を下回るが、train 層の高値をもって学習ペアの記憶と断定することは避ける。val 層は件数が少なく（Task 1 系 16 件、Task 2 34–44 件）、解釈は留保する。

== 4.10 Phase 4 の追加実験（seed 0）

レビューで指摘された追加実験 3 件を、2026-12-04〜08 にColab（L4）で seed 0 のみ実施した。いずれも損失・更新範囲・評価方法以外は主比較と同一条件（共通 20,000 ペア、共通head、検証による閾値調整）であり、結果は表 7 にまとめる。以下では 3 seed 平均ではなく seed 0 単独の値で比べる。

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 7: Phase 4 の精度（seed 0、accuracy\_all。回答率は Qwen 文字生成の Task 2（0.767）以外すべて 1.0）]]
#table(columns: 4, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*Task 1*], align(center)[*Task 1-dim*], align(center)[*Task 2*]),
  table.hline(stroke: 0.4pt),
  [EG2 部分更新 InfoNCE（4-1）], align(center)[*0.790*], align(center)[*0.785*], align(center)[0.952],
  [EG2 部分更新 BCE（再生成）], align(center)[0.774], align(center)[0.755], align(center)[*0.953*],
  [SigLIP 2 部分更新（4-3）], align(center)[0.765], align(center)[0.734], align(center)[0.938],
  [SigLIP 2 凍結（再生成）], align(center)[0.742], align(center)[0.677], align(center)[0.872],
  [Qwen FT 再学習（4-2、文字生成）], align(center)[0.744], align(center)[0.721], align(center)[0.075],
  [Qwen ZS（M4、文字生成）], align(center)[0.653], align(center)[0.632], align(center)[0.334],
  table.hline(stroke: 0.8pt),
)

=== 4.10.1 InfoNCE 損失による部分更新

変えたのは損失のみ（BCE → InfoNCE、temperature 0.07）で、更新範囲・学習ペア・評価は BCE 版と同一である。精度はTask 1 0.790 / Task 1-dim 0.785 / Task 2 0.952 で、BCE 版再生成（0.774 / 0.755 / 0.953）との item 単位のペア比較（McNemar 検定）では、Task 1-dim で +0.030（95% CI [+0.008, +0.052]、exact p = 0.011）と有意に上回り、Task 1は +0.016（CI [−0.006, +0.038]、p = 0.181）で有意でなく、Task 2 は −0.001（p = 1.0）で同点であった。凍結 EG2 との比較では 3 タスクすべて有意で、Task 1 は +0.045（p = 0.0015）、Task 1-dim は +0.120（p = 4.1e-13）、Task 2 は +0.098（p = 9.9e-19）であった。BCE 版が凍結比でTask 1 が境界線上（p = 0.054）だったのに対し、InfoNCE 版は有意に届いている。Task 1-dim の改善は感度（0.764 → 0.782）と特異度（0.746 → 0.788）の両方から来ている。損失の変更はTask 2 の選択性能には効いておらず（0.95 台で飽和）、効いているのは二値判定、とりわけ dim 条件である。コストは合計2.731 GPU-h（学習 6,175.2 秒、再抽出 3,638.6 秒）で、BCE 版再生成とほぼ同じである。

=== 4.10.2 SigLIP 2 の部分更新

SigLIP 2 でも EG2 と同じ考え方で部分更新を行った。更新範囲は視覚エンコーダの最後の 2 ブロック＋post-layernorm＋attention pooling head（scope `last_k:vision_model.encoder.layers:2`、probe で確認）、学習可能パラメータは 21,264,384（probe 実測）である。精度はTask 1 0.765 / Task 1-dim 0.734 / Task 2 0.938 で、凍結SigLIP 2 再生成（0.742 / 0.677 / 0.872）とのペア比較では、Task 1-dim で +0.057（CI [+0.019, +0.095]、p = 0.0043）、Task 2 で +0.066（CI [+0.045, +0.087]、p = 5.3e-10）と有意に改善し、Task 1 は +0.023（CI [−0.006, +0.052]、p = 0.142）で有意でなかった。EG2 部分更新 BCE 版との比較では3 タスクとも有意差はなく（p = 0.518 / 0.184 / 0.110）、seed 0 の一点比較では両者は統計的に区別できない。InfoNCE 版との比較では Task 1-dim でのみ InfoNCE が有意に優位（−0.051、p = 0.00042）で、現時点の最良は InfoNCE 版のままである。

改善の内訳は EG2 系と対照的である。凍結 SigLIP 2 は「Yes」寄りのバイアスが強く（Task 1-dim：感度 0.916・特異度0.438）、部分更新はこれを「No」側へ補正する（感度 0.614・特異度 0.854）。特異度の改善幅（+0.416）が感度の悪化幅（−0.302）を上回るため精度は純増している。EG2 部分更新の改善が感度の改善によるものだったのとは逆のパターンであり、部分更新の効き方はエンコーダによって異なる。コスト面でも特筆すべきで、学習は 373.2 秒（0.104 GPU-h、EG2 部分更新の学習の約 1/17）、全工程の合計は 0.210 GPU-h に収まった。ピーク VRAM は probe で 2.07 GB と、計画時の見込み（9〜12 GB）を大きく下回った。

=== 4.10.3 Qwen 追加学習の再学習と制御アブレーション

M4 のアダプタは保存先の削除で失われていたため、M4 と同一条件（QLoRA r16 α32、lr 1e-4、1 epoch、共通 20,000 ペア、seed 13）で再学習し、文字生成と P(Yes) スコアリングを同一モデルで対比した。P(Yes) は Yes/No の初回生成トークンの logits に対するsoftmax で、制御は次の 4 通りである。A: 評価プロンプト（system なし、画像順は render 先）、B: 学習時と一致させたプロンプトと画像順（SYSTEM\_PROMPT＋QUESTION、図面先）、C:検証 2,000 ペアで調整した閾値、D: Task 2 の pairwise P(Yes) argmax（B のプロンプト）。

再学習 FT の文字生成は Task 1 0.744 / Task 1-dim 0.721 /Task 2 0.075（回答率 0.767）で、M4（0.748 / 0.675 / 0.195）と同様に Task 2 で崩壊した。文字ずれ表では one-past が0.887 と M7 の 3 seed（0.599〜0.777）をすべて上回り、1 文字戻すと 0.887 まで回復する。崩壊は再学習でも再現し、むしろ強まった。ただし seed 0 のみの再学習であり、強さの差がseed 変動か再現性の差かは断定できない。

制御評価の結果を表 8 に示す。決定的なのは Task 2 のpairwise P(Yes) argmax で、再学習 FT は 0.972 に達し、文字生成の 0.075 とは正反対である。ZS の argmax（0.765）も文字生成（0.334）を大きく上回る。同一モデル内の直接比較では、argmax が正しい 743 件のうち文字はその 1 つ先に 655 件（88.2%）であり、モデルが選んだ答えを 1 文字ずらして出力していることが確認できた。すなわち *Task 2 の崩壊は識別能力の喪失ではなく、文字への写像（デコード）の問題である*。これは 4.5 節の文字ずれ診断の結論を、同一モデルの選択能力との対比で裏付けたものである。

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 8: Qwen 制御評価（seed 0、P(Yes)。p05 は閾値 0.5、tuned は検証チューニング済み閾値）]]
#table(columns: 6, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*Task 1 eval p05 / tuned*], align(center)[*Task 1 train p05 / tuned*], align(center)[*Task 1-dim eval p05 / tuned*], align(center)[*Task 1-dim train p05 / tuned*], align(center)[*Task 2 argmax / 文字生成*]),
  table.hline(stroke: 0.4pt),
  [FT（再学習）], align(center)[0.747 / 0.756], align(center)[0.815 / 0.815], align(center)[0.728 / 0.746], align(center)[0.799 / 0.799], align(center)[*0.972* / 0.075],
  [ZS（ベース）], align(center)[0.648 / 0.648], align(center)[0.659 / 0.668], align(center)[0.638 / 0.638], align(center)[0.635 / 0.645], align(center)[0.765 / 0.334],
  table.hline(stroke: 0.8pt),
)

二値タスクでは、学習時と一致させたプロンプトと画像順（B）がFT の判定を大きく改善する（Task 1 で 0.747 → 0.815、Task 1-dimで 0.728 → 0.799）。ZS ではほぼ変わらない。FT が学習時のプロンプトと画像順に強く適応していることの証拠である。B ではFT の「No」寄りの偏りも解消される（Task 1 の感度 0.570 →0.834、特異度 0.924 → 0.796）。閾値チューニング（C）の効果は小さい（FT eval で +0.009 / +0.018、train-matched では閾値0.484 が 0.5 とほぼ同じため変化なし）。なお B は Task 2 の文字生成のずれを直すものではない。pairwise 評価は B のプロンプトを使っているにもかかわらず、文字生成は 0.075 のままである。

== 4.11 推論コスト（実運用コスト）

4.2 節の実験総時間には全タスクの評価時間も含まれる。実運用での累積コストは、モデルやキャッシュの準備にかかる時間と、運用開始後に処理するクエリ数に依存する。そこで本節では同一 GPU 上で 1 クエリあたりのコストを測り、準備コストと合わせた累積比較まで行う。測定は 2026-12-14〜15 にColab の NVIDIA L4 で実施した。

=== 4.11.1 測定プロトコル

条件は主比較の 5 条件（SigLIP 2 凍結、EG2 凍結、EG2 部分更新 BCE、Qwen ZS、Qwen FT）に、Phase 4 のEG2 部分更新 InfoNCE と SigLIP 2 部分更新を補助条件として加えた 7 条件である。チェックポイントは seed 0 のみを用いた（Qwen の LoRA 学習 seed は 13）。レイテンシの seed 依存性は小さいと考えられるが、精度の点は seed 0 の値であり、3 seed 平均（表 1）とは別物である。全条件を同一 L4・batch size 1（1 クエリ）で測り、ウォームアップ 20 クエリを除外して全 1,000 問を 3 反復した。計測は CUDA 同期付きのper-query 計測で、段階別内訳（読込・前処理・エンコード・prefill・decode 等）も記録した。電力は NVML サンプリングの積分による J/query で、アイドル電力を差し引かない gross を主比較とし、net は参考とする（アイドル電力は条件の起動ごとに測られ 29.1〜35.6 W と揃わないため、net の条件間比較には留保が付く）。全 126 ブロック（7 条件 × 3 タスク × 2 モード× 3 反復）が完了し、per-query 行からの再計算は保存済みサマリと一致した。反復間の予測は全組合せで完全一致し、測定は決定的であった。Qwen FT のアダプタは SHA-256 で同定し、対象 369 モジュールの照合とマージ前後の logits 差によるアダプタ効果のスモーク検証を通したものだけを用いた。

2 つのモードを測った。*nocache* はクエリの全画像（Task 1 系 2 枚、Task 2 は 5 枚）の読込・前処理・エンコードから回答までの End-to-End である。*cache* は候補レンダリング 2,555 種（評価 item のレンダリング union）を事前計算した状態で、未知の図面 1 枚から回答までを測る。エンコーダでは候補特徴を GPU 常駐させ図面だけをエンコードする。Qwen では候補の vision embedding（image\_embeds とDeepStack 特徴）を事前計算し、図面の vision 計算と LLM のprefill 全体・decode は毎クエリ実行する。Task 2 のプロンプトでは図面が候補より前に置かれるため候補の KV を図面間で再利用できず、Qwen cache が省くのは候補画像のvision tower 計算のみである。

cache 経路の正しさは等価性チェックで確認した。構築済みキャッシュを用いた 150 項目/条件の検査で、input\_ids・image\_grid\_thw・手動 decode と model.generate の一致率はZS・FT とも 1.0、logits の cosine 最小値は ZS 0.999192・FT 0.999077 であった。組み立て（位置・順序・DeepStack）の誤りではない。一方、本測定の cache/nocache 予測一致率はZS 0.9713・FT 0.9907 で、反転が残る。反転項目は競合マージンが 0.75 以下（BF16 logit の 3 ULP 以下）の近接同点に集中しており、nocache の一括 vision 計算と cache の事前計算との GEMM 形状差による BF16 丸め差と解釈できる。反転は cache 正解と nocache 正解がほぼ相殺し、精度差は最大 0.006 に収まった。したがって cache の精度は cache経路自体の実測値として報告し、nocache の値で置き換えない。ビット一致を強制するために nocache を画像単位の vision計算へ変えることは、通常の生成経路から離れるため行わなかった。エンコーダでも同じ数値差があり、推論測定のnocache 精度は再生成 seed 0 の値と最大 0.003 の範囲で一致した（Qwen FT は Phase 4-2 の再学習値と最大 0.002 の差）。

=== 4.11.2 精度とレイテンシ

図 6–8 にタスク別の精度 × レイテンシ（横軸対数）、表 9 にcache モードの数値を示す。主条件は塗りつぶしマーカー、補助条件は中抜き、cache は三角、nocache は円である。

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/infer_cost/figures/accuracy_latency_task1.svg", width: 82%)]
  #text(size: 8.5pt)[図 6: Task 1 の精度 vs 平均推論レイテンシ（L4、batch 1、横軸対数、3 反復プール）。]
]

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/infer_cost/figures/accuracy_latency_task1_dim.svg", width: 82%)]
  #text(size: 8.5pt)[図 7: Task 1-dim の精度 vs 平均推論レイテンシ（図 6 と同条件）。]
]

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/infer_cost/figures/accuracy_latency_task2.svg", width: 82%)]
  #text(size: 8.5pt)[図 8: Task 2 の精度 vs 平均推論レイテンシ（図 6 と同条件）。Qwen FT は右下に沈む。]
]

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 9: 推論コスト（cache モード、L4、3 反復プール 3,000 クエリ。精度は全問分母、回答率は Task 2 の Qwen ZS 0.958 / Qwen FT 0.767、他はすべて 1.0）]]
#table(columns: 8, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*タスク*], align(center)[*精度*], align(center)[*平均 ms*], align(center)[*P95 ms*], align(center)[*qps*], align(center)[*ピーク VRAM GB*], align(center)[*gross J/query*]),
  table.hline(stroke: 0.4pt),
  [SigLIP 2 凍結], align(center)[Task 1], align(center)[0.739], align(center)[14.9], align(center)[16.5], align(center)[66.84], align(center)[0.82], align(center)[0.65],
  [SigLIP 2 凍結], align(center)[Task 1-dim], align(center)[0.677], align(center)[15.1], align(center)[16.7], align(center)[65.94], align(center)[0.82], align(center)[0.65],
  [SigLIP 2 凍結], align(center)[Task 2], align(center)[0.876], align(center)[15.0], align(center)[16.4], align(center)[66.68], align(center)[0.82], align(center)[0.64],
  [EG2 凍結], align(center)[Task 1], align(center)[0.747], align(center)[111.9], align(center)[117.5], align(center)[8.94], align(center)[2.27], align(center)[6.62],
  [EG2 凍結], align(center)[Task 1-dim], align(center)[0.664], align(center)[112.0], align(center)[117.1], align(center)[8.93], align(center)[2.27], align(center)[6.64],
  [EG2 凍結], align(center)[Task 2], align(center)[0.854], align(center)[112.1], align(center)[119.6], align(center)[8.92], align(center)[2.27], align(center)[6.64],
  [EG2 部分更新 (BCE)], align(center)[Task 1], align(center)[0.773], align(center)[110.9], align(center)[117.3], align(center)[9.01], align(center)[2.27], align(center)[6.61],
  [EG2 部分更新 (BCE)], align(center)[Task 1-dim], align(center)[0.757], align(center)[111.0], align(center)[118.6], align(center)[9.01], align(center)[2.27], align(center)[6.62],
  [EG2 部分更新 (BCE)], align(center)[Task 2], align(center)[0.952], align(center)[110.8], align(center)[116.9], align(center)[9.03], align(center)[2.27], align(center)[6.54],
  [EG2 部分更新 (InfoNCE)], align(center)[Task 1], align(center)[0.790], align(center)[111.0], align(center)[118.3], align(center)[9.01], align(center)[2.27], align(center)[6.61],
  [EG2 部分更新 (InfoNCE)], align(center)[Task 1-dim], align(center)[0.784], align(center)[111.4], align(center)[119.1], align(center)[8.98], align(center)[2.27], align(center)[6.62],
  [EG2 部分更新 (InfoNCE)], align(center)[Task 2], align(center)[0.952], align(center)[111.1], align(center)[117.3], align(center)[9.00], align(center)[2.27], align(center)[6.61],
  [SigLIP 2 部分更新], align(center)[Task 1], align(center)[0.766], align(center)[15.0], align(center)[16.3], align(center)[66.62], align(center)[0.82], align(center)[0.65],
  [SigLIP 2 部分更新], align(center)[Task 1-dim], align(center)[0.736], align(center)[15.1], align(center)[16.5], align(center)[66.04], align(center)[0.82], align(center)[0.65],
  [SigLIP 2 部分更新], align(center)[Task 2], align(center)[0.939], align(center)[15.0], align(center)[16.5], align(center)[66.54], align(center)[0.82], align(center)[0.64],
  [Qwen ZS], align(center)[Task 1], align(center)[0.656], align(center)[363.6], align(center)[386.1], align(center)[2.75], align(center)[17.77], align(center)[25.46],
  [Qwen ZS], align(center)[Task 1-dim], align(center)[0.630], align(center)[353.9], align(center)[359.7], align(center)[2.82], align(center)[17.77], align(center)[25.12],
  [Qwen ZS], align(center)[Task 2], align(center)[0.320], align(center)[584.3], align(center)[636.5], align(center)[1.71], align(center)[18.01], align(center)[41.30],
  [Qwen FT], align(center)[Task 1], align(center)[0.745], align(center)[361.6], align(center)[385.6], align(center)[2.76], align(center)[17.77], align(center)[25.38],
  [Qwen FT], align(center)[Task 1-dim], align(center)[0.724], align(center)[353.9], align(center)[359.6], align(center)[2.82], align(center)[17.77], align(center)[25.13],
  [Qwen FT], align(center)[Task 2], align(center)[0.079], align(center)[583.0], align(center)[629.8], align(center)[1.71], align(center)[18.01], align(center)[41.19],
  table.hline(stroke: 0.8pt),
)

読み取りは 3 点ある。第一に、精度とレイテンシのフロンティアはエンコーダ側にある。EG2 部分更新 InfoNCE は cache 時約 111 ms で 0.790 / 0.784 / 0.952 と全タスク最高であり、Qwen FT（354–583 ms）の精度（0.745 / 0.724 / 0.079）を全タスクで上回る。主比較の 3 seed 結論（部分更新が最良）は、推論コスト軸でも、seed 0 の点比較でも保たれる。第二に、SigLIP 2 部分更新は約 15 ms・0.82 GB・0.65 J/query で0.766 / 0.736 / 0.939 を出し、低レイテンシ側のフロンティアを占める。EG2 部分更新との精度差は Task 2 で 0.013、レイテンシ差は約 7.4 倍である。第三に、Qwen は精度・レイテンシ・VRAM・エネルギーのいずれでもエンコーダに勝てない。cache 時でも 354–584 ms、ピーク VRAM 18.01 GB（nocache 18.13 GB）、gross 25–41 J/query であり、EG2 部分更新比でレイテンシ約 3.2–5.3 倍、VRAM 約 8 倍、エネルギー約 3.8–6.3 倍である。Qwen FT の Task 2 は本測定でも0.075 / 0.079（回答率 0.768 / 0.767）と崩壊し、4.10.3 節の署名を再現した。

Qwen cache の数値には留保が 1 つある。反復 1 では候補embedding の転送がコールドなため平均が押し上げられており、ZS Task 2 は反復 1 の 605.5 ms に対し反復 2–3 は 573.7 msである。表 9 はプロトコルどおり 3 反復プール値であり、定常状態のレイテンシは反復 2–3 が代表する。P95 も反復 1 の影響を受ける。

=== 4.11.3 キャッシュ高速化と VRAM

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/infer_cost/figures/cache_speedup_vram.svg", width: 82%)]
  #text(size: 8.5pt)[図 9: cache による平均レイテンシ高速化とピーク VRAM（条件 × タスク）。]
]

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 10: cache vs nocache の比較（高速化は平均レイテンシの比、精度差は cache − nocache）]]
#table(columns: 7, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*タスク*], align(center)[*高速化*], align(center)[*削減 %*], align(center)[*精度差*], align(center)[*VRAM nocache GB*], align(center)[*VRAM cache GB*]),
  table.hline(stroke: 0.4pt),
  [SigLIP 2 凍結], align(center)[Task 1], align(center)[1.43], align(center)[30.2], align(center)[+0.000], align(center)[0.80], align(center)[0.82],
  [SigLIP 2 凍結], align(center)[Task 1-dim], align(center)[1.42], align(center)[29.5], align(center)[+0.000], align(center)[0.80], align(center)[0.82],
  [SigLIP 2 凍結], align(center)[Task 2], align(center)[2.86], align(center)[65.0], align(center)[+0.001], align(center)[0.82], align(center)[0.82],
  [EG2 凍結], align(center)[Task 1], align(center)[1.61], align(center)[38.0], align(center)[+0.001], align(center)[1.78], align(center)[2.27],
  [EG2 凍結], align(center)[Task 1-dim], align(center)[1.62], align(center)[38.1], align(center)[-0.001], align(center)[1.78], align(center)[2.27],
  [EG2 凍結], align(center)[Task 2], align(center)[4.26], align(center)[76.5], align(center)[-0.001], align(center)[2.27], align(center)[2.27],
  [EG2 部分更新 (BCE)], align(center)[Task 1], align(center)[1.62], align(center)[38.2], align(center)[-0.002], align(center)[1.78], align(center)[2.27],
  [EG2 部分更新 (BCE)], align(center)[Task 1-dim], align(center)[1.62], align(center)[38.3], align(center)[+0.002], align(center)[1.78], align(center)[2.27],
  [EG2 部分更新 (BCE)], align(center)[Task 2], align(center)[4.31], align(center)[76.8], align(center)[+0.001], align(center)[2.27], align(center)[2.27],
  [EG2 部分更新 (InfoNCE)], align(center)[Task 1], align(center)[1.62], align(center)[38.2], align(center)[+0.000], align(center)[1.78], align(center)[2.27],
  [EG2 部分更新 (InfoNCE)], align(center)[Task 1-dim], align(center)[1.61], align(center)[37.9], align(center)[-0.002], align(center)[1.78], align(center)[2.27],
  [EG2 部分更新 (InfoNCE)], align(center)[Task 2], align(center)[4.30], align(center)[76.7], align(center)[+0.002], align(center)[2.27], align(center)[2.27],
  [SigLIP 2 部分更新], align(center)[Task 1], align(center)[1.43], align(center)[30.2], align(center)[+0.001], align(center)[0.80], align(center)[0.82],
  [SigLIP 2 部分更新], align(center)[Task 1-dim], align(center)[1.42], align(center)[29.4], align(center)[-0.001], align(center)[0.80], align(center)[0.82],
  [SigLIP 2 部分更新], align(center)[Task 2], align(center)[2.85], align(center)[65.0], align(center)[+0.000], align(center)[0.82], align(center)[0.82],
  [Qwen ZS], align(center)[Task 1], align(center)[1.09], align(center)[8.1], align(center)[-0.002], align(center)[17.78], align(center)[17.77],
  [Qwen ZS], align(center)[Task 1-dim], align(center)[1.12], align(center)[10.6], align(center)[-0.006], align(center)[17.78], align(center)[17.77],
  [Qwen ZS], align(center)[Task 2], align(center)[1.31], align(center)[23.4], align(center)[-0.001], align(center)[18.13], align(center)[18.01],
  [Qwen FT], align(center)[Task 1], align(center)[1.10], align(center)[8.8], align(center)[+0.001], align(center)[17.78], align(center)[17.77],
  [Qwen FT], align(center)[Task 1-dim], align(center)[1.12], align(center)[10.6], align(center)[+0.005], align(center)[17.78], align(center)[17.77],
  [Qwen FT], align(center)[Task 2], align(center)[1.31], align(center)[23.7], align(center)[+0.004], align(center)[18.13], align(center)[18.01],
  table.hline(stroke: 0.8pt),
)

エンコーダの高速化は Task 2 で大きい（EG2 系 4.26–4.31 倍、SigLIP 2 系 2.85–2.86 倍）。候補 4 枚のエンコードが省けるためである。Task 1 系では 2 枚中 1 枚しか省けず、画像読込・前処理の固定費が残るため 1.42–1.62 倍にとどまる。Qwen はTask 2 でも 1.31 倍（23–24% 削減）である。段階別内訳ではvision が 188 ms から 32 ms へ減る一方、prefill 442 ms とdecode 約 70 ms が支配項であり、キャッシュを入れても583–584 ms かかる。これはプロンプト構造に起因する構造的な限界で、候補 KV の再利用ができない限り解消しない。VRAM はエンコーダ cache でプール常駐分だけ増える場合がある（EG2 Task 1 系で +0.50 GB）が、最大でも 2.27 GB で、Qwen の 18.13 GB とは桁が違う。Qwen のキャッシュファイルは21.43 GB あり、転送の冷間効果（4.11.2 節）と合わせて運用上の負担になる。

=== 4.11.4 準備コストと累積コスト

累積コストは「総 GPU 秒(N) = 準備コスト + N × 平均レイテンシ」で定義する。準備コストは学習コスト +プール/キャッシュ構築とし、nocache では構築分を含めない。学習コストは既存の実測台帳の L4 記録を用い、本実験では再測定していない。表 11 に準備コストと cache 導入の損益分岐 N、図 10–13 に累積曲線を示す。

#par(first-line-indent: 0em)[#text(size: 8.5pt, weight: "bold")[表 11: 準備コストと cache 導入の損益分岐 N（構築の括弧内は encode 分。分岐 N は cache の累積コストが nocache を下回るクエリ数）]]
#table(columns: 7, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*学習 s*], align(center)[*構築 s（encode）*], align(center)[*準備合計 s*], align(center)[*分岐 N Task 1*], align(center)[*Task 1-dim*], align(center)[*Task 2*]),
  table.hline(stroke: 0.4pt),
  [SigLIP 2 凍結], align(center)[2.2], align(center)[20.0 (20.0)], align(center)[22.2], align(center)[3,101], align(center)[3,162], align(center)[720],
  [EG2 凍結], align(center)[2.0], align(center)[256.7 (256.7)], align(center)[258.7], align(center)[3,742], align(center)[3,725], align(center)[702],
  [EG2 部分更新 (BCE)], align(center)[6,286.7], align(center)[254.1 (254.1)], align(center)[6,540.8], align(center)[3,703], align(center)[3,683], align(center)[693],
  [EG2 部分更新 (InfoNCE)], align(center)[6,177.4], align(center)[253.8 (253.8)], align(center)[6,431.3], align(center)[3,701], align(center)[3,734], align(center)[693],
  [SigLIP 2 部分更新], align(center)[375.4], align(center)[20.2 (20.2)], align(center)[395.7], align(center)[3,122], align(center)[3,210], align(center)[728],
  [Qwen ZS], align(center)[0.0], align(center)[1,124.0 (142.7)], align(center)[1,124.0], align(center)[34,880], align(center)[26,882], align(center)[6,290],
  [Qwen FT], align(center)[35,112.3], align(center)[733.4 (140.1)], align(center)[35,845.6], align(center)[21,081], align(center)[17,453], align(center)[4,048],
  table.hline(stroke: 0.8pt),
)

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/infer_cost/figures/cumulative_cost_task1.svg", width: 82%)]
  #text(size: 8.5pt)[図 10: Task 1 の累積コスト（準備コスト + N × 平均レイテンシ）。]
]

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/infer_cost/figures/cumulative_cost_task1_dim.svg", width: 82%)]
  #text(size: 8.5pt)[図 11: Task 1-dim の累積コスト（図 10 と同定義）。]
]

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/infer_cost/figures/cumulative_cost_task2.svg", width: 82%)]
  #text(size: 8.5pt)[図 12: Task 2 の累積コスト（図 10 と同定義）。]
]

#place(top, scope: "parent", float: true)[
  #align(center)[#image("../../results/infer_cost/figures/cumulative_cost_pooled.svg", width: 82%)]
  #text(size: 8.5pt)[図 13: 3 タスク合算の累積コスト（図 10 と同定義）。]
]

Qwen のキャッシュ構築は 21.43 GB の safetensors 書込みが支配的で（ZS は構築 1,124.0 秒のうち encode 142.7 秒・save 981.3 秒）、実運用準備コストには書込み込みの実測総時間を用いた。埋め込みをメモリ常駐させる運用では構築費は encode分まで下がり、損益分岐 N も下がる（Qwen の encode-only 分岐は774–4,428 クエリ）。

cache 導入の損益分岐はエンコーダでは現実的である。EG2 系のプール構築約 254 秒は Task 2 で約 700 クエリ（693–702）、Task 1 系で約 3,700 クエリ（3,683–3,742）で回収でき、SigLIP 2 系も Task 2 で約 720–728 クエリである。候補カタログが固定される実運用ではキャッシュ前提が妥当である。Qwen は書込み込みでは Task 2 でも 4,048–6,290 クエリ、Task 1 では 21,081–34,880 クエリを要する。

partial vs frozen の時間面の損益分岐は実用域にない。partial のレイテンシは frozen とほぼ同じため、分岐は数百万クエリ規模（EG2 部分更新 BCE の cache・Task 2 で 4,631,789）か、SigLIP 2 部分更新の Task 1 / Task 2 のように存在しない。partial の価値は速度ではなく精度であり、EG2 部分更新はTask 2 で +0.098、SigLIP 2 部分更新は +0.063 の精度をほぼ同じレイテンシで得る。準備差は EG2 で約 6,282 秒、SigLIP 2 で約 373 秒であり、この精度差をどう評価するかは運用側の判断になる。

Qwen FT の準備コスト 35,112.3 秒（cache 構築込み35,845.6 秒）は時間面では回収できない。ZS との分岐はnocache では存在せず（FT のレイテンシが ZS 以下にならない）、cache でも Task 1 で 17,404,869 クエリ、Task 1-dim で5,802,269,965 クエリ、Task 2 で 25,657,730 クエリである。しかも Task 2 では精度が ZS を 0.241 下回るため、時間をかけても精度は得られない。FT の Task 1 系の精度向上（+0.089 / +0.094、cache）自体も EG2 部分更新の水準に達しておらず、準備コストを払う根拠は本条件の範囲では見当たらない。

=== 4.11.5 エネルギー

gross J/query はレイテンシ差をほぼそのまま反映する。cache 時でSigLIP 2 系約 0.65 J/query、EG2 系約 6.6 J/query、Qwen 25–41 J/query であり、nocache の EG2 Task 2 は31.10 J/query まで上がる。平均電力はエンコーダで 42–65 W、Qwen で約 70 W であり、モデル規模と prefill 支配が電力面でも効いている。net J/query はアイドル電力（条件起動ごとに測定、29.1〜35.6 W）の差し引き方に依存するため、条件間比較はgross を主とし、net は参考値として併記するにとどめる（全数値は results/infer\_cost/analysis/energy\_comparison.csv）。

=== 4.11.6 推論測定の限界

- チェックポイントは seed 0 のみで、学習 seed のばらつきは評価していない。精度点は seed 0 の値である。

- 単一 GPU（L4）・batch size 1 の測定である。バッチ推論や別 GPU では相対順位が変わりうる。

- 候補プールは評価セットのレンダリング union 2,555 種であり、候補カタログが固定される前提の測定である。候補が頻繁に入れ替わる運用では構築費の償却条件が変わる。

- 学習コストは既存の実測台帳から用い、本実験では再測定していない。論文規約（36,366 枚抽出を含む）の準備コストは参考値として results/infer\_cost/analysis/preparation\_costs.csvに併記した。

- 電力は GPU 全体の NVML 測定であり、ホスト CPU やストレージの電力は含まない。

- Qwen cache のプール値は反復 1 の冷間転送を含む（4.11.2 節）。定常状態は反復 2–3 の値が代表する。

= 5. 考察

*なぜ部分更新が勝つのか。* 部分更新は、凍結特徴の上にタスク固有の方向へエンコーダ末端だけを動かすため、汎用の視覚表現を壊さずに図面ドメインへの適応が効いたと考えられる。item 単位でも改善がほぼ一方通行（4.6 節）で、seed 変動の小ささと整合する。コストも学習 1.33 GPU 時間 +再抽出 0.87 GPU 時間（seed 0、RTX PRO 4000 Blackwell実測）と、VLM の追加学習より大幅に小さい。L4 での再生成では学習 1.75 GPU 時間 + 再抽出 1.02 GPU 時間（合計 2.77 GPU 時間）であった（機種が違うため M5 の記録と直接比較はしない）。推論コストでも、EG2 部分更新はQwen の約 1/3〜1/5 のレイテンシ、約 1/8 の VRAM、約 1/4〜1/6 のエネルギーで全タスクの精度を上回り（4.11 節）、準備と運用の両面で優位が保たれた。

*なぜ VLM の追加学習が Task 2 で崩れるのか。* 学習データがTask 1 形式の Yes/No ペアのみであったため、4 択の回答形式との対応付けが壊れた。4.5 節の診断では、失敗の主因は選択能力の喪失ではなく「正解より一文字後ろ」を出すラベル対応のずれであり、これは [1] が自らの追加学習モデルで報告した失敗の形と一致する。[1] は LoRA 追加学習について「検証精度は数ポイント改善するがバイアスが強まる」と報告しており、本稿のTask 1 の改善（0.653 → 0.750、ただし clean 層では 0.718）とTask 1-dim の非対称性（肯定項目の落ち込み）はその所見と整合する。なお、train 層で Qwen FT が示した 0.93–0.98 は全件負例の層での特異度であり、学習ペアの記憶の証拠としては読めない（4.9 節）。ただし本稿の条件は学習ペア・採点を統制した再測定であり、[1] の追加学習と同一条件ではない点に注意する。実務的な含意として、複数タスク形式で使う VLM を単一形式のペアで追加学習する場合は、形式の混在（A–D 形式の例を含める）と、形式失敗率に加えて文字ずれの監視が必要である。4.10.3 節の制御実験は、この診断を同一モデル内の P(Yes) 対比で直接裏付けた。

*実務家への指針。* 主比較で学習を伴う 4 条件のうち、実験総時間が最も短いのは SigLIP 2 凍結 + 共通 head（0.35 GPU 時間）、平均精度が最も高いのは EG2 部分更新（1.82 GPU 時間）である。4.11 節の L4 での測定では、精度を最優先するなら EG2 部分更新（InfoNCE）であり、cache 時約 111 ms・2.27 GB・6.6 J/query で全タスク最高精度を出す。スループットと電力の制約が厳しいなら SigLIP 2 部分更新であり、約 15 ms・0.82 GB・0.65 J/query で Task 2 0.939 を出し、準備コストも395.7 秒と小さい。候補カタログが固定される運用では、キャッシュ構築費は Task 2 で約 700 クエリで回収できるため、キャッシュ前提の設計が妥当である。8B 級 VLM の追加学習は、学習時間（35,112 秒）を時間面で回収できず、Task 2 では精度も得られないため、本条件では採用根拠が無い。VLM を使う場合は、文字生成ではなく pairwise スコアリングのような選択能力を直接測る評価と、候補 KV を再利用できるプロンプト設計が前提になる。ただし外部評価は未実施であり、この指針は本ベンチマークと L4・batch 1 の測定条件の範囲に限る。

*Phase 4 が主結論に加えるもの。* 損失を InfoNCE に変えるだけで Task 1-dim が有意に改善し（4.10.1 節）、部分更新の余地は損失の側にも残っていた。SigLIP 2 の部分更新は EG2 版と統計的に区別できず、しかも学習コストは約 1/17 であったことから（4.10.2 節）、小さいエンコーダでの部分更新は費用対性能の観点で有力な選択肢である。ただしこれらはいずれも seed 0 のみの比較であり、3 seed での再現は今後の課題である。Qwen の制御実験（4.10.3 節）は、Task 2 の崩壊がデコードの問題であることを同一モデル内の対比で決定的に示した。実務的には、4 択の文字出力に頼る評価はモデルの選択能力を過小評価しかねないため、選択能力そのものを測る評価（pairwise スコアリング等）を併記すべきである。

*推論コストが主結論に加えるもの。* 学習込み GPU 時間だけの比較では、実運用での応答速度は分からなかった。同一 GPU で推論を測定すると、次の傾向が見られた。部分更新は準備コストが凍結条件より大きいにもかかわらず、推論レイテンシが凍結とほぼ同じで精度だけが高いため、累積コスト曲線では常に凍結条件の上方（高精度側）に位置する。Qwen は準備・推論の両方で最も高価であり、キャッシュによる高速化も prefill 支配のため限られる。「最大のモデルや最も高価な手法が最良の実運用点を与えない」という主結論は、準備コストと推論コストの両軸で支持される。

= 6. 制限事項

- 単一ベンチマーク・単一データセットでの結果であり、外部評価は未実施である。

- 本研究の学習ペアと公式評価 item の間には参照部品の重なりがある（3.1 節、4.9 節）。重なり層は Task 1 系では全件負例であり、pooled な層別比較はラベル混合比の交絡を含む。負例のみの比較では凍結条件に水増しは認められず、主結論は交絡除去後も変わらない。Qwen 追加学習については予測実物が喪失しており負例のみの再計算ができないため、train 層の高値の解釈（学習ペアの記憶か負例側のバイアスか）は確定できない。部分更新についても 2026-12-03 の再生成で負例のみの再計算を行い、train 層が clean 層を上回ることはなく、水増しは認められなかった（4.9 節）。

- 配布 split の ID 数は [1] v2 の記載と異なる。どちらが正かは配布元の今後の更新を待つ。

- 学習・抽出の GPU 時間は run ごとに機種が異なる（RTX 4090、RTX PRO 4000 / 4500、L4 等）ため、準備コストの厳密比較には留保が付く。推論コストについては機種を揃えた再測（同一 L4、4.11 節）を実施したが、学習コスト自体は再測定しておらず、累積比較の準備コストには台帳の L4 記録を用いた。

- 部分更新 seed 0 の工程別 GPU 時間の合計（約 2.20GPU-h、7,913.2 秒）と、当時記録した実行環境の実働時間（約 1.85 時間、約 6,647 秒）が整合しない。工程合計が実働を約 21 分上回ることまでは算術で確定するが、コスト台帳（results/costs.jsonl）には時刻・実行環境の識別情報が無く、どちらの記録がずれているかは一次記録の喪失により判別できず、原因は未解消である。部分更新の平均 GPU 時間はこの不確実さを含む。

- Qwen の評価入力の実サイズ（grid / token 数）は未記録で、[1] の記す 512 × 512 と一致していたかは確認できない。

- 本研究の scorer は公式実装と細部が異なり、同じ生成文でも正誤が変わりうる（3.4 節）。

- 集計表 main\_table.csv の seed 0 GPU 時間（部分更新・Qwen FT）の空欄は、集計スクリプト summarize\_m6.py が帰属表に載らないコスト記録を無言で除外していたことが原因と特定し、警告を出すよう修正した。ただしコスト台帳と集計表自体が保存先の削除で失われており再生成はできず、4.1 節の平均は個別実験の一次記録で補完した。

- cumulative\_cost.csv については列名と中身の不整合が記録されていたが、実ファイルが失われており検証はできない。現行の集計スクリプト（M6 実行時と同一版）の列定義は一致しており、フィクスチャ実行では列ずれは再現しなかった（列対応の回帰テストを追加した）。当時の累積費用の図は元データの喪失のため再構成できなかったが、本稿の累積コスト比較（4.11.4 節）は新規の推論測定に基づく別物である。

- 元の保存済み予測とコスト台帳の一部は、保存先ボリュームの削除により失われた。凍結条件については 2026-12-02 にColab（A100）で特徴を再生成し、seed 0 の精度が M3 の記録とほぼ一致すること（差 +0.001〜+0.017）を確認したうえで、4.1 節・4.3 節・4.9 節の追加分析に用いた。部分更新についても 2026-12-03 に Colab（L4）で再生成し、seed 0 の精度が M5 の記録と ±0.011 以内で一致することを確認したうえで、4.1 節・4.9 節の追加分析に用いた。Qwen 条件の予測は保存先の削除で失われたが、2026-12-08に M4 と同一条件で再学習し、文字生成と P(Yes) 制御評価を同一モデルで実施した（4.10.3 節）。M4・M6 期の文字ずれ診断は再学習でも再現された。ただし再学習は seed 0 のみであり、M4 の 3 seed との比較は留保する。

- Phase 4 の 3 実験はいずれも seed 0 のみであり、3 seed 平均は未測定である。InfoNCE 版と SigLIP 2 部分更新の有意差の判定はseed 0 の一点比較に基づくため、seed 変動の範囲は今後の課題である。推論コスト測定（4.11 節）も seed 0 のチェックポイントのみであり、精度点の seed 変動は未評価である。

- 推論コストは単一 GPU（L4）・batch size 1・候補カタログ固定（評価 union 2,555 種）の条件で測った。バッチ推論、別 GPU、候補が頻繁に入れ替わる運用では相対順位と損益分岐が変わりうる。電力は GPU の NVML 測定のみで、ホスト側の電力は含まない。net J/query はアイドル電力の起動差のため条件間比較の主指標には使っていない。

- zero-shot は決定的評価の単一ランであり seed 分散を持たない。重なり分析では同一ランを 3 seed 分に再利用した。

- Qwen の追加学習は公式の重み・ログが非公開のため「LoRA の主要設定を [1] に倣った」条件であり、公式結果の再現ではない。学習ペアの生成方式と checkpoint 選択も [1] と異なる（3.3 節）。

- 凍結系の数値は学習済み head の精度であり、[1] の検索Recall\@1 や zero-shot 文献値とは直接比較できない。

= 7. 結論

主比較で最も高い平均精度を示したのは EG2 の部分更新であった。Qwen の 3,000 問の推論は追加学習なしで 633.6 秒、QLoRA 後で621.2 秒だった（RTX 4090、seed 0）。主比較の実験総時間だけからは、新規図面に対する応答速度の順位は判断できない。そこで同一 GPU（L4、batch 1）で推論を別途計測した。EG2 部分更新（InfoNCE）は cache 時約 111 ms・2.27 GB・6.6 J/query で全タスク最高精度（0.790 / 0.784 / 0.952）を出し、Qwen は 354–584 ms を要してもどのタスクでもエンコーダの精度を超えなかった。SigLIP 2 部分更新は約 15 ms で Task 2 0.939 に達し、低レイテンシ側の実運用点を与える。累積コストでは、エンコーダのキャッシュ構築は Task 2 で約 700 クエリで回収できる一方、partial の価値は速度ではなく精度であり、Qwen 追加学習の準備 35,112 秒は時間面では回収できない。VLM の追加学習は Yes/No タスクでは有効でも、学習に使わなかった回答形式のタスクでは、選択能力ではなくラベル対応の形で崩壊しうる。その崩壊は、失敗分類と文字ずれ診断まで行って初めて正しく理解できる。Phase 4 の制御実験は、この崩壊がデコードの問題であることを同一モデル内の対比で直接確認した（4.10.3 節）。精度の数字だけでなく、準備コスト・推論コスト・失敗の内訳まで含めて初めて、適応戦略の選択は根拠を持てる。本稿の記録一式（予測・コスト・分析コード）はリポジトリで公開する予定である。

残る課題は、Phase 4 と推論コスト測定がいずれも seed 0 のみであることの解消（3 seed での再現）、Qwen の複数 seed での再学習、バッチ推論と別 GPU での推論コストの再測、候補 KV を再利用できるプロンプト設計での Qwen キャッシュの再評価である。

= データと帰属

本稿は Blueprint2CAD / BlueCAD-30K（Valverde ら [1]、CC BY 4.0）の公式 item と画像を用いた再測定であり、データセット自体の権利は原著者らに帰属する。モデルは各提供元のライセンスに従って使用した。

= 参考文献

[1] A. Valverde, D. Xie-Li, Z. Wang, M. V. Conde. "Blueprint2CAD: Benchmarking Foundation Models on Engineering Drawing-to-CAD Render Correspondence." arXiv:2611.02433v2, 5 November 2026.（venue は著者らの README によれば WACV 2027 LVR workshop）

[2] E. J. Hu et al. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR 2022. arXiv:2106.09685.

[3] T. Dettmers et al. "QLoRA: Efficient Finetuning of Quantized LLMs." NeurIPS 2023. arXiv:2305.14314.

[4] M. Tschannen et al. "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features." 2025. arXiv:2502.14786.

[5] H. Schechter Vera et al. "EmbeddingGemma 2: Unified and Efficient Multimodal Representations." arXiv:2610.37364, 2026.

[6] S. Bai et al. "Qwen3-VL Technical Report." arXiv:2511.21631, 2025.

= 付録 A: seed 別精度（accuracy\_all）

#table(columns: 6, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*条件*], align(center)[*タスク*], align(center)[*seed 0*], align(center)[*seed 1*], align(center)[*seed 2*], align(center)[*GPU-h (s0/s1/s2)*]),
  table.hline(stroke: 0.4pt),
  [SigLIP 2 凍結], align(center)[Task 1], align(center)[0.725], align(center)[0.728], align(center)[0.728], align(center)[0.165 / 0.449 / 0.449],
  [], align(center)[Task 1-dim], align(center)[0.670], align(center)[0.707], align(center)[0.701], align(center)[（同上）],
  [], align(center)[Task 2], align(center)[0.872], align(center)[0.885], align(center)[0.883], align(center)[（同上）],
  [EG2 凍結], align(center)[Task 1], align(center)[0.740], align(center)[0.731], align(center)[0.739], align(center)[0.506 / 1.429 / 1.429],
  [], align(center)[Task 1-dim], align(center)[0.664], align(center)[0.673], align(center)[0.677], align(center)[（同上）],
  [], align(center)[Task 2], align(center)[0.853], align(center)[0.872], align(center)[0.852], align(center)[（同上）],
  [EG2 部分更新], align(center)[Task 1], align(center)[0.763], align(center)[0.766], align(center)[0.769], align(center)[2.198\* / 1.610 / 1.641],
  [], align(center)[Task 1-dim], align(center)[0.760], align(center)[0.757], align(center)[0.760], align(center)[（同上）],
  [], align(center)[Task 2], align(center)[0.954], align(center)[0.946], align(center)[0.951], align(center)[（同上）],
  [Qwen FT], align(center)[Task 1], align(center)[0.748], align(center)[0.748], align(center)[0.755], align(center)[3.222\* / 5.016 / 4.908],
  [], align(center)[Task 1-dim], align(center)[0.675], align(center)[0.719], align(center)[0.725], align(center)[（同上）],
  [], align(center)[Task 2], align(center)[0.195], align(center)[0.189], align(center)[0.305], align(center)[（同上）],
  [Qwen ZS], align(center)[Task 1], align(center)[0.653], align(center)[—], align(center)[—], align(center)[合計 0.176],
  [], align(center)[Task 1-dim], align(center)[0.632], align(center)[—], align(center)[—], align(center)[（同上）],
  [], align(center)[Task 2], align(center)[0.334], align(center)[—], align(center)[—], align(center)[（同上）],
  table.hline(stroke: 0.8pt),
)

\* seed 0 の GPU-h は部分更新・追加学習の個別実験の一次記録の合計（集計表では空欄）。Qwen FT の Task 2 回答率は 0.781 / 0.780 / 0.858、ZS は 0.96、他は全て 1.0。回答分のみの精度（accuracy\_answered）はTask 2 の Qwen FT で seed 別 0.250 / 0.242 / 0.355、ZS で0.348 である。回答分のみの macro-F1 平均は、SigLIP 2 凍結0.726 / 0.684 / 0.880、EG2 凍結 0.734 / 0.671 / 0.859、部分更新 0.765 / 0.759 / 0.950、Qwen FT 0.743 / 0.692 / 0.276、Qwen ZS 0.647 / 0.630 / 0.297（Task 1 / 1-dim / 2 の順）。

= 付録 B: 失敗分類の全数値

表 4 の分類に、予測文字分布を加えた全数値は`results/m7/qwen_task2_taxonomy.csv` にある。要点: FT の解釈済み予測分布は seed 0 で A 169 / B 157 / C 203 / D 252、seed 1 で A 139 / B 156 / C 224 / D 261、seed 2 でA 243 / B 140 / C 204 / D 271。ZS は A 315 / B 427 /C 97 / D 121。正解分布はほぼ均等である。

= 付録 C: 誤りの重なり（1,000 件中）

#table(columns: 5, stroke: none,
  table.hline(stroke: 0.8pt),
  table.header([*タスク*], align(center)[*seed*], align(center)[*全条件が失敗*], align(center)[*ちょうど1条件だけ失敗*], align(center)[*全条件が正解*]),
  table.hline(stroke: 0.4pt),
  [Task 1], align(center)[0], align(center)[30], align(center)[215], align(center)[381],
  [Task 1], align(center)[1], align(center)[39], align(center)[222], align(center)[395],
  [Task 1], align(center)[2], align(center)[39], align(center)[206], align(center)[404],
  [Task 1-dim], align(center)[0], align(center)[16], align(center)[234], align(center)[266],
  [Task 1-dim], align(center)[1], align(center)[36], align(center)[238], align(center)[320],
  [Task 1-dim], align(center)[2], align(center)[28], align(center)[249], align(center)[314],
  [Task 2], align(center)[0], align(center)[9], align(center)[249], align(center)[86],
  [Task 2], align(center)[1], align(center)[10], align(center)[259], align(center)[82],
  [Task 2], align(center)[2], align(center)[6], align(center)[287], align(center)[115],
  table.hline(stroke: 0.8pt),
)

条件は 5 つ（ZS は seed 0 の参照ランを再利用）。Task 2 で「全条件が正解」が少ないのは Qwen FT の崩壊による。

= 付録 D: 再現性チェックリスト

- モデル revision: SigLIP 2 =75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2、EmbeddingGemma 2 =f9972ac22e696a105c482202646979e33e4b5a1e、Qwen3-VL 8B-Instruct =0c351dd01ed87e9c1b53cbc748cba10e6187ff3b。

- 学習ペア manifest は seed ごとに固定される。repo に含まれるmanifest（seed 0 の学習 20,000 ペア、検証 2,000 ペア、画像一覧）のハッシュは manifests/SHA256SUMS.txt に記録した。seed 1/2 の学習manifest は repo に含まれず、scripts/build\_seed\_manifests.py でデータから再生成する。

- 全 run のコスト記録の完全な台帳は results/costs.jsonl に集約していたが、保存先の削除により台帳は失われた。要約は各段階の結果文書にある（ローカル repo のresults/cost\_log.jsonl は検証用ダミー 1 件のみ）。

- 分析コード: scripts/verify\_m7.py、scripts/analyze\_m7.py、scripts/cost\_reading\_m7.py、scripts/analyze\_review\_followup.py、scripts/analyze\_phase4\_infonce.py、scripts/analyze\_phase4\_siglip2.py、scripts/analyze\_phase4\_qwen.py、scripts/eval\_qwen\_controls.py、scripts/measure\_infer\_cost.py、scripts/measure\_infer\_cost\_qwen.py、scripts/analyze\_infer\_cost.py（単体テスト 114 件、1 件 skip）。

- 本稿の検証: 保存済み予測の全 39 項目の再計算が主比較の報告値と完全一致（詳細はリポジトリの検証結果文書に記録）。推論コスト測定は全 126 ブロックの per-query 行からの再計算が保存済みサマリと一致（詳細はdocs/INFER\_COST\_RESULTS.md とresults/infer\_cost/analysis/verification\_summary.json）。
