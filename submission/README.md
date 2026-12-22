# 提出物一覧（ソフトウェア工学特論 締切 2026-12-29）

## 課題1: CodeBot のモデル比較（必須）
- 発表資料: `task1_slides.pdf`（23 枚・課題1 のみ・デザイン原則準拠・全文字 18pt 以上） / `task1_slides.pptx`
  - 課題2（GRPO の汎化検証）の内容は課題1スライドから除外。
  - 仮説（H1〜H5）を説明するスライド 2 枚を追加（スライド 6・7）。md ファイルへの参照は行わず，仮説・環境・再現条件などの情報をスライド内に記載。
  - 評価セットの件数の決め方（学習内は全数／学習外は軸ごとの設計割当）を 2 枚追加（スライド 9・10）。
  - 句読点は「，」「．」に固定。背景は白固定。フォントは Noto Sans JP の静的版 Regular/Bold（テーマフォント名 `Noto Sans JP Static`）。
  - スライドマスター／レイアウトで管理（テーマフォント・配色・背景・フッタ・スライド番号・見出し／キッカーはマスター／レイアウト側で一括変更可能）。
  - 図解スライドの冒頭に「貪欲法とは」の図解を 1 枚追加（スライド 5）。
  - 発表者ノートに口頭発表用の原稿と，新規語句の一行解説（用語メモ）を全 23 枚に記載。
- 実験コード（GitHub URL）: https://github.com/Makoto-O-holo/deep-learning-from-scratch-6/tree/main/experiments
  - 実験コード本体: `experiments/src/`, `experiments/tests/`, `experiments/data/`, `experiments/results/group1/main_20261217/`
  - ※ ローカルで作成した `experiments/` は未コミット。URL を有効にするには commit・push が必要。
- 結果の表: `task1_result_tables.xlsx`（シート: about, TinyCodes loss, response loss, addition, OOD category, code syntax, per-seed） / `task1_result_tables.md`

## 課題2: GRPO の汎化の検証
- レポート: `task2_report.pdf`（18 ページ・論文調）／`task2_report.docx`（編集可能な Word 版）
  - 構成: 1. 目的／2. 仮説（実験前記述）／3. 実験方法・条件／4. 実験環境／5. 結果／6. 考察／7. 各自の担当／8. AI の利用記録／付録。1〜5 章はそれぞれ改ページし，章見出しをページ先頭に配置。
  - 書式: 本文段落の先頭は 1 文字下げ（HTML `text-indent: 1em`，DOCX `firstLineChars=100`）。句読点は「，」「．」に統一。
  - 内容: 足し算データセットの定義・分割方法と理由，モデル・SFT・GRPO のハイパーパラメータ，評価条件，乱数シード，試走・計算時間，要求形式の比較表（学習内・未学習・文法正常率），学習シード別・詳細指標・学習曲線・拡張（報酬関数 3 水準），specification gaming の実ログ例（プロンプトと生成テキスト）と原因分析。
- 結果の表: `task2_tables.md`（元: `experiments/experiment2/results/tables_exp2.md`）
- 実験コード: `experiments/experiment2/`（`src/make_split.py`, `train_gen.py`, `evaluate_split.py`, `summarize_exp2.py`, `runner.py`, `tests/test_train_utils.py` ほか）
- 仮説（実験前）: `experiments/experiment2/HYPOTHESIS.md`（2026-12-22 00:50 記述）
- 実行結果: `experiments/experiment2/results/`（main / extension / pilot、各実行ディレクトリに config・env・ログ・評価・チェックポイント）

## 別資料（個人用）
- 課題1 解説資料（流れ・実施内容・結果・全用語）: `task1_guide.pdf`（17 ページ）／`task1_guide.docx`（編集可能な Word 版）
  - 1. 課題1の流れ／2. 何を行ったか（評価セット・件数の決め方・評価条件・指標・テスト・環境）／3. 得られた結果／4. 結果の読み解き（学習段階・学習内と外・81 問の意味・仮説照合・限界）／5. 用語集（課題1に出てくる用語すべて）／6. 口頭試問 Q&A。
  - 課題1のスライド・発表者ノートに出てくる用語 73 語を含む全用語をカテゴリ別に解説。
- 用語解説と課題のやさしい解説（課題1・課題2 旧版）: `glossary_personal.pdf`
  - 今回の課題が何をしていて、どんな結果が得られたかを、用語の定義から説明した個人用メモ。課題1だけを詳しく扱う新版は上記 `task1_guide.pdf`。

## 共通ルールへの対応
- シード固定: グローバル 20261217、評価サンプリング [20261217..20261221]、学習シード（課題2）[20261217, 20261218, 20261219]（拡張は共通 2 シード）。
- 設定・コミット・実行環境の記録: 各実行ディレクトリの `config.json`, `env.json`（git base commit c9b6e2e、SHA256、torch バージョン、GPU 名など）。
- 班ごと・実行ごとの出力分離: `experiments/results/group1/main_20261217/`、`experiments/experiment2/results/<group>/<run_id>/`。
- 実行環境: 課題1 は CPU（torch 2.9.1+cpu、約14分）。課題2 の再学習は GPU（RTX 3080 Ti、torch 2.9.1+cu128）。
- AI 利用: Claude Code。対話記録の要約・生成ファイル・テスト・誤りの修正は `experiments/AI_LOG.md`。
- 生成したコードのテスト: 課題1 30 件（`experiments/tests/test_eval.py`）＋課題2 16 件（`experiments/experiment2/tests/test_train_utils.py`）＝全 46 件成功。
- モデル取得: `codebot/download.sh` を課題文の修正版に置換（SFT・GRPO 行のコメントアウト解除）。

## 提出前の確認事項（人間）
1. 班名・発表者名は仮表記（group1 / 発表者）。正式名称に置き換える。
2. `experiments/` を commit・push し、GitHub URL を有効にする（モデル `.pt` は `.gitignore` 済み）。
3. スライド 23 枚・レポート・用語解説の最終読み合わせ。
4. 課題1の旧版（`experiments/report/slides.pdf`, `report.pdf`）は 2026-12-17 時点の記録。提出には本フォルダの新しい版を使う。
