# AI 利用記録（課題2・共通ルール「AI は使ってよい。対話の記録を残し、生成したコードはテストで確かめる」）

- 利用した AI ツール: Claude Code（Anthropic のターミナル向けコーディングエージェント）
- セッション日時: 2026-12-17（日本時間）
- 対話の全文: Claude Code のセッションログ（ローカル）に保存されている。本ファイルはその要約と、AI が生成・変更したものの一覧。
- 人間（依頼者）の関与: 課題文と修正版 `codebot/download.sh` を提示し、手順（①環境で実行できるか確認、②実行、③課題に沿った検証）を指示。成果物の最終確認・提出・口頭試問への準備は人間が行う。

## 1. 依頼内容（ユーザーからの入力の要約）

1. ソフトウェア工学特論の課題（課題1: CodeBot 3 モデル比較の発表資料・実験コード・結果の表、課題2: レポート）に対する成果物（スライド・PDF）の作成。
2. 手順として「この環境で CodeBot を実行できるか確認」「実際に実行」「課題に沿った検証」。
3. 課題の条件: 配布モデル 3 つ（事前学習・SFT・GRPO）を同じ条件で評価、評価指標は損失・足し算の正答率・生成コードの構文正しさ、学習データ外（TinyCodes にないコード、1+1〜9+9 の範囲外の足し算）での評価、評価コードのテスト、評価条件の記録、考察。共通ルール: シード固定、設定・コミット・実行環境の記録、班・実行ごとの出力分離、AI 利用記録。

## 2. AI が行った作業の流れ

| # | 作業 | 主な内容・結果 |
|---|---|---|
| 1 | 環境調査 | Windows 11、Python 3.14 には torch 未導入、`uv` と `uv.lock`（torch 2.9.1）を確認。NVIDIA RTX 3080 Ti はあるが PyPI の Windows 版 torch は CPU 版（`torch 2.9.1+cpu`）だった。 |
| 2 | venv 構築の試行錯誤 | プロジェクト内 `.venv` への `uv sync` が Box 同期フォルダのため極端に遅延（393MB 中 20MB に 17 分）。venv を `C:\Users\MR678\venvs\dlfs6` に作り直し、7 秒で完了。 |
| 3 | モデル取得 | `codebot/download.sh` を課題文の修正版に置換（SFT・GRPO の行を有効化）。Windows に wget が無いため、同じ 3 URL を `curl` で並列取得し、SHA256 を記録。 |
| 4 | 動作確認 | 公式 `ch03/02_generate.py` を実行し pretrain モデルで 5 サンプル生成を確認。3 モデルの簡単なスモークテストを実施（`experiments/probes/quick_look.py`）。 |
| 5 | データ調査 | `tiny_codes_sft.json` は 1,092 件。うち 81 件が `i+j=` 形式の足し算（1≤i,j≤9）そのままで、GRPO の学習プロンプトと同一。OOD 候補語彙の学習コーパス出現回数を調査。 |
| 6 | 仮説の文書化 | `experiments/HYPOTHESIS.md` に目的・仮説 H1〜H5・評価設計を本実験前に記述（スモークテスト実施済みである旨も明記）。 |
| 7 | 評価コード実装 | `common.py`（指標・損失・生成・統計）、`build_datasets.py`（評価セット構築＋リーク検査）、`evaluate.py`（本評価）。 |
| 8 | テスト作成・実行 | `experiments/tests/test_eval.py` に 30 テスト。公式 `generate` との一致、公式 `SFTDataset._create_sample` との一致、手計算との損失一致、データ整合性、リーク検査、乱数再現性を検証。30 件すべて OK（`experiments/tests/last_test_output.txt`）。 |
| 9 | 本評価実行 | `experiments/results/group1/main_20261217/` に 3 モデルの損失・生成・OOD 評価を実行し保存。 |
| 10 | 集計・図表 | `summarize_results.py`（表）、`make_figures.py`（図）、`make_xlsx.py`（Excel）、`extract_examples.py`（代表例）。 |
| 11 | 成果物生成 | スライド（PPTX、PDF）、レポート（PDF、HTML）、結果の表（Markdown/CSV/XLSX）を生成。 |

## 3. AI が生成・変更したファイル

- 変更: `codebot/download.sh`（課題文に添付された修正版に置換）
- 取得: `codebot/model_pretrain.pt`, `codebot/model_sft.pt`, `codebot/model_grpo.pt`（Hugging Face `koki0702/zero-llm-data` の配布モデル）
- 追加（実験コード）: `experiments/src/common.py`, `build_datasets.py`, `evaluate.py`, `summarize_results.py`, `make_figures.py`, `make_xlsx.py`, `extract_examples.py`, `extra_analysis.py`, `slidekit.py`, `build_slides.py`, `build_report.py`, `report.css`（最終一覧は `experiments/README.md`）
- 追加（テスト）: `experiments/tests/test_eval.py`
- 追加（データ・結果）: `experiments/data/*`, `experiments/results/group1/main_20261217/*`
- 追加（文書・成果物）: `experiments/HYPOTHESIS.md`, `experiments/AI_LOG.md`, `experiments/README.md`, `experiments/report/*`
- 調査用スクリプト（参考・評価には未使用）: `experiments/probes/*`

## 4. 生成したコードをテストで確かめた内容

`python -m unittest discover -s experiments/tests -v` を実行し、30 件すべて成功（結果は `experiments/tests/last_test_output.txt`）。

- 正答判定: 最後の整数を取る規則（GRPO の報酬関数と同じ）、厳密一致、空応答・整数なしの扱い
- コード抽出・構文判定: コードフェンスあり/なし、不正な構文、空応答、関数外 `return` の拒否（`compile` 使用）
- データセット: 81 問の完全性、OOD 33 問との重複なし、SFT 内データとの一致、マニフェスト SHA256 の一致
- リーク検査: 学習外コード 12 件の識別子・指示文が TinyCodes と SFT に 0 件、8-gram の重複 0 件
- 損失実装: 公式 `ch03/03_sft.py` の `SFTDataset._create_sample` と一致、単体計算と手計算の一致、右パディング不変性、TinyCodes 窓損失の手計算一致
- 生成実装: 公式 `codebot/utils.py` の `generate` と同じ出力（貪欲法・同一シードのサンプリング）、固定シードでの再現性、終了理由の記録
- 統計: Wilson 信頼区間の参照値、平均・不偏 SD、bootstrap CI

## 5. AI の誤りと修正

- 最初に作った `.venv` が Box 同期フォルダ内で展開に極端に時間がかかった → プロジェクト外のローカルに venv を作成して解決。`.venv` は削除済み。
- `uv sync` が `uv.lock` の書式を書き換えた → 実験条件に無関係な差分なので `git checkout -- uv.lock` で元に戻した（依存バージョンは元の lock のまま）。
- 構文判定を最初 `ast.parse` としていたが、関数外 `return` を構文エラーにしなかった → `compile(..., "exec")` に変更（テストで確認）。
- テスト側の誤りの修正: 公式 `SFTDataset` の 256 パディングを考慮していなかった点、テスト用名前空間の import 不足、バッチ計算と単体計算の浮動小数点誤差の許容範囲。
- `HYPOTHESIS.md` の誤字（「モデル иデータ」）を修正。
- 文書生成スクリプトの初回実行時の不具合を修正: `build_slides.py` の `json` import 漏れ・書式指定エラー・変数未定義、`build_report.py` の表関数の引数取り違え、スライド 1 のタイトル折り返し、スライド 4・16 の表はみ出し、レポート表の列幅不足（列が 1 文字ずつ改行される崩れ）を検出して修正（PDF を画像化して目視確認）。
- 評価結果を確認した結果、事前の仮説（H2 の「SFT ≒ 100%」、H4 の「pretrain ≈ 0%」など）と食い違う点が見つかった。仮説文書（`HYPOTHESIS.md`）は書き換えず、レポート・スライドで「部分支持／不支持」として正直に報告するよう記述を修正した。

## 6. 注意・人間が確認すべき点

- 仮説は環境確認用の数例のスモークテスト後に記述した（仮説ファイルに明記）。
- 配布モデルは TinyCodes 全体・SFT 全件で学習済みであり、厳密な未見テストセットは公開データには存在しない。本実験はそれを「学習分布上」と明記し、外部に作った OOD セットで補っている。
- コードの「意味的な正しさ（実行テスト）」は評価していない。構文の正しさのみが課題の必須指標。
- OOD コードは 12 件＋6 件、OOD 足し算は 33 件と小規模であり、数 % の差の解釈には信頼区間の重なりを考慮する必要がある。
- GitHub への push は行っていない（ローカルの変更のみ）。リポジトリ URL を成果物に載せる場合は、実験コードをコミット・push してから最終確認すること。
- 班名・発表者名は仮の表記（group1 / 発表者）にしている。提出前に正式名称へ変更すること。

---

# 追加記録（2026-12-22）：課題2「GRPO の汎化の検証」＋プレゼン redesign ＋用語解説

## 7. 追加の依頼内容（ユーザー入力の要約）

- プレゼンテーションデザインの原則（1スライド1メッセージ、本文28pt基本・18pt未満禁止、箇条書き最大3項目、文章より図解、レイアウトの変化、色3〜4色、生成後の全ページ品質検査）に従って、課題1・課題2の内容に基づくスライドと提出物を作成する。
- 課題2は「GRPO の汎化の検証」：足し算を学習用と評価用に分割（理由も記述）し、評価用を除いて SFT・GRPO を 1 回ずつやり直し、SFT 直後と GRPO 後の正答率を比較。考察では学習に使っていない問題に対する GRPO の効果を述べる。加点として報酬関数・グループサイズ・生成温度から 1 要因を複数シードで比較し、報酬が上がっても応答が期待と異なる例（specification gaming）と原因を考察する。
- 別資料（個人用）として用語解説をまとめ、今回の課題が何をしていてどんな結果が得られたかを解説する。結果は既存のもので構わないとの指示。
- 当初の課題2（レポート）の内容は、新しい課題2の指定に合わせて更新した。

## 8. 追加で AI が行った作業

| # | 作業 | 内容・結果 |
|---|---|---|
| 1 | 追加課題の設計 | 足し算 81 問を和で層化し学習 66 問・評価 15 問に固定分割（`experiments/experiment2/src/make_split.py`、シード 20261217）。評価 15 問は SFT データ 1,092 件から除去（1,077 件で SFT）。仮説 H1〜H4 を学習前に `experiments/experiment2/HYPOTHESIS.md` に記述（2026-12-22 00:50）。 |
| 2 | GPU 環境構築 | 別 venv `%USERPROFILE%\venvs\dlfs6_cuda` に `torch==2.9.1+cu128` を導入し、RTX 3080 Ti で学習可能にした。CPU 版 venv は課題1・テスト・集計用に残した。 |
| 3 | 学習・評価コード | 公式 ch03/03_sft.py・09_grpo.py 準拠の `train_gen.py`（等長プロンプトのバッチ生成、報酬関数 official / strict / format_only、学習ログ・評価履歴・チェックポイント保存）、`evaluate_split.py`、テスト16件（`experiments/experiment2/tests/test_train_utils.py`）、実行ドライバ `runner.py`、集計 `summarize_exp2.py` を実装。 |
| 4 | 試走と本番 | 20 iters の試走で 11.1 秒（500 iters 約 4.6 分見込み）。本番は SFT×3学習シード（各約 29 秒）＋ GRPO official×3学習シード（各約 5.6 分）。拡張は strict / format_only を共通の 2 学習シード（20261217, 20261218）で実行し、official も同じ 2 シードで比較（時間短縮のため。2 本並列実行）。結果は `experiments/experiment2/results/` に実行ごとに保存。 |
| 5 | プレゼン redesign | 新デザインキット `experiments/src/designkit.py` と `build_slides_design.py` で、全文字 18pt 以上・1 スライド 1 メッセージ・図解中心・レイアウト変化の 24 枚のスライド（`experiments/report/slides_design.pptx / .pdf`）を新規作成。プレゼン用の大きな文字の図を `make_slide_figures.py` / `make_slide_figures_exp2.py` で生成（`experiments/design_assets/`）。 |
| 6 | 品質検査 | `experiments/src/check_slide_rules.py` で全スライドのフォントサイズ（18pt 未満なし）・文字数・箇条書き数を自動点検し、PDF を画像化して全ページを目視確認。重なり・折り返し・はみ出しを複数回修正（表紙 URL、スライド2・3・6・7・15・16・17・21・付録）。 |
| 7 | 文書 | 課題2 レポート `report_experiment2.html / .pdf`（`experiments/experiment2/src/build_report_exp2.py`）、用語解説（個人用）`glossary_personal.html / .pdf`（`experiments/src/build_glossary.py`）、結果の表（`tables_exp2.md` ほか）を生成。 |
| 8 | 提出物の整理 | `submission/` に課題1発表資料、課題1結果の表、課題2レポート、用語解説、README（GitHub URL・再現・注意）を配置。 |

## 9. 追加で生成・変更したファイル

- 課題2: `experiments/experiment2/` 以下（`HYPOTHESIS.md`, `src/make_split.py`, `train_gen.py`, `evaluate_split.py`, `summarize_exp2.py`, `runner.py`, `build_report_exp2.py`, `tests/test_train_utils.py`, `data/split.json`, `results/...`, `runner_main.log`, `runner_extension.log`）
- プレゼン: `experiments/src/designkit.py`, `build_slides_design.py`, `make_slide_figures.py`, `make_slide_figures_exp2.py`, `check_slide_rules.py`, `build_glossary.py`、`experiments/design_assets/*`
- 成果物: `experiments/report/slides_design.pptx`, `slides_design.pdf`, `report_experiment2.html`, `report_experiment2.pdf`, `glossary_personal.html`, `glossary_personal.pdf`, `submission/*`
- 既存の `experiments/report/report.pdf`（旧課題2レポート）は2026-12-17時点の記録として残す（新しい課題2は `report_experiment2.pdf`）。

## 10. 追加のテスト・検証

- 課題2の単体テスト 16 件すべて成功（`experiments/experiment2/tests/last_test_output.txt`）：分割の完全性・層化・評価除外、SFTDataset 一致、プロンプト長22、報酬3水準の定義、バッチ生成の貪欲法が公式 generate と一致、group 重複・固定 generator 再現性・終了理由、get_batch のマスク、grpo_loss の手計算一致・advantage 0 で損失 0。
- 課題1のテスト 30 件と合わせて 46 件すべて成功。
- 学習・評価の記録: 各実行の `config.json`, `env.json`, `train_log.jsonl`, `eval_history.jsonl`, `summary.json`, `eval_*.json`, `eval_generations.jsonl`, チェックポイント SHA256 を保存。生成の打ち切り上限 64 トークン到達は、全学習ロールアウト系列のうち 2 件（メインの seed20261218 で 1 件、拡張 strict の seed20261218 で 1 件）のみ。当初「0 件」と記録していたが、集計後に確認して修正した。
- スライド品質検査: `check_slide_rules.py` で 18pt 未満 0 件・箇条書き過多 0 件を確認、全 24 ページ（完成版）を目視確認。

## 11. 追加の誤りと修正

- バッチ生成で、終了した系列を除いた後の `ids` を「元の行番号」で索引してしまい CUDA の device-side assert が発生 → 現在のバッチ内位置で索引するよう修正し、テストを追加。
- テスト呼び出しの引数（max_context_len の位置）間違い → 修正。
- 学習スクリプトの最終評価が二重記録される不具合 → 修正（本番前に修正）。
- プレゼン初版で、URL・メタ情報の折り返し、スライド2のラベル折り返し、スライド3のボックス内改行、スライド6の見出し重なり、スライド7の右列と注釈の重なり、スライド15の数値折り返し、スライド17の「81問」折り返し、付録のURL重なり等を検出 → 修正し全ページ再確認。
- スライド16の箇条書きが 3 列×3 行で計 9 項目になりルール（最大3項目）に反していた → 箇条書きをやめ、各モデルの主張＋補足の 2 行構成に修正。
- 拡張（報酬関数）は当初 3 シードの予定だったが、実行時間短縮のため共通 2 学習シードに変更。HYPOTHESIS.md は実験前記述のため書き換えず、レポートに「HYPOTHESIS の例は 3 シード、実行は 2 シード」と明記。

## 12. 追加の注意（人間が確認すべき点）

- 新しい課題2はもともとの課題2（レポート）の指定から内容が変わっているため、提出物は `report_experiment2.pdf` を使うこと（旧 `report.pdf` は課題1の詳細版として残している）。
- 課題1スライドは旧 `slides.pdf`（19枚）ではなく、新しいデザイン原則に沿った `slides_design.pdf`（24枚）を提出用に使うこと。
- 氏名・班名は仮表記。GitHub への commit・push は未実施（URL を有効にするには必要）。
- 拡張は 2 学習シード、評価 15 問は小規模であり、数値の解釈には注意が必要（レポート 5.5 に記載）。
- 用語解説は個人用の理解メモであり、提出物ではなく口頭試問の準備用。

---

# 追加記録（2026-12-22 改訂）：課題1スライドの書式・構成・発表者ノート

## 13. 追加の依頼内容（ユーザー入力の要約）

課題1のスライドについて、次の 6 点を指定された。
1. 句読点は「，」「．」で固定する。
2. フォントは Noto Sans JP とする。
3. 貪欲法についての説明の図解スライドを初めに 1 枚追加する（今回の課題への取り組みを理解するため）。
4. 背景は白で固定する。
5. スライドマスターでレイアウト管理を行い、一括で編集できるようにする。
6. 発表者ノートに、実際に口頭で説明するための文章を記述する。発表者自身が用語を理解できるよう、新規語句はノートの下にまとめて一行解説を付ける。

## 14. AI が行った作業

| # | 作業 | 内容・結果 |
|---|---|---|
| 1 | スライドマスター／レイアウト管理 | `experiments/src/designkit.py` を書き換え、テーマ（フォント・配色 4 色）、スライドマスター（白背景 `FFFFFF`・上部アクセントバー・フッタ・スライド番号フィールド）、カスタムレイアウト 6 種（表紙／見出し＋本文／章扉・結論／2カラム／3カラム比較／見出し＋図解）を定義。各スライドはレイアウトのプレースホルダ（キッカー idx20・見出し idx0・本文 idx1 等）を使い、個別 run にフォント名やサイズを直接指定しない箇所はレイアウト既定（18〜44pt）を継承する。 |
| 2 | 句読点の固定 | `designkit.clean_text()` で「、」→「，」、「。」→「．」に自動正規化（スライド本文・表・発表者ノート）。最終 PPTX と PDF で「、」「。」が 0 件であることを確認（数字の桁区切り `1,092` などの ASCII カンマは句読点ではないため対象外）。 |
| 3 | 背景の白固定 | マスターの背景を白（`FFFFFF`）に固定し、スライド個別の背景上書きがないことを検査。旧版のダーク背景スライド（結論・学習外結果・まとめ）も白背景＋濃色文字に変更。 |
| 4 | フォント（Noto Sans JP 静的版） | この Windows のシステムフォント `NotoSansJP-VF.ttf` は可変フォントで既定ウェイトが Thin(100) のため、PowerPoint で太字指定でも細い書体でしか描画されない問題を確認。同 VF から静的版 Regular(400)・Bold(700) を生成し、ユーザーフォント `%LOCALAPPDATA%\Microsoft\Windows\Fonts\NotoSansJPStatic-{Regular,Bold}.ttf` と HKCU の Fonts 登録、`Noto Sans JP Static` ファミリとして登録した。テーマフォントを `Noto Sans JP Static` に設定し、PDF に埋め込まれたフォントが `NotoSansJPStatic-Regular` / `NotoSansJPStatic-Bold`（wght 400/700、可変フォントではない）であることを検証。matplotlib の図も同じ静的版を登録して再生成（`make_slide_figures.py`, `make_slide_figures_exp2.py`）。テスト用に作ったフォント・登録・FontSubstitutes の一時設定は削除済み。 |
| 5 | 貪欲法の図解スライド | 図解スライドの冒頭（スライド 4「課題1の問い」の直後、スライド 5）に「貪欲法とは：毎回いちばん確からしい次の1語を選ぶ」を追加。左に「1+2=」の次に来るトークンの確率棒グラフ（3:0.62 を最大として選択）、右に手順 4 ステップ（確率計算→最大選択（argmax）→末尾に追加して繰り返す→EOS／上限で停止）、下に温度 0（貪欲法）と温度 1.0（サンプリング）の対比を配置。要となる語（貪欲法・argmax・確率分布・温度・サンプリング・EOS・シード）は発表者ノートに一行解説付きで記載。 |
| 6 | 発表者ノート | `experiments/src/speaker_notes_task1.py` を新規作成。全 25 枚について、実際に読み上げる口頭原稿と新規語句の一行解説（合計 86 語）を `■ 用語メモ（新規語句の一行解説）` の下に箇条書きで記載。ビルド時にスライド数 25 とノート数 25 の一致を assert。 |
| 7 | スライド修正・再検査 | 太字化で文字幅が広がったことによる折り返しを、PDF 画像化で全 25 ページ確認して修正：スライド 2 の KPI ラベル、スライド 4 の中列、スライド 5 の貪欲法図解（値と「最大を選択」の重なり、argmax の折り返し、下段の折り返し）、スライド 13 の大きな数値とラベルの重なり、スライド 15 の図の凡例と棒ラベルの重なり（凡例をプロット外上部へ移動）、スライド 16 の右列折り返し、スライド 25 右列の折り返し。 |
| 8 | 自動品質検査の更新 | `experiments/src/check_slide_rules.py` を更新し、プレースホルダの文字サイズをレイアウトの `lstStyle` から継承して実効サイズを判定。テーマフォント・マスター白背景・スライド背景上書き・run へのフォント直接指定・句読点（「、」「。」）・発表者ノート（原稿＋用語メモ）・箇条書き数・文字数を全 25 枚で検査し、問題 0 件を確認（結果は `experiments/report/slide_quality_check.txt`）。 |

## 15. 検証結果（2026-12-22 改訂版）

- スライド枚数: 25 枚（旧 24 枚＋貪欲法の図解 1 枚）。全文字 18pt 以上（最小 18pt、最大 112pt）。実効サイズ未解決 0 件、18pt 未満 0 件。
- テーマフォント: 4 箇所すべて `Noto Sans JP Static`。run へのフォント直接指定 0 件。
- マスター背景: 白（`FFFFFF`）。スライド個別の背景上書き 0 件。フッタとスライド番号フィールドはマスター由来で全ページに表示。
- 使用レイアウト: 表紙 1 枚、章扉・結論 2 枚、見出し＋図解 22 枚。カスタムレイアウト 6 種を定義（未使用の既定レイアウト 5 種は「予備レイアウト1〜5」に改名）。
- 句読点: スライド・表・ノート・PDF テキストに「、」「。」 0 件。
- 発表者ノート: 25 枚すべてに口頭原稿と用語メモ（合計 86 語、1 枚あたり 2〜7 語）。総文字数 9,829 字。
- PDF 埋め込みフォント: `NotoSansJPStatic-Regular`（wght 400）と `NotoSansJPStatic-Bold`（wght 700）。可変フォントではない。
- 画像化による目視確認: 全 25 ページを確認し、重なり・はみ出し・不自然な折り返しを解消。
- 成果物を `submission/task1_slides.pdf` / `submission/task1_slides.pptx` に再コピー。

## 16. 変更したファイル

- `experiments/src/designkit.py`（白背景・マスター／レイアウト・テーマフォント・句読点正規化）
- `experiments/src/build_slides_design.py`（スライド 5 の貪欲法図解追加、各種折り返し修正、発表者ノート適用）
- `experiments/src/speaker_notes_task1.py`（新規：全 25 枚の口頭原稿＋用語メモ）
- `experiments/src/make_slide_figures.py`, `experiments/src/make_slide_figures_exp2.py`（静的 Noto Sans JP の登録、図の凡例位置修正）
- `experiments/src/check_slide_rules.py`（実効サイズ・テーマ・背景・句読点・ノートの検査に拡張）
- `experiments/design_assets/sf_fig_*.png`（静的フォントで再生成）
- `experiments/report/slides_design.pptx`, `slides_design.pdf`, `slide_quality_check.txt`
- `submission/task1_slides.pptx`, `submission/task1_slides.pdf`, `submission/README.md`
- `experiments/README.md`, `experiments/AI_LOG.md`（本記録）

## 17. 注意（環境への変更点）

- PowerPoint で Noto Sans JP を正しい太さで表示するため、ユーザー領域に静的フォント `Noto Sans JP Static`（Regular/Bold）を登録した（管理者権限不要のユーザーフォント）。システムフォント `C:\Windows\Fonts\NotoSansJP-VF.ttf` は変更していない。
- 登録内容: `%LOCALAPPDATA%\Microsoft\Windows\Fonts\NotoSansJPStatic-*.ttf` と `HKCU\Software\Microsoft\Windows NT\CurrentVersion\Fonts` の 2 エントリ。一時的に作成したテスト用フォント・重複登録・`FontSubstitutes` は削除済み。
- この PPTX を別の PC で開いて編集する場合は、同じ `Noto Sans JP Static`（または Noto Sans JP の静的版 Regular/Bold）が必要。PDF はフォントを埋め込んでいるためそのまま閲覧可能。
- スライド内の班名・発表者名は仮表記、GitHub への commit・push は未実施のまま。

---

# 追加記録（2026-12-22 再改訂）：課題1スライドから課題2を除外＋評価セット件数の説明追加

## 18. 追加の依頼内容（ユーザー入力の要約）

- 課題2の内容は課題1のスライドから除外する。
- 評価セットの件数の話（なぜこの件数・問題数なのか）について，スライドに説明を追加する。

## 19. AI が行った作業

| # | 作業 | 内容・結果 |
|---|---|---|
| 1 | 課題2スライドの削除 | 課題2の設計（66/15 分割）・仮説・結果・学習曲線・拡張（報酬関数）の 5 枚を削除。表紙タイトルを「CodeBot 3モデルの同一条件評価」に変更し，フッタを「CodeBot 3モデル同一条件評価 ｜ 課題1」に変更。結論スライドの KPI 2 を課題2（1.3→2.7）から課題1の TinyCodes NLL（0.45→1.61，約3.6倍）に差し替え。最終まとめ・限界と今後・付録も課題1のみの内容に書き換え（テスト 30 件，CPU 環境，課題1提出物のみ）。 |
| 2 | 評価セット件数の説明スライド追加 | 評価セットの概要（スライド 7）の直後に 2 枚追加（スライド 8・9）。①「件数の決め方①：学習内はデータから一意に決まる」＝81問（9×9 全数），14件（`output` 全件），10,458窓（TinyCodes 全窓）・1,092件（SFT 全件），60件（515件から固定シード抽出，11.6%，全件生成の8.6倍を回避）。②「件数の決め方②：学習外は軸ごとに割り当てる」＝足し算33問の内訳（0を含む5問・10を含む18問・2桁混合10問）と理由，関数課題12件（多様な12種を個別確認），未知語 output 6件（テンプレート固定・語だけ差し替え），および「統計的検出力ではなく設計割当・小規模 OOD の限界は考察に明記」の注記。 |
| 3 | 発表者ノート更新 | `speaker_notes_task1.py` を 22 枚に合わせて更新（課題2の 5 エントリを削除，件数の決め方①・②の口頭原稿と用語メモを追加，表紙・結論・評価セット・まとめ・限界と今後・付録の原稿を課題1のみに変更）。合計 22 枚・77 語の用語メモ。ビルド時にスライド数 22 とノート数 22 の一致を assert。 |
| 4 | 品質検査・目視確認 | `check_slide_rules.py` を再実行し問題 0 件（実効 18pt 未満 0，テーマフォント `Noto Sans JP Static`，背景白，句読点「、」「。」 0，全 22 枚にノート・用語メモあり）。PPTX のスライド本文・表・ノートを検索し，課題2関連キーワード（課題2・汎化検証・評価15・学習66・format_only・RTX・46件）が 0 件であることを確認。PDF を全 22 ページ画像化し，新規 2 枚と修正ページ（表紙・結論・まとめ・限界・付録）の折り返し・重なりがないことを確認。 |
| 5 | 提出物更新 | `experiments/report/slides_design.pptx / .pdf` を再生成し，`submission/task1_slides.pdf / .pptx` にコピー。`submission/README.md`・`experiments/README.md` を 22 枚・課題1のみの記述に更新。課題2のレポート・結果表・用語解説は別提出物としてそのまま残している。 |

## 20. 確認結果（2026-12-22 再改訂版）

- スライド枚数: 22 枚（課題1のみ。旧 25 枚から課題2の 5 枚を削除し，件数の決め方 2 枚を追加）。
- 全文字 18pt 以上（最小 18pt，最大 112pt）．実効サイズ未解決 0 件・18pt 未満 0 件。
- 課題2関連キーワードのスライド本文・表・ノート内ヒット: 0 件。
- 発表者ノート: 22 枚すべてに口頭原稿と用語メモ（合計 77 語）。総文字数 8,940 字。
- PDF 埋め込みフォント: `NotoSansJPStatic-Regular` / `NotoSansJPStatic-Bold`。PDF 22 ページ。
- 句読点「、」「。」: 0 件。テーマフォント・白背景・スライドマスター管理は維持。

## 21. 変更したファイル

- `experiments/src/build_slides_design.py`（課題2ブロック削除，表紙・結論・まとめ・限界・付録を課題1のみに変更，件数の決め方スライド 2 枚追加，ノート数 assert 22）
- `experiments/src/speaker_notes_task1.py`（22 枚対応，件数の決め方エントリ追加，課題2エントリ削除）
- `experiments/src/designkit.py`（マスターのフッタ文字列を「CodeBot 3モデル同一条件評価 ｜ 課題1」に変更）
- `experiments/report/slides_design.pptx`, `slides_design.pdf`, `slide_quality_check.txt`
- `submission/task1_slides.pptx`, `submission/task1_slides.pdf`, `submission/README.md`
- `experiments/README.md`, `experiments/AI_LOG.md`（本記録）

---

# 追加記録（2026-12-22 改訂）：md ファイル参照の廃止と仮説・情報のスライド内説明

## 22. 追加の依頼内容

- スライド内で md ファイルを補足資料として示さず，md に記述した仮説の情報やほかの情報もスライド内で説明できるようにする。

## 23. AI が行った作業

| # | 作業 | 内容・結果 |
|---|---|---|
| 1 | 仮説スライドの拡充 | 旧スライド 6（H1〜H3 の要約 1 枚）を 2 枚に分割し，HYPOTHESIS.md に記述していた H1〜H5 の予測をスライド内に掲載。①「仮説①：損失と足し算の予測（実験前）」＝H1 損失（コード損失は悪化・応答損失は学習内で改善・範囲外は高い），H2 81問（貪欲法でほぼ100%・温度1.0で低下しシードでばらつく），H3 範囲外（33問は大きく低下・整数形式は保ちやすいが値は合わない），H3c（81問の高正答率は学習内記憶の証拠にすぎない）。②「仮説②：コード構文とばらつきの予測」＝H4 構文（pretrain はほぼ0%・学習内は高く学習外は低下），H4 忘却（GRPO は SFT と同程度かやや低下），H5 ばらつき（貪欲法は決定的・温度1.0はシード間で数%〜十数%変動），H5（損失は SD・95%信頼区間も併記）。 |
| 2 | md 参照の除去 | スライド本文から `experiments/HYPOTHESIS.md`・`experiments/README.md`・`run.log`・`AI_LOG.md` の参照を削除し，代わりに実際の情報を掲載：再現性スライド下段を「OS: Windows 11 ／ Python 3.12.3 ／ torch 2.9.1+cpu ／ git c9b6e2e」，付録を「設定・環境・SHA256・全生成を保存」「Windows 11・CPU 推論 約14分」「Python 3.12.3・torch 2.9.1+cpu」「AI 利用： Claude Code（実装・テスト等）」「生成コードはテスト30件で確認済み」に変更。結論スライド下段の result_tables.xlsx 参照も「損失は TinyCodes の 256 トークン窓で評価」という説明に変更。 |
| 3 | 発表者ノート更新 | 仮説 2 枚分の口頭原稿（H1〜H5 の詳細な予測）と用語メモを追加し，HYPOTHESIS.md・AI_LOG.md への言及を削除。全 23 枚・81 語の用語メモ。 |
| 4 | 検証 | `check_slide_rules.py` 問題 0 件（18pt 未満 0，句読点「、」「。」 0，全 23 枚にノート）。PPTX のスライド本文・表・ノートと PDF テキストを検索し，`.md`・HYPOTHESIS・README・AI_LOG・tables_exp2 の参照が 0 件であることを確認。PDF 全 23 ページを画像化し，新規仮説 2 枚と修正ページ（再現性・付録）を目視確認。 |

## 24. 確認結果（2026-12-22 改訂版）

- スライド枚数: 23 枚（課題1のみ）。全文字 18pt 以上（最小 18pt，最大 112pt）。
- md ファイル等への参照（スライド本文・表・ノート・PDF テキスト）: 0 件。
- 発表者ノート: 23 枚すべてに口頭原稿と用語メモ（合計 81 語）。総文字数 9,895 字。
- 課題2関連キーワード: 0 件。句読点「、」「。」: 0 件。テーマフォント・白背景・スライドマスター管理は維持。

## 25. 変更したファイル

- `experiments/src/build_slides_design.py`（仮説 2 枚化，md 参照削除，再現性・付録の記載を実データに変更，assert 23）
- `experiments/src/speaker_notes_task1.py`（23 枚対応，仮説 2 枚の原稿・用語追加，md 参照削除）
- `experiments/report/slides_design.pptx`, `slides_design.pdf`, `slide_quality_check.txt`
- `submission/task1_slides.pptx`, `submission/task1_slides.pdf`, `submission/README.md`
- `experiments/README.md`, `experiments/AI_LOG.md`（本記録）

---

# 追加記録（2026-12-22 改訂）：課題2レポートの論文調化・指定フォーマット対応

## 26. 追加の依頼内容

- 実行ログ・作成コード・出力ファイルを確認した上で，課題2「GRPO の汎化の検証」の実験条件・設定，結果（表形式の比較），定性的分析と考察（未学習問題への効果，specification gaming の実ログ例と原因）を指定フォーマットに従って網羅的に報告する。
- 課題2レポートは，目的・仮説・実験方法/条件・実験環境・結果でそれぞれ改ページし，初めに見出しを入れ，論文調とする。過剰な比喩表現・形容詞を削除し，事実を記述する。

## 27. AI が行った作業

| # | 作業 | 内容・結果 |
|---|---|---|
| 1 | 既存データ・ログの確認 | `summary_experiment2.json`，各実行の `config.json` / `env.json` / `summary.json` / `train_log.jsonl` / `eval_history.jsonl` / `eval_generations.jsonl`，`split.json`，テスト出力を確認し，条件・件数・時間・指標を再集計した。 |
| 2 | レポート生成スクリプトの書き直し | `experiments/experiment2/src/build_report_exp2.py` を論文調の構成に書き換え，`report_paper.css` を新規作成。表紙の後に「1. 目的」「2. 仮説」「3. 実験方法・条件」「4. 実験環境」「5. 結果」「6. 考察」「7. 各自の担当」「8. AI の利用記録」「付録」を置き，すべての章を `h1.newpage` で改ページする。本文・キャプションを事実記述中心の文体に統一した。 |
| 3 | 要求フォーマットの反映 | 3 章にデータセット定義・分割方法・分割理由（81 問 → 学習 66 問・評価 15 問，和による層化），ベースモデルと SFT/GRPO のハイパーパラメータ（SFT 500 iters・batch 32・lr 3e-4，GRPO 500 iters・batch 32・group size 8・温度 1.0・lr 7e-6・epsilon 0.2・n_update 2・報酬 3 水準），評価条件（T=0 / T=1.0×5 シード，max_new_tokens=16，乱数シード一覧），試走（20 iters，11.14 秒）と本番時間（SFT 28.5〜28.8 秒，GRPO official 5.61〜7.99 分，strict 12.42〜12.49 分，format_only 7.75〜7.79 分，延べ合計 63.24 分）を記載。 |
| 4 | 結果表・考察 | 5.1 に要求形式の比較表（モデル状態，学習内正答率，未学習正答率，文法正常率＝整数応答率，備考）を作成し，SFT 直後 60.6%/8.9%/100.0，GRPO 完了後 88.4%/17.8%/99.5・100.0，拡張 official/strict/format_only を追加。学習シード別表，詳細指標表，学習曲線表，評価 15 問応答表，拡張比較表，配布モデル参考表も更新。6.2 に format_only の実ログ例（プロンプト `### Instruction:\n1+2=\n\n### Response:\n` と生成テキスト `"4"`，別例 `1+7=` → `"10"`），ログ行の抜粋，応答上位分布，最初/最後 50 反復の報酬と真の正答率（99.96→99.99%，45.7→27.7%），原因分析を記載。 |
| 5 | 検証 | Edge headless で PDF 化（18 ページ）。1〜8 章・付録の見出しが各ページ先頭に来ることを確認。PDF 画像化で全ページを目視し，表キャプションの孤立を修正。`report_experiment2.html` および PDF テキストに `.md`・HYPOTHESIS・README・AI_LOG 参照が 0 件であることを確認。 |

## 28. 確認結果

- 課題2レポート: 18 ページ（論文調）。章見出しのページ先頭：p2「1. 目的」，p3「2. 仮説」，p4「3. 実験方法・条件」，p7「4. 実験環境」，p9「5. 結果」，p13「6. 考察」，p16「7. 各自の担当」，p17「8. AI の利用記録」，p18「付録」。
- md ファイル等への参照（HTML・PDF テキスト）: 0 件。
- 数値は `summary_experiment2.json` と各実行ログから取得。`submission/task2_report.pdf` を更新。

## 29. 変更したファイル

- `experiments/experiment2/src/build_report_exp2.py`（論文調・改ページ・要求フォーマット対応）
- `experiments/experiment2/src/report_paper.css`（新規：論文調スタイル）
- `experiments/report/report_experiment2.html`, `report_experiment2.pdf`（18 ページ）
- `submission/task2_report.pdf`
- `submission/README.md`, `experiments/README.md`, `experiments/AI_LOG.md`（本記録）

---

# 追加記録（2026-12-22 改訂）：課題2レポートの字下げ・句読点・編集可能版

## 30. 追加の依頼内容

- 課題2レポートについて，本文段落の文頭を 1 文字空ける。
- 句読点を「，」「．」に統一する。
- 編集可能な形式（tex もしくは doc など）も出力する。

## 31. AI が行った作業

| # | 作業 | 内容・結果 |
|---|---|---|
| 1 | 文頭 1 文字下げ | `report_paper.css` の本文段落 `p` に `text-indent: 1em` を追加（HTML・PDF に反映）。DOCX では本文段落に `w:ind w:firstLineChars="100"` を設定（26 段落）。表紙・見出し・表・キャプション・箇条書きは対象外。 |
| 2 | 句読点「，」「．」 | `build_report_exp2.py` の最終 HTML 出力で「、」→「，」，「。」→「．」に置換。HTML・PDF・DOCX のテキストで「、」「。」が 0 件であることを確認。 |
| 3 | 編集可能な DOCX 出力 | `python-docx` を dlfs6 venv に追加し，`experiments/experiment2/src/build_report_docx.py` を新規作成。`build_report_exp2.py` から HTML 生成後に呼び出し，見出し（h1 はページ区切り先頭）・段落（字下げ）・表・図・箇条書き・ログのコードブロックを Word 文書 `experiments/report/report_experiment2.docx` に変換する。フッタにページ番号を追加。 |
| 4 | 検証 | DOCX を python-docx で検査（124 段落，22 表，3 図，firstLineChars=100 の段落 26，page_break_before 見出し 9，句読点「、」「。」 0）。Word COM で DOCX→PDF 変換し，Word 上でも章見出しがページ先頭（目的 p2，仮説 p3，実験方法 p4，実験環境 p7，結果 p9，考察 p14 ほか）に来ることを確認。HTML→PDF も 18 ページのまま，章見出し位置と字下げを確認。 |

## 32. 変更・追加したファイル

- `experiments/experiment2/src/report_paper.css`（`p { text-indent: 1em; }`）
- `experiments/experiment2/src/build_report_exp2.py`（句読点正規化，DOCX 生成呼び出し）
- `experiments/experiment2/src/build_report_docx.py`（新規：HTML→DOCX 変換）
- `experiments/report/report_experiment2.html`, `report_experiment2.pdf`, `report_experiment2.docx`
- `submission/task2_report.pdf`, `submission/task2_report.docx`
- `submission/README.md`, `experiments/README.md`, `experiments/AI_LOG.md`（本記録）

---

# 追加記録（2026-12-22）：課題1 解説資料（別ファイル）の作成

## 33. 追加の依頼内容

- 課題1について，別ファイルで再度，課題の流れ，何を行ったのか，どのような結果が得られているのか，各用語すべてを解説する資料を作成する。

## 34. AI が行った作業

| # | 作業 | 内容・結果 |
|---|---|---|
| 1 | 内容の再確認 | `metrics.json`・`extra_metrics.json`・`env.json`・`examples.json`・評価ログ（`generations_*.jsonl`）を確認し，課題1の数値（TinyCodes NLL，応答損失，足し算 81/33，コード構文，完全一致，整数応答率，EOS 率，温度 1.0 の SD，関数 OOD の構文と識別子一致）を再集計した。 |
| 2 | 解説資料の構成 | 新規に `experiments/src/build_task1_guide.py` と `experiments/src/guide.css` を作成。1. 課題1の流れ（要求事項・実施手順 0〜7）／2. 何を行ったか（3 モデル，評価セット 6 種と件数の決め方，共通評価条件，指標定義，30 件のテスト，環境と記録）／3. 得られた結果（主要結果表，損失表，足し算表，コード表，ばらつき，図 5 枚）／4. 結果の読み解き（学習段階，学習内と外，81 問の意味，仮説 H1〜H5 照合，限界）／5. 用語集（モデル・学習／評価・データ／評価セット名・件数設計／統計・再現性／仮説・検証の 5 分類）／6. 口頭試問 Q&A。 |
| 3 | 用語の網羅確認 | 課題1スライドの発表者ノートに出てくる用語 73 語（重複除く）がすべて用語集に含まれることをプログラムで確認（不足 0 件）。用語集は 90 語以上を掲載。 |
| 4 | 形式・検証 | 句読点は「，」「．」に統一（HTML・PDF・DOCX で「、」「。」 0 件）。Edge headless で PDF 化（17 ページ，図 5 枚）。`build_report_docx.html_to_docx` を再利用して編集可能な DOCX も生成（106 段落，21 表，5 図，章見出し 6 章がページ先頭）。PDF 全 17 ページを画像化してレイアウトを確認した。 |

## 35. 追加・変更したファイル

- `experiments/src/build_task1_guide.py`（新規）
- `experiments/src/guide.css`（新規）
- `experiments/report/task1_guide.html`, `task1_guide.pdf`, `task1_guide.docx`，`experiments/report/assets_task1_guide/*`
- `submission/task1_guide.pdf`, `submission/task1_guide.docx`
- `submission/README.md`, `experiments/README.md`, `experiments/AI_LOG.md`（本記録）
