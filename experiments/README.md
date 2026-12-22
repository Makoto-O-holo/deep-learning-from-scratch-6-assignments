# CodeBot 3モデル同一条件評価（ソフトウェア工学特論 課題1）＋ GRPO の汎化検証（課題2）

配布モデル `model_pretrain` / `model_sft` / `model_grpo` を、同じプロンプト・生成設定・評価データで比較した実験一式（課題1）と、
足し算 81 問を学習 66 問・評価 15 問に分割して SFT・GRPO を再学習した GRPO の汎化検証（課題2）。

## 提出物（`submission/`、2026-12-22 版）

| 提出物 | ファイル |
|---|---|
| 課題1 発表資料（課題1のみ・デザイン原則準拠・全文字18pt以上・23枚・スライドマスター管理・発表者ノート付き） | `submission/task1_slides.pdf` / `task1_slides.pptx`（元: `experiments/report/slides_design.*`） |
| 課題1 結果の表 | `submission/task1_result_tables.xlsx` / `.md`（元: `experiments/report/result_tables.*`） |
| 課題1 実験コード（GitHub URL） | `https://github.com/Makoto-O-holo/deep-learning-from-scratch-6/tree/main/experiments`（要 push） |
| 課題2 レポート（GRPO の汎化の検証） | `submission/task2_report.pdf`（元: `experiments/report/report_experiment2.pdf`） |
| 課題2 結果の表 | `submission/task2_tables.md`（元: `experiments/experiment2/results/tables_exp2.md`） |
| 用語解説（個人用・別資料） | `submission/glossary_personal.pdf`（元: `experiments/report/glossary_personal.pdf`） |

- 課題1の旧スライド（`report/slides.pdf`, 19枚）と旧課題2レポート（`report/report.pdf`, 24ページ）は 2026-12-17 時点の記録として残している。
- 課題1スライドの仕様: 句読点は「，」「．」固定、背景は白固定、テーマフォントは Noto Sans JP の静的版（Regular/Bold）を `Noto Sans JP Static` として登録。
  Windows の可変フォント版 Noto Sans JP（既定ウェイト Thin）は PowerPoint で細く描画されるため、同書体の静的版を使用している。
  スライドマスター／レイアウト（表紙・見出し＋本文・章扉／結論・2カラム・3カラム比較・見出し＋図解）で管理し、
  背景・フッタ・スライド番号・見出し／キッカーはマスター／レイアウト側で一括編集できる。
  全 23 枚の発表者ノートに口頭発表用原稿と新規語句の一行解説（`experiments/src/speaker_notes_task1.py`）を記載。
  課題2（GRPO の汎化検証）の内容は含めず，仮説（H1〜H5）を説明するスライド 2 枚（スライド 6・7）と，
  評価セットの件数の決め方の説明スライド 2 枚（スライド 9・10）を追加している。
  スライド内に md ファイルへの参照は置かず，仮説・環境・再現条件などの情報はスライド内に記載している。
- 課題2の詳細は `experiment2/README.md` と `experiment2/HYPOTHESIS.md` を参照。
- 追加の AI 利用記録は `AI_LOG.md` の「追加記録（2026-12-22）」を参照。


## ディレクトリ構成

```
experiments/
├── HYPOTHESIS.md          目的と仮説（本実験前に記述：2026-12-17 18:40）
├── AI_LOG.md              AI 利用記録（依頼内容・作業・生成物・テスト・誤りと修正）
├── README.md              本ファイル
├── src/
│   ├── common.py          設定・指標・生成・損失・統計の共通実装
│   ├── build_datasets.py  評価データ構築＋リーク検査（決定的）
│   ├── evaluate.py        本評価（3モデル × 損失 × 生成）
│   ├── summarize_results.py  metrics.json → 表（Markdown / CSV）
│   ├── make_figures.py    metrics.json → 図（PNG）
│   ├── extract_examples.py  代表例・失敗例の抽出
│   ├── extra_analysis.py  補助分析（構文正答と指示追従のずれ）→ extra_metrics.json
│   ├── make_xlsx.py       CSV → result_tables.xlsx
│   ├── designkit.py / build_slides_design.py  スライドマスター・レイアウト管理付き PPTX 生成（課題1・23枚）
│   ├── build_report_docx.py（experiment2 側）レポート HTML → 編集可能な DOCX 変換
│   ├── speaker_notes_task1.py  発表者ノート（口頭原稿＋用語メモ）
│   ├── make_slide_figures.py / make_slide_figures_exp2.py  スライド用図の生成
│   ├── check_slide_rules.py   スライド品質検査（実効18pt以上・テーマ・背景・句読点・ノート）
│   ├── build_glossary.py  用語解説（個人用・旧版）生成
│   ├── build_task1_guide.py / guide.css  課題1 解説資料（流れ・結果・全用語集）生成
│   ├── slidekit.py / build_slides.py  旧 PPTX 生成（2026-12-17 時点）
│   └── build_report.py / report.css   HTML レポート生成
├── experiment2/           課題2（GRPO の汎化検証）のコード・仮説・結果
├── tests/test_eval.py     評価コードの単体テスト（30件）
├── data/                  評価セット（JSON）と manifest.json（SHA256・リーク検査）
├── design_assets/         スライド用図（PNG）
├── results/group1/main_20261217/  本実行の全出力（実行ごとに分離）
├── report/                提出用成果物（slides_design.pptx/pdf, report_experiment2.pdf, glossary_personal.pdf, result_tables.xlsx/md ほか）
└── probes/                調査・スモークテスト用スクリプト（評価には未使用）
```

## 評価設計の要点

- **評価セット**（すべて `build_datasets.py` が決定的に生成）
  - 足し算 内: `i+j=`（1≤i,j≤9）81 問 = SFT データの 81 件と一致・GRPO の学習プロンプトと同一
  - 足し算 外: 0 を含む 5 問・10 を含む 18 問・2 桁/混合 10 問 = 33 問
  - コード 内: `output X` 14 件、SFT から固定シード抽出のコード課題 60 件（どちらも SFT に同一指示・応答）
  - コード 外: `output` + 未知語 6 件、未出現の関数名を持つ関数作成課題 12 件（識別子・指示文・8-gram が学習コーパスに 0）
- **共通プロンプト**: `### Instruction:\n{instruction}\n\n### Response:\n`
- **生成**: 貪欲法（温度 0）と 温度 1.0 × 5 シード（20261217〜20261221）。各生成前に `torch.manual_seed(seed)`。
- **最大生成長**: 足し算 16 / コード 128 トークン（プロンプト長＋上限 ≤ 256 を確認）
- **指標**:
  - 損失: TinyCodes 非重複 256 トークン窓すべて（10,458 窓）の平均 NLL、応答トークン（プロンプトは -100 マスク、EOS 含む）の教師強制 NLL
  - 足し算正答率: 応答中の最後の整数が答えと一致（GRPO 報酬と同じ抽出規則）。厳密一致率・整数応答率・EOS 率も記録
  - 構文正答率: フェンスがあれば中身、なければ全文を `compile(..., "exec")` で検査。空応答は不正解として分母に含め、空率を別掲
  - ばらつき: シード毎正答率の平均 ± 不偏 SD（ddof=1）・最小–最大、Wilson 95% CI、項目間 SD、bootstrap 95% CI

## 実行環境・再現手順

- 実行環境: Windows 11, Python 3.12.3（uv）, torch 2.9.1+cpu, numpy 1.26.4, regex 2026.1.15。CPU 推論（約 14 分）。
- 依存はリポジトリ同梱の `uv.lock` に固定。`uv sync` が lock を書き換える場合は元に戻す（バージョンは変えない）。
- venv は Box 同期フォルダ外に作成することを推奨（例: `UV_PROJECT_ENVIRONMENT=$HOME/venvs/dlfs6`）。プロジェクト内 `.venv` は Box 同期のため torch 展開が極端に遅くなった。
- モデル取得: `codebot/download.sh` を課題文の修正版（SFT・GRPO 行のコメントアウトを解除）に置換して実行。wget が無い環境では同一 URL を `curl -sSL -o` で取得。

```powershell
$py = "$env:USERPROFILE\venvs\dlfs6\Scripts\python.exe"
& $py experiments\src\build_datasets.py
& $py -m unittest discover -s experiments\tests -v   # 30 tests OK
& $py experiments\src\evaluate.py --group group1 --run-id main_20261217
& $py experiments\src\summarize_results.py --run-dir experiments\results\group1\main_20261217
& $py experiments\src\make_figures.py --run-dir experiments\results\group1\main_20261217
& $py experiments\src\extract_examples.py --run-dir experiments\results\group1\main_20261217
& $py experiments\src\extra_analysis.py --run-dir experiments\results\group1\main_20261217
& $py experiments\src\make_xlsx.py --run-dir experiments\results\group1\main_20261217
# 発表資料・レポートの生成（python-pptx / openpyxl / PyMuPDF を評価実行後に dlfs6 venv へ追加して実行）
& $py experiments\src\build_slides.py --run-dir experiments\results\group1\main_20261217
& $py experiments\src\build_report.py --run-dir experiments\results\group1\main_20261217
# slides.pptx は PowerPoint で slides.pdf に、report.html は Edge headless で report.pdf に変換

# 2026-12-22 版のスライド・図・検査（課題1・課題2の結果を反映）
& $py experiments\src\make_slide_figures.py
& $py experiments\src\make_slide_figures_exp2.py
& $py experiments\src\build_slides_design.py
& $py experiments\src\check_slide_rules.py --pptx experiments\report\slides_design.pptx
# slides_design.pptx は PowerPoint で slides_design.pdf に変換
```

- 評価コードのテスト結果: `tests/last_test_output.txt`（30 件 OK）
- モデルの SHA256、データの SHA256、git base commit、実行環境は `results/group1/main_20261217/env.json` に記録。

## 成果物（`experiments/report/`）

| ファイル | 内容 |
|---|---|
| `slides_design.pdf` / `slides_design.pptx` | 課題1 最終成果報告スライド（23 枚、2026-12-22 改訂版・課題1 のみ）。スライドマスター／レイアウト管理、白背景、Noto Sans JP 静的版、句読点「，」「．」、貪欲法の図解 1 枚、仮説（H1〜H5）2 枚、評価セットの件数の決め方 2 枚、全 23 枚の発表者ノート（口頭原稿＋用語メモ）付き。md ファイルへの参照なし |
| `report_experiment2.pdf` / `.html` / `.docx` | 課題2「GRPO の汎化の検証」レポート（18 ページ・論文調，Word 版は編集可能な `.docx`）。1. 目的／2. 仮説（実験前記述）／3. 実験方法・条件／4. 実験環境／5. 結果／6. 考察／7. 担当／8. AI の利用記録／付録。1〜5 章は改ページ，章見出しをページ先頭に配置。本文段落は 1 文字下げ，句読点は「，」「．」。要求形式の比較表と specification gaming の実ログ例を含む |
| `glossary_personal.pdf` / `.html` | 用語解説（個人用・旧版）。課題の説明・用語集・結果の読み解き・Q&A |
| `task1_guide.pdf` / `.html` / `.docx` | 課題1 解説資料（個人用・別ファイル，17 ページ）。課題の流れ・何を行ったか・得られた結果・結果の読み解き・全用語集・口頭試問 Q&A。PDF は提出用フォルダにもコピー（`submission/task1_guide.pdf` / `.docx`） |
| `slides.pdf` / `slides.pptx` | 旧版（2026-12-17 時点、19 枚） |
| `report.pdf` / `report.html` | 旧版（2026-12-17 時点、24 ページ） |
| `result_tables.xlsx` | 結果の表（シート: about, TinyCodes loss, response loss, addition, addition OOD cat, code syntax, per-seed） |
| `result_tables.md` | 結果の表（Markdown 版） |

結果の生データ・表・図は `results/group1/main_20261217/`（`metrics.json`, `tables.md`, `tables/*.csv`, `figures/*.png`, 全生成 `generations_*.jsonl`, 項目別損失 `loss_items_*.jsonl`, 窓別損失 `tinycodes_window_losses_*.npy`）。

## 注意

- 班名・発表者名は仮表記（group1 / 発表者）です。正式名称に置き換えてください。
- 実験コードはローカルの未コミット変更です。GitHub URL（`https://github.com/Makoto-O-holo/deep-learning-from-scratch-6/tree/main/experiments`）を有効にするには、`experiments/` をコミット・push してください（モデル `.pt` は `.gitignore` 済み）。
- 公開モデルは TinyCodes 全件・SFT 全件で学習済みです。学習内セットの数値は汎化誤差ではなく学習分布上の成績です。
