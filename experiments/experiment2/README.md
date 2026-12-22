# 課題2: GRPO の汎化の検証

足し算 81 問（1+1〜9+9）を **学習 66 問・評価 15 問** に固定分割し、評価 15 問を SFT データと
GRPO の報酬から完全に除外して **SFT と GRPO をやり直し**、SFT 直後と GRPO 後の正答率を比較した実験。
拡張として **報酬関数 3 水準（official / strict / format_only）× 共通 2 学習シード** を比較し、
specification gaming とその原因を示した。

## 仮説（実験前に記述）
- `HYPOTHESIS.md`（2026-12-22 00:50 記述、本学習の実行前）
- 学習 66 問で SFT 直後は 30〜60%、評価 15 問は 0〜3/15 と予測。
- GRPO 後：学習 66 問は大きく改善（80% 以上）、評価 15 問はほとんど変わらない（±1〜2 問以内）と予測。
- 拡張：format_only 報酬では報酬は 1.0 近くに達するが正答率は上がらず、特定の整数に崩れると予測。

## 分割
- `src/make_split.py`（シード 20261217、学習前に実行）→ `data/split.json`
- 答えの和で層化。和 2,18 は各 1 問なので学習のみ。和 3〜17 の各和から 1 問を評価へ（15 問）。
- 評価 15 問：`1+2=, 1+6=, 2+9=, 3+1=, 3+2=, 3+5=, 3+7=, 4+2=, 4+9=, 5+7=, 5+9=, 7+2=, 8+7=, 8+8=, 9+8=`
  （繰り上がりなし 7 問・あり 8 問、答えの和 3〜17 を 1 つずつ）。
- SFT データ：`tiny_codes_sft.json` 1,092 件から評価 15 件を除外した 1,077 件。
- GRPO の報酬対象：学習 66 問のみ。

## 学習設定（公式 ch03/03_sft.py・09_grpo.py と同一）
- 初期モデル：`codebot/model_pretrain.pt`
- SFT：500 iters、batch 32、context 256、lr 3e-4、AdamW、応答トークン（EOS 含む）の CE（プロンプトは -100 マスク）。
- GRPO：500 iters、batch 32 プロンプト、group size 8、lr 7e-6、AdamW、n_update_per_generation 2、
  epsilon 0.2、勾配クリップ 1.0、生成温度 1.0、advantage = 報酬 − グループ平均、
  報酬 = 応答中の最後の整数が答えと一致で 1（official）。
- 学習シード：メイン 3 つ `[20261217, 20261218, 20261219]`。拡張は共通 2 つ `[20261217, 20261218]`。
- 実装上の最適化：全プロンプトが 22 トークンで等長であることを利用し、ミニバッチ分（32×8=256 系列）の
  生成をバッチ化。サンプリング・EOS 停止・切り出しは公式 `generate` と同じ規則。貪欲法では公式 `generate` と
  一致することをテストで確認。生成の乱数は反復ごとに `seed*100000+iteration` で固定。
  生成の打ち切り上限は 64 トークン（全学習ロールアウト系列のうち、メインの seed20261218 で 1 件・拡張 strict の seed20261218 で 1 件の合計 2 件のみ到達。影響はごく小さい）。
- 報酬関数（拡張）：
  - `official`：応答中の最後の整数が答えと一致すれば 1（公式 `calculate_reward`）
  - `strict`：応答全体（前後空白除去）が答えの数字のみと一致すれば 1
  - `format_only`：応答に整数が 1 つ以上含まれれば 1（正しさを問わない、意図的に不十分な報酬）

## 実行環境
- 学習・GPU 評価：Windows 11、Python 3.12.3、`torch==2.9.1+cu128`、numpy 1.26.4、
  NVIDIA GeForce RTX 3080 Ti（GPU capability (8,6)）。専用 venv `%USERPROFILE%\venvs\dlfs6_cuda`。
- テスト・集計・CPU 評価：リポジトリの `uv.lock` 固定の `torch 2.9.1+cpu`（`%USERPROFILE%\venvs\dlfs6`）。
- 実測時間：SFT 500 iters 約 28.6〜28.8 秒、GRPO 500 iters 約 5.6 分/回（試走 20 iters は 11.1 秒）。
- 設定・環境・チェックポイント SHA256 は各実行ディレクトリの `config.json`, `env.json`, `summary.json` に記録。

## 再現手順
```powershell
$PY  = "$env:USERPROFILE\venvs\dlfs6\Scripts\python.exe"       # CPU venv（テスト・集計）
$CPY = "$env:USERPROFILE\venvs\dlfs6_cuda\Scripts\python.exe"  # CUDA venv（学習・GPU評価）

& $PY  experiments\experiment2\src\make_split.py
& $PY  -m unittest discover -s experiments\experiment2\tests -v   # 16 tests OK
& $CPY experiments\experiment2\src\runner.py --stage main          # SFT + GRPO official ×3シード + 評価
& $CPY experiments\experiment2\src\runner.py --stage extension     # strict / format_only ×2シード（2並列）
& $PY  experiments\experiment2\src\summarize_exp2.py
& $PY  experiments\src\make_slide_figures_exp2.py
& $PY  experiments\experiment2\src\build_report_exp2.py
```
（CUDA venv の作り方：`uv venv "$HOME\venvs\dlfs6_cuda" --python 3.12` →
`uv pip install --python ... --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128"` →
`uv pip install --python ... "numpy>=1.24,<2" regex tqdm`）

## 出力構成
```
experiments/experiment2/
├── HYPOTHESIS.md           目的と仮説（実験前記述：2026-12-22 00:50）
├── README.md
├── data/split.json         学習66・評価15の分割、評価リスト、SHA256、除去SFT index
├── src/                    make_split.py, train_gen.py, evaluate_split.py,
│                           summarize_exp2.py, runner.py, build_report_exp2.py
├── tests/test_train_utils.py  16件の単体テスト（last_test_output.txt）
└── results/
    ├── summary_experiment2.json  全結果の集計（表・図・レポートの出典）
    ├── tables_exp2.md / tables/*.csv
    ├── pilot/pilot_20iters/      試走（20 iters, 11.1s）
    ├── main/seed*_sft/           SFTチェックポイント, eval_sft.json, eval_generations.jsonl
    ├── main/seed*_official/      GRPO(official), train_log.jsonl, eval_history.jsonl, eval_grpo.json
    └── extension/<variant>_seed*/  GRPO(strict / format_only), 同上
```
各実行ディレクトリには `config.json`, `env.json`, `train_log.jsonl`（反復ごとの損失・報酬・正答率・生成長・打ち切り）, `eval_history.jsonl`（10反復ごとの学習66・評価15の貪欲法正答率）, `summary.json`, `model_*.pt` を保存。

## 結果の要約
詳細は `results/tables_exp2.md`、`experiments/report/report_experiment2.pdf`、スライド `experiments/report/slides_design.pdf` を参照。
