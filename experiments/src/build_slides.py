"""成果報告スライド（PPTX）を生成する。ツール用 venv で実行:

    python experiments/src/build_slides.py --run-dir experiments/results/group1/main_20261217

生成物: experiments/report/slides.pptx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from slidekit import (  # noqa: E402
    AMBER, BLUE, Deck, GREEN, LIGHT, MUTED, NAVY, PALE_BLUE, RED, SLATE, TEAL, WHITE,
    Inches, PP_ALIGN, Pt, RGBColor,
)

MODELS = ["pretrain", "sft", "grpo"]
LABELS = {"pretrain": "事前学習", "sft": "SFT", "grpo": "GRPO"}


def pp(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def fn(x, nd=3):
    return f"{x:.{nd}f}"


class D:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.m = C.read_json(run_dir / "metrics.json")
        self.cfg = C.read_json(run_dir / "config.json")
        self.env = C.read_json(run_dir / "env.json")
        self.manifest = C.read_json(C.DATA_DIR / "manifest.json")
        self.examples = C.read_json(run_dir / "examples.json")
        self.extra = C.read_json(run_dir / "extra_metrics.json") if (run_dir / "extra_metrics.json").exists() else {}
        self._rows = {}

    def rows(self, m):
        if m not in self._rows:
            with open(self.run_dir / f"generations_{m}.jsonl", encoding="utf-8") as f:
                self._rows[m] = [json.loads(line) for line in f]
        return self._rows[m]

    def item_stability(self, m, set_name, flag="correct"):
        """温度 1.0 の 5 シードで、全シード正解 / シードにより正誤が変わる / 全シード不正解 の項目数。"""
        per = {}
        for r in self.rows(m):
            if r["set"] == set_name and r["run_type"] != "greedy":
                per.setdefault(r["id"], []).append(bool(r[flag]))
        always = sum(1 for v in per.values() if all(v))
        mixed = sum(1 for v in per.values() if any(v) and not all(v))
        never = sum(1 for v in per.values() if not any(v))
        return {"n": len(per), "always": always, "mixed": mixed, "never": never}

    def tiny(self, m):
        return self.m["models"][m]["tinycodes_loss"]

    def loss(self, m, s):
        return self.m["models"][m]["loss_sets"][s]

    def ag(self, m, s="addition_in81"):
        return self.m["models"][m]["addition"][s]["greedy"]

    def asm(self, m, s="addition_in81"):
        return self.m["models"][m]["addition"][s]["sampled"]

    def cat(self, m, c):
        return self.m["models"][m]["addition"]["addition_ood"]["by_category"][c]

    def cg(self, m, s):
        return self.m["models"][m]["code"][s]["greedy"]

    def csm(self, m, s):
        return self.m["models"][m]["code"][s]["sampled"]


def build(d: D, out_pptx: Path):
    repo = "https://github.com/Makoto-O-holo/deep-learning-from-scratch-6"
    g = {m: d.ag(m) for m in MODELS}
    sm = {m: d.asm(m) for m in MODELS}
    go = {m: d.ag(m, "addition_ood") for m in MODELS}
    smo = {m: d.asm(m, "addition_ood") for m in MODELS}
    deck = Deck(footer_text="CodeBot 3モデル比較（事前学習・SFT・GRPO）｜ソフトウェア工学特論 最終成果報告｜2026-12-17")

    # =====================================================================
    # 1. タイトル
    # =====================================================================
    deck.title_slide(
        "CodeBot 3モデルの同一条件比較\n— 損失・足し算・コード構文",
        [
            "配布モデル model_pretrain / model_sft / model_grpo を同一のプロンプト・生成設定・評価データで比較",
            "学習データ内と学習データ外（TinyCodes にないコード・1+1〜9+9 の範囲外の足し算）に分けて評価",
        ],
        [
            "2026年12月17日｜ソフトウェア工学特論 最終成果報告会",
            "班: group1（仮）｜発表者: 発表者（仮）",
            "教科書『ゼロから作る Deep Learning ❻』公式リポジトリ oreilly-japan/deep-learning-from-scratch-6",
        ],
        repo_url=f"実験コード: {repo}/tree/main/experiments",
        tag="FINAL REPORT",
    )

    # =====================================================================
    # 2. 背景と問い
    # =====================================================================
    s = deck.content_slide("背景と問い：3つの学習段階を「同じ条件」で比べる", kicker="01 BACKGROUND")
    deck.callout(s, "出発点：SFT データ 1,092 件のうち 81 件は i+j= の足し算そのもの",
                 "GRPO も同じ 81 問をプロンプトにして「応答中の最後の整数が正解なら報酬 1」で学習している。"
                 "つまり 1+1〜9+9 の 81 問は、SFT/GRPO にとって学習データ内のテストである。", y=1.45, h=1.15)
    deck.bullets(s, [
        {"text": "配布モデルは同じ 11.1M パラメータの GPT を 事前学習 → SFT → GRPO の順に学習したもの（3章）。", "bold": True},
        {"text": "問い 1｜損失：学習段階はコード・対話・算術・OOD の損失をどう変えるか"},
        {"text": "問い 2｜足し算：81 問（学習内）と範囲外 33 問（学習外）の正答率は何を測っているのか"},
        {"text": "問い 3｜構文：生成コードの構文正しさは、学習データ内と外でどう違うか"},
        {"text": "問い 4｜ばらつき：温度 1.0 のサンプリングで結果はどれだけ揺れるか。貪欲法との差は？"},
        {"text": "評価の観点は「スコアの高さ」ではなく、実験の設計・測定の正しさ・再現性・考察。"},
    ], y=2.85, size=16)

    # =====================================================================
    # 3. モデルと学習データ
    # =====================================================================
    s = deck.content_slide("モデルと学習データ：何を学習したモデルなのか", kicker="02 SETUP")
    rows = [
        ["モデル", "学習データ", "学習設定（ch03）", "評価対象との関係"],
        ["事前学習\npretrain", "TinyCodes\ntiny_codes.bin\n2,677,398 トークン", "20,000 iters\nbatch 32 / ctx 256\nlr 3e-4, AdamW", "TinyCodes 全件が学習分布。\nチャット形式は未学習"],
        ["SFT\nsft", "tiny_codes_sft.json\n1,092 件\n### Instruction / Response 形式", "500 iters\nbatch 32 / ctx 256\nlr 3e-4", "足し算 81 件（i+j=）と正解、output 14 件、コード応答 529 件を含む"],
        ["GRPO\ngrpo", "1..9 の足し算 81 問\nプロンプト i+j=\n（報酬のみ・正解文は与えない）", "500 iters, group 8\nlr 7e-6\n報酬 = 最後の整数が i+j と一致", "81 問そのものが学習プロンプト。\n報酬の範囲は 81 問に閉じる"],
    ]
    deck.table(s, rows, x=0.55, y=1.5, w=12.25, h=3.85,
               col_widths=[1.35, 3.1, 3.0, 4.0], font_size=11.5, header_size=12.5, row_height=0.9)
    deck.callout(s, "重要な非対称性",
                 "事前学習は TinyCodes 全件で学習済み（公開データに真の未見コード分割はない）。SFT は全 1,092 件、GRPO は 81 問を丸ごと学習。"
                 "よって「学習内」の数値は汎化ではなく学習分布上・学習集合上の成績であり、「学習外」は別途作った OOD セットで測る。",
                 y=5.55, h=1.1, fill=RGBColor(0xFE, 0xF3, 0xC7), accent=AMBER)

    # =====================================================================
    # 4. 仮説
    # =====================================================================
    s = deck.content_slide("仮説（実験前に記述）と検証計画", kicker="03 HYPOTHESIS")
    rows = [
        ["#", "仮説（予測）", "確かめ方"],
        ["H1", "損失：TinyCodes NLL は pretrain < SFT ≒ GRPO（追加学習で忘却）。対話形式・81問応答損失は SFT ≒ GRPO << pretrain。OOD は全モデルで高い",
         "貪欲法・教師強制損失\n窓/項目ごとの SD・95% CI"],
        ["H2", "足し算 81 問：貪欲法で SFT ≒ GRPO ≈ 100%、pretrain = 0%。温度 1.0 では下がりシード間ばらつき。GRPO は SFT 以上か同等",
         "81 問の正答率\n貪欲 + T=1.0 × 5 シード"],
        ["H3", "範囲外 33 問：全モデルで大幅に低下。81 問の高正答率は足し算能力ではなく学習内記憶を示す",
         "カテゴリ別正答率\n応答損失・生成例"],
        ["H4", "構文：pretrain ≈ 0%（チャット形式未学習）。SFT/GRPO は学習内で高く OOD で低下。GRPO は SFT よりやや低下しうる",
         "compile 成功で判定\n学習内 / 外 × 4 セット"],
        ["H5", "ばらつき：貪欲法は決定的。温度 1.0 でシード間変動。コード生成の方が足し算よりばらつきやすい",
         "5 シードの平均±不偏SD\nシード別散布図"],
    ]
    deck.table(s, rows, x=0.55, y=1.42, w=12.25, h=5.0, col_widths=[0.55, 7.6, 3.0],
               font_size=10.2, header_size=11, row_height=0.72)
    deck.note(s, "詳細は experiments/HYPOTHESIS.md（2026-12-17 18:40 記述）。環境確認のための数例のスモークテスト後に確定したことを同ファイルに明記。",
              y=6.6)

    # =====================================================================
    # 5. 実験設計
    # =====================================================================
    s = deck.content_slide("実験設計：評価セット・プロンプト・指標", kicker="04 DESIGN")
    rows = [
        ["種類", "評価セット", "件数", "学習との関係"],
        ["足し算 内", "i+j= (1≤i,j≤9)", "81", "SFT 全 81 件と一致・GRPO 学習プロンプト"],
        ["足し算 外", "0 を含む / 10 を含む / 2 桁・混合", "33\n(5/18/10)", "SFT の i+j= に存在しない"],
        ["コード 内", "output X テンプレート", "14", "SFT に同一指示・応答あり"],
        ["コード 内", "SFT から固定シード抽出", "60", "SFT に同一指示・応答あり（プール 515 件）"],
        ["コード 外", "output + 未知語 (jazz 等)", "6", "語が TinyCodes/SFT に 0 回"],
        ["コード 外", "関数作成課題 (kebab_to_snake 等)", "12", "識別子・指示文・8-gram が学習コーパスに 0"],
    ]
    deck.table(s, rows, x=0.5, y=1.45, w=6.6, h=4.8, col_widths=[1.05, 2.35, 0.8, 2.4],
               font_size=10, header_size=10.5, row_height=0.68)
    box_lines = [
        {"text": "3 モデル共通の生成・評価条件", "size": 14, "bold": True, "color": BLUE},
        {"text": "プロンプト: ### Instruction:\\n{instruction}\\n\\n### Response:\\n", "size": 10.5},
        {"text": "生成: 貪欲法 (T=0) と 温度 1.0 サンプリング × 5 シード (20261217〜20261221)。各生成前に torch.manual_seed", "size": 10.5},
        {"text": "長さ上限: 足し算 16 / コード 128 トークン（プロンプト長＋上限 ≤ 256 を全件で確認）", "size": 10.5},
        {"text": "損失: ① TinyCodes の非重複 256 トークン窓すべて（10,458 窓）② 応答トークンの教師強制 NLL（プロンプトは -100 マスク、EOS 含む）", "size": 10.5},
        {"text": "正答率: 応答中の最後の整数（正規表現 -?\\d+）が答えと一致（GRPO の報酬関数と同じ規則）。分母は全プロンプト", "size": 10.5},
        {"text": "構文正答率: 応答のコード（``` フェンスがあれば中身、なければ全文）を compile(..., \"exec\") に通して成功した割合。空応答は不正解として分母に含む", "size": 10.5},
        {"text": "ばらつき: シードごとの正答率の平均 ± 不偏 SD（ddof=1）と最小–最大。貪欲法は Wilson 95% CI。損失は項目間 SD と bootstrap 95% CI", "size": 10.5},
    ]
    deck._rect(s, Inches(7.3), Inches(1.45), Inches(5.5), Inches(4.8), LIGHT)
    deck._textbox(s, Inches(7.45), Inches(1.55), Inches(5.2), Inches(4.6), box_lines, size=10.5, spacing=1.05, space_after=5)
    deck.note(s, "評価データは experiments/src/build_datasets.py が決定的に生成（シード 20261217）。各ファイルの SHA256 とリーク検査結果を manifest.json に記録。", y=6.42)

    # =====================================================================
    # 6. 再現性・実行環境
    # =====================================================================
    s = deck.content_slide("再現性：実行環境・記録・評価コードのテスト", kicker="05 REPRODUCIBILITY")
    env = d.env
    left = [
        {"text": "実行環境（env.json に全記録）", "size": 14, "bold": True, "color": BLUE},
        {"text": f"OS: Windows 11 Enterprise ({env['os'].split('(', 1)[-1].rstrip(')')}) / 論理 CPU {env['cpu_count_logical']} / torch threads {env['torch_num_threads']}"},
        {"text": f"Python {env['python_version']}（uv 管理）, torch {env['torch_version']}, numpy {env['numpy_version']}, regex {env['regex_version']}"},
        {"text": "PyPI Windows 版 torch は CPU 版。GPU (RTX 3080 Ti) は未使用（CPU 推論で十分な規模）"},
        {"text": f"git: base commit {env['git']['commit'][:10]}（branch {env['git']['branch']}）。実験コードは experiments/ に追加"},
        {"text": "モデル 3 つの SHA256・トークナイザ・評価データ・スクリプトの SHA256 を env.json に保存"},
        {"text": "出力: experiments/results/group1/main_20261217/（実行ごとに分離）"},
        {"text": "  config.json / env.json / run.log / loss_items / tinycodes_window_losses(.npy) / generations / metrics.json / tables / figures"},
        {"text": "コード取得: codebot/download.sh を課題文の修正版に置換（SFT・GRPO 行を有効化）。wget の無い環境では同一 URL を curl で取得"},
    ]
    deck._textbox(s, Inches(0.55), Inches(1.4), Inches(6.4), Inches(5.1), left, size=11, spacing=1.08, space_after=4)
    right = [
        {"text": "評価コードのテスト（30 件すべて OK）", "size": 14, "bold": True, "color": BLUE},
        {"text": "▪ 公式 codebot.utils.generate と同じ出力（貪欲法・同一シードのサンプリング）", "size": 11},
        {"text": "▪ 公式 ch03/03_sft.py の SFTDataset._create_sample と一致", "size": 11},
        {"text": "▪ 応答損失が単体計算・手計算と一致、右パディング不変", "size": 11},
        {"text": "▪ TinyCodes 窓損失が手計算と一致", "size": 11},
        {"text": "▪ データ整合性（81問の完全性・OOD との重複なし・SHA256 一致）", "size": 11},
        {"text": "▪ リーク検査（OOD 識別子・指示文の完全一致 0、8-gram 0）", "size": 11},
        {"text": "▪ 固定シードの再現性、終了理由の記録、Wilson CI / SD / bootstrap", "size": 11},
        {"text": "実行コマンド（再現手順）", "size": 14, "bold": True, "color": BLUE, "space_after": 2},
        {"text": "uv sync（venv は Box 外を推奨） → python experiments/src/build_datasets.py → python -m unittest discover -s experiments/tests → python experiments/src/evaluate.py --group group1 --run-id main_20261217", "size": 10.2},
        {"text": f"テスト結果: experiments/tests/last_test_output.txt（Ran 30 tests ... OK）", "size": 10.2},
        {"text": f"実験コード URL: {repo}/tree/main/experiments", "size": 10.2, "color": BLUE},
    ]
    deck._rect(s, Inches(7.15), Inches(1.4), Inches(5.65), Inches(5.15), LIGHT)
    deck._textbox(s, Inches(7.3), Inches(1.5), Inches(5.35), Inches(4.95), right, size=11, spacing=1.05, space_after=4)

    # =====================================================================
    # 7. 結果1a TinyCodes 損失
    # =====================================================================
    t = {m: d.tiny(m) for m in MODELS}
    s = deck.content_slide("結果1：TinyCodes 損失 — 事前学習が最小、追加学習で増加", kicker="06 RESULTS / LOSS")
    deck.image(s, d.run_dir / "figures/fig1_tinycodes_loss.png", x=0.55, y=1.35, w=6.5, h=5.1,
               caption="図1. TinyCodes の非重複 256 トークン窓 10,458 個の平均 NLL（誤差棒は窓間 SD）")
    bullets = [
        {"text": f"事前学習 {fn(t['pretrain']['nll_nats_per_token'])} → SFT {fn(t['sft']['nll_nats_per_token'])} → GRPO {fn(t['grpo']['nll_nats_per_token'])} nats/token", "bold": True, "size": 14, "color": NAVY},
        {"text": f"PPL は {fn(t['pretrain']['ppl'], 2)} → {fn(t['sft']['ppl'], 2)} → {fn(t['grpo']['ppl'], 2)}" , "size": 13},
        {"text": f"窓間 SD: pretrain {fn(t['pretrain']['window_sd'])} / SFT {fn(t['sft']['window_sd'])} / GRPO {fn(t['grpo']['window_sd'])}。95% CI は pretrain [{fn(t['pretrain']['ci95_boot_low'])}, {fn(t['pretrain']['ci95_boot_high'])}] など", "size": 12},
        {"text": "SFT・GRPO はチャットデータと算術課題への追加学習で、コード言語モデルとしての損失が悪化（破滅的忘却）。", "size": 13},
        {"text": f"GRPO は SFT からさらに {t['grpo']['nll_nats_per_token'] - t['sft']['nll_nats_per_token']:+.3f} nats/token 変化（{100 * (t['grpo']['nll_nats_per_token'] / t['sft']['nll_nats_per_token'] - 1):+.1f}%）。", "size": 13},
        {"text": "注意：pretrain は TinyCodes 全件で学習済み。この損失は汎化誤差ではなく学習分布上の損失。", "size": 12, "color": AMBER, "bold": True},
    ]
    deck._textbox(s, Inches(7.25), Inches(1.5), Inches(5.55), Inches(5.0), bullets, size=13, spacing=1.1, space_after=10)

    # =====================================================================
    # 8. 結果1b 応答トークン損失
    # =====================================================================
    s = deck.content_slide("結果1：応答トークン損失 — 学習内・学習外でモデル間の優劣が変わる", kicker="06 RESULTS / LOSS")
    deck.image(s, d.run_dir / "figures/fig2_response_loss.png", x=0.5, y=1.35, w=12.35, h=4.05,
               caption="図2. 応答トークン（EOS 含む）の教師強制 NLL。プロンプトは -100 マスク。縦軸は対数。括弧内は学習データとの関係（内＝学習内、外＝学習外）")
    lv = lambda m, st: d.loss(m, st)["pooled_nll_nats_per_token"]
    sd = lambda m, st: d.loss(m, st)["item_sd_nll"]
    b = [
        {"text": f"SFT 全件（対話形式）：SFT {fn(lv('sft', 'sft_all'))} / GRPO {fn(lv('grpo', 'sft_all'))} に対し pretrain {fn(lv('pretrain', 'sft_all'))}。チャット形式の学習効果が明確。", "size": 11.5},
        {"text": f"足し算 81 問：SFT {fn(lv('sft', 'addition_in81'))} / GRPO {fn(lv('grpo', 'addition_in81'))} / pretrain {fn(lv('pretrain', 'addition_in81'))}。GRPO は項目間 SD が {fn(sd('grpo', 'addition_in81'), 2)} と大きく（SFT {fn(sd('sft', 'addition_in81'), 2)}）、一部の問題に極端に自信を持つ分布になった。範囲外 33 問では SFT {fn(lv('sft', 'addition_ood'))} / GRPO {fn(lv('grpo', 'addition_ood'))} / pretrain {fn(lv('pretrain', 'addition_ood'))} で、GRPO は SFT より悪化。", "size": 11.5},
        {"text": f"コード OOD 12 問の正解コードへの損失は pretrain {fn(lv('pretrain', 'code_ood'))} が最小。事前学習は「指示形式の chat」は苦手でも「コードの続き」は TinyCodes 分布として自然にモデル化できる。一方 output 14 件（学習内）は pretrain {fn(lv('pretrain', 'code_in_output14'))} が最も悪く、SFT {fn(lv('sft', 'code_in_output14'))} / GRPO {fn(lv('grpo', 'code_in_output14'))} は 0.001 でほぼ完全に記憶。", "size": 11.5},
        {"text": f"学習内コード output 14 件・コード 60 件は SFT/GRPO が 0.001・0.034 とほぼ完全に記憶。学習外 output 未知語 6 件は SFT {fn(lv('sft', 'code_template_ood'))} / GRPO {fn(lv('grpo', 'code_template_ood'))}、関数 12 件は SFT {fn(lv('sft', 'code_ood'))} / GRPO {fn(lv('grpo', 'code_ood'))} と高く、項目間 SD も大きい。", "size": 11.5},
    ]
    deck._textbox(s, Inches(0.55), Inches(5.55), Inches(12.25), Inches(1.45), b, size=11.5, spacing=1.03, space_after=4)

    # =====================================================================
    # 9. 結果2 足し算 81問
    # =====================================================================
    s = deck.content_slide("結果2：足し算 81 問（1+1〜9+9・学習内）— SFT 54%、GRPO 83%", kicker="06 RESULTS / ADDITION")
    deck.image(s, d.run_dir / "figures/fig3_addition_accuracy.png", x=0.55, y=1.35, w=8.0, h=4.55,
               caption="図3. 足し算の正答率。左: 81 問（学習内）、右: 33 問（学習外）。")
    rows = [["モデル", "貪欲法", "T=1.0 平均±SD", "範囲", "厳密一致", "EOS率"]]
    for m in MODELS:
        g, sm = d.ag(m, "addition_in81"), d.asm(m, "addition_in81")
        rows.append([LABELS[m], f"{g['correct']}/{g['n']}\n({pp(g['accuracy'])})", f"{pp(sm['accuracy_mean'])} ± {pp(sm['accuracy_sd'])}",
                     f"{pp(sm['accuracy_min'])}–{pp(sm['accuracy_max'])}", pp(g["strict_exact_rate"]), pp(g["eos_rate"])])
    deck.table(s, rows, x=8.75, y=1.5, w=4.05, h=3.1, col_widths=[0.95, 0.72, 0.95, 0.8, 0.6, 0.55], font_size=8.5, header_size=8.5, row_height=0.65)
    g_pt, g_sft, g_grpo = d.ag("pretrain"), d.ag("sft"), d.ag("grpo")
    sm_sft, sm_grpo = d.asm("sft"), d.asm("grpo")
    st_sft, st_grpo = d.item_stability("sft", "addition_in81"), d.item_stability("grpo", "addition_in81")
    b = [
        {"text": f"貪欲法：pretrain {g_pt['correct']}/81（{pp(g_pt['accuracy'])}、EOS 率 {pp(g_pt['eos_rate'])}）。SFT {g_sft['correct']}/81（{pp(g_sft['accuracy'])}）にとどまり、GRPO で {g_grpo['correct']}/81（{pp(g_grpo['accuracy'])}）に改善したが 100% ではない。", "size": 11.5},
        {"text": f"温度 1.0：SFT {pp(sm_sft['accuracy_mean'])} ± {pp(sm_sft['accuracy_sd'])}、GRPO {pp(sm_grpo['accuracy_mean'])} ± {pp(sm_grpo['accuracy_sd'])}。SFT は 81 問中 {st_sft['mixed']} 問がシードで正誤変化、GRPO は {st_grpo['mixed']} 問のみで、サンプリングが安定（逆に確信的な誤答 {st_grpo['never']} 問が残る）。", "size": 11.5},
        {"text": f"GRPO は SFT の誤答 37 問のうち 29 問を正答に変えたが、SFT で正しかった 6 問を新たに誤答にした（両者共通の誤答 8 問）。誤りの多くは答えとの差が ±1（GRPO の誤答 14 問中 13 問）。", "size": 11.5},
        {"text": f"応答形式：貪欲法の整数応答率・厳密一致率は SFT {pp(g_sft['strict_exact_rate'])}、GRPO {pp(g_grpo['strict_exact_rate'])}、EOS 率は両者 100%。", "size": 11.5},
    ]
    deck._textbox(s, Inches(8.7), Inches(4.62), Inches(4.1), Inches(2.0), b, size=11.5, spacing=1.03, space_after=4)

    # =====================================================================
    # 10. 結果3 学習外の足し算
    # =====================================================================
    s = deck.content_slide("結果3：学習外の足し算 33 問 — 全モデルで正答率が大きく低下", kicker="06 RESULTS / OOD")
    rows = [["カテゴリ (n)", "モデル", "貪欲法", "T=1.0 平均±SD"]]
    cl = {"zero": "0 を含む (5)", "with_10": "10 を含む (18)", "two_digit": "2桁/混合 (10)"}
    for c in ["zero", "with_10", "two_digit"]:
        for m in MODELS:
            x = d.cat(m, c)
            rows.append([cl[c], LABELS[m], f"{x['greedy_correct']}/{x['n']}", f"{pp(x['sampled_accuracy_mean'])}±{pp(x['sampled_accuracy_sd'])}"])
    deck.table(s, rows, x=0.5, y=1.45, w=7.3, h=4.5, col_widths=[2.0, 1.1, 1.1, 1.6], font_size=9.5, header_size=10, row_height=0.3)
    deck.image(s, d.run_dir / "figures/fig5_addition_ood_categories.png", x=7.95, y=1.4, w=4.85, h=2.9,
               caption="図5. カテゴリ別の貪欲法正答率")
    eg_sft = d.examples["sft"]["addition_ood"]["greedy_wrong"][:2]
    eg_grpo = d.examples["grpo"]["addition_ood"]["greedy_wrong"][:2]
    lines = [{"text": "生成例（貪欲法・不正解）", "size": 12, "bold": True, "color": BLUE}]
    for ex in eg_sft:
        lines.append({"text": f"SFT: {ex['instruction']} → 「{ex['response'][:28]}」（正解 {ex['answer']}）", "size": 10.5})
    for ex in eg_grpo:
        lines.append({"text": f"GRPO: {ex['instruction']} → 「{ex['response'][:28]}」（正解 {ex['answer']}）", "size": 10.5})
    deck._textbox(s, Inches(7.95), Inches(4.45), Inches(4.9), Inches(1.6), lines, size=10.5, spacing=1.03, space_after=2)
    o_pt, o_sft, o_grpo = d.ag("pretrain", "addition_ood"), d.ag("sft", "addition_ood"), d.ag("grpo", "addition_ood")
    deck.callout(s, "81 問 → 33 問で正答率は 0% に転落、整数は出すが値は合わない",
                 f"貪欲法：pretrain {pp(g_pt['accuracy'])} → {pp(o_pt['accuracy'])}（1/33 は応答末尾の数字 1 が偶然一致）、SFT {pp(g_sft['accuracy'])} → {pp(o_sft['accuracy'])}（0/33）、GRPO {pp(g_grpo['accuracy'])} → {pp(o_grpo['accuracy'])}（0/33）。"
                 f"応答損失は SFT {fn(lv('sft', 'addition_in81'))} → {fn(lv('sft', 'addition_ood'))}、GRPO {fn(lv('grpo', 'addition_in81'))} → {fn(lv('grpo', 'addition_ood'))} と悪化し、GRPO は SFT より高い。"
                 f"整数応答率は SFT {pp(o_sft['integer_response_rate'])}・GRPO {pp(o_grpo['integer_response_rate'])} で、形式は保つが値は学習済みの少数の答えに崩れる。",
                 y=6.0, h=0.95, fill=RGBColor(0xFE, 0xF3, 0xC7), accent=AMBER)

    # =====================================================================
    # 11. 結果4 コード構文
    # =====================================================================
    s = deck.content_slide("結果4：コード構文の正答率 — 構文が通っても指示に従うとは限らない", kicker="06 RESULTS / CODE SYNTAX")
    deck.image(s, d.run_dir / "figures/fig4_code_syntax.png", x=0.4, y=1.32, w=6.9, h=5.15,
               caption="図4. compile 成功による構文正答率。上段: 学習内、下段: 学習外。")
    rows = [["セット", "モデル", "貪欲法", "T=1.0 平均±SD"]]
    setl = [("code_in_output14", "output 14 (内)"), ("code_in_sampled60", "コード 60 (内)"), ("code_template_ood", "未知語 6 (外)"), ("code_ood", "関数 12 (外)")]
    for key, label in setl:
        for m in MODELS:
            g, sm = d.cg(m, key), d.csm(m, key)
            rows.append([label if m == "pretrain" else "", LABELS[m], f"{g['syntax_valid']}/{g['n']}", f"{pp(sm['syntax_valid_rate_mean'])}±{pp(sm['syntax_valid_rate_sd'])}"])
    deck.table(s, rows, x=7.4, y=1.38, w=5.4, h=4.0, col_widths=[1.25, 0.8, 0.85, 1.5], font_size=8.3, header_size=8.6, row_height=0.29)
    ex = d.extra
    def exv(m, key, field):
        return ex[m][key][field]
    b = [
        {"text": f"学習内：SFT/GRPO は output 14/14・コード 60/60（完全一致は output 14/14、コード 60 件で 47/60・48/60）。T=1.0 でも構文 99–100%。", "size": 8.9},
        {"text": f"学習外 output 未知語 6 件：構文 6/6（T=1.0 100%）だが正しい語は 0/6・完全一致 0/6（output jazz→print('ze') 等）。関数 12 件：構文は pretrain {exv('pretrain', 'code_ood_greedy', 'syntax_valid')}/12・SFT {exv('sft', 'code_ood_greedy', 'syntax_valid')}/12・GRPO {exv('grpo', 'code_ood_greedy', 'syntax_valid')}/12 だが、対象関数名を含むのは {exv('pretrain', 'code_ood_greedy', 'identifier_mentioned')}/12・{exv('sft', 'code_ood_greedy', 'identifier_mentioned')}/12・{exv('grpo', 'code_ood_greedy', 'identifier_mentioned')}/12、構文成功かつ名前を含むのは SFT/GRPO とも {exv('sft', 'code_ood_greedy', 'syntax_valid_and_identifier_mentioned')}/12（flatten_nested のみ）。", "size": 8.9},
        {"text": f"pretrain は output 14 件で 13/14 が空（EOS 100%）だが関数課題文では TinyCodes 風コードを生成し構文 8/12（名前 0/12）。構文正答率だけでは指示追従を測れない。", "size": 8.9},
    ]
    deck._textbox(s, Inches(7.4), Inches(5.55), Inches(5.4), Inches(1.4), b, size=8.9, spacing=1.0, space_after=2)

    # =====================================================================
    # 12. 結果5 ばらつき
    # =====================================================================
    s = deck.content_slide("結果5：ばらつき — 温度 1.0 サンプリングのシード間変動", kicker="06 RESULTS / VARIANCE")
    deck.image(s, d.run_dir / "figures/fig6_seed_variability.png", x=0.6, y=1.35, w=7.3, h=5.35,
               caption="図6. 各シードの正答率（点）と平均（横線）。5 シード。")
    lines = [{"text": "シード間 SD（T=1.0）と貪欲法の位置", "size": 13.5, "bold": True, "color": BLUE}]
    for label, section, key, title in [
        ("足し算81(内)", "addition", "addition_in81", "正答率"),
        ("足し算33(外)", "addition", "addition_ood", "正答率"),
        ("コード60(内)", "code", "code_in_sampled60", "構文正答率"),
        ("関数12(外)", "code", "code_ood", "構文正答率"),
    ]:
        lines.append({"text": f"■ {label}", "size": 11.5, "bold": True, "color": NAVY, "space_after": 1})
        for m in MODELS:
            blk = d.m["models"][m]["addition" if section == "addition" else "code"][key]
            sm = blk["sampled"]; g = blk["greedy"]
            k = "accuracy" if section == "addition" else "syntax_valid_rate"
            lines.append({
                "text": f"{LABELS[m]}: {pp(sm[k + '_mean'])} ± {pp(sm[k + '_sd'])}（{pp(sm[k + '_min'])}–{pp(sm[k + '_max'])}）｜貪欲法 {pp(g[k])}",
                "size": 10.2, "space_after": 1,
            })
    st_sft = d.item_stability("sft", "addition_in81")
    st_grpo = d.item_stability("grpo", "addition_in81")
    lines.append({"text": "■ シードによる正誤変化（足し算81）", "size": 11.5, "bold": True, "color": NAVY, "space_after": 1})
    lines.append({"text": f"SFT: {st_sft['mixed']}/81 問がシードで変化（常に正解 {st_sft['always']}・常に不正解 {st_sft['never']}）", "size": 10.2, "space_after": 1})
    lines.append({"text": f"GRPO: {st_grpo['mixed']}/81 問のみ変化（常に正解 {st_grpo['always']}・常に不正解 {st_grpo['never']}）", "size": 10.2, "space_after": 1})
    deck._textbox(s, Inches(8.05), Inches(1.34), Inches(4.8), Inches(5.5), lines, size=9.4, spacing=0.98, space_after=0)
    deck.note(s, f"貪欲法は乱数を使わないためシードに依存しない（再現性テストで確認）。pretrain の output 14 件はシード間 {pp(d.csm('pretrain', 'code_in_output14')['syntax_valid_rate_min'])}–{pp(d.csm('pretrain', 'code_in_output14')['syntax_valid_rate_max'])}（SD {pp(d.csm('pretrain', 'code_in_output14')['syntax_valid_rate_sd'])}）とシード依存が大きい。コードのばらつきは学習内（SFT/GRPO）では小さく、関数 OOD と pretrain で大きい。", y=6.6)

    # =====================================================================
    # 13. 考察1 学習段階による違い
    # =====================================================================
    s = deck.content_slide("考察1：学習段階による違い（事前学習 → SFT → GRPO）", kicker="07 DISCUSSION")
    ex = d.extra
    st_sft, st_grpo = d.item_stability("sft", "addition_in81"), d.item_stability("grpo", "addition_in81")
    cols = [
        ("事前学習 (pretrain)", RGBColor(0x64, 0x74, 0x8B), [
            f"コード言語モデルとしては最も良い：TinyCodes NLL {fn(t['pretrain']['nll_nats_per_token'])}（PPL {fn(t['pretrain']['ppl'], 2)}）で最小、関数 OOD 12 問の正解コードへの損失も {fn(lv('pretrain', 'code_ood'))} で最小。",
            f"チャット形式は未学習。足し算 81 問は 0/81（EOS 率 {pp(g_pt['eos_rate'])}）、output 14 件は空 13/14（構文 7.1%）、未知語 output は 0/6。一方、関数課題文では TinyCodes 風コードを生成して構文 {pp(d.cg('pretrain', 'code_ood')['syntax_valid_rate'])}（8/12）だが、対象関数名は 0/12。",
            "同じ「構文が通る」でも、短いテンプレート系は EOS で空、長い関数課題文はコードの続きとして応答する。形式のミスマッチと指示追従の欠如が混在しており、公式 02_generate.py の素の def プロンプトでは自然にコードを生成する。",
        ]),
        ("SFT", RGBColor(0x25, 0x63, 0xEB), [
            f"チャット形式を獲得：SFT 全件の応答損失 {fn(lv('sft', 'sft_all'))}（pretrain {fn(lv('pretrain', 'sft_all'))}）。output 14 件は 14/14 完全一致、コード 60 件も構文 60/60（完全一致 47/60）。",
            f"一方 81 問は貪欲法 {g_sft['correct']}/81（{pp(g_sft['accuracy'])}）で、学習データそのものなのに 100% ではない。損失は {fn(lv('sft', 'addition_in81'))} と output 14 件（0.001）より高く、丸暗記されていない。誤りの多くは ±1。範囲外 33 問は {go['sft']['correct']}/33（{pp(go['sft']['accuracy'])}）。",
            f"TinyCodes NLL は {fn(t['sft']['nll_nats_per_token'])} に悪化（PPL {fn(t['pretrain']['ppl'], 2)} → {fn(t['sft']['ppl'], 2)}、破滅的忘却）。未知語 output は構文 6/6 だが語は不一致（print('ze') 等）、関数 OOD は構文 {d.cg('sft', 'code_ood')['syntax_valid']}/12・構文と関数名の両方が正しいのは {ex['sft']['code_ood_greedy']['syntax_valid_and_identifier_mentioned']}/12。",
        ]),
        ("GRPO（SFT からの追加学習）", RGBColor(0xD9, 0x77, 0x06), [
            f"81 問（学習内）は貪欲法 {g_grpo['correct']}/81（{pp(g_grpo['accuracy'])}）、T=1.0 は {pp(d.asm('grpo')['accuracy_mean'])}±{pp(d.asm('grpo')['accuracy_sd'])}（SFT {pp(d.asm('sft')['accuracy_mean'])}±{pp(d.asm('sft')['accuracy_sd'])}）。SFT の誤答 37 問中 29 問を修正したが、新たに 6 問を誤答、共通の誤答 8 問（多くは差 -1）が残る。",
            f"サンプリングは安定化（正誤がシードで変わる問題は SFT {st_sft['mixed']}/81 → GRPO {st_grpo['mixed']}/81）。ただし範囲外 33 問は 0/33 のまま、応答損失は {fn(lv('grpo', 'addition_ood'))}（SFT {fn(lv('sft', 'addition_ood'))}）と悪化し、報酬範囲外の正解確率が下がった（報酬への過適合）。",
            f"コードは SFT とほぼ同じ（output 14/14 完全一致、コード 60/60、未知語 6/6 だが語不一致、関数 OOD 構文 {d.cg('grpo', 'code_ood')['syntax_valid']}/12・T=1.0 {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_mean'])}±{pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_sd'])} で SFT {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_mean'])}±{pp(d.csm('sft', 'code_ood')['syntax_valid_rate_sd'])} よりやや低い）。TinyCodes NLL は {fn(t['grpo']['nll_nats_per_token'])} で SFT よりわずかに悪化。",
        ]),
    ]
    x = 0.5
    for title, color, items in cols:
        deck._rect(s, Inches(x), Inches(1.4), Inches(4.05), Inches(5.15), LIGHT)
        deck._rect(s, Inches(x), Inches(1.4), Inches(4.05), Inches(0.55), color)
        deck._textbox(s, Inches(x + 0.15), Inches(1.45), Inches(3.8), Inches(0.45),
                      [{"text": title, "size": 14, "bold": True, "color": WHITE}])
        deck._textbox(s, Inches(x + 0.15), Inches(2.05), Inches(3.78), Inches(4.4),
                      [{"text": "・" + it, "size": 10.8} for it in items], size=10.8, spacing=1.06, space_after=8)
        x += 4.2

    # =====================================================================
    # 14. 考察2 学習内 vs 学習外 / 81問が示すもの
    # =====================================================================
    s = deck.content_slide("考察2：学習データ内と外の違い — 81問の正答率が示すもの", kicker="07 DISCUSSION")
    gap_sft = d.ag("sft")["accuracy"] - d.ag("sft", "addition_ood")["accuracy"]
    gap_grpo = d.ag("grpo")["accuracy"] - d.ag("grpo", "addition_ood")["accuracy"]
    ex = d.extra
    deck.callout(s, "結論：足し算 81 問の正答率は「足し算能力」ではなく「学習内の記憶・報酬最適化」を測っている",
                 f"81 問は SFT の学習データに正解付きで含まれ、GRPO の学習プロンプトと同一。貪欲法の正答率は SFT {pp(d.ag('sft')['accuracy'])} → OOD {pp(d.ag('sft', 'addition_ood')['accuracy'])}（差 {100*gap_sft:.1f}pt）、"
                 f"GRPO {pp(d.ag('grpo')['accuracy'])} → OOD {pp(d.ag('grpo', 'addition_ood')['accuracy'])}（差 {100*gap_grpo:.1f}pt）。学習内の高正答は汎化の証拠にならない。ただし SFT の 81 問は 100% ではなく 54.3%、GRPO でも 82.7% で、完全な暗記でもない。",
                 y=1.38, h=1.15, fill=RGBColor(0xFE, 0xF3, 0xC7), accent=AMBER)
    b = [
        {"text": "① 学習内と学習外の差は損失にも現れる", "size": 13, "bold": True, "color": BLUE},
        {"text": f"応答損失（81 問 → 33 問）：SFT {fn(lv('sft', 'addition_in81'))} → {fn(lv('sft', 'addition_ood'))}、GRPO {fn(lv('grpo', 'addition_in81'))} → {fn(lv('grpo', 'addition_ood'))}。OOD では正解トークンに確率を置けず、GRPO は SFT より悪化。", "size": 11.5},
        {"text": "② 構文の汎化は「テンプレートの表層」まで", "size": 13, "bold": True, "color": BLUE},
        {"text": f"output 未知語 6 件は SFT/GRPO とも構文 6/6・T=1.0 100% だが、正しい語を含むのは {ex['sft']['code_template_ood_greedy']['target_word_mentioned']}/6・完全一致 0/6（print('ze') 等）。関数 12 件は構文 SFT {d.cg('sft', 'code_ood')['syntax_valid']}/12・GRPO {d.cg('grpo', 'code_ood')['syntax_valid']}/12 でも、構文が通り対象関数名を含むのは {ex['sft']['code_ood_greedy']['syntax_valid_and_identifier_mentioned']}/12（flatten_nested のみ）。", "size": 11.5},
        {"text": "③ 事前学習の 0% は「形式と指示追従」の欠如", "size": 13, "bold": True, "color": BLUE},
        {"text": f"足し算 81 問は EOS 率 {pp(g_pt['eos_rate'])} でほぼ空応答、output テンプレートは 13/14 空。TinyCodes NLL は最小（{fn(t['pretrain']['nll_nats_per_token'])}）で、関数 OOD 正解コードへの損失も最小（{fn(lv('pretrain', 'code_ood'))}）だが、関数課題文では TinyCodes 風コードを生成し構文 8/12・対象関数名 0/12。構文正答率だけでは能力を測れない。", "size": 11.5},
        {"text": "④ GRPO の効果と限界", "size": 13, "bold": True, "color": BLUE},
        {"text": f"報酬は 81 問の「最後の整数一致」のみ。GRPO は SFT の誤答 37 問中 29 問を修正し、サンプリングのシード間 SD を {pp(d.asm('sft')['accuracy_sd'])} → {pp(d.asm('grpo')['accuracy_sd'])} に安定化した。一方で 6 問を新たに誤答にし、範囲外 33 問は 0/33 のまま、OOD 応答損失は {fn(lv('sft', 'addition_ood'))} → {fn(lv('grpo', 'addition_ood'))} に悪化。報酬範囲内の最適化と範囲外への過適合が同時に起きている。", "size": 11.5},
    ]
    deck._textbox(s, Inches(0.55), Inches(2.62), Inches(12.2), Inches(4.3), b, size=11.5, spacing=1.02, space_after=3)

    # =====================================================================
    # 15. 仮説の検証結果
    # =====================================================================
    s = deck.content_slide("仮説の検証結果 (1/2)：損失と足し算", kicker="08 VERIFICATION")
    ex = d.extra
    rows = [
        ["仮説", "主要な結果", "判定"],
        ["H1a TinyCodes 損失 pretrain 最小", f"NLL: pretrain {fn(t['pretrain']['nll_nats_per_token'])} / SFT {fn(t['sft']['nll_nats_per_token'])} / GRPO {fn(t['grpo']['nll_nats_per_token'])}（bootstrap 95% CI は重ならない）", "支持"],
        ["H1b 対話形式損失 SFT/GRPO ≪ pretrain", f"SFT 全件: pretrain {fn(lv('pretrain', 'sft_all'))} / SFT {fn(lv('sft', 'sft_all'))} / GRPO {fn(lv('grpo', 'sft_all'))}", "支持"],
        ["H1c 81 問損失 GRPO ≲ SFT ≪ pretrain", f"81問: SFT {fn(lv('sft', 'addition_in81'))} / GRPO {fn(lv('grpo', 'addition_in81'))} / pretrain {fn(lv('pretrain', 'addition_in81'))}。≪pretrain は支持、GRPO ≲ SFT は不支持（GRPO がやや高く SD {fn(d.loss('grpo', 'addition_in81')['item_sd_nll'], 2)} 対 SFT {fn(d.loss('sft', 'addition_in81')['item_sd_nll'], 2)}）", "部分支持"],
        ["H1d OOD 損失は高く GRPO は改善しない", f"OOD 33問: SFT {fn(lv('sft', 'addition_ood'))} / GRPO {fn(lv('grpo', 'addition_ood'))} / pretrain {fn(lv('pretrain', 'addition_ood'))}。GRPO は SFT より悪化", "支持"],
        ["H2 81 問 貪欲法ほぼ 100%・pretrain 0%・サンプリングで低下・ばらつき", f"貪欲法: SFT {g_sft['correct']}/81・GRPO {g_grpo['correct']}/81 で「SFT/GRPO ≒100%」は不支持、pretrain {g_pt['correct']}/81 は支持。T=1.0: SFT {pp(sm_sft['accuracy_mean'])}±{pp(sm_sft['accuracy_sd'])} / GRPO {pp(sm_grpo['accuracy_mean'])}±{pp(sm_grpo['accuracy_sd'])}（GRPO の改善・安定化は支持）", "部分支持"],
        ["H3 範囲外 33 問で大幅低下・81 問は学習内記憶", f"OOD 貪欲法: pretrain {o_pt['correct']}/33（偶然）・SFT {o_sft['correct']}/33・GRPO {o_grpo['correct']}/33。81 問との差 {100*gap_sft:.1f}pt / {100*gap_grpo:.1f}pt。整数応答率は SFT {pp(o_sft['integer_response_rate'])}・GRPO {pp(o_grpo['integer_response_rate'])} で両者とも形式は保持（GRPO のみが形式を保つという予測は不支持）", "支持\n（形式面は部分）"],
    ]
    deck.table(s, rows, x=0.5, y=1.42, w=12.35, h=4.95, col_widths=[2.3, 8.5, 1.0], font_size=10.2, header_size=11, row_height=0.72)
    deck.note(s, "判定は事前の予測と結果の向きの照合。数値差の解釈は Wilson 95% CI・シード間 SD・項目間 SD を併せて行う。", y=6.55)

    s = deck.content_slide("仮説の検証結果 (2/2)：構文とばらつき", kicker="08 VERIFICATION")
    q_sft = d.csm("sft", "code_ood")
    q_grpo = d.csm("grpo", "code_ood")
    rows = [
        ["仮説", "主要な結果", "判定"],
        ["H4 構文: pretrain ≈ 0%・学習内高・OOD 低下・GRPO やや低下",
         f"pretrain は output 14 件 {pp(d.cg('pretrain', 'code_in_output14')['syntax_valid_rate'])}・未知語 0/6 で予測どおりだが、関数 12 件は構文 {pp(d.cg('pretrain', 'code_ood')['syntax_valid_rate'])}（対象関数名 0/12）で「≈0%」は一般的には不支持。\n"
         f"SFT/GRPO は学習内 100%、未知語は構文 6/6 だが語一致 0/6、関数 OOD は構文 {pp(d.cg('sft', 'code_ood')['syntax_valid_rate'])}（7/12）・構文＋名前一致 1/12。\n"
         f"GRPO の T=1.0 は {pp(q_grpo['syntax_valid_rate_mean'])} ± {pp(q_grpo['syntax_valid_rate_sd'])} で SFT {pp(q_sft['syntax_valid_rate_mean'])} ± {pp(q_sft['syntax_valid_rate_sd'])} より低いが、SD が重なる。",
         "部分支持"],
        ["H5 貪欲法は決定的・サンプリングはばらつく・コードの方がばらつく",
         f"貪欲法の決定性（シード非依存・同一出力）は支持。温度 1.0 のシード間 SD は、足し算81 SFT {pp(sm_sft['accuracy_sd'])} / GRPO {pp(sm_grpo['accuracy_sd'])}、学習内コード60 SFT {pp(d.csm('sft', 'code_in_sampled60')['syntax_valid_rate_sd'])} / GRPO {pp(d.csm('grpo', 'code_in_sampled60')['syntax_valid_rate_sd'])}、関数 OOD SFT {pp(q_sft['syntax_valid_rate_sd'])} / GRPO {pp(q_grpo['syntax_valid_rate_sd'])}、pretrain output14 {pp(d.csm('pretrain', 'code_in_output14')['syntax_valid_rate_sd'])}。\n"
         f"ばらつきは課題・モデル依存で、「コードの方が足し算よりばらつく」は一概には支持されない（SFT の足し算81 は 45/81 問がシードで正誤変化、学習内コードはほぼ決定的）。",
         "部分支持"],
    ]
    deck.table(s, rows, x=0.5, y=1.42, w=12.35, h=2.8, col_widths=[2.3, 8.7, 0.9], font_size=10.0, header_size=10.8, row_height=0.6)
    deck.callout(s, "全体の総括",
                 "支持：H1a・H1b・H1d・H3（81 問は学習内記憶）。部分支持：H1c・H2・H4・H5（GRPO は 81 問を改善したが 100% ではない／構文率は指示追従を測らない／ばらつきは課題依存）。"
                 "予測と外れた点（SFT の 81 問 54.3%、pretrain の関数課題文での構文 8/12、GRPO の OOD 損失悪化）が最も重要な発見である。",
                 y=5.15, h=1.45, fill=PALE_BLUE, accent=BLUE)

    # =====================================================================
    # 16. 限界・今後の課題・まとめ
    # =====================================================================
    s = deck.content_slide("限界・今後の課題・まとめ", kicker="09 LIMITATIONS & CONCLUSION")
    left = [
        {"text": "限界", "size": 14, "bold": True, "color": BLUE},
        {"text": "・公開モデルは TinyCodes 全件・SFT 全件で学習済み。公開データに真の未見テストセットはなく、TinyCodes 損失は学習分布上の値。"},
        {"text": "・再学習はしていない（1 つの学習済みチェックポイントのみ）。学習曲線や途中経過は見ていない。"},
        {"text": "・OOD は 33 問（足し算）・12 問＋6 問（コード）と小規模。数 % の差は Wilson 95% CI やシード間 SD と併せて解釈すべき。"},
        {"text": "・OOD コードは「語彙的」に未見（識別子・指示文・8-gram が 0）だが、概念まで未見ではない（例: flatten_nested は SFT の「flatten nested list」と類似、remove_duplicates も類似）。"},
        {"text": "・コードの正しさは構文のみ（compile 成功）。意味的な正しさ（実行テスト）は測っていない。「構文が通る＝指示に従った」ではない。"},
        {"text": "・OOD の言い回し・プロンプト形式は 1 通り。形式を変えた感度分析は未実施。"},
    ]
    right = [
        {"text": "今後の課題", "size": 14, "bold": True, "color": BLUE},
        {"text": "・TinyCodes を学習/検証に分割して自前で事前学習し、真の汎化損失を測る。"},
        {"text": "・SFT・GRPO のチェックポイントを途中保存し、学習曲線（記憶・忘却・報酬最適化）を見る。"},
        {"text": "・GRPO の報酬を 1..9 の外（0 や 10 以上）に広げ、OOD 汎化が報酬設計で変わるか検証する。"},
        {"text": "・生成コードの実行テスト（入出力テスト）と、概念レベルで未見の OOD コードセットを用意する。"},
        {"text": "・対象関数名の一致率など「指示追従」の指標を主指標にし、構文率は補助指標にする。"},
        {"text": "・プロンプト形式・温度・最大長の感度分析、多数決（self-consistency）の検討。"},
    ]
    deck._textbox(s, Inches(0.55), Inches(1.38), Inches(6.05), Inches(3.9), left, size=10.4, spacing=1.03, space_after=4)
    deck._textbox(s, Inches(6.75), Inches(1.38), Inches(6.05), Inches(3.9), right, size=10.4, spacing=1.03, space_after=4)
    deck.callout(s, "まとめ（3 行）",
                 f"① 事前学習は TinyCodes 損失が最小（{fn(t['pretrain']['nll_nats_per_token'])}）だがチャット形式では応答できず、足し算 0/81・output テンプレート 1/14。関数課題文には TinyCodes 風コードで構文 8/12 応答するが指示は追従しない（名前 0/12）。"
                 f"② SFT はチャット形式を獲得し学習内コードは 14/14・60/60 だが、81 問は {g_sft['correct']}/81（{pp(g_sft['accuracy'])}）・範囲外 0/33、TinyCodes NLL は {fn(t['sft']['nll_nats_per_token'])} に悪化。"
                 f"③ GRPO は 81 問を {g_grpo['correct']}/81（{pp(g_grpo['accuracy'])}）に改善しサンプリングも安定化（SD {pp(sm_grpo['accuracy_sd'])}）したが範囲外 0/33・OOD 損失は悪化。81 問の正答率は学習内の記憶・報酬最適化の指標である。",
                 y=5.42, h=1.4, fill=PALE_BLUE, accent=BLUE)

    # =====================================================================
    # 17. 付録A 生成例
    # =====================================================================
    s = deck.content_slide("付録A：生成例（貪欲法・抜粋）", kicker="APPENDIX")
    def short(resp, n=90):
        resp = resp.replace("\n", "\\n")
        return resp if len(resp) <= n else resp[:n] + "…"
    ex_lines = [{"text": "足し算（学習内 81 問 / 学習外 33 問）", "size": 13, "bold": True, "color": BLUE}]
    for m in MODELS:
        ex_in = d.examples[m]["addition_in81"]
        ok = ex_in["greedy_correct_examples"][:1]
        txt = f"{LABELS[m]}｜1+1= → 「{ok[0]['response']}」" if ok else f"{LABELS[m]}｜1+1= → （不正解/空）"
        ex_lines.append({"text": txt, "size": 10.8})
    for ex in d.examples["pretrain"]["addition_ood"]["greedy_wrong"][:1]:
        ex_lines.append({"text": f"pretrain OOD: {ex['instruction']} → 「{short(ex['response'], 50)}」", "size": 10.8})
    for ex in d.examples["sft"]["addition_ood"]["greedy_wrong"][:2]:
        ex_lines.append({"text": f"SFT OOD: {ex['instruction']} → 「{short(ex['response'], 30)}」（正解 {ex['answer']}）", "size": 10.8})
    for ex in d.examples["grpo"]["addition_ood"]["greedy_wrong"][:2]:
        ex_lines.append({"text": f"GRPO OOD: {ex['instruction']} → 「{short(ex['response'], 30)}」（正解 {ex['answer']}）", "size": 10.8})
    ex_lines.append({"text": "コード（学習内 output / 学習外 output 未知語 / 学習外 関数課題）", "size": 13, "bold": True, "color": BLUE})
    for m in MODELS:
        v = d.examples[m]["code_in_output14"]["greedy_valid_examples"]
        if v:
            ex_lines.append({"text": f"{LABELS[m]} output welcome: 「{short(v[0]['response'], 40)}」", "size": 10.8})
        else:
            ex_lines.append({"text": f"{LABELS[m]} output welcome: 空応答（EOS で即停止）", "size": 10.8})
    for m in ["sft", "grpo"]:
        tpl = [r for r in d.rows(m) if r["set"] == "code_template_ood" and r["run_type"] == "greedy"][:2]
        for r in tpl:
            ex_lines.append({"text": f"{LABELS[m]} {r['instruction']} → 「{short(r['response'], 40)}」（構文○・語は不一致）", "size": 10.8})
    for m in MODELS:
        val = d.examples[m]["code_ood"]["greedy_valid_examples"]
        inv = d.examples[m]["code_ood"]["greedy_invalid_examples"]
        if val:
            ex_lines.append({"text": f"{LABELS[m]} 関数OOD 構文正例: {val[0]['instruction'][:40]}… → 「{short(val[0]['response'], 80)}」", "size": 10.3})
        if inv and m in ("sft", "grpo"):
            ex_lines.append({"text": f"{LABELS[m]} 関数OOD 構文不正例: {inv[0]['instruction'][:34]}… → 「{short(inv[0]['response'], 70)}」", "size": 10.3})
    deck._textbox(s, Inches(0.55), Inches(1.4), Inches(12.25), Inches(5.35), ex_lines, size=10.8, spacing=1.04, space_after=4)

    # =====================================================================
    # 18. 付録B 成果物・担当・AI利用
    # =====================================================================
    s = deck.content_slide("付録B：成果物・担当・AI の利用記録", kicker="APPENDIX")
    rows = [
        ["区分", "内容"],
        ["課題1 発表資料", "本スライド slides.pptx / slides.pdf（experiments/report/）"],
        ["課題1 結果の表", "result_tables.xlsx、result_tables.md、tables/*.csv（実行ディレクトリ）"],
        ["課題1 実験コード", f"{repo}/tree/main/experiments（src/, tests/, data/, results/）"],
        ["課題2 レポート", "report.pdf（experiments/report/）— 目的・仮説、条件・環境・再現手順、結果・考察、担当、AI利用記録"],
        ["仮説（実験前）", "experiments/HYPOTHESIS.md（2026-12-17 18:40 記述、スモークテスト実施の注記あり）"],
        ["評価コードのテスト", "experiments/tests/test_eval.py — 30 件すべて OK（last_test_output.txt）"],
        ["AI の利用", "Claude Code（Anthropic の CLI エージェント）。環境構築、コード実装支援、テスト作成、集計・図表・文書生成支援。"
                     "対話記録の要約・生成物一覧・誤りの修正・人間が確認すべき点を experiments/AI_LOG.md に記録"],
        ["各自の担当", "本報告は 1 名で実施（仮表記: group1 / 発表者）。担当: 実験設計、評価コード実装・テスト、本評価実行、集計・図表、考察、資料作成。"
                     "班で実施する場合は氏名・分担を差し替え、口頭試問で各自の担当範囲を説明できるようにする"],
    ]
    deck.table(s, rows, x=0.5, y=1.42, w=12.35, h=4.9, col_widths=[1.7, 10.65], font_size=10, header_size=11, row_height=0.55)
    deck.note(s, "生成日: 2026-12-17｜実行: group1 / main_20261217｜成果物はすべて experiments/ 以下に保存", y=6.5)

    deck.save(out_pptx)
    print("slides saved:", out_pptx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "experiments" / "report" / "slides.pptx"))
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    d = D(run_dir)
    build(d, Path(args.out))


if __name__ == "__main__":
    main()
