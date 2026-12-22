"""課題1 最終成果報告スライド（CodeBot 3モデル比較・デザイン原則準拠・全文字18pt以上・1スライド1メッセージ）。

出力: experiments/report/slides_design.pptx
実行: python experiments/src/build_slides_design.py
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from designkit import (
    AMBER, BLUE, BORDER, DesignDeck, LIGHT, MID_GRAY, NAVY, PALE_AMBER, PALE_BLUE, SLATE, WHITE,
    RGBColor,
)
import common as C

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "experiments" / "design_assets"
RUN1 = ROOT / "experiments" / "results" / "group1" / "main_20261217"
REPO = "https://github.com/Makoto-O-holo/deep-learning-from-scratch-6"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def build():
    m1 = json.loads((RUN1 / "metrics.json").read_text(encoding="utf-8"))
    extra1 = json.loads((RUN1 / "extra_metrics.json").read_text(encoding="utf-8"))
    deck = DesignDeck()
    note = deck.notes

    # =====================================================================
    # 1. 表紙
    # =====================================================================
    s = deck.new_slide("title")
    deck.fill_placeholder(s, 0, ["CodeBot 3モデルの同一条件評価"])
    deck.fill_placeholder(s, 1, [
        {"text": "学習段階は何を変え，何を変えないか", "size": 27, "bold": True, "color": NAVY, "space_after": 14},
        {"text": "2026年12月22日 ｜ 班: group1（仮） ｜ 発表者: 発表者（仮）", "size": 21, "color": SLATE, "space_after": 2},
        {"text": "配布モデル: model_pretrain / model_sft / model_grpo", "size": 21, "color": SLATE, "space_after": 12},
        {"text": "実験コード: github.com/Makoto-O-holo/deep-learning-from-scratch-6", "size": 18, "color": BLUE, "space_after": 0},
        {"text": "└ tree/main/experiments", "size": 18, "color": BLUE, "space_after": 0},
    ])

    # =====================================================================
    # 2. 結論（Take-home）
    # =====================================================================
    s = deck.statement_slide("CONCLUSION ｜ 結論", ["学習で解けるようになるが，", "学習していない問題には汎化しない"])
    # KPI 1
    deck.big_number(s, 0.8, 3.3, 3.9, 2.5, "81→0/33", "足し算：学習内→学習外\nSFT 54%・GRPO 83%→0%", color=AMBER, number_size=50, label_size=20, label_color=NAVY)
    # KPI 2（課題1：コード分布の損失）
    deck.big_number(s, 4.75, 3.3, 3.9, 2.5, "0.45→1.61", "TinyCodes NLL\n事前学習→SFT（3.6倍）", color=BLUE, number_size=46, label_size=20, label_color=NAVY)
    # KPI 3
    deck.big_number(s, 8.7, 3.3, 3.9, 2.5, "1/12", "関数OOD：構文OKでも\n課題達成は 1/12", color=SLATE, number_size=50, label_size=20, label_color=NAVY)
    deck.text(s, 0.8, 6.2, 11.8, 0.4, [{"text": "足し算・構文は貪欲法（温度0）．損失は TinyCodes の 256 トークン窓で評価．", "size": 18, "color": SLATE}])

    # =====================================================================
    # 3. 背景
    # =====================================================================
    s = deck.heading_slide("01 背景", "CodeBot は3段階で学習される")
    boxes = [
        (0.65, SLATE, "① 事前学習", "TinyCodes\n2.68M トークン", "次の単語を予測"),
        (4.82, BLUE, "② SFT", "対話 1,092 件\n＋ 足し算 81 問", "指示に答える形式を学習"),
        (8.99, AMBER, "③ GRPO", "81 問の正解で報酬\n最後の整数が一致", "正答するよう強化学習"),
    ]
    for x, color, title, body, sub in boxes:
        deck.rect(s, x, 1.95, 3.55, 2.55, LIGHT)
        deck.rect(s, x, 1.95, 3.55, 0.14, color)
        deck.text(s, x + 0.22, 2.22, 3.15, 2.2, [
            {"text": title, "size": 28, "bold": True, "color": color, "space_after": 10},
            {"text": body, "size": 24, "color": NAVY, "space_after": 10},
            {"text": sub, "size": 20, "color": SLATE},
        ], spacing=1.08)
    deck.arrow(s, 4.27, 3.25, 4.75, 3.25, color=NAVY, width_pt=3.5)
    deck.arrow(s, 8.44, 3.25, 8.92, 3.25, color=NAVY, width_pt=3.5)
    deck.text(s, 0.8, 5.2, 11.8, 1.0, [
        {"text": "同じ設計のモデルを、学習の順に「何が得意で、何が苦手か」で測る", "size": 27, "bold": True, "color": NAVY},
    ])
    note(s, "公式 ch03/01_pretrain.py: 20,000 iters、batch 32、context 256、lr 3e-4。ch03/03_sft.py: 500 iters、batch 32、lr 3e-4、tiny_codes_sft.json 1,092件。"
            "ch03/09_grpo.py: 500 iters、batch 32、group 8、lr 7e-6、報酬は応答中の最後の整数が i+j と一致すれば1。3モデルとも11,121,640パラメータ・文脈長256。")

    # =====================================================================
    # 4. 課題1の問い（3つの評価軸）
    # =====================================================================
    s = deck.heading_slide("02 課題1｜問い", "学習段階は「何を」変えるのか")
    cols = [
        (0.8, BLUE, "損失", "NLL", "損失は学習段階で\nどう変わる？"),
        (4.75, AMBER, "足し算", "81 + 33", "学習内81問\n学習外33問\n正答率は？"),
        (8.7, SLATE, "コード構文", "compile", "生成コードの構文は\n学習内と外でどう違う？"),
    ]
    for x, color, title, glyph, body in cols:
        deck.rect(s, x, 1.95, 3.85, 0.14, color)
        deck.text(s, x, 2.25, 3.85, 0.5, [{"text": title, "size": 30, "bold": True, "color": color}])
        deck.text(s, x, 2.85, 3.85, 0.95, [{"text": glyph, "size": 54, "bold": True, "color": NAVY}])
        deck.text(s, x, 4.05, 3.75, 1.15, [{"text": body, "size": 24, "color": NAVY}], spacing=1.1)
    deck.rect(s, 0.8, 5.55, 11.75, 0.95, PALE_AMBER)
    deck.text(s, 1.05, 5.7, 11.3, 0.7, [{"text": "共通の物差し： 学習内（学習データにある） vs 学習外（ない）", "size": 27, "bold": True, "color": NAVY}])
    note(s, "評価指標は課題の必須3点：損失、足し算の正答率、生成コードの構文の正しさ。構文の測り方は各班で決めてよいため、compile(...,'exec')成功と定義しました。"
            "そして学習データ外での評価（TinyCodesにないコード、1+1〜9+9の範囲外の足し算）を必ず分けて測ります。")

    # =====================================================================
    # 4.5 はじめに：貪欲法の図解（追加スライド）
    # =====================================================================
    s = deck.heading_slide("02 課題1｜はじめに：貪欲法", "貪欲法とは：毎回いちばん確からしい次の1語を選ぶ")
    # 左：確率の例
    deck.rect(s, 0.75, 1.72, 6.1, 2.5, LIGHT)
    deck.text(s, 0.95, 1.82, 5.8, 0.45, [{"text": "例： 「1+2=」の次に来るトークン", "size": 22, "bold": True, "color": BLUE}])
    rows = [("3", 0.62, BLUE, "最大"),
            ("4", 0.11, SLATE, ""),
            ("2", 0.08, SLATE, ""),
            ("他", 0.19, BORDER, "")]
    yy = 2.38
    for lab, p, col, tag in rows:
        deck.text(s, 0.92, yy - 0.03, 0.5, 0.4, [{"text": lab, "size": 22, "bold": (tag != ""), "color": NAVY}])
        bw = 2.1 * p / 0.62
        deck.rect(s, 1.42, yy + 0.04, bw, 0.3, col)
        deck.text(s, 1.47 + bw, yy - 0.03, 0.75, 0.4, [{"text": f"{p:.2f}", "size": 21, "bold": (tag != ""), "color": AMBER if tag else NAVY}])
        if tag:
            deck.text(s, 4.4, yy - 0.02, 2.25, 0.4, [{"text": "← 最大を選択", "size": 19, "bold": True, "color": AMBER}])
        yy += 0.44
    # 右：手順
    deck.rect(s, 7.1, 1.72, 5.45, 2.5, LIGHT)
    deck.rect(s, 7.1, 1.72, 5.45, 0.08, BLUE)
    deck.text(s, 7.3, 1.84, 5.1, 2.25, [
        {"text": "貪欲法の手順（温度0）", "size": 22, "bold": True, "color": BLUE, "space_after": 5},
        {"text": "① 次のトークンの確率を計算", "size": 21, "color": NAVY, "space_after": 1},
        {"text": "② いちばん高いトークンを選ぶ", "size": 21, "color": NAVY, "space_after": 1},
        {"text": "　（argmax：最大値の引数）", "size": 19, "color": SLATE, "space_after": 1},
        {"text": "③ 選んだ語を末尾に追加して①へ戻る", "size": 21, "color": NAVY, "space_after": 1},
        {"text": "④ EOS か上限トークンで停止", "size": 21, "color": NAVY, "space_after": 0},
    ], spacing=1.0)
    # 下段：温度0と温度1.0の対比
    deck.rect(s, 0.75, 4.42, 6.0, 0.98, PALE_BLUE)
    deck.rect(s, 0.75, 4.42, 0.1, 0.98, BLUE)
    deck.text(s, 1.0, 4.5, 5.6, 0.85, [
        {"text": "温度0：貪欲法", "size": 22, "bold": True, "color": BLUE, "space_after": 0},
        {"text": "毎回同じ結果 → 決定的（再現性が高い）", "size": 20, "color": NAVY},
    ], spacing=1.02)
    deck.rect(s, 6.95, 4.42, 5.6, 0.98, PALE_AMBER)
    deck.rect(s, 6.95, 4.42, 0.1, 0.98, AMBER)
    deck.text(s, 7.2, 4.5, 5.2, 0.85, [
        {"text": "温度1.0：サンプリング", "size": 22, "bold": True, "color": AMBER, "space_after": 0},
        {"text": "確率で選ぶ → 5シードでぶれを測定", "size": 20, "color": NAVY},
    ], spacing=1.02)
    deck.text(s, 0.8, 5.55, 11.9, 1.2, [
        {"text": "課題1では，答えを1つに決める貪欲法を主指標にし，", "size": 22, "bold": True, "color": NAVY, "space_after": 0},
        {"text": "温度1.0のサンプリングを5シードで繰り返してばらつきも確認する．", "size": 22, "bold": True, "color": NAVY, "space_after": 4},
        {"text": "例： 「3」を選んだあと，次に EOS を予測して終了 → 応答「3」", "size": 19, "color": SLATE},
    ], spacing=1.03)

    # =====================================================================
    # 5. 仮説①（実験前）：損失・足し算
    # =====================================================================
    s = deck.heading_slide("03 課題1｜仮説①（実験前に記述）", "仮説①：損失と足し算の予測（実験前）")
    rows = [
        (BLUE, "H1", "損失", "コード損失は追加学習で悪化（忘却）\n応答損失は学習内で改善，範囲外は高い"),
        (BLUE, "H2", "81問", "貪欲法で SFT・GRPO ほぼ 100%\n温度 1.0 では下がり，シードでばらつく"),
        (BLUE, "H3", "範囲外", "33問は大きく低下\n整数形式は保ちやすいが値は合わない"),
    ]
    y = 1.95
    for color, tag, label, text in rows:
        deck.text(s, 0.85, y, 1.0, 0.7, [{"text": tag, "size": 30, "bold": True, "color": color}])
        deck.text(s, 1.75, y, 1.8, 0.7, [{"text": label, "size": 28, "bold": True, "color": NAVY}])
        deck.text(s, 3.65, y - 0.02, 8.7, 0.9, [{"text": text, "size": 24, "color": NAVY}], spacing=1.05)
        deck.rect(s, 0.85, y + 1.05, 11.6, 0.02, BORDER)
        y += 1.38
    deck.text(s, 0.85, 6.15, 11.6, 0.5, [{"text": "H3c： 81問の高正答率は「学習内記憶」の証拠にすぎない", "size": 21, "bold": True, "color": AMBER}])
    note(s, "仮説の1枚目です．2026-12-17 18:40，本評価の前に立てた予測です．"
            "H1は損失についてです．TinyCodes のコード分布の損失は事前学習が最も小さく，SFT と GRPO では追加学習によって悪化する，つまり破滅的忘却が起きると予想しました．"
            "一方で，対話形式の応答損失は SFT と GRPO で大きく改善し，81問の応答損失も改善すると予想しました．範囲外の足し算では応答損失が大幅に高くなるとしました．"
            "H2は学習内81問についてで，SFT と GRPO は貪欲法ではほぼ100%正答し，事前学習は0%に近いと予想しました．"
            "温度1.0のサンプリングでは正答率が下がり，シード間でばらつきが出るとしました．"
            "H3は範囲外33問についてで，どのモデルも正答率が大きく低下し，GRPO は整数を出す形式は保ちやすいが値は合いにくいと予想しました．"
            "そして，81問の高い正答率は足し算の能力ではなく学習データへの記憶を測っているにすぎない，というのが H3 の重要な予測です．")

    # =====================================================================
    # 5.5 仮説②（実験前）：コード構文・ばらつき
    # =====================================================================
    s = deck.heading_slide("03 課題1｜仮説②（実験前に記述）", "仮説②：コード構文とばらつきの予測")
    rows = [
        (BLUE, "H4", "構文", "pretrain はほぼ 0%\n学習内は高く，学習外は低下"),
        (BLUE, "H4", "忘却", "GRPO は算術報酬のみで追加学習\n構文は SFT と同程度かやや低下"),
        (BLUE, "H5", "ばらつき", "貪欲法は決定的\n温度 1.0 はシード間で数%〜十数%変動"),
    ]
    y = 1.95
    for color, tag, label, text in rows:
        deck.text(s, 0.85, y, 1.0, 0.7, [{"text": tag, "size": 30, "bold": True, "color": color}])
        deck.text(s, 1.75, y, 1.8, 0.7, [{"text": label, "size": 28, "bold": True, "color": NAVY}])
        deck.text(s, 3.65, y - 0.02, 8.7, 0.9, [{"text": text, "size": 24, "color": NAVY}], spacing=1.05)
        deck.rect(s, 0.85, y + 1.05, 11.6, 0.02, BORDER)
        y += 1.38
    deck.text(s, 0.85, 6.15, 11.6, 0.5, [{"text": "H5： 損失は平均だけでなく SD・95% 信頼区間も併記する", "size": 21, "bold": True, "color": AMBER}])
    note(s, "仮説の2枚目です．H4はコードの構文についてです．事前学習モデルはチャット形式を学習していないため，同じプロンプトでは応答が空か非コードになり，"
            "構文正答率はほぼ0%になると予想しました．SFT と GRPO では学習内のコード指示，具体的には output テンプレート14件と SFT から抽出したコード課題60件で，"
            "高い構文正答率を示すと予想しました．一方，学習外の関数課題12件と未知語の output 6件では，学習内より構文正答率が低下するとしました．"
            "また，GRPO は算術の報酬だけで追加学習するため，コード生成の構文正答率は SFT と同程度かやや低下し，SFT データ内のタスク保持もわずかに悪化すると予想しました．"
            "H5はばらつきについてです．貪欲法の結果はシードに依存せず決定的です．温度1.0のサンプリングでは，シード間で正答率や構文正答率に数%から十数%のばらつきが生じ，"
            "短い答えの足し算より長いコード生成の方がばらつきやすいとしました．損失はデータ全体で決まるので平均は決定的ですが，窓ごとの損失にはばらつきがあるため，"
            "平均だけでなく標準偏差と95%信頼区間も併記すると決めました．")

    # =====================================================================
    # 6. 評価データ設計
    # =====================================================================
    s = deck.heading_slide("04 課題1｜設計", "評価セット：学習内と学習外を分ける")
    # 左パネル（学習内）
    deck.rect(s, 0.6, 1.8, 5.9, 4.0, LIGHT)
    deck.rect(s, 0.6, 1.8, 5.9, 0.12, BLUE)
    deck.text(s, 0.9, 2.0, 5.3, 0.55, [{"text": "学習内", "size": 28, "bold": True, "color": BLUE}])
    deck.text(s, 2.45, 2.08, 4.0, 0.45, [{"text": "学習データにある", "size": 20, "color": SLATE}])
    left_rows = [("81問", "足し算 i+j="), ("14件", "output テンプレート"), ("60件", "SFT のコード課題")]
    yy = 2.85
    for num, lab in left_rows:
        deck.text(s, 0.9, yy, 1.85, 0.75, [{"text": num, "size": 42, "bold": True, "color": NAVY}])
        deck.text(s, 2.8, yy + 0.1, 3.5, 0.7, [{"text": lab, "size": 23, "color": NAVY}], spacing=1.0)
        yy += 0.92
    # 右パネル（学習外）
    deck.rect(s, 6.85, 1.8, 5.9, 4.0, PALE_AMBER)
    deck.rect(s, 6.85, 1.8, 5.9, 0.12, AMBER)
    deck.text(s, 7.15, 2.0, 4.0, 0.55, [{"text": "学習外（OOD）", "size": 28, "bold": True, "color": AMBER}])
    deck.text(s, 10.45, 2.08, 2.15, 0.45, [{"text": "データにない", "size": 20, "color": SLATE}])
    right_rows = [("33問", "範囲外の足し算"), ("6件", "output ＋ 未知語"), ("12件", "未知の関数作成課題")]
    yy = 2.85
    for num, lab in right_rows:
        deck.text(s, 7.15, yy, 1.85, 0.75, [{"text": num, "size": 42, "bold": True, "color": NAVY}])
        deck.text(s, 9.05, yy + 0.1, 3.5, 0.7, [{"text": lab, "size": 23, "color": NAVY}], spacing=1.0)
        yy += 0.92
    deck.text(s, 0.6, 6.05, 12.15, 0.6, [{"text": "重要： 学習内の81問は SFT データそのもの。学習外は別途作った OOD セット。", "size": 22, "bold": True, "color": AMBER}])
    note(s, "OODの内訳：足し算33問は0を含む5問・10を含む18問・2桁/混合10問。コードOODはoutput未知語6件（jazz等、TinyCodes/SFTに出現0回）、関数課題12件（kebab_to_snake等、識別子・指示文の完全一致0、8-gram重複0）。"
            "ただし関数課題は語彙的に未見でも概念が近いもの（flatten_nested と SFT の flatten nested list）が含まれる点は限界として記載。"
            "件数の決め方を次の2枚で説明します。")

    # =====================================================================
    # 6.5 件数の決め方①（学習内）
    # =====================================================================
    s = deck.heading_slide("04 課題1｜設計：件数の決め方", "件数の決め方①：学習内はデータから一意に決まる")
    cards = [
        (0.8, 1.78, 5.8, 2.0, BLUE, "81問", 46, "足し算（学習内）", "9×9 の全組み合わせ\nSFT・GRPO と同一"),
        (6.75, 1.78, 5.8, 2.0, BLUE, "14件", 46, "output テンプレート", "SFT の output X\n全件を漏れなく計測"),
        (0.8, 3.95, 5.8, 2.0, SLATE, "10,458窓", 32, "TinyCodes 損失", "2.68M トークンの全窓\nSFT 1,092件も全数"),
        (6.75, 3.95, 5.8, 2.0, AMBER, "60件", 46, "SFT コード課題", "515件からシード抽出\n全件生成の8.6倍を回避"),
    ]
    for x, y, w, h, col, num, num_size, title, desc in cards:
        deck.rect(s, x, y, w, h, LIGHT)
        deck.rect(s, x, y, 0.12, h, col)
        deck.text(s, x + 0.22, y + 0.15, 2.0, 1.0, [{"text": num, "size": num_size, "bold": True, "color": col}])
        deck.text(s, x + 2.3, y + 0.15, 3.4, 0.5, [{"text": title, "size": 23, "bold": True, "color": NAVY}])
        deck.text(s, x + 2.3, y + 0.72, 3.4, 1.1, [{"text": desc, "size": 19, "color": SLATE}], spacing=1.05)
    deck.rect(s, 0.8, 6.12, 11.75, 0.58, PALE_AMBER)
    deck.text(s, 1.0, 6.17, 11.4, 0.5, [{"text": "全数が基本．抽出は 60 件のみ（515 件の 11.6%・1 件 ≈ 1.7pt）．", "size": 21, "bold": True, "color": NAVY}])
    note(s, "件数の決め方の1枚目です．学習内のセットは，データから一意に決まる全数を基本にしています．"
            "足し算81問は1から9の全組み合わせ9かける9で，SFTの81件・GRPOの81問と同一です．outputテンプレート14件はSFTにあるoutput指示の全件です．"
            "損失はTinyCodes約268万トークンを256トークンずつに区切った非重複の全10,458窓，SFTの対話損失は全1,092件です．"
            "このうち抽出なのはSFTコード課題60件だけで，足し算81件・output14件・Pythonとして不正な応答482件を除いた515件の母集団から，"
            "固定シード20261217で60件を選びました．母集団の11.6%で，全515件を生成するのに比べて約8.6倍の時間を避けつつ，"
            "学習内コードの保持とサンプリングのばらつきを見るのに十分な規模として60件にしています．1件あたり1.7ポイントの粒度です．")

    # =====================================================================
    # 6.6 件数の決め方②（学習外）
    # =====================================================================
    s = deck.heading_slide("04 課題1｜設計：件数の決め方", "件数の決め方②：学習外は軸ごとに割り当てる")
    # 左：足し算OOD 33問
    deck.rect(s, 0.7, 1.75, 6.6, 4.25, LIGHT)
    deck.rect(s, 0.7, 1.75, 6.6, 0.12, AMBER)
    deck.text(s, 0.95, 1.92, 6.1, 0.55, [{"text": "足し算（学習外） 33問", "size": 28, "bold": True, "color": AMBER}])
    rows = [
        ("5問", "0を含む（位置と端）", "0+0 / 0+1 / 0+9 / 1+0 / 9+0"),
        ("18問", "10を含む（左右の全数）", "10+1〜10+9 と 1+10〜9+10"),
        ("10問", "2桁・混合（代表例）", "10+10 / 25+17 / 99+1 / 13+8"),
    ]
    yy = 2.6
    for num, lab, desc in rows:
        deck.text(s, 0.95, yy, 1.85, 0.7, [{"text": num, "size": 36, "bold": True, "color": NAVY}])
        deck.text(s, 2.85, yy + 0.02, 4.25, 0.45, [{"text": lab, "size": 23, "bold": True, "color": NAVY}])
        deck.text(s, 2.85, yy + 0.47, 4.25, 0.4, [{"text": desc, "size": 19, "color": SLATE}])
        yy += 1.05
    # 右上：関数課題 12件
    deck.rect(s, 7.5, 1.75, 5.15, 2.05, PALE_BLUE)
    deck.rect(s, 7.5, 1.75, 5.15, 0.1, BLUE)
    deck.text(s, 7.72, 1.9, 4.7, 0.5, [{"text": "関数課題 12件", "size": 26, "bold": True, "color": BLUE}])
    deck.text(s, 7.72, 2.45, 4.7, 1.25, [
        {"text": "未出現の関数名 12 種", "size": 20, "bold": True, "color": NAVY, "space_after": 2},
        {"text": "文字列・図形・再帰など多様", "size": 19, "color": SLATE, "space_after": 2},
        {"text": "構文と指示追従を個別に確認", "size": 19, "color": SLATE},
    ], spacing=1.03)
    # 右下：未知語 output 6件
    deck.rect(s, 7.5, 3.95, 5.15, 2.05, PALE_AMBER)
    deck.rect(s, 7.5, 3.95, 5.15, 0.1, AMBER)
    deck.text(s, 7.72, 4.1, 4.7, 0.5, [{"text": "未知語 output 6件", "size": 26, "bold": True, "color": AMBER}])
    deck.text(s, 7.72, 4.65, 4.7, 1.25, [
        {"text": "jazz など 6 語に差し替え", "size": 20, "bold": True, "color": NAVY, "space_after": 2},
        {"text": "テンプレートは固定，語だけ未知", "size": 19, "color": SLATE, "space_after": 2},
        {"text": "語をそのままコピーできるか", "size": 19, "color": SLATE},
    ], spacing=1.03)
    deck.text(s, 0.7, 6.18, 11.95, 0.5, [{"text": "統計的検出力ではなく設計割当．小規模 OOD の限界は考察に明記．", "size": 21, "bold": True, "color": AMBER}])
    note(s, "件数の決め方の2枚目です．学習外は，比べたい軸が分かるように手で割り当てています．"
            "足し算33問は，0を含む5問，10を含む18問，2桁・混合10問の合計です．0は0+0，0+1，0+9，1+0，9+0で位置と端を押さえ，"
            "10は10+1から10+9と1+10から9+10で左右を全数にし，2桁・混合は繰り上がりや桁数の代表例を10問選びました．"
            "関数課題12件は，識別子と指示文が学習データに一度も出てこないことを確認した自作課題で，文字列変換，図形の面積，再帰など多様な12種を，構文と指示追従の両面で個別に確認するためです．"
            "未知語output 6件は，テンプレートを固定して語だけをjazzなど6語の未知語に差し替え，未知語をそのままコピーできるかを見る最小の仕掛けです．"
            "これらは統計的検出力の計算で決めた標本ではなく，比較したい軸を押さえる設計割当です．カテゴリ別の件数が小さいため推定の幅は大きくなり，その限界は考察に明記しています．")

    # =====================================================================
    # 7. 共通条件
    # =====================================================================
    s = deck.heading_slide("05 課題1｜設計", "3モデルに完全に同じ条件を課す")
    deck.rect(s, 0.7, 1.9, 6.9, 2.55, NAVY)
    deck.text(s, 1.0, 2.1, 6.3, 2.2, [
        {"text": "### Instruction:", "size": 24, "bold": True, "color": RGBColor(0x93, 0xC5, 0xFD), "space_after": 0},
        {"text": "{instruction}", "size": 24, "color": WHITE, "space_after": 0},
        {"text": "", "size": 18, "color": WHITE, "space_after": 0},
        {"text": "### Response:", "size": 24, "bold": True, "color": RGBColor(0x93, 0xC5, 0xFD), "space_after": 0},
    ], spacing=1.02)
    deck.text(s, 0.7, 4.55, 6.9, 0.5, [{"text": "プロンプト形式（3モデル共通）", "size": 22, "color": SLATE}])
    facts = [("生成", "貪欲法\n＋ 温度 1.0 × 5シード"), ("長さ上限", "足し算 16\nコード 128 トークン"), ("指標", "正答率・compile・NLL")]
    yy = 1.85
    for label, body in facts:
        deck.text(s, 8.0, yy, 4.6, 0.5, [{"text": label, "size": 27, "bold": True, "color": BLUE}])
        deck.text(s, 8.0, yy + 0.5, 4.65, 0.85, [{"text": body, "size": 22, "color": NAVY}], spacing=1.0)
        yy += 1.5
    deck.text(s, 0.7, 6.2, 11.9, 0.45, [{"text": "すべてのプロンプトで「プロンプト長＋上限 ≤ 256」を確認し、文脈の切り捨てなし", "size": 19, "color": SLATE}])
    note(s, "正答判定は応答中の最後の整数（正規表現）が答えと一致した割合。GRPOの報酬関数と同じ規則です。補助指標として厳密一致率・整数応答率・EOS率も記録。"
            "構文正答率は応答のコードを compile(...,'exec') に通して成功した割合。空応答は不正解として分母に含み、空応答率を別掲。サンプリングは各(プロンプト,シード)の直前に torch.manual_seed を設定。")

    # =====================================================================
    # 8. テスト・再現性
    # =====================================================================
    s = deck.heading_slide("06 課題1｜再現性", "30件のテストと環境の記録で、評価を信用できる形に")
    deck.big_number(s, 0.8, 1.9, 4.6, 2.2, "30/30", "単体テスト 全件成功", color=BLUE, number_size=96, label_size=28)
    deck.text(s, 0.8, 4.25, 4.7, 1.5, [
        {"text": "公式 generate と一致", "size": 22, "color": NAVY, "space_after": 4},
        {"text": "公式 SFTDataset と一致", "size": 22, "color": NAVY, "space_after": 4},
        {"text": "損失の手計算と一致", "size": 22, "color": NAVY},
    ], spacing=1.05)
    deck.text(s, 6.1, 1.95, 6.3, 0.5, [{"text": "記録とテスト", "size": 28, "bold": True, "color": BLUE}])
    deck.text(s, 6.1, 2.6, 6.4, 3.3, [
        {"text": "固定： シード 20261217・5シード", "size": 24, "color": NAVY, "space_after": 16},
        {"text": "保存： 設定・環境・SHA256・全生成", "size": 24, "color": NAVY, "space_after": 16},
        {"text": "分離： 班ごと／実行ごとのディレクトリ", "size": 24, "color": NAVY, "space_after": 16},
        {"text": "検査： OOD識別子の重複 0 件", "size": 24, "color": NAVY},
    ], spacing=1.05)
    deck.text(s, 0.8, 6.0, 11.9, 0.5, [{"text": "OS: Windows 11 ／ Python 3.12.3 ／ torch 2.9.1+cpu ／ git c9b6e2e", "size": 20, "color": SLATE}])
    note(s, "テスト30件：正答判定（最後の整数・厳密一致・空応答）、コード抽出とcompile、81問の完全性、OOD33問との重複なし、SFTデータとの一致、SHA256、リーク検査（識別子・指示文・8-gramが0）、"
            "公式SFTDataset._create_sampleとの一致、応答損失の手計算一致と右パディング不変性、TinyCodes窓損失の手計算一致、公式generateとの一致（貪欲・同一シード）、固定シード再現性、統計（Wilson CI・不偏SD・bootstrap）。"
            "環境：Windows 11、Python 3.12.3、torch 2.9.1+cpu（課題1はCPU推論、約14分）、git base commit c9b6e2e。")

    # =====================================================================
    # 9. TinyCodes 損失
    # =====================================================================
    t = {m: m1["models"][m]["tinycodes_loss"] for m in ["pretrain", "sft", "grpo"]}
    s = deck.heading_slide("07 課題1｜結果1 損失", "追加学習でコードの損失は約3.6倍に")
    deck.picture(s, ASSETS / "sf_fig_tinycodes.png", 0.45, 1.75, 7.7, 4.9)
    for i, (m, name, col) in enumerate([("pretrain", "事前学習", SLATE), ("sft", "SFT", BLUE), ("grpo", "GRPO", AMBER)]):
        y = 1.9 + i * 1.42
        deck.text(s, 8.45, y, 4.3, 1.25, [
            {"text": f"{t[m]['nll_nats_per_token']:.3f}", "size": 46, "bold": True, "color": col, "space_after": 0},
            {"text": name, "size": 24, "color": NAVY},
        ], spacing=1.0)
    deck.text(s, 8.45, 6.05, 4.3, 0.5, [{"text": "NLL (nats/token)・PPL 1.57→5.00→5.18", "size": 18, "color": SLATE}])
    note(s, "TinyCodes の非重複256トークン窓すべて（10,458窓・2,677,248トークン）で平均NLL。pretrain 0.4494（PPL1.57）→ SFT 1.6089（PPL5.00）→ GRPO 1.6455（PPL5.18）。"
            "窓間SDは 0.064 / 0.286 / 0.288、bootstrap 95%CI は3モデルで重なりません（pretrain [0.448,0.451], SFT [1.604,1.614], GRPO [1.640,1.651]）。"
            "ただしpretrainはTinyCodes全件で学習済みなので、これは学習分布上の損失であり真の汎化損失ではありません。")

    # =====================================================================
    # 10. 応答損失（足し算 学習内 vs 学習外）
    # =====================================================================
    s = deck.heading_slide("07 課題1｜結果2 損失", "学習外の正解には確率を置けない")
    deck.picture(s, ASSETS / "sf_fig_response_ood.png", 0.45, 1.75, 7.7, 4.9)
    lv = lambda m, st: m1["models"][m]["loss_sets"][st]["pooled_nll_nats_per_token"]
    deck.text(s, 8.4, 1.9, 4.4, 0.5, [{"text": "応答損失（81問→33問）", "size": 24, "bold": True, "color": NAVY}])
    deck.text(s, 8.4, 2.65, 4.4, 1.2, [
        {"text": f"SFT  {lv('sft','addition_in81'):.2f} → {lv('sft','addition_ood'):.2f}", "size": 28, "bold": True, "color": BLUE},
        {"text": f"GRPO {lv('grpo','addition_in81'):.2f} → {lv('grpo','addition_ood'):.2f}", "size": 28, "bold": True, "color": AMBER},
    ], spacing=1.2, space_after=8)
    deck.text(s, 8.4, 4.35, 4.4, 1.4, [{"text": "GRPO は SFT より\n+2.24 悪化", "size": 30, "bold": True, "color": AMBER}], spacing=1.05)
    deck.text(s, 8.4, 6.0, 4.4, 0.5, [{"text": "正解トークンへの教師強制NLL", "size": 18, "color": SLATE}])
    note(s, "プロンプトは -100 マスクし、応答トークン（EOS含む）の平均NLL。SFT：81問 0.407 → 33問 3.166。GRPO：81問 0.459 → 33問 5.403。pretrainは 81問 9.037・33問 8.240。"
            "GRPOは81問でも項目間SDが0.963（SFT 0.279）と大きく、一部に極端に自信を持つ分布。OODでは正解に確率を置けていない。")

    # =====================================================================
    # 11. 足し算81問（学習内） big numbers
    # =====================================================================
    s = deck.heading_slide("07 課題1｜結果3 足し算（学習内）", "81問は学習データそのもの — それでも SFT は 54%")
    ag = lambda m: m1["models"][m]["addition"]["addition_in81"]["greedy"]
    asm = lambda m: m1["models"][m]["addition"]["addition_in81"]["sampled"]
    cols = [("pretrain", "事前学習", SLATE), ("sft", "SFT", BLUE), ("grpo", "GRPO", AMBER)]
    for i, (m, name, col) in enumerate(cols):
        x = 0.7 + i * 4.0
        deck.text(s, x, 1.85, 3.8, 0.6, [{"text": name, "size": 30, "bold": True, "color": col}])
        deck.text(s, x, 2.5, 3.8, 1.25, [{"text": f"{ag(m)['correct']}/81", "size": 78, "bold": True, "color": NAVY}])
        deck.text(s, x, 3.95, 3.7, 1.4, [
            {"text": f"貪欲法 {pct(ag(m)['accuracy'])}", "size": 24, "color": NAVY, "space_after": 4},
            {"text": f"T=1.0  {pct(asm(m)['accuracy_mean'])} ± {pct(asm(m)['accuracy_sd'])}", "size": 22, "color": SLATE},
        ], spacing=1.08)
    deck.text(s, 0.8, 5.85, 11.8, 0.6, [{"text": "同じ81問を学習しても、SFT は半分、GRPO でようやく 8 割", "size": 27, "bold": True, "color": NAVY}])
    note(s, "いずれも学習対象（SFTの81件、GRPOの学習プロンプト）。pretrain は EOS率95.1%でほぼ空応答。SFTは全問で整数のみの応答・厳密一致率54.3%、GRPOは82.7%。"
            "SFTの誤り37問のうち29問をGRPOが修正したが、SFTで正しかった6問を新たに誤答にし、共通の誤答8問が残る。GRPOの誤答14問中13問は答えとの差が±1。")

    # =====================================================================
    # 12. 足し算33問（学習外） dark
    # =====================================================================
    s = deck.heading_slide("07 課題1｜結果4 足し算（学習外）", "学習外は 0/33 — 正答率は汎化を測っていない")
    deck.text(s, 0.8, 1.72, 5.2, 1.7, [{"text": "0/33", "size": 112, "bold": True, "color": AMBER}])
    deck.text(s, 0.85, 3.55, 5.0, 0.5, [{"text": "SFT・GRPO の貪欲法正答数", "size": 22, "color": SLATE}])
    deck.text(s, 6.0, 1.95, 6.6, 2.8, [
        {"text": "SFT： 44/81 → 0/33", "size": 32, "bold": True, "color": NAVY, "space_after": 14},
        {"text": "GRPO： 67/81 → 0/33", "size": 32, "bold": True, "color": NAVY, "space_after": 14},
        {"text": "（pretrain の 1/33 は偶然一致）", "size": 20, "color": SLATE},
    ], spacing=1.05)
    deck.text(s, 0.8, 4.75, 11.8, 0.75, [{"text": "整数は出せる（SFT 100%・GRPO 97%）が，値は合わない", "size": 29, "bold": True, "color": AMBER}])
    deck.text(s, 0.8, 5.65, 11.8, 0.7, [{"text": "例） 0+1= → 2， 10+7= → 13（SFT） ／ 0+9= → 18， 1+10= → 8（GRPO）", "size": 22, "color": SLATE}])
    note(s, "学習外33問：0を含む5問・10を含む18問・2桁/混合10問。SFT・GRPOは3カテゴリすべて貪欲法0問、サンプリングも全シード0%。"
            "応答形式は保たれ（整数応答率 SFT 33/33、GRPO 32/33、残り1件は0+0=への通常会話文）、値は学習済みの小数の答え（2,10,11,13等）へ崩れる。"
            "GRPOは10+1=と1+10=が同じ8になるなど対称的な誤答。応答損失もSFT 0.41→3.17、GRPO 0.46→5.40と悪化。")

    # =====================================================================
    # 13. コード構文（学習内）
    # =====================================================================
    s = deck.heading_slide("07 課題1｜結果5 コード構文（学習内）", "学習内コードの構文は SFT/GRPO で 100%")
    deck.picture(s, ASSETS / "sf_fig_code_indist.png", 0.45, 1.75, 7.7, 4.9)
    cg = lambda m, st: m1["models"][m]["code"][st]["greedy"]
    deck.text(s, 8.45, 1.95, 4.4, 0.5, [{"text": "構文正答率（貪欲法）", "size": 24, "bold": True, "color": NAVY}])
    deck.text(s, 8.45, 2.7, 4.4, 1.2, [
        {"text": "7% → 100%", "size": 40, "bold": True, "color": BLUE, "space_after": 0},
        {"text": "output 14件", "size": 22, "color": SLATE},
    ], spacing=1.0)
    deck.text(s, 8.45, 4.15, 4.4, 1.2, [
        {"text": "38% → 100%", "size": 40, "bold": True, "color": AMBER, "space_after": 0},
        {"text": "コード課題 60件", "size": 22, "color": SLATE},
    ], spacing=1.0)
    deck.text(s, 8.45, 5.6, 4.4, 0.8, [{"text": "学習内は完全に習得", "size": 21, "color": NAVY}], spacing=1.0)
    note(s, "output 14件：pretrain 1/14（7.1%、空応答13/14、EOS100%）に対し SFT・GRPO は14/14・完全一致も14/14（T=1.0でも100%）。"
            "コード60件：pretrain 23/60（38.3%、空20件）、SFT・GRPOは60/60（完全一致は47/60・48/60、T=1.0の構文99.3%・99.7%）。SFT・GRPOの学習内はほぼ完全。")

    # =====================================================================
    # 14. コード構文（学習外の落とし穴）
    # =====================================================================
    s = deck.heading_slide("07 課題1｜結果6 コード構文（学習外）", "構文が通っても、課題に答えているとは限らない")
    deck.picture(s, ASSETS / "sf_fig_syntax_vs_task.png", 0.45, 1.75, 7.7, 4.9)
    deck.text(s, 8.35, 1.95, 4.5, 0.5, [{"text": "学習外 関数課題 12件（貪欲法）", "size": 21, "bold": True, "color": NAVY}])
    deck.text(s, 8.35, 2.65, 4.5, 2.1, [
        {"text": "構文OK： 7/12", "size": 30, "bold": True, "color": SLATE, "space_after": 8},
        {"text": "課題に応えた： 1/12", "size": 30, "bold": True, "color": AMBER, "space_after": 8},
    ], spacing=1.05)
    deck.text(s, 8.35, 4.65, 4.5, 1.05, [{"text": "未知語 output は\n構文 6/6・正しい語 0/6", "size": 23, "color": NAVY}], spacing=1.05)
    deck.text(s, 8.35, 6.0, 4.5, 0.5, [{"text": "構文正答率だけでは不十分", "size": 21, "bold": True, "color": AMBER}])
    note(s, "学習外関数12件：構文が通るのは pretrain 8/12・SFT 7/12・GRPO 7/12 ですが、構文OKかつ対象関数名を含むのは pretrain 0/12・SFT 1/12・GRPO 1/12（flatten_nestedのみ）。"
            "例：kebab_to_snake に対して SFT は def factorial_iter(n) を返す、collatz_steps に def count_words(s) を返すなど、構文は正しいが課題と無関係なコードが多い。"
            "未知語 output 6件は SFT/GRPO とも構文 6/6・T=1.0 100%ですが、print('ze') 等で正しい語を含む応答は0/6・完全一致0/6。"
            "またpretrainはoutput14件で空応答13/14（7.1%）ですが関数課題文ではTinyCodes風コードを生成し構文8/12——構文率は指示追従を測りません。")

    # =====================================================================
    # 15. ばらつき
    # =====================================================================
    s = deck.heading_slide("07 課題1｜結果7 ばらつき", "GRPO は正答率を上げ、サンプリングも安定させた")
    deck.picture(s, ASSETS / "sf_fig_variability.png", 0.45, 1.75, 7.7, 4.9)
    deck.text(s, 8.4, 1.9, 4.4, 0.5, [{"text": "足し算81問・温度1.0・5シード", "size": 20, "color": SLATE}])
    deck.text(s, 8.4, 2.45, 4.4, 1.2, [
        {"text": "SD 5.7pt → 0.6pt", "size": 33, "bold": True, "color": AMBER},
    ])
    deck.text(s, 8.4, 3.75, 4.4, 2.1, [
        {"text": "SFT： 45/81 問の正誤が変化", "size": 20, "color": NAVY, "space_after": 8},
        {"text": "GRPO： 変化は 1/81 問だけ", "size": 20, "color": NAVY, "space_after": 8},
    ], spacing=1.05)
    deck.text(s, 8.4, 6.1, 4.4, 0.5, [{"text": "貪欲法は再現性テストで決定的を確認", "size": 18, "color": SLATE}])
    note(s, "温度1.0の5シード（20261217〜20261221）。SFT 49.4%±5.7%（範囲43.2–54.3）、GRPO 83.0%±0.6%（82.7–84.0）。"
            "問題単位ではSFTは常に正解20・常に誤答16・変化45問、GRPOは常に正解67・常に誤答13・変化1問（4+4のみ）。GRPOは誤答も確定的な少数の問題に集約。"
            "なおコードのばらつきは学習内では小さく（SFT/GRPOの構文SD 0.7–0.9pt）、関数OODとpretrainで大きい（SD 12.6–32.0pt）。")

    # =====================================================================
    # 16. 課題1まとめ
    # =====================================================================
    s = deck.heading_slide("08 課題1｜まとめ", "3モデルは、それぞれ別のものを得意とする")
    cols = [
        (SLATE, "事前学習", "コードは得意", "指示形式は分からない", "output 14件で空応答13"),
        (BLUE, "SFT", "形式と学習内を獲得", "学習内コード 100%", "81問 54%・忘却あり"),
        (AMBER, "GRPO", "学習81問を改善", "54% → 83%・SD 0.6pt", "学習外は 0/33 のまま"),
    ]
    for i, (col, title, claim, l2, l3) in enumerate(cols):
        x = 0.75 + i * 4.05
        deck.rect(s, x, 1.85, 3.85, 0.14, col)
        deck.text(s, x, 2.15, 3.8, 0.6, [{"text": title, "size": 32, "bold": True, "color": col}])
        deck.text(s, x, 2.95, 3.8, 0.6, [{"text": claim, "size": 26, "bold": True, "color": NAVY}])
        deck.text(s, x, 3.75, 3.7, 1.8, [
            {"text": l2, "size": 22, "color": NAVY, "space_after": 8},
            {"text": l3, "size": 22, "color": SLATE},
        ], spacing=1.05)
    deck.text(s, 0.8, 5.95, 11.8, 0.6, [{"text": "強くなるのは、学習した範囲だけ", "size": 30, "bold": True, "color": NAVY}])
    note(s, "課題1のまとめ。事前学習はコード言語モデルとしては優秀（TinyCodes NLL 0.449、関数OODの正解コードへの損失1.96）ですが、チャット形式を知らず、output14件で13件が空応答。"
            "SFTは形式を獲得し学習内コードは100%・完全一致も多いですが、81問は44/81、学習外33問は0/33、TinyCodes NLLは1.609に悪化。"
            "GRPOは学習81問を67/81に改善しサンプリングSDも0.6ptに安定させましたが、学習外33問は0/33のまま、OOD応答損失はSFTより悪化しました。")

    # =====================================================================
    # 22. まとめ
    # =====================================================================
    s = deck.statement_slide("09 ｜ まとめ", ["学習は記憶を作るが，", "汎化は作らない"], body=[
        {"text": "① 81問の正答率は「学習内記憶」の指標", "size": 28, "color": NAVY, "space_after": 16},
        {"text": "② 足し算33問は 0/33・関数OODは 1/12", "size": 28, "color": NAVY, "space_after": 16},
        {"text": "③ 評価は「学習していない問題」で行う", "size": 28, "bold": True, "color": AMBER, "space_after": 0},
    ])
    note(s, "まとめです．課題1から言えることは3つあります．1つ目は，足し算81問の正答率は足し算の能力ではなく，"
            "学習データ内の記憶を測っているという点です．2つ目は，学習外の足し算33問は0/33，関数課題12件では構文が通っても"
            "課題に答えられたのは1件だけで，強くなるのは学習した範囲に限られるという点です．3つ目は，評価は必ず学習していない"
            "問題で行うべきだという点です．学習で解けるようになることと，初めての問題を解けることは別だということを確認しました．")

    # =====================================================================
    # 23. 限界と今後
    # =====================================================================
    s = deck.heading_slide("10 限界と今後", "次の一歩：評価を汎化へ開く")
    deck.text(s, 0.8, 1.85, 11.9, 3.9, [
        {"text": "限界： 小規模なOODセット・意味的正しさは未評価・OODは語彙的に未見", "size": 25, "color": NAVY, "space_after": 16},
        {"text": "打ち手1： 実行テストと概念レベルのOODで評価する", "size": 25, "color": NAVY, "space_after": 16},
        {"text": "打ち手2： より大きなOODセット・複数プロンプトで追試する", "size": 25, "color": NAVY, "space_after": 16},
    ], spacing=1.08)
    deck.text(s, 0.8, 5.85, 11.9, 0.7, [{"text": "次の検証： 評価セットを大きくしても同じ傾向が再現するか", "size": 24, "bold": True, "color": AMBER}])
    note(s, "最後に限界と今後の課題です．限界としては，OODのセットが足し算33問・コード12件と6件で小規模であること，"
            "コードの意味的な正しさはまだ評価していないこと，OODのコードは語彙的には未見でも概念が近いものを含んでいることがあります．"
            "また，公開モデルは学習データ全体で学習済みなので，真の未見分割は作れていません．"
            "今後は，実行テストと概念レベルのOODで評価すること，より大きなOODセットと複数のプロンプト形式で追試することが課題です．")

    # =====================================================================
    # 24. 付録：成果物・再現・担当・AI
    # =====================================================================
    s = deck.heading_slide("付録", "成果物と再現情報")
    deck.text(s, 0.8, 1.75, 11.8, 0.9, [
        {"text": "GitHub: github.com/Makoto-O-holo/", "size": 21, "bold": True, "color": BLUE, "space_after": 0},
        {"text": "deep-learning-from-scratch-6/tree/main/experiments", "size": 21, "bold": True, "color": BLUE, "space_after": 0},
    ], spacing=1.02)
    deck.text(s, 0.8, 2.85, 6.0, 3.4, [
        {"text": "課題1 提出物", "size": 23, "bold": True, "color": BLUE, "space_after": 2},
        {"text": "slides_design.pdf ／ result_tables.xlsx", "size": 19, "color": NAVY, "space_after": 12},
        {"text": "実験コード", "size": 23, "bold": True, "color": BLUE, "space_after": 2},
        {"text": "experiments/src ／ tests ／ data", "size": 19, "color": NAVY, "space_after": 12},
        {"text": "記録・設定", "size": 23, "bold": True, "color": SLATE, "space_after": 2},
        {"text": "設定・環境・SHA256・全生成を保存", "size": 19, "color": NAVY},
    ], spacing=1.04)
    deck.text(s, 7.0, 2.85, 5.75, 3.5, [
        {"text": "テスト： 30件すべて成功", "size": 20, "color": NAVY, "space_after": 0},
        {"text": "（公式 generate・損失手計算と一致）", "size": 20, "color": NAVY, "space_after": 10},
        {"text": "環境： Windows 11・CPU 推論 約14分", "size": 20, "color": NAVY, "space_after": 0},
        {"text": "Python 3.12.3・torch 2.9.1+cpu", "size": 20, "color": NAVY, "space_after": 10},
        {"text": "担当： 設計・実装・実行・解析・資料作成", "size": 20, "color": NAVY, "space_after": 0},
        {"text": "（1名・仮表記）", "size": 20, "color": NAVY, "space_after": 10},
        {"text": "AI 利用： Claude Code（実装・テスト等）", "size": 20, "color": NAVY, "space_after": 0},
        {"text": "生成コードはテスト30件で確認済み", "size": 20, "color": NAVY},
    ], spacing=1.04)
    note(s, "付録として成果物と再現情報をまとめています．実験コードはGitHubのリポジトリに置いており，課題1の発表資料と結果の表を提出します．"
            "テストは30件すべて成功しています．実行環境は Windows 11，Python 3.12.3，torch 2.9.1+cpu の CPU 推論で，推論は約14分，シードは20261217に固定しています．"
            "設定・環境・SHA256・全生成結果を実行ごとに保存しています．担当は1名で実施しており，AI は Claude Code を実装・テスト・文書作成に利用し，生成コードは30件のテストで確認しています．"
            "以上で発表を終わります．ありがとうございました．")

    # =====================================================================
    # 発表者ノート：口頭原稿＋新規語句の一行解説（全スライドに設定）
    # =====================================================================
    from speaker_notes_task1 import SPEAKER_NOTES, format_note
    slides = list(deck.prs.slides)
    assert len(slides) == len(SPEAKER_NOTES) == 23, (len(slides), len(SPEAKER_NOTES))
    for sl, entry in zip(slides, SPEAKER_NOTES):
        deck.notes(sl, format_note(entry))

    out = ROOT / "experiments" / "report" / "slides_design.pptx"
    deck.save(out)
    print("saved", out, "slides:", len(deck.prs.slides))


if __name__ == "__main__":
    build()
