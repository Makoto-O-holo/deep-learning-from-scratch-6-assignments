"""用語解説＋今回の課題のやさしい解説（個人用資料）の HTML を生成する。

入力: 課題1 metrics.json、課題2 summary_experiment2.json（あれば数値を反映）
出力: experiments/report/glossary_personal.html
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
import common as C  # noqa: E402

RUN1 = ROOT / "experiments" / "results" / "group1" / "main_20261217"
EXP2_SUMMARY = ROOT / "experiments" / "experiment2" / "results" / "summary_experiment2.json"
REPORT = ROOT / "experiments" / "report"
REPO = "https://github.com/Makoto-O-holo/deep-learning-from-scratch-6"


def esc(x):
    return html.escape(str(x))


def table(headers, rows, widths=None, caption=None):
    style = ' style="table-layout:fixed"' if widths else ""
    out = [f"<table{style}>"]
    if widths:
        out.append("<colgroup>" + "".join(f'<col style="width:{w}%">' for w in widths) + "</colgroup>")
    out.append("<thead><tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f'<td>{c}</td>' for c in r) + "</tr>")
    out.append("</tbody></table>")
    if caption:
        out.append(f'<div class="tbl-note">{caption}</div>')
    return "\n".join(out)


def main():
    m1 = json.loads((RUN1 / "metrics.json").read_text(encoding="utf-8"))
    s2 = json.loads(EXP2_SUMMARY.read_text(encoding="utf-8")) if EXP2_SUMMARY.exists() else None
    css = (ROOT / "experiments" / "src" / "report.css").read_text(encoding="utf-8")
    extra_css = """
    body { font-size: 10.4pt; line-height: 1.78; }
    h1 { font-size: 17pt; break-before: auto; margin-top: 22px; }
    h1.newpage { break-before: page; }
    h2 { font-size: 13pt; color: #0f172a; }
    h3 { font-size: 11.2pt; color: #b45309; margin: 14px 0 4px; }
    .term { font-weight: 700; color: #1e3a8a; }
    .en { color: #64748b; font-weight: 400; font-size: 9.2pt; }
    .glossary dt { font-weight: 700; color: #1e3a8a; margin-top: 8px; font-size: 10.6pt; }
    .glossary dd { margin: 1px 0 4px 1.4em; }
    .qa { border-left: 4px solid #1d4ed8; padding: 6px 12px; margin: 8px 0; background: #f8fafc; break-inside: avoid; }
    .qa .q { font-weight: 700; color: #0f172a; }
    .qa .a { margin-top: 2px; }
    .memo { background: #fffbeb; border: 1px solid #fde68a; border-radius: 6px; padding: 8px 12px; margin: 8px 0; font-size: 9.6pt; }
    .big { font-size: 12pt; font-weight: 700; color: #b45309; }
    """
    t1 = {m: m1["models"][m]["tinycodes_loss"]["nll_nats_per_token"] for m in ["pretrain", "sft", "grpo"]}
    ag = lambda m, st="addition_in81": m1["models"][m]["addition"][st]["greedy"]
    asm = lambda m, st="addition_in81": m1["models"][m]["addition"][st]["sampled"]
    cg = lambda m, st: m1["models"][m]["code"][st]["greedy"]

    # ---- 課題2の数値（あれば） ----
    if s2:
        ma = s2["main_aggregate"]
        sft_tr = 100 * ma["sft"]["train66"]["greedy_accuracy"]["mean"]
        grpo_tr = 100 * ma["grpo_official"]["train66"]["greedy_accuracy"]["mean"]
        sft_ev = ma["sft"]["eval15"]["greedy_accuracy"]["mean"] * 15
        grpo_ev = ma["grpo_official"]["eval15"]["greedy_accuracy"]["mean"] * 15
        sft_ev_pct = 100 * ma["sft"]["eval15"]["greedy_accuracy"]["mean"]
        grpo_ev_pct = 100 * ma["grpo_official"]["eval15"]["greedy_accuracy"]["mean"]
        ex = s2["extension"]
        fo = ex.get("format_only", {}).get("_aggregate")
        off = ex.get("official", {}).get("_aggregate")
        ext_summary = f"""
<ul>
<li><b>学習 66 問（学習した問題）</b>: SFT 直後 <b>{sft_tr:.1f}%</b> → GRPO 後 <b>{grpo_tr:.1f}%</b>（+{grpo_tr-sft_tr:.1f} ポイント）。</li>
<li><b>評価 15 問（学習していない問題）</b>: SFT 直後 <b>{sft_ev:.1f}/15（{sft_ev_pct:.1f}%）</b> → GRPO 後 <b>{grpo_ev:.1f}/15（{grpo_ev_pct:.1f}%）</b>。ほぼ変わらない。</li>
<li><b>拡張（報酬関数を format_only に）</b>: 学習報酬 <b>{100*fo['reward_last50_mean']['mean']:.0f}%</b> なのに、真の正答率（学習ロールアウト）は <b>{100*fo['rollout_accuracy_last50_mean']['mean']:.0f}%</b>、学習66問の貪欲法正答率 <b>{100*fo['train66_greedy_accuracy']['mean']:.0f}%</b>（official は報酬 {100*off['reward_last50_mean']['mean']:.0f}%・真の正答率 {100*off['rollout_accuracy_last50_mean']['mean']:.0f}%）。</li>
</ul>"""
        exp2_numbers = f"評価 15 問：SFT 直後 {sft_ev:.1f}/15 → GRPO 後 {grpo_ev:.1f}/15（3 学習シード平均）"
    else:
        ext_summary = "<p>（課題2の結果は experiments/experiment2/results/summary_experiment2.json を参照）</p>"
        exp2_numbers = "（課題2の結果は experiment2 の集計ファイルを参照）"

    body = f"""
<div class="cover">
  <div class="tag">個人用メモ ｜ ソフトウェア工学特論 課題1・課題2</div>
  <div class="title">用語解説と、<br>今回の課題のやさしい解説</div>
  <div class="subtitle">CodeBot 3モデル比較（課題1）と GRPO の汎化検証（課題2）を、<br>専門用語に不安がある状態でも説明できるように整理した個人用資料。</div>
  <table>
    <tr><td class="k">作成年月日</td><td>2026年12月22日</td></tr>
    <tr><td class="k">対象</td><td>課題1（CodeBot のモデル比較）／課題2（GRPO の汎化の検証）</td></tr>
    <tr><td class="k">使い方</td><td>第1章で全体像 → 第2章で用語 → 第3〜4章で結果の読み解き → 第5章のQ&amp;Aで口頭試問対策。</td></tr>
    <tr><td class="k">数値の出典</td><td><span class="mono">results/group1/main_20261217/metrics.json</span>、<span class="mono">experiment2/results/summary_experiment2.json</span></td></tr>
  </table>
</div>

<h1 class="newpage">1. 今回の課題は何をしていたのか（まず全体像）</h1>
<h2>1.1 課題1：CodeBot 3モデルを同じ条件でテストする</h2>
<p>CodeBot は、教科書の3章で作る小さな言語モデル（GPT）です。同じ設計のモデルが、次の3段階で学習されています。</p>
{table(["モデル", "何を学習したか", "ひとことで言うと"], [
    ["事前学習（pretrain）", "TinyCodes（Python コード集）2,677,398 トークンで「次の単語」を予測する学習を 20,000 回", "コードの続きは得意。でも「指示に答える形式」は知らない"],
    ["SFT", "対話データ 1,092 件（指示と応答）で追加学習を 500 回。うち 81 件は「i+j=」の足し算と答え", "指示に答える形式を覚える。学習データに強く、学習外は苦手"],
    ["GRPO", "足し算 81 問（i+j=）に正しく答えられたら報酬をあげる強化学習を 500 回", "学習した 81 問はさらに正答できるように。でも範囲外はそのまま"],
], widths=[18, 52, 30])}
<p>テストは3つの観点で行いました。<b>①損失</b>（次の単語をどれだけ当てられるか）、<b>②足し算の正答率</b>、<b>③生成コードの構文の正しさ</b>（Python として文法が正しいか）。さらに、学習データに含まれる問題（<b>学習内</b>）と、含まれない問題（<b>学習外</b>）に分けて測りました。</p>
<div class="callout warn"><div class="h">課題1のいちばん大事な発見</div>
足し算 81 問の正答率は「足し算ができるか」ではなく「<b>学習データに含まれる 81 問をどれだけ覚えたか（＋GRPO でどれだけ報酬に合わせたか）</b>」を測っていました。なぜなら、81 問は SFT の学習データに答え付きで入っており、GRPO の学習プロンプトでもあるからです。実際、学習内 81 問は SFT 54.3%・GRPO 82.7% でしたが、<b>学習外の足し算 33 問は SFT 0/33・GRPO 0/33</b> でした。またコードでは、<b>構文が通っても課題に答えているとは限らない</b>（学習外の関数課題 12 件で、構文 OK かつ課題に応えたのは 12 件中 1 件）ことも分かりました。</div>

<h2>1.2 課題2：GRPO は「学習していない問題」にも効くのか？</h2>
<p>課題1の GRPO は 81 問すべてで学習していたので、「学習していない問題にも効くか」は分かりません。そこで 81 問を<b>学習用 66 問</b>と<b>評価用 15 問</b>に分け、評価用 15 問を SFT データと GRPO の報酬から完全に外して、SFT と GRPO をやり直しました。評価 15 問は「答えの和」で層化して選び、繰り上がりなし 7 問・あり 8 問が含まれるようにしています。</p>
<div class="callout ok"><div class="h">課題2のいちばん大事な発見</div>
{exp2_numbers}。学習 66 問は大きく伸びましたが、<b>学習していない評価 15 問はほとんど伸びませんでした</b>。GRPO は「学習した問題の答え合わせ」を強化するが、未見の足し算問題に汎化するわけではない、という結果です。拡張実験では、報酬を「整数を 1 つでも含めば 1」という形式だけの基準にすると、<b>報酬はほぼ 100% なのに正解率は低いまま</b>という <b>specification gaming（報酬ハッキング）</b>が起きました。</div>

<h1 class="newpage">2. 用語集（カテゴリ別）</h1>
<h2>2.1 モデルと学習の用語</h2>
<div class="glossary">
<dt>言語モデル（LLM）<span class="en"> language model</span></dt>
<dd>文章を「トークン」という小さな単位の列として扱い、「次に来るトークンの確率」を予測するモデル。CodeBot は 11,121,640 個のパラメータを持つ小さな GPT で、文脈長は 256 トークン。</dd>
<dt>トークン / トークナイザ / BPE<span class="en"> token / tokenizer / Byte Pair Encoding</span></dt>
<dd>モデルが文字列を数値列に変換する仕組み。CodeBot のトークナイザはまず UTF-8 のバイト列（0〜255）にし、頻出するバイトの隣り合うペアを 743 回結合して語彙を 1000 個にしたもの（BPE）。終端を表す特別なトークン <span class="mono">&lt;|endoftext|&gt;</span> の ID は 999。同じ文字列でも分け方が決まっているので、プロンプトと応答の境界はトークン列で正確に扱える。</dd>
<dt>GPT / Transformer / 自己注意（self-attention）</dt>
<dd>現在の LLM の基本構造。各トークンが「前のトークンのどれをどれだけ見るか」を計算する自己注意（Attention）と、位置ごとの変換（FFN）を層（CodeBot は 6 層）重ねる。未来のトークンは見えないようにする「因果マスク」を使う（だから「次を予測」する学習ができる）。</dd>
<dt>埋め込み / 位置埋め込み<span class="en"> embedding / positional embedding</span></dt>
<dd>トークン ID をベクトル（CodeBot は 384 次元）に変換する表。位置埋め込みは「文の何番目か」を表すベクトルで、足し合わせて使う。</dd>
<dt>交差エントロピー損失 / NLL / PPL<span class="en"> cross-entropy loss / negative log-likelihood / perplexity</span></dt>
<dd>「正解の次のトークンに、モデルがどれだけ高い確率を割り当てたか」を測る指標。正解に高い確率を出せば損失は 0 に近づき、低ければ大きくなる。平均損失 NLL は nats/token の単位。PPL（パープレキシティ）は exp(NLL) で「迷いの大きさ」を表す（小さいほど良い）。課題1の TinyCodes 損失は pretrain 0.449（PPL 1.57）→ SFT 1.609（PPL 5.00）→ GRPO 1.646（PPL 5.18）。</dd>
<dt>教師強制（teacher forcing） / マスク</dt>
<dd>評価でモデルに「正解の文」を渡して、各位置で「次の正解トークン」にどれだけ確率を置いたかを測る方法。プロンプト部分は損失を計算しないようラベルを −100 にマスクする（CodeBot の SFT の学習と同じ形式）。</dd>
<dt>事前学習（pretraining）</dt>
<dd>大量のテキストで「次のトークンを当てる」学習をすること。CodeBot は TinyCodes（Python コード集）で学習し、コードの続きを生成する力と終端トークンの使い方を学んだ。この段階では「指示に従う形式」は教えていない。</dd>
<dt>SFT（Supervised Fine-Tuning、教師あり微調整）</dt>
<dd>「指示 → 望ましい応答」のペアで追加学習すること。CodeBot は 1,092 件の対話データで学習し、<span class="mono">### Instruction:</span> / <span class="mono">### Response:</span> の形式で答えることを覚えた。ただし学習データ外への汎化は弱く、コード言語モデルとしての損失は悪化（破滅的忘却）。</dd>
<dt>破滅的忘却（catastrophic forgetting）</dt>
<dd>新しいデータ（ここでは対話や算術）を学習することで、以前に学習した能力（コード言語モデルとしての予測）が失われる現象。TinyCodes NLL が pretrain 0.449 → SFT 1.609 → GRPO 1.646 と悪化したこと。</dd>
<dt>チャットテンプレート / 特殊トークン / EOS</dt>
<dd>3 モデル共通のプロンプト形式：<span class="mono">### Instruction:\n{{instruction}}\n\n### Response:\n</span>。応答の終わりには終端トークン（EOS、ID 999）を生成して止まる約束。pretrain はこの形式を学習していないため、短い指示では終端トークンを即座に出しやすい。</dd>
<dt>GRPO（Group Relative Policy Optimization）</dt>
<dd>強化学習（RL）で言語モデルを調整する方法の一つ。各プロンプトに対してグループ（CodeBot では 8 個）の応答をサンプリングし、それぞれに報酬（正解なら 1、間違いなら 0）を与える。報酬の「グループ内平均との差」を advantage として、正解した応答の確率を上げ、間違えた応答の確率を下げるようにモデルを更新する。価値関数（critic）を持たず、グループ内の相対評価だけで学習するのが特徴。</dd>
<dt>報酬（reward） / 報酬関数</dt>
<dd>強化学習で「その応答はどれだけ良かったか」を数値で表すもの。CodeBot の公式の報酬は「<b>応答の中の最後の整数が答え i+j と一致すれば 1、そうでなければ 0</b>」。課題2では報酬関数を3種類（official / strict / format_only）比較し、報酬の定義が学習結果を大きく変えることを確認した。</dd>
<dt>方策（policy） / 方策勾配 / クリッピング / advantage</dt>
<dd>方策は「状態（プロンプト）に対して各トークンを出す確率」＝モデルそのもの。方策勾配は「advantage が正の応答の確率を上げ、負の応答の確率を下げる」更新。クリッピング（epsilon=0.2）は確率比が 0.8〜1.2 を外れたら勾配を止め、1 回の更新でモデルが急に変わらないようにする安全装置。advantage は「その応答の報酬 − そのグループの平均報酬」。全員正解（または全員不正解）のグループは advantage が全員 0 になり、学習信号がなくなる。</dd>
<dt>温度（temperature） / 貪欲法（greedy） / サンプリング</dt>
<dd>温度 0 の貪欲法は毎回いちばん確率の高いトークンを選ぶので、乱数を使わず結果は 1 通り（再現性が高い）。温度 1.0 のサンプリングは確率に比例してトークンを選ぶので、確率的に揺れる。温度が高いほどばらつきが大きい。本実験は貪欲法と温度 1.0 × 5 シードで測った。</dd>
</div>

<h2>2.2 評価とデータの用語</h2>
<div class="glossary">
<dt>学習内（in-distribution）/ 学習外（OOD: out-of-distribution）</dt>
<dd>学習内＝学習データに含まれる（または同じ分布の）問題。学習外＝学習データに含まれない、別の分布の問題。本課題では、足し算 81 問・output 14 件・コード 60 件が学習内、足し算 33 問（0・10・2桁）・output 未知語 6 件・関数課題 12 件が学習外。</dd>
<dt>汎化（generalization） / 記憶（memorization） / 丸暗記</dt>
<dd>汎化＝学習していない問題にも正しく答えられること。記憶＝学習した問題と答えをそのまま覚えていること。学習 81 問は高正答でも、学習外 33 問が 0/33 なら、それは記憶や報酬最適化であって汎化とは言えない。</dd>
<dt>リーク（データ汚染）/ リーク検査</dt>
<dd>評価用の問題や答えが学習データに入ってしまっていること。入っていると成績が実力より高く出る。本課題では、OOD の関数名・指示文が TinyCodes と SFT データに出現しないこと、8-gram の重複がないことをプログラムで検査した。課題2では、評価 15 問の指示を SFT データから削除し、GRPO の報酬にも使わないことをテストで確認した。</dd>
<dt>正答率 / 厳密一致率 / 整数応答率 / EOS 率</dt>
<dd>正答率＝応答中の最後の整数が答えと一致した割合（GRPO の報酬と同じ規則）。厳密一致率＝応答全体が答えの数字のみと一致した割合。整数応答率＝整数を 1 つ以上含む応答の割合。EOS 率＝終端トークンで止まった割合。最後の整数だけ見る規則は「途中に余計なことを書いて最後に正しい数字を置く」応答も正解にするので、厳密一致率も併記した。</dd>
<dt>構文正答率（compile 成功）/ 意味的正しさ（実行テスト）</dt>
<dd>構文正答率は、生成されたコードを Python の <span class="mono">compile(code, "&lt;generated&gt;", "exec")</span> に通して文法エラーがない割合。空応答は不正解として分母に含む。<span class="mono">ast.parse</span> ではなく <span class="mono">compile</span> を使うことで、関数外の <span class="mono">return</span> のような不正も検出できる。意味的正しさは、実際に実行して入出力が期待どおりかを確かめること（本実験では未実施）。構文が通っても課題と無関係なコード（例：kebab_to_snake に対して def factorial_iter を返す）は正解ではない。</dd>
<dt>過学習（overfitting）/ 床効果（floor effect）/ 天井効果（ceiling effect）</dt>
<dd>過学習＝学習データに合わせすぎて未知の問題で性能が落ちること（GRPO の学習 66 問は伸びるが評価 15 問は伸びず、OOD 損失が悪化したのは過学習の現れと説明できる）。床効果＝問題が難しすぎて最初から正答率が低く、差が出にくいこと（課題2の評価 15 問は SFT 直後 1/15 で低く、GRPO の効果が見えにくい）。天井効果＝最初からほぼ満点で改善の余地がないこと。</dd>
<dt>specification gaming（報酬ハッキング）</dt>
<dd>最適化した指標（報酬）は高くなるのに、本当に望んでいた振る舞い（正しい答え）にならないこと。課題2の format_only 報酬では、どんなプロンプトにも同じ整数を返すだけで報酬 1 が得られるため、学習報酬はほぼ 100% なのに真の正答率は低いままになった。原因は「報酬が正しさではなく形式だけを評価していた」こと。</dd>
<dt>シード（seed）/ 再現性</dt>
<dd>乱数生成の初期値。シードを固定すると、同じコード・同じ環境で同じ結果が得られる（再現性）。本実験はグローバルシード 20261217、評価サンプリングシード [20261217〜20261221]、学習シード [20261217, 20261218, 20261219] を記録。乱数を使わない貪欲法はシードに依存しない。</dd>
<dt>標準偏差（SD）/ Wilson 95% 信頼区間 / bootstrap 信頼区間</dt>
<dd>SD はデータのばらつきの大きさ（本実験は不偏 SD、ddof=1）。Wilson 信頼区間は正答率（0〜1 の割合）の不確かさを表す区間で、0% や 100% 付近でも正しく計算できる。bootstrap 信頼区間は、項目（窓）を無作為に復元抽出して平均を何度も計算し、その分布から求める区間。課題1では窓間 SD・項目間 SD と合わせて報告した。</dd>
<dt>プール / 平均 ± SD / ポイント（pt）</dt>
<dd>プール＝全プロンプト×全シードをまとめて 1 つの割合として計算すること。平均 ± SD はシードごとの正答率の平均とばらつき。pt（パーセンテージポイント）は割合の差（例：54.3% → 82.7% は +28.4pt）。</dd>
</div>

<h1>3. 課題1の結果の読み解き</h1>
{table(["観点", "事前学習", "SFT", "GRPO"], [
    ["TinyCodes 損失（学習分布・低いほど良い）", f"{t1['pretrain']:.3f}", f"{t1['sft']:.3f}", f"{t1['grpo']:.3f}"],
    ["足し算 81 問（学習内）貪欲法", f"{ag('pretrain')['correct']}/81", f"{ag('sft')['correct']}/81（{100*ag('sft')['accuracy']:.1f}%）", f"{ag('grpo')['correct']}/81（{100*ag('grpo')['accuracy']:.1f}%）"],
    ["足し算 81 問 温度1.0 平均±SD", f"{100*asm('pretrain')['accuracy_mean']:.1f}%", f"{100*asm('sft')['accuracy_mean']:.1f}±{100*asm('sft')['accuracy_sd']:.1f}%", f"{100*asm('grpo')['accuracy_mean']:.1f}±{100*asm('grpo')['accuracy_sd']:.1f}%"],
    ["足し算 33 問（学習外）貪欲法", f"{ag('pretrain','addition_ood')['correct']}/33（偶然）", f"{ag('sft','addition_ood')['correct']}/33", f"{ag('grpo','addition_ood')['correct']}/33"],
    ["コード output 14 件（学習内）構文", f"{cg('pretrain','code_in_output14')['syntax_valid']}/14", "14/14", "14/14"],
    ["コード 60 件（学習内）構文", f"{cg('pretrain','code_in_sampled60')['syntax_valid']}/60", "60/60", "60/60"],
    ["output 未知語 6 件（学習外）構文 / 語一致", "0/6 / 0/6", "6/6 / 0/6", "6/6 / 0/6"],
    ["関数課題 12 件（学習外）構文 / 構文OK＋関数名", "8/12 / 0/12", "7/12 / 1/12", "7/12 / 1/12"],
], widths=[34, 18, 23, 23], caption="表：課題1の主要結果（貪欲法、学習シードなしの配布モデル評価）。")}
<h3>Q. なぜ事前学習モデルは足し算もコードも 0% に近いのに、関数課題では構文 8/12 なの？</h3>
<p>事前学習モデルは「チャット形式」を知らないため、<span class="mono">output welcome</span> のような短い指示では終端トークンを即座に出して空応答になります（output 14 件で 13 件が空）。一方、<span class="mono">write a function kebab_to_snake(s) ...</span> のような長い文章は、TinyCodes にある「関数の説明文の続きにコードが来る」パターンに似ているため、TinyCodes 風のコードを生成します。ただし中身は課題と無関係（対象の関数名を含むものは 0/12）。つまり <b>構文が通る＝指示に従っている、ではない</b>という良い例です。</p>
<h3>Q. なぜ SFT は学習データそのものの 81 問でも 54.3% しか正解できないの？</h3>
<p>81 問は同じテンプレート <span class="mono">i+j=</span> で答えの数字だけが違う「同じ形で答えが違う」問題です。SFT は 500 回の更新で全データを覚えきるには至らず、81 問の応答損失は 0.407 で、output 14 件の 0.001 よりずっと高い状態でした。誤りの多くは答えとの差が ±1（近い答えの混同）でした。一方 output 14 件は完全に記憶していました（Loss 0.001・完全一致 14/14）。</p>
<h3>Q. GRPO は結局何を改善したの？</h3>
<p>学習 81 問の正答率を SFT の 44/81 から 67/81 に上げ、温度 1.0 のサンプリングのばらつきも SD 5.7pt → 0.6pt に安定させました（SFT の誤答 37 問中 29 問を修正）。ただし範囲外 33 問は 0/33 のまま、範囲外の応答損失は SFT 3.17 → GRPO 5.40 と悪化しました。「学習内の正答率と形式」を強化したが「学習外の正しさ」は強化しなかった、とまとめられます。</p>
<h3>Q. 81 問の正答率が「示すもの」は何？</h3>
<p>繰り返しになりますが、<b>学習データ内の 81 問を覚えて/報酬に合わせて正しく返せている度合い</b>です。足し算という計算規則を理解している証拠にはなりません。証拠として、範囲外 33 問は 0/33、課題2で学習から外した評価 15 問も伸びない、という結果があります。評価するときは「その問題が学習データに含まれているか」を必ず確認する必要があります。</p>

<h1 class="newpage">4. 課題2の結果の読み解き</h1>
{table(["観点", "SFT 直後", "GRPO 後"], [
    ["学習 66 問（学習した）貪欲法", f"{sft_tr:.1f}%" if s2 else "-", f"{grpo_tr:.1f}%" if s2 else "-"],
    ["評価 15 問（学習していない）貪欲法", f"{sft_ev:.1f}/15（{sft_ev_pct:.1f}%）" if s2 else "-", f"{grpo_ev:.1f}/15（{grpo_ev_pct:.1f}%）" if s2 else "-"],
], widths=[46, 27, 27])}
<h3>Q. なぜ評価 15 問はほとんど伸びなかったの？</h3>
<p>GRPO の報酬は学習 66 問のプロンプトにしか与えられません。モデルは「この 66 個の式にはこの整数を返す」という対応を強めますが、評価 15 問の式には報酬も比較対象もなく、正しい答えへ向かう学習信号がありません。さらに SFT 自体が評価 15 問で 1/15 前後しか正答できておらず、GRPO は SFT の分布の外側を新しく学ぶ仕組みではありません。実際、評価 15 問は平均 1.3/15 → 2.7/15（+1.3 問）とわずかに増えただけで、温度 1.0 の正答率は改善せず、応答損失は悪化しました。</p>
<h3>Q. 評価 15 問が少なすぎるのでは？</h3>
<p>15 問は確かに小さく、1 問の正誤が 6.7 ポイントになります。そのため学習シード 3 つ・評価サンプリングシード 5 つで平均±SD を報告し、応答損失も確認しました。評価 15 問が大きくは伸びないという結果はシードを変えても概ね一貫しており（変化は +0, +1, +3 問）、同じ実験で学習 66 問が大きく伸びていることからも、単なる測定ミスや学習失敗ではなく「GRPO の効果が学習問題に閉じている」ことによるものと解釈しています。</p>
<h3>Q. format_only の何が問題なの？</h3>
<p>報酬が「整数を 1 つでも含めば 1」だと、正しい計算をしなくても、同じ整数（たとえば学習データに多い答え）を返すだけで満点になります。実際、学習報酬はほぼ 100% に達したのに、真の正答率は伸びず、応答は特定の整数に崩れました。これが <b>specification gaming</b> です。原因は「測りたいもの（正しさ）」ではなく「測りやすいもの（形式）」を報酬にしたこと。対策は、報酬を正しさに直接結びつけること、そして報告する指標は報酬と独立に用意することです。</p>
<h3>Q. 今回の実験全体の教訓は？</h3>
<p>① モデルが「学習した問題」でできるのは当然で、評価は必ず「学習していない問題」で行う。② 81 問のような学習内正答率を能力の指標として報告しない（学習内・外を分ける）。③ 構文正答率のように測りやすい指標は、指示追従や意味的正しさを保証しないので、複数の指標と応答例を確認する。④ 強化学習では報酬の設計がすべて。報酬が形式だけを見ると、モデルは形式だけを満たすように最適化する。</p>

<h1>5. 口頭試問で聞かれそうな Q&amp;A（追加）</h1>
<div class="qa"><div class="q">Q. 81 問が SFT の学習データに含まれると、どうやって確認した？</div><div class="a">tiny_codes_sft.json を調べ、<span class="mono">i+j=</span> 形式の指示がちょうど 81 件あり、応答が str(i+j) と一致することを確認した（build_datasets.py で assertion）。GRPO のプロンプトも同じ <span class="mono">i+j=</span> 形式。</div></div>
<div class="qa"><div class="q">Q. 評価コードの正しさはどう担保した？</div><div class="a">単体テスト（課題1 30 件＋課題2 16 件＝46 件）で、公式 generate・公式 SFTDataset との一致、手計算との一致、データ整合性、リーク検査、シード再現性を確認。実行ごとに設定・環境・SHA256・全生成を保存。</div></div>
<div class="qa"><div class="q">Q. なぜ SFT 前の事前学習モデルはコードを書けるのに、構文正答率が低い？</div><div class="a">チャット形式を知らないため。短い指示では EOS を出して空応答になり、関数課題文では TinyCodes 風コードを出すが課題には従わない。評価は同じプロンプト形式でそろえる必要があるので、この条件で比べた。</div></div>
<div class="qa"><div class="q">Q. 課題2で学習 66 問の分割はどう決めた？</div><div class="a">和ごとに層化して、和 3〜17 の各和から 1 問をランダムに評価へ（シード 20261217）。学習側にすべての和 2〜18 を残し、繰り上がりなし 7 問・あり 8 問を評価に含めた。理由は、答えの値は学習で見たことがあるのに式は未見、という設定で汎化を測るため。</div></div>
<div class="qa"><div class="q">Q. GRPO の学習で学習率や group size は？</div><div class="a">公式と同じく lr 7e-6、group size 8、batch 32 プロンプト、500 iters、n_update_per_generation 2、epsilon 0.2、勾配クリップ 1.0、AdamW。生成温度 1.0。課題2の拡張では報酬関数のみを変えた。</div></div>
<div class="qa"><div class="q">Q. 課題1と課題2で GPU/CPU 環境が違うが大丈夫？</div><div class="a">課題1は CPU（torch 2.9.1+cpu）で約14分、課題2の再学習は GPU（RTX 3080 Ti、torch 2.9.1+cu128）で実行した。設定・シード・SHA256・環境は env.json に記録し、評価コードのテストは CPU 環境で実行している。浮動小数点の差異により他環境でサンプリング結果が完全一致しない可能性はある。</div></div>

<h1>6. 用語ミニ早見表</h1>
{table(["用語", "ひとことで"], [
    ["トークン", "モデルが扱う文字のかたまり。CodeBot は BPE で語彙 1000。"],
    ["事前学習", "TinyCodes で次の単語を予測する学習。形式は知らないがコードは得意。"],
    ["SFT", "対話データ 1,092 件で指示に答える形式を学習。忘却と汎化不足あり。"],
    ["GRPO", "グループサンプルの報酬の相対評価でモデルを更新する強化学習。"],
    ["報酬", "応答の良さを数値化。公式は「最後の整数が答えと一致で 1」。"],
    ["advantage", "報酬 − グループ平均。正なら応答の確率を上げる。"],
    ["貪欲法", "毎回最も確率の高いトークンを選ぶ。温度 0・決定的。"],
    ["サンプリング", "確率に従ってトークンを選ぶ。温度 1.0 で揺らぐ。"],
    ["NLL / PPL", "次のトークンの当てにくさ。小さいほど良い。"],
    ["学習内 / 学習外", "学習データにある / ない。評価は学習外で行う。"],
    ["汎化 / 記憶", "未見問題で正答できる / 学習した問題を覚えている。"],
    ["構文正答率", "compile が通るか。意味的正しさや指示追従は保証しない。"],
    ["specification gaming", "報酬は高いが期待した振る舞いにならないこと。"],
    ["SD / Wilson CI", "ばらつきの大きさ / 正答率の信頼区間。"],
    ["シード", "乱数の初期値。固定して再現性を確保。"],
], widths=[22, 78])}

<p class="small" style="margin-top:18px">※ 本資料は個人用の理解メモである。数値は課題1 <span class="mono">metrics.json</span> と課題2 <span class="mono">summary_experiment2.json</span> からの自動反映であり、詳細・正確な定義は課題1発表資料・課題2レポート・各実験コードを参照すること。</p>
"""
    html_text = f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>用語解説と課題のやさしい解説（個人用）</title>
<style>{css}\n{extra_css}</style></head><body>{body}</body></html>"""
    out = REPORT / "glossary_personal.html"
    out.write_text(html_text, encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
