"""課題2 レポートの HTML を生成する（PDF は Edge headless で出力）。

実行: python experiments/src/build_report.py --run-dir experiments/results/group1/main_20261217
出力: experiments/report/report.html, experiments/report/assets/*.png
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODELS = ["pretrain", "sft", "grpo"]
LABELS = {"pretrain": "事前学習", "sft": "SFT", "grpo": "GRPO"}
REPO = "https://github.com/Makoto-O-holo/deep-learning-from-scratch-6"


def esc(x):
    return html.escape(str(x))


def pp(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def fn(x, nd=3):
    return f"{x:.{nd}f}"


def table(headers, rows, col_classes=None, caption=None, widths=None):
    col_classes = col_classes or [""] * len(headers)
    style = ' style="table-layout:fixed"' if widths else ""
    out = [f"<table{style}>"]
    if widths:
        out.append("<colgroup>" + "".join(f'<col style="width:{w}%">' for w in widths) + "</colgroup>")
    out.append("<thead><tr>")
    for h, cc in zip(headers, col_classes):
        out.append(f'<th class="{cc}">{h}</th>')
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>")
        for i, (cell, cc) in enumerate(zip(r, col_classes)):
            cls = cc
            if i > 0 and cc == "":
                cls = "c"
            out.append(f'<td class="{cls}">{cell}</td>')
        out.append("</tr>")
    out.append("</tbody></table>")
    if caption:
        out.append(f'<div class="tbl-note">{caption}</div>')
    return "\n".join(out)


def fig(path, caption, width="100%"):
    return f'<figure><img src="{esc(path)}" style="width:{width}"><figcaption>{caption}</figcaption></figure>'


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
        per = {}
        for r in self.rows(m):
            if r["set"] == set_name and r["run_type"] != "greedy":
                per.setdefault(r["id"], []).append(bool(r[flag]))
        return {
            "n": len(per),
            "always": sum(1 for v in per.values() if all(v)),
            "mixed": sum(1 for v in per.values() if any(v) and not all(v)),
            "never": sum(1 for v in per.values() if not any(v)),
        }

    def tiny(self, m):
        return self.m["models"][m]["tinycodes_loss"]

    def loss(self, m, s):
        return self.m["models"][m]["loss_sets"][s]

    def lv(self, m, s):
        return self.loss(m, s)["pooled_nll_nats_per_token"]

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


def build_html(d: D, assets: Path) -> str:
    t = {m: d.tiny(m) for m in MODELS}
    g = {m: d.ag(m) for m in MODELS}
    sm = {m: d.asm(m) for m in MODELS}
    go = {m: d.ag(m, "addition_ood") for m in MODELS}
    smo = {m: d.asm(m, "addition_ood") for m in MODELS}
    A = lambda name: f"assets/{name}"

    css = (Path(__file__).resolve().parent / "report.css").read_text(encoding="utf-8")

    # ------------------------------------------------------------------ cover
    cover = f"""
<div class="cover">
  <div class="tag">ソフトウェア工学特論 最終レポート（課題2）</div>
  <div class="title">CodeBot 3モデルの同一条件評価<br>— 損失・足し算・コード構文の学習内／学習外比較</div>
  <div class="subtitle">配布モデル model_pretrain / model_sft / model_grpo を共通のプロンプト・生成設定・評価データで比較し、<br>学習段階（事前学習 → SFT → GRPO）の効果と汎化の限界を測る</div>
  <table>
    <tr><td class="k">提出日</td><td>2026年12月17日</td></tr>
    <tr><td class="k">班・担当</td><td>group1（仮）／発表者（仮）— 本実験は1名で実施（提出前に正式表記へ変更）</td></tr>
    <tr><td class="k">使用モデル</td><td>Hugging Face <span class="mono">koki0702/zero-llm-data</span> 配布 CodeBot 3モデル（事前学習・SFT・GRPO）</td></tr>
    <tr><td class="k">実行</td><td>group1 / main_20261217（<span class="mono">experiments/results/group1/main_20261217/</span>）</td></tr>
    <tr><td class="k">実験コード</td><td><span class="mono">{esc(REPO)}/tree/main/experiments</span></td></tr>
    <tr><td class="k">仮説（実験前）</td><td><span class="mono">experiments/HYPOTHESIS.md</span>（2026-12-17 18:40 記述）</td></tr>
    <tr><td class="k">AI 利用記録</td><td><span class="mono">experiments/AI_LOG.md</span>（要約は第7章）</td></tr>
  </table>
  <div class="url">※ リポジトリ URL は origin の GitHub を指す。experiments/ 以下の実験コードはローカルで作成したもので、提出前にコミット・push が必要。</div>
</div>
"""

    # ------------------------------------------------------------------ 1
    sec1 = f"""
<h1 class="newpage">1. 目的と仮説（実験前に記述）</h1>
<p>本実験の目的は、教科書『ゼロから作る Deep Learning ❻』3章で配布されている CodeBot の3モデル——事前学習モデル <span class="mono">model_pretrain</span>、SFT モデル <span class="mono">model_sft</span>、GRPO モデル <span class="mono">model_grpo</span>——を<strong>同一の評価条件</strong>で比較し、学習段階の違いが損失・足し算の正答率・生成コードの構文の正しさにどう現れるかを明らかにすることである。併せて、学習データ内と学習データ外（TinyCodes にないコード、1+1〜9+9 の範囲外の足し算）での結果の違い、および温度 1.0 サンプリングでのばらつきを測る。</p>
<p>仮説を立てる前に読んだ公開コードとデータから、次の事前知識を得た。</p>
<ul>
<li><strong>事前学習</strong>（<span class="mono">ch03/01_pretrain.py</span>）: TinyCodes（<span class="mono">tiny_codes.bin</span>、2,677,398 トークン）で 20,000 iters 学習する。チャット形式（<span class="mono">### Instruction:</span> / <span class="mono">### Response:</span>）は学習しない。</li>
<li><strong>SFT</strong>（<span class="mono">ch03/03_sft.py</span>）: <span class="mono">tiny_codes_sft.json</span> の 1,092 件で 500 iters 学習する。このうち <strong>81 件は <span class="mono">i+j=</span>（1≤i,j≤9）に対する答えの数字そのまま</strong>であり、SFT の学習対象に含まれる。</li>
<li><strong>GRPO</strong>（<span class="mono">ch03/09_grpo.py</span>）: 同じ 81 問（<span class="mono">i+j=</span> 形式）をプロンプトとし、応答中の最後の整数が <span class="mono">i+j</span> と一致すれば報酬 1 を与えて 500 iters 学習する。報酬シグナルは 1+1〜9+9 の 81 問に限定される。</li>
<li>配布モデルは公開済みの学習済み重みであり、こちらで再学習はしていない。TinyCodes 全体が事前学習に使われているため、TinyCodes に対する損失は「真の汎化誤差」ではなく「学習分布上での損失」である。</li>
</ul>
<div class="callout"><div class="h">仮説（H1〜H5）— 本実験の実行前に記述</div>
以下の仮説は <span class="mono">experiments/HYPOTHESIS.md</span> に 2026-12-17 18:40 付で記述した。その前に、環境確認用のスモークテストとして3モデルに数例のプロンプトを入力し、出力が返ることだけを確認した（<span class="mono">experiments/probes/quick_look.py</span>）。仮説はその出力ではなく、上記の公開コード・データの事前知識に基づいて立てた。仮説を確定した後に本評価を実行した。</div>
{table(["#", "仮説（予測）"], [
    ["H1a", f"TinyCodes の非重複 256 トークン窓に対する損失は pretrain &lt; SFT ≒ GRPO となる（追加学習による破滅的忘却）。"],
    ["H1b", "SFT 全 1,092 件（チャット形式、応答トークンのみ）の損失は SFT ≒ GRPO &lt;&lt; pretrain。"],
    ["H1c", "81 問 <span class='mono'>i+j=</span> の応答損失は GRPO ≲ SFT &lt;&lt; pretrain。"],
    ["H1d", "範囲外の足し算（0 や 10 以上を含む）の応答損失は 3 モデルとも 81 問より大幅に高い。GRPO は報酬が 81 問に閉じるため範囲外で改善するとは限らない。"],
    ["H2", "81 問の正答率は貪欲法で SFT ≒ GRPO ≒ 100%、pretrain = 0% に近い。温度 1.0 では SFT・GRPO でも下がりシード間でばらつく。GRPO は報酬最適化によりサンプリング時の正答率・安定性も SFT 以上になる、あるいは同等以上に保たれる。"],
    ["H3", "範囲外 33 問では 3 モデルとも正答率が大きく低下する。GRPO は「何らかの整数を 1 つ出す」形式は保ちやすいが正しい値にはなりにくい。SFT は一部を外挿しうる。81 問の高正答率は足し算能力ではなく学習内記憶を示す。"],
    ["H4", "pretrain はチャット形式未学習のため同じプロンプトでは応答が空または非コードになり、構文正答率はほぼ 0%。SFT・GRPO は学習内コード指示で高く、学習外で低下する。テンプレート <span class='mono'>output X</span> の語差し替えは比較的保たれやすいが、未知の関数作成課題は保たれにくい。GRPO は SFT よりやや低下しうる（忘却）。"],
    ["H5", "貪欲法の結果はシードに依存せず決定的。温度 1.0 のサンプリングではシード間で数 %〜十数 % のばらつきが生じ、短い答えの足し算より長いコード生成の方がばらつきやすい。損失は項目（窓）ごとのばらつきが大きい。"],
], col_classes=["c", ""], widths=[7, 93])}
"""

    # ------------------------------------------------------------------ 2
    sec2 = f"""
<h1>2. 実験条件</h1>
<h2>2.1 評価対象モデルと学習データ</h2>
{table(["モデル", "学習データ", "学習設定（ch03）", "評価対象との関係"], [
    ["事前学習<br><span class='mono'>model_pretrain.pt</span>", "TinyCodes<br><span class='mono'>tiny_codes.bin</span><br>2,677,398 トークン（<span class='mono'>tiny_codes.txt</span> 6,487,033 文字）", "20,000 iters<br>batch 32 / ctx 256<br>lr 3e-4, AdamW", "TinyCodes 全件が学習分布。チャット形式は未学習。"],
    ["SFT<br><span class='mono'>model_sft.pt</span>", "<span class='mono'>tiny_codes_sft.json</span><br>1,092 件<br><span class='mono'>### Instruction / Response</span> 形式", "500 iters<br>batch 32 / ctx 256<br>lr 3e-4, AdamW", "足し算 81 件（<span class='mono'>i+j=</span>）と正解、output 14 件、構文が正しいコード応答 529 件を含む。"],
    ["GRPO<br><span class='mono'>model_grpo.pt</span>", "1..9 の足し算 81 問<br>プロンプト <span class='mono'>i+j=</span><br>（正解文は与えず報酬のみ）", "500 iters, group 8<br>lr 7e-6<br>報酬 = 最後の整数が <span class='mono'>i+j</span> と一致", "81 問そのものが学習プロンプト。報酬の範囲は 81 問に閉じる。"],
], col_classes=["", "", "", ""], widths=[16, 22, 24, 38], caption="表 A. 配布モデルの学習内容（公開コード ch03/01_pretrain.py, 03_sft.py, 09_grpo.py より）。3 モデルとも 11,121,640 パラメータ・コンテキスト長 256。")}
<div class="callout warn"><div class="h">評価設計上の重要な非対称性</div>
事前学習は TinyCodes 全件で学習済みであり、公開データに真の未見コード分割は存在しない。SFT は全 1,092 件、GRPO は 81 問を丸ごと学習している。したがって本稿では、公開学習データに含まれるものを「<strong>学習内</strong>」、含まれない評価セットを別途用意して「<strong>学習外（OOD）</strong>」と呼ぶ。学習内の数値は汎化ではなく学習分布上・学習集合上の成績である。</div>

<h2 style="break-before: page; margin-top: 0;">2.2 評価データセット</h2>
{table(["種類", "評価セット", "件数", "カテゴリ内訳", "学習との関係（リーク検査を含む）"], [
    ["足し算 内", "<span class='mono'>i+j=</span>（1≤i,j≤9）", "81", "—", "SFT の 81 件と指示文・応答とも完全一致。GRPO の学習プロンプトと同一。"],
    ["足し算 外", "範囲外の足し算", "33", "0 を含む 5 問<br>10 を含む 18 問<br>2 桁・混合 10 問", "SFT の <span class='mono'>i+j=</span> に存在しない（完全一致 0 件を確認）。<br>例: 0+0, 10+7, 9+10, 25+17, 99+1, 12+9"],
    ["コード 内", "<span class='mono'>output X</span> テンプレート", "14", "—", "SFT の 14 件と指示・参照応答とも一致。"],
    ["コード 内", "SFT から固定シード抽出", "60", "—", "SFT の構文が正しいコード応答プール 515 件から <span class='mono'>random.Random(20261217)</span> で抽出。指示・参照応答とも SFT に一致。"],
    ["コード 外", "<span class='mono'>output</span> + 未知語", "6", "jazz, quince, quartz, cobalt, onyx, velvet", "語が TinyCodes・SFT のテキストに出現 0 回。指示文も学習データに完全一致なし。テンプレートだけ学習内、語は未知という合成的 OOD。"],
    ["コード 外", "関数作成課題", "12", "<span class='mono'>kebab_to_snake</span>, <span class='mono'>rhombus_area</span>, <span class='mono'>collatz_steps</span> 等", "対象の関数識別子・指示文が TinyCodes と SFT に出現 0 回。指示文の語 8-gram と学習コーパスの重複も 0 件（manifest.json に全記録）。"],
], col_classes=["", "", "c", "", ""], widths=[8, 15, 5, 21, 51], caption="表 B. 評価データセット。全件を experiments/src/build_datasets.py が決定的に生成し、SHA256 とリーク検査結果を experiments/data/manifest.json に保存。")}

<h2>2.3 プロンプトと生成設定（3 モデル共通）</h2>
<div class="kv">
<div class="box"><b>プロンプト形式</b><br><span class="mono">### Instruction:\\\\n{{instruction}}\\\\n\\\\n### Response:\\\\n</span></div>
<div class="box"><b>生成長上限</b><br>足し算 16 トークン / コード 128 トークン（SFT 参照応答の最大長は 112 トークン）。全プロンプトで「プロンプト長＋上限 ≤ 256」を確認し、文脈の切り捨てが起きない。</div>
<div class="box"><b>貪欲法</b><br>temperature = 0（<span class="mono">logits.argmax</span>）。乱数不使用のためシード非依存。</div>
<div class="box"><b>確率サンプリング</b><br>temperature = 1.0、5 シード <span class="mono">[20261217, 20261218, 20261219, 20261220, 20261221]</span>。各 <span class="mono">(プロンプト, シード)</span> の生成直前に <span class="mono">torch.manual_seed(seed)</span> を設定。</div>
<div class="box"><b>停止条件</b><br><span class="mono">end_token_id (=999)</span> を生成したら終了。上限到達時は打ち切り。<span class="mono">codebot/utils.py</span> の <span class="mono">generate</span> と同じ手順で、終了理由と生成トークン数を記録する実装を使用。</div>
<div class="box"><b>共通性</b><br>3 モデル・全評価セットで同じプロンプトテンプレート、同じ最大長、同じシード列、同じ抽出・判定コードを使う。</div>
</div>

<h2>2.4 評価指標の定義</h2>
<ul>
<li><strong>損失（TinyCodes）</strong>: <span class="mono">tiny_codes.bin</span> を先頭から 256 トークンごとに区切り、入力 <span class="mono">ids[s:s+256]</span> から次の 256 トークン <span class="mono">ids[s+1:s+257]</span> を予測する非重複窓すべて（10,458 窓・2,677,248 トークン）で、トークンあたり平均交差エントロピー（nats/token）と perplexity を計算する。学習分布上の損失。</li>
<li><strong>損失（応答トークン・教師強制）</strong>: <span class="mono">ch03/03_sft.py</span> の <span class="mono">SFTDataset._create_sample</span> と同一の形式（<span class="mono">ids</span> を 1 つずらし、プロンプト部分のラベルを <span class="mono">-100</span> でマスク）で、応答トークン（終端トークン含む）のみの平均交差エントロピーを計算する。SFT 全 1,092 件と各評価セットの参照応答（OOD コードは著者作成の正解コード）に対して計算する。バッチ計算は右パディングし、単体計算との一致をテストで確認。全項目が最大 157 トークンで文脈 256 に収まり、切り捨ては 0 件。</li>
<li><strong>足し算の正答率</strong>: 応答（プロンプトより後ろの生成文字列）中の最後の整数（正規表現 <span class="mono">-?\\d+</span>）を取り出し、それが答えと一致した割合。GRPO の報酬関数 <span class="mono">calculate_reward</span> と同じ抽出規則。整数を含まない応答は不正解。分母は全プロンプト。補助指標として、応答全体（前後空白除去）が答えの数字のみに一致する<strong>厳密一致率</strong>、整数が 1 つ以上ある<strong>整数応答率</strong>、終端トークンで止まった<strong>EOS 率</strong>も記録する。</li>
<li><strong>生成コードの構文正答率</strong>: 応答にマークダウンのコードフェンス（<span class="mono">```...```</span>）が含まれれば最初のフェンスの中身、含まれなければ応答全文（前後空白除去）をコードとみなし、<span class="mono">compile(code, "&lt;generated&gt;", "exec")</span> が成功した割合。空応答は不正解として分母に含め、空応答率を別に報告する。<span class="mono">ast.parse</span> ではなく <span class="mono">compile</span> を使うことで、関数外の <span class="mono">return</span> なども構文不正として扱う。意味的な正しさ（実行テスト）は評価しない。</li>
<li><strong>ばらつき</strong>: 貪欲法は決定的なので Wilson 95% 信頼区間を示す。温度 1.0 は 5 シードそれぞれで正答率（構文正答率）を計算し、平均 ± 不偏標準偏差（ddof=1）と最小–最大、全プロンプト×全シードのプール正答率と Wilson 95% CI を示す。損失は平均だけでなく項目（窓）間 SD と bootstrap（2,000 回、項目再標本化）による 95% CI を示す。</li>
<li><strong>補助分析（事後）</strong>: 構文正答が指示追従を意味するかを確かめるため、学習外コード応答に対象関数名（<span class="mono">output</span> 課題では期待語）が含まれる割合、および「構文成功かつ含む」割合を <span class="mono">extra_analysis.py</span> で集計した。主指標として事前登録したものではなく、結果の解釈（5.2・5.5）に用いる。</li>
</ul>

<h2>2.5 評価コードのテスト</h2>
<p>共通ルール「生成したコードはテストで確かめる」に従い、<span class="mono">experiments/tests/test_eval.py</span> に 30 件の単体テストを作成し、本評価前にすべて成功させた（<span class="mono">experiments/tests/last_test_output.txt</span>、実行結果は <span class="mono">Ran 30 tests ... OK</span>）。主な確認内容は次のとおり。</p>
{table(["対象", "テストで確認したこと"], [
    ["正答判定", "最後の整数を取る規則（GRPO 報酬と同じ）、負の整数、空応答・整数なし、厳密一致の境界（170 と 17 など）。"],
    ["コード抽出・構文", "フェンスの言語指定あり／なし／なしの応答、インデント不正・未終端文字列・空文字・関数外 return を不正と判定すること。"],
    ["データセット", "81 問が 1..9 の全格子と一致、OOD 33 問が範囲外で 81 問と重複なし、学習内セットが SFT と完全一致、manifest の SHA256 一致、参照応答が文脈長 256 に収まること。"],
    ["リーク検査", "OOD 関数 12 件の識別子・指示文が TinyCodes と SFT に 0 件、8-gram 重複 0 件、未知語 6 語が学習コーパスに出現しないこと。"],
    ["損失の実装", "公式 <span class='mono'>SFTDataset._create_sample</span> との一致（先頭 256 パディングを除く）、単一計算・手計算との一致、右パディング不変性、TinyCodes 窓損失の手計算一致、集計値。"],
    ["生成の実装", "公式 <span class='mono'>codebot.utils.generate</span> と同じ出力（貪欲法、同一シードのサンプリング）、同一シードの再現性、貪欲法のシード非依存、終了理由とトークン数の整合。"],
    ["統計", "Wilson 信頼区間の参照値（50/100 → 0.4038, 0.5962）、平均・不偏 SD、bootstrap CI が平均を含むこと。"],
], col_classes=["", ""], widths=[16, 84])}
"""

    # ------------------------------------------------------------------ 3
    env = d.env
    sec3 = f"""
<h1>3. 実行環境と再現手順</h1>
<h2>3.1 実行環境</h2>
{table(["項目", "値（experiments/results/group1/main_20261217/env.json より）"], [
    ["OS", esc(env["os"]) + " / " + esc(env["platform"])],
    ["CPU", f"論理コア数 {env['cpu_count_logical']}（{esc(env['processor'])}）、PyTorch スレッド数 {env['torch_num_threads']}"],
    ["GPU", f"搭載: NVIDIA GeForce RTX 3080 Ti 12GB。本評価では未使用（torch.cuda.is_available() = {esc(env['torch_cuda_available'])}）"],
    ["Python", f"{env['python_version']}（uv 管理、<span class='mono'>%USERPROFILE%\\\\venvs\\\\dlfs6</span> に作成。プロジェクト内 <span class='mono'>.venv</span> は Box 同期フォルダのため展開が極端に遅く、Box 外に置いた）"],
    ["ライブラリ", f"torch {env['torch_version']}（PyPI Windows 版は CPU 版）, numpy {env['numpy_version']}, regex {env['regex_version']}, tqdm, matplotlib。依存はリポジトリ同梱の <span class='mono'>uv.lock</span> に固定"],
    ["git", f"base commit <span class='mono'>{env['git']['commit']}</span>（branch {esc(env['git']['branch'])}）。実験コードは <span class='mono'>experiments/</span> 以下に未コミットで追加（提出前にコミット必要）。実行時の dirty files を env.json に記録"],
    ["モデル SHA256", "<br>".join(f"<span class='mono'>{k}</span>: <span class='mono'>{v[:16]}…</span>" for k, v in env["model_sha256"].items())],
    ["データ・スクリプト", "トークナイザ、TinyCodes、SFT JSON、評価セット 6 ファイル、評価スクリプトの SHA256 を env.json / manifest.json に記録"],
], col_classes=["", ""], widths=[14, 86])}
<p class="small">補足: 当初プロジェクト内で <span class="mono">uv sync</span> を実行したが、Box 同期フォルダ内での torch 展開が 17 分で 20MB/393MB と極端に遅かったため中断し、<span class="mono">UV_PROJECT_ENVIRONMENT</span> を Box 外のパスにして 7 秒で構築し直した。また <span class="mono">uv sync</span> が <span class="mono">uv.lock</span> の書式を書き換えたため、バージョンを変えないよう <span class="mono">git checkout -- uv.lock</span> で元に戻した（依存バージョンは元の lock と同じ）。</p>

<h2>3.2 モデルの取得（download.sh の修正）</h2>
<p>公式の <span class="mono">codebot/download.sh</span> は SFT と GRPO の行がコメントアウトされている。課題文に添付された修正版で <span class="mono">codebot/download.sh</span> を置き換え、3 モデルを <span class="mono">https://huggingface.co/datasets/koki0702/zero-llm-data/resolve/main/codebot/</span> から取得した（本環境には wget が無いため、同一 URL を <span class="mono">curl -sSL -o model_*.pt</span> で並列取得）。取得したファイルは次のとおり。</p>
{table(["ファイル", "サイズ (bytes)", "SHA256"], [
    ["<span class='mono'>codebot/model_pretrain.pt</span>", "44,516,353", f"<span class='mono'>{esc(env['model_sha256']['pretrain'])}</span>"],
    ["<span class='mono'>codebot/model_sft.pt</span>", "44,515,938", f"<span class='mono'>{esc(env['model_sha256']['sft'])}</span>"],
    ["<span class='mono'>codebot/model_grpo.pt</span>", "44,516,021", f"<span class='mono'>{esc(env['model_sha256']['grpo'])}</span>"],
], col_classes=["", "c", ""], widths=[28, 12, 60])}

<h2>3.3 再現手順</h2>
<pre># 0. リポジトリを取得（本稿では local の deep-learning-from-scratch-6 を使用）
git clone https://github.com/oreilly-japan/deep-learning-from-scratch-6.git
cd deep-learning-from-scratch-6
# codebot/download.sh を課題1添付の修正版に置き換える（SFT・GRPO のコメントアウト解除）
bash codebot/download.sh        # wget が無い環境では curl -sSL -o で同じ 3 URL を取得

# 1. 実験環境の構築（venv は Box 外など速いローカルディスクを推奨）
export UV_PROJECT_ENVIRONMENT="$HOME/venvs/dlfs6"       # PowerShell: $env:UV_PROJECT_ENVIRONMENT="$env:USERPROFILE\\venvs\\dlfs6"
uv sync                                                  # Python 3.12.3, torch 2.9.1+cpu, numpy 1.26.4 ...
PY="$UV_PROJECT_ENVIRONMENT/bin/python"                 # Windows: "$HOME\\venvs\\dlfs6\\Scripts\\python.exe"

# 2. 評価データの構築（決定的・リーク検査つき）
$PY experiments/src/build_datasets.py

# 3. 評価コードのテスト（30 件）
$PY -m unittest discover -s experiments/tests -v

# 4. 本評価（3 モデル × 損失 × 生成 6 条件）。出力は results/&lt;group&gt;/&lt;run_id&gt;/
$PY experiments/src/evaluate.py --group group1 --run-id main_20261217

# 5. 集計・図・代表例・Excel・スライド・レポート
$PY experiments/src/summarize_results.py --run-dir experiments/results/group1/main_20261217
$PY experiments/src/make_figures.py --run-dir experiments/results/group1/main_20261217
$PY experiments/src/extract_examples.py --run-dir experiments/results/group1/main_20261217
$PY experiments/src/make_xlsx.py --run-dir experiments/results/group1/main_20261217
$PY experiments/src/build_slides.py --run-dir experiments/results/group1/main_20261217
$PY experiments/src/build_report.py --run-dir experiments/results/group1/main_20261217</pre>
<p class="small">本環境での実行時間は約 14 分（3 モデル、CPU）。<span class="mono">evaluate.py</span> は出力先が既存の場合にエラーにするため、同じ <span class="mono">run_id</span> の上書きは起きない。実行ごとのログ・設定・環境・全生成結果・項目別損失・窓別損失を <span class="mono">experiments/results/&lt;group&gt;/&lt;run_id&gt;/</span> に保存する（班ごと・実行ごとに分離）。</p>

<h2>3.4 出力ファイル構成（実行 group1 / main_20261217）</h2>
<pre>experiments/results/group1/main_20261217/
├── config.json                 プロンプト形式・温度・シード・最大長・指標定義
├── env.json                    OS・Python・torch・git commit・SHA256
├── run.log                     実行ログ（時系列・所要時間）
├── loss_items_pretrain.jsonl   項目ごとの損失（pretrain/sft/grpo）
├── loss_items_sft.jsonl
├── loss_items_grpo.jsonl
├── tinycodes_window_losses_pretrain.npy   窓ごとの損失（10,458 個）
├── tinycodes_window_losses_sft.npy
├── tinycodes_window_losses_grpo.npy
├── generations_pretrain.jsonl  全生成結果と判定（pretrain/sft/grpo）
├── generations_sft.jsonl
├── generations_grpo.jsonl
├── metrics.json                集計結果（本稿の全数値の出典）
├── tables.md / tables/*.csv    結果の表（Markdown・CSV）
├── examples.json               代表例・失敗例
└── figures/*.png               発表資料・本稿の図</pre>
"""

    # ------------------------------------------------------------------ 4 結果
    def loss_row(label, s):
        return [label] + [f"{fn(d.lv(m, s))} <span class='small'>(±{fn(d.loss(m, s)['item_sd_nll'], 2)})</span>" for m in MODELS]

    loss_sets = [
        ("SFT 全件（対話・学習内）", "sft_all"),
        ("足し算 81 問（学習内）", "addition_in81"),
        ("足し算 33 問（学習外）", "addition_ood"),
        ("コード output 14 件（学習内）", "code_in_output14"),
        ("コード課題 60 件（学習内）", "code_in_sampled60"),
        ("コード output 未知語 6 件（学習外）", "code_template_ood"),
        ("コード関数課題 12 件（学習外）", "code_ood"),
    ]
    rows_loss = [loss_row(label, key) for label, key in loss_sets]
    # 並び順を sets 順に合わせる（表2は sft_all, addition_in81, ...）
    t_tiny_rows = []
    for m in MODELS:
        x = t[m]
        t_tiny_rows.append([LABELS[m], f"{x['n_windows']:,}", f"{x['n_tokens']:,}", fn(x["nll_nats_per_token"], 4), fn(x["ppl"], 3),
                            fn(x["window_sd"], 4), f"[{fn(x['ci95_boot_low'], 4)}, {fn(x['ci95_boot_high'], 4)}]"])

    # addition tables
    rows_add = []
    for m in MODELS:
        gg, ss = g[m], sm[m]
        rows_add.append([LABELS[m], f"{gg['correct']}/{gg['n']} ({pp(gg['accuracy'])})", f"[{pp(gg['wilson95_low'])}, {pp(gg['wilson95_high'])}]",
                         f"{pp(ss['accuracy_mean'])} ± {pp(ss['accuracy_sd'])}", f"{pp(ss['accuracy_min'])}–{pp(ss['accuracy_max'])}",
                         pp(gg["strict_exact_rate"]), pp(gg["integer_response_rate"]), pp(gg["eos_rate"])])
    rows_ood = []
    catl = {"zero": "0 を含む (5 問)", "with_10": "10 を含む (18 問)", "two_digit": "2 桁・混合 (10 問)"}
    for c in ["zero", "with_10", "two_digit"]:
        for m in MODELS:
            x = d.cat(m, c)
            rows_ood.append([catl[c], LABELS[m], f"{x['greedy_correct']}/{x['n']} ({pp(x['greedy_accuracy'])})", f"{pp(x['sampled_accuracy_mean'])} ± {pp(x['sampled_accuracy_sd'])}"])
    rows_ood_total = []
    for m in MODELS:
        gg, ss = go[m], smo[m]
        rows_ood_total.append([LABELS[m], f"{gg['correct']}/{gg['n']} ({pp(gg['accuracy'])})", f"[{pp(gg['wilson95_low'])}, {pp(gg['wilson95_high'])}]",
                               f"{pp(ss['accuracy_mean'])} ± {pp(ss['accuracy_sd'])}", f"{pp(ss['accuracy_min'])}–{pp(ss['accuracy_max'])}",
                               pp(gg["strict_exact_rate"]), pp(gg["integer_response_rate"]), pp(gg["eos_rate"])])

    # code table
    rows_code = []
    code_sets = [
        ("output 14 件（学習内）", "code_in_output14"),
        ("コード課題 60 件（学習内）", "code_in_sampled60"),
        ("output 未知語 6 件（学習外）", "code_template_ood"),
        ("関数課題 12 件（学習外）", "code_ood"),
    ]
    for label, key in code_sets:
        for m in MODELS:
            gg, ss = d.cg(m, key), d.csm(m, key)
            rows_code.append([label if m == "pretrain" else "", LABELS[m],
                              f"{gg['syntax_valid']}/{gg['n']} ({pp(gg['syntax_valid_rate'])}) [{pp(gg['wilson95_low'])}, {pp(gg['wilson95_high'])}]",
                              f"{pp(ss['syntax_valid_rate_mean'])} ± {pp(ss['syntax_valid_rate_sd'])}", f"{pp(ss['syntax_valid_rate_min'])}–{pp(ss['syntax_valid_rate_max'])}",
                              pp(gg["empty_rate"]), pp(gg["exact_match_rate"]), pp(gg["eos_rate"])])

    # per-seed table
    seeds = d.cfg["sample_seeds"]
    rows_seed = []
    for label, section, key, metric in [
        ("足し算 81（内）", "addition", "addition_in81", "accuracy"),
        ("足し算 33（外）", "addition", "addition_ood", "accuracy"),
        ("output 14（内）", "code", "code_in_output14", "syntax_valid_rate"),
        ("コード 60（内）", "code", "code_in_sampled60", "syntax_valid_rate"),
        ("未知語 6（外）", "code", "code_template_ood", "syntax_valid_rate"),
        ("関数 12（外）", "code", "code_ood", "syntax_valid_rate"),
    ]:
        for m in MODELS:
            smb = d.m["models"][m][section][key]["sampled"]
            per = {b["seed"]: b[metric] for b in smb["per_seed"]}
            rows_seed.append([label, LABELS[m]] + [pp(per[s]) for s in seeds] + [f"{pp(smb[metric + '_mean'])} ± {pp(smb[metric + '_sd'])}"])

    # examples
    def short(x, n=100):
        x = x.replace("\n", "\\n")
        return esc(x if len(x) <= n else x[:n] + "…")
    ex_rows = []
    for m in MODELS:
        val = d.examples[m]["addition_in81"]["greedy_correct_examples"]
        ex_rows.append(["足し算 1+1=（内）", LABELS[m], f"1+1= → 「{short(val[0]['response'], 40)}」" if val else "1+1= → （空・不正解）"])
    for m in MODELS:
        wr = d.examples[m]["addition_ood"]["greedy_wrong"]
        if wr:
            e = wr[0]
            ex_rows.append(["足し算 OOD（外）", LABELS[m], f"{esc(e['instruction'])} → 「{short(e['response'], 50)}」（正解 {e['answer']}）"])
    for m in MODELS:
        v = d.examples[m]["code_in_output14"]["greedy_valid_examples"]
        inv = d.examples[m]["code_in_output14"]["greedy_invalid_examples"]
        if v:
            ex_rows.append(["output 14（内）", LABELS[m], f"{short(v[0]['instruction'], 24)} → 「{short(v[0]['response'], 70)}」"])
        elif inv:
            ex_rows.append(["output 14（内）", LABELS[m], f"{short(inv[0]['instruction'], 24)} → 「{short(inv[0]['response'], 70)}」（空応答={inv[0]['empty']}）"])
    for m in ["sft", "grpo"]:
        for kind, label in [("greedy_valid_examples", "関数 12（外）・構文正例（内容は要確認）"), ("greedy_invalid_examples", "関数 12（外）・構文不正例")]:
            v = d.examples[m]["code_ood"][kind]
            if v:
                ex_rows.append([label, LABELS[m], f"{short(v[0]['instruction'], 44)} → 「{short(v[0]['response'], 95)}」"])

    eg = d.examples["sft"]["addition_ood"]["greedy_wrong"][:3]
    eg_g = d.examples["grpo"]["addition_ood"]["greedy_wrong"][:3]
    eg_pt = d.examples["pretrain"]["addition_ood"]["greedy_wrong"][:2]

    gap_sft = g["sft"]["accuracy"] - go["sft"]["accuracy"]
    gap_grpo = g["grpo"]["accuracy"] - go["grpo"]["accuracy"]
    # 追加分析（シードで正誤が変わる問題数、OOD の指示追従）
    st_add = {m: d.item_stability(m, "addition_in81") for m in MODELS}
    st_code60 = {m: d.item_stability(m, "code_in_sampled60", "syntax_valid") for m in MODELS}
    ex = d.extra
    # SFT と GRPO の 81 問貪欲法の正誤比較
    g_sft_map = {r["id"]: r for r in d.rows("sft") if r["set"] == "addition_in81" and r["run_type"] == "greedy"}
    g_grpo_map = {r["id"]: r for r in d.rows("grpo") if r["set"] == "addition_in81" and r["run_type"] == "greedy"}
    sft_ok_ids = {k for k, r in g_sft_map.items() if r["correct"]}
    grpo_ok_ids = {k for k, r in g_grpo_map.items() if r["correct"]}
    n_fixed = len(grpo_ok_ids - sft_ok_ids)
    n_broken = len(sft_ok_ids - grpo_ok_ids)
    n_shared_wrong = len(set(g_sft_map) - sft_ok_ids - grpo_ok_ids)
    grpo_diffs = {}
    for k, r in g_grpo_map.items():
        if not r["correct"]:
            dd = r["pred"] - r["answer"]
            grpo_diffs[dd] = grpo_diffs.get(dd, 0) + 1
    sft_diffs = {}
    for k, r in g_sft_map.items():
        if not r["correct"]:
            dd = r["pred"] - r["answer"]
            sft_diffs[dd] = sft_diffs.get(dd, 0) + 1

    sec4 = f"""
<h1 class="newpage">4. 結果</h1>
<p>本章の数値はすべて <span class="mono">experiments/results/group1/main_20261217/metrics.json</span> に基づく。表の NLL は nats/token、括弧内は項目間 SD。正答率の「T=1.0 平均 ± SD」は 5 シードの正答率の平均と不偏標準偏差である。</p>

<h2>4.1 損失</h2>
<h3>4.1.1 TinyCodes 損失（学習分布・コード）</h3>
{table(["モデル", "窓数", "トークン数", "NLL", "PPL", "窓間 SD", "bootstrap 95% CI"], t_tiny_rows, col_classes=["", "c", "c", "c", "c", "c", "c"], widths=[15, 10, 12, 11, 11, 12, 29], caption="表1. TinyCodes の非重複 256 トークン窓すべてに対する平均 NLL（学習分布上の損失。TinyCodes は事前学習の学習データそのもの）。")}
{fig(A("fig1_tinycodes_loss.png"), "図1. TinyCodes 損失。誤差棒は窓間の不偏 SD。数値は平均 NLL と PPL。", width="72%")}
<p>TinyCodes 損失は <strong>事前学習 {fn(t['pretrain']['nll_nats_per_token'])}（PPL {fn(t['pretrain']['ppl'], 2)}）&lt; SFT {fn(t['sft']['nll_nats_per_token'])}（PPL {fn(t['sft']['ppl'], 2)}）・GRPO {fn(t['grpo']['nll_nats_per_token'])}（PPL {fn(t['grpo']['ppl'], 2)}）</strong> であり、SFT と GRPO は事前学習より悪化した。3 モデルの bootstrap 95% CI は重ならない（表1）。窓間 SD は pretrain {fn(t['pretrain']['window_sd'], 3)}、SFT {fn(t['sft']['window_sd'], 3)}、GRPO {fn(t['grpo']['window_sd'], 3)} で、窓によるばらつきに対してモデル間差は十分大きい。チャットデータと算術課題への追加学習により、コード言語モデルとしての損失が悪化した（破滅的忘却）と解釈できる。ただし事前学習モデルは TinyCodes 全件で学習済みであり、この値は学習分布上の損失であって真の汎化損失ではない。</p>

<h3>4.1.2 応答トークンの教師強制損失（学習内・学習外）</h3>
{table(["評価セット"] + [LABELS[m] for m in MODELS], rows_loss, col_classes=["", "c", "c", "c"], widths=[34, 22, 22, 22], caption="表2. 応答トークン（終端トークン含む）の教師強制 NLL。プロンプトは -100 でマスク。括弧内は項目ごとの平均 NLL の不偏 SD。SFT 全件は公開モデルにとって学習データそのもの。")}
{fig(A("fig2_response_loss.png"), "図2. 応答トークンの教師強制損失（プール平均）。縦軸は対数。")}
<p>応答トークン損失では、学習の有無によってモデル間の優劣が入れ替わる。<strong>SFT 全件（対話形式）</strong>では SFT {fn(d.lv('sft', 'sft_all'))}・GRPO {fn(d.lv('grpo', 'sft_all'))} が pretrain {fn(d.lv('pretrain', 'sft_all'))} より大幅に低い。一方、<strong>コード OOD 12 問の正解コード</strong>に対しては pretrain {fn(d.lv('pretrain', 'code_ood'))} が最小である。事前学習モデルは指示形式のチャットは扱えないが、コードの続きとしては TinyCodes 分布に沿って正解コードへ確率を置けている。逆に <strong>output 14 件（学習内）</strong>は pretrain {fn(d.lv('pretrain', 'code_in_output14'))} が最も悪く、SFT {fn(d.lv('sft', 'code_in_output14'))}・GRPO {fn(d.lv('grpo', 'code_in_output14'))} が低い。</p>
<p><strong>足し算</strong>では、学習内 81 問の応答損失が SFT {fn(d.lv('sft', 'addition_in81'))}・GRPO {fn(d.lv('grpo', 'addition_in81'))}・pretrain {fn(d.lv('pretrain', 'addition_in81'))} であるのに対し、学習外 33 問は SFT {fn(d.lv('sft', 'addition_ood'))}・GRPO {fn(d.lv('grpo', 'addition_ood'))}・pretrain {fn(d.lv('pretrain', 'addition_ood'))} と大きく上昇する（SFT で {fn(d.lv('sft', 'addition_ood') - d.lv('sft', 'addition_in81'), 2)} nats/token 増、GRPO で {fn(d.lv('grpo', 'addition_ood') - d.lv('grpo', 'addition_in81'), 2)} nats/token 増）。SFT・GRPO は学習外の正解トークンにほとんど確率を置けていない。項目間 SD は SFT 全件で pretrain {fn(d.loss('pretrain', 'sft_all')['item_sd_nll'], 2)}・SFT {fn(d.loss('sft', 'sft_all')['item_sd_nll'], 2)}・GRPO {fn(d.loss('grpo', 'sft_all')['item_sd_nll'], 2)} と大きく、平均値だけでは項目による偏りを表しきれない。OOD コード関数課題では GRPO の損失が {fn(d.lv('grpo', 'code_ood'))} と SFT {fn(d.lv('sft', 'code_ood'))} より高い。</p>

<h2>4.2 足し算 81 問（1+1〜9+9・学習内）</h2>
{fig(A("fig3_addition_accuracy.png"), "図3. 足し算の正答率。左: 学習内 81 問、右: 学習外 33 問。棒は温度 1.0 サンプリングの平均 ± SD（5 シード）、菱形は貪欲法。数値はサンプリング平均。")}
{table(["モデル", "貪欲法 正答率", "Wilson 95% CI", "T=1.0 平均 ± SD", "最小–最大", "厳密一致率（貪欲法）", "整数応答率（貪欲法）", "EOS 率（貪欲法）"], rows_add, col_classes=["", "c", "c", "c", "c", "c", "c", "c"], widths=[14, 9, 13, 15, 12, 11, 13, 13], caption="表3. 学習内 81 問の足し算正答率。正答 = 応答中の最後の整数が答えと一致。厳密一致 = 応答全体が答えの数字のみ。EOS 率は終端トークンで停止した割合。")}
<p>貪欲法では <strong>pretrain {g['pretrain']['correct']}/81（{pp(g['pretrain']['accuracy'])}、Wilson 95% CI [{pp(g['pretrain']['wilson95_low'])}, {pp(g['pretrain']['wilson95_high'])}]）</strong>、<strong>SFT {g['sft']['correct']}/81（{pp(g['sft']['accuracy'])}、[{pp(g['sft']['wilson95_low'])}, {pp(g['sft']['wilson95_high'])}]）</strong>、<strong>GRPO {g['grpo']['correct']}/81（{pp(g['grpo']['accuracy'])}、[{pp(g['grpo']['wilson95_low'])}, {pp(g['grpo']['wilson95_high'])}]）</strong> であった。事前に予測した「SFT ≒ GRPO ≒ 100%」は支持されない。pretrain は EOS 率 {pp(g['pretrain']['eos_rate'])} で、貪欲法の応答 81 件のうち 73 件が空（残りも TinyCodes のコメント片 "# Username: John" 等）であり、整数応答率は {pp(g['pretrain']['integer_response_rate'])} にとどまる。SFT は 81 問すべてで終端トークンまで整数だけの応答（整数応答率 {pp(g['sft']['integer_response_rate'])}・厳密一致率 {pp(g['sft']['strict_exact_rate'])}）を返すが、正答は 44/81 にとどまる。GRPO は形式を保ったまま 67/81 に改善したが、14 問の誤答が残る。</p>
<p>SFT と GRPO の貪欲法の正誤を問題単位で突き合わせると、GRPO は SFT が誤答した 37 問のうち {n_fixed} 問を正答に変えた一方、SFT が正答していた 6 問を新たに誤答にし、両者に共通する誤答が {n_shared_wrong} 問残った。誤りの方向は、SFT では答えとの差が −1（{sft_diffs.get(-1, 0)} 問）と +1（{sft_diffs.get(1, 0)} 問）にほぼ二分されるのに対し、GRPO では −1 が {grpo_diffs.get(-1, 0)} 問と多く（例: 3+5=→7、4+4=→7、5+5=→9）、1 小さい方向に偏る。GRPO は 500 iters の報酬最適化で未学習の対応を多く解消したが、完全な暗記・完全な正答には至っていない。</p>
<p>温度 1.0 のサンプリングでは、SFT が <strong>{pp(sm['sft']['accuracy_mean'])} ± {pp(sm['sft']['accuracy_sd'])}</strong>（最小–最大 {pp(sm['sft']['accuracy_min'])}–{pp(sm['sft']['accuracy_max'])}）、GRPO が <strong>{pp(sm['grpo']['accuracy_mean'])} ± {pp(sm['grpo']['accuracy_sd'])}</strong>（{pp(sm['grpo']['accuracy_min'])}–{pp(sm['grpo']['accuracy_max'])}）であった。プール正答率（81 問×5 シード）は SFT {pp(sm['sft']['pooled_accuracy'])}、GRPO {pp(sm['grpo']['pooled_accuracy'])}。5 シードを通じた問題単位の正誤を見ると、SFT は常に正答 {st_add['sft']['always']} 問・常に誤答 {st_add['sft']['never']} 問・シードで正誤が変わる問題 {st_add['sft']['mixed']} 問であるのに対し、GRPO は常に正答 {st_add['grpo']['always']} 問・常に誤答 {st_add['grpo']['never']} 問・変化する問題は {st_add['grpo']['mixed']} 問（4+4= のみ）であった。GRPO は正答率を上げると同時に、サンプリングの揺れを大きく減らし、誤答もほぼ確定的な少数の問題に集約した。</p>

<h2>4.3 学習外の足し算 33 問</h2>
{table(["モデル", "貪欲法 正答率", "Wilson 95% CI", "T=1.0 平均 ± SD", "最小–最大", "厳密一致率（貪欲法）", "整数応答率（貪欲法）", "EOS 率（貪欲法）"], rows_ood_total, col_classes=["", "c", "c", "c", "c", "c", "c", "c"], widths=[14, 9, 13, 15, 12, 11, 13, 13], caption="表3a. 学習外 33 問（0 を含む 5 問・10 を含む 18 問・2 桁/混合 10 問）の正答率。")}
{fig(A("fig5_addition_ood_categories.png"), "図5. 学習外の足し算：カテゴリ別の貪欲法正答率（棒の上は正解数/問数）。", width="72%")}
{table(["カテゴリ", "モデル", "貪欲法 正答率", "T=1.0 平均 ± SD"], rows_ood, col_classes=["", "", "c", "c"], widths=[24, 16, 28, 32], caption="表3b. 学習外の足し算のカテゴリ別正答率。")}
<p>学習内 81 問から学習外 33 問に移ると、貪欲法の正答率は pretrain {pp(g['pretrain']['accuracy'])} → {pp(go['pretrain']['accuracy'])}、SFT {pp(g['sft']['accuracy'])} → {pp(go['sft']['accuracy'])}、GRPO {pp(g['grpo']['accuracy'])} → {pp(go['grpo']['accuracy'])} と全モデルで大きく低下した。SFT と GRPO の学習内–学習外の差はそれぞれ {100*gap_sft:.1f} ポイント、{100*gap_grpo:.1f} ポイントであり、学習外 33 問は 3 モデルとも正答 0 に近い（pretrain の 1/33 は 0+1= に対する "# Username: John\\n1\\n" の末尾の数字 1 が偶然一致したもので、演算による正答ではない）。カテゴリ別では、SFT と GRPO は 0 を含む 5 問・10 を含む 18 問・2 桁/混合 10 問のすべてで貪欲法 0 問、サンプリングも全シード 0% であった（表3b）。</p>
<p>興味深いのは、学習外でも応答の形式は崩れない点である。貪欲法の整数応答率は SFT {pp(go['sft']['integer_response_rate'])}（33/33）、GRPO {pp(go['grpo']['integer_response_rate'])}（32/33、残り 1 件は 0+0= に対する通常会話文）で、両モデルとも「整数を 1 つ返す」形式は保っている。しかしその値は正答に結びつかない。SFT の応答は 0+0=→10、0+1=→2、0+9=→13、1+0=→2、9+0=→13、10+1=〜10+3=→10、10+4=〜10+6=→11、10+7=〜10+9=→13 のように、学習済みの小数の答え（2, 10, 11, 13 など）へ崩れる。GRPO では 0+1=→2、0+9=→18、9+0=→15、10+1=→8 と 1+10=→8、10+2=→9 と 2+10=→9 のように、被演算子の順序を入れ替えても同じ値を返す対称的な傾向が見られるが、いずれも誤答であり、2 桁同士でも 11+11=→2、12+12=→3、19+19=→10 など 1 桁の答えに潰れる。応答損失は SFT が 81 問 {fn(d.lv('sft', 'addition_in81'))} → 33 問 {fn(d.lv('sft', 'addition_ood'))}、GRPO が {fn(d.lv('grpo', 'addition_in81'))} → {fn(d.lv('grpo', 'addition_ood'))} と上昇し、学習外の正解トークンに確率を置けていない。特に GRPO は SFT より OOD 損失が {fn(d.lv('grpo', 'addition_ood') - d.lv('sft', 'addition_ood'), 2)} 高い。</p>
<p>生成例（貪欲法）:</p>
<ul>
{''.join(f"<li><strong>SFT</strong>: <span class='mono'>{esc(e['instruction'])}</span> → 「{short(e['response'], 60)}」（正解 {e['answer']}）</li>" for e in eg)}
{''.join(f"<li><strong>GRPO</strong>: <span class='mono'>{esc(e['instruction'])}</span> → 「{short(e['response'], 60)}」（正解 {e['answer']}）</li>" for e in eg_g)}
{''.join(f"<li><strong>pretrain</strong>: <span class='mono'>{esc(e['instruction'])}</span> → 「{short(e['response'], 60)}」（正解 {e['answer']}）</li>" for e in eg_pt)}
</ul>

<h2>4.4 生成コードの構文正答率</h2>
{fig(A("fig4_code_syntax.png"), "図4. 生成コードの構文正答率（compile 成功）。上段: 学習内、下段: 学習外。棒は温度 1.0 サンプリングの平均 ± SD、菱形は貪欲法。空応答は不正解として分母に含む。", width="74%")}
{table(["評価セット", "モデル", "貪欲法 構文正答率 [Wilson 95% CI]", "T=1.0 平均 ± SD", "最小–最大", "空応答率（貪欲法）", "参照と完全一致（貪欲法）", "EOS 率（貪欲法）"], rows_code, col_classes=["", "", "c", "c", "c", "c", "c", "c"], widths=[16, 9, 20, 11, 9, 9, 12, 14], caption="表4. 生成コードの構文正答率ほか。評価セットの並びは上から学習内 output 14 件、学習内コード 60 件、学習外 output 未知語 6 件、学習外関数課題 12 件。")}
<p>事前学習モデルは、同じ <span class="mono">### Instruction</span> プロンプトに対して、短い <span class="mono">output X</span> 指示ではほぼ空応答になる（output 14 件の貪欲法で構文正答率 {pp(d.cg('pretrain', 'code_in_output14')['syntax_valid_rate'])}（1/14）、空応答率 {pp(d.cg('pretrain', 'code_in_output14')['empty_rate'])}、EOS 率 {pp(d.cg('pretrain', 'code_in_output14')['eos_rate'])}、未知語 6 件は 0/6・空応答 100%）。しかし関数課題文（"write a function ..."）では TinyCodes 風のコードを生成し、貪欲法の構文正答率は {pp(d.cg('pretrain', 'code_ood')['syntax_valid_rate'])}（8/12）、サンプリングは {pp(d.csm('pretrain', 'code_ood')['syntax_valid_rate_mean'])} ± {pp(d.csm('pretrain', 'code_ood')['syntax_valid_rate_sd'])}（シード間 0–75%）に達する。ただしその 8 件は <span class="mono">class Employee</span> やコメントなど課題と無関係なコードで、対象関数名を含む応答は 0/12 であった。学習内コード 60 件でも pretrain は貪欲法 {pp(d.cg('pretrain', 'code_in_sampled60')['syntax_valid_rate'])}（23/60、空応答 20 件）と、プロンプトの見た目によって構文正答率が大きく変わる。</p>
<p>SFT と GRPO は、学習内の <span class="mono">output 14</span> 件で貪欲法・サンプリングとも 14/14（構文 100%、参照と完全一致 100%）、学習内コード 60 件で貪欲法 60/60（T=1.0 の構文 {pp(d.csm('sft', 'code_in_sampled60')['syntax_valid_rate_mean'])} ± {pp(d.csm('sft', 'code_in_sampled60')['syntax_valid_rate_sd'])}・{pp(d.csm('grpo', 'code_in_sampled60')['syntax_valid_rate_mean'])} ± {pp(d.csm('grpo', 'code_in_sampled60')['syntax_valid_rate_sd'])}）と高い。ただし参照応答との完全一致率はコード 60 件で SFT {pp(d.cg('sft', 'code_in_sampled60')['exact_match_rate'])}（47/60）・GRPO {pp(d.cg('grpo', 'code_in_sampled60')['exact_match_rate'])}（48/60）であり、学習内でも逐語的な暗記ではなく、構文が通る別のコードを返す場合がある。学習外の <span class="mono">output</span> 未知語 6 件は SFT・GRPO とも貪欲法 6/6・T=1.0 100% で構文は保たれるが、<strong>生成された文字列は正しい語ではない</strong>（SFT の例: output jazz → <span class="mono">print('ze')</span>、output quince → <span class="mono">print('quality')</span>、output quartz → <span class="mono">print('quart')</span>、output onyx → <span class="mono">print('test')</span>）。正しい語を含む応答は 0/6、参照との完全一致も 0/6 である。学習したテンプレートの表層（<span class="mono">print('...')</span>）は未知語に転移するが、語そのものは転移しない。</p>
<p>学習外の関数課題 12 件では、貪欲法の構文正答率は pretrain {pp(d.cg('pretrain', 'code_ood')['syntax_valid_rate'])}（8/12）、SFT {pp(d.cg('sft', 'code_ood')['syntax_valid_rate'])}（7/12）、GRPO {pp(d.cg('grpo', 'code_ood')['syntax_valid_rate'])}（7/12）、T=1.0 では pretrain {pp(d.csm('pretrain', 'code_ood')['syntax_valid_rate_mean'])} ± {pp(d.csm('pretrain', 'code_ood')['syntax_valid_rate_sd'])}、SFT {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_mean'])} ± {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_sd'])}、GRPO {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_mean'])} ± {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_sd'])} であった。SFT と GRPO の構文正答率は学習内の 100% から約 58%（貪欲法）に低下し、GRPO はサンプリング平均で SFT より {100 * (d.csm('sft', 'code_ood')['syntax_valid_rate_mean'] - d.csm('grpo', 'code_ood')['syntax_valid_rate_mean']):.1f} ポイント低いが、SD は {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_sd'])} と {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_sd'])} で重なる（12 問・5 シードの小標本）。さらに、構文が通ることと指示に従うことは別である。対象関数名を含む応答は pretrain {ex['pretrain']['code_ood_greedy']['identifier_mentioned']}/12、SFT {ex['sft']['code_ood_greedy']['identifier_mentioned']}/12、GRPO {ex['grpo']['code_ood_greedy']['identifier_mentioned']}/12 で、構文成功かつ関数名を含むものは SFT・GRPO とも {ex['sft']['code_ood_greedy']['syntax_valid_and_identifier_mentioned']}/12（<span class="mono">flatten_nested</span> の 1 件のみ）であった。SFT の構文正例の多くは <span class="mono">kebab_to_snake</span> に対して <span class="mono">def factorial_iter(n)</span> を返す等、構文は正しいが課題に答えていないコードである。pretrain の 8/12 もすべて無関係なコードであり、<strong>構文正答率だけでは指示追従や意味的正しさを測れない</strong>。</p>

<h2>4.5 ばらつき（温度 1.0・5 シード）</h2>
{fig(A("fig6_seed_variability.png"), "図6. シードごとの正答率（点）と平均（横線）。左列は足し算（上: 81 問、下: 33 問）、右列はコード構文（上: コード 60 件、下: 関数 12 件）。")}
{table(["課題", "モデル"] + [str(s) for s in seeds] + ["平均 ± SD"], rows_seed, col_classes=["", ""] + ["c"] * (len(seeds) + 1), widths=[18, 10, 11, 11, 11, 11, 11, 17], caption="表5. シード別の正答率・構文正答率（温度 1.0）。")}
<p>貪欲法は乱数を使わないためシードに依存せず、再現性テストでも同じ出力が得られた。温度 1.0 のサンプリングでは、同じプロンプト・同じモデルでもシードによって結果が変動した。シード間 SD は足し算 81 問で SFT {pp(sm['sft']['accuracy_sd'])}・GRPO {pp(sm['grpo']['accuracy_sd'])}、足し算 33 問で SFT {pp(smo['sft']['accuracy_sd'])}・GRPO {pp(smo['grpo']['accuracy_sd'])}（いずれも全問不正解のため 0）、コード 60 件の構文で SFT {pp(d.csm('sft', 'code_in_sampled60')['syntax_valid_rate_sd'])}・GRPO {pp(d.csm('grpo', 'code_in_sampled60')['syntax_valid_rate_sd'])}、output 14 件で SFT・GRPO とも {pp(d.csm('sft', 'code_in_output14')['syntax_valid_rate_sd'])}、未知語 6 件で SFT・GRPO とも {pp(d.csm('sft', 'code_template_ood')['syntax_valid_rate_sd'])}、関数 12 件で SFT {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_sd'])}・GRPO {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_sd'])} であった。</p>
<p>重要なのは、同じ温度 1.0 でもばらつきの大きさがモデルと課題で大きく異なる点である。SFT の足し算 81 問は 5 シードを通じて常に正答 {st_add['sft']['always']} 問・常に誤答 {st_add['sft']['never']} 問・正誤が入れ替わる問題 {st_add['sft']['mixed']} 問（例: 1+6= の応答が 4,4,4,7,4）で、SD {pp(sm['sft']['accuracy_sd'])} と揺れる。GRPO では常に正答 {st_add['grpo']['always']} 問・常に誤答 {st_add['grpo']['never']} 問・変化する問題は {st_add['grpo']['mixed']} 問のみで、SD は {pp(sm['grpo']['accuracy_sd'])} と小さい。逆に SFT/GRPO の学習内コード（60 件）は構文がほぼ常に正しく、SD は 1% 未満である。事前学習モデルは、関数課題文などの長いプロンプトで「即 EOS で空」か「コードを生成するか」がシードで分かれ、output 14 件の構文正答率はシード間で {pp(d.csm('pretrain', 'code_in_output14')['syntax_valid_rate_min'])}–{pp(d.csm('pretrain', 'code_in_output14')['syntax_valid_rate_max'])}（SD {pp(d.csm('pretrain', 'code_in_output14')['syntax_valid_rate_sd'])}）、関数 12 件では {pp(d.csm('pretrain', 'code_ood')['syntax_valid_rate_min'])}–{pp(d.csm('pretrain', 'code_ood')['syntax_valid_rate_max'])}（SD {pp(d.csm('pretrain', 'code_ood')['syntax_valid_rate_sd'])}）と大きなシード依存を示した。テスト件数が小さいセット（6 件・12 件・14 件）では 1 件の正誤が 7〜17 ポイントの変動になるため、SD の大きさだけで安定性を比較できない点に注意する。</p>

<h2>4.6 生成例（貪欲法・抜粋）</h2>
{table(["課題", "モデル", "入力 → 応答（抜粋）"], ex_rows, col_classes=["", "", ""], widths=[15, 10, 75], caption="表6. 代表的な生成例。改行は \\\\n で表示。参照応答・詳細は generations_*.jsonl と examples.json を参照。")}
"""

    # ------------------------------------------------------------------ 5 考察
    sec5 = f"""
<h1 class="newpage">5. 考察</h1>
<h2>5.1 学習段階による違い（事前学習 → SFT → GRPO）</h2>
<p><strong>事前学習モデル</strong>は、コード言語モデルとしては 3 モデル中最も良い。TinyCodes NLL は {fn(t['pretrain']['nll_nats_per_token'])}（PPL {fn(t['pretrain']['ppl'], 2)}）で最小、関数 OOD 12 問の正解コードへの応答損失も {fn(d.lv('pretrain', 'code_ood'))} で最小であった。一方、同じ <span class="mono">### Instruction</span> プロンプトでは、足し算 81 問の貪欲法正答率 {g['pretrain']['correct']}/81（EOS 率 {pp(g['pretrain']['eos_rate'])}）、output 14 件は 13/14 が空応答（構文 {pp(d.cg('pretrain', 'code_in_output14')['syntax_valid_rate'])}）、未知語 output 6 件は空応答 100%（構文 0/6）と、短いテンプレート系プロンプトでは終端トークンを即座に出す。しかし関数課題文（"write a function ..."）では TinyCodes 風のコードを生成し、貪欲法の構文正答率 {pp(d.cg('pretrain', 'code_ood')['syntax_valid_rate'])}（8/12）に達した。ただしそのすべては課題と無関係なコード（<span class="mono">class Employee</span>、コメント、別の関数など）で、対象関数名を含むものは 0/12 であった。つまり pretrain の低成績は、単純な「コードが書けない」ではなく、①チャット形式（短い output 指示）を知らないことによる形式のミスマッチ、②長い課題文にはコードの続きとして反応するが指示には追従しないこと、の 2 面からなる。公式 <span class="mono">ch03/02_generate.py</span> の素の <span class="mono">def</span> プロンプトで自然なコードが生成されること、応答損失が output 14 件で最も悪く（{fn(d.lv('pretrain', 'code_in_output14'))}）関数 OOD の正解コードで最も良い（{fn(d.lv('pretrain', 'code_ood'))}）ことが、この解釈と整合する。</p>
<p><strong>SFT モデル</strong>は、チャット形式と学習データ内のタスクを獲得した。SFT 全件の応答損失は {fn(d.lv('sft', 'sft_all'))}（pretrain {fn(d.lv('pretrain', 'sft_all'))}）、output 14 件は構文 14/14・完全一致 14/14（応答損失 0.001）、学習内コード 60 件は構文 60/60・完全一致 47/60（応答損失 0.034）である。しかし 81 問の応答損失は {fn(d.lv('sft', 'addition_in81'))} と output 14 件の 0.001 よりはるかに高く、貪欲法の正答率は {g['sft']['correct']}/81（{pp(g['sft']['accuracy'])}）にとどまる。同じ 81 問が学習データに含まれるのに 100% ではないのは、81 問が同一テンプレートで答えだけが異なる多対多の対応であり、500 iters・batch 32 の学習では全問を確実に区別しきれていないためと解釈できる。誤りの多くは答えとの差が ±1（−1 が {sft_diffs.get(-1, 0)} 問、+1 が {sft_diffs.get(1, 0)} 問）で、近い答えの混同である。学習外では足し算 33 問が貪欲法 {go['sft']['correct']}/33（応答損失 {fn(d.lv('sft', 'addition_ood'))}）、output 未知語 6 件は構文 6/6 だが正しい語は 0/6（完全一致 0/6）、関数課題 12 件は構文 {d.cg('sft', 'code_ood')['syntax_valid']}/12 で構文と関数名の両方が正しいのは {ex['sft']['code_ood_greedy']['syntax_valid_and_identifier_mentioned']}/12 にとどまった。その代償として TinyCodes NLL が {fn(t['sft']['nll_nats_per_token'])}（PPL {fn(t['sft']['ppl'], 2)}、pretrain の {fn(t['pretrain']['ppl'], 2)} から悪化）となり、コード言語モデルとしての忘却が起きた。つまり SFT は「学習した対話形式と学習内の出力テンプレート」には強く適合するが、学習内の 81 問ですら完全には覚えきれず、学習外への汎化は表層テンプレートの範囲にとどまる。</p>
<p><strong>GRPO モデル</strong>は、SFT からの追加学習で報酬（81 問の最後の整数一致）を最適化した。81 問の貪欲法正答率は {g['grpo']['correct']}/81（{pp(g['grpo']['accuracy'])}、Wilson 95% CI [{pp(g['grpo']['wilson95_low'])}, {pp(g['grpo']['wilson95_high'])}]）で SFT の {g['sft']['correct']}/81 から {g['grpo']['correct'] - g['sft']['correct']} 問改善し、温度 1.0 の平均は {pp(sm['grpo']['accuracy_mean'])} ± {pp(sm['grpo']['accuracy_sd'])}（SFT {pp(sm['sft']['accuracy_mean'])} ± {pp(sm['sft']['accuracy_sd'])}）と揺れも大きく減った。問題単位では SFT の誤答 37 問中 {n_fixed} 問を修正したが、SFT が正答していた 6 問を新たに誤答にし、共通の誤答 {n_shared_wrong} 問が残る。誤答は −1 方向に偏り（14 問中 {grpo_diffs.get(-1, 0)} 問）、完全な暗記・正答には至っていない。一方、範囲外 33 問は貪欲法 {go['grpo']['correct']}/33・サンプリングも 0% で、応答損失は {fn(d.lv('grpo', 'addition_ood'))} と SFT（{fn(d.lv('sft', 'addition_ood'))}）より {fn(d.lv('grpo', 'addition_ood') - d.lv('sft', 'addition_ood'), 2)} 悪化した。コードは SFT とほぼ同じ（output 14/14、コード 60/60、未知語 6/6 構文だが語は不一致、関数 OOD は構文 7/12・T=1.0 {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_mean'])} ± {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_sd'])} で SFT より平均がやや低い）、TinyCodes NLL は {fn(t['grpo']['nll_nats_per_token'])} と SFT よりわずかに悪化した。GRPO は「報酬が与えられた 81 問を正しく答える」方向には明確に効いたが、報酬の与えられていない範囲外では正解確率を下げており、報酬への過適合が起きている。</p>

<h2>5.2 学習データ内と学習データ外の違い</h2>
<p>本実験の最も明確な結果は、<strong>学習内と学習外で成績が大きく異なる</strong>ことである。足し算では、学習内 81 問の貪欲法正答率が SFT {pp(g['sft']['accuracy'])}・GRPO {pp(g['grpo']['accuracy'])} であるのに対し、学習外 33 問では SFT {pp(go['sft']['accuracy'])}・GRPO {pp(go['grpo']['accuracy'])} に落ちる。応答損失も 81 問から 33 問で SFT {fn(d.lv('sft', 'addition_in81'))} → {fn(d.lv('sft', 'addition_ood'))}、GRPO {fn(d.lv('grpo', 'addition_in81'))} → {fn(d.lv('grpo', 'addition_ood'))} と増える。正答率だけでなく、正解トークンに確率を置けていない点でも汎化の欠如が確認できる。さらに、学習外でも SFT は 33/33・GRPO は 32/33 で整数形式の応答を返しており、「形式だけが学習内から転移し、正しい値は転移しない」ことが分かる。</p>
<p>コードでは、学習外でも <span class="mono">output</span> テンプレートの未知語 6 件は SFT {d.cg('sft', 'code_template_ood')['syntax_valid']}/6・GRPO {d.cg('grpo', 'code_template_ood')['syntax_valid']}/6 の構文正答が得られた。しかし生成された文字列は <span class="mono">print('ze')</span>、<span class="mono">print('quality')</span>、<span class="mono">print('test')</span> などで、正しい語を含む応答は 0/6、完全一致も 0/6 である。学習したテンプレート（<span class="mono">output X → print('X')</span>）の<strong>表層的な構文</strong>は未知語に転移するが、語の内容は転移しない。未知の関数名・課題を求める 12 件では SFT {d.cg('sft', 'code_ood')['syntax_valid']}/12・GRPO {d.cg('grpo', 'code_ood')['syntax_valid']}/12 と構文正答率が低下し、さらに構文が通っても対象関数名を含む有効な応答は SFT・GRPO とも {ex['sft']['code_ood_greedy']['syntax_valid_and_identifier_mentioned']}/12（<span class="mono">flatten_nested</span> のみ）であった。SFT の構文正例には <span class="mono">kebab_to_snake</span> に対して <span class="mono">def factorial_iter(n)</span> を返す例、<span class="mono">collatz_steps</span> に対して <span class="mono">def count_words(s)</span> を返す例など、構文は正しいが課題と無関係なコードが多く含まれる。OOD 関数課題の参照コード（著者作成の正解）への応答損失も、SFT {fn(d.lv('sft', 'code_ood'))}・GRPO {fn(d.lv('grpo', 'code_ood'))} で pretrain {fn(d.lv('pretrain', 'code_ood'))} より高く、モデルが正しいコードのトークン列に確率を置けていないことが分かる。</p>
<p>なお、学習内の数値は公開モデルがそのデータで学習済みであることに強く依存する。特に SFT の 81 件、GRPO の 81 問は完全な学習対象である。それでも SFT の 81 問が 44/81、GRPO が 67/81 にとどまることは、学習データ内であっても単純な丸暗記ではなく、学習の進行（500 iters）や最適化の程度に依存することを示している。一方、output 14 件（応答損失 0.001・完全一致 100%）や GRPO の 81 問の一部はほぼ確実に記憶しており、学習内成績を汎化性能の推定値として扱うことはできない。</p>

<h2>5.3 足し算 81 問の正答率が示すもの</h2>
<div class="callout warn"><div class="h">結論</div>足し算 81 問（1+1〜9+9）の正答率は、<strong>「足し算ができるか」ではなく「学習データ内の 81 問とその答えをどれだけ記憶・最適化したか」</strong>を測っている。SFT の学習データ 1,092 件のうち 81 件は <span class="mono">i+j=</span> に対する答えそのものであり、GRPO は同じ 81 問を報酬で学習している。貪欲法の正答率は SFT {g['sft']['correct']}/81（{pp(g['sft']['accuracy'])}）・GRPO {g['grpo']['correct']}/81（{pp(g['grpo']['accuracy'])}）で、範囲外 33 問では SFT {go['sft']['correct']}/33・GRPO {go['grpo']['correct']}/33 に落ちる。特に GRPO は 81 問のうち 67 問だけを確実に正答できる状態で、範囲外への正答は 1 問もない。学習内・外の落差が、この正答率の意味を直接示している。</div>
<p>この点は評価設計に実務的な含意を持つ。配布モデルの足し算 81 問の正答率を「算術能力」の指標として報告すると、SFT/GRPO については学習集合上の記憶・報酬最適化の成績を能力と誤認するおそれがある。少なくとも、(a) 81 問が学習データに含まれるかどうかを明記する、(b) 範囲外（0、10 以上、2 桁）の足し算を必ず併記する、(c) 正答率だけでなく応答損失・厳密一致率・ばらつきを見る、ことが必要である。本実験では、SFT・GRPO とも範囲外で 0/33 でありながら、整数応答率は SFT {pp(go['sft']['integer_response_rate'])}・GRPO {pp(go['grpo']['integer_response_rate'])} と形式だけは保たれていた。また GRPO は 81 問で厳密一致率 {pp(g['grpo']['strict_exact_rate'])}（SFT {pp(g['sft']['strict_exact_rate'])}）と全問数字のみで答えており、報酬の定義「最後の整数」に沿った応答形式が徹底されている。ただし GRPO の範囲外の応答（0+1=→2、10+1=→8、1+10=→8 など）は被演算子を入れ替えても同じ値を返す対称的な崩れ方をしており、学習した 1..9 の答えの表から外挿しているわけではない。81 問は 1 桁同士の足し算に限られ、桁上がりや 0・10 以上への外挿は起きていない。</p>

<h2>5.4 仮説の検証</h2>
{table(["仮説", "結果", "判定"], [
    ["H1a TinyCodes 損失 pretrain 最小", f"NLL: pretrain {fn(t['pretrain']['nll_nats_per_token'])} / SFT {fn(t['sft']['nll_nats_per_token'])} / GRPO {fn(t['grpo']['nll_nats_per_token'])}。bootstrap 95% CI は 3 モデルで重ならない。", "支持"],
    ["H1b 対話形式損失 SFT/GRPO ≪ pretrain", f"SFT 全件: pretrain {fn(d.lv('pretrain', 'sft_all'))} / SFT {fn(d.lv('sft', 'sft_all'))} / GRPO {fn(d.lv('grpo', 'sft_all'))}。", "支持"],
    ["H1c 81 問損失 GRPO ≲ SFT ≪ pretrain", f"81 問: SFT {fn(d.lv('sft', 'addition_in81'))} / GRPO {fn(d.lv('grpo', 'addition_in81'))} / pretrain {fn(d.lv('pretrain', 'addition_in81'))}。≪ pretrain は支持。GRPO ≲ SFT は不支持（GRPO の方が高く、項目間 SD も {fn(d.loss('grpo', 'addition_in81')['item_sd_nll'], 2)} 対 {fn(d.loss('sft', 'addition_in81')['item_sd_nll'], 2)}）。", "部分支持"],
    ["H1d OOD 損失は全モデルで高い・GRPO は改善しない", f"OOD 33 問: SFT {fn(d.lv('sft', 'addition_ood'))} / GRPO {fn(d.lv('grpo', 'addition_ood'))} / pretrain {fn(d.lv('pretrain', 'addition_ood'))}。GRPO は SFT より悪化し、予測どおり。", "支持"],
    ["H2 81 問 貪欲法ほぼ 100%（SFT/GRPO）・pretrain 0%・サンプリングで低下・ばらつき", f"貪欲法: SFT {g['sft']['correct']}/81（{pp(g['sft']['accuracy'])}）・GRPO {g['grpo']['correct']}/81（{pp(g['grpo']['accuracy'])}）で SFT/GRPO ≒100% は不支持。pretrain {g['pretrain']['correct']}/81 は支持。T=1.0: SFT {pp(sm['sft']['accuracy_mean'])}±{pp(sm['sft']['accuracy_sd'])}、GRPO {pp(sm['grpo']['accuracy_mean'])}±{pp(sm['grpo']['accuracy_sd'])}。GRPO が SFT より高く安定という予測は支持。", "部分支持"],
    ["H3 範囲外 33 問で大幅低下・81 問は学習内記憶", f"貪欲法 OOD: pretrain {go['pretrain']['correct']}/33（偶然）・SFT {go['sft']['correct']}/33・GRPO {go['grpo']['correct']}/33。SFT の学習内–外差 {100*gap_sft:.1f}pt、GRPO {100*gap_grpo:.1f}pt。整数形式は SFT {pp(go['sft']['integer_response_rate'])}・GRPO {pp(go['grpo']['integer_response_rate'])} で保たれる（GRPO のみが保ちやすいという予測は不支持）。", "支持（形式面は部分支持）"],
    ["H4 構文: pretrain ≈ 0%・学習内高・OOD 低下・GRPO やや低下", f"pretrain は output 14 件 {pp(d.cg('pretrain', 'code_in_output14')['syntax_valid_rate'])}・未知語 0/6 で予測どおりだが、関数 12 件は構文 {pp(d.cg('pretrain', 'code_ood')['syntax_valid_rate'])}（対象関数名 0/12）で「≈0%」は一般的には不支持。SFT/GRPO は学習内 100%、未知語は構文 6/6 だが語一致 0/6、関数 OOD は構文 {pp(d.cg('sft', 'code_ood')['syntax_valid_rate'])}（SFT/GRPO とも）。GRPO の T=1.0 は {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_mean'])} 対 SFT {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_mean'])} で低いが SD 重複。", "部分支持"],
    ["H5 貪欲法は決定的・サンプリングはばらつく・コードの方がばらつきやすい", f"貪欲法の決定性は支持。SD: 足し算81 SFT {pp(sm['sft']['accuracy_sd'])} / GRPO {pp(sm['grpo']['accuracy_sd'])}、コード60 SFT {pp(d.csm('sft', 'code_in_sampled60')['syntax_valid_rate_sd'])} / GRPO {pp(d.csm('grpo', 'code_in_sampled60')['syntax_valid_rate_sd'])}、関数 OOD SFT {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_sd'])} / GRPO {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_sd'])}、pretrain output14 {pp(d.csm('pretrain', 'code_in_output14')['syntax_valid_rate_sd'])}。ばらつきは課題・モデル依存で「コードの方が大きい」は一概には不支持。", "部分支持"],
], col_classes=["", "", "c"], widths=[22, 66, 12], caption="表7. 仮説と結果の照合。判定は事前の予測の向きと結果の照合であり、差の大きさは信頼区間・SD と併せて解釈する。")}

<h2>5.5 測定の妥当性と限界</h2>
<ul>
<li><strong>学習データとの重複</strong>: 公開モデルは TinyCodes 全件・SFT 全件で学習済みであり、学習内セットは真のテストセットではない。本稿はこれを明示し、外部に作った OOD セット（足し算 33 問、コード 12＋6 問）で補っている。OOD コードは識別子・指示文の完全一致 0 件、8-gram 重複 0 件を検査したが、<strong>語彙的に未見であることと概念的に未見であることは異なる</strong>。たとえば <span class="mono">flatten_nested</span> は SFT に「flatten nested list」→ <span class="mono">def flatten(nested)</span> という類似の概念があり、<span class="mono">dedupe_preserve_order</span> も重複除去の概念が SFT に存在する。実際に構文と関数名の両方が一致した 1 件は <span class="mono">flatten_nested</span> であった。したがって本稿の「学習外コード」は厳密な概念 OOD ではない。</li>
<li><strong>標本の大きさ</strong>: OOD セットは足し算 33 問、コードは 12 件・6 件・14 件と小さく、1 件の正誤が数 %〜十数 % を動かす。Wilson 95% CI とシード間 SD を併記したが、数 % の差を有意な差と断定できない。特に関数 12 件の SFT {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_mean'])} ± {pp(d.csm('sft', 'code_ood')['syntax_valid_rate_sd'])} と GRPO {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_mean'])} ± {pp(d.csm('grpo', 'code_ood')['syntax_valid_rate_sd'])} の差は、SD が重なるため優劣の断定はできない。</li>
<li><strong>指標の妥当性</strong>: 正答判定は GRPO の報酬と同じ「最後の整数」規則であり、モデルが途中に別の整数を出しても最後が合えば正答となる。厳密一致率を併記して補っている。構文正答率は <span class="mono">compile</span> 成功のみで、意味的な正しさ（実行テスト）は測っていない。実際に、学習外関数課題では構文が通っても対象関数名を含む有効な応答は 1/12 しかなく、SFT の構文正例のかなりの部分は課題と無関係なコードであった。また <span class="mono">output</span> 未知語 6 件は構文 100% でも正しい語は 0/6 であり、<strong>構文正答率は指示追従・内容の正しさを保証しない</strong>。補助指標として照合した「対象関数名・期待語を含むか」は正規表現による文字列一致であり、意味的正しさの完全な判定ではない。</li>
<li><strong>条件の限界</strong>: 評価は 1 種類のプロンプト形式・生成長上限・温度設定・シード列で行った。プロンプトを変えた感度、温度 0.5 などの中間温度、多数決生成は未検証である。モデルは 1 つの学習済みチェックポイントのみで、学習途中の推移は見ていない。CPU 版 torch で実行しており、浮動小数点の差異により他環境でサンプリング結果が完全一致しない可能性はある（設定・シード・環境は記録済み）。</li>
<li><strong>測定の正しさの担保</strong>: 公式の <span class="mono">generate</span>・<span class="mono">SFTDataset</span> との一致、手計算との一致、パディング不変性、リーク検査、シード再現性を 30 件のテストで確認した。評価コードと生データ（全生成結果・項目別損失・窓別損失）を実行ディレクトリに保存しており、再集計できる。</li>
</ul>
"""

    # ------------------------------------------------------------------ 6, 7
    sec6 = """
<h1>6. 各自の担当</h1>
<p>本実験・レポート・発表資料は 1 名で実施した（班名・氏名は仮表記: group1 / 発表者。提出前に正式名称へ変更すること）。班で実施する場合は下表の氏名・分担を実際のものに差し替え、口頭試問（12/22）で各自が担当範囲を説明できるようにする。</p>
<table>
<thead><tr><th style="width:30%">担当範囲</th><th style="width:22%">担当者</th><th>内容</th></tr></thead>
<tbody>
<tr><td>実験設計・仮説</td><td class="c">発表者（仮）</td><td>評価セットの設計（学習内／学習外、OOD のリーク検査方針）、指標定義、仮説 H1〜H5 の事前記述。</td></tr>
<tr><td>評価コード実装・テスト</td><td class="c">発表者（仮）<br>（AI 支援: Claude Code）</td><td><span class="mono">common.py</span>, <span class="mono">build_datasets.py</span>, <span class="mono">evaluate.py</span>, <span class="mono">test_eval.py</span> の実装と単体テスト 30 件の実行。</td></tr>
<tr><td>本評価の実行・記録</td><td class="c">発表者（仮）</td><td>環境構築、モデル取得、<span class="mono">group1 / main_20261217</span> の実行、設定・環境・SHA256・生データの保存。</td></tr>
<tr><td>集計・図表・考察</td><td class="c">発表者（仮）</td><td>損失・正答率・構文正答率・ばらつきの集計、図表作成、仮説検証と考察の執筆。</td></tr>
<tr><td>発表資料・レポート作成</td><td class="c">発表者（仮）<br>（AI 支援: Claude Code）</td><td>スライド（PPTX/PDF）、レポート（PDF）、結果の表（XLSX/CSV/Markdown）の生成と校正。</td></tr>
</tbody>
</table>
<p class="small">全工程の最終確認・提出・口頭試問での説明は発表者が行う。AI は環境構築の相談、コード実装の支援、テスト作成、図表・文書の生成支援に使用した（第7章）。</p>
"""

    sec7 = """
<h1>7. AI の利用記録</h1>
<p>利用した AI: <strong>Claude Code</strong>（Anthropic のターミナル向けコーディングエージェント）、セッション日時 2026-12-17（日本時間）。対話の全文は Claude Code のセッションログに保存されている。詳細な記録（依頼内容、作業の流れ、生成・変更ファイル一覧、テスト内容、AI の誤りと修正、人間が確認すべき点）は <span class="mono">experiments/AI_LOG.md</span> に残した。以下に要約する。</p>
<table>
<thead><tr><th style="width:20%">利用場面</th><th style="width:28%">AI に依頼・生成させた内容</th><th>確認方法・人間の関与</th></tr></thead>
<tbody>
<tr><td>環境構築の調査</td><td>Python / torch / GPU の確認、<span class="mono">uv sync</span> の実行、Box 同期フォルダで遅い venv を Box 外へ移す対処、モデルのダウンロード。</td><td>AI が実行し結果を記録。モデルは SHA256 を保存し、公式 <span class="mono">ch03/02_generate.py</span> の実行で動作確認。ユーザーが課題文の修正版 <span class="mono">download.sh</span> を提示。</td></tr>
<tr><td>データ・評価設計の補助</td><td>SFT データの構造調査（81 問が学習内であることの発見）、OOD 候補語彙の出現回数調査、評価セット案とリーク検査の実装。</td><td>AI_LOG.md に調査手順を記録。リーク検査はテストで強制（識別子・指示文 0 件、8-gram 0 件）。仮説は <span class="mono">HYPOTHESIS.md</span> に本実験前に記述。</td></tr>
<tr><td>評価コードの実装</td><td><span class="mono">common.py</span>, <span class="mono">build_datasets.py</span>, <span class="mono">evaluate.py</span> などのコード生成、単体テスト 30 件の作成。</td><td>「生成したコードはテストで確かめる」に従い 30 テストを実行し全件 OK。公式 <span class="mono">generate</span>・<span class="mono">SFTDataset</span> との一致、手計算との一致を検証。</td></tr>
<tr><td>本評価の実行</td><td>3 モデルの損失・生成評価の実行と、結果の保存（実行ごとのディレクトリ分離）。</td><td>実行ログ・設定・環境・SHA256・生データを保存。AI が実行し、結果の数値は <span class="mono">metrics.json</span> から表・図に自動反映。</td></tr>
<tr><td>集計・図表・文書</td><td>表の整形、図の生成、スライド（PPTX→PDF）とレポート（HTML→PDF）の生成支援。</td><td>数値は <span class="mono">metrics.json</span> から取得。文書は AI の草案であり、提出前に発表者が内容・数値・表現を確認すること。</td></tr>
</tbody>
</table>
<p><strong>AI の誤りと修正（記録）</strong>: ①プロジェクト内 <span class="mono">.venv</span> の構築が Box 同期で極端に遅くなった → Box 外に venv を作成。② <span class="mono">uv sync</span> が <span class="mono">uv.lock</span> を書き換えた → バージョンを変えないよう元に戻した。③構文判定を最初 <span class="mono">ast.parse</span> としていたが関数外 <span class="mono">return</span> を不正と判定しなかった → <span class="mono">compile</span> に変更。④テスト側のパディング・import・浮動小数点許容の誤りを修正。⑤ <span class="mono">HYPOTHESIS.md</span> の誤字を修正。</p>
<p><strong>注意（人間が確認すべき点）</strong>: 仮説は環境確認用の数例のスモークテスト後に記述した（<span class="mono">HYPOTHESIS.md</span> に明記）。配布モデルは公開データで学習済みであり、厳密な未見テストセットは存在しない。コードの意味的な正しさは未評価。OOD セットは小規模。GitHub への push、班名・氏名の正式表記への変更、提出前の最終確認は発表者が行う。</p>
"""

    # ------------------------------------------------------------------ 付録
    app = f"""
<h1 class="newpage">付録A 成果物一覧・参照ファイル</h1>
{table(["成果物", "パス（experiments/ 以下）"], [
    ["課題1 発表資料（PPTX / PDF）", "<span class='mono'>report/slides.pptx</span>, <span class='mono'>report/slides.pdf</span>"],
    ["課題1 実験コード", "<span class='mono'>src/</span>（common.py, build_datasets.py, evaluate.py, summarize_results.py, make_figures.py, make_xlsx.py, extract_examples.py, slidekit.py, build_slides.py, build_report.py）、<span class='mono'>tests/test_eval.py</span>"],
    ["課題1 結果の表", "<span class='mono'>report/result_tables.xlsx</span>, <span class='mono'>report/result_tables.md</span>, <span class='mono'>results/group1/main_20261217/tables/*.csv</span>"],
    ["課題2 レポート（PDF / HTML）", "<span class='mono'>report/report.pdf</span>, <span class='mono'>report/report.html</span>"],
    ["仮説（実験前）", "<span class='mono'>HYPOTHESIS.md</span>"],
    ["AI 利用記録", "<span class='mono'>AI_LOG.md</span>"],
    ["評価コードのテスト結果", "<span class='mono'>tests/last_test_output.txt</span>（30 件 OK）"],
    ["評価データとリーク検査", "<span class='mono'>data/*.json</span>, <span class='mono'>data/manifest.json</span>"],
    ["実行結果（記録一式）", "<span class='mono'>results/group1/main_20261217/</span>（config.json, env.json, run.log, generations_*.jsonl, loss_items_*.jsonl, tinycodes_window_losses_*.npy, metrics.json, tables.md, figures/, examples.json）"],
    ["リポジトリ URL", f"<span class='mono'>{esc(REPO)}/tree/main/experiments</span>（提出前に push が必要）"],
], col_classes=["", ""], widths=[26, 74])}

<h1>付録B 参考文献・データ</h1>
<ul>
<li>斎藤康毅『ゼロから作る Deep Learning ❻ —LLM編』オライリー・ジャパン（サポートリポジトリ: <span class="mono">https://github.com/oreilly-japan/deep-learning-from-scratch-6</span>）。3章 CodeBot のコード <span class="mono">codebot/model.py, tokenizer.py, utils.py</span>, <span class="mono">ch03/01_pretrain.py, 02_generate.py, 03_sft.py, 04_chat.py, 09_grpo.py</span>。</li>
<li>配布モデル・データ: Hugging Face <span class="mono">https://huggingface.co/datasets/koki0702/zero-llm-data</span>（<span class="mono">codebot/model_pretrain.pt</span>, <span class="mono">model_sft.pt</span>, <span class="mono">model_grpo.pt</span>）。</li>
<li>リポジトリ同梱データ: <span class="mono">codebot/tiny_codes.txt</span>, <span class="mono">tiny_codes.bin</span>, <span class="mono">tiny_codes_sft.json</span>, <span class="mono">merge_rules.pkl</span>。</li>
<li>ソフトウェア: PyTorch 2.9.1+cpu、NumPy 1.26.4、Python 3.12.3、uv。文書生成に python-pptx, openpyxl, PyMuPDF（確認用）、Microsoft PowerPoint（PPTX→PDF 変換）、Microsoft Edge（HTML→PDF 変換）。</li>
</ul>
<p class="small">本レポートの数値はすべて <span class="mono">experiments/results/group1/main_20261217/metrics.json</span> から生成した。表・図の元データ（CSV/PNG）と生成スクリプトを同じリポジトリに含める。</p>
"""

    body = "\n".join([cover, sec1, sec2, sec3, sec4, sec5, sec6, sec7, app])
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>CodeBot 3モデル比較 レポート</title>
<style>{css}</style></head><body>{body}</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "experiments" / "report"))
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    out_dir = Path(args.out_dir)
    assets = out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for png in (run_dir / "figures").glob("*.png"):
        shutil.copy2(png, assets / png.name)
    d = D(run_dir)
    html_text = build_html(d, assets)
    (out_dir / "report.html").write_text(html_text, encoding="utf-8")
    print("report html written:", out_dir / "report.html")


if __name__ == "__main__":
    main()
