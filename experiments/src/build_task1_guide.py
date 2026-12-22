"""課題1 の流れ・実施内容・結果・全用語の解説資料（個人用）を生成する。

入力: experiments/results/group1/main_20261217/{metrics.json, extra_metrics.json, env.json}
出力: experiments/report/task1_guide.html / .pdf / .docx
"""
from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "experiment2" / "src"))
import common as C  # noqa: E402

RUN1 = ROOT / "experiments" / "results" / "group1" / "main_20261217"
REPORT = ROOT / "experiments" / "report"
ASSETS = ROOT / "experiments" / "design_assets"
OUT_ASSETS = REPORT / "assets_task1_guide"
REPO = "https://github.com/Makoto-O-holo/deep-learning-from-scratch-6"


def esc(x):
    return html.escape(str(x))


def table(headers, rows, widths=None, caption=None, cls=""):
    style = ' style="table-layout:fixed"' if widths else ""
    out = [f'<table class="{cls}"{style}>']
    if widths:
        out.append("<colgroup>" + "".join(f'<col style="width:{w}%">' for w in widths) + "</colgroup>")
    out.append("<thead><tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    if caption:
        out.append(f'<div class="tbl-note">{caption}</div>')
    return "\n".join(out)


def fig(src, caption, width="76%"):
    return f'<figure><img src="{esc(src)}" style="width:{width}"><figcaption>{caption}</figcaption></figure>'


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def main():
    m1 = json.loads((RUN1 / "metrics.json").read_text(encoding="utf-8"))
    extra = json.loads((RUN1 / "extra_metrics.json").read_text(encoding="utf-8"))
    env = json.loads((RUN1 / "env.json").read_text(encoding="utf-8"))
    css = (ROOT / "experiments" / "src" / "guide.css").read_text(encoding="utf-8")

    OUT_ASSETS.mkdir(parents=True, exist_ok=True)
    for name in ["sf_fig_tinycodes.png", "sf_fig_response_ood.png", "sf_fig_code_indist.png",
                 "sf_fig_syntax_vs_task.png", "sf_fig_variability.png"]:
        if (ASSETS / name).exists():
            shutil.copy2(ASSETS / name, OUT_ASSETS / name)

    models = ["pretrain", "sft", "grpo"]
    names = {"pretrain": "事前学習", "sft": "SFT", "grpo": "GRPO"}
    tn = {m: m1["models"][m]["tinycodes_loss"] for m in models}
    ag = lambda m, st: m1["models"][m]["addition"][st]["greedy"]
    sm = lambda m, st: m1["models"][m]["addition"][st]["sampled"]
    cg = lambda m, st: m1["models"][m]["code"][st]["greedy"]
    ls = lambda m, st: m1["models"][m]["loss_sets"][st]["pooled_nll_nats_per_token"]
    ex = lambda m: extra[m]
    ids = lambda m: extra[m]["code_ood_greedy"]

    cover = f"""
<div class="cover">
  <div class="tag">個人用学習資料 ｜ ソフトウェア工学特論 課題1</div>
  <div class="title">課題1：CodeBot 3モデルの同一条件評価</div>
  <div class="subtitle">課題の流れ・何を行ったか・得られた結果・全用語の解説</div>
  <table>
    <tr><td class="k">作成年月日</td><td>2026 年 12 月 22 日</td></tr>
    <tr><td class="k">対象</td><td>課題1（CodeBot のモデル比較：事前学習・SFT・GRPO）</td></tr>
    <tr><td class="k">構成</td><td>1. 課題の流れ／2. 何を行ったか／3. 得られた結果／4. 結果の読み解き／5. 用語集／6. Q&amp;A</td></tr>
    <tr><td class="k">数値の出典</td><td><span class="mono">experiments/results/group1/main_20261217/metrics.json</span>，<span class="mono">extra_metrics.json</span>，<span class="mono">env.json</span></td></tr>
    <tr><td class="k">注意</td><td>本資料は理解用の個人用メモである．提出物は課題1の発表資料・結果の表・実験コードである．</td></tr>
  </table>
</div>
"""

    # ------------------------------------------------------------------ 1
    sec1 = f"""
<h1 class="newpage">1. 課題1の流れ</h1>
<h2>1.1 課題文が求めていること</h2>
<p>課題1は，配布された CodeBot の 3 モデル（事前学習・SFT・GRPO）を同じ条件で評価し，学習段階による違いと，学習データ内・外の違いを明らかにする課題である．</p>
{table(["要求", "内容"], [
    ["評価対象", "配布モデル 3 つ（model_pretrain / model_sft / model_grpo）を同じ条件で評価する．"],
    ["評価指標", "損失，足し算の正答率，生成コードの構文の正しさ（構文の測り方は各班で決める）．"],
    ["学習データ外での評価", "TinyCodes にないコードと，1+1〜9+9 の範囲外の足し算を評価する．"],
    ["評価コードのテスト", "評価コードが正しいか，単体テストを書いて確かめる．"],
    ["評価条件の記録", "プロンプトの形式，生成の長さなどの評価条件を記録する．"],
    ["考察内容", "学習段階による違い／学習データ内と外の結果の違い／足し算 81 問の正答率が示すもの．"],
], widths=[24, 76], caption="表 1. 課題1の要求事項．")}

<h2>1.2 全体の流れ（実際に行った手順）</h2>
{table(["段階", "行ったこと", "ポイント"], [
    ["0. 準備", "codebot/download.sh を修正版（SFT・GRPO の行のコメントアウトを解除）に置き換えて 3 モデルを取得し，SHA256 を記録した．Windows 11 に Python 3.12.3・torch 2.9.1+cpu の venv を作り，CPU で評価できるようにした．", "配布モデルはそのまま使用し，再学習はしない（課題1）．文脈長 256，語彙数 1,000．"],
    ["1. 評価セット設計", "学習内 3 セット（足し算 81・output 14・コード課題 60）と学習外 3 セット（範囲外の足し算 33・output 未知語 6・未知の関数課題 12）を決定的に構築した．損失用に TinyCodes 全窓（10,458 窓）と SFT 全件（1,092 件）も用意した．", "学習データとのリーク検査（識別子・指示文の一致 0，8-gram 重複の記録）を実施．"],
    ["2. 共通条件の決定", "3 モデル共通のプロンプト形式を決め，貪欲法（温度 0）と温度 1.0×5 シード，最大生成長（足し算 16，コード 128 トークン），指標の定義，シード 20261217 を固定した．", "プロンプト長＋最大生成長 ≤ 256 を確認し，文脈の切り捨てなし．"],
    ["3. 評価コードとテスト", "評価コードを実装し，30 件の単体テストを書いてすべて成功させた．公式 generate・公式 SFTDataset との一致，損失の手計算一致，リーク検査，シード再現性などを確認した．", "テスト結果は experiments/tests/last_test_output.txt（30 件 OK）．"],
    ["4. 本評価の実行", "3 モデル × 6 評価セットを，貪欲法と温度 1.0×5 シードで生成し，損失・正答率・構文正解・応答例を保存した．CPU で約 14 分．", "実行 ID: group1/main_20261217．設定・環境・SHA256・全生成を保存．"],
    ["5. 集計・分析", "平均・標準偏差・信頼区間・ばらつきを集計し，結果の表と図を作成した．構文 OK でも対象関数名を含むか（指示追従）を別集計し，失敗例を抽出した．", "成果物: metrics.json，tables（CSV），figures（PNG），examples.json，extra_metrics.json．"],
    ["6. 仮説と照合・考察", "実験前に立てた H1〜H5 と結果を照合し，学習段階による違い，学習内と学習外の差，81 問の正答率の意味を考察した．", "仮説で予想と違った点（SFT の 81 問は 44/81 など）も事実として報告．"],
    ["7. 発表資料・提出", "結果の表（Excel/CSV），発表スライド（23 枚，発表者ノート付き），本解説資料を作成した．", "実験コードは GitHub URL で提出（提出前に commit・push が必要）．"],
], widths=[13, 59, 28], caption="表 2. 課題1の実施手順．")}
"""

    # ------------------------------------------------------------------ 2
    sec2 = f"""
<h1 class="newpage">2. 何を行ったか</h1>
<h2>2.1 評価した 3 モデルと学習段階</h2>
{table(["モデル", "学習データと学習", "主に学習したこと"], [
    ["事前学習（pretrain）<br><span class='mono'>model_pretrain.pt</span>", "TinyCodes（Python コード集）2,677,398 トークンで次のトークンを予測する学習を 20,000 iters（batch 32，文脈長 256，lr 3e-4）", "コードの続きの予測，終端トークンの使い方．チャット形式（指示に答える形式）は学習していない．"],
    ["SFT<br><span class='mono'>model_sft.pt</span>", "対話データ 1,092 件（指示と応答のペア）で追加学習 500 iters（batch 32，lr 3e-4）．1,092 件のうち 81 件は「i+j=」の足し算と答え．", "「### Instruction: / ### Response:」形式で指示に答えること．学習内のタスクを覚える．"],
    ["GRPO<br><span class='mono'>model_grpo.pt</span>", "足し算 81 問（i+j=）をプロンプトとし，応答中の最後の整数が答えと一致すれば報酬 1 として強化学習 500 iters（group size 8，lr 7e-6）．", "学習した 81 問で正しい整数を返すこと．報酬は 81 問の範囲に限られる．"],
], widths=[21, 45, 34], caption="表 3. 評価対象の 3 モデル．3 モデルとも同じ設計の GPT（語彙数 1,000，文脈長 256，embed_dim 384，n_head 6，n_layer 6，ff_dim 1536）．")}

<h2>2.2 評価セットと件数の決め方</h2>
{table(["評価セット", "件数", "分類", "決め方・なぜその件数か"], [
    ["TinyCodes 損失", "10,458 窓", "学習分布", "2,677,398 トークンを 256 トークンの非重複窓に区切った全窓（端数は除外）．サンプリングせずコーパス全体を測る．"],
    ["SFT 損失", "1,092 件", "学習分布", "SFT データ全件．データで決まる全数．"],
    ["足し算（学習内）<br><span class='mono'>addition_in81</span>", "81 問", "学習内", "1≤i,j≤9 の全組み合わせ（9×9）．SFT の 81 件・GRPO の 81 学習プロンプトと完全に一致．"],
    ["足し算（学習外）<br><span class='mono'>addition_ood</span>", "33 問", "学習外（OOD）", "0 を含む 5 問＋10 を含む 18 問＋2 桁・混合 10 問．0 の位置と端，10 の左右全数，桁・繰り上がりの代表例を割り当てた設計数．"],
    ["コード（学習内）<br><span class='mono'>code_in_output14</span>", "14 件", "学習内", "SFT の中の <span class='mono'>output X</span> テンプレート全件．データで決まる全数．"],
    ["コード（学習内）<br><span class='mono'>code_in_sampled60</span>", "60 件", "学習内", "SFT 1,092 件から足し算 81・output 14・構文不正な応答 482 を除いた母集団 515 件から，シード 20261217 で抽出（11.6%）．全件生成の約 8.6 倍の時間を避ける規模．"],
    ["コード（学習外）<br><span class='mono'>code_ood</span>", "12 件", "学習外（OOD）", "識別子・指示文が TinyCodes と SFT に一度も現れない自作の関数課題 12 件（文字列変換・図形・再帰など多様な 12 種）．"],
    ["コード（学習外）<br><span class='mono'>code_template_ood</span>", "6 件", "学習外（OOD）", "テンプレート <span class='mono'>output X</span> を固定し，語だけを学習にない 6 語（jazz, quince, quartz, cobalt, onyx, velvet）に差し替えた合成 OOD．"],
], widths=[21, 9, 12, 58], caption="表 4. 評価セットと件数の決め方．件数は統計的検出力の計算ではなく，比較したい軸を押さえる設計割当である（81・14・1,092 件・10,458 窓は全数）．")}
<p>足し算（学習外）33 問の内訳は次のとおりである．<b>0 を含む 5 問</b>：0+0, 0+1, 0+9, 1+0, 9+0．<b>10 を含む 18 問</b>：10+1〜10+9 と 1+10〜9+10．<b>2 桁・混合 10 問</b>：10+10, 11+11, 12+12, 19+19, 25+17, 34+56, 99+1, 13+8, 18+7, 12+9．カテゴリ別の件数は 5・18・10 と小さいため，カテゴリ別の割合は幅が大きくなる（限界として考察に明記）．</p>

<h2>2.3 共通の評価条件</h2>
{table(["項目", "条件"], [
    ["プロンプト形式", "<span class='mono'>### Instruction:\\n{{instruction}}\\n\\n### Response:\\n</span>（3 モデル共通）"],
    ["生成方法", "貪欲法（温度 0，決定的）と温度 1.0 のサンプリング×5 シード <span class='mono'>[20261217, 20261218, 20261219, 20261220, 20261221]</span>"],
    ["最大生成長", "足し算 16 トークン，コード 128 トークン（SFT 正解応答の最大は 112 トークン）"],
    ["文脈長の確認", "すべてのプロンプトで「プロンプト長＋最大生成長 ≤ 256」を確認（切り捨てなし）"],
    ["固定シード", "グローバルシード 20261217．各生成の前に <span class='mono'>torch.manual_seed(seed)</span> を設定"],
    ["記録", "モデル・データの SHA256，git commit，環境（env.json），設定（config.json），全生成（generations_*.jsonl），損失（loss_items_*.jsonl）を実行ディレクトリに保存"],
], widths=[20, 80], caption="表 5. 3 モデルに課した共通条件．")}

<h2>2.4 評価指標の定義</h2>
{table(["指標", "定義"], [
    ["TinyCodes NLL / PPL", "TinyCodes の非重複 256 トークン窓すべてで，次のトークンの平均負対数尤度（nats/token）を計算する．PPL は exp(NLL)．小さいほど良い．"],
    ["応答損失", "参照応答（正解の応答）のトークン列について，プロンプト部分を −100 でマスクし，応答トークン（EOS を含む）の平均 NLL を計算する（教師強制）．"],
    ["正答率（足し算）", "応答中の最後の整数（正規表現 <span class='mono'>-?\\d+</span>）が答えと一致した割合．GRPO の報酬と同じ規則．"],
    ["厳密一致率（足し算）", "応答全体が答えの数字だけと一致した割合（余計な文や別の整数を含まない）．"],
    ["整数応答率（形式正常率）", "応答に整数が 1 つ以上含まれる割合．足し算の「文法正常率」として用いる．"],
    ["EOS 率 / 平均生成長", "終端トークン（EOS）で停止した割合／平均生成トークン数．"],
    ["構文正答率", "応答からコードブロック（フェンスがあれば中身，なければ全文）を取り出し，<span class='mono'>compile(code, \"&lt;generated&gt;\", \"exec\")</span> が成功した割合．空応答は不正解として分母に含む．"],
    ["完全一致（コード）", "生成された応答が参照応答と文字列として完全に一致した割合．"],
    ["構文 OK ＋ 対象関数名", "学習外の関数課題で，構文が通り，かつ対象の関数名（識別子）を応答に含む割合．指示追従の簡易な確認．"],
    ["ばらつき", "温度 1.0×5 シードの正答率の平均 ± 不偏 SD（ddof=1），最小〜最大，Wilson 95% 信頼区間，項目間 SD，bootstrap 95% 信頼区間．"],
], widths=[22, 78], caption="表 6. 評価指標の定義．")}

<h2>2.5 評価コードのテスト（30 件すべて成功）</h2>
<p>評価コードの正しさを確かめるため，30 件の単体テストを作成し，すべて成功した．主な確認内容は次のとおりである．</p>
<ul>
<li><b>正答判定</b>：最後の整数が一致するか，厳密一致か，空応答の扱い．</li>
<li><b>コード抽出と構文検査</b>：フェンス付き・なしのコード抽出，<span class='mono'>compile(..., \"exec\")</span> の成功／失敗（トップレベル return なども不正と判定）．</li>
<li><b>データの整合性</b>：足し算 81 問が 1+1〜9+9 を漏れなく含むこと，OOD 33 問と重複しないこと，SFT データの 81 件と一致すること，評価セットの最大系列長 ≤ 256．</li>
<li><b>リーク検査</b>：関数課題 12 件の識別子・指示文が TinyCodes と SFT に出現しないこと，8-gram 重複を記録すること．</li>
<li><b>公式実装との一致</b>：<span class='mono'>generate</span>（貪欲法・同一シード）の出力が公式 <span class='mono'>codebot.utils.generate</span> と一致すること，<span class='mono'>SFTDataset</span> が公式 <span class='mono'>SFTDataset._create_sample</span> と同じ系列・ラベルを作ること．</li>
<li><b>損失の手計算一致</b>：応答損失（右パディング不変性を含む），TinyCodes 窓損失が手計算と一致すること．</li>
<li><b>再現性・統計</b>：固定シードで同じ結果が得られること，Wilson 信頼区間・不偏 SD・bootstrap の計算．</li>
</ul>

<h2>2.6 実行環境と記録</h2>
{table(["項目", "値"], [
    ["OS・CPU", f"{esc(env.get('os'))} / 論理コア {env.get('cpu_count_logical')} / GPU なし（CPU 推論）"],
    ["Python・ライブラリ", f"Python {esc(env.get('python_version'))}，torch {esc(env.get('torch_version'))}，numpy {esc(env.get('numpy_version'))}，regex {esc(env.get('regex_version'))}．依存は uv.lock で固定"],
    ["実行時間", "3 モデル × 6 評価セット × 6 生成条件（貪欲法＋温度 1.0×5 シード），CPU 推論で約 14 分"],
    ["git", f"branch {env['git']['branch']}，base commit <span class='mono'>{esc(env['git']['commit'])}</span>（experiments/ 以下とモデルは未コミットの追加）"],
    ["実行 ID", "group1 / main_20261217（出力は experiments/results/group1/main_20261217/）"],
    ["モデル SHA256", "<br>".join(f"{k}: <span class='mono'>{esc(v)}</span>" for k, v in env.get("model_sha256", {}).items())],
    ["マニフェスト", f"dataset manifest SHA256: <span class='mono'>{esc(env.get('dataset_manifest_sha256', ''))}</span>"],
], widths=[17, 83], caption="表 7. 実行環境と記録（env.json より）．")}
"""

    # ------------------------------------------------------------------ 3
    p_ag = lambda m: f"{ag(m, 'addition_in81')['correct']}/81" + (f"（{100*ag(m, 'addition_in81')['accuracy']:.1f}%）" if m != "pretrain" else "")
    def pm(m):
        s = sm(m, "addition_in81")
        return f"{100*s['accuracy_mean']:.1f}% ± {100*s['accuracy_sd']:.1f}pt"
    def code_rate(m, st):
        g = cg(m, st)
        return f"{g['syntax_valid']}/{g['n']}（{100*g['syntax_valid_rate']:.1f}%）"
    def code_exact(m, st):
        g = cg(m, st)
        return f"{100*g['exact_match_rate']:.1f}%"
    sec3 = f"""
<h1 class="newpage">3. 得られた結果</h1>
<h2>3.1 主要結果の一覧（貪欲法，温度 0）</h2>
{table(["指標", "事前学習", "SFT", "GRPO"], [
    ["TinyCodes NLL（PPL）", f"{tn['pretrain']['nll_nats_per_token']:.3f}（{tn['pretrain']['ppl']:.2f}）", f"{tn['sft']['nll_nats_per_token']:.3f}（{tn['sft']['ppl']:.2f}）", f"{tn['grpo']['nll_nats_per_token']:.3f}（{tn['grpo']['ppl']:.2f}）"],
    ["SFT データ応答損失", f"{ls('pretrain','sft_all'):.3f}", f"{ls('sft','sft_all'):.3f}", f"{ls('grpo','sft_all'):.3f}"],
    ["足し算 81 問 応答損失", f"{ls('pretrain','addition_in81'):.3f}", f"{ls('sft','addition_in81'):.3f}", f"{ls('grpo','addition_in81'):.3f}"],
    ["足し算 81 問（学習内）貪欲法", p_ag("pretrain"), p_ag("sft"), p_ag("grpo")],
    ["足し算 81 問 温度 1.0 平均 ± SD", pm("pretrain"), pm("sft"), pm("grpo")],
    ["足し算 33 問（学習外）貪欲法", f"{ag('pretrain','addition_ood')['correct']}/33（偶然）", f"{ag('sft','addition_ood')['correct']}/33", f"{ag('grpo','addition_ood')['correct']}/33"],
    ["足し算 33 問 応答損失", f"{ls('pretrain','addition_ood'):.3f}", f"{ls('sft','addition_ood'):.3f}", f"{ls('grpo','addition_ood'):.3f}"],
    ["output 14 件（学習内）構文", code_rate("pretrain", "code_in_output14"), code_rate("sft", "code_in_output14"), code_rate("grpo", "code_in_output14")],
    ["コード課題 60 件（学習内）構文", code_rate("pretrain", "code_in_sampled60"), code_rate("sft", "code_in_sampled60"), code_rate("grpo", "code_in_sampled60")],
    ["output 未知語 6 件（学習外）構文 / 語一致", "0/6 / 0/6", "6/6 / 0/6", "6/6 / 0/6"],
    ["関数課題 12 件（学習外）構文 / 構文OK＋対象関数名", f"{cg('pretrain','code_ood')['syntax_valid']}/12 / {ids('pretrain')['syntax_valid_and_identifier_mentioned']}/12", f"{cg('sft','code_ood')['syntax_valid']}/12 / {ids('sft')['syntax_valid_and_identifier_mentioned']}/12", f"{cg('grpo','code_ood')['syntax_valid']}/12 / {ids('grpo')['syntax_valid_and_identifier_mentioned']}/12"],
], widths=[36, 20, 22, 22], caption="表 8. 課題1の主要結果（配布モデルの評価，貪欲法）．NLL と応答損失は小さいほど良い．構文は compile 成功，語一致は対象語を含む割合．")}

<h2>3.2 損失の詳細</h2>
{table(["損失セット", "事前学習", "SFT", "GRPO"], [
    ["SFT 全 1,092 件", f"{ls('pretrain','sft_all'):.3f}", f"{ls('sft','sft_all'):.3f}", f"{ls('grpo','sft_all'):.3f}"],
    ["足し算 81 問（学習内）", f"{ls('pretrain','addition_in81'):.3f}", f"{ls('sft','addition_in81'):.3f}", f"{ls('grpo','addition_in81'):.3f}"],
    ["足し算 33 問（学習外）", f"{ls('pretrain','addition_ood'):.3f}", f"{ls('sft','addition_ood'):.3f}", f"{ls('grpo','addition_ood'):.3f}"],
    ["output 14 件（学習内）", f"{ls('pretrain','code_in_output14'):.3f}", f"{ls('sft','code_in_output14'):.3f}", f"{ls('grpo','code_in_output14'):.3f}"],
    ["コード課題 60 件（学習内）", f"{ls('pretrain','code_in_sampled60'):.3f}", f"{ls('sft','code_in_sampled60'):.3f}", f"{ls('grpo','code_in_sampled60'):.3f}"],
    ["output 未知語 6 件（学習外）", f"{ls('pretrain','code_template_ood'):.3f}", f"{ls('sft','code_template_ood'):.3f}", f"{ls('grpo','code_template_ood'):.3f}"],
    ["関数課題 12 件（学習外）", f"{ls('pretrain','code_ood'):.3f}", f"{ls('sft','code_ood'):.3f}", f"{ls('grpo','code_ood'):.3f}"],
], widths=[36, 21, 21, 22], caption="表 9. 応答損失（教師強制 NLL，nats/token）のセット別の値．")}
{fig("assets_task1_guide/sf_fig_tinycodes.png", "図 1. TinyCodes の損失（NLL，nats/token）．事前学習 0.449，SFT 1.609，GRPO 1.646．", "72%")}
<p>事前学習は TinyCodes の損失が 0.449 と最も低い．SFT では 1.609 へ上昇し，GRPO でも 1.646 と高い水準のままである（事前学習の約 3.6 倍）．追加学習によりコード分布の損失が悪化した（破滅的忘却）．一方，SFT データの応答損失は事前学習 4.041 から SFT・GRPO 0.028 へ下がり，学習内のチャット形式とタスクには適合した．足し算 81 問の応答損失は事前学習 9.037 → SFT 0.407 → GRPO 0.459 であり，GRPO でわずかに上昇した．範囲外 33 問の応答損失は SFT 3.166 → GRPO 5.403 へ上昇し，GRPO は範囲外で正解トークンへの確率を下げた．</p>

<h2>3.3 足し算の結果</h2>
{fig("assets_task1_guide/sf_fig_response_ood.png", "図 2. 足し算の応答損失（nats/token）．左：学習内 81 問，右：学習外 33 問．青：SFT，橙：GRPO．", "72%")}
{table(["セット", "指標", "事前学習", "SFT", "GRPO"], [
    ["81 問（学習内）", "貪欲法 正答数", "0/81", "44/81（54.3%）", "67/81（82.7%）"],
    ["81 問（学習内）", "温度 1.0 平均 ± SD", "0.0% ± 0.0pt", "49.4% ± 5.7pt", "83.0% ± 0.6pt"],
    ["81 問（学習内）", "整数応答率（貪欲法）", "4.9%", "100.0%", "100.0%"],
    ["81 問（学習内）", "EOS 率（貪欲法）", "95.1%", "100.0%", "100.0%"],
    ["33 問（学習外）", "貪欲法 正答数", "1/33（偶然）", "0/33", "0/33"],
    ["33 問（学習外）", "整数応答率（貪欲法）", "3.0%", "100.0%", "97.0%"],
    ["33 問（学習外）", "EOS 率（貪欲法）", "100.0%", "100.0%", "97.0%"],
], widths=[20, 27, 17, 18, 18], caption="表 10. 足し算 81 問（学習内）と 33 問（学習外）の結果．")}
<p><b>学習外 33 問の誤答例</b>：SFT は 0+1= に「2」（正解 1），10+1= に「10」（正解 11）と答えた．GRPO は 0+9= に「18」（正解 9），10+10= に「1」（正解 20），19+19= に「10」（正解 38）と答えた．SFT・GRPO は学習外でも整数を返す（形式は保つ）が，値は学習済みの小数の答えに寄った．事前学習の 1/33 は偶然の一致である．</p>

<h2>3.4 コード構文の結果</h2>
{fig("assets_task1_guide/sf_fig_code_indist.png", "図 3. 学習内コードの構文正答率（貪欲法）．output 14 件とコード課題 60 件．", "72%")}
{table(["コード評価セット", "事前学習", "SFT", "GRPO"], [
    ["output 14 件（学習内）構文", code_rate("pretrain", "code_in_output14"), code_rate("sft", "code_in_output14"), code_rate("grpo", "code_in_output14")],
    ["output 14 件 完全一致", code_exact("pretrain", "code_in_output14"), code_exact("sft", "code_in_output14"), code_exact("grpo", "code_in_output14")],
    ["コード 60 件（学習内）構文", code_rate("pretrain", "code_in_sampled60"), code_rate("sft", "code_in_sampled60"), code_rate("grpo", "code_in_sampled60")],
    ["コード 60 件 完全一致", code_exact("pretrain", "code_in_sampled60"), code_exact("sft", "code_in_sampled60"), code_exact("grpo", "code_in_sampled60")],
    ["output 未知語 6 件（学習外）構文", code_rate("pretrain", "code_template_ood"), code_rate("sft", "code_template_ood"), code_rate("grpo", "code_template_ood")],
    ["output 未知語 6 件 対象語一致", f"{ex('pretrain')['code_template_ood_greedy']['target_word_mentioned']}/6", f"{ex('sft')['code_template_ood_greedy']['target_word_mentioned']}/6", f"{ex('grpo')['code_template_ood_greedy']['target_word_mentioned']}/6"],
    ["関数課題 12 件（学習外）構文", code_rate("pretrain", "code_ood"), code_rate("sft", "code_ood"), code_rate("grpo", "code_ood")],
    ["関数課題 12 件 構文OK＋対象関数名", f"{ids('pretrain')['syntax_valid_and_identifier_mentioned']}/12", f"{ids('sft')['syntax_valid_and_identifier_mentioned']}/12", f"{ids('grpo')['syntax_valid_and_identifier_mentioned']}/12"],
    ["関数課題 12 件 対象関数名を含む", f"{ids('pretrain')['identifier_mentioned']}/12", f"{ids('sft')['identifier_mentioned']}/12", f"{ids('grpo')['identifier_mentioned']}/12"],
], widths=[34, 20, 23, 23], caption="表 11. コード生成の結果（貪欲法）．構文は compile 成功，完全一致は参照応答との文字列一致，対象語・対象関数名は応答に含まれるかを見たもの．")}
{fig("assets_task1_guide/sf_fig_syntax_vs_task.png", "図 4. 学習外の関数課題 12 件（貪欲法）．灰：構文が通る率，橙：構文 OK かつ対象関数名を含む率．", "72%")}
<p>事前学習はチャット形式を知らないため，output 14 件では 13/14 が空応答であり，構文正答は 1/14（7.1%）であった．関数課題 12 件では長い指示文に引きずられて TinyCodes 風のコードを出し，構文は 8/12 通ったが，対象の関数名を含むものは 0/12 であった（例：kebab_to_snake に対して class Employee を生成）．SFT・GRPO は学習内の output 14 件・コード 60 件とも構文 100%，完全一致は output 14/14，コード 60 件で 78.3%・80.0% である．一方，学習外では，output 未知語 6 件は構文 6/6 でも正しい語を含むものは 0/6（例：output jazz に対して print('ze')），関数課題 12 件は構文 7/12 でも構文 OK かつ対象関数名を含むものは 1/12 にとどまった（例：SFT は kebab_to_snake に対して def factorial_iter を生成）．<b>構文正答率だけでは，指示に従い課題に答えているかは測れない</b>．</p>

<h2>3.5 ばらつき（温度 1.0，5 シード）</h2>
{fig("assets_task1_guide/sf_fig_variability.png", "図 5. 足し算 81 問・温度 1.0・5 シードの正答率（点：各シード，横線：平均）．", "72%")}
{table(["モデル", "平均 ± 不偏 SD", "最小〜最大", "シードごとの正答数"], [
    ["SFT", "49.4% ± 5.7pt", "43.2%〜54.3%", "44, 35, 35, 44, 42 / 81"],
    ["GRPO", "83.0% ± 0.6pt", "82.7%〜84.0%", "67, 68, 67, 67, 67 / 81"],
], widths=[14, 24, 20, 42], caption="表 12. 足し算 81 問・温度 1.0 のシード間ばらつき．貪欲法は再現性テストで決定的であることを確認済み．")}
<p>シードによって正誤が変わる問題は，SFT では 81 問中 45 問，GRPO では 1 問だけであった（GRPO は常に正解 67 問・常に誤答 13 問・変化 1 問）．GRPO は平均正答率を上げるだけでなく，サンプリング時のばらつきを小さくした．</p>
"""

    # ------------------------------------------------------------------ 4
    sec4 = f"""
<h1 class="newpage">4. 結果の読み解き（考察）</h1>
<h2>4.1 学習段階による違い</h2>
<table>
<colgroup><col style="width:16%"><col style="width:28%"><col style="width:28%"><col style="width:28%"></colgroup>
<thead><tr><th>モデル</th><th>得意なこと</th><th>苦手なこと</th><th>根拠の数値</th></tr></thead>
<tbody>
<tr><td><b>事前学習</b></td><td>コードの分布（TinyCodes）の予測</td><td>指示に答える形式，足し算，短い指示への応答</td><td>TinyCodes NLL 0.449（最小）．output 14 件で空応答 13 件．81 問 0/81．</td></tr>
<tr><td><b>SFT</b></td><td>チャット形式，学習内のコード課題</td><td>学習外への汎化，コード分布の保持，81 問の完全な記憶</td><td>学習内コード構文 100%．81 問 44/81（54.3%）．TinyCodes NLL 1.609（3.6 倍）．範囲外 0/33．</td></tr>
<tr><td><b>GRPO</b></td><td>学習 81 問の正答，サンプリングの安定</td><td>範囲外の足し算，学習外コード，応答損失の保持</td><td>81 問 67/81（82.7%），温度 1.0 SD 0.6pt．範囲外 0/33，範囲外応答損失 3.166 → 5.403．関数 OOD 構文OK＋名前 1/12．</td></tr>
</tbody></table>
<div class="tbl-note">表 13. 学習段階ごとの得意・苦手（数値は貪欲法，応答損失は nats/token）．</div>
<p>追加学習（SFT）は，チャット形式と学習内タスクを獲得する一方で，コード言語モデルとしての損失を悪化させた（破滅的忘却）．GRPO は学習 81 問の正答率を 54.3% から 82.7% に上げ，温度 1.0 のばらつきも 5.7pt から 0.6pt に減らしたが，TinyCodes NLL は 1.609 → 1.646 とほぼ横ばいで，範囲外応答損失は 3.166 → 5.403 へ悪化した．</p>

<h2>4.2 学習内と学習外の違い</h2>
<p>学習内では，SFT・GRPO は学習コードの構文を 100% 満たし，足し算 81 問も GRPO で 82.7% 正答した．一方，学習外では，足し算 33 問は SFT・GRPO とも 0/33，関数課題 12 件は構文が 7/12 通っても構文 OK かつ対象関数名を含むものは 1/12，output 未知語 6 件は構文 6/6 でも正しい語は 0/6 であった．学習データにある問題とない問題の間で，正答率・構文正答率・課題達成率のいずれも差が大きい．</p>

<h2>4.3 足し算 81 問の正答率が示すもの</h2>
<p>81 問は SFT データに答え付きで含まれ，GRPO の学習プロンプト・報酬対象でもある．したがって 81 問の正答率は「足し算の計算能力」ではなく，「学習データ内の 81 問をどれだけ記憶・報酬に合わせて正しく返せるか（学習内記憶）」を測っている．根拠は次の 3 点である．(1) SFT は 81 問すべてを学習しているにもかかわらず正答 44/81（54.3%）にとどまり，output 14 件（完全一致 14/14）のような完全な記憶には至っていない．(2) GRPO は 81 問を 67/81（82.7%）に改善したが，範囲外 33 問は 0/33 のままである．(3) 範囲外でも整数を返す形式は保たれる（SFT 100%，GRPO 97%）が，値は学習済みの小数の答えに寄る．したがって 81 問の高い正答率は，学習範囲の外で計算できる証拠にはならない．</p>

<h2>4.4 仮説（実験前）と結果の照合</h2>
{table(["仮説", "予測（実験前）", "結果", "判定"], [
    ["H1 損失", "コード分布の損失は pretrain < SFT ≒ GRPO（忘却）．応答損失は学習内で改善し，範囲外は高い．", "TinyCodes NLL 0.449 → 1.609 → 1.646．SFT データ応答損失 4.041 → 0.028 → 0.028．足し算 81 問 9.037 → 0.407 → 0.459．範囲外 8.240 → 3.166 → 5.403．", "支持"],
    ["H2 81 問", "SFT・GRPO は貪欲法でほぼ 100% 正答，pretrain は 0%．温度 1.0 では下がりシードでばらつく．", "pretrain 0/81，SFT 44/81（54.3%），GRPO 67/81（82.7%）．温度 1.0：SFT 49.4% ± 5.7pt，GRPO 83.0% ± 0.6pt．", "部分支持（方向は一致，SFT・GRPO は 100% に届かない）"],
    ["H3 範囲外", "33 問は大きく低下．整数形式は保ちやすいが値は合わない．", "SFT 0/33，GRPO 0/33（pretrain 1/33 は偶然）．整数応答率 SFT 100%，GRPO 97%．誤答は 0+1=→2，10+1=→10，0+9=→18 など．", "支持"],
    ["H4 コード構文", "pretrain はほぼ 0%．学習内は高く，学習外は低下．GRPO は SFT と同程度かやや低下．", "pretrain：output 14 件 1/14（7.1%），コード 60 件 23/60（38.3%）．SFT・GRPO：学習内 100%．関数 OOD 構文 7/12（pretrain 8/12），output 未知語 構文 6/6・対象語 0/6．", "部分支持（pretrain は長い課題文で構文 8/12・23/60，未知語テンプレートは構文低下なし）"],
    ["H5 ばらつき", "貪欲法は決定的．温度 1.0 はシード間で数%〜十数%変動し，コードの方がばらつきやすい．", "貪欲法は再現性テストで決定的．温度 1.0 の 81 問：SFT 49.4% ± 5.7pt（43.2〜54.3%），GRPO 83.0% ± 0.6pt（82.7〜84.0%）．", "支持"],
], widths=[12, 24, 44, 20], caption="表 14. 仮説 H1〜H5 と結果の照合．")}

<h2>4.5 限界と注意点</h2>
<ul>
<li><b>評価セットの規模</b>：学習外の OOD セットは足し算 33 問（カテゴリ別 5・18・10），コード 12 件・6 件であり，件数は統計的検出力から決めたものではない．カテゴリ別・セット別の割合は幅が大きい．</li>
<li><b>意味的正しさは未評価</b>：コードの評価は構文（compile 成功）と文字列一致・識別子の有無であり，実行して入出力が正しいかは測っていない．</li>
<li><b>OOD の語彙的未見性</b>：関数課題は識別子・指示文が学習データにないことを確認したが，概念が近いもの（例：flatten_nested と SFT の flatten nested list）を含む．</li>
<li><b>公開モデルの学習データ</b>：配布モデルは TinyCodes 全件・SFT 全件で学習済みであり，TinyCodes 損失は真の汎化誤差ではなく学習分布上の損失である．</li>
<li><b>評価条件の固定</b>：評価は 1 つのプロンプト形式，貪欲法と温度 1.0 のみである．他のプロンプトや温度では結果が変わる可能性がある．</li>
</ul>
"""

    # ------------------------------------------------------------------ 5 glossary
    def gl(rows):
        return table(["用語", "解説"], [[f"<b>{a}</b>", b] for a, b in rows],
                     widths=[23, 77], cls="glossary")

    gl_a = [
        ("CodeBot", "教科書 3 章で作る小型の言語モデル（GPT）．語彙数 1,000，文脈長 256，embed_dim 384，n_head 6，n_layer 6，ff_dim 1536，パラメータ数 11,505,640．課題1では事前学習・SFT・GRPO の 3 モデルを評価する．"),
        ("GPT / Transformer", "トークンの列を入力に，次に来るトークンの確率を出力するモデル．自己注意（self-attention）とフィードフォワード層を重ねる．未来のトークンを見ない因果マスクを使う．"),
        ("自己注意（self-attention）", "各トークンが前のトークンのどれをどれだけ参照するかを計算する仕組み．GPT は Transformer の decoder 部分を重ねた構造である．"),
        ("パラメータ", "学習で調整される重み．CodeBot の事前学習チェックポイントの state_dict の要素数は 11,505,640．"),
        ("文脈長（context length）", "モデルが一度に見られるトークンの最大数．CodeBot は 256．課題1では「プロンプト長＋最大生成長 ≤ 256」を全問で確認した．"),
        ("語彙数（vocab size）", "扱えるトークンの種類数．CodeBot は 1,000（バイト 256 + BPE マージ 743 + 終端トークン 1）．"),
        ("埋め込み（embedding） / 位置埋め込み", "トークン ID を 384 次元のベクトルに変換する表．位置埋め込みは「文の何番目か」を表すベクトルで，トークンの埋め込みに足し合わせる．"),
        ("トークン（token）", "モデルが文字列を扱う最小単位．CodeBot では UTF-8 のバイト列を BPE でまとめたもの．"),
        ("トークナイザ / BPE（Byte Pair Encoding）", "文字列をトークン ID 列に変換する仕組み．まず UTF-8 のバイト列（0〜255）にし，頻出する隣り合うペアを結合して語彙を 1,000 個にした．"),
        ("EOS / <|endoftext|>", "End Of Sequence．文の終わりを表す特別なトークン．CodeBot の ID は 999．生成は EOS を出した時点で停止する．"),
        ("事前学習（pretraining）", "大量のテキストで「次のトークンを予測する」学習を行うこと．CodeBot は TinyCodes で 20,000 iters（batch 32，文脈長 256，lr 3e-4）学習している．"),
        ("TinyCodes", "教科書に同梱されている Python コード集のデータ．2,677,398 トークン．CodeBot の事前学習に使われ，TinyCodes 損失の評価にも使う．"),
        ("コーパス（corpus）", "学習・評価に使うテキストの集合．課題1では TinyCodes がコード分布のコーパスである．"),
        ("次のトークン予測", "直前までのトークン列から，次に来るトークンの確率分布を予測するタスク．言語モデルの基本の学習目的である．"),
        ("交差エントロピー損失（CE）", "正解トークンに割り当てた確率 p に対して −log p をとった損失．正解に高い確率を置くほど小さくなる．"),
        ("NLL", "Negative Log-Likelihood（負の対数尤度）．正解トークンの −log 確率の平均．単位は nats/token．小さいほど良い．"),
        ("PPL", "Perplexity（パープレキシティ）．exp(NLL) で「モデルの迷いの大きさ」を表す．小さいほど良い．TinyCodes：事前学習 1.57，SFT 5.00，GRPO 5.18．"),
        ("教師強制（teacher forcing）", "評価でモデルに正解の文（参照応答）を渡し，各位置で次の正解トークンにどれだけ確率を置いたかを測る方法．"),
        ("マスク / −100", "損失を計算しないラベル位置を −100 にして除外すること．SFT と応答損失ではプロンプト部分をマスクし，応答トークンだけを損失にする．"),
        ("正解トークン / 参照応答", "参照応答（正解の応答）に含まれるトークン．応答損失では終端トークン（EOS）も含める．"),
        ("応答損失", "プロンプト部分を −100 でマスクし，正解の応答トークン（EOS を含む）だけで計算した平均 NLL（nats/token）．小さいほど正解の応答に確率を置けている．"),
        ("SFT（Supervised Fine-Tuning）", "指示と望ましい応答のペアで追加学習すること．CodeBot は対話データ 1,092 件で 500 iters（batch 32，lr 3e-4，AdamW）学習している．"),
        ("チャット形式", "「### Instruction:」に指示，「### Response:」に応答を書く対話用テンプレート．3 モデル共通のプロンプト形式として使う．"),
        ("プロンプト", "モデルに入力する文字列．課題1では <span class='mono'>### Instruction:\\n{instruction}\\n\\n### Response:\\n</span> の形式．"),
        ("応答 / 生成", "モデルがプロンプトの後に出力するトークン列（文字列）．"),
        ("破滅的忘却（catastrophic forgetting）", "新しいデータを学習することで，以前に覚えた能力が失われる現象．TinyCodes NLL が事前学習 0.449 → SFT 1.609 と悪化したこと．"),
        ("GRPO（Group Relative Policy Optimization）", "グループ単位の相対評価でモデルを強化学習する方法．CodeBot は 81 問の足し算で，1 プロンプトにつき 8 個の応答を生成し，報酬のグループ平均との差（advantage）で更新する（500 iters，batch 32，group size 8，lr 7e-6）．"),
        ("強化学習（RL）", "正解を直接教えるのではなく，報酬を手がかりにモデルの出力確率を調整する学習．"),
        ("報酬 / 報酬関数", "強化学習で応答の良さを数値化したもの．CodeBot の公式報酬は「応答中の最後の整数が答え i+j と一致すれば 1，そうでなければ 0」．"),
        ("グループ / グループ平均 / advantage", "GRPO は同じプロンプトに対して group size 個（8 個）の応答を生成する．グループ平均はその 8 個の報酬の平均，advantage は「各応答の報酬 − グループ平均」である．"),
        ("方策勾配 / クリッピング / epsilon", "方策勾配は advantage が正の応答の確率を上げ，負の応答の確率を下げる更新．クリッピング（epsilon = 0.2）は確率比が 0.8〜1.2 を外れたら勾配を止め，更新を安定させる．"),
        ("学習率 / AdamW / イテレーション / ミニバッチ", "学習率は 1 回の更新で重みを動かす幅．AdamW は代表的な最適化手法．イテレーション（iter）は 1 回のパラメータ更新，ミニバッチ（batch）は 1 回の更新に使うデータのまとまり．"),
        ("温度（temperature）", "確率分布の尖り具合を調整するパラメータ．logits を温度で割ってソフトマックスする．温度 0 は貪欲法（決定的），温度 1.0 はモデルの確率どおりにサンプリングする．"),
        ("貪欲法（greedy） / argmax", "毎回いちばん確率の高いトークンを 1 つ選ぶ生成方法．argmax は最大値の位置（ここでは最大確率のトークン）を選ぶ操作．温度 0 で使う．乱数を使わないので決定的である．"),
        ("サンプリング / 温度1.0サンプリング / 確率分布 / ソフトマックス", "サンプリングは確率分布に従ってトークンをランダムに選ぶこと．温度 1.0 で行うサンプリングを温度1.0サンプリングと呼ぶ．確率分布はモデルが次に来る各トークンに割り当てる確率の一覧．ソフトマックスは logits を確率に変換する関数．"),
        ("シード（seed） / 乱数", "乱数生成の初期値．固定すると同じ結果を再現できる．課題1はグローバルシード 20261217，評価サンプリングシード 20261217〜20261221 を使った．"),
        ("シード固定 / 再現性 / 決定的", "シード固定は乱数の初期値を固定すること．再現性は同じ手順で同じ結果が得られること．決定的は乱数を使わず，同じ入力なら必ず同じ出力になること（貪欲法）．"),
    ]
    gl_b = [
        ("学習内（In-domain）", "学習データに含まれている問題，または学習データと同じ分布の問題．課題1では足し算 81 問，output 14 件，コード課題 60 件．"),
        ("学習外（OOD）/ 学習外 OOD / Out-of-Distribution", "学習データに含まれていない問題．課題1では範囲外の足し算 33 問，output 未知語 6 件，未知の関数課題 12 件．"),
        ("汎化（generalization）", "学習していない初めての問題でも正しく答えられること．課題1の関心はこの汎化が起きているかである．"),
        ("学習内記憶 / 記憶 / 丸暗記", "学習データの問題と答えの対応を覚えていること．足し算 81 問の正答率は，計算能力ではなく学習内記憶を測っている．"),
        ("外挿（extrapolation）", "学習した範囲の外側に当てはめて予測すること．0 や 10 以上を含む足し算 33 問は，1〜9 の範囲の外挿にあたる．"),
        ("評価セット / 学習セット", "評価セットは成績を測るための問題の集合，学習セットはモデルの学習に使った問題の集合．両者を分けて評価する．"),
        ("リーク / リーク検査", "評価用の問題や答えが学習データに入り込むこと．課題1では OOD の識別子・指示文が TinyCodes と SFT に出現しないこと，8-gram の重複を記録することで検査した．"),
        ("識別子（identifier）", "変数名・関数名などの名前．学習外の関数課題では対象の関数名（kebab_to_snake など）を識別子として，学習データに出現しないことを確認した．"),
        ("8-gram", "単語（英数字の並び）を 8 個つなげた列．評価用の指示文と学習コーパスに同じ 8-gram がないかを調べ，データの重複（リーク）の目安にした．"),
        ("未知語（unknown word）", "学習データに一度も出てこない単語．output テンプレートの未知語 6 件は jazz, quince, quartz, cobalt, onyx, velvet．"),
        ("output テンプレート", "「output X」という指示に対して print('X') を返す形式のタスク．SFT データに 14 件ある．"),
        ("関数作成課題 / 関数シグネチャ / 未知の関数名", "英語の指示文で関数の作成を求める課題．関数シグネチャは関数名と引数の組み合わせ．学習外の 12 件は，関数名が TinyCodes と SFT に一度も出現しない未知の関数名を使っている．"),
        ("指示追従（instruction following）", "モデルが指示の内容に従って正しい出力を返すこと．構文が正しいだけでは指示追従とは言えない（例：kebab_to_snake に対して factorial_iter を返す）．"),
        ("正答率（accuracy）", "応答中の最後の整数が答えと一致した割合．GRPO の報酬と同じ判定規則である．"),
        ("厳密一致率（strict exact rate）", "応答全体が答えの数字のみと一致した割合．最後の整数だけを見る正答率より厳しい．"),
        ("整数応答率（integer response rate）", "応答に整数が 1 つ以上含まれる割合．足し算の「形式正常率（文法正常率）」として使う．"),
        ("完全一致（exact match）", "生成された応答が参照応答と文字列として完全に一致した割合．コード課題で測った．"),
        ("構文正答率（syntax validity rate）", "生成されたコードを compile に通して文法エラーがない割合．空応答は不正解として分母に含める．"),
        ("構文（syntax） / compile / 構文エラー", "Python の文法が正しいこと．<span class='mono'>compile(code, \"&lt;generated&gt;\", \"exec\")</span> が成功すれば構文正答．トップレベルでの return なども compile で検出できる．"),
        ("意味的正しさ（semantic correctness）", "コードを実行したときに，期待した入力に対して期待した出力が得られること．課題1では評価していない（限界）．"),
        ("実行テスト", "生成したコードを実際に動かして正しさを確かめるテスト．課題1では行っておらず，今後の課題である．"),
        ("概念 OOD（conceptual OOD）", "表面的な単语だけでなく，問題の概念レベルで学習データにない問題を評価すること．今後の課題である．"),
        ("空応答（empty response）", "EOS を即座に出して何も生成しない応答．構文正答率では不正解として分母に含める．事前学習は output 14 件で 13 件が空応答であった．"),
        ("EOS 率", "終端トークン（EOS）で停止した割合．事前学習の足し算 81 問は 95.1%，SFT・GRPO は 100% で停止した．"),
        ("応答長（平均生成トークン数）", "生成したトークン数の平均．方法・モデルによって生成の長さが異なるため記録する．"),
        ("範囲外の足し算", "1+1〜9+9 の範囲外の足し算．0 を含む 5 問，10 を含む 18 問，2 桁・混合 10 問の合計 33 問．"),
        ("評価条件", "プロンプト形式，生成方法（貪欲法・温度 1.0×5 シード），最大生成長（足し算 16，コード 128 トークン）などの条件．"),
    ]
    gl_c = [
        ("addition_in81", "足し算（学習内）の評価セット．1+1〜9+9 の 81 問．SFT データの 81 件，GRPO の学習プロンプト 81 問と一致する．"),
        ("addition_ood", "足し算（学習外）の評価セット 33 問．zero（0 を含む 5 問），with_10（10 を含む 18 問），two_digit（2 桁・混合 10 問）の 3 カテゴリからなる．"),
        ("zero（0 を含む 5 問）", "0+0, 0+1, 0+9, 1+0, 9+0．0 の位置（左・右）と端（1, 9）を押さえる 5 問．"),
        ("with_10（10 を含む 18 問）", "10+1〜10+9 と 1+10〜9+10 の 18 問．境界値 10 が左にある場合と右にある場合を全数で測る．"),
        ("two_digit（2 桁・混合 10 問）", "10+10, 11+11, 12+12, 19+19, 25+17, 34+56, 99+1, 13+8, 18+7, 12+9．繰り上がり・桁数・大小の代表例 10 問．"),
        ("code_in_output14", "コード（学習内）の評価セット 14 件．SFT データの <span class='mono'>output X</span> テンプレート全件．"),
        ("code_in_sampled60", "コード（学習内）の評価セット 60 件．SFT 1,092 件から足し算 81・output 14・構文不正 482 を除いた 515 件の母集団から，シード 20261217 で抽出（11.6%）．"),
        ("code_ood", "コード（学習外）の関数作成課題 12 件．識別子・指示文が TinyCodes と SFT に一度も出現しないことを確認した自作課題．"),
        ("code_template_ood", "コード（学習外）の output 未知語 6 件．テンプレート <span class='mono'>output X</span> を固定し，語だけを未知語に差し替えた合成 OOD．"),
        ("全数 / 母集団 / 固定シード抽出", "全数はサンプリングせずデータにあるものをすべて評価すること．母集団は抽出の対象になる全体（60 件では 515 件）．固定シード抽出は乱数の初期値を固定して再現可能に選ぶこと．"),
        ("非重複窓 / 窓（window）", "TinyCodes を 256 トークンずつ重なりなく区切った評価単位．全 10,458 窓を評価した．"),
        ("設計割当 / 統計的検出力 / 代表例", "設計割当は統計的な標本抽出ではなく，調べたい軸がそろうように手で件数を決めること．統計的検出力は本当の差を検出できる確率だが，課題1の OOD 件数はこの計算で決めていない．代表例はカテゴリ全体の全数ではなく特徴を押さえるために選んだ例．"),
    ]
    gl_d = [
        ("平均 / 標準偏差（SD） / 不偏 SD", "平均は値の和を個数で割ったもの．標準偏差（SD）はばらつきの大きさ．不偏 SD は ddof = 1 で計算した標本標準偏差．課題1はシード 5 つの正答率の平均 ± 不偏 SD を報告した．"),
        ("pt（パーセンテージポイント）", "割合の差の単位．54.3% → 82.7% は +28.4pt．"),
        ("ばらつき / シード間変動", "同じ条件でも乱数のシードを変えると結果が変わること，その大きさ．温度 1.0×5 シードで測った．"),
        ("95%信頼区間 / Wilson 95% 信頼区間 / bootstrap 95% CI", "推定の不確かさを表す区間．Wilson は正答率のような 0〜1 の割合に使える区間，bootstrap は復元抽出を繰り返して求める区間．課題1では両方を併記した．"),
        ("単体テスト / unittest", "個々の関数や処理が正しく動くかを自動で確かめるテスト．課題1では 30 件を作成し，すべて成功した．"),
        ("公式 generate との一致 / SFTDataset 一致 / 手計算一致", "評価コードの正しさを確かめるための比較．バッチ生成の貪欲法が公式 <span class='mono'>generate</span> と同じ出力になること，SFT の系列・ラベルが公式 SFTDataset と同じになること，損失が手計算と一致することを確認した．"),
        ("SHA256 / ハッシュ / マニフェスト", "SHA256 はファイルの内容から作る 256 ビットの文字列．同じファイルかを確認するために使う．マニフェストは評価セットの件数・SHA256・リーク検査結果をまとめたファイル．"),
        ("config.json / env.json / run.log / JSONL", "実行の設定（config.json），環境（env.json），実行ログ（run.log），1 行 1 レコードの JSON（JSONL）．課題1は実行 ID ごとのディレクトリに保存した．"),
        ("CPU / venv / uv / uv.lock / PyTorch", "CPU は中央処理装置．今回は CPU 推論で評価した．venv は Python の仮想環境，uv はパッケージ管理，uv.lock は依存バージョンの固定ファイル，PyTorch（torch 2.9.1+cpu）は深層学習ライブラリである．"),
        ("実行 ID / ディレクトリ分離", "実行ごとに group1/main_20261217 のような ID のディレクトリを分け，設定・環境・出力を混ざらないように保存すること．"),
        ("AI利用記録", "AI に何を依頼し，どう確認したかを残した記録．課題1では AI の生成コードを 30 件のテストで確認した．"),
    ]
    gl_e = [
        ("仮説（hypothesis）", "実験の前に立てる予測．結果と照らして検証する．課題1では H1〜H5 を実験前に記述した．"),
        ("H1（損失の仮説）", "コード分布の損失は pretrain < SFT ≒ GRPO となり，SFT・GRPO はチャットや算術の学習でコード損失が悪化する（忘却）．応答損失は学習内で改善し，範囲外は高い．"),
        ("H2（81 問の仮説）", "足し算 81 問は学習データそのものなので，SFT・GRPO は貪欲法でほぼ 100% 正答し，pretrain は 0% に近い．温度 1.0 では下がりシードでばらつく．"),
        ("H3（範囲外の仮説）", "範囲外 33 問では全モデルで正答率が大きく低下する．GRPO は整数形式は保ちやすいが値は合いにくい．81 問の高正答率は学習内記憶の証拠にすぎない．"),
        ("H4（構文の仮説）", "pretrain はチャット形式を知らず構文正答率がほぼ 0%．SFT・GRPO は学習内で高く，学習外では低下する．GRPO は SFT 同程度かやや低下する（忘却）．"),
        ("H5（ばらつきの仮説）", "貪欲法は決定的．温度 1.0 ではシード間で正答率・構文正答率に数%〜十数%のばらつきが生じ，短い足し算より長いコード生成の方がばらつきやすい．損失は平均だけでなく SD・95% 信頼区間も報告する．"),
        ("検証 / 支持 / 部分支持 / 不支持", "検証は仮説と結果を照合すること．結果が予測の範囲に収まれば支持，一部だけ合えば部分支持，合わなければ不支持とする．"),
        ("学習内タスク / 学習外タスク / 形式のミスマッチ", "学習内タスクは学習データに含まれる課題，学習外タスクは含まれない課題．形式のミスマッチは，モデルが学習した入力形式と評価の形式が食い違うこと（pretrain がチャット形式を知らないこと）．"),
    ]

    sec5 = f"""
<h1 class="newpage">5. 用語集（課題1に出てくる用語すべて）</h1>
<p>本章では，課題1のスライド・発表者ノート・実験コードに出てくる用語をカテゴリ別にまとめる．各用語は「意味」と「課題1での使われ方」を短く説明する．</p>
<h2>5.1 モデルと学習の用語</h2>
{gl(gl_a)}
<h2>5.2 評価とデータの用語</h2>
{gl(gl_b)}
<h2>5.3 評価セット名と件数・調査設計の用語</h2>
{gl(gl_c)}
<h2>5.4 統計・再現性・実験運用の用語</h2>
{gl(gl_d)}
<h2>5.5 仮説・検証の用語</h2>
{gl(gl_e)}
"""

    sec6 = """
<h1 class="newpage">6. 口頭試問で確認されやすい Q&amp;A</h1>
<table>
<colgroup><col style="width:30%"><col style="width:70%"></colgroup>
<thead><tr><th>質問</th><th>回答の要点</th></tr></thead>
<tbody>
<tr><td><b>Q. なぜ 81 問を評価するだけで「足し算の能力」とは言えないの？</b></td><td>A. 81 問は SFT データに答え付きで含まれ，GRPO の学習プロンプト・報酬対象でもある．実際 SFT は 44/81（54.3%），GRPO は 67/81（82.7%）だが，範囲外 33 問は 0/33 である．81 問の正答率は学習内記憶・報酬への適合を測っている．</td></tr>
<tr><td><b>Q. 81 問が学習データに含まれることはどう確認した？</b></td><td>A. <span class="mono">tiny_codes_sft.json</span> に <span class="mono">i+j=</span> 形式の指示がちょうど 81 件あり，応答が str(i+j) と一致することを <span class="mono">build_datasets.py</span> の assertion で確認した．GRPO の学習プロンプトも同じ形式である．</td></tr>
<tr><td><b>Q. なぜ事前学習は TinyCodes 損失が最小なのに，構文正答率が低いの？</b></td><td>A. 事前学習はチャット形式を知らないため，短い指示では EOS を即座に出して空応答になる（output 14 件で 13 件が空）．長い関数課題文では TinyCodes 風のコードを生成するが，課題には従わない（対象関数名を含むもの 0/12）．</td></tr>
<tr><td><b>Q. なぜ SFT は学習データそのものの 81 問でも 54.3% しか正解できない？</b></td><td>A. 81 問は同じテンプレートで答えの数字だけが違う問題で，500 回の更新ですべてを覚えきるには至らなかった．SFT の 81 問の応答損失は 0.407 で，output 14 件の 0.001 より高い．誤答は答えと ±1 程度の近い値に寄る傾向がある．</td></tr>
<tr><td><b>Q. GRPO は結局何を改善した？</b></td><td>A. 学習 81 問の正答率を 44/81 から 67/81 に上げ，温度 1.0 の SD を 5.7pt から 0.6pt に下げた．一方，範囲外 33 問は 0/33 のままで，範囲外応答損失は SFT 3.166 → GRPO 5.403 と悪化した．</td></tr>
<tr><td><b>Q. 構文が通れば正しいコードと言える？</b></td><td>A. 言えない．学習外の関数課題 12 件で構文が通るものは 7/12 あったが，構文 OK かつ対象関数名を含むものは 1/12 であった（例：kebab_to_snake に対して factorial_iter）．output 未知語 6 件も構文 6/6 だが正しい語は 0/6（例：output jazz → print('ze')）．</td></tr>
<tr><td><b>Q. 評価コードの正しさはどう担保した？</b></td><td>A. 30 件の単体テストすべて成功．公式 generate との一致（貪欲法・同一シード），公式 SFTDataset との一致，損失の手計算一致，81 問の完全性，OOD との重複なし，リーク検査，固定シード再現性，統計計算を確認した．</td></tr>
<tr><td><b>Q. なぜ件数は 81・33・14・60・12・6 なの？</b></td><td>A. 81（9×9）・14（output 全件）・1,092 件・10,458 窓はデータで決まる全数．60 件は 515 件の母集団から固定シードで抽出（11.6%，1 件 ≈ 1.7pt）．33 問は 0 を含む 5 問・10 を含む 18 問・2 桁混合 10 問，12 件は多様な関数 12 種，6 件は未知語 6 語で，統計的検出力ではなく比較したい軸を押さえる設計割当である．</td></tr>
<tr><td><b>Q. 学習外の評価はどうやってリークを防いだ？</b></td><td>A. 関数課題 12 件は，識別子と指示文が TinyCodes と SFT に完全一致で出現しないことを program で確認し，8-gram の重複も記録した．output 未知語 6 件も各語が TinyCodes と SFT に出現しないことを確認した．</td></tr>
</tbody></table>
<div class="tbl-note">表 15. 口頭試問で確認されやすい質問と回答の要点．</div>
"""
    body = "\n".join([cover, sec1, sec2, sec3, sec4, sec5, sec6])
    html_text = f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>課題1 解説資料（流れ・実施内容・結果・用語集）</title>
<style>{css}</style></head><body>{body}</body></html>"""
    html_text = html_text.replace("、", "，").replace("。", "．")
    out = REPORT / "task1_guide.html"
    out.write_text(html_text, encoding="utf-8")
    print("written", out)
    # 編集可能な Word 文書（.docx）も同じ内容から生成する
    from build_report_docx import html_to_docx
    docx_out = REPORT / "task1_guide.docx"
    html_to_docx(out, docx_out)
    print("written", docx_out)


if __name__ == "__main__":
    main()
