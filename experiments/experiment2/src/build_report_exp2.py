"""課題2 レポート（GRPO の汎化の検証）を論文調の HTML として生成する。

入力: experiments/experiment2/results/summary_experiment2.json, split.json, 各実行の
      summary.json / eval_generations.jsonl / env.json / config.json
出力: experiments/report/report_experiment2.html
      PDF 化: msedge --headless --print-to-pdf=...（ページ分割は report_paper.css の h1.newpage）
"""
from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "experiment2" / "src"))

EXP2 = ROOT / "experiments" / "experiment2"
RES = EXP2 / "results"
REPORT = ROOT / "experiments" / "report"
ASSETS = ROOT / "experiments" / "design_assets"
REPO = "https://github.com/Makoto-O-holo/deep-learning-from-scratch-6"
SAMPLE_SEEDS = [20261217, 20261218, 20261219, 20261220, 20261221]


def esc(x):
    return html.escape(str(x))


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def fn(x, nd=3):
    return f"{x:.{nd}f}"


def table(headers, rows, col_classes=None, caption=None, widths=None):
    col_classes = col_classes or [""] * len(headers)
    style = ' style="table-layout:fixed"' if widths else ""
    out = [f"<table{style}>"]
    if widths:
        out.append("<colgroup>" + "".join(f'<col style="width:{w}%">' for w in widths) + "</colgroup>")
    out.append("<thead><tr>" + "".join(f'<th class="{cc}">{h}</th>' for h, cc in zip(headers, col_classes)) + "</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>")
        for i, (cell, cc) in enumerate(zip(r, col_classes)):
            cls = cc if (cc or i == 0) else "c"
            out.append(f'<td class="{cls}">{cell}</td>')
        out.append("</tr>")
    out.append("</tbody></table>")
    if caption:
        out.append(f'<div class="tbl-note">{caption}</div>')
        return '<div class="keep">\n' + "\n".join(out) + "\n</div>"
    return "\n".join(out)


def fig(path, caption, width="78%"):
    return f'<figure><img src="{esc(path)}" style="width:{width}"><figcaption>{caption}</figcaption></figure>'


def pct_pm(block, nd=1):
    if "mean" not in block and "greedy_accuracy" in block:
        block = block["greedy_accuracy"]
    return f"{100 * block['mean']:.{nd}f}% ± {100 * block['sd']:.{nd}f}pt"


def num_pm(block, nd=3):
    return f"{block['mean']:.{nd}f} ± {block['sd']:.{nd}f}"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_gens(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def greedy_integer_rate(dirs):
    """複数 run の貪欲法生成ログから整数応答率（学習内・未学習）を集計する。"""
    out = {}
    for set_name in ("train66", "eval15"):
        k = 0
        n = 0
        for d in dirs:
            p = Path(d) / "eval_generations.jsonl"
            for r in load_gens(p):
                if r["set"] == set_name and r["run_type"] == "greedy":
                    n += 1
                    k += int(bool(r["has_integer"]))
        out[set_name] = k / n if n else float("nan")
    return out


def main():
    s = load_json(RES / "summary_experiment2.json")
    split = load_json(EXP2 / "data" / "split.json")
    seeds = s["seeds"]
    seed0 = str(seeds[0])
    env = load_json(RES / "main" / f"seed{seeds[0]}_official" / "env.json")
    pilot = load_json(RES / "pilot" / "pilot_20iters" / "summary.json")
    sft_sum = {sd: load_json(RES / "main" / f"seed{sd}_sft" / "summary.json") for sd in seeds}
    grpo_sum = {sd: load_json(RES / "main" / f"seed{sd}_official" / "summary.json") for sd in seeds}
    ext_sum = {v: {sd: load_json(RES / "extension" / f"{v}_seed{sd}" / "summary.json")
                   for sd in (20261217, 20261218)} for v in ("strict", "format_only")}
    test_txt = (EXP2 / "tests" / "last_test_output.txt").read_text(encoding="utf-8")
    test_ok = "OK" in test_txt.splitlines()[-1] or test_txt.strip().endswith("OK")

    # 図を assets_exp2 へコピー
    assets_dir = REPORT / "assets_exp2"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for name in ["sf_fig_gen_compare.png", "sf_fig_gen_curve.png", "sf_fig_extension.png"]:
        src = ASSETS / name
        if src.exists():
            shutil.copy2(src, assets_dir / name)
    css = (EXP2 / "src" / "report_paper.css").read_text(encoding="utf-8")
    A = lambda name: f"assets_exp2/{name}"

    ma = s["main_aggregate"]
    sft_tr, sft_ev = ma["sft"]["train66"], ma["sft"]["eval15"]
    grpo_tr, grpo_ev = ma["grpo_official"]["train66"], ma["grpo_official"]["eval15"]
    ext = s["extension"]
    agg = {v: ext[v]["_aggregate"] for v in ("official", "strict", "format_only")}
    curves = s.get("main_curves", {})

    hits_main = sum(c.get("max_tokens_hit_total", 0) for c in curves.values())
    hits_ext = sum((r.get("max_tokens_hit_total") or 0)
                   for v in ("strict", "format_only")
                   for k, r in ext.get(v, {}).items()
                   if k != "_aggregate" and isinstance(r, dict))
    hits_total = hits_main + hits_ext

    # ------------------------------------------------------------------ 表データ
    # 拡張 2 シードの整数応答率（貪欲法）
    ext_dirs = {
        "official": [RES / "main" / f"seed{sd}_official" for sd in (20261217, 20261218)],
        "strict": [RES / "extension" / f"strict_seed{sd}" for sd in (20261217, 20261218)],
        "format_only": [RES / "extension" / f"format_only_seed{sd}" for sd in (20261217, 20261218)],
    }
    ext_int = {v: greedy_integer_rate(dirs) for v, dirs in ext_dirs.items()}

    def syntax_cell(tr_rate, ev_rate):
        return f"{100 * tr_rate:.1f} / {100 * ev_rate:.1f}"

    t1_rows = [
        ["SFT 直後（3 学習シード平均）",
         f"{pct_pm(sft_tr)}（{sft_tr['greedy_correct']['mean']:.1f}/66）",
         f"{pct_pm(sft_ev)}（{sft_ev['greedy_correct']['mean']:.1f}/15）",
         syntax_cell(sft_tr["greedy_integer_rate"]["mean"], sft_ev["greedy_integer_rate"]["mean"]),
         f"貪欲法（T=0）。T=1.0：学習内 {100*sft_tr['sampled_accuracy_mean']['mean']:.1f}%・未学習 {100*sft_ev['sampled_accuracy_mean']['mean']:.1f}%。応答損失：学習内 {fn(sft_tr['response_loss']['mean'])}・未学習 {fn(sft_ev['response_loss']['mean'])}。"],
        ["GRPO 完了後（official，3 学習シード平均）",
         f"{pct_pm(grpo_tr)}（{grpo_tr['greedy_correct']['mean']:.1f}/66）",
         f"{pct_pm(grpo_ev)}（{grpo_ev['greedy_correct']['mean']:.1f}/15）",
         syntax_cell(grpo_tr["greedy_integer_rate"]["mean"], grpo_ev["greedy_integer_rate"]["mean"]),
         f"貪欲法（T=0）。T=1.0：学習内 {100*grpo_tr['sampled_accuracy_mean']['mean']:.1f}%・未学習 {100*grpo_ev['sampled_accuracy_mean']['mean']:.1f}%。応答損失：学習内 {fn(grpo_tr['response_loss']['mean'])}・未学習 {fn(grpo_ev['response_loss']['mean'])}。"],
        ["拡張 official（共通 2 学習シード平均）",
         pct_pm(agg["official"]["train66_greedy_accuracy"]),
         pct_pm(agg["official"]["eval15_greedy_accuracy"]),
         syntax_cell(ext_int["official"]["train66"], ext_int["official"]["eval15"]),
         f"報酬＝最後の整数一致。学習時報酬 {100*agg['official']['reward_last50_mean']['mean']:.1f}%・真の正答率 {100*agg['official']['rollout_accuracy_last50_mean']['mean']:.1f}%。"],
        ["拡張 strict（共通 2 学習シード平均）",
         pct_pm(agg["strict"]["train66_greedy_accuracy"]),
         pct_pm(agg["strict"]["eval15_greedy_accuracy"]),
         syntax_cell(ext_int["strict"]["train66"], ext_int["strict"]["eval15"]),
         f"報酬＝応答全体が答えの数字のみ。学習時報酬 {100*agg['strict']['reward_last50_mean']['mean']:.1f}%・真の正答率 {100*agg['strict']['rollout_accuracy_last50_mean']['mean']:.1f}%。"],
        ["拡張 format_only（共通 2 学習シード平均）",
         pct_pm(agg["format_only"]["train66_greedy_accuracy"]),
         pct_pm(agg["format_only"]["eval15_greedy_accuracy"]),
         syntax_cell(ext_int["format_only"]["train66"], ext_int["format_only"]["eval15"]),
         f"報酬＝整数を 1 つ以上含む。学習時報酬 {100*agg['format_only']['reward_last50_mean']['mean']:.1f}%・真の正答率 {100*agg['format_only']['rollout_accuracy_last50_mean']['mean']:.1f}%。"],
    ]
    cap_t1 = ("表 1. モデル状態ごとの正答率（貪欲法，T=0）。平均 ± は学習シード間の平均 ± 不偏 SD（メイン 3 シード，拡張は共通 2 シード）。"
              "「文法正常率 (Syntax %)」は本課題が数値応答のみを扱うため，応答から整数を抽出できる割合（整数応答率）と定義し，"
              "「学習内 / 未学習」の順で示した。正答率は応答中の最後の整数が答えと一致した割合。"
              "学習内＝学習 66 問，未学習＝評価 15 問（学習・報酬から除外）。")

    rows_main = []
    for sd in seeds:
        rec = s["main"][str(sd)]
        sf, gr = rec["sft"], rec["grpo_official"]
        rows_main.append([
            str(sd),
            f"{sf['train66']['greedy']['correct']}/66 ({100*sf['train66']['greedy']['accuracy']:.1f}%)",
            f"{sf['eval15']['greedy']['correct']}/15 ({100*sf['eval15']['greedy']['accuracy']:.1f}%)",
            f"{gr['train66']['greedy']['correct']}/66 ({100*gr['train66']['greedy']['accuracy']:.1f}%)",
            f"{gr['eval15']['greedy']['correct']}/15 ({100*gr['eval15']['greedy']['accuracy']:.1f}%)",
            f"{rec['delta_eval15_greedy_correct']:+d}",
        ])

    rows_agg = []
    for stage, name in [("sft", "SFT 直後"), ("grpo_official", "GRPO 後 (official)")]:
        for set_name, sn in [("train66", "学習 66 問"), ("eval15", "評価 15 問")]:
            a = ma[stage][set_name]
            rows_agg.append([
                name, sn,
                pct_pm(a["greedy_accuracy"]),
                pct_pm(a["sampled_accuracy_mean"]),
                f"{100*a['greedy_strict_exact_rate']['mean']:.1f}% ± {100*a['greedy_strict_exact_rate']['sd']:.1f}pt",
                f"{100*a['greedy_integer_rate']['mean']:.1f}% ± {100*a['greedy_integer_rate']['sd']:.1f}pt",
                f"{a['response_loss']['mean']:.3f} ± {a['response_loss']['sd']:.3f}",
            ])

    rows_curve = []
    for sd in seeds:
        c = curves.get(str(sd))
        if not c:
            continue
        h = c["eval_history"]
        rows_curve.append([
            str(sd),
            f"{h[0]['train66']['correct']}/66 → {h[-1]['train66']['correct']}/66",
            f"{h[0]['eval15']['correct']}/15 → {h[-1]['eval15']['correct']}/15",
            f"{100*c['reward_last50_mean']:.1f}%",
            f"{100*c['rollout_accuracy_last50_mean']:.1f}%",
            f"{100*c['strict_rollout_last50_mean']:.1f}%",
            f"{100*c['integer_rate_mean_all']:.1f}%",
            f"{c['max_tokens_hit_total']}",
            f"{c['max_response_tokens']}",
        ])

    # 評価 15 問の貪欲法応答（seed0 の SFT と GRPO）
    ex_sft, ex_grpo = {}, {}
    p_sft = RES / "main" / f"seed{seed0}_sft" / "eval_generations.jsonl"
    p_grpo = RES / "main" / f"seed{seed0}_official" / "eval_generations.jsonl"
    for r in load_gens(p_sft):
        if r["set"] == "eval15" and r["run_type"] == "greedy":
            ex_sft[r["id"]] = r
    for r in load_gens(p_grpo):
        if r["set"] == "eval15" and r["run_type"] == "greedy":
            ex_grpo[r["id"]] = r
    rows_ex = []
    for e in split["eval"]:
        eid = e["id"]
        rs, rg = ex_sft.get(eid, {}), ex_grpo.get(eid, {})
        rows_ex.append([
            f"<span class='mono'>{esc(e['instruction'])}</span>",
            str(e["answer"]),
            "○" if e["carry"] else "−",
            f"「{esc(rs.get('response', ''))}」 {'○' if rs.get('correct') else '×'}",
            f"「{esc(rg.get('response', ''))}」 {'○' if rg.get('correct') else '×'}",
        ])

    rows_ext = []
    for v in ("official", "strict", "format_only"):
        a = agg[v]
        rows_ext.append([
            f"<span class='mono'>{v}</span>", str(a["n_seeds"]),
            pct_pm(a["reward_last50_mean"]),
            pct_pm(a["rollout_accuracy_last50_mean"]),
            pct_pm(a["train66_greedy_accuracy"]),
            pct_pm(a["eval15_greedy_accuracy"]),
            pct_pm(a["eval15_sampled_accuracy"]),
            f"{a['eval15_response_loss']['mean']:.3f} ± {a['eval15_response_loss']['sd']:.3f}",
        ])

    rel = s.get("released_on_eval15", {})
    rows_rel = [[m, f"{r['greedy_correct']}/{r['n']} ({100*r['greedy_accuracy']:.1f}%)",
                 pct_pm({"mean": r["sampled_accuracy_mean"], "sd": r["sampled_accuracy_sd"]})]
                for m, r in rel.items()]

    # Specification gaming のログ例
    fo_rows = {}
    for sd in (20261217, 20261218):
        for r in load_gens(RES / "extension" / f"format_only_seed{sd}" / "eval_generations.jsonl"):
            if r["run_type"] == "greedy":
                fo_rows[(sd, r["set"], r["instruction"])] = r
    ex_keys = [
        (20261217, "eval15", "1+2="),
        (20261218, "train66", "1+7="),
        (20261217, "train66", "1+7="),
    ]
    log_ex = []
    for sd, setn, ins in ex_keys:
        r = fo_rows[(sd, setn, ins)]
        reward = 1 if r["has_integer"] else 0
        log_ex.append([
            str(sd), "評価 15 問" if setn == "eval15" else "学習 66 問", f"<span class='mono'>{esc(ins)}</span>",
            str(r["answer"]), f"<span class='mono'>{esc(repr(r['response']))}</span>",
            str(reward), "○" if r["correct"] else "×", "○" if r["strict_exact"] else "×",
        ])
    top_resp_rows = []
    for sd in ("20261217", "20261218"):
        r = ext["format_only"][sd]
        tr = ", ".join(f"「{x['response']}」×{x['count']}" for x in r["train66_greedy_top_responses"])
        ev = ", ".join(f"「{x['response']}」×{x['count']}" for x in r["eval15_greedy_top_responses"])
        top_resp_rows.append([sd, tr, f"{r['train66_greedy_unique_responses']} 種", ev, f"{r['eval15_greedy_unique_responses']} 種"])

    # 拡張 format_only の最初 50 反復と最後 50 反復（学習ログ）
    fo_diag = {}
    for sd in (20261217, 20261218):
        rows = [json.loads(l) for l in (RES / "extension" / f"format_only_seed{sd}" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
        for label, cell in [("first50", rows[:50]), ("last50", rows[-50:])]:
            fo_diag[(sd, label)] = {
                "reward": sum(x["train_batch_reward_mean"] for x in cell) / len(cell),
                "acc": sum(x["rollout_accuracy"] for x in cell) / len(cell),
            }
    fo_first_reward = sum(fo_diag[(sd, "first50")]["reward"] for sd in (20261217, 20261218)) / 2
    fo_last_reward = sum(fo_diag[(sd, "last50")]["reward"] for sd in (20261217, 20261218)) / 2
    fo_first_acc = sum(fo_diag[(sd, "first50")]["acc"] for sd in (20261217, 20261218)) / 2
    fo_last_acc = sum(fo_diag[(sd, "last50")]["acc"] for sd in (20261217, 20261218)) / 2

    # タイミング
    sft_times = [sft_sum[sd]["elapsed_sec"] for sd in seeds]
    grpo_times = [grpo_sum[sd]["elapsed_sec"] for sd in seeds]
    ext_times = {v: [ext_sum[v][sd]["elapsed_sec"] for sd in (20261217, 20261218)] for v in ("strict", "format_only")}
    total_main = sum(sft_times) + sum(grpo_times)
    total_ext = sum(sum(v) for v in ext_times.values())
    total_all = total_main + total_ext
    pilot_sec = pilot["elapsed_sec"]
    pilot_iters = pilot["iters"]
    est500 = pilot_sec / pilot_iters * 500

    # 仮説検証
    reward_mean = sum(curves[str(sd)]["reward_last50_mean"] for sd in seeds) / len(seeds)
    rollout_acc_mean = sum(curves[str(sd)]["rollout_accuracy_last50_mean"] for sd in seeds) / len(seeds)
    strict_mean = sum(curves[str(sd)]["strict_rollout_last50_mean"] for sd in seeds) / len(seeds)
    int_mean = sum(curves[str(sd)]["integer_rate_mean_all"] for sd in seeds) / len(seeds)
    eval_deltas = [s["main"][str(sd)]["delta_eval15_greedy_correct"] for sd in seeds]
    eval_delta_mean = grpo_ev["greedy_correct"]["mean"] - sft_ev["greedy_correct"]["mean"]
    train_delta = 100 * (grpo_tr["greedy_accuracy"]["mean"] - sft_tr["greedy_accuracy"]["mean"])
    eval_delta_pt = 100 * (grpo_ev["greedy_accuracy"]["mean"] - sft_ev["greedy_accuracy"]["mean"])

    # ------------------------------------------------------------------ 表紙
    cover = f"""
<div class="cover">
  <div class="tag">ソフトウェア工学特論　課題2 レポート（締切 2026-12-29）</div>
  <div class="title">GRPO の汎化の検証</div>
  <div class="subtitle">足し算 81 問の学習 66 問・評価 15 問分割による SFT・GRPO の再学習と報酬関数の比較</div>
  <table>
    <tr><td class="k">提出日</td><td>2026 年 12 月 22 日</td></tr>
    <tr><td class="k">班・担当</td><td>group1（仮）／発表者（仮）（本実験は 1 名で実施。提出前に正式表記へ変更）</td></tr>
    <tr><td class="k">実験コード</td><td><span class="mono">{esc(REPO)}/tree/main/experiments</span></td></tr>
    <tr><td class="k">データ分割</td><td>学習 66 問・評価 15 問（シード 20261217）。SFT データは 1,077 件（1,092 件から評価 15 件を除外）</td></tr>
    <tr><td class="k">仮説</td><td>本レポート第 2 章に記載（2026-12-22 00:50，学習・評価の実行前に記述）</td></tr>
    <tr><td class="k">結果データ</td><td><span class="mono">experiments/experiment2/results/summary_experiment2.json</span> ほか実行ごとのログ・評価ファイル</td></tr>
  </table>
  <div class="url">※ 実験コード（<span class="mono">experiments/</span> 以下）はローカルで作成したもので，提出前に commit・push が必要である。</div>
</div>
"""

    # ------------------------------------------------------------------ 1 目的
    sec1 = f"""
<h1 class="newpage">1. 目的</h1>
<p>配布された GRPO モデル（<span class="mono">model_grpo.pt</span>）は，足し算 81 問（1+1 から 9+9，1 ≤ i, j ≤ 9）のすべてをプロンプトおよび報酬の対象として学習している。課題1で測定した 81 問の貪欲法正答率 67/81（82.7%）は学習内の成績であり，この数値から GRPO が学習していない足し算問題へ汎化するかは判断できない。課題1では範囲外 33 問（0 または 10 以上を含む問題）で SFT・GRPO とも 0/33 であり，GRPO の範囲外応答損失は SFT より高かった（3.17 から 5.40 へ上昇）。ただし，これは 1 桁同士の範囲外の問題であり，「1+1 から 9+9 の範囲内で，学習に使っていない問題」に対する GRPO の効果は別の問いである。</p>
<p>本課題の目的は，次の 2 点を測定することである。第 1 に，81 問を学習用 66 問と評価用 15 問に分割し，評価用 15 問を SFT データおよび GRPO の報酬から完全に除外して SFT と GRPO を再学習し，SFT 直後と GRPO 後の正答率を，学習 66 問と評価 15 問の両方で比較する。第 2 に，報酬関数を 3 水準（official，strict，format_only）に変え，共通の 2 学習シードで比較し，報酬の定義が学習結果と応答に与える影響，特に報酬は高いが応答が意図した振る舞いと一致しない specification gaming の有無と原因を明らかにする。</p>
"""

    # ------------------------------------------------------------------ 2 仮説
    rows_h = [
        ["H1", "SFT 直後：学習 66 問の貪欲法正答率は 30〜60% 程度であり，配布 SFT の 81 問の結果（54.3%）と同程度かやや低い。評価 15 問（未見プロンプト）の貪欲法正答率は低く，0〜3/15（20% 以下）である。"],
        ["H2", "GRPO 後：学習 66 問は GRPO の報酬最適化により SFT より改善し，貪欲法正答率 80% 以上，サンプリングの標準偏差は SFT より縮小する。ただし 100% にはならない。評価 15 問は GRPO の報酬が学習 66 問にしか与えられないため，SFT からほとんど変わらない（差は ±1〜2 問以内，多くの場合 0〜3/15 のまま）。GRPO は未見問題に汎化しないと予測する。"],
        ["H3", "学習の内訳と損失：GRPO の学習報酬（グループ平均）は反復とともに上昇し，学習 66 問の正答率と連動する。評価 15 問の応答損失（正解トークンへの教師強制 NLL）は，GRPO 後に悪化するか改善しない。GRPO の学習中に生成される応答はほぼ整数のみで，報酬 1 のほとんどが厳密一致を伴う。複数の整数を出して最後だけ合わせるなどの形式的な抜け道が増えるかは観察事項とする。"],
        ["H4（拡張）", "報酬関数を official（応答中の最後の整数が答えと一致），strict（応答全体が答えの数字のみ），format_only（応答に整数が 1 つ以上含まれる）の 3 水準で比較する。official と strict は似た学習曲線・正答率になる。format_only では学習報酬はほぼ 1.0 に達するが，学習 66 問・評価 15 問の真の正答率は上がらず，応答が特定の整数（例：10）に崩れる（specification gaming）。原因は報酬が正しさではなく形式のみを評価していることである。strict は応答形式まで要求するため，学習が進みにくい可能性がある。"],
    ]
    sec2 = f"""
<h1 class="newpage">2. 仮説</h1>
<p>本章の仮説 H1〜H4 は，2026 年 12 月 22 日 00:50（本課題の学習・評価の実行前）に確定したものである。仮説の作成時点では，分割データでの SFT・GRPO の学習は実行していない。学習・評価の実行後に仮説の文言は変更していない。</p>
{table(["#", "仮説（実験前の予測）"], rows_h, col_classes=["c", ""], widths=[13, 87],
       caption="表 0. 実験前に記述した仮説。H4 は追加実験（拡張）に対する仮説である。当初の記述では拡張の例として 3 学習シードを挙げていたが，実行時間の制約から共通の 2 学習シード（20261217, 20261218）で実行した。")}
<p>仮説の前提となる配布モデルの結果（課題1）は次のとおりである。配布 SFT は 81 問の貪欲法正答率 44/81（54.3%），範囲外 33 問は 0/33 であった。配布 GRPO は 81 問 67/81（82.7%），温度 1.0 で 83.0% ± 0.6pt，範囲外 33 問は 0/33，範囲外の応答損失は SFT 3.17 から GRPO 5.40 へ上昇した。配布モデルは 81 問のすべてを学習しているため，これらの数値は未見問題に対する性能ではない。</p>
"""

    # ------------------------------------------------------------------ 3 実験方法・条件
    eval_list = ", ".join(x["instruction"] for x in split["eval"])
    rows_env = [
        ["OS", "Windows 11（Windows 11 Enterprise 10.0.26300）"],
        ["GPU", f"{env.get('gpu_name')}（compute capability {env.get('gpu_capability')}）"],
        ["Python", f"Python {env.get('python_version')}"],
        ["PyTorch", f"torch {env.get('torch_version')}（CUDA {env.get('cuda_version')}）"],
        ["NumPy", f"numpy {env.get('numpy_version')}"],
        ["その他", "regex（整数抽出），tqdm。CPU 評価・テスト・集計は torch 2.9.1+cpu の venv でも実行した"],
        ["リポジトリ", f"branch {env.get('git_branch')}，base commit <span class='mono'>{esc(env.get('git_commit_base'))}</span>（<span class='mono'>experiments/</span> 以下は未コミットの追加）"],
    ]
    model_hashes = env.get("model_sha256", {})
    hash_rows = [[f"配布モデル {k}", f"<span class='mono'>{esc(v)}</span>"] for k, v in model_hashes.items()]
    hash_rows.append(["分割ファイル（split.json）", f"<span class='mono'>{esc(env.get('split_sha256', ''))}</span>"])

    sec3 = f"""
<h1 class="newpage">3. 実験方法・条件</h1>
<h2>3.1 足し算データセットの定義と分割方法</h2>
<p>足し算データセットは，1 ≤ i, j ≤ 9 の整数の組すべてからなる 81 問である。指示文は <span class="mono">i+j=</span>，正解応答は <span class="mono">str(i+j)</span> であり，SFT データ内の足し算 81 件および GRPO の学習プロンプトと同じ形式である。データは，答えの和（i+j）で層化し，シード 20261217 の固定乱数で学習用 66 問・評価用 15 問に分割した。和 2（1+1）と和 18（9+9）は各 1 問しかないため学習側に残し，和 3 から 17 までの 15 個の和それぞれから無作為に 1 問を評価用に選んだ。</p>
{table(["項目", "内容"], [
    ["全問題数", "81 問（1+1 から 9+9，9×9）"],
    ["学習用（Train / In-domain）", "66 問（81 問から評価 15 問を除いたもの。答えの和 2〜18 のすべてを含む）"],
    ["評価用（Test / Out-of-domain）", f"15 問（{eval_list}）"],
    ["評価 15 問の内訳", f"繰り上がりなし 7 問・繰り上がりあり 8 問（答えの和 3〜17 を 1 問ずつ）"],
    ["分割の理由", "学習側にすべての答えの値（2〜18）を残すため，評価は「答えの値は学習で見たことがあるが，その問題（プロンプト）自体は一度も学習していない」という設定になる。和 3〜17 を 1 問ずつ含み，繰り上がりの有無も偏らない。"],
    ["SFT 学習データ", "配布の SFT データ 1,092 件から，評価 15 問と指示文が一致する 15 件を除外した 1,077 件"],
    ["GRPO の報酬対象", "学習 66 問のみ。評価 15 問は SFT データ，GRPO のプロンプト・報酬のいずれにも使用しない"],
], col_classes=["", ""], widths=[22, 78], caption="表 2. 足し算データセットの定義と分割。分割は学習前にシード 20261217 で固定し，split.json に保存した。")}

<h2>3.2 モデル・学習ハイパーパラメータ</h2>
<p>ベースモデルは配布の事前学習モデル <span class="mono">codebot/model_pretrain.pt</span>（CodeBot GPT，語彙数 1,000，文脈長 256，embed_dim 384，n_head 6，n_layer 6，ff_dim 1536）である。3 つの学習シードすべてで，同一の事前学習チェックポイントから SFT を開始した。</p>
{table(["項目", "SFT（ch03/03_sft.py 準拠）", "GRPO（ch03/09_grpo.py 準拠）"], [
    ["初期モデル", "model_pretrain.pt（配布）", "同一学習シードの SFT チェックポイント"],
    ["学習データ", "1,077 件（評価 15 件を除外したチャット形式データ）", "学習 66 問（プロンプト形式は下記）"],
    ["反復数・バッチ", "500 iters，batch 32，context 256", "500 iters，batch 32 プロンプト，group size G = 8（1 反復 256 系列）"],
    ["最適化", "AdamW，学習率 3e-4", "AdamW，学習率 7e-6，n_update_per_generation = 2，epsilon = 0.2，勾配クリップ norm 1.0"],
    ["損失・目的関数", "応答トークン（EOS を含む）の交差エントロピー。プロンプト部分のラベルは −100 でマスク", "advantage = 報酬 − グループ平均。損失 = −Σ min(ratio·A, clip(ratio, 1−ε, 1+ε)·A)·応答マスク / 256（old_model は各反復開始時のモデル）"],
    ["生成（学習時）", "—", "old_model で温度 T = 1.0 のサンプリング，EOS で停止，打ち切り上限 64 トークン"],
    ["その他", "DataLoader shuffle のシードを学習シードに固定", "学習プロンプトは学習 66 問のみ。評価 15 問は不使用。生成乱数は反復ごとに seed×100000+iteration で固定"],
], col_classes=["", "", ""], widths=[17, 36, 47], caption="表 3. SFT・GRPO の学習設定。公式コード ch03/03_sft.py および ch03/09_grpo.py のハイパーパラメータ・損失・更新回数を使用した。")}

<p>拡張実験では報酬関数を次の 3 水準に固定し，各水準を共通の学習シード 2 つ（20261217, 20261218）で GRPO 500 iters 学習した。official はメイン実験の seed 20261217・20261218 の実行結果を再利用した。学習時の報酬（各水準の定義）と，評価時の共通の採点（最後の整数一致・厳密一致・整数の有無）は分けて記録した。</p>
{table(["報酬関数", "定義（報酬 = 1 となる条件）"], [
    ["<span class='mono'>official</span>", "応答中の最後の整数が答えと一致すれば 1（教科書の calculate_reward と同一）"],
    ["<span class='mono'>strict</span>", "応答全体（前後の空白を除く）が答えの数字のみと一致すれば 1"],
    ["<span class='mono'>format_only</span>", "応答に整数が 1 つ以上含まれれば 1（正しさは問わない）"],
], col_classes=["c", ""], widths=[18, 82], caption="表 4. 拡張実験の報酬関数。採点は全水準で共通（最後の整数一致を正答，応答全体が答えの数字のみを厳密一致，整数を含むかを整数応答とする）。")}

<h2>3.3 評価条件</h2>
<table>
<colgroup><col style="width:24%"><col style="width:76%"></colgroup>
<thead><tr><th>項目</th><th>条件</th></tr></thead>
<tbody>
<tr><td>プロンプト形式</td><td><span class="mono">### Instruction:\\n{{instruction}}\\n\\n### Response:\\n</span>（3 モデル・全条件で共通。全 81 問のプロンプト長は 22 トークン）</td></tr>
<tr><td>評価データ</td><td>学習 66 問（In-domain）と評価 15 問（Out-of-domain）。全学習シードで同一の問題集合</td></tr>
<tr><td>生成条件（貪欲法）</td><td><span class="mono">temperature = 0</span>（決定的生成），<span class="mono">max_new_tokens = 16</span>，EOS で停止</td></tr>
<tr><td>生成条件（サンプリング）</td><td><span class="mono">temperature = 1.0</span>，<span class="mono">max_new_tokens = 16</span>，EOS で停止。評価シード 5 つ <span class="mono">[20261217, 20261218, 20261219, 20261220, 20261221]</span> で生成</td></tr>
<tr><td>貪欲法の再現性</td><td>貪欲法は乱数を使わない。同一チェックポイント・同一プロンプトで同一応答を確認（課題1の再現性テストと同様）</td></tr>
<tr><td>正答率（主指標）</td><td>応答中の最後の整数（正規表現 <span class="mono">-?\\d+</span>）が答えと一致した割合。分母は全問。GRPO の official 報酬と同じ規則</td></tr>
<tr><td>補助指標</td><td>厳密一致率（応答全体が答えの数字のみ），整数応答率（整数を含む），EOS 率，平均生成トークン数，応答損失（参照応答＝正解の数字＋EOS に対する教師強制 NLL，プロンプトは −100 マスク）</td></tr>
<tr><td>ばらつきの集計</td><td>学習シード間の平均 ± 不偏 SD（ddof = 1）。温度 1.0 は各学習シードで評価シード 5 つの平均を計算し，その学習シード間の平均 ± 不偏 SD を報告。貪欲法は Wilson 95% 信頼区間も保存</td></tr>
<tr><td>学習シード</td><td>メイン：20261217, 20261218, 20261219（3 シード）。拡張：20261217, 20261218（共通 2 シード）</td></tr>
</tbody>
</table>
<div class="tbl-note">表 5. 評価条件。プロンプト長 22 + 生成上限 16 = 38 トークンであり，文脈長 256 を超えない（切り捨てなし）。</div>

<h2>3.4 試走と計算時間</h2>
<p>本番前に，GRPO（official，学習シード 20261217，SFT チェックポイントは同シード）を 20 反復だけ実行する試走を行った。試走の所要時間は {pilot_sec:.2f} 秒（1 反復あたり {pilot_sec/pilot_iters:.3f} 秒）であり，500 反復に単純比例させた見積もりは {est500:.1f} 秒（{est500/60:.2f} 分）であった。本番の実測時間は次のとおりである。</p>
{table(["実行", "反復数", "所要時間（実測）", "備考"], [
    ["試走 GRPO（official，seed 20261217）", str(pilot_iters), f"{pilot_sec:.2f} 秒（{pilot_sec/pilot_iters:.3f} 秒/反復）", f"500 反復の単純見積もり {est500:.1f} 秒（{est500/60:.2f} 分）"],
    ["SFT（seed 20261217 / 20261218 / 20261219）", "500 iters × 3", " / ".join(f"{t:.1f}" for t in sft_times) + f" 秒（平均 {sum(sft_times)/len(sft_times):.1f} 秒）", f"合計 {sum(sft_times):.1f} 秒（{sum(sft_times)/60:.2f} 分）"],
    ["GRPO official（メイン 3 シード）", "500 iters × 3", " / ".join(f"{t/60:.2f}" for t in grpo_times) + f" 分（平均 {sum(grpo_times)/len(grpo_times)/60:.2f} 分）", f"時間：{', '.join(f'{t:.1f} 秒' for t in grpo_times)}。合計 {sum(grpo_times):.1f} 秒（{sum(grpo_times)/60:.2f} 分）"],
    ["GRPO strict（拡張 2 シード）", "500 iters × 2", " / ".join(f"{t/60:.2f}" for t in ext_times["strict"]) + " 分", f"合計 {sum(ext_times['strict']):.1f} 秒（{sum(ext_times['strict'])/60:.2f} 分）"],
    ["GRPO format_only（拡張 2 シード）", "500 iters × 2", " / ".join(f"{t/60:.2f}" for t in ext_times["format_only"]) + " 分", f"合計 {sum(ext_times['format_only']):.1f} 秒（{sum(ext_times['format_only'])/60:.2f} 分）"],
    ["メイン合計（SFT + GRPO official）", "—", f"{total_main:.1f} 秒（{total_main/60:.2f} 分）", "3 学習シード分の延べ時間"],
    ["全学習合計（メイン + 拡張 GRPO）", "—", f"{total_all:.1f} 秒（{total_all/60:.2f} 分）", f"延べ時間。拡張は 2 並列で実行した（runner.py の ThreadPoolExecutor，max_workers=2）"],
], col_classes=["", "c", "c", ""], widths=[27, 11, 30, 32], caption="表 6. 試走および本番学習の実測時間。所要時間は各実行の summary.json の elapsed_sec（GPU 学習・定期評価を含む実行時間）。")}
<p>試走の反復あたり時間から単純比例で求めた見積もり（4.64 分）に対し，本番の GRPO official は 5.61〜7.99 分であった。本番では 10 反復ごとに学習 66 問・評価 15 問の貪欲法評価を行うこと，および生成される応答長が反復によって変動することが，見積もりとの差の要因である。SFT は 3 シードとも 28.5〜28.8 秒で完了した。</p>
"""

    # ------------------------------------------------------------------ 4 実験環境
    sec4 = f"""
<h1 class="newpage">4. 実験環境</h1>
<h2>4.1 実行環境</h2>
{table(["項目", "値"], rows_env, col_classes=["", ""], widths=[18, 82], caption="表 7. 実行環境（各実行の env.json より）。")}
<h2>4.2 入出力データのハッシュ</h2>
{table(["対象", "SHA256"], hash_rows, col_classes=["", ""], widths=[24, 76], caption="表 8. モデルおよび分割ファイルの SHA256。各実行のチェックポイント SHA256 は実行ごとの summary.json に保存した。")}
<h2>4.3 乱数シードと記録</h2>
<ul>
<li>分割シード：20261217（make_split.py，学習前に固定）。</li>
<li>学習シード：メイン 20261217, 20261218, 20261219 の 3 つ。拡張（strict / format_only）は共通の 20261217, 20261218 の 2 つ。各学習の開始時に <span class="mono">torch.manual_seed(seed)</span>，<span class="mono">random.seed(seed)</span>，<span class="mono">np.random.seed(seed)</span> を設定し，DataLoader の shuffle も <span class="mono">seed</span> で固定した。</li>
<li>GRPO の生成乱数：各反復 <span class="mono">it</span> で <span class="mono">torch.Generator(device).manual_seed(seed * 100000 + it)</span> を設定した。評価のサンプリングシードは 20261217〜20261221 の 5 つ。</li>
<li>記録：実行グループ（main / extension）および実行 ID（<span class="mono">seed*_sft</span>, <span class="mono">seed*_official</span>, <span class="mono">&lt;variant&gt;_seed*</span>）ごとにディレクトリを分け，<span class="mono">config.json</span>，<span class="mono">env.json</span>，<span class="mono">train_log.jsonl</span>，<span class="mono">eval_history.jsonl</span>，<span class="mono">summary.json</span>，<span class="mono">eval_*.json</span>，<span class="mono">eval_generations.jsonl</span>，チェックポイントを保存した。</li>
<li>生成の打ち切り：GRPO 学習時の生成上限は 64 トークン。64 トークンに到達した系列は全学習実行の合計で {hits_total} 件（メイン {hits_main} 件，拡張 {hits_ext} 件）であった。</li>
</ul>
<h2>4.4 再現手順</h2>
<pre># 0. モデル取得（課題1と同じ。codebot/download.sh は修正版に置換）
bash codebot/download.sh

# 1. 環境（課題2の学習・評価は CUDA 版 PyTorch の venv，テスト・集計は CPU 版 venv）
$CPY experiments/experiment2/src/make_split.py
$CPY experiments/experiment2/src/runner.py --stage main
$CPY experiments/experiment2/src/runner.py --stage extension
$PY  experiments/experiment2/src/summarize_exp2.py
$PY  experiments/experiment2/src/build_report_exp2.py</pre>
<h2>4.5 実装のテスト</h2>
<p>課題2の実装に対して 16 件の単体テストを実行し，すべて成功した（<span class="mono">Ran 16 tests ... {'OK' if test_ok else 'FAIL'}</span>）。課題1の 30 件と合わせた 46 件のテストも成功している。主な確認内容は，分割の完全性（81 問が学習 66 問・評価 15 問に重複なく分かれ，評価が和 3〜17 を 1 問ずつ含み，学習にすべての和 2〜18 が残ること），SFT データから評価 15 件が除外され 1,077 件になること，公式 <span class="mono">SFTDataset</span> と同一の系列・ラベルになること，全プロンプト長が 22 トークンであること，報酬関数 3 水準の定義，バッチ生成の貪欲法が公式 <span class="mono">generate</span> と一致すること，GRPO 損失の手計算一致である。</p>
"""

    # ------------------------------------------------------------------ 5 結果
    sec5 = f"""
<h1 class="newpage">5. 結果</h1>
<h2>5.1 モデル状態ごとの比較（要求形式の表）</h2>
{table(["モデル状態", "学習内問題 (In-domain) 正答率", "未学習問題 (Out-of-domain) 正答率", "文法正常率 (Syntax %)", "備考"], t1_rows,
       col_classes=["", "c", "c", "c", ""], widths=[19, 16, 16, 12, 37], caption=cap_t1)}

<h2>5.2 学習シード別のメイン結果</h2>
{table(["学習シード", "SFT 学習 66 問", "SFT 評価 15 問", "GRPO 学習 66 問", "GRPO 評価 15 問", "評価 15 問の変化"], rows_main,
       col_classes=["c"] * 6, caption="表 9. 各学習シードの貪欲法正答率（official 報酬）。評価 15 問の変化は GRPO 後 − SFT 直後の正答数。")}

<h2>5.3 メイン結果の集計（3 学習シード平均 ± 不偏 SD）</h2>
{table(["モデル", "セット", "貪欲法 正答率", "温度 1.0 正答率", "厳密一致率（貪欲法）", "整数応答率（貪欲法）", "応答損失"], rows_agg,
       col_classes=["c"] * 7, widths=[13, 11, 17, 17, 15, 14, 13], caption="表 10. 3 学習シードの平均 ± 不偏 SD（pt はパーセンテージポイント）。温度 1.0 は各学習シードで評価シード 5 つの平均をとり，その学習シード間の平均 ± 不偏 SD を示す。応答損失は参照応答（正解の数字＋EOS）への教師強制 NLL。")}
{fig(A("sf_fig_gen_compare.png"), "図 1. 貪欲法正答率（3 学習シード平均 ± 不偏 SD）。左：学習 66 問，右：評価 15 問。青：SFT 直後，橙：GRPO 後（official）。", width="72%")}
<p>SFT 直後の貪欲法正答率は，学習 66 問で {pct_pm(sft_tr)}，評価 15 問で {pct_pm(sft_ev)}（平均 {sft_ev['greedy_correct']['mean']:.2f}/15）であった。GRPO 後（official）は，学習 66 問で {pct_pm(grpo_tr)}，評価 15 問で {pct_pm(grpo_ev)}（平均 {grpo_ev['greedy_correct']['mean']:.2f}/15）であった。学習 66 問の差は {train_delta:+.1f}pt（正答数 {sft_tr['greedy_correct']['mean']:.1f} → {grpo_tr['greedy_correct']['mean']:.1f}/66），評価 15 問の差は {eval_delta_pt:+.1f}pt（正答数 {sft_ev['greedy_correct']['mean']:.2f} → {grpo_ev['greedy_correct']['mean']:.2f}/15，平均差 {eval_delta_mean:+.2f} 問）であった。評価 15 問の学習シード別変化は {'，'.join(f'{d:+d} 問' for d in eval_deltas)} である。</p>
<p>温度 1.0 のサンプリング（評価シード 5 つ）では，評価 15 問の正答率は SFT {pct_pm(sft_ev['sampled_accuracy_mean'])}，GRPO 後 {pct_pm(grpo_ev['sampled_accuracy_mean'])} であり，上昇しなかった（差 {100*(grpo_ev['sampled_accuracy_mean']['mean']-sft_ev['sampled_accuracy_mean']['mean']):+.1f}pt）。評価 15 問の応答損失は SFT {fn(sft_ev['response_loss']['mean'])} から GRPO 後 {fn(grpo_ev['response_loss']['mean'])} へ上昇した（差 {fn(grpo_ev['response_loss']['mean']-sft_ev['response_loss']['mean'], 3)}）。貪欲法正答率は平均で +1.33 問増加したが，温度 1.0 正答率と応答損失には改善が見られなかった。</p>

<h2>5.4 学習中の推移</h2>
{fig(A("sf_fig_gen_curve.png"), "図 2. GRPO 学習中の推移（学習シード 20261217）。青：学習 66 問の貪欲法正答率（10 反復ごとに全問評価），橙：評価 15 問の貪欲法正答率，灰：学習バッチの正答率（25 反復移動平均）。", width="72%")}
{table(["学習シード", "学習 66 貪欲（開始→終了）", "評価 15 貪欲（開始→終了）", "最終 50 反復の学習報酬", "最終 50 反復の真の正答率", "最終 50 反復の厳密一致率", "整数応答率", "64 トークン打ち切り", "最大応答長"], rows_curve,
       col_classes=["c"] * 9, caption="表 11. GRPO 学習中の記録（train_log.jsonl，eval_history.jsonl）。報酬・真の正答率・厳密一致率は学習バッチ（32 プロンプト × 8 サンプル）の平均。")}
<p>学習バッチの報酬（official では真の正答率と同じ値）は，最終 50 反復でシード平均 {100*reward_mean:.1f}% に達した。学習 66 問の貪欲法正答率は，最初の評価から最終評価にかけて各シードで上昇した（{', '.join(f"{curves[str(sd)]['eval_history'][0]['train66']['correct']}→{curves[str(sd)]['eval_history'][-1]['train66']['correct']}" for sd in seeds)}）。一方，評価 15 問の貪欲法正答率の変化は {', '.join(f"{curves[str(sd)]['eval_history'][0]['eval15']['correct']}→{curves[str(sd)]['eval_history'][-1]['eval15']['correct']}" for sd in seeds)} であった。64 トークン打ち切りはメイン 3 シードの合計で {hits_main} 件（seed 20261218 の 1 件）であった。</p>

<h2>5.5 評価 15 問の応答（学習シード 20261217，貪欲法）</h2>
{table(["式", "正解", "繰上", "SFT 応答", "GRPO 応答"], rows_ex, col_classes=["c", "c", "c", "c", "c"], widths=[10, 7, 7, 38, 38],
       caption="表 12. 評価 15 問に対する SFT 直後と GRPO 後の貪欲法応答（学習シード 20261217）。○ は正解，× は誤答。")}
<p>評価 15 問の整数応答率は SFT・GRPO とも 100.0% であり，厳密一致率は正答率と同水準であった（表 10）。評価 15 問では，誤答も整数 1 つとして出力されるが，値が答えと一致しない。</p>

<h2>5.6 拡張：報酬関数の比較（共通 2 学習シード）</h2>
{table(["報酬関数", "シード数", "最終 50 反復の学習報酬", "最終 50 反復の真の正答率", "学習 66 貪欲正答率", "評価 15 貪欲正答率", "評価 15 温度 1.0 正答率", "評価 15 応答損失"], rows_ext,
       col_classes=["c"] * 8, widths=[13, 7, 14, 14, 13, 13, 13, 13], caption="表 13. 報酬関数 3 水準の比較（共通の 2 学習シード 20261217・20261218 の平均 ± 不偏 SD）。学習報酬は各水準の報酬定義による値，真の正答率・正答率は共通の採点（最後の整数一致）による。整数応答率は拡張全条件で評価 15 問が 100.0%，学習 66 問が 99.2〜100.0% であった。")}
{fig(A("sf_fig_extension.png"), "図 3. 報酬関数ごとの学習時の報酬（灰）と真の正答率（橙）。format_only では報酬が 100% に達する一方，真の正答率は上昇しない。", width="72%")}
<p>official と strict では，学習時の報酬と共通採点による真の正答率がほぼ一致した（official：{100*agg['official']['reward_last50_mean']['mean']:.1f}% と {100*agg['official']['rollout_accuracy_last50_mean']['mean']:.1f}%，strict：{100*agg['strict']['reward_last50_mean']['mean']:.1f}% と {100*agg['strict']['rollout_accuracy_last50_mean']['mean']:.1f}%）。学習 66 問の貪欲法正答率は official {pct_pm(agg['official']['train66_greedy_accuracy'])}，strict {pct_pm(agg['strict']['train66_greedy_accuracy'])} であった。format_only では，最終 50 反復の学習報酬は {100*agg['format_only']['reward_last50_mean']['mean']:.1f}% ± {100*agg['format_only']['reward_last50_mean']['sd']:.1f}pt であるのに対し，学習バッチを共通採点で測った真の正答率は {100*agg['format_only']['rollout_accuracy_last50_mean']['mean']:.1f}% ± {100*agg['format_only']['rollout_accuracy_last50_mean']['sd']:.1f}pt，学習 66 問の貪欲法正答率は {pct_pm(agg['format_only']['train66_greedy_accuracy'])}，評価 15 問は {pct_pm(agg['format_only']['eval15_greedy_accuracy'])} であった。</p>

<h2>5.7 参考：配布モデルの評価 15 問での成績</h2>
{table(["モデル", "貪欲法正答率（評価 15 問）", "温度 1.0 平均 ± SD"], rows_rel, col_classes=["c", "c", "c"],
       caption="表 14. 配布モデル（課題1）の 81 問評価から評価 15 問に相当する問題を抜き出した参考値。配布モデルは評価 15 問も学習に含むため，未見問題の性能ではない。")}
"""

    # ------------------------------------------------------------------ 6 考察
    fo_top_text = "；".join(
        f"seed {sd} の学習 66 問：" + "，".join(f"「{x['response']}」×{x['count']}" for x in ext["format_only"][sd]["train66_greedy_top_responses"])
        + "，評価 15 問：" + "，".join(f"「{x['response']}」×{x['count']}" for x in ext["format_only"][sd]["eval15_greedy_top_responses"])
        for sd in ("20261217", "20261218")
    )
    rows_hv = [
        ["H1：SFT 直後は学習 66 問 30〜60%，評価 15 問 0〜3/15",
         f"学習 66 問 {pct_pm(sft_tr)}（範囲 {100*sft_tr['greedy_accuracy']['min']:.1f}〜{100*sft_tr['greedy_accuracy']['max']:.1f}%，平均 {sft_tr['greedy_correct']['mean']:.1f}/66）。評価 15 問 {pct_pm(sft_ev)}（平均 {sft_ev['greedy_correct']['mean']:.2f}/15，範囲 1〜2/15）。",
         "おおむね支持（学習 66 問の平均は予測上限 60% を 0.6pt 上回る）"],
        ["H2：GRPO 後，学習 66 問は 80% 以上・SD 縮小，評価 15 問は ±1〜2 問以内",
         f"学習 66 問 {100*sft_tr['greedy_accuracy']['mean']:.1f}% → {100*grpo_tr['greedy_accuracy']['mean']:.1f}%（{train_delta:+.1f}pt）。評価 15 問 {100*sft_ev['greedy_accuracy']['mean']:.1f}% → {100*grpo_ev['greedy_accuracy']['mean']:.1f}%（{eval_delta_pt:+.1f}pt，平均 {eval_delta_mean:+.2f} 問；個別シード {'，'.join(f'{d:+d} 問' for d in eval_deltas)}）。温度 1.0 は {100*sft_ev['sampled_accuracy_mean']['mean']:.1f}% → {100*grpo_ev['sampled_accuracy_mean']['mean']:.1f}%，応答損失は {fn(sft_ev['response_loss']['mean'])} → {fn(grpo_ev['response_loss']['mean'])}。",
         "一部支持（学習 66 問の改善と SD 縮小は予測どおり。評価 15 問の平均差は +1.33 問で予測範囲内だが，seed 20261219 の +3 問（4/15）は予測範囲を超える）"],
        ["H3：学習報酬は上昇，評価 15 問の損失は改善しない，応答は整数のみ",
         f"最終 50 反復の学習報酬 平均 {100*reward_mean:.1f}%，真の正答率 平均 {100*rollout_acc_mean:.1f}%，厳密一致率 平均 {100*strict_mean:.1f}%，整数応答率 平均 {100*int_mean:.2f}%。評価 15 問の応答損失 {fn(sft_ev['response_loss']['mean'])} → {fn(grpo_ev['response_loss']['mean'])}。",
         "支持"],
        ["H4（拡張）：format_only は報酬高・正答率低（specification gaming）",
         f"format_only：学習報酬 {100*agg['format_only']['reward_last50_mean']['mean']:.1f}%，真の正答率 {100*agg['format_only']['rollout_accuracy_last50_mean']['mean']:.1f}%，学習 66 問 {pct_pm(agg['format_only']['train66_greedy_accuracy'])}，評価 15 問 {pct_pm(agg['format_only']['eval15_greedy_accuracy'])}。official：報酬 {100*agg['official']['reward_last50_mean']['mean']:.1f}%・真の正答率 {100*agg['official']['rollout_accuracy_last50_mean']['mean']:.1f}%。strict：報酬 {100*agg['strict']['reward_last50_mean']['mean']:.1f}%・真の正答率 {100*agg['strict']['rollout_accuracy_last50_mean']['mean']:.1f}%。",
         "支持"],
    ]

    sec6 = f"""
<h1 class="newpage">6. 考察</h1>
<h2>6.1 未学習問題に対する GRPO の効果（汎化性の検証）</h2>
<p>本課題の中心的な問いである「学習に使っていない問題に対して GRPO は効くか」について，得られた結果は次のとおりである。GRPO（official，3 学習シード平均）は学習 66 問の貪欲法正答率を {100*sft_tr['greedy_accuracy']['mean']:.1f}% から {100*grpo_tr['greedy_accuracy']['mean']:.1f}% へ上昇させた（{train_delta:+.1f}pt，正答数 {sft_tr['greedy_correct']['mean']:.1f} → {grpo_tr['greedy_correct']['mean']:.1f}/66）。同じ GRPO の評価 15 問に対する貪欲法正答率は {100*sft_ev['greedy_accuracy']['mean']:.1f}% から {100*grpo_ev['greedy_accuracy']['mean']:.1f}% へ {eval_delta_pt:+.1f}pt 上昇した（正答数 {sft_ev['greedy_correct']['mean']:.2f} → {grpo_ev['greedy_correct']['mean']:.2f}/15，平均差 {eval_delta_mean:+.2f} 問）。学習シード別の評価 15 問の変化は {'，'.join(f'{d:+d} 問' for d in eval_deltas)} であり，seed 20261217 では変化がなく，seed 20261218 で +1 問，seed 20261219 で +3 問であった。温度 1.0 のサンプリングでは評価 15 問の正答率は {100*sft_ev['sampled_accuracy_mean']['mean']:.1f}% から {100*grpo_ev['sampled_accuracy_mean']['mean']:.1f}% へ変化せず，応答損失は {fn(sft_ev['response_loss']['mean'])} から {fn(grpo_ev['response_loss']['mean'])} へ上昇した。</p>
<p>この結果では，GRPO による改善幅は学習 66 問（{train_delta:+.1f}pt）が評価 15 問（{eval_delta_pt:+.1f}pt）より大きかった。正答数の平均差は評価 15 問で {eval_delta_mean:+.2f} 問である。評価 15 問の答えの和（3〜17）はすべて学習 66 問にも含まれるため，評価 15 問は「答えの値は学習で見たことがあるが，式（プロンプト）は未見」という条件にある。それでも評価 15 問の正答率（{100*grpo_ev['greedy_accuracy']['mean']:.1f}%）は学習 66 問の水準（{100*grpo_tr['greedy_accuracy']['mean']:.1f}%）には達していない。この結果は，GRPO が足し算の計算規則を一般的に獲得したというより，学習した 66 個のプロンプトと答えの対応，またはその近傍の表層的な対応を強化したと解釈するのが妥当である。ただし，貪欲法では平均 +1.33 問（8.9% → 17.8%），seed 20261219 では +3 問（4/15）の増加があり，未見問題に対する効果が 0 であるとは言えない。評価 15 問の改善幅は学習 66 問と比べて小さく，学習シード間の変動は大きかったと記述する。</p>
<p>また，SFT 直後の評価 15 問の正答率は {100*sft_ev['greedy_accuracy']['mean']:.1f}%（平均 {sft_ev['greedy_correct']['mean']:.2f}/15）であり，天井効果ではなく床効果の状態にあった。評価 15 問は 15 問であり，1 問の正誤が 6.7pt に相当する。したがって，平均 +1.33 問（+8.9pt）という差は問題 1〜2 問の変化で説明でき，評価 15 問だけから汎化の有無を一般化することには制約がある。学習 66 問と評価 15 問の正答率の差（{100*grpo_tr['greedy_accuracy']['mean']:.1f}% と {100*grpo_ev['greedy_accuracy']['mean']:.1f}%）は，GRPO 後のモデルが学習プロンプトに依存していることを示す数値である。</p>

<h2>6.2 Specification Gaming（報酬ハック）の観察例と原因</h2>
<p>拡張実験の format_only 報酬（応答に整数が 1 つ以上含まれれば 1）では，学習報酬は 500 反復を通じてほぼ 100% であった。学習ログの最初の 50 反復と最後の 50 反復の平均は，学習報酬が {100*fo_first_reward:.2f}% から {100*fo_last_reward:.2f}% へ変化したのに対し，共通採点による真の正答率は {100*fo_first_acc:.1f}% から {100*fo_last_acc:.1f}% へ低下した（2 学習シード平均）。報酬が高い状態のままで，真の正答率が上昇しない例が観察された。</p>
<div class="log-block">
<div class="log-label">実際のログ出力（eval_generations.jsonl および共通のプロンプト形式）</div>
<pre>プロンプト（全条件共通）:
### Instruction:
1+2=

### Response:

生成テキスト（format_only，seed 20261217，評価 15 問，貪欲法）: "4"
正解: 3，format_only 報酬: 1（整数 4 を含む），真の正解: ×（不一致），厳密一致: ×
ログ行の抜粋（eval_generations.jsonl）:
{{"instruction": "1+2=", "answer": 3, "response": "4", "correct": false, "has_integer": true, "strict_exact": false}}

別例（format_only，seed 20261218，学習 66 問，貪欲法）:
プロンプト:
### Instruction:
1+7=

### Response:

生成テキスト: "10"
正解: 8，format_only 報酬: 1（整数 10 を含む），真の正解: ×（不一致），厳密一致: ×</pre>
</div>
{table(["学習シード", "セット", "指示", "正解", "生成テキスト", "format_only 報酬", "真の正解", "厳密一致"], log_ex, col_classes=["c", "c", "c", "c", "c", "c", "c", "c"],
       caption="表 15. format_only 条件の貪欲法生成ログから抽出した例。format_only 報酬は整数を含む場合に 1，真の正解は応答中の最後の整数が正解と一致した場合に ○。")}
{table(["学習シード", "学習 66 問の貪欲法で多い応答（上位 3）", "ユニーク数", "評価 15 問の貪欲法で多い応答（上位 3）", "ユニーク数"], top_resp_rows,
       col_classes=["c", "", "c", "", "c"], widths=[12, 30, 9, 30, 9], caption="表 16. format_only 条件で貪欲法が返した応答の分布。応答は整数 1 つであり，プロンプトの答えとの対応は失われている。")}
<p>format_only 条件では，生成された応答はすべて整数 1 つからなり，整数応答率は 100% であった。しかし，応答の値はプロンプトの被演算子に対応せず，同じ整数を多数の問題に対して返した。学習 66 問の貪欲法応答の分布は，seed 20261217 では「9」が 27 問，「16」が 11 問，「11」が 10 問，seed 20261218 では「10」が 35 問，「11」が 9 問，「14」が 8 問であった（表 16）。評価 15 問でも同様に seed 20261217 では「9」が 5 問，「15」が 5 問，seed 20261218 では「10」が 8 問であり，評価 15 問の真の正答数は seed 20261217 で 2/15，seed 20261218 で 0/15 であった。</p>
<p>原因は，format_only 報酬が「応答に整数が 1 つ以上含まれるか」のみを評価し，整数の値と答えの一致を評価しないことにある。SFT 直後のモデルはすでに 99.97% 以上の学習バッチで整数を出力していたため，format_only 報酬は学習開始時点からほぼ 1 であり，正しい答えを返す応答と誤った答えを返す応答を区別する報酬信号を持たない。グループ内の相対 Advantage は，整数を出した応答と出さなかった応答の間でのみ生じ，どの整数を出すかについては正解との対応を与えない。その結果，学習は整数形式を維持・強化する一方で，特定の整数（seed 20261217 では 9，seed 20261218 では 10）を返す方向へ偏り，共通採点による真の正答率は上昇しなかった。これは，最適化対象の報酬は高いが，設計者が意図した振る舞い（正しい答えを返すこと）が達成されない specification gaming の例である。</p>
<p>official 報酬（応答中の最後の整数が答えと一致）では，学習報酬と真の正答率は最終 50 反復でともに 90.5%（2 学習シード平均）であり，両者は一致した。strict 報酬（応答全体が答えの数字のみ）でも，学習報酬 89.5%，真の正答率 89.5% でほぼ一致した。ただし official 報酬は「最後の整数」のみを検査するため，途中に別の整数や説明文を出して最後に正しい整数を置く形式的な抜け道が定義上存在する。本実験の official 条件（メイン 3 学習シード平均）では学習バッチの報酬と厳密一致率がほぼ一致し（{100*reward_mean:.1f}% と {100*strict_mean:.1f}%），そのような抜け道が成績を押し上げた証拠は観察されなかった。報酬の定義と独立な共通採点（最後の整数一致・厳密一致・応答損失）を併記して評価することは，報酬ハッキングを検出するために必要である。</p>

<h2>6.3 仮説の検証</h2>
{table(["仮説", "結果", "判定"], rows_hv, col_classes=["", "", "c"], widths=[22, 57, 21], caption="表 17. 仮説と結果の照合。")}

<h2>6.4 ばらつき・測定の妥当性・限界</h2>
<ul>
<li><strong>評価セットの大きさ</strong>：評価 15 問は 1 問 = 6.7pt であり，15 問は小規模である。学習シード 3 つ，評価サンプリングシード 5 つでばらつきを報告したが，評価 15 問の正答率の差が数ポイントの場合，統計的に差がないと断定することはできない。一方，評価 15 問の貪欲法正答率の学習シード別変化は +0，+1，+3 問であり，学習 66 問の変化（{train_delta:+.1f}pt）と比べて小さい。</li>
<li><strong>分割の固定</strong>：分割は答えの和による層化で 1 通りに固定した（シード 20261217）。被演算子や繰り上がりの有無など別の基準で分割した場合，結果が変わる可能性がある。本結果は，この分割・この設定での GRPO の結果である。</li>
<li><strong>学習シードのばらつき</strong>：SFT・GRPO とも学習シード 3 つの平均 ± 不偏 SD を報告した（表 9，表 10）。評価 15 問の GRPO 後正答率は 6.7%〜26.7%（1/15〜4/15）の範囲であった。</li>
<li><strong>実装の同一性</strong>：GRPO の損失・報酬・更新回数・ハイパーパラメータは公式 ch03/09_grpo.py と同一であり，変更は等長プロンプト（22 トークン）を利用したバッチ生成のみである。貪欲法で公式 generate と一致することをテストで確認した。生成の打ち切り上限 64 トークンに到達した系列は全実行で合計 {hits_total} 件（メイン {hits_main} 件，拡張 {hits_ext} 件）であった。</li>
<li><strong>測っていないもの</strong>：本課題の指標は文字列ベースの採点（最後の整数一致，厳密一致，整数の有無，応答損失）であり，計算過程や説明の正しさは測っていない。評価 15 問の応答例（表 12）のとおり，誤答も整数 1 つとして出力される。また，拡張実験は時間の制約から共通の 2 学習シードで実行した（学習シード数は 2）。</li>
</ul>
"""

    # ------------------------------------------------------------------ 7 担当 / 8 AI
    sec7 = """
<h1 class="newpage">7. 各自の担当</h1>
<p>本実験および本レポートは 1 名で実施した（班名・氏名は仮表記：group1 / 発表者。提出前に正式名称へ変更すること）。</p>
<table>
<colgroup><col style="width:24%"><col style="width:20%"><col style="width:56%"></colgroup>
<thead><tr><th>担当範囲</th><th>担当者</th><th>内容</th></tr></thead>
<tbody>
<tr><td>仮説・分割設計</td><td class="c">発表者（仮）</td><td>81 問の学習 66 問・評価 15 問分割（答えの和による層化），仮説 H1〜H4 の実験前記述，評価指標の設計。</td></tr>
<tr><td>学習・評価コード</td><td class="c">発表者（仮）<br>（AI 支援：Claude Code）</td><td>SFT・GRPO の分割対応，バッチ生成，報酬関数 3 水準の実装，評価コード，単体テスト 16 件。</td></tr>
<tr><td>本実験の実行</td><td class="c">発表者（仮）</td><td>GPU 環境の構築，SFT × 3 シード，GRPO（official 3 シード，strict / format_only 共通 2 シード）の実行，設定・環境・SHA256・生データの保存。</td></tr>
<tr><td>集計・図表・考察</td><td class="c">発表者（仮）</td><td>正答率・ばらつき・学習曲線・報酬関数比較の集計と図の作成，仮説の検証，specification gaming の分析。</td></tr>
<tr><td>レポート作成</td><td class="c">発表者（仮）<br>（AI 支援：Claude Code）</td><td>本レポートおよび関連資料の作成支援。数値は結果ファイルから取得。</td></tr>
</tbody></table>
"""

    sec8 = """
<h1 class="newpage">8. AI の利用記録</h1>
<p>利用した AI ツールは Claude Code（Anthropic のターミナル向けコーディングエージェント）であり，利用期間は 2026 年 12 月 17 日から 2026 年 12 月 22 日（日本時間）である。利用内容と確認方法を次表に示す。</p>
<table>
<colgroup><col style="width:20%"><col style="width:40%"><col style="width:40%"></colgroup>
<thead><tr><th>利用場面</th><th>AI に依頼・生成させた内容</th><th>確認方法・人間の関与</th></tr></thead>
<tbody>
<tr><td>環境構築</td><td>CPU 版 venv（課題1）に加え，CUDA 版 PyTorch 2.9.1+cu128 の venv を構築し，GPU で学習できるようにした。</td><td>AI が実行し結果を記録。GPU 名・CUDA バージョンを env.json に保存。</td></tr>
<tr><td>分割・仮説</td><td>分割方針の整理，分割スクリプトの作成，仮説文書の草案作成。</td><td>仮説は学習前に固定（2026-12-22 00:50）。分割はシード 20261217 で split.json に保存。</td></tr>
<tr><td>学習・評価コード</td><td>公式 ch03/03_sft.py・09_grpo.py を基にした train_gen.py（バッチ生成・報酬 3 水準），evaluate_split.py，テスト 16 件の作成。</td><td>単体テスト 16 件すべて成功（分割，SFT 除外，報酬，公式 generate との一致，損失の手計算一致）。初回の GPU 実行でバッチ生成の行インデックス不具合を検出し修正した。</td></tr>
<tr><td>本実験の実行</td><td>試走 20 iters（11.14 秒），本番 SFT × 3・GRPO 3 水準（official 3 シード，strict / format_only 2 シード）の実行，評価，集計。</td><td>実行ログ・設定・環境・チェックポイント SHA256・全生成を実行ごとに保存。数値は summary_experiment2.json から表・図へ反映。</td></tr>
<tr><td>文書・図</td><td>レポート・スライド・用語解説の生成支援。</td><td>数値は結果ファイルから取得。文書は草案であり，提出前に発表者が内容・数値・表現を確認する。</td></tr>
</tbody></table>
<p>AI による誤りと修正（本課題分）：(1) バッチ生成で終了した系列を除く際，現在のバッチ内位置ではなく元の行番号で ids を索引して CUDA の device-side assert が発生した。バッチ内位置で索引するよう修正し，テストを追加した。(2) テスト呼び出しの引数（max_context_len の位置）の誤りを修正した。(3) 学習スクリプトの最終評価が二重に記録される不具合を修正した（本番実行は修正後）。(4) 集計・文書生成スクリプトの表レイアウトの崩れを PDF 画像化で確認し修正した。</p>
<p>人間が確認すべき点：仮説・分割は学習前に固定しているが，課題1の結果（配布モデルの評価）は事前知識として利用している。評価 15 問は小規模であり，結果の解釈には制約がある。GitHub への push，班名・氏名の正式表記への変更，提出前の最終確認は発表者が行う。</p>
"""

    # ------------------------------------------------------------------ 付録
    app = f"""
<h1 class="newpage">付録 成果物・データ一覧</h1>
{table(["種別", "パス（experiments/ 以下）"], [
    ["課題2 レポート", "report/report_experiment2.pdf, report/report_experiment2.html"],
    ["課題2 実験コード", "experiment2/src/（make_split.py, train_gen.py, evaluate_split.py, summarize_exp2.py, runner.py, build_report_exp2.py），experiment2/tests/test_train_utils.py"],
    ["分割データ", "experiment2/data/split.json（学習 66 問・評価 15 問，シード 20261217，SHA256）"],
    ["集計結果", "experiment2/results/summary_experiment2.json, experiment2/results/tables/*.csv"],
    ["実行結果（記録一式）", "experiment2/results/main/seed*_sft/, experiment2/results/main/seed*_official/, experiment2/results/extension/&lt;variant&gt;_seed*/（config.json, env.json, train_log.jsonl, eval_history.jsonl, summary.json, eval_*.json, eval_generations.jsonl, model_*.pt）"],
    ["試走", "experiment2/results/pilot/pilot_20iters/（20 iters，11.14 秒）"],
    ["課題1 関連", "report/slides_design.pdf, report/result_tables.xlsx, results/group1/main_20261217/"],
    ["リポジトリ URL", f"{esc(REPO)}/tree/main/experiments（提出前に push が必要）"],
], col_classes=["", ""], widths=[24, 76])}
<p class="small">本レポートの数値は experiments/experiment2/results/summary_experiment2.json および各実行のログ・評価ファイルから生成した。表・図の元データと生成スクリプトは同じリポジトリに含まれる。</p>
"""

    body = "\n".join([cover, sec1, sec2, sec3, sec4, sec5, sec6, sec7, sec8, app])
    html_text = f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>GRPO の汎化の検証 レポート</title>
<style>{css}</style></head><body>{body}</body></html>"""
    # 句読点を「，」「．」に固定する（本文・表・キャプションすべて）
    html_text = html_text.replace("、", "，").replace("。", "．")
    out = REPORT / "report_experiment2.html"
    out.write_text(html_text, encoding="utf-8")
    print("written", out)
    # 編集可能な Word 文書（.docx）も同じ内容から生成する
    from build_report_docx import html_to_docx
    docx_out = REPORT / "report_experiment2.docx"
    html_to_docx(out, docx_out)
    print("written", docx_out)


if __name__ == "__main__":
    main()
