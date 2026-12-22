"""評価結果 (metrics.json) を表（Markdown / CSV）に整形する。

実行: python experiments/src/summarize_results.py --run-dir experiments/results/group1/main_20261217
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODELS = ["pretrain", "sft", "grpo"]
SET_LABELS = {
    "sft_all": "SFT 全件 (1,092)",
    "addition_in81": "足し算 81 問 (学習内)",
    "addition_ood": "足し算 33 問 (学習外)",
    "code_in_output14": "コード output 14 件 (学習内)",
    "code_in_sampled60": "コード課題 60 件 (学習内)",
    "code_template_ood": "コード output 6 件 (学習外・語のみ未知)",
    "code_ood": "コード課題 12 件 (学習外・関数名未知)",
}
CAT_LABELS = {
    "in_range_1to9": "1..9 (学習内)",
    "zero": "0 を含む",
    "with_10": "10 を含む",
    "two_digit": "2 桁どうし/混合",
}
CODE_SET_LABELS = {
    "code_in_output14": "output テンプレート 14 件 (学習内)",
    "code_in_sampled60": "コード課題 60 件 (学習内)",
    "code_template_ood": "output 未知語 6 件 (学習外)",
    "code_ood": "関数作成課題 12 件 (学習外)",
}


def fmt(x, nd=3):
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


def fmt_pct(x, nd=1):
    if x is None:
        return "-"
    return f"{100 * x:.{nd}f}%"


def pct(x):
    return None if x is None else round(100 * x, 2)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args()
    if args.run_dir is None:
        runs = sorted(glob.glob(str(C.RESULTS_DIR / "group1" / "*" / "metrics.json")))
        run_dir = Path(runs[-1]).parent
    else:
        run_dir = Path(args.run_dir)
        if not run_dir.is_absolute():
            run_dir = C.ROOT / run_dir
    metrics = C.read_json(run_dir / "metrics.json")
    config = C.read_json(run_dir / "config.json")
    env = C.read_json(run_dir / "env.json")
    models = [m for m in MODELS if m in metrics["models"]]
    tab_dir = run_dir / "tables"
    tab_dir.mkdir(exist_ok=True)

    md = []
    md.append(f"# 結果の表 — run `{metrics['run_id']}` (group `{metrics['group']}`)\n")
    md.append(f"- 実行日時: {config['created_at']}")
    md.append(f"- git commit (base): `{env['git']['commit']}` / branch `{env['git']['branch']}`")
    md.append(f"- 環境: Python {env['python_version']}, torch {env['torch_version']}, device {env['device_used']}, threads {env['torch_num_threads']}")
    md.append(f"- グローバルシード: {config['global_seed']}, サンプリングシード: {config['sample_seeds']}")
    md.append(f"- プロンプト形式: `{config['generation']['prompt_template']!r}`")
    md.append(f"- 生成長上限: {config['generation']['max_new_tokens']}, 温度: greedy={config['generation']['greedy_temperature']}, sampling={config['generation']['sampling_temperature']}\n")

    # ---- 表1: TinyCodes 損失 ----
    rows = []
    csv_rows = []
    for m in models:
        x = metrics["models"][m]["tinycodes_loss"]
        rows.append([
            C.MODEL_LABELS[m], f"{x['n_windows']:,}", f"{x['n_tokens']:,}",
            fmt(x["nll_nats_per_token"], 4), fmt(x["ppl"], 3), fmt(x["window_sd"], 4),
            f"[{fmt(x['ci95_boot_low'], 4)}, {fmt(x['ci95_boot_high'], 4)}]",
        ])
        csv_rows.append({
            "model": m, **{k: x[k] for k in ["n_windows", "n_tokens", "nll_nats_per_token", "ppl", "window_sd", "window_median", "ci95_boot_low", "ci95_boot_high"]},
        })
    md.append("## 表1. TinyCodes 損失（非重複 256 トークン窓・学習分布）\n")
    md.append(md_table(["モデル", "窓数", "トークン数", "NLL (nats/token)", "PPL", "窓間 SD", "bootstrap 95% CI"], rows))
    md.append("")
    write_csv(tab_dir / "table1_tinycodes_loss.csv", csv_rows)

    # ---- 表2: 応答トークン損失 ----
    rows = []
    csv_rows = []
    sets = ["sft_all", "addition_in81", "addition_ood", "code_in_output14", "code_in_sampled60", "code_template_ood", "code_ood"]
    for s in sets:
        row = [SET_LABELS[s]]
        for m in models:
            x = metrics["models"][m]["loss_sets"][s]
            row.append(f"{fmt(x['pooled_nll_nats_per_token'], 3)} (±{fmt(x['item_sd_nll'], 3)})")
            csv_rows.append({
                "set": s, "model": m, "n_items": x["n_items"], "n_tokens": x["n_tokens"],
                "pooled_nll": x["pooled_nll_nats_per_token"], "pooled_ppl": x["pooled_ppl"],
                "item_mean_nll": x["item_mean_nll"], "item_sd_nll": x["item_sd_nll"],
                "ci95_item_mean_low": x["ci95_item_mean_low"], "ci95_item_mean_high": x["ci95_item_mean_high"],
                "ci95_pooled_low": x["ci95_pooled_low"], "ci95_pooled_high": x["ci95_pooled_high"],
            })
        rows.append(row)
    md.append("## 表2. 応答トークンの教師強制損失（NLL nats/token、プール平均 (±項目間 SD)）\n")
    md.append(md_table(["評価セット"] + [C.MODEL_LABELS[m] for m in models], rows))
    md.append("\n注: プロンプトはマスクし、応答トークン（EOS 含む）のみ。項目間 SD は項目ごとの平均 NLL の不偏標準偏差。\n")
    write_csv(tab_dir / "table2_response_loss.csv", csv_rows)

    # ---- 表3: 足し算 ----
    rows = []
    csv_rows = []
    for s in ["addition_in81", "addition_ood"]:
        for m in models:
            x = metrics["models"][m]["addition"][s]
            g = x["greedy"]
            sm = x["sampled"]
            rows.append([
                SET_LABELS[s], C.MODEL_LABELS[m],
                f"{g['correct']}/{g['n']} ({fmt_pct(g['accuracy'])})",
                f"[{fmt_pct(g['wilson95_low'])}, {fmt_pct(g['wilson95_high'])}]",
                f"{fmt_pct(sm['accuracy_mean'])} ± {fmt_pct(sm['accuracy_sd'])}",
                f"[{fmt_pct(sm['accuracy_min'])}, {fmt_pct(sm['accuracy_max'])}]",
                fmt_pct(g["strict_exact_rate"]), fmt_pct(g["integer_response_rate"]), fmt_pct(g["eos_rate"]),
            ])
            csv_rows.append({
                "set": s, "model": m,
                "greedy_correct": g["correct"], "greedy_n": g["n"], "greedy_accuracy": g["accuracy"],
                "greedy_wilson95_low": g["wilson95_low"], "greedy_wilson95_high": g["wilson95_high"],
                "sampled_accuracy_mean": sm["accuracy_mean"], "sampled_accuracy_sd": sm["accuracy_sd"],
                "sampled_accuracy_min": sm["accuracy_min"], "sampled_accuracy_max": sm["accuracy_max"],
                "sampled_pooled_accuracy": sm["pooled_accuracy"],
                "greedy_strict_exact_rate": g["strict_exact_rate"],
                "greedy_integer_response_rate": g["integer_response_rate"],
                "greedy_eos_rate": g["eos_rate"], "sampled_eos_rate_mean": sm["eos_rate_mean"],
            })
    md.append("## 表3. 足し算の正答率（貪欲法と温度 1.0 × 5 シード）\n")
    md.append(md_table(
        ["評価セット", "モデル", "貪欲法 正答率 (Wilson 95% CI)", "", "サンプリング 正答率 平均 ± SD", "最小–最大", "厳密一致率", "整数応答率", "EOS 率"],
        rows,
    ))
    md.append("\n注: 正答 = 応答中の最後の整数が答えと一致。厳密一致 = 応答全体が答えの数字のみ。EOS 率は終端トークンで停止した割合。\n")
    write_csv(tab_dir / "table3_addition.csv", csv_rows)

    # ---- 表3b: OOD カテゴリ別 ----
    rows = []
    csv_rows = []
    for cat in ["zero", "with_10", "two_digit"]:
        for m in models:
            x = metrics["models"][m]["addition"]["addition_ood"]["by_category"][cat]
            rows.append([
                CAT_LABELS[cat], x["n"], C.MODEL_LABELS[m],
                f"{x['greedy_correct']}/{x['n']} ({fmt_pct(x['greedy_accuracy'])})",
                f"{fmt_pct(x['sampled_accuracy_mean'])} ± {fmt_pct(x['sampled_accuracy_sd'])}",
            ])
            csv_rows.append({"category": cat, "model": m, **{k: x[k] for k in ["n", "greedy_correct", "greedy_accuracy", "sampled_accuracy_mean", "sampled_accuracy_sd"]}})
    md.append("## 表3b. 学習外の足し算 — カテゴリ別\n")
    md.append(md_table(["カテゴリ", "n", "モデル", "貪欲法 正答率", "サンプリング 正答率 平均 ± SD"], rows))
    md.append("")
    write_csv(tab_dir / "table3b_addition_ood_by_category.csv", csv_rows)

    # ---- 表4: コード構文 ----
    rows = []
    csv_rows = []
    for s in ["code_in_output14", "code_in_sampled60", "code_template_ood", "code_ood"]:
        for m in models:
            x = metrics["models"][m]["code"][s]
            g = x["greedy"]
            sm = x["sampled"]
            rows.append([
                CODE_SET_LABELS[s], C.MODEL_LABELS[m],
                f"{g['syntax_valid']}/{g['n']} ({fmt_pct(g['syntax_valid_rate'])})",
                f"{fmt_pct(sm['syntax_valid_rate_mean'])} ± {fmt_pct(sm['syntax_valid_rate_sd'])}",
                f"[{fmt_pct(sm['syntax_valid_rate_min'])}, {fmt_pct(sm['syntax_valid_rate_max'])}]",
                fmt_pct(g["empty_rate"]), fmt_pct(g["exact_match_rate"]), fmt_pct(g["eos_rate"]),
            ])
            csv_rows.append({
                "set": s, "model": m,
                "greedy_syntax_valid": g["syntax_valid"], "greedy_n": g["n"],
                "greedy_syntax_valid_rate": g["syntax_valid_rate"],
                "greedy_wilson95_low": g["wilson95_low"], "greedy_wilson95_high": g["wilson95_high"],
                "sampled_syntax_valid_rate_mean": sm["syntax_valid_rate_mean"],
                "sampled_syntax_valid_rate_sd": sm["syntax_valid_rate_sd"],
                "sampled_syntax_valid_rate_min": sm["syntax_valid_rate_min"],
                "sampled_syntax_valid_rate_max": sm["syntax_valid_rate_max"],
                "greedy_empty_rate": g["empty_rate"], "sampled_empty_rate_mean": sm["empty_rate_mean"],
                "greedy_exact_match_rate": g["exact_match_rate"], "sampled_exact_match_rate_mean": sm["exact_match_rate_mean"],
                "greedy_eos_rate": g["eos_rate"], "greedy_fenced_rate": g["fenced_rate"],
                "greedy_mean_new_tokens": g["mean_new_tokens"],
            })
    md.append("## 表4. 生成コードの構文正答率（`compile` 成功・貪欲法と温度 1.0 × 5 シード）\n")
    md.append(md_table(
        ["評価セット", "モデル", "貪欲法 構文正答率 (Wilson 95% CI は CSV)", "サンプリング 構文正答率 平均 ± SD", "最小–最大", "空応答率", "参照と完全一致", "EOS 率"],
        rows,
    ))
    md.append("\n注: 空応答は不正解として分母に含む。参照と完全一致は補助指標。\n")
    write_csv(tab_dir / "table4_code_syntax.csv", csv_rows)

    # ---- 表5: シード別 ----
    rows = []
    csv_rows = []
    for m in models:
        for s in ["addition_in81", "addition_ood"]:
            sm = metrics["models"][m]["addition"][s]["sampled"]
            per = {b["seed"]: b["accuracy"] for b in sm["per_seed"]}
            rows.append(["足し算 " + SET_LABELS[s], C.MODEL_LABELS[m]] + [fmt_pct(per[seed]) for seed in config["sample_seeds"]] + [f"{fmt_pct(sm['accuracy_mean'])} ± {fmt_pct(sm['accuracy_sd'])}"])
            csv_rows.append({"task": s, "model": m, "metric": "accuracy", **{str(seed): per[seed] for seed in config["sample_seeds"]}, "mean": sm["accuracy_mean"], "sd": sm["accuracy_sd"]})
        for s in ["code_in_output14", "code_in_sampled60", "code_template_ood", "code_ood"]:
            sm = metrics["models"][m]["code"][s]["sampled"]
            per = {b["seed"]: b["syntax_valid_rate"] for b in sm["per_seed"]}
            rows.append(["構文 " + CODE_SET_LABELS[s], C.MODEL_LABELS[m]] + [fmt_pct(per[seed]) for seed in config["sample_seeds"]] + [f"{fmt_pct(sm['syntax_valid_rate_mean'])} ± {fmt_pct(sm['syntax_valid_rate_sd'])}"])
            csv_rows.append({"task": s, "model": m, "metric": "syntax_valid_rate", **{str(seed): per[seed] for seed in config["sample_seeds"]}, "mean": sm["syntax_valid_rate_mean"], "sd": sm["syntax_valid_rate_sd"]})
    md.append("## 表5. シード別の内訳（温度 1.0 サンプリング）\n")
    md.append(md_table(["課題", "モデル"] + [str(s) for s in config["sample_seeds"]] + ["平均 ± SD"], rows))
    md.append("")
    write_csv(tab_dir / "table5_per_seed.csv", csv_rows)

    (run_dir / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"tables written to {run_dir / 'tables.md'} and {tab_dir}")


if __name__ == "__main__":
    main()
