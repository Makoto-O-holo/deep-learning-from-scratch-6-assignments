"""課題2の全実行結果を集計し、表と summary JSON を作る。

実行: python experiments/experiment2/src/summarize_exp2.py
出力: experiments/experiment2/results/summary_experiment2.json, tables_exp2.md, tables/*.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
import common as C  # noqa: E402

EXP = ROOT / "experiments" / "experiment2"
RES = EXP / "results"
SEEDS = [20261217, 20261218, 20261219]
VARIANTS = ["official", "strict", "format_only"]
RUN1 = ROOT / "experiments" / "results" / "group1" / "main_20261217"


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_jsonl(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def mean_sd(vals):
    m, sd = C.mean_std(vals)
    return {"mean": m, "sd": sd, "min": float(min(vals)), "max": float(max(vals)), "values": list(map(float, vals))}


def collect_run_eval(eval_path: Path):
    if not eval_path.exists():
        return None
    d = load_json(eval_path)
    out = {}
    for s in ["train66", "eval15"]:
        blk = d["sets"][s]
        out[s] = {
            "greedy": blk["greedy"],
            "sampled": blk["sampled"],
            "response_loss": {k: blk["response_loss"][k] for k in
                              ["n_items", "n_tokens", "pooled_nll_nats_per_token", "pooled_ppl",
                               "item_mean_nll", "item_sd_nll", "ci95_item_mean_low", "ci95_item_mean_high",
                               "ci95_pooled_low", "ci95_pooled_high"]},
        }
    return out


def find_run(group, run_id):
    rd = RES / group / run_id
    if not rd.exists():
        return None
    return rd


def main():
    summary = {"seeds": SEEDS, "variants": VARIANTS, "main": {}, "extension": {}}
    rows_main = []

    # ---- メイン: SFT・GRPO(official) ----
    for seed in SEEDS:
        sft_dir = find_run("main", f"seed{seed}_sft")
        grpo_dir = find_run("main", f"seed{seed}_official")
        sft_eval = collect_run_eval(sft_dir / "eval_sft.json") if sft_dir else None
        grpo_eval = collect_run_eval(grpo_dir / "eval_grpo.json") if grpo_dir else None
        sft_sum = load_json(sft_dir / "summary.json") if sft_dir and (sft_dir / "summary.json").exists() else {}
        grpo_sum = load_json(grpo_dir / "summary.json") if grpo_dir and (grpo_dir / "summary.json").exists() else {}
        rec = {"seed": seed, "sft": sft_eval, "grpo_official": grpo_eval,
               "sft_elapsed_sec": sft_sum.get("elapsed_sec"), "grpo_elapsed_sec": grpo_sum.get("elapsed_sec")}
        if sft_eval and grpo_eval:
            rec["delta_eval15_greedy_correct"] = grpo_eval["eval15"]["greedy"]["correct"] - sft_eval["eval15"]["greedy"]["correct"]
            rec["delta_train66_greedy_correct"] = grpo_eval["train66"]["greedy"]["correct"] - sft_eval["train66"]["greedy"]["correct"]
            rec["delta_eval15_loss"] = (grpo_eval["eval15"]["response_loss"]["pooled_nll_nats_per_token"]
                                        - sft_eval["eval15"]["response_loss"]["pooled_nll_nats_per_token"])
            rows_main.append(rec)
        summary["main"][str(seed)] = rec

    # ---- メイン集計（3シードの平均±SD）----
    def agg_main(stage, set_name, metric_path, sub="greedy"):
        vals = []
        for seed in SEEDS:
            rec = summary["main"].get(str(seed), {})
            ev = rec.get(stage)
            if not ev:
                continue
            cur = ev[set_name]
            for k in metric_path:
                cur = cur[k]
            vals.append(cur)
        return mean_sd(vals) if vals else None

    agg = {}
    for stage in ["sft", "grpo_official"]:
        agg[stage] = {}
        for set_name in ["train66", "eval15"]:
            agg[stage][set_name] = {
                "greedy_accuracy": agg_main(stage, set_name, ["greedy", "accuracy"]),
                "greedy_correct": agg_main(stage, set_name, ["greedy", "correct"]),
                "greedy_strict_exact_rate": agg_main(stage, set_name, ["greedy", "strict_exact_rate"]),
                "sampled_accuracy_mean": agg_main(stage, set_name, ["sampled", "accuracy_mean"]),
                "sampled_accuracy_sd": agg_main(stage, set_name, ["sampled", "accuracy_sd"]),
                "sampled_strict_exact_rate_mean": agg_main(stage, set_name, ["sampled", "strict_exact_rate_mean"]),
                "sampled_integer_rate_mean": agg_main(stage, set_name, ["sampled", "integer_response_rate_mean"]),
                "greedy_eos_rate": agg_main(stage, set_name, ["greedy", "eos_rate"]),
                "greedy_integer_rate": agg_main(stage, set_name, ["greedy", "integer_response_rate"]),
                "response_loss": agg_main(stage, set_name, ["response_loss", "pooled_nll_nats_per_token"]),
            }
    summary["main_aggregate"] = agg

    # ---- 学習曲線・ログ ----
    curves = {}
    for seed in SEEDS:
        gd = find_run("main", f"seed{seed}_official")
        if gd and (gd / "train_log.jsonl").exists():
            log = load_jsonl(gd / "train_log.jsonl")
            hist = load_jsonl(gd / "eval_history.jsonl") if (gd / "eval_history.jsonl").exists() else []
            curves[str(seed)] = {
                "train_log": log, "eval_history": hist,
                "reward_last50_mean": float(np.mean([r["train_batch_reward_mean"] for r in log[-50:]])),
                "rollout_accuracy_last50_mean": float(np.mean([r["rollout_accuracy"] for r in log[-50:]])),
                "strict_rollout_last50_mean": float(np.mean([r["rollout_strict_exact"] for r in log[-50:]])),
                "integer_rate_mean_all": float(np.mean([r["rollout_integer_rate"] for r in log])),
                "max_tokens_hit_total": int(sum(r["max_tokens_hit"] for r in log)),
                "max_response_tokens": int(max(r["max_response_tokens_batch"] for r in log)),
                "zero_advantage_groups_total": int(sum(r["rollout_zero_advantage_groups"] for r in log)),
                "loss_mean_first50": float(np.mean([abs(r["loss_mean"]) for r in log[:50]])),
                "loss_mean_last50": float(np.mean([abs(r["loss_mean"]) for r in log[-50:]])),
            }
    summary["main_curves"] = curves

    # ---- 拡張: 報酬関数（official も含め共通の 2 学習シードで比較） ----
    EXT_SEEDS = [20261217, 20261218]
    ext = {}
    for variant in VARIANTS:
        ext[variant] = {}
        for seed in EXT_SEEDS:
            if variant == "official":
                rd = find_run("main", f"seed{seed}_official")
                eval_path = rd / "eval_grpo.json" if rd else None
            else:
                rd = find_run("extension", f"{variant}_seed{seed}")
                eval_path = rd / "eval_grpo.json" if rd else None
            if not rd or not eval_path or not eval_path.exists():
                continue
            ev = collect_run_eval(eval_path)
            log = load_jsonl(rd / "train_log.jsonl") if (rd / "train_log.jsonl").exists() else []
            rec = {"seed": seed, "eval": ev,
                   "reward_last50_mean": float(np.mean([r["train_batch_reward_mean"] for r in log[-50:]])) if log else None,
                   "rollout_accuracy_last50_mean": float(np.mean([r["rollout_accuracy"] for r in log[-50:]])) if log else None,
                   "rollout_strict_last50_mean": float(np.mean([r["rollout_strict_exact"] for r in log[-50:]])) if log else None,
                   "rollout_integer_rate_last50_mean": float(np.mean([r["rollout_integer_rate"] for r in log[-50:]])) if log else None,
                   "mean_new_tokens_all": float(np.mean([r["mean_new_tokens"] for r in log])) if log else None,
                   "max_response_tokens": int(max(r["max_response_tokens_batch"] for r in log)) if log else None,
                   "max_tokens_hit_total": int(sum(r["max_tokens_hit"] for r in log)) if log else None,
                   }
            # 最も多い貪欲法応答（評価15問・学習66問）
            gen_path = rd / "eval_generations.jsonl"
            if gen_path.exists():
                gens = load_jsonl(gen_path)
                for set_name in ["train66", "eval15"]:
                    resp = [g["response"] for g in gens if g["set"] == set_name and g["run_type"] == "greedy"]
                    from collections import Counter
                    top = Counter(resp).most_common(3)
                    rec[f"{set_name}_greedy_top_responses"] = [{"response": r, "count": c} for r, c in top]
                    rec[f"{set_name}_greedy_unique_responses"] = len(set(resp))
            ext[variant][str(seed)] = rec
        # 集計
        seeds_here = [str(s) for s in EXT_SEEDS if str(s) in ext[variant]]
        if seeds_here:
            def collect(fn):
                return mean_sd([fn(ext[variant][s]) for s in seeds_here if fn(ext[variant][s]) is not None])
            ext[variant]["_aggregate"] = {
                "n_seeds": len(seeds_here),
                "reward_last50_mean": collect(lambda r: r["reward_last50_mean"]),
                "rollout_accuracy_last50_mean": collect(lambda r: r["rollout_accuracy_last50_mean"]),
                "rollout_strict_last50_mean": collect(lambda r: r["rollout_strict_last50_mean"]),
                "rollout_integer_rate_last50_mean": collect(lambda r: r["rollout_integer_rate_last50_mean"]),
                "train66_greedy_accuracy": collect(lambda r: r["eval"]["train66"]["greedy"]["accuracy"]),
                "train66_greedy_strict": collect(lambda r: r["eval"]["train66"]["greedy"]["strict_exact_rate"]),
                "eval15_greedy_accuracy": collect(lambda r: r["eval"]["eval15"]["greedy"]["accuracy"]),
                "eval15_greedy_strict": collect(lambda r: r["eval"]["eval15"]["greedy"]["strict_exact_rate"]),
                "eval15_sampled_accuracy": collect(lambda r: r["eval"]["eval15"]["sampled"]["accuracy_mean"]),
                "eval15_integer_rate": collect(lambda r: r["eval"]["eval15"]["greedy"]["integer_response_rate"]),
                "eval15_response_loss": collect(lambda r: r["eval"]["eval15"]["response_loss"]["pooled_nll_nats_per_token"]),
                "mean_new_tokens_all": collect(lambda r: r["mean_new_tokens_all"]),
            }
    summary["extension"] = ext

    # ---- 参考: 配布モデル（課題1の全81問評価から評価15問を抽出）----
    eval_ins = {x["instruction"] for x in load_json(EXP / "data" / "split.json")["eval"]}
    released = {}
    for model in ["pretrain", "sft", "grpo"]:
        p = RUN1 / f"generations_{model}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        rows = [r for r in rows if r["instruction"] in eval_ins]
        g = [r for r in rows if r["run_type"] == "greedy"]
        per_seed = {}
        for r in rows:
            if r["run_type"] != "greedy":
                per_seed.setdefault(r["seed"], []).append(r["correct"])
        sam = [float(np.mean(v)) for v in per_seed.values()]
        m, sd = C.mean_std(sam)
        released[model] = {"n": len(g), "greedy_correct": int(sum(r["correct"] for r in g)),
                           "greedy_accuracy": float(np.mean([r["correct"] for r in g])),
                           "sampled_accuracy_mean": m, "sampled_accuracy_sd": sd,
                           "note": "配布モデルは評価15問も学習済み（参考値）"}
    summary["released_on_eval15"] = released

    # ---- 保存 ----
    C.write_json(RES / "summary_experiment2.json", summary)

    # ---- 表 (Markdown / CSV) ----
    tabdir = RES / "tables"; tabdir.mkdir(exist_ok=True)
    md = ["# 課題2 結果表（GRPO の汎化の検証）\n",
          f"- 分割: 学習66問・評価15問（シード 20261217、和で層化）",
          f"- 学習: SFT 500 iters（公式と同一）→ GRPO 500 iters（公式と同一、group 8, lr 7e-6, T=1.0）",
          f"- 学習シード: {SEEDS}、評価サンプリングシード: [20261217..20261221]\n",
          "## 表1. メイン結果（各学習シード・貪欲法）\n",
          "| 学習シード | SFT 学習66 | SFT 評価15 | GRPO 学習66 | GRPO 評価15 | 評価15の変化 |",
          "|---|---|---|---|---|---|"]
    csv_main = []
    for seed in SEEDS:
        rec = summary["main"].get(str(seed))
        if not rec or not rec.get("sft") or not rec.get("grpo_official"):
            continue
        s, gr = rec["sft"], rec["grpo_official"]
        md.append(f"| {seed} | {s['train66']['greedy']['correct']}/66 ({100*s['train66']['greedy']['accuracy']:.1f}%) | "
                  f"{s['eval15']['greedy']['correct']}/15 ({100*s['eval15']['greedy']['accuracy']:.1f}%) | "
                  f"{gr['train66']['greedy']['correct']}/66 ({100*gr['train66']['greedy']['accuracy']:.1f}%) | "
                  f"{gr['eval15']['greedy']['correct']}/15 ({100*gr['eval15']['greedy']['accuracy']:.1f}%) | "
                  f"{rec['delta_eval15_greedy_correct']:+d} 問 |")
        csv_main.append({"seed": seed,
                         "sft_train66_correct": s["train66"]["greedy"]["correct"],
                         "sft_eval15_correct": s["eval15"]["greedy"]["correct"],
                         "grpo_train66_correct": gr["train66"]["greedy"]["correct"],
                         "grpo_eval15_correct": gr["eval15"]["greedy"]["correct"],
                         "delta_eval15": rec["delta_eval15_greedy_correct"]})
    md.append("\n## 表2. メイン集計（3学習シードの平均 ± 不偏SD）\n")
    md.append("| モデル | セット | 貪欲法 正答率 | T=1.0 平均 ± SD（seed内） | 厳密一致率(貪欲) | 整数応答率(貪欲) | 応答損失 |")
    md.append("|---|---|---|---|---|---|---|")
    for stage, name in [("sft", "SFT直後"), ("grpo_official", "GRPO後(official)")]:
        for set_name, sn in [("train66", "学習66"), ("eval15", "評価15")]:
            a = agg[stage][set_name]
            md.append(f"| {name} | {sn} | {100*a['greedy_accuracy']['mean']:.1f}% ± {100*a['greedy_accuracy']['sd']:.1f}pt | "
                      f"{100*a['sampled_accuracy_mean']['mean']:.1f}% ± {100*a['sampled_accuracy_mean']['sd']:.1f}pt | "
                      f"{100*a['greedy_strict_exact_rate']['mean']:.1f}% | {100*a['greedy_integer_rate']['mean']:.1f}% | "
                      f"{a['response_loss']['mean']:.3f} |")
    md.append("\n## 表3. 拡張: 報酬関数の違い（共通 2 学習シード 平均 ± SD）\n")
    md.append("| 報酬関数 | 最終報酬（学習時） | 学習ロールアウト正解率 | 学習66 貪欲正答率 | 評価15 貪欲正答率 | 評価15 整数応答率 | 応答長平均 |")
    md.append("|---|---|---|---|---|---|---|")
    csv_ext = []
    for variant in VARIANTS:
        aggv = ext.get(variant, {}).get("_aggregate")
        if not aggv:
            continue
        md.append(f"| {variant} | {100*aggv['reward_last50_mean']['mean']:.1f}% ± {100*aggv['reward_last50_mean']['sd']:.1f} | "
                  f"{100*aggv['rollout_accuracy_last50_mean']['mean']:.1f}% ± {100*aggv['rollout_accuracy_last50_mean']['sd']:.1f} | "
                  f"{100*aggv['train66_greedy_accuracy']['mean']:.1f}% ± {100*aggv['train66_greedy_accuracy']['sd']:.1f} | "
                  f"{100*aggv['eval15_greedy_accuracy']['mean']:.1f}% ± {100*aggv['eval15_greedy_accuracy']['sd']:.1f} | "
                  f"{100*aggv['eval15_integer_rate']['mean']:.1f}% | {aggv['mean_new_tokens_all']['mean']:.2f} |")
        csv_ext.append({"variant": variant, **{k: aggv[k]["mean"] for k in aggv if isinstance(aggv[k], dict)}})
    md.append("\n## 表4. 参考: 配布モデル（評価15問も学習済み）の評価15問での成績\n")
    md.append("| モデル | 貪欲法 | T=1.0 平均 ± SD |")
    md.append("|---|---|---|")
    for m, r in released.items():
        md.append(f"| {m} | {r['greedy_correct']}/{r['n']} ({100*r['greedy_accuracy']:.1f}%) | {100*r['sampled_accuracy_mean']:.1f}% ± {100*r['sampled_accuracy_sd']:.1f}% |")
    (RES / "tables_exp2.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def write_csv(path, rows):
        if not rows:
            return
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    write_csv(tabdir / "exp2_main_per_seed.csv", csv_main)
    write_csv(tabdir / "exp2_extension_by_reward.csv", csv_ext)
    print("summary saved:", RES / "summary_experiment2.json")
    print("tables saved:", RES / "tables_exp2.md")
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
