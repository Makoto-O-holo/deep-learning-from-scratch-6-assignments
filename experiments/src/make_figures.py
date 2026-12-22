"""metrics.json から発表資料・レポート用の図を生成する。

実行: python experiments/src/make_figures.py --run-dir experiments/results/group1/main_20261217
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "BIZ UDGothic", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

MODELS = ["pretrain", "sft", "grpo"]
LABELS = {"pretrain": "事前学習", "sft": "SFT", "grpo": "GRPO"}
COLORS = {"pretrain": "#64748B", "sft": "#2563EB", "grpo": "#D97706"}


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def save(fig, path: Path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def fig_tinycodes(metrics, out: Path):
    vals = [metrics["models"][m]["tinycodes_loss"]["nll_nats_per_token"] for m in MODELS]
    sds = [metrics["models"][m]["tinycodes_loss"]["window_sd"] for m in MODELS]
    ppls = [metrics["models"][m]["tinycodes_loss"]["ppl"] for m in MODELS]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(len(MODELS))
    bars = ax.bar(x, vals, yerr=sds, capsize=5, color=[COLORS[m] for m in MODELS], width=0.55,
                  error_kw={"ecolor": "#334155", "lw": 1.2}, zorder=3)
    for i, (v, p) in enumerate(zip(vals, ppls)):
        ax.text(i, v + sds[i] + 0.03, f"{v:.3f}\n(PPL {p:.2f})", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x, [LABELS[m] for m in MODELS])
    ax.set_ylabel("NLL (nats/token)")
    ax.set_title("TinyCodes 損失（256トークン窓・平均±窓間SD）")
    ax.set_ylim(0, max(v + s + 0.25 for v, s in zip(vals, sds)) * 1.1)
    style(ax)
    save(fig, out / "fig1_tinycodes_loss.png")


def fig_response_loss(metrics, out: Path):
    sets = ["sft_all", "addition_in81", "addition_ood", "code_in_output14",
            "code_in_sampled60", "code_template_ood", "code_ood"]
    labels = ["SFT全件\n(対話)", "足し算81\n(内)", "足し算33\n(外)", "output14\n(内)",
              "コード60\n(内)", "output6\n(外)", "コード12\n(外)"]
    fig, ax = plt.subplots(figsize=(11.0, 4.2))
    width = 0.26
    x = np.arange(len(sets))
    for j, m in enumerate(MODELS):
        vals = [metrics["models"][m]["loss_sets"][s]["pooled_nll_nats_per_token"] for s in sets]
        ax.bar(x + (j - 1) * width, vals, width=width, label=LABELS[m], color=COLORS[m], zorder=3)
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 1) * width, v * 1.18, f"{v:.3f}" if v < 0.1 else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("応答トークン NLL (nats/token)")
    ax.set_title("応答トークンの教師強制損失（プール平均、縦軸は対数）")
    ax.set_yscale("log")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_ylim(4e-4, max(metrics["models"][m]["loss_sets"][s]["pooled_nll_nats_per_token"]
                          for m in MODELS for s in sets) * 3.0)
    style(ax)
    save(fig, out / "fig2_response_loss.png")


def _panel_with_greedy(ax, metrics, section, sets, title, greedy_key, sampled_key, sampled_sd_key, ylabel):
    ax.set_title(title, fontsize=11)
    x = np.arange(len(sets))
    width = 0.26
    for j, m in enumerate(MODELS):
        means, sds, greedies = [], [], []
        for s in sets:
            blk = metrics["models"][m][section][s]
            sm = blk["sampled"]
            g = blk["greedy"]
            means.append(100 * sm[sampled_key + "_mean"])
            sds.append(100 * sm[sampled_key + "_sd"])
            greedies.append(100 * g[greedy_key])
        pos = x + (j - 1) * width
        ax.bar(pos, means, width=width, color=COLORS[m], yerr=sds, capsize=3,
               error_kw={"ecolor": "#1E293B", "lw": 1.0}, label=LABELS[m], zorder=3)
        ax.scatter(pos, greedies, marker="D", s=34, facecolor="white", edgecolor="#111827",
                   linewidth=1.3, zorder=5, label="貪欲法" if (j == 0) else None)
        for p, v, g, sd in zip(pos, means, greedies, sds):
            ax.text(p, min(104, v + sd + 2.5), f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, sets, fontsize=10)
    ax.set_ylim(0, 114)
    ax.set_ylabel(ylabel)
    style(ax)


def fig_addition(metrics, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    _panel_with_greedy(axes[0], metrics, "addition", ["addition_in81"],
                       "足し算 81問（1+1〜9+9・学習内）", "accuracy", "accuracy", "accuracy_sd", "正答率 (%)")
    _panel_with_greedy(axes[1], metrics, "addition", ["addition_ood"],
                       "足し算 33問（範囲外・学習外）", "accuracy", "accuracy", "accuracy_sd", "正答率 (%)")
    axes[0].set_xticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
    axes[1].set_xticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
    handles, labels = axes[0].get_legend_handles_labels()
    # 重複ラベルを除く
    seen, h2, l2 = set(), [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l); h2.append(h); l2.append(l)
    fig.legend(h2, l2, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.03, "棒: 温度1.0サンプリングの平均±SD（5シード）、◆: 貪欲法（温度0）。数値はサンプリング平均。",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout()
    save(fig, out / "fig3_addition_accuracy.png")


def fig_code(metrics, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    specs = [
        ("code_in_output14", "output テンプレート 14件（学習内）"),
        ("code_in_sampled60", "コード課題 60件（学習内）"),
        ("code_template_ood", "output 未知語 6件（学習外）"),
        ("code_ood", "関数作成課題 12件（学習外）"),
    ]
    for ax, (s, title) in zip(axes.ravel(), specs):
        _panel_with_greedy(ax, metrics, "code", [s], title, "syntax_valid_rate",
                           "syntax_valid_rate", "syntax_valid_rate_sd", "構文正答率 (%)")
        ax.set_xticks([0], [""])
        ax.set_ylim(0, 112)
    axes[1, 0].set_xticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
    axes[1, 1].set_xticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[:4], labels[:4], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.01, "棒: 温度1.0サンプリングの平均±SD（5シード）、◆: 貪欲法。空応答は不正解として分母に含む。",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout()
    save(fig, out / "fig4_code_syntax.png")


def fig_ood_categories(metrics, out: Path):
    cats = ["zero", "with_10", "two_digit"]
    labels = ["0 を含む (5問)", "10 を含む (18問)", "2桁/混合 (10問)"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(cats))
    width = 0.26
    for j, m in enumerate(MODELS):
        vals, ns, ks = [], [], []
        for cat in cats:
            blk = metrics["models"][m]["addition"]["addition_ood"]["by_category"][cat]
            vals.append(100 * blk["greedy_accuracy"])
            ks.append(blk["greedy_correct"]); ns.append(blk["n"])
        pos = x + (j - 1) * width
        ax.bar(pos, vals, width=width, color=COLORS[m], label=LABELS[m], zorder=3)
        for p, v, k, n in zip(pos, vals, ks, ns):
            ax.text(p, v + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("貪欲法 正答率 (%)")
    ax.set_title("学習外の足し算：カテゴリ別の正答率（貪欲法）")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    style(ax)
    save(fig, out / "fig5_addition_ood_categories.png")


def fig_seed_variability(metrics, out: Path, seeds):
    panels = [
        ("addition", "addition_in81", "accuracy", "足し算81（学習内）"),
        ("addition", "addition_ood", "accuracy", "足し算33（学習外）"),
        ("code", "code_in_sampled60", "syntax_valid_rate", "コード60（学習内）"),
        ("code", "code_ood", "syntax_valid_rate", "関数課題12（学習外）"),
    ]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), sharey=True)
    for ax, (section, s, key, title) in zip(axes.ravel(), panels):
        for i, m in enumerate(MODELS):
            per = metrics["models"][m][section][s]["sampled"]["per_seed"]
            vals = [100 * b[key] for b in per]
            xs = i + rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(xs, vals, color=COLORS[m], s=40, zorder=4, alpha=0.9)
            ax.hlines(np.mean(vals), i - 0.22, i + 0.22, color="#111827", linewidth=1.6, zorder=5)
        ax.set_xticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
        ax.set_title(title)
        ax.set_ylim(-3, 107)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("正答率 (%)")
    fig.text(0.5, -0.01, "点: 各シード（5個）の正答率、横線: 平均。構文正答率は code のみ。",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout()
    save(fig, out / "fig6_seed_variability.png")


def main():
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
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    fig_tinycodes(metrics, out)
    fig_response_loss(metrics, out)
    fig_addition(metrics, out)
    fig_code(metrics, out)
    fig_ood_categories(metrics, out)
    fig_seed_variability(metrics, out, config["sample_seeds"])


if __name__ == "__main__":
    main()
