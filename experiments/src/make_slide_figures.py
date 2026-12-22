"""プレゼン用の大きな文字（全ラベル18pt以上）の図を生成する。

出力: experiments/design_assets/*.png
課題1: 既存の experiments/results/group1/main_20261217/metrics.json を使用。
課題2: experiments/experiment2/results/... の評価結果を使用（あれば生成）。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "design_assets"
RUN1 = ROOT / "experiments" / "results" / "group1" / "main_20261217"
EXP2 = ROOT / "experiments" / "experiment2" / "results"


def _use_static_noto() -> str:
    """Noto Sans JP の静的版 Regular/Bold を matplotlib に登録する。

    Windows の可変フォント版は既定ウェイトが Thin(100) のため、静的版を優先する。
    見つからない環境では通常の "Noto Sans JP" にフォールバックする。
    """
    dirs = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts",
        Path.home() / "venvs" / "fonts_noto_static",
    ]
    found = False
    for style in ("Regular", "Bold"):
        for d in dirs:
            p = d / f"NotoSansJPStatic-{style}.ttf"
            if p.exists():
                fm.fontManager.addfont(str(p))
                found = True
                break
    return "Noto Sans JP Static" if found else "Noto Sans JP"


plt.rcParams["font.family"] = [_use_static_noto(), "Meiryo", "BIZ UDGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 20
plt.rcParams["axes.labelsize"] = 20
plt.rcParams["xtick.labelsize"] = 20
plt.rcParams["ytick.labelsize"] = 20
plt.rcParams["legend.fontsize"] = 18

MODELS = ["pretrain", "sft", "grpo"]
LABELS = {"pretrain": "事前学習", "sft": "SFT", "grpo": "GRPO"}
COLORS = {"pretrain": "#64748B", "sft": "#2563EB", "grpo": "#D97706"}


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E8F0", linewidth=1.2, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def fig_tinycodes(m1):
    vals = [m1["models"][m]["tinycodes_loss"]["nll_nats_per_token"] for m in MODELS]
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    x = np.arange(3)
    ax.bar(x, vals, width=0.55, color=[COLORS[m] for m in MODELS], zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.3f}", ha="center", va="bottom", fontsize=24, fontweight="bold", color="#0F172A")
    ax.set_xticks(x, [LABELS[m] for m in MODELS])
    ax.set_ylabel("NLL (nats/token)")
    ax.set_ylim(0, 2.0)
    style(ax)
    save(fig, "sf_fig_tinycodes.png")


def fig_response_ood(m1):
    groups = ["足し算81問\n(学習内)", "足し算33問\n(学習外)"]
    sft = [m1["models"]["sft"]["loss_sets"]["addition_in81"]["pooled_nll_nats_per_token"],
           m1["models"]["sft"]["loss_sets"]["addition_ood"]["pooled_nll_nats_per_token"]]
    grpo = [m1["models"]["grpo"]["loss_sets"]["addition_in81"]["pooled_nll_nats_per_token"],
            m1["models"]["grpo"]["loss_sets"]["addition_ood"]["pooled_nll_nats_per_token"]]
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    x = np.arange(2); w = 0.32
    b1 = ax.bar(x - w / 2, sft, width=w, color=COLORS["sft"], label="SFT", zorder=3)
    b2 = ax.bar(x + w / 2, grpo, width=w, color=COLORS["grpo"], label="GRPO", zorder=3)
    for bars in (b1, b2):
        for r in bars:
            v = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=22, fontweight="bold")
    ax.set_xticks(x, groups)
    ax.set_ylabel("応答損失 (nats/token)")
    ax.set_ylim(0, 6.5)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    style(ax)
    save(fig, "sf_fig_response_ood.png")


def fig_code_indist(m1):
    cats = ["output 14件", "コード課題 60件"]
    vals = {m: [100 * m1["models"][m]["code"]["code_in_output14"]["greedy"]["syntax_valid_rate"],
                100 * m1["models"][m]["code"]["code_in_sampled60"]["greedy"]["syntax_valid_rate"]] for m in MODELS}
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    x = np.arange(2); w = 0.26
    for j, m in enumerate(MODELS):
        b = ax.bar(x + (j - 1) * w, vals[m], width=w, color=COLORS[m], label=LABELS[m], zorder=3)
        for r in b:
            v = r.get_height()
            off = 2.5 if v < 95 else (1.5 if j == 1 else 10.5)
            ax.text(r.get_x() + r.get_width() / 2, v + off, f"{v:.0f}%", ha="center", va="bottom", fontsize=18, fontweight="bold")
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 118)
    ax.set_ylabel("構文正答率 (%)")
    ax.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.14), columnspacing=1.0, handlelength=1.2)
    style(ax)
    save(fig, "sf_fig_code_indist.png")


def fig_syntax_vs_task(m1, extra):
    # 学習外の関数課題 12 件（貪欲法）: 構文OK率 vs 構文OKかつ対象関数名を含む率
    syntax = [m1["models"][m]["code"]["code_ood"]["greedy"]["syntax_valid_rate"] * 100 for m in MODELS]
    valid_ident = [extra[m]["code_ood_greedy"]["syntax_valid_and_identifier_mentioned"] / 12 * 100 for m in MODELS]
    syntax_k = [m1["models"][m]["code"]["code_ood"]["greedy"]["syntax_valid"] for m in MODELS]
    ident_k = [extra[m]["code_ood_greedy"]["syntax_valid_and_identifier_mentioned"] for m in MODELS]
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    x = np.arange(3); w = 0.32
    b1 = ax.bar(x - w / 2, syntax, width=w, color="#94A3B8", label="構文が通る", zorder=3)
    b2 = ax.bar(x + w / 2, valid_ident, width=w, color=COLORS["grpo"], label="構文OK ＋ 対象関数名あり", zorder=3)
    for bars, ks in ((b1, syntax_k), (b2, ident_k)):
        for r, k in zip(bars, ks):
            v = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, v + 2.0, f"{k}/12", ha="center", va="bottom", fontsize=21, fontweight="bold")
    ax.set_xticks(x, [LABELS[m] for m in MODELS])
    ax.set_ylim(0, 88)
    ax.set_ylabel("割合 (%)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.15), ncol=2, fontsize=18,
              columnspacing=1.0, handlelength=1.2)
    style(ax)
    save(fig, "sf_fig_syntax_vs_task.png")


def fig_variability(m1, seeds):
    per = {m: [100 * b["accuracy"] for b in m1["models"][m]["addition"]["addition_in81"]["sampled"]["per_seed"]]
           for m in ["sft", "grpo"]}
    stats = {m: (100 * m1["models"][m]["addition"]["addition_in81"]["sampled"]["accuracy_mean"],
                 100 * m1["models"][m]["addition"]["addition_in81"]["sampled"]["accuracy_sd"]) for m in ["sft", "grpo"]}
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    rng = np.random.default_rng(0)
    for i, m in enumerate(["sft", "grpo"]):
        vals = per[m]
        xs = i + rng.uniform(-0.07, 0.07, size=len(vals))
        ax.scatter(xs, vals, color=COLORS[m], s=140, zorder=5)
        mean, sd = stats[m]
        ax.hlines(mean, i - 0.28, i + 0.28, color="#0F172A", linewidth=3, zorder=4)
        ax.text(i, 97, f"{mean:.1f} ± {sd:.1f}%", ha="center", va="bottom", fontsize=24, fontweight="bold", color=COLORS[m])
    ax.set_xticks([0, 1], ["SFT", "GRPO"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 112)
    ax.set_ylabel("足し算81問 正答率 (%)")
    style(ax)
    save(fig, "sf_fig_variability.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run1", default=str(RUN1))
    args = ap.parse_args()
    run1 = Path(args.run1)
    m1 = json.loads((run1 / "metrics.json").read_text(encoding="utf-8"))
    cfg1 = json.loads((run1 / "config.json").read_text(encoding="utf-8"))
    extra = json.loads((run1 / "extra_metrics.json").read_text(encoding="utf-8"))
    fig_tinycodes(m1)
    fig_response_ood(m1)
    fig_code_indist(m1)
    fig_syntax_vs_task(m1, extra)
    fig_variability(m1, cfg1["sample_seeds"])


if __name__ == "__main__":
    main()

