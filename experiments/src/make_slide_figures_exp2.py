"""課題2の結果図（大きな文字・18pt以上）を生成する。

入力: experiments/experiment2/results/summary_experiment2.json
出力: experiments/design_assets/sf_fig_gen_compare.png, sf_fig_gen_curve.png, sf_fig_extension.png
"""
from __future__ import annotations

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
SUMMARY = ROOT / "experiments" / "experiment2" / "results" / "summary_experiment2.json"


def _use_static_noto() -> str:
    """Noto Sans JP の静的版 Regular/Bold を matplotlib に登録する。"""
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

BLUE = "#2563EB"
AMBER = "#D97706"
SLATE = "#64748B"
NAVY = "#0F172A"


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


def fig_gen_compare(s):
    agg = s["main_aggregate"]
    groups = ["学習66問\n(学習内)", "評価15問\n(未見)"]
    sft = [100 * agg["sft"]["train66"]["greedy_accuracy"]["mean"], 100 * agg["sft"]["eval15"]["greedy_accuracy"]["mean"]]
    grpo = [100 * agg["grpo_official"]["train66"]["greedy_accuracy"]["mean"], 100 * agg["grpo_official"]["eval15"]["greedy_accuracy"]["mean"]]
    sft_sd = [100 * agg["sft"]["train66"]["greedy_accuracy"]["sd"], 100 * agg["sft"]["eval15"]["greedy_accuracy"]["sd"]]
    grpo_sd = [100 * agg["grpo_official"]["train66"]["greedy_accuracy"]["sd"], 100 * agg["grpo_official"]["eval15"]["greedy_accuracy"]["sd"]]
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    x = np.arange(2); w = 0.32
    b1 = ax.bar(x - w / 2, sft, width=w, yerr=sft_sd, capsize=6, color=BLUE, label="SFT直後", zorder=3,
                error_kw={"ecolor": NAVY, "lw": 1.5})
    b2 = ax.bar(x + w / 2, grpo, width=w, yerr=grpo_sd, capsize=6, color=AMBER, label="GRPO後", zorder=3,
                error_kw={"ecolor": NAVY, "lw": 1.5})
    for bars, sds in ((b1, sft_sd), (b2, grpo_sd)):
        for r, sd in zip(bars, sds):
            v = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, v + sd + 2.5, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=21, fontweight="bold")
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 118)
    ax.set_ylabel("正答率 (%)")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    style(ax)
    save(fig, "sf_fig_gen_compare.png")


def fig_gen_curve(s, seed="20261217"):
    cur = s["main_curves"].get(seed)
    if not cur:
        print("no curve for", seed); return
    log = cur["train_log"]; hist = cur["eval_history"]
    it = np.array([r["iteration"] for r in log])
    roll = np.array([100 * r["rollout_accuracy"] for r in log])
    # 25反復の移動平均
    k = 25
    if len(roll) >= k:
        roll_s = np.convolve(roll, np.ones(k) / k, mode="valid")
        roll_it = it[k - 1:]
    else:
        roll_s, roll_it = roll, it
    hit = np.array([h["iteration"] for h in hist])
    tr = np.array([100 * h["train66"]["accuracy"] for h in hist])
    ev = np.array([100 * h["eval15"]["accuracy"] for h in hist])
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    ax.plot(roll_it, roll_s, color="#94A3B8", linewidth=2.5, label="学習バッチ正答率(移動平均)")
    ax.plot(hit, tr, color=BLUE, linewidth=3.5, marker="o", markersize=6, label="学習66問 (貪欲法)")
    ax.plot(hit, ev, color=AMBER, linewidth=3.5, marker="o", markersize=6, label="評価15問 (貪欲法)")
    ax.set_xlabel("GRPO 反復")
    ax.set_ylabel("正答率 (%)")
    ax.set_xlim(-5, 505)
    ax.set_ylim(-2, 106)
    ax.legend(frameon=False, loc="center right", fontsize=16)
    style(ax)
    save(fig, "sf_fig_gen_curve.png")


def fig_extension(s):
    ext = s["extension"]
    variants = [v for v in ["official", "strict", "format_only"] if ext.get(v, {}).get("_aggregate")]
    if not variants:
        print("no extension data"); return
    labels = {"official": "official\n(最後の整数)", "strict": "strict\n(完全一致)", "format_only": "format_only\n(整数を含む)"}
    reward = [100 * ext[v]["_aggregate"]["reward_last50_mean"]["mean"] for v in variants]
    acc = [100 * ext[v]["_aggregate"]["rollout_accuracy_last50_mean"]["mean"] for v in variants]
    reward_sd = [100 * ext[v]["_aggregate"]["reward_last50_mean"]["sd"] for v in variants]
    acc_sd = [100 * ext[v]["_aggregate"]["rollout_accuracy_last50_mean"]["sd"] for v in variants]
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    x = np.arange(len(variants)); w = 0.32
    b1 = ax.bar(x - w / 2, reward, width=w, yerr=reward_sd, capsize=5, color=SLATE, label="報酬（学習時）", zorder=3,
                error_kw={"ecolor": NAVY, "lw": 1.4})
    b2 = ax.bar(x + w / 2, acc, width=w, yerr=acc_sd, capsize=5, color=AMBER, label="正解率（真の採点）", zorder=3,
                error_kw={"ecolor": NAVY, "lw": 1.4})
    for bars, sds in ((b1, reward_sd), (b2, acc_sd)):
        for r, sd in zip(bars, sds):
            v = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, v + sd + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=19, fontweight="bold")
    ax.set_xticks(x, [labels[v] for v in variants], fontsize=18)
    ax.set_ylim(0, 125)
    ax.set_ylabel("割合 (%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=16)
    style(ax)
    save(fig, "sf_fig_extension.png")


def main():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    fig_gen_compare(s)
    fig_gen_curve(s)
    fig_extension(s)


if __name__ == "__main__":
    main()

