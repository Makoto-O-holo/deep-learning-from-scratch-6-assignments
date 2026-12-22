"""課題2の本番・拡張実行を順番に回すドライバ。

GPU venv の Python で実行:
  python runner.py --stage main        # SFT + GRPO(official) × 3 seeds + 評価
  python runner.py --stage extension   # GRPO(strict/format_only) × 3 seeds + 評価
  python runner.py --stage released    # 配布モデルの評価15問での参考値（課題1の生成結果からは別途集計）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "experiment2"
SRC = EXP / "src"
RESULTS = EXP / "results"
SEEDS = [20261217, 20261218, 20261219]
EXT_SEEDS = [20261217, 20261218]  # 拡張（報酬関数）は時間短縮のため 2 学習シード × 3 水準で比較
VARIANTS = ["strict", "format_only"]


def run(cmd: list[str], log: Path | None = None):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT)
    if p.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")
    print(f"  done in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "extension"], required=True)
    args = ap.parse_args()
    py = sys.executable

    if args.stage == "main":
        for seed in SEEDS:
            sft_dir = RESULTS / "main" / f"seed{seed}_sft"
            sft_ckpt = sft_dir / "model_sft_split.pt"
            if not sft_ckpt.exists():
                run([py, str(SRC / "train_gen.py"), "--mode", "sft", "--group", "main",
                     "--run-id", f"seed{seed}_sft", "--seed", str(seed), "--device", "cuda"])
            if not (sft_dir / "eval_sft.json").exists():
                run([py, str(SRC / "evaluate_split.py"), "--checkpoint", str(sft_ckpt),
                     "--label", f"sft_seed{seed}", "--out", str(sft_dir / "eval_sft.json"),
                     "--out-generations", str(sft_dir / "eval_generations.jsonl"), "--device", "cuda"])
            grpo_dir = RESULTS / "main" / f"seed{seed}_official"
            grpo_ckpt = grpo_dir / "model_grpo_split.pt"
            if not grpo_ckpt.exists():
                run([py, str(SRC / "train_gen.py"), "--mode", "grpo", "--group", "main",
                     "--run-id", f"seed{seed}_official", "--seed", str(seed), "--device", "cuda",
                     "--reward", "official", "--sft-checkpoint", str(sft_ckpt)])
            if not (grpo_dir / "eval_grpo.json").exists():
                run([py, str(SRC / "evaluate_split.py"), "--checkpoint", str(grpo_ckpt),
                     "--label", f"grpo_{'official'}_seed{seed}", "--out", str(grpo_dir / "eval_grpo.json"),
                     "--out-generations", str(grpo_dir / "eval_generations.jsonl"), "--device", "cuda"])
    else:
        from concurrent.futures import ThreadPoolExecutor

        def run_one(job):
            variant, seed = job
            sft_ckpt = RESULTS / "main" / f"seed{seed}_sft" / "model_sft_split.pt"
            if not sft_ckpt.exists():
                raise SystemExit(f"missing SFT checkpoint: {sft_ckpt}")
            gdir = RESULTS / "extension" / f"{variant}_seed{seed}"
            gckpt = gdir / "model_grpo_split.pt"
            if not gckpt.exists():
                run([py, str(SRC / "train_gen.py"), "--mode", "grpo", "--group", "extension",
                     "--run-id", f"{variant}_seed{seed}", "--seed", str(seed), "--device", "cuda",
                     "--reward", variant, "--sft-checkpoint", str(sft_ckpt)])
            if not (gdir / "eval_grpo.json").exists():
                run([py, str(SRC / "evaluate_split.py"), "--checkpoint", str(gckpt),
                     "--label", f"grpo_{variant}_seed{seed}", "--out", str(gdir / "eval_grpo.json"),
                     "--out-generations", str(gdir / "eval_generations.jsonl"), "--device", "cuda"])

        jobs = [(variant, seed) for variant in VARIANTS for seed in EXT_SEEDS]
        print("extension jobs (2 workers):", jobs, flush=True)
        # GPU メモリに余裕があるため 2 本並列で実行して時間短縮（各ジョブは別ディレクトリに出力）
        with ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(run_one, jobs))
    print("ALL DONE", args.stage, flush=True)


if __name__ == "__main__":
    main()
