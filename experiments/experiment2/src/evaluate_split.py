"""課題2: 学習済みチェックポイントを学習66問・評価15問で評価する。

- 貪欲法（温度0）と温度1.0×5シード（課題1と同じシード列）でバッチ生成
- 指標: 最後の整数一致（正答率）、厳密一致率、整数応答率、EOS率、平均生成トークン数、応答損失
- 出力: --out に summary JSON、--out-generations に全生成 JSONL
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "experiment2" / "src"))
sys.path.insert(0, str(ROOT))
import common as C  # noqa: E402
import train_gen as TG  # noqa: E402
from codebot.model import GPT  # noqa: E402
from codebot.tokenizer import BPETokenizer  # noqa: E402

SAMPLE_SEEDS = [20261217, 20261218, 20261219, 20261220, 20261221]


def summarize_run(items, responses, info):
    grades = [TG.grade_response(it["answer"], r) for it, r in zip(items, responses)]
    n = len(items)
    k = sum(g["correct"] for g in grades)
    lo, hi = C.wilson_interval(k, n)
    strict = sum(g["strict_exact"] for g in grades)
    has_int = sum(g["has_integer"] for g in grades)
    eos = sum(info["hit_eos"])
    return {
        "n": n, "correct": k, "accuracy": k / n, "wilson95_low": lo, "wilson95_high": hi,
        "strict_exact": strict, "strict_exact_rate": strict / n,
        "integer_response_rate": has_int / n,
        "eos_rate": eos / n,
        "mean_new_tokens": float(np.mean(info["n_new_tokens"])),
        "max_new_tokens_hit": int(info["max_new_tokens_hit"]),
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-generations", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split", default=str(TG.SPLIT_PATH))
    args = ap.parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    split = TG.load_split(Path(args.split))
    tok = BPETokenizer.load_from(str(C.TOKENIZER_PATH))
    model = GPT.load_from(str(ckpt), device=args.device)
    model.eval()
    sets = {"train66": split["train"], "eval15": split["eval"]}
    result = {
        "label": args.label, "checkpoint": str(ckpt.relative_to(ROOT)),
        "checkpoint_sha256": C.sha256_file(ckpt), "device": args.device,
        "torch_version": torch.__version__, "sample_seeds": SAMPLE_SEEDS, "sets": {},
    }
    rows = []
    t0 = time.time()
    for set_name, items in sets.items():
        prompts = [x["prompt"] for x in items]
        # --- 貪欲法 ---
        resp, info = TG.generate_groups_batched(model, tok, prompts, 1, 0.0, 16, None)
        greedy = summarize_run(items, resp, info)
        for it, r, eos, ntok in zip(items, resp, info["hit_eos"], info["n_new_tokens"]):
            g = TG.grade_response(it["answer"], r)
            rows.append({"model": args.label, "set": set_name, "run_type": "greedy", "seed": None,
                         "id": it["id"], "instruction": it["instruction"], "answer": it["answer"],
                         "response": r, "hit_eos": bool(eos), "n_new_tokens": int(ntok), **g})
        # --- 温度1.0 × 5シード ---
        per_seed = []
        for seed in SAMPLE_SEEDS:
            gen = torch.Generator(device=args.device if args.device != "cpu" else "cpu").manual_seed(seed)
            resp_s, info_s = TG.generate_groups_batched(model, tok, prompts, 1, 1.0, 16, gen)
            blk = summarize_run(items, resp_s, info_s)
            blk["seed"] = seed
            per_seed.append(blk)
            for it, r, eos, ntok in zip(items, resp_s, info_s["hit_eos"], info_s["n_new_tokens"]):
                g = TG.grade_response(it["answer"], r)
                rows.append({"model": args.label, "set": set_name, "run_type": f"sample_seed{seed}", "seed": seed,
                             "id": it["id"], "instruction": it["instruction"], "answer": it["answer"],
                             "response": r, "hit_eos": bool(eos), "n_new_tokens": int(ntok), **g})
        sampled = {"n_runs": len(per_seed), "seeds": SAMPLE_SEEDS, "per_seed": per_seed}
        for key in ["accuracy", "strict_exact_rate", "integer_response_rate", "eos_rate", "mean_new_tokens"]:
            vals = [b[key] for b in per_seed]
            m, sd = C.mean_std(vals)
            sampled[f"{key}_mean"] = m
            sampled[f"{key}_sd"] = sd
            sampled[f"{key}_min"] = float(min(vals))
            sampled[f"{key}_max"] = float(max(vals))
        pool_k = sum(b["correct"] for b in per_seed); pool_n = sum(b["n"] for b in per_seed)
        lo, hi = C.wilson_interval(pool_k, pool_n)
        sampled.update({"pooled_correct": pool_k, "pooled_total": pool_n, "pooled_accuracy": pool_k / pool_n,
                        "pooled_wilson95_low": lo, "pooled_wilson95_high": hi})
        # 問題単位の安定性（5シードで常に正解/変化/常に不正解）
        per_item = {}
        for r in rows:
            if r["set"] == set_name and r["run_type"] != "greedy":
                per_item.setdefault(r["id"], []).append(bool(r["correct"]))
        sampled["item_stability"] = {
            "n_items": len(per_item),
            "always_correct": sum(1 for v in per_item.values() if all(v)),
            "mixed": sum(1 for v in per_item.values() if any(v) and not all(v)),
            "never_correct": sum(1 for v in per_item.values() if not any(v)),
        }
        # --- 応答損失（教師強制、参照応答 = 正解の数字 + EOS）---
        loss_items = [{"id": x["id"], "prompt": x["prompt"], "response": str(x["answer"])} for x in items]
        loss_rows = C.response_token_losses(model, tok, loss_items)
        loss_summary = C.summarize_item_losses(loss_rows)
        result["sets"][set_name] = {"greedy": greedy, "sampled": sampled, "response_loss": loss_summary,
                                    "per_item_loss": loss_rows}
        print(f"[{args.label}] {set_name}: greedy={greedy['correct']}/{greedy['n']} ({greedy['accuracy']:.1%}) "
              f"sampled={sampled['accuracy_mean']:.1%}±{sampled['accuracy_sd']:.1%} "
              f"strict_g={greedy['strict_exact_rate']:.1%} eos_g={greedy['eos_rate']:.1%} "
              f"loss={loss_summary['pooled_nll_nats_per_token']:.3f} ({time.time()-t0:.1f}s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(out, result)
    with open(args.out_generations, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"saved {out} and {args.out_generations} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
