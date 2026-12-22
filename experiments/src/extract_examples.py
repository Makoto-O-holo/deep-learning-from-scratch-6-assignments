"""generations_*.jsonl から考察用の代表例・失敗例を抽出する。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODELS = ["pretrain", "sft", "grpo"]


def load_rows(run_dir: Path, model: str):
    rows = []
    with open(run_dir / f"generations_{model}.jsonl", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = C.ROOT / run_dir
    all_rows = {m: load_rows(run_dir, m) for m in MODELS}
    out = {}
    for m in MODELS:
        rows = all_rows[m]
        out[m] = {}
        for s in ["addition_in81", "addition_ood"]:
            greedy = [r for r in rows if r["set"] == s and r["run_type"] == "greedy"]
            sampled0 = [r for r in rows if r["set"] == s and r["run_type"] == "sample_seed20261217"]
            out[m][s] = {
                "greedy_wrong": [{"instruction": r["instruction"], "response": r["response"], "pred": r["pred"], "answer": r["answer"]} for r in greedy if not r["correct"]],
                "greedy_correct_examples": [{"instruction": r["instruction"], "response": r["response"], "answer": r["answer"]} for r in greedy if r["correct"]][:3],
                "sampled_wrong_examples": [{"instruction": r["instruction"], "response": r["response"], "pred": r["pred"], "answer": r["answer"]} for r in sampled0 if not r["correct"]][:10],
                "response_kind_counts_greedy": _response_kinds(greedy),
                "response_kind_counts_sampled0": _response_kinds(sampled0),
            }
        for s in ["code_in_output14", "code_in_sampled60", "code_template_ood", "code_ood"]:
            greedy = [r for r in rows if r["set"] == s and r["run_type"] == "greedy"]
            sampled0 = [r for r in rows if r["set"] == s and r["run_type"] == "sample_seed20261217"]
            out[m][s] = {
                "greedy_valid_examples": [{"instruction": r["instruction"], "response": r["response"]} for r in greedy if r["syntax_valid"]][:3],
                "greedy_invalid_examples": [{"instruction": r["instruction"], "response": r["response"], "empty": r["empty"]} for r in greedy if not r["syntax_valid"]][:8],
                "sampled_valid_rate_decode": _code_kinds(sampled0),
                "greedy_kinds": _code_kinds(greedy),
            }
    C.write_json(run_dir / "examples.json", out)

    # コンソール概要
    for m in MODELS:
        print(f"\n######## {m} ########")
        for s in ["addition_in81", "addition_ood"]:
            d = out[m][s]
            print(f"[{s}] greedy wrong={len(d['greedy_wrong'])} kinds={d['response_kind_counts_greedy']} sampled0 kinds={d['response_kind_counts_sampled0']}")
            for ex in d["greedy_wrong"][:6]:
                print("   WRONG", ex)
            for ex in d["sampled_wrong_examples"][:4]:
                print("   S-WRONG", ex)
        for s in ["code_in_output14", "code_in_sampled60", "code_template_ood", "code_ood"]:
            d = out[m][s]
            print(f"[{s}] greedy kinds={d['greedy_kinds']} sampled0 kinds={d['sampled_valid_rate_decode']}")
            for ex in d["greedy_invalid_examples"][:3]:
                print("   INVALID", repr(ex["instruction"]), "->", repr(ex["response"][:120]))
            for ex in d["greedy_valid_examples"][:2]:
                print("   VALID", repr(ex["instruction"]), "->", repr(ex["response"][:160]))


def _response_kinds(rows):
    kinds = {"empty": 0, "int_only": 0, "has_int_other_text": 0, "no_int": 0, "hit_max": 0}
    for r in rows:
        resp = r["response"]
        if resp.strip() == "":
            kinds["empty"] += 1
        elif resp.strip().lstrip("-").isdigit():
            kinds["int_only"] += 1
        elif r.get("pred") is not None:
            kinds["has_int_other_text"] += 1
        else:
            kinds["no_int"] += 1
        if r["stopped_by"] == "max_new_tokens":
            kinds["hit_max"] += 1
    return kinds


def _code_kinds(rows):
    kinds = {"valid": 0, "invalid_nonempty": 0, "empty": 0, "fenced": 0, "hit_eos": 0, "hit_max": 0}
    for r in rows:
        if r["empty"]:
            kinds["empty"] += 1
        elif r["syntax_valid"]:
            kinds["valid"] += 1
        else:
            kinds["invalid_nonempty"] += 1
        kinds["fenced"] += int(r["fenced"])
        kinds["hit_eos"] += int(r["hit_eos"])
        kinds["hit_max"] += int(r["stopped_by"] == "max_new_tokens")
    return kinds


if __name__ == "__main__":
    main()
