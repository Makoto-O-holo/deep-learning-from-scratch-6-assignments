"""追加の補助分析（構文正答が「指示への追従」を意味するか）。

- code_ood: 対象関数名 identifier が応答に含まれるか（指示追従の代理指標）
- code_template_ood / code_in_output14: 対象語（または参照の print 引数）が応答に含まれるか
- 学習内 code_in_sampled60: 参照応答の最初の def/関数名と一致するかを確認
結果は run_dir/extra_metrics.json に保存。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODELS = ["pretrain", "sft", "grpo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = C.ROOT / run_dir
    data = {k: C.read_json(C.DATA_DIR / f) for k, f in {
        "code_ood": "code_ood.json", "code_template_ood": "code_template_ood.json",
        "code_in_output14": "code_in_output14.json", "code_in_sampled60": "code_in_sampled60.json",
    }.items()}
    out = {}
    for m in MODELS:
        rows = [json.loads(l) for l in open(run_dir / f"generations_{m}.jsonl", encoding="utf-8")]
        out[m] = {}
        # code_ood: identifier inclusion
        ident = {x["id"]: x["target_identifier"] for x in data["code_ood"]}
        for rt_label, pred in [("greedy", lambda r: r["run_type"] == "greedy"), ("sampled", lambda r: r["run_type"] != "greedy")]:
            sub = [r for r in rows if r["set"] == "code_ood" and pred(r)]
            ident_hit = [ident[r["id"]].lower() in r["response"].lower() for r in sub]
            valid = [r["syntax_valid"] for r in sub]
            valid_and_ident = [a and b for a, b in zip(valid, ident_hit)]
            out[m][f"code_ood_{rt_label}"] = {
                "n": len(sub), "syntax_valid": sum(valid), "identifier_mentioned": sum(ident_hit),
                "syntax_valid_and_identifier_mentioned": sum(valid_and_ident),
                "identifier_mentioned_rate": sum(ident_hit) / len(sub),
                "syntax_valid_and_identifier_rate": sum(valid_and_ident) / len(sub),
            }
        # template ood: target word in response
        tw = {x["id"]: x["target_word"] for x in data["code_template_ood"]}
        for rt_label, pred in [("greedy", lambda r: r["run_type"] == "greedy"), ("sampled", lambda r: r["run_type"] != "greedy")]:
            sub = [r for r in rows if r["set"] == "code_template_ood" and pred(r)]
            hit = [tw[r["id"]].lower() in r["response"].lower() for r in sub]
            out[m][f"code_template_ood_{rt_label}"] = {
                "n": len(sub), "target_word_mentioned": sum(hit), "target_word_rate": sum(hit) / len(sub),
                "syntax_valid": sum(r["syntax_valid"] for r in sub),
            }
        # output14: expected literal (reference print arg) in response
        word14 = {}
        for x in data["code_in_output14"]:
            mm = re.search(r"print\('([^']+)'\)", x["reference_response"])
            word14[x["id"]] = mm.group(1) if mm else None
        for rt_label, pred in [("greedy", lambda r: r["run_type"] == "greedy"), ("sampled", lambda r: r["run_type"] != "greedy")]:
            sub = [r for r in rows if r["set"] == "code_in_output14" and pred(r)]
            hit = [word14[r["id"]].lower() in r["response"].lower() for r in sub]
            exact = [r["exact_match"] for r in sub]
            out[m][f"code_in_output14_{rt_label}"] = {
                "n": len(sub), "expected_word_mentioned": sum(hit), "expected_word_rate": sum(hit) / len(sub),
                "exact_match": sum(exact), "exact_match_rate": sum(exact) / len(sub),
            }
    C.write_json(run_dir / "extra_metrics.json", out)
    for m in MODELS:
        print(f"== {m} ==")
        for k, v in out[m].items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
