import json
from pathlib import Path
for model in ["pretrain","sft","grpo"]:
    p = Path(f"experiments/results/group1/main_20261217/generations_{model}.jsonl")
    rows=[json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    print("==", model, "n", len(rows), "keys", list(rows[0].keys()))
    for r in rows:
        if r.get("set")=="code_ood" and r.get("run_type")=="greedy" and r.get("instruction","").startswith("write a function kebab_to_snake"):
            print("kebab:", repr(r.get("response","")[:180]))
        if r.get("set")=="code_template_ood" and r.get("run_type")=="greedy" and r.get("instruction")=="output jazz":
            print("output jazz:", repr(r.get("response","")[:120]))
