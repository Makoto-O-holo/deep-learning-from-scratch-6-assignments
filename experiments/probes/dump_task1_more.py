import json
from pathlib import Path
m = json.loads(Path("experiments/results/group1/main_20261217/metrics.json").read_text(encoding="utf-8"))
for model in ["pretrain","sft","grpo"]:
    d=m["models"][model]
    print("==", model)
    for st in ["addition_in81","addition_ood"]:
        g=d["addition"][st]["greedy"]
        print(st, {k: (round(v,4) if isinstance(v,float) else v) for k,v in g.items() if k in ("n","correct","accuracy","strict_exact_rate","integer_response_rate","eos_rate","mean_new_tokens")})
    for st in ["code_in_output14","code_in_sampled60","code_template_ood","code_ood"]:
        g=d["code"][st]["greedy"]
        print(st, {k: (round(v,4) if isinstance(v,float) else v) for k,v in g.items() if k in ("n","syntax_valid","syntax_valid_rate","exact_match_rate","empty_rate","mean_new_tokens","eos_rate")})
# ood categories addition
for model in ["pretrain","sft","grpo"]:
    d=m["models"][model]["addition"]["addition_ood"]
    print("ood cats", model, list(d.keys()))
    for k,v in d.items():
        if isinstance(v,dict) and "greedy" in v:
            print("  ",k, v["greedy"].get("correct"), "/", v["greedy"].get("n"))
