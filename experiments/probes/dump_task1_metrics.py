import json
from pathlib import Path
m = json.loads(Path("experiments/results/group1/main_20261217/metrics.json").read_text(encoding="utf-8"))
ex = json.loads(Path("experiments/results/group1/main_20261217/extra_metrics.json").read_text(encoding="utf-8"))
print("keys", list(m.keys()))
for model in ["pretrain","sft","grpo"]:
    d=m["models"][model]
    print("===",model)
    print("tiny", {k:round(v,4) if isinstance(v,float) else v for k,v in d["tinycodes_loss"].items() if k in ("nll_nats_per_token","ppl")})
    print("addition keys", list(d["addition"].keys()))
    for st in ["addition_in81","addition_ood"]:
        a=d["addition"][st]
        print(st, "greedy", a["greedy"]["correct"],"/",a["greedy"]["n"], round(a["greedy"]["accuracy"],4), "sampled", round(a["sampled"]["accuracy_mean"],4), "±", round(a["sampled"]["accuracy_sd"],4), "strict", round(a["sampled"]["strict_exact_rate_mean"],4), "int", round(a["sampled"]["integer_response_rate_mean"],4))
    print("loss_sets keys", list(d["loss_sets"].keys()))
    for k,v in d["loss_sets"].items():
        print("  loss", k, round(v["pooled_nll_nats_per_token"],3))
    print("code keys", list(d["code"].keys()))
    for st in d["code"]:
        g=d["code"][st]["greedy"]
        print("  code", st, {kk: (round(vv,4) if isinstance(vv,float) else vv) for kk,vv in g.items() if kk in ("n","syntax_valid","syntax_valid_rate","exact_match_rate","empty_rate","correct","correct_rate")})
print("extra keys", list(ex.keys()))
for model in ["pretrain","sft","grpo"]:
    print("extra", model, ex.get(model))
