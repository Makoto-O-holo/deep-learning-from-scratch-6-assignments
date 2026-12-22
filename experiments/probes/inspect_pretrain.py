import json
rows=[json.loads(l) for l in open(r"experiments/results/group1/main_20261217/generations_pretrain.jsonl",encoding="utf-8")]
for s in ["addition_in81","addition_ood"]:
    g=[r for r in rows if r["set"]==s and r["run_type"]=="greedy"]
    corr=[r for r in g if r["correct"]]
    print(s,"greedy correct:",[(r["instruction"],r["response"]) for r in corr])
    print(" nonempty greedy:",[(r["instruction"],repr(r["response"][:40])) for r in g if r["response"].strip()][:12])
    s0=[r for r in rows if r["set"]==s and r["run_type"]=="sample_seed20261217"]
    print(" sampled0 nonempty:",[(r["instruction"],repr(r["response"][:30]),r["pred"]) for r in s0 if r["response"].strip()][:8])
for s in ["code_in_output14","code_in_sampled60","code_template_ood","code_ood"]:
    g=[r for r in rows if r["set"]==s and r["run_type"]=="greedy"]
    print(s,"greedy valid",sum(r["syntax_valid"] for r in g),"empty",sum(r["empty"] for r in g),"eos",sum(r["hit_eos"] for r in g),"of",len(g))
    print("  examples:",[(r["instruction"][:30],repr(r["response"][:50])) for r in g[:4]])
