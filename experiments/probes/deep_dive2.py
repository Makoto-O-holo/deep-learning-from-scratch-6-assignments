import json, collections
base=r"experiments/results/group1/main_20261217/generations_%s.jsonl"
R={m:[json.loads(l) for l in open(base%m,encoding="utf-8")] for m in ["pretrain","sft","grpo"]}
for m in ["sft","grpo"]:
    g=[r for r in R[m] if r["set"]=="addition_in81" and r["run_type"]=="greedy"]
    diffs=collections.Counter(r["pred"]-r["answer"] for r in g if not r["correct"])
    print(m,"in81 greedy err diff pred-answer:",sorted(diffs.items()))
    o=[r for r in R[m] if r["set"]=="addition_ood" and r["run_type"]=="greedy"]
    diffs=collections.Counter(r["pred"]-r["answer"] for r in o if r["pred"] is not None and r["pred"]!=r["answer"])
    print(m,"ood greedy err diff:",sorted(diffs.items()))
    print(m,"template ood greedy:",[(r["instruction"],r["response"]) for r in R[m] if r["set"]=="code_template_ood" and r["run_type"]=="greedy"])
    sm=[r for r in R[m] if r["set"]=="code_template_ood" and r["run_type"]!="greedy"]
    print(m,"template ood sampled unique responses:",collections.Counter(r["response"] for r in sm))
    # code ood identifier-mentions
    for r in R[m]:
        if r["set"]=="code_ood" and r["run_type"]=="greedy":
            ident=r["id"].split("_",2)[-1]
            if ident.lower() in r["response"].lower() or r["syntax_valid"]:
                pass
    print(m,"code_ood greedy:",[(r["id"].split("_",2)[-1],"valid="+str(r["syntax_valid"]),repr(r["response"][:90])) for r in R[m] if r["set"]=="code_ood" and r["run_type"]=="greedy"][:12])
# pretrain output14 sampled valid responses
print("pretrain output14 sampled valid:",[(r["seed"],r["instruction"],repr(r["response"])) for r in R["pretrain"] if r["set"]=="code_in_output14" and r["run_type"]!="greedy" and r["syntax_valid"]][:10])
# SFT code_ood responses containing identifier
for m in ["sft","grpo"]:
    print(m,"identifier mentions:",[(r["id"].split("_",2)[-1],repr(r["response"][:120])) for r in R[m] if r["set"]=="code_ood" and r["run_type"]=="greedy" and r["id"].split("_",2)[-1].lower() in r["response"].lower()])
