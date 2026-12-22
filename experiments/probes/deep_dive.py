import json, collections
base=r"experiments/results/group1/main_20261217/generations_%s.jsonl"
R={m:[json.loads(l) for l in open(base%m,encoding="utf-8")] for m in ["pretrain","sft","grpo"]}
def g(m,s="addition_in81"): return {r["id"]:r for r in R[m] if r["set"]==s and r["run_type"]=="greedy"}
Smap=g("sft"); Gmap=g("grpo")
sft_ok={i for i in Smap if Smap[i]["correct"]}; grpo_ok={i for i in Gmap if Gmap[i]["correct"]}
print("in81: SFT ok",len(sft_ok),"GRPO ok",len(grpo_ok),"both ok",len(sft_ok&grpo_ok),"SFT ok & GRPO wrong",len(sft_ok-grpo_ok),"SFT wrong & GRPO ok",len(grpo_ok-sft_ok))
print("SFT wrong & GRPO still wrong:",sorted((Smap[i]["instruction"],Smap[i]["response"],Gmap[i]["response"],Smap[i]["answer"]) for i in (set(Smap)-sft_ok)&(set(Gmap)-grpo_ok)))
print("GRPO wrong list:",sorted((Gmap[i]["instruction"],Gmap[i]["response"],Gmap[i]["answer"]) for i in Gmap if not Gmap[i]["correct"]))
print("SFT->GRPO newly broken:",[(i,Smap[i]["instruction"],Smap[i]["response"],Gmap[i]["response"],Smap[i]["answer"]) for i in sorted(sft_ok-grpo_ok)])
# sampled stability: which items wrong across all seeds?
for m in ["sft","grpo"]:
    rows=[r for r in R[m] if r["set"]=="addition_in81" and r["run_type"]!="greedy"]
    per=collections.defaultdict(list)
    for r in rows: per[r["id"]].append((r["seed"],r["response"],r["correct"]))
    always_wrong=[(k,v[0][1],len({x[1] for x in v})) for k,v in per.items() if not any(x[2] for x in v)]
    always_ok=[k for k,v in per.items() if all(x[2] for x in v)]
    mixed=[(k,[x[1] for x in v]) for k,v in per.items() if any(x[2] for x in v) and not all(x[2] for x in v)]
    print(m,"sampled always_ok",len(always_ok),"always_wrong",len(always_wrong),"mixed",len(mixed),"always_wrong examples",always_wrong[:6],"mixed",mixed[:5])
# OOD response value pattern: number matches first operand or second etc
for m in ["sft","grpo"]:
    gg=g(m,"addition_ood")
    eq_a=sum(1 for r in gg.values() if r["pred"]==r["id"].split("_")[-1] and False)
    rows=[r for r in gg.values()]
    print(m,"OOD responses:",[(r["instruction"],r["response"]) for r in rows][:33])
# code_ood: which prompts valid for SFT vs GRPO vs pretrain; identifier mentions
for m in ["pretrain","sft","grpo"]:
    rows=[r for r in R[m] if r["set"]=="code_ood" and r["run_type"]=="greedy"]
    print(m,"code_ood greedy valid ids:",[r["id"].split("_",2)[-1] for r in rows if r["syntax_valid"]])
# output14 sampled pretrain which valid & EOS vs max
rows=[r for r in R["pretrain"] if r["set"]=="code_in_output14" and r["run_type"]!="greedy"]
print("pretrain output14 sampled valid by seed:",collections.Counter(r["seed"] for r in rows if r["syntax_valid"]))
print("pretrain output14 sampled hit_eos:",collections.Counter((r["seed"],r["hit_eos"]) for r in rows))
# exact match sampled for SFT/GRPO code_in_sampled60
for m in ["sft","grpo"]:
    rows=[r for r in R[m] if r["set"]=="code_in_sampled60" and r["run_type"]!="greedy"]
    print(m,"sampled60 exact",sum(r["exact_match"] for r in rows),"/",len(rows),"valid",sum(r["syntax_valid"] for r in rows))

