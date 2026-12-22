import json
s=json.load(open("experiments/experiment2/results/summary_experiment2.json",encoding="utf-8"))
print("main agg keys", list(s["main_aggregate"]["sft"]["eval15"].keys()))
for st in ["sft","grpo_official"]:
    for sn in ["train66","eval15"]:
        a=s["main_aggregate"][st][sn]
        print(st,sn,{k:(round(v["mean"],3),round(v["sd"],3)) for k,v in a.items() if isinstance(v,dict)})
for seed,c in s["main_curves"].items():
    print(seed,"reward50",round(c["reward_last50_mean"],3),"rollout50",round(c["rollout_accuracy_last50_mean"],3),"strict50",round(c["strict_rollout_last50_mean"],3),"intRate",round(c["integer_rate_mean_all"],3),"hit",c["max_tokens_hit_total"],"maxlen",c["max_response_tokens"],"lossfirst/last",round(c["loss_mean_first50"],3),round(c["loss_mean_last50"],3))
    print("  hist first/last",c["eval_history"][0],c["eval_history"][-1])
print("released",s["released_on_eval15"])
