import json
s=json.load(open("experiments/experiment2/results/summary_experiment2.json",encoding="utf-8"))
for v in ["official","strict","format_only"]:
    print("==",v,"agg", {k:(round(x["mean"],3),round(x["sd"],3)) for k,x in s["extension"][v]["_aggregate"].items() if isinstance(x,dict)})
    for seed in ["20261217","20261218"]:
        r=s["extension"][v][seed]
        print("  ",seed,"reward50",round(r["reward_last50_mean"],3),"true50",round(r["rollout_accuracy_last50_mean"],3),"top eval15",r["eval15_greedy_top_responses"],"unique eval",r["eval15_greedy_unique_responses"],"top train",r["train66_greedy_top_responses"][:2],"hit",r["max_tokens_hit_total"],"maxlen",r["max_response_tokens"])
