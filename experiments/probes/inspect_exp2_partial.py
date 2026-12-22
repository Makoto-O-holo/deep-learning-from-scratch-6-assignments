import json, glob
for p in sorted(glob.glob(r"experiments/experiment2/results/main/*/eval_*.json")):
    d=json.load(open(p,encoding="utf-8"))
    tr=d["sets"]["train66"]; ev=d["sets"]["eval15"]
    print(p.split("results")[-1], "greedy train",tr["greedy"]["correct"],"/66","eval",ev["greedy"]["correct"],"/15","sampled eval",round(ev["sampled"]["accuracy_mean"]*100,1),"+/-",round(ev["sampled"]["accuracy_sd"]*100,1),"loss eval",round(ev["response_loss"]["pooled_nll_nats_per_token"],3))
for p in sorted(glob.glob(r"experiments/experiment2/results/main/*/summary.json")):
    d=json.load(open(p,encoding="utf-8")); print(p.split("results")[-1], d.get("elapsed_sec"), d.get("final_eval_greedy"))
