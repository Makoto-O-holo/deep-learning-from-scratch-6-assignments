import json
from pathlib import Path
s = json.loads(Path("experiments/experiment2/results/summary_experiment2.json").read_text(encoding="utf-8"))
def compact(a):
    out={}
    for k,v in a.items():
        if isinstance(v,dict):
            out[k]={kk: (round(vv,4) if isinstance(vv,(int,float)) else vv) for kk,vv in v.items() if kk in ("mean","sd","min","max")}
        else: out[k]=v
    return out
for stage in ["sft","grpo_official"]:
    for setn in ["train66","eval15"]:
        print(stage, setn, compact(s["main_aggregate"][stage][setn]))
print("EXT")
for var in ["official","strict","format_only"]:
    print(var, compact(s["extension"][var]["_aggregate"]))
print("CURVES")
for seed,c in s["main_curves"].items():
    keys=["reward_last50_mean","rollout_accuracy_last50_mean","strict_rollout_last50_mean","integer_rate_mean_all","max_tokens_hit_total","max_response_tokens","initial_eval_greedy","final_eval_greedy"]
    print(seed, {k:(round(c[k],4) if isinstance(c.get(k),(int,float)) else c.get(k)) for k in keys if k in c})
print("curves keys", list(next(iter(s["main_curves"].values())).keys()))
print("RELEASED", json.dumps(s.get("released_on_eval15"), ensure_ascii=False))
print("EXT official per seed:", {k: (round(v["reward_last50_mean"],4), round(v["rollout_accuracy_last50_mean"],4)) for k,v in s["extension"]["official"].items() if k!="_aggregate"})
print("main per seed:", {seed: {k: round(r[k],2) if isinstance(r[k],(int,float)) else r[k] for k in ["delta_eval15_greedy_correct","delta_train66_greedy_correct","delta_eval15_loss","sft_elapsed_sec","grpo_elapsed_sec"]} for seed,r in s["main"].items()})
print("extension other keys", [k for k in s["extension"]["strict"] if k!="_aggregate"])
