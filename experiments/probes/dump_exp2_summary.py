import json
from pathlib import Path
s = json.loads(Path("experiments/experiment2/results/summary_experiment2.json").read_text(encoding="utf-8"))
print("seeds", s["seeds"], "variants", s["variants"])
for stage in ["sft","grpo_official"]:
    print("===", stage)
    for setn in ["train66","eval15"]:
        a = s["main_aggregate"][stage][setn]
        print("--", setn)
        for k,v in a.items():
            if isinstance(v, dict):
                print("  ", k, {kk: (round(vv,4) if isinstance(vv,(int,float)) else vv) for kk,vv in v.items() if kk not in ("per_seed",)})
            else:
                print("  ", k, v)
print("=== extension aggregates")
for var in ["official","strict","format_only"]:
    a = s["extension"][var]["_aggregate"]
    print("--", var)
    for k,v in a.items():
        if isinstance(v,dict):
            print("  ",k, {kk: (round(vv,4) if isinstance(vv,(int,float)) else vv) for kk,vv in v.items() if kk not in ("per_seed",)})
        else: print("  ",k,v)
print("=== main per seed")
for seed, r in s["main"].items():
    print(seed, "sft", r["sft"]["train66"]["greedy"], r["sft"]["eval15"]["greedy"], "grpo", r["grpo_official"]["train66"]["greedy"], r["grpo_official"]["eval15"]["greedy"], "delta", r["delta_eval15_greedy_correct"], "sft_t", round(r["sft_elapsed_sec"],1), "grpo_t", round(r["grpo_elapsed_sec"],1))
print("=== main curves keys")
for seed,c in s["main_curves"].items():
    print(seed, {k:(round(v,3) if isinstance(v,(int,float)) else v) for k,v in c.items() if k not in ("eval_history",)})
print("=== released")
print(json.dumps(s.get("released_on_eval15"), ensure_ascii=False, indent=1))
print("=== top keys", list(s.keys()))
