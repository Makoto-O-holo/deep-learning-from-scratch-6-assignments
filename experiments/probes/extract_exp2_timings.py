import json
from pathlib import Path
RES = Path("experiments/experiment2/results")
def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
pilot = load(RES/"pilot/pilot_20iters/summary.json")
print("pilot", pilot["iters"], "iters", round(pilot["elapsed_sec"],2), "s; per iter", round(pilot["elapsed_sec"]/pilot["iters"],4), "s; 500 est s", round(pilot["elapsed_sec"]/pilot["iters"]*500,1), "min", round(pilot["elapsed_sec"]/pilot["iters"]*500/60,2))
for group, pattern in [("main", "main/seed*_sft/summary.json"), ("main_grpo", "main/seed*_official/summary.json"), ("ext", "extension/*_seed*/summary.json")]:
    print("===", group)
    vals=[]
    for p in sorted(RES.glob(pattern)):
        d = load(p)
        vals.append(d["elapsed_sec"])
        print(p.parent.name, d.get("reward_variant","sft"), round(d["elapsed_sec"],1), "s", "(", round(d["elapsed_sec"]/60,2), "min )")
    if vals: print("sum", round(sum(vals),1), "s", round(sum(vals)/60,2), "min; mean", round(sum(vals)/len(vals),1))
# totals
sft = [load(p)["elapsed_sec"] for p in RES.glob("main/seed*_sft/summary.json")]
grpo_main = [load(p)["elapsed_sec"] for p in RES.glob("main/seed*_official/summary.json")]
grpo_ext = [load(p)["elapsed_sec"] for p in RES.glob("extension/*_seed*/summary.json")]
print("TOTAL main train s", round(sum(sft)+sum(grpo_main),1), "min", round((sum(sft)+sum(grpo_main))/60,2))
print("TOTAL all train s", round(sum(sft)+sum(grpo_main)+sum(grpo_ext),1), "min", round((sum(sft)+sum(grpo_main)+sum(grpo_ext))/60,2))
print("GRPO main range min", round(min(grpo_main)/60,2), round(max(grpo_main)/60,2))
print("GRPO ext range min", round(min(grpo_ext)/60,2), round(max(grpo_ext)/60,2))
