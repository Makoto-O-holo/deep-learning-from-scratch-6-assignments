import json
from pathlib import Path
s = json.loads(Path("experiments/experiment2/results/summary_experiment2.json").read_text(encoding="utf-8"))
def walk(x, prefix="", depth=0, maxd=3):
    if isinstance(x, dict):
        for k,v in x.items():
            t = type(v).__name__
            if isinstance(v,(dict,list)) and depth<maxd:
                print("  "*depth + f"{k}: {t} len={len(v)}")
                walk(v, prefix+"."+k, depth+1, maxd)
            else:
                val = v if not isinstance(v,(dict,list)) else f"{t} len={len(v)}"
                print("  "*depth + f"{k}: {val}")
walk(s)
