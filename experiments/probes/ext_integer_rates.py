import json
from pathlib import Path
RES = Path("experiments/experiment2/results")
for variant in ["official","strict","format_only"]:
    for seed in [20261217,20261218]:
        base = RES/("main" if variant=="official" else "extension")/f"seed{seed}_{'official' if variant=='official' else variant}" if variant=="official" else RES/"extension"/f"{variant}_seed{seed}"
        p = base/"eval_generations.jsonl"
        rows=[json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
        vals=[]
        for setn in ["train66","eval15"]:
            g=[r for r in rows if r["set"]==setn and r["run_type"]=="greedy"]
            vals.append(f"{setn} int={sum(r['has_integer'] for r in g)}/{len(g)} strict={sum(r['strict_exact'] for r in g)}/{len(g)} acc={sum(r['correct'] for r in g)}/{len(g)}")
        print(variant, seed, "|", " | ".join(vals))
