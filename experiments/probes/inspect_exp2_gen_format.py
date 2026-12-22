import json
from pathlib import Path
p = Path("experiments/experiment2/results/extension/format_only_seed20261217/eval_generations.jsonl")
lines = p.read_text(encoding="utf-8").splitlines()
print("lines", len(lines))
for l in lines[:3]:
    d = json.loads(l)
    print(d.keys())
    print(json.dumps(d, ensure_ascii=False)[:600])
print("--- summary.json main/extension/pilot ---")
for path in ["experiments/experiment2/results/pilot/pilot_20iters/summary.json",
             "experiments/experiment2/results/main/seed20261217_sft/summary.json",
             "experiments/experiment2/results/main/seed20261217_official/summary.json",
             "experiments/experiment2/results/extension/format_only_seed20261217/summary.json"]:
    print(path)
    print(json.dumps(json.loads(Path(path).read_text(encoding="utf-8")), ensure_ascii=False, indent=1)[:900])
