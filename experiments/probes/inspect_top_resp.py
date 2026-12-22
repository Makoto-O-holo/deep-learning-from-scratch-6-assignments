import json
from pathlib import Path
s = json.loads(Path("experiments/experiment2/results/summary_experiment2.json").read_text(encoding="utf-8"))
for seed in ["20261217","20261218"]:
    r = s["extension"]["format_only"][seed]
    print(seed, r["train66_greedy_top_responses"], r["eval15_greedy_top_responses"], r["train66_greedy_unique_responses"], r["eval15_greedy_unique_responses"])
