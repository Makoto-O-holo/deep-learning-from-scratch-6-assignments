import json
from pathlib import Path
m = json.loads(Path("experiments/results/group1/main_20261217/metrics.json").read_text(encoding="utf-8"))
for model in ["pretrain","sft","grpo"]:
    print(model, m["models"][model]["addition"]["addition_ood"]["by_category"])
# sampled variability per seed maybe
for model in ["sft","grpo"]:
    s=m["models"][model]["addition"]["addition_in81"]["sampled"]
    print(model, "per_seed", s.get("per_seed"))
