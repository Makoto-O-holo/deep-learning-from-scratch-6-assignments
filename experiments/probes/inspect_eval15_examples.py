import json
for label,path in [("SFT","experiments/experiment2/results/main/seed20261217_sft/eval_generations.jsonl"),("GRPO","experiments/experiment2/results/main/seed20261217_official/eval_generations.jsonl")]:
    rows=[json.loads(l) for l in open(path,encoding="utf-8")]
    g=[r for r in rows if r["set"]=="eval15" and r["run_type"]=="greedy"]
    print(label,"eval15 greedy:",[(r["instruction"],r["answer"],r["response"],r["correct"]) for r in g])
    s=[r for r in rows if r["set"]=="eval15" and r["run_type"]!="greedy"]
    import collections
    print("  sampled responses:",collections.Counter(r["response"] for r in s).most_common(8))
