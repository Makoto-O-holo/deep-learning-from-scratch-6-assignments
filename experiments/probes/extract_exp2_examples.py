import json, collections
from pathlib import Path
RES = Path("experiments/experiment2/results")
split = json.loads(Path("experiments/experiment2/data/split.json").read_text(encoding="utf-8"))
prompt_map = {x["instruction"]: x["prompt"] for x in split["train"] + split["eval"]}
for seed in [20261217, 20261218]:
    p = RES/"extension"/f"format_only_seed{seed}"/"eval_generations.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    print("=== format_only seed", seed, "===")
    for setn in ["train66","eval15"]:
        g = [r for r in rows if r["set"]==setn and r["run_type"]=="greedy"]
        c = collections.Counter(r["response"] for r in g)
        print(setn, "greedy n", len(g), "top", c.most_common(5), "unique", len(c), "correct", sum(r["correct"] for r in g), "has_int", sum(r["has_integer"] for r in g))
    # show 4 concrete examples greedy (2 train, 2 eval), prefer wrong with has_integer
    for setn in ["train66","eval15"]:
        g = [r for r in rows if r["set"]==setn and r["run_type"]=="greedy"]
        wrong = [r for r in g if r["correct"] is False][:2]
        for r in wrong:
            print("EXAMPLE", setn, json.dumps({"instruction":r["instruction"],"answer":r["answer"],"response":r["response"],"run_type":r["run_type"],"seed":r["seed"],"correct":r["correct"],"has_integer":r["has_integer"],"strict_exact":r["strict_exact"]}, ensure_ascii=False))
            print("PROMPT_REPR", repr(prompt_map[r["instruction"]]))
    # sampled examples with possibly multiple numbers
    samp = [r for r in rows if r["run_type"]!="greedy"]
    multi = [r for r in samp if r["response"] != r["response"].strip() or len(r["response"])>4]
    print("sampled len", len(samp), "longest", sorted([(len(r["response"]), r["response"]) for r in samp], reverse=True)[:5])
