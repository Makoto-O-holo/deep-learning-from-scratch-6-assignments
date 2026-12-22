import json, collections
for m in ["sft"]:
    rows=[json.loads(l) for l in open(rf"experiments/results/group1/main_20261217/generations_{m}.jsonl",encoding="utf-8")]
    g=[r for r in rows if r["set"]=="addition_in81" and r["run_type"]=="greedy"]
    print(m,"in81 greedy correct",sum(r["correct"] for r in g),"/81; strict",sum(r["strict_exact"] for r in g),"eos",sum(r["hit_eos"] for r in g))
    print(" wrong examples:",[(r["instruction"],repr(r["response"][:50]),r["pred"],r["answer"]) for r in g if not r["correct"]][:15])
    print(" responses kinds:",collections.Counter(("empty" if not r["response"].strip() else ("int" if r["pred"] is not None else "other")) for r in g))
    for s in ["addition_ood"]:
        g=[r for r in rows if r["set"]==s and r["run_type"]=="greedy"]
        print(s,"greedy correct",sum(r["correct"] for r in g),"/",len(g),"integer resp",sum(r["pred"] is not None for r in g),"eos",sum(r["hit_eos"] for r in g))
        print(" examples:",[(r["instruction"],repr(r["response"][:40]),r["pred"],r["answer"]) for r in g[:12]])
    for s in ["code_in_output14","code_in_sampled60","code_template_ood","code_ood"]:
        g=[r for r in rows if r["set"]==s and r["run_type"]=="greedy"]
        print(s,"greedy valid",sum(r["syntax_valid"] for r in g),"empty",sum(r["empty"] for r in g),"eos",sum(r["hit_eos"] for r in g),"exact",sum(r["exact_match"] for r in g),"of",len(g))
        print("  valid ex:",[(r["instruction"][:35],repr(r["response"][:70])) for r in g if r["syntax_valid"]][:3])
        print("  invalid ex:",[(r["instruction"][:35],repr(r["response"][:70])) for r in g if not r["syntax_valid"]][:4])
