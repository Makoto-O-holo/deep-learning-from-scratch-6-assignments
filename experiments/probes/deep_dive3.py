import json
ident={x["id"]:x["target_identifier"] for x in json.load(open("experiments/data/code_ood.json",encoding="utf-8"))}
for m in ["pretrain","sft","grpo"]:
    rows=[json.loads(l) for l in open(f"experiments/results/group1/main_20261217/generations_{m}.jsonl",encoding="utf-8")]
    g=[r for r in rows if r["set"]=="code_ood" and r["run_type"]=="greedy"]
    print("==",m)
    for r in g:
        ident_hit=ident[r["id"]].lower() in r["response"].lower()
        print(f"  {ident[r['id']]:24s} valid={r['syntax_valid']!s:5s} ident={ident_hit!s:5s} resp={r['response'][:95]!r}")
