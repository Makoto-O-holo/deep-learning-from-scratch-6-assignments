import json, re
from pathlib import Path
RES = Path("experiments/experiment2/results")
INT_RE = re.compile(r"-?\d+")
for seed in [20261217, 20261218]:
    p = RES/"extension"/f"format_only_seed{seed}"/"eval_generations.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    print("=== seed", seed)
    weird = []
    for r in rows:
        txt = r["response"]
        nums = INT_RE.findall(txt)
        if len(nums) > 1 or (txt.strip() != "".join(txt.split())) or len(txt) > 4:
            weird.append(r)
    print("weird count", len(weird))
    for r in weird[:8]:
        print(json.dumps({"set":r["set"],"run_type":r["run_type"],"seed":r["seed"],"instruction":r["instruction"],"answer":r["answer"],"response":r["response"],"correct":r["correct"],"has_integer":r["has_integer"]}, ensure_ascii=False))
    # also show one sampled correct and one sampled wrong with reward=1
    sw = [r for r in rows if r["run_type"]!="greedy" and r["has_integer"] and not r["correct"]]
    print("sample wrong with int", len(sw), "example", {k:sw[0][k] for k in ["set","run_type","seed","instruction","answer","response","correct","has_integer"]} if sw else None)
