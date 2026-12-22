"""課題2: 足し算 81 問（1..9 x 1..9）を学習用 66 問・評価用 15 問に分割する。

分割方針:
- 答えの値（和）ごとに層化する。和 2 と 18 は問題が 1 問しかないため学習側に残す。
- 和 3..17 の 15 個の和それぞれについて、無作為に 1 問を評価用に選ぶ（シード 20261217、学習前に固定）。
- これにより学習側にはすべての答え 2..18 が残り、評価側は「答えの値は学習で見たことがあるが、
  その問題（プロンプト）自体は一度も学習していない」15 問になる。
- 和 3..9（繰り上がりなし）7 問・和 10..17（繰り上がりあり）8 問が評価に含まれ、構造も偏らない。
出力: experiments/experiment2/data/split.json
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
import common as C  # noqa: E402

SPLIT_SEED = 20261217
OUT = ROOT / "experiments" / "experiment2" / "data" / "split.json"


def main():
    pairs = [(i, j) for i in range(1, 10) for j in range(1, 10)]
    by_sum = defaultdict(list)
    for p in pairs:
        by_sum[p[0] + p[1]].append(p)
    rng = random.Random(SPLIT_SEED)
    eval_pairs = []
    for s in range(3, 18):  # sums 3..17 have >=2 problems
        cand = sorted(by_sum[s])
        eval_pairs.append(rng.choice(cand))
    eval_pairs = sorted(eval_pairs)
    eval_set = set(eval_pairs)
    train_pairs = [p for p in pairs if p not in eval_set]
    assert len(eval_pairs) == 15 and len(train_pairs) == 66
    assert not (eval_set & set(train_pairs))
    # every answer 2..18 remains in train
    train_sums = {a + b for a, b in train_pairs}
    eval_sums = {a + b for a, b in eval_pairs}
    assert set(range(2, 19)) <= train_sums
    assert eval_sums == set(range(3, 18))

    sft = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
    eval_instructions = {f"{a}+{b}=" for a, b in eval_pairs}
    removed_sft = [x for x in sft if x["instruction"] in eval_instructions]
    assert len(removed_sft) == 15 and all(
        x["response"] == str(int(x["instruction"].split("+")[0]) + int(x["instruction"].split("+")[1][:-1]))
        for x in removed_sft
    )
    assert not any(x["instruction"] in eval_instructions for x in sft if x not in removed_sft)

    obj = {
        "split_seed": SPLIT_SEED,
        "policy": "答えの和ごとに層化し、和3..17の各和から1問を無作為に評価へ。和2,18は学習のみ。",
        "n_total": 81, "n_train": 66, "n_eval": 15,
        "eval": [{"id": f"add_eval_{a}+{b}", "a": a, "b": b, "answer": a + b,
                  "instruction": f"{a}+{b}=", "prompt": C.format_prompt(f"{a}+{b}="),
                  "carry": (a + b) >= 10} for a, b in eval_pairs],
        "train": [{"id": f"add_train_{a}+{b}", "a": a, "b": b, "answer": a + b,
                   "instruction": f"{a}+{b}=", "prompt": C.format_prompt(f"{a}+{b}="),
                   "carry": (a + b) >= 10} for a, b in train_pairs],
        "eval_sums": sorted(eval_sums), "train_sums": sorted(train_sums),
        "n_eval_carry": sum(1 for a, b in eval_pairs if a + b >= 10),
        "n_eval_no_carry": sum(1 for a, b in eval_pairs if a + b < 10),
        "sft_total_items": len(sft),
        "sft_train_items_after_removal": len(sft) - len(removed_sft),
        "removed_sft_indices": [i for i, x in enumerate(sft) if x["instruction"] in eval_instructions],
        "sha256": {
            "codebot/tiny_codes_sft.json": C.sha256_file(C.SFT_JSON_PATH),
            "codebot/model_pretrain.pt": C.sha256_file(C.CODEBOT_DIR / "model_pretrain.pt"),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(OUT, obj)
    print("eval (15):", [x["instruction"] for x in obj["eval"]])
    print("eval carry:", obj["n_eval_carry"], "no_carry:", obj["n_eval_no_carry"])
    print("train sums:", sorted(train_sums))
    print("SFT train items after removal:", obj["sft_train_items_after_removal"])
    print("saved", OUT)


if __name__ == "__main__":
    main()
