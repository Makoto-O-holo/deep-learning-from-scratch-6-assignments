"""SFTデータの命令スタイル（関数定義を返すもの）と語彙重複検査。"""
import json, re, random, ast
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
tiny = (ROOT / "codebot/tiny_codes.txt").read_text(encoding="utf-8").lower()
sft = json.loads((ROOT / "codebot/tiny_codes_sft.json").read_text(encoding="utf-8"))
sft_text = "\n".join(x["instruction"] + "\n" + x["response"] for x in sft).lower()

defs = [x for x in sft if x["response"].lstrip().startswith("def ")]
print("SFT def responses:", len(defs))
rng = random.Random(20261217)
for x in rng.sample(defs, 25):
    print("  INS:", repr(x["instruction"]))
    print("    RES:", repr(x["response"][:110]))

print("\n--- all instruction starting with write/define/create ---")
cnt = 0
for x in sft:
    if re.match(r"(write|define|create|implement|make|build|generate)", x["instruction"], re.I):
        cnt += 1
print("count:", cnt)

# candidate template OOD words
for w in ["jazz", "quince", "yonder", "zephyr", "quartz", "nimbus", "cobalt", "onyx", "velvet", "ember", "cipher", "waltz"]:
    print(f"  {w:8s} tiny={tiny.count(w):3d} sft_text={sft_text.count(w):3d}")

# proposed OOD tasks leakage check: identifier + instruction + 5-gram overlap
tasks = [
    ("kebab_to_snake", "write a function kebab_to_snake(s) that converts a kebab-case string to snake_case"),
    ("rhombus_area", "write a function rhombus_area(d1, d2) that returns the area of a rhombus from its two diagonals"),
    ("parallelogram_area", "write a function parallelogram_area(base, height) that returns the area of a parallelogram"),
    ("isosceles_area", "write a function isosceles_area(base, height) that returns the area of an isosceles triangle"),
    ("dodecagon_area", "write a function dodecagon_area(side) that returns the area of a regular dodecagon"),
    ("ellipsoid_volume", "write a function ellipsoid_volume(a, b, c) that returns the volume of an ellipsoid"),
    ("median_of_three", "write a function median_of_three(a, b, c) that returns the median of three numbers"),
    ("flatten_nested", "write a function flatten_nested(lst) that flattens a nested list of integers into a single list"),
    ("run_length_encode", "write a function run_length_encode(text) that compresses consecutive repeated characters into (char, count) pairs"),
    ("collatz_steps", "write a function collatz_steps(n) that returns how many Collatz steps it takes to reach 1"),
    ("camel_to_snake", "write a function camel_to_snake(s) that converts a camelCase string to snake_case"),
    ("dedupe_preserve_order", "write a function dedupe_preserve_order(items) that removes duplicates while preserving the original order"),
]
print("\n--- proposed OOD leakage ---")
for ident, ins in tasks:
    ng = 5
    toks = re.findall(r"[a-z_]+", ins.lower())
    grams = [" ".join(toks[i:i+ng]) for i in range(len(toks)-ng+1)]
    hits = [g for g in grams if g in tiny or g in sft_text]
    print(f"{ident:24s} id_in_tiny={ident in tiny} id_in_sft={ident in sft_text} exact_in_tiny={ins in tiny} exact_in_sft={ins in sft_text} 5gram_hits={hits}")
    # also check SFT instructions containing identifier-ish words
    weird = [len(re.findall(w, tiny)) for w in ident.split("_")]
    print("    word counts in tiny:", dict(zip(ident.split("_"), weird)))
