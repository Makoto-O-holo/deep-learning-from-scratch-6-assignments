"""SFTデータと事前学習データの構造を確認する調査用スクリプト。"""
import json
import re
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sft = json.loads((ROOT / "codebot/tiny_codes_sft.json").read_text(encoding="utf-8"))
print("SFT total:", len(sft))
print("keys:", list(sft[0].keys()))

add = [x for x in sft if re.search(r"\d\s*\+\s*\d|plus|\bsum\b|\badd\b", x["instruction"], re.I)]
print("add-like:", len(add))
for x in add[:15]:
    print("  ", repr(x["instruction"]), "=>", repr(x["response"]))

forms = collections.Counter()
for x in sft:
    ins = x["instruction"].strip()
    if re.fullmatch(r"\d+\s*\+\s*\d+\s*=?", ins):
        forms["a+b form"] += 1
    elif re.search(r"plus \d+ and \d+", ins):
        forms["plus a and b"] += 1
    elif ins.startswith("output "):
        forms["output ..."] += 1
    elif re.search(r"[ぁ-んァ-ヶ一-龠]", ins):
        forms["japanese"] += 1
    else:
        forms["other"] += 1
print("forms:", forms)

print("\n--- sample instructions by bucket ---")
buckets = collections.defaultdict(list)
for x in sft:
    ins = x["instruction"]
    if re.fullmatch(r"\d+\s*\+\s*\d+\s*=?", ins.strip()):
        b = "a+b"
    elif re.search(r"plus \d+ and \d+", ins):
        b = "plus"
    elif ins.startswith("output "):
        b = "output"
    else:
        b = "other"
    buckets[b].append(x)
for b, items in buckets.items():
    print(f"[{b}] n={len(items)}")
    for x in items[:6]:
        print("   ", repr(x["instruction"]), "=>", repr(x["response"]))

# response patterns
resp_kinds = collections.Counter()
for x in sft:
    r = x["response"]
    if r.startswith("value ="):
        resp_kinds["value ="] += 1
    elif r.startswith("print("):
        resp_kinds["print("] += 1
    elif r.startswith("def "):
        resp_kinds["def "] += 1
    elif "\n" in r:
        resp_kinds["multiline other"] += 1
    else:
        resp_kinds["single-line other"] += 1
print("response kinds:", resp_kinds)

# duplicates
ins_ctr = collections.Counter(x["instruction"] for x in sft)
print("duplicate instructions:", sum(1 for k, v in ins_ctr.items() if v > 1))

# length
max_len = max(len(x["instruction"]) + len(x["response"]) for x in sft)
print("max char len:", max_len)

# TinyCodes content check
txt = (ROOT / "codebot/tiny_codes.txt").read_text(encoding="utf-8")
print("\nTinyCodes chars:", len(txt), "docs:", txt.count("<|endoftext|>"))
for pat in ["def ", "class ", "import ", "print(", "while ", "for "]:
    print(f"  count {pat!r}: {txt.count(pat)}")

# extract function names / defs in TinyCodes for OOD design
defs = re.findall(r"def\s+([A-Za-z_]\w*)\s*\(", txt)
print("defs total:", len(defs), "unique:", len(set(defs)), "top:", collections.Counter(defs).most_common(10))
