"""OOD候補の学習データとの重複を確認する調査スクリプト。"""
import json, re, ast
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
tiny = (ROOT / "codebot/tiny_codes.txt").read_text(encoding="utf-8")
sft = json.loads((ROOT / "codebot/tiny_codes_sft.json").read_text(encoding="utf-8"))
sft_ins = [x["instruction"] for x in sft]
sft_text = "\n".join(x["instruction"] + "\n" + x["response"] for x in sft)

print("'### Instruction' in tiny:", tiny.count("### Instruction"))
print("'1+1=' in tiny:", tiny.count("1+1="), " '1 + 1' in tiny:", tiny.count("1 + 1"))
for pat in [r"\b1\+1=", r"\b2\+2=", r"\b9\+9=", r"### Response"]:
    print(pat, "in tiny:", len(re.findall(pat, tiny)), "in sft_text:", len(re.findall(pat, sft_text)))

# SFT docs present verbatim in TinyCodes?
exact = sum(1 for x in sft if x["response"] in tiny)
print("SFT responses appearing verbatim in tiny:", exact, "/", len(sft))
exact_ins = sum(1 for x in sft if x["instruction"] in tiny)
print("SFT instructions appearing verbatim in tiny:", exact_ins, "/", len(sft))

# reference responses that parse as Python
def py_ok(s):
    try: ast.parse(s); return True
    except Exception: return False
ok = [x for x in sft if py_ok(x["response"])]
print("SFT responses that ast.parse:", len(ok))
bad_examples = [x["response"][:60] for x in sft if not py_ok(x["response"])][:5]
print("non-parse examples:", bad_examples)

# candidate OOD keywords/function names
cands = ["trapezoid", "roman", "roman_to_int", "celsius", "fahrenheit", "count_vowels", "vowel",
         "kebab", "snake", "nth_prime", "prime", "binary_search", "transpose", "anagram",
         "flatten", "median", "reverse_words", "word", "moon", "clock", "river", "planet", "guitar"]
print("\nkeyword presence: (tiny_count, sft_ins_count)")
for w in cands:
    print(f"  {w:15s} {len(re.findall(re.escape(w), tiny, re.I)):6d} {sum(1 for i in sft_ins if w.lower() in i.lower()):4d}")

# 81 addition responses distribution
add81 = [x for x in sft if re.fullmatch(r"[1-9]\+[1-9]=", x["instruction"])]
print("\n81 add count:", len(add81))
print("all responses are str(int):", all(x["response"] == str(eval(x["instruction"][:-1])) for x in add81))
# is 81+81 prompt in GRPO dataset part of SFT? yes
# check token lengths of chat formatted sft items
import sys
sys.path.insert(0, str(ROOT))
from codebot.tokenizer import BPETokenizer
tok = BPETokenizer.load_from(str(ROOT / "codebot/merge_rules.pkl"))
lens = []
for x in sft:
    p = f"### Instruction:\n{x['instruction']}\n\n### Response:\n"
    r = f"{x['response']}<|endoftext|>"
    lens.append(len(tok.encode(p)) + len(tok.encode(r)) - 1)
import statistics
print("SFT chat token len: max", max(lens), ">256:", sum(1 for l in lens if l > 256), "median", statistics.median(lens))
print("81 add token len max:", max(l for l, x in zip(lens, sft) if re.fullmatch(r"[1-9]\+[1-9]=", x["instruction"])))
print("SFT code responses by ast.parse among non-add:", sum(1 for x in sft if py_ok(x["response"])))
