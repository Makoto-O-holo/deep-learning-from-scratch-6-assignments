"""OODコード課題の候補語彙と、SFTデータの内訳を調べる。"""
import json, re, ast, collections, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
tiny = (ROOT / "codebot/tiny_codes.txt").read_text(encoding="utf-8")
tiny_l = tiny.lower()
sft = json.loads((ROOT / "codebot/tiny_codes_sft.json").read_text(encoding="utf-8"))
sft_text_l = "\n".join(x["instruction"] + "\n" + x["response"] for x in sft).lower()
sft_ins_l = [x["instruction"].lower() for x in sft]

# where does ### Instruction appear in tiny
i = tiny.find("### Instruction")
print("tiny context:", repr(tiny[max(0, i-120):i+160]))

outputs = [x for x in sft if x["instruction"].strip().startswith("output ")]
print("\noutput prompts:", [(x["instruction"], x["response"]) for x in outputs])

# candidate identifiers
cands = ["kebab_to_snake", "rhombus_area", "parallelogram_area", "isosceles_area",
         "dodecagon_area", "ellipsoid_volume", "trapezoid_area", "trapezoid_rule",
         "quatrefoil", "kilowatt_hours", "decibel_level", "fahrenheit_to_celsius",
         "roman_to_int", "count_vowels", "nth_prime", "median_of_three", "reverse_words",
         "binary_search_index", "transpose_matrix", "flatten_nested", "is_anagram",
         "caesar_cipher", "hamming_distance", "run_length_encode", "collatz_steps",
         "morse_encode", "braille", "rpn_eval", "luhn_check", "base36_encode",
         "leap_year_count", "day_of_week", "semitone", "midi_to_note", "hex_to_rgb",
         "rgb_to_hex", "slugify", "title_case", "camel_to_snake", "snake_to_camel",
         "kebab_case", "word_wrap", "wrap_text", "chunk_list", "dedupe_preserve_order",
         "mode_of_list", "variance_population", "geometric_mean", "compound_interest",
         "bmi_category", "body_mass_index", "pace_per_km", "tip_split", "mortgage_payment",
         "compound_annual_growth", "dice_roll_distribution", "lotto_combinations"]
print("\nidentifier occurrence (tiny, tiny_text, sft_ins, sft_text):")
for c in cands:
    a = len(re.findall(re.escape(c), tiny_l))
    b = sum(1 for s in sft_ins_l if c in s)
    c2 = len(re.findall(re.escape(c), sft_text_l))
    if a + b + c2 == 0:
        print(f"  ZERO  {c}")

print("\nsome present:")
for c in cands[:25]:
    a = len(re.findall(re.escape(c), tiny_l)); b = sum(1 for s in sft_ins_l if c in s); c2 = len(re.findall(re.escape(c), sft_text_l))
    print(f"  {c:26s} {a:4d} {b:3d} {c2:3d}")

for w in ["isosceles", "rhombus", "parallelogram", "dodecagon", "ellipsoid", "quatrefoil",
          "kilowatt", "decibel", "semitone", "midi", "braille", "luhn", "slugify", "morse",
          "mortgage", "bmi", "fizzbuzz", "caesar", "moon", "jazz", "lemon", "tiger"]:
    a = len(re.findall(re.escape(w), tiny_l)); b = sum(1 for s in sft_ins_l if w in s); c2 = len(re.findall(re.escape(w), sft_text_l))
    print(f"  word {w:16s} {a:4d} {b:3d} {c2:3d}")

# response token length distribution for SFT code responses
import sys
sys.path.insert(0, str(ROOT))
from codebot.tokenizer import BPETokenizer
tok = BPETokenizer.load_from(str(ROOT / "codebot/merge_rules.pkl"))
def py_ok(s):
    try: ast.parse(s); return True
    except Exception: return False
code_like = [x for x in sft if not re.fullmatch(r"[0-9]+\+[0-9]+=", x["instruction"]) and py_ok(x["response"])]
lens = [len(tok.encode(x["response"] + "<|endoftext|>")) for x in code_like]
print("\ncode-like in SFT:", len(code_like), "response token len: min", min(lens), "median", statistics.median(lens), "p90", sorted(lens)[int(.9*len(lens))], "max", max(lens))
print(">128 tokens:", sum(1 for l in lens if l > 128))
print("example code-like instructions:", [x["instruction"] for x in code_like[:10]])
