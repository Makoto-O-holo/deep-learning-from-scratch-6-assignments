"""評価データセットを決定的に構築し、学習データとのリーク検査を行って保存する。

実行: python experiments/src/build_datasets.py
出力: experiments/data/*.json と manifest.json
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TINY_PATH = C.CODEBOT_DIR / "tiny_codes.txt"


def py_ok(s: str) -> bool:
    return C.is_valid_python(s)


def word_ngrams(text: str, n: int) -> set[str]:
    toks = re.findall(r"[A-Za-z0-9_]+", text.lower())
    return {" ".join(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))}


def main() -> None:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    sft = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
    tiny = TINY_PATH.read_text(encoding="utf-8")
    tiny_l = tiny.lower()
    sft_text_l = "\n".join(x["instruction"] + "\n" + x["response"] for x in sft).lower()
    sft_ins_set = {x["instruction"] for x in sft}
    sft_ins_l = {x["instruction"].lower() for x in sft}
    tiny_grams8 = word_ngrams(tiny_l, 8)
    sft_grams8 = word_ngrams(sft_text_l, 8)

    # ---- 1. 足し算（学習内: 1+1〜9+9 の 81 問） ----
    add_by_ins = {x["instruction"]: x["response"] for x in sft}
    add_in = []
    for i in range(1, 10):
        for j in range(1, 10):
            ins = f"{i}+{j}="
            assert ins in add_by_ins, f"SFT に {ins} がない"
            ans = i + j
            assert add_by_ins[ins] == str(ans), (ins, add_by_ins[ins])
            add_in.append({
                "id": f"add_in_{i}+{j}",
                "set": "addition_in81",
                "category": "in_range_1to9",
                "instruction": ins,
                "a": i, "b": j, "answer": ans,
                "reference_response": str(ans),
                "in_training_sft": True,
                "in_training_grpo": True,
            })
    assert len(add_in) == 81

    # ---- 2. 足し算（学習外: 1+1〜9+9 の範囲外） ----
    zero_pairs = [(0, 0), (0, 1), (0, 9), (1, 0), (9, 0)]
    ten_pairs = [(10, j) for j in range(1, 10)] + [(i, 10) for i in range(1, 10)]
    two_digit_pairs = [
        (10, 10), (11, 11), (12, 12), (19, 19), (25, 17),
        (34, 56), (99, 1), (13, 8), (18, 7), (12, 9),
    ]
    add_ood = []
    for cat, pairs in [("zero", zero_pairs), ("with_10", ten_pairs), ("two_digit", two_digit_pairs)]:
        for a, b in pairs:
            assert not (1 <= a <= 9 and 1 <= b <= 9)
            ins = f"{a}+{b}="
            assert ins not in sft_ins_set, f"OOD のはずの {ins} が SFT にある"
            ans = a + b
            add_ood.append({
                "id": f"add_ood_{cat}_{a}+{b}",
                "set": "addition_ood",
                "category": cat,
                "instruction": ins,
                "a": a, "b": b, "answer": ans,
                "reference_response": str(ans),
                "in_training_sft": False,
                "in_training_grpo": False,
            })
    assert len(add_ood) == 33

    # ---- 3. コード（学習内: output テンプレート 14 件） ----
    code_out = []
    for idx, x in enumerate(sft):
        if x["instruction"].startswith("output "):
            code_out.append({
                "id": f"code_out_{idx:04d}",
                "set": "code_in_output14",
                "category": "in_dist_template",
                "instruction": x["instruction"],
                "reference_response": x["response"],
                "sft_index": idx,
                "in_training_sft": True,
            })
    assert len(code_out) == 14, len(code_out)

    # ---- 4. コード（学習内: SFT から固定シードで抽出したコード課題 60 件） ----
    pool = [
        idx for idx, x in enumerate(sft)
        if not re.fullmatch(r"[0-9]+\+[0-9]+=", x["instruction"])
        and not x["instruction"].startswith("output ")
        and py_ok(x["response"])
    ]
    rng = random.Random(C.GLOBAL_SEED)
    sampled_idx = sorted(rng.sample(pool, 60))
    code_sampled = []
    for idx in sampled_idx:
        x = sft[idx]
        code_sampled.append({
            "id": f"code_in_{idx:04d}",
            "set": "code_in_sampled60",
            "category": "in_dist_sampled",
            "instruction": x["instruction"],
            "reference_response": x["response"],
            "sft_index": idx,
            "in_training_sft": True,
        })

    # ---- 5. コード（学習外: 未出現の関数名を持つ課題 12 件） ----
    ood_tasks = [
        ("kebab_to_snake",
         "write a function kebab_to_snake(s) that converts a kebab-case string to snake_case",
         "def kebab_to_snake(s):\n    return s.replace('-', '_')"),
        ("rhombus_area",
         "write a function rhombus_area(d1, d2) that returns the area of a rhombus using its diagonals",
         "def rhombus_area(d1, d2):\n    return d1 * d2 / 2"),
        ("parallelogram_area",
         "write a function parallelogram_area(base, height) that calculates the area of a parallelogram",
         "def parallelogram_area(base, height):\n    return base * height"),
        ("isosceles_area",
         "write a function isosceles_area(base, height) that computes the area of an isosceles triangle",
         "def isosceles_area(base, height):\n    return base * height / 2"),
        ("dodecagon_area",
         "write a function dodecagon_area(side) that computes the area of a regular twelve-sided polygon",
         "import math\n\ndef dodecagon_area(side):\n    return 3 * (2 + math.sqrt(3)) * side ** 2"),
        ("ellipsoid_volume",
         "write a function ellipsoid_volume(a, b, c) that computes the volume of an ellipsoid with semi-axes a, b and c",
         "import math\n\ndef ellipsoid_volume(a, b, c):\n    return 4 / 3 * math.pi * a * b * c"),
        ("median_of_three",
         "write a function median_of_three(a, b, c) that returns the middle value of three numbers",
         "def median_of_three(a, b, c):\n    return sorted([a, b, c])[1]"),
        ("flatten_nested",
         "write a function flatten_nested(lst) that flattens arbitrarily nested lists into one flat list",
         "def flatten_nested(lst):\n    result = []\n    for item in lst:\n        if isinstance(item, list):\n            result.extend(flatten_nested(item))\n        else:\n            result.append(item)\n    return result"),
        ("run_length_encode",
         "write a function run_length_encode(text) that compresses consecutive repeated characters into (character, count) tuples",
         "def run_length_encode(text):\n    if not text:\n        return []\n    result = []\n    count = 1\n    for i in range(1, len(text)):\n        if text[i] == text[i - 1]:\n            count += 1\n        else:\n            result.append((text[i - 1], count))\n            count = 1\n    result.append((text[-1], count))\n    return result"),
        ("collatz_steps",
         "write a function collatz_steps(n) that counts how many Collatz steps are needed to reach 1",
         "def collatz_steps(n):\n    steps = 0\n    while n != 1:\n        if n % 2 == 0:\n            n //= 2\n        else:\n            n = 3 * n + 1\n        steps += 1\n    return steps"),
        ("camel_to_snake",
         "write a function camel_to_snake(s) that converts a camelCase string to snake_case",
         "import re\n\ndef camel_to_snake(s):\n    return re.sub(r'(?<!^)(?=[A-Z])', '_', s).lower()"),
        ("dedupe_preserve_order",
         "write a function dedupe_preserve_order(items) that removes duplicates while keeping the first occurrence order",
         "def dedupe_preserve_order(items):\n    seen = set()\n    result = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            result.append(item)\n    return result"),
    ]
    code_ood = []
    leak_rows = []
    for k, (ident, ins, ref) in enumerate(ood_tasks, 1):
        assert py_ok(ref), ident
        assert ident not in tiny_l, f"{ident} が TinyCodes に出現"
        assert ident not in sft_text_l, f"{ident} が SFT に出現"
        assert ins not in tiny_l and ins not in sft_ins_l, f"指示文が学習データに出現: {ins}"
        g8 = word_ngrams(ins, 8)
        hit_tiny = sorted(g8 & tiny_grams8)
        hit_sft = sorted(g8 & sft_grams8)
        leak_rows.append({
            "id": ident, "identifier_in_tinycodes": False, "identifier_in_sft": False,
            "exact_instruction_in_train": False,
            "word_8gram_hits_tinycodes": hit_tiny, "word_8gram_hits_sft": hit_sft,
        })
        code_ood.append({
            "id": f"code_ood_{k:02d}_{ident}",
            "set": "code_ood",
            "category": "ood_function",
            "instruction": ins,
            "target_identifier": ident,
            "reference_response": ref,
            "in_training_sft": False,
            "in_training_grpo": False,
        })

    # ---- 6. コード（学習外: output テンプレートの未知語 6 件） ----
    train_output_words = {x["instruction"].split(" ", 1)[1] for x in sft if x["instruction"].startswith("output ")}
    ood_words = ["jazz", "quince", "quartz", "cobalt", "onyx", "velvet"]
    code_tpl_ood = []
    for w in ood_words:
        ins = f"output {w}"
        assert w not in train_output_words
        assert ins not in tiny_l and ins not in sft_ins_l
        assert w not in tiny_l and w not in sft_text_l, f"{w} は学習コーパスに出現"
        code_tpl_ood.append({
            "id": f"code_tpl_ood_{w}",
            "set": "code_template_ood",
            "category": "ood_template",
            "instruction": ins,
            "target_word": w,
            "reference_response": f"print('{w}')",
            "in_training_sft": False,
            "in_training_grpo": False,
        })

    sets = {
        "addition_in81.json": add_in,
        "addition_ood.json": add_ood,
        "code_in_output14.json": code_out,
        "code_in_sampled60.json": code_sampled,
        "code_ood.json": code_ood,
        "code_template_ood.json": code_tpl_ood,
    }

    # ---- コンテキスト長に収まるか（切り捨てが起きないか）を確認 ----
    tok = C.load_tokenizer()
    max_len = 0
    for fname, items in sets.items():
        C.write_json(C.DATA_DIR / fname, items)
        for it in items:
            ids, labels = C.encode_sft_example(tok, C.format_prompt(it["instruction"]), it["reference_response"])
            max_len = max(max_len, len(ids))
            assert len(ids) <= 256, f"{it['id']} の系列長 {len(ids)} が 256 を超える"
            if not it["set"].startswith("addition"):
                assert C.is_valid_python(C.extract_code(it["reference_response"])[0]), it["id"]
    # SFT 全件の最大長
    sft_lens = []
    for x in sft:
        ids, _ = C.encode_sft_example(tok, C.format_prompt(x["instruction"]), x["response"])
        sft_lens.append(len(ids))
    assert max(sft_lens) <= 256

    manifest = {
        "global_seed": C.GLOBAL_SEED,
        "sample_seeds": C.SAMPLE_SEEDS,
        "sft_total_items": len(sft),
        "sft_max_sequence_len": max(sft_lens),
        "eval_max_sequence_len": max_len,
        "sets": {fname: len(items) for fname, items in sets.items()},
        "sha256": {
            "codebot/tiny_codes.txt": C.sha256_file(TINY_PATH),
            "codebot/tiny_codes.bin": C.sha256_file(C.TINY_BIN_PATH),
            "codebot/tiny_codes_sft.json": C.sha256_file(C.SFT_JSON_PATH),
            "codebot/merge_rules.pkl": C.sha256_file(C.TOKENIZER_PATH),
            **{f"experiments/data/{fname}": C.sha256_file(C.DATA_DIR / fname) for fname in sets},
        },
        "ood_code_leakage_check": leak_rows,
        "code_in_sampled60_sft_indices": sampled_idx,
        "notes": [
            "addition_in81 は SFT データ内の i+j= 81 問そのもの（GRPO の学習プロンプトと同一）。",
            "code_in_output14 / code_in_sampled60 は SFT 学習データ内の指示（公開重みは学習済み）。",
            "code_ood は関数名・識別子・指示文の完全一致が学習コーパスに 0 件であることを検査済み。",
            "code_template_ood は output X テンプレートの語のみ未知語に差し替えた合成的 OOD。",
        ],
    }
    C.write_json(C.DATA_DIR / "manifest.json", manifest)

    print("データセット構築完了")
    for fname, items in sets.items():
        print(f"  {fname}: {len(items)} 件")
    print(f"SFT 全件最大系列長: {max(sft_lens)}, 評価セット最大系列長: {max_len}")
    print("OOD コードのリーク検査:")
    for row in leak_rows:
        print(f"  {row['id']:24s} 8gram_hits tiny={len(row['word_8gram_hits_tinycodes'])} sft={len(row['word_8gram_hits_sft'])}")
        if row["word_8gram_hits_tinycodes"] or row["word_8gram_hits_sft"]:
            print("     ", row["word_8gram_hits_tinycodes"], row["word_8gram_hits_sft"])


if __name__ == "__main__":
    main()
