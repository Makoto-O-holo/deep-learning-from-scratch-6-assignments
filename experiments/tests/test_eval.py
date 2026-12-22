"""評価コードの単体テスト（標準ライブラリ unittest）。

実行: python -m unittest discover -s experiments/tests -v
"""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
import common as C  # noqa: E402

import importlib.util  # noqa: E402

from codebot.model import GPT  # noqa: E402
from codebot.tokenizer import BPETokenizer  # noqa: E402
from codebot.utils import generate as official_generate  # noqa: E402


def make_toy_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(
        vocab_size=1000, max_context_len=256, embed_dim=32, n_head=2,
        n_layer=1, ff_dim=64, dropout_rate=0.0,
    )


class TestAnswerParsing(unittest.TestCase):
    def test_parse_plain(self):
        self.assertEqual(C.parse_answer("17"), 17)

    def test_parse_with_whitespace_and_eos_newline(self):
        self.assertEqual(C.parse_answer("  17\n"), 17)

    def test_parse_last_integer_like_grpo_reward(self):
        # ch03/09_grpo.py の calculate_reward は最後の整数を取る
        self.assertEqual(C.parse_answer("value = 9 + 6 gives 15"), 15)
        self.assertEqual(C.parse_answer("10+7=17"), 17)

    def test_parse_negative_and_none(self):
        self.assertEqual(C.parse_answer("-3"), -3)
        self.assertIsNone(C.parse_answer(""))
        self.assertIsNone(C.parse_answer("no digits here"))

    def test_is_correct_answer(self):
        self.assertTrue(C.is_correct_answer("2", 2))
        self.assertTrue(C.is_correct_answer(" 2\n", 2))
        self.assertFalse(C.is_correct_answer("3", 2))
        self.assertFalse(C.is_correct_answer("", 2))

    def test_strict_answer(self):
        self.assertTrue(C.is_strict_answer("17", 17))
        self.assertTrue(C.is_strict_answer(" 17\n", 17))
        self.assertFalse(C.is_strict_answer("value = 17", 17))
        self.assertFalse(C.is_strict_answer("170", 17))


class TestCodeMetrics(unittest.TestCase):
    def test_extract_plain(self):
        code, fenced = C.extract_code("print('hi')\n")
        self.assertEqual(code, "print('hi')")
        self.assertFalse(fenced)

    def test_extract_fenced_python(self):
        resp = "Here is the code:\n```python\ndef f(x):\n    return x\n```\nDone."
        code, fenced = C.extract_code(resp)
        self.assertEqual(code, "def f(x):\n    return x")
        self.assertTrue(fenced)

    def test_extract_fenced_without_language(self):
        resp = "```\nprint(1)\n```"
        code, fenced = C.extract_code(resp)
        self.assertEqual(code, "print(1)")
        self.assertTrue(fenced)

    def test_ast_valid_and_invalid(self):
        self.assertTrue(C.is_valid_python("def f(x):\n    return x + 1"))
        self.assertTrue(C.is_valid_python("print('hello')"))
        self.assertFalse(C.is_valid_python("def f(x:\n    return x"))
        self.assertFalse(C.is_valid_python("print('unterminated)"))
        self.assertFalse(C.is_valid_python(""))
        self.assertFalse(C.is_valid_python("   \n\t"))

    def test_syntax_error_not_silently_accepted(self):
        # 空行は parse できるが空文字は不可、インデントエラーは不可
        self.assertFalse(C.is_valid_python("def f():\nreturn 1"))
        self.assertFalse(C.is_valid_python("return 1"))  # 関数外 return は SyntaxError


class TestDatasets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = C.read_json(C.DATA_DIR / "manifest.json")

    def load(self, name):
        return C.read_json(C.DATA_DIR / name)

    def test_counts(self):
        self.assertEqual(len(self.load("addition_in81.json")), 81)
        self.assertEqual(len(self.load("addition_ood.json")), 33)
        self.assertEqual(len(self.load("code_in_output14.json")), 14)
        self.assertEqual(len(self.load("code_in_sampled60.json")), 60)
        self.assertEqual(len(self.load("code_ood.json")), 12)
        self.assertEqual(len(self.load("code_template_ood.json")), 6)

    def test_addition_in81_is_exact_grid(self):
        items = self.load("addition_in81.json")
        pairs = {(x["a"], x["b"]) for x in items}
        self.assertEqual(pairs, {(i, j) for i in range(1, 10) for j in range(1, 10)})
        for x in items:
            self.assertEqual(x["instruction"], f"{x['a']}+{x['b']}=")
            self.assertEqual(x["reference_response"], str(x["a"] + x["b"]))
            self.assertEqual(x["answer"], x["a"] + x["b"])
        self.assertEqual(len({x["id"] for x in items}), 81)

    def test_addition_ood_is_outside_range_and_disjoint(self):
        in_items = self.load("addition_in81.json")
        in_ins = {x["instruction"] for x in in_items}
        ood = self.load("addition_ood.json")
        self.assertEqual(len({x["id"] for x in ood}), len(ood))
        cats = {}
        for x in ood:
            self.assertFalse(1 <= x["a"] <= 9 and 1 <= x["b"] <= 9, x)
            self.assertNotIn(x["instruction"], in_ins)
            self.assertEqual(x["reference_response"], str(x["a"] + x["b"]))
            cats[x["category"]] = cats.get(x["category"], 0) + 1
        self.assertEqual(cats, {"zero": 5, "with_10": 18, "two_digit": 10})

    def test_in_distribution_sets_are_in_sft(self):
        sft = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
        for x in self.load("code_in_output14.json"):
            self.assertEqual(sft[x["sft_index"]]["instruction"], x["instruction"])
            self.assertEqual(sft[x["sft_index"]]["response"], x["reference_response"])
        for x in self.load("code_in_sampled60.json"):
            self.assertEqual(sft[x["sft_index"]]["instruction"], x["instruction"])
            self.assertEqual(sft[x["sft_index"]]["response"], x["reference_response"])
        self.assertEqual(len({x["sft_index"] for x in self.load("code_in_sampled60.json")}), 60)

    def test_ood_code_leakage(self):
        tiny_l = (C.CODEBOT_DIR / "tiny_codes.txt").read_text(encoding="utf-8").lower()
        sft = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
        sft_ins = {x["instruction"].lower() for x in sft}
        sft_text_l = "\n".join(x["instruction"] + "\n" + x["response"] for x in sft).lower()
        for x in self.load("code_ood.json"):
            ident = x["target_identifier"].lower()
            self.assertNotIn(ident, tiny_l)
            self.assertNotIn(ident, sft_text_l)
            self.assertNotIn(x["instruction"].lower(), tiny_l)
            self.assertNotIn(x["instruction"].lower(), sft_ins)
            self.assertTrue(C.is_valid_python(x["reference_response"]))
        for row in self.manifest["ood_code_leakage_check"]:
            self.assertEqual(row["word_8gram_hits_tinycodes"], [])
            self.assertEqual(row["word_8gram_hits_sft"], [])

    def test_ood_template_words_unseen(self):
        tiny_l = (C.CODEBOT_DIR / "tiny_codes.txt").read_text(encoding="utf-8").lower()
        sft = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
        sft_ins = {x["instruction"].lower() for x in sft}
        train_words = {x["instruction"].split(" ", 1)[1] for x in sft if x["instruction"].startswith("output ")}
        for x in self.load("code_template_ood.json"):
            w = x["target_word"]
            self.assertNotIn(w, train_words)
            self.assertNotIn(w, tiny_l)
            self.assertNotIn(x["instruction"].lower(), sft_ins)
            self.assertEqual(x["reference_response"], f"print('{w}')")

    def test_manifest_hashes_match_files(self):
        for rel, expected in self.manifest["sha256"].items():
            self.assertEqual(C.sha256_file(ROOT / rel), expected, rel)

    def test_reference_responses_fit_context(self):
        self.assertLessEqual(self.manifest["eval_max_sequence_len"], 256)
        self.assertLessEqual(self.manifest["sft_max_sequence_len"], 256)


class TestStats(unittest.TestCase):
    def test_mean_std(self):
        m, sd = C.mean_std([1, 2, 3, 4])
        self.assertAlmostEqual(m, 2.5)
        self.assertAlmostEqual(sd, math.sqrt(5 / 3), places=6)
        m1, sd1 = C.mean_std([5])
        self.assertEqual((m1, sd1), (5.0, 0.0))

    def test_wilson_interval_reference(self):
        lo, hi = C.wilson_interval(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        lo0, hi0 = C.wilson_interval(0, 81)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        self.assertLess(hi0, 0.1)

    def test_bootstrap_ci_contains_mean(self):
        vals = np.random.default_rng(0).normal(2.0, 0.5, size=200)
        lo, hi = C.bootstrap_ci_mean(vals)
        self.assertLess(lo, vals.mean())
        self.assertGreater(hi, vals.mean())


class TestLossImplementation(unittest.TestCase):
    def test_encode_sft_example_matches_official_dataset(self):
        # ch03/03_sft.py の SFTDataset._create_sample と一致することを確認
        import os
        cwd = os.getcwd()
        try:
            os.chdir(ROOT)
            spec = importlib.util.spec_from_file_location("sft_script", ROOT / "ch03" / "03_sft.py")
            # 03_sft.py は import 時に学習を開始してしまうため、クラス定義部分だけを exec する
            src = (ROOT / "ch03" / "03_sft.py").read_text(encoding="utf-8")
            start = src.index("class SFTDataset")
            end = src.index("# トークナイザとデータセットの準備")
            from torch.utils.data import Dataset
            ns = {"Dataset": Dataset, "torch": torch, "json": json}
            exec(src[start:end], ns)
            tok = C.load_tokenizer()
            ds = ns["SFTDataset"](str(C.SFT_JSON_PATH), tok, 256)
            for idx in [0, 5, 100, 500, 1091]:
                item = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))[idx]
                ref_ids, ref_labels = ds._create_sample(item["instruction"], item["response"])
                ids, labels = C.encode_sft_example(tok, C.format_prompt(item["instruction"]), item["response"])
                # 公式実装は 256 に右パディングする。パディング前の実データ部が一致することを確認
                self.assertEqual(len(ref_ids), 256)
                self.assertEqual(ref_ids[:len(ids)], ids)
                self.assertEqual(ref_labels[:len(labels)], labels)
                self.assertTrue(all(v == -100 for v in ref_labels[len(labels):]))
        finally:
            os.chdir(cwd)

    def test_response_loss_matches_manual_single_item_and_padding_invariance(self):
        model = make_toy_model(seed=1)
        tok = C.load_tokenizer()
        items = [
            {"id": "a", "prompt": C.format_prompt("1+1="), "response": "2"},
            {"id": "b", "prompt": C.format_prompt("output welcome"), "response": "print('welcome')"},
        ]
        res = C.response_token_losses(model, tok, items, batch_size=2)
        self.assertEqual(len(res), 2)
        for it, r in zip(items, res):
            ids, labels = C.encode_sft_example(tok, it["prompt"], it["response"])
            n_resp = sum(1 for x in labels if x != -100)
            self.assertEqual(r["n_tokens"], n_resp)
            x = torch.tensor([ids], dtype=torch.long)
            y = torch.tensor([labels], dtype=torch.long)
            with torch.no_grad():
                logits = model(x)
                manual = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            self.assertAlmostEqual(r["mean_nll"], float(manual.item()), places=5)
        # 1 件ずつ計算しても同じ（右パディングの影響を受けない）
        res_single = [C.response_token_losses(model, tok, [it], batch_size=1)[0] for it in items]
        for a, b in zip(res, res_single):
            self.assertAlmostEqual(a["mean_nll"], b["mean_nll"], places=5)

    def test_tinycodes_window_losses_matches_manual(self):
        model = make_toy_model(seed=2)
        rng = np.random.default_rng(0)
        tokens = rng.integers(0, 999, size=600).astype(np.int64)
        losses, per_win = C.tinycodes_window_losses(model, tokens, batch_size=2)
        self.assertEqual(per_win, 256)
        expected_starts = list(range(0, 600 - 256, 256))
        self.assertEqual(len(losses), len(expected_starts))
        for loss, s in zip(losses, expected_starts):
            x = torch.from_numpy(tokens[s:s + 256]).unsqueeze(0)
            y = torch.from_numpy(tokens[s + 1:s + 257]).unsqueeze(0)
            with torch.no_grad():
                manual = F.cross_entropy(model(x).reshape(-1, 1000), y.reshape(-1))
            # バッチで合計してから割るか、1 窓ごとに平均するかの浮動小数点誤差のみ許容
            self.assertAlmostEqual(float(loss), float(manual.item()), places=2)

    def test_summarize_item_losses(self):
        items = [
            {"id": "a", "n_tokens": 2, "sum_nll": 1.0, "mean_nll": 0.5, "truncated": False},
            {"id": "b", "n_tokens": 6, "sum_nll": 3.0, "mean_nll": 0.5, "truncated": False},
        ]
        s = C.summarize_item_losses(items)
        self.assertAlmostEqual(s["pooled_nll_nats_per_token"], 4.0 / 8.0)
        self.assertEqual(s["n_tokens"], 8)
        self.assertEqual(s["item_sd_nll"], 0.0)


class TestGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = C.load_tokenizer()
        cls.model = make_toy_model(seed=3)
        cls.prompt = C.format_prompt("1+1=")

    def test_greedy_matches_official_generate(self):
        ref = official_generate(self.model, self.tok, self.prompt, max_new_tokens=12, temperature=0)
        got = C.generate_with_info(self.model, self.tok, self.prompt, 12, 0.0, seed=123)
        self.assertEqual(got["text"], ref)
        self.assertTrue(ref.startswith(self.prompt))
        self.assertEqual(got["text"], self.prompt + got["response"])

    def test_sampling_matches_official_generate_under_same_seed(self):
        torch.manual_seed(999)
        ref = official_generate(self.model, self.tok, self.prompt, max_new_tokens=12, temperature=1.0)
        got = C.generate_with_info(self.model, self.tok, self.prompt, 12, 1.0, seed=999)
        self.assertEqual(got["text"], ref)

    def test_fixed_seed_reproducible_and_greedy_seed_independent(self):
        a = C.generate_with_info(self.model, self.tok, self.prompt, 16, 1.0, seed=42)
        b = C.generate_with_info(self.model, self.tok, self.prompt, 16, 1.0, seed=42)
        self.assertEqual(a["text"], b["text"])
        g1 = C.generate_with_info(self.model, self.tok, self.prompt, 16, 0.0, seed=1)
        g2 = C.generate_with_info(self.model, self.tok, self.prompt, 16, 0.0, seed=2)
        self.assertEqual(g1["text"], g2["text"])

    def test_stop_reason_and_token_count(self):
        got = C.generate_with_info(self.model, self.tok, self.prompt, 16, 0.0)
        self.assertIn(got["stopped_by"], ("eos", "max_new_tokens"))
        if got["hit_eos"]:
            self.assertLess(got["n_new_tokens"], 16)
            self.assertEqual(got["stopped_by"], "eos")
        else:
            self.assertEqual(got["n_new_tokens"], 16)
            self.assertEqual(got["stopped_by"], "max_new_tokens")


if __name__ == "__main__":
    unittest.main(verbosity=2)
