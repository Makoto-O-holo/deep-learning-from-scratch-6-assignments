"""課題2の学習・分割・生成実装の単体テスト（unittest）。

実行（CPU venv）: python -m unittest discover -s experiments/experiment2/tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "experiment2" / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "src"))
sys.path.insert(0, str(ROOT))
import common as C  # noqa: E402
import train_gen as TG  # noqa: E402
from codebot.model import GPT  # noqa: E402
from codebot.tokenizer import BPETokenizer  # noqa: E402
from codebot.utils import generate as official_generate  # noqa: E402


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = TG.load_split()
        cls.tok = BPETokenizer.load_from(str(C.TOKENIZER_PATH))

    def test_counts_and_disjoint(self):
        self.assertEqual(self.split["n_total"], 81)
        self.assertEqual(len(self.split["eval"]), 15)
        self.assertEqual(len(self.split["train"]), 66)
        tr = {(x["a"], x["b"]) for x in self.split["train"]}
        ev = {(x["a"], x["b"]) for x in self.split["eval"]}
        self.assertFalse(tr & ev)
        self.assertEqual(tr | ev, {(i, j) for i in range(1, 10) for j in range(1, 10)})

    def test_split_policy(self):
        eval_sums = sorted(x["answer"] for x in self.split["eval"])
        self.assertEqual(eval_sums, list(range(3, 18)))  # one per sum 3..17
        train_sums = {x["answer"] for x in self.split["train"]}
        self.assertEqual(train_sums, set(range(2, 19)))  # all answer values seen in training
        self.assertEqual(self.split["n_eval_carry"], 8)
        self.assertEqual(self.split["n_eval_no_carry"], 7)

    def test_sft_dataset_excludes_eval(self):
        items = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
        ds = TG.SFTDatasetSplit(items, TG.eval_instruction_set(self.split), self.tok, context_len=256)
        self.assertEqual(len(ds), 1077)
        self.assertEqual(len(ds.removed_instructions), 15)
        kept_ins = {items[i]["instruction"] for i in ds.kept_indices}
        self.assertFalse(kept_ins & TG.eval_instruction_set(self.split))
        self.assertEqual(ds.kept_indices, [i for i in range(len(items)) if i not in set(self.split["removed_sft_indices"])])
        self.assertTrue(all(len(x[0]) == 256 and len(x[1]) == 256 for x in ds.samples))

    def test_sft_example_matches_common(self):
        items = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
        ds = TG.SFTDatasetSplit(items, TG.eval_instruction_set(self.split), self.tok, context_len=256)
        for k in [0, 100, 500]:
            item = items[ds.kept_indices[k]]
            ids_ref, labels_ref = C.encode_sft_example(self.tok, C.format_prompt(item["instruction"]), item["response"])
            ids, labels = ds.samples[k]
            self.assertEqual(ids[:len(ids_ref)], ids_ref)
            self.assertEqual(labels[:len(labels_ref)], labels_ref)

    def test_all_prompts_same_token_length(self):
        lens = {len(self.tok.encode(x["prompt"])) for x in self.split["train"] + self.split["eval"]}
        self.assertEqual(lens, {22})


class TestRewards(unittest.TestCase):
    def test_official_matches_definition(self):
        self.assertEqual(TG.calculate_reward(8, "8", "official"), 1.0)
        self.assertEqual(TG.calculate_reward(8, "The answer is 8", "official"), 1.0)
        self.assertEqual(TG.calculate_reward(8, "7 8", "official"), 1.0)
        self.assertEqual(TG.calculate_reward(8, "8 7", "official"), 0.0)
        self.assertEqual(TG.calculate_reward(8, "", "official"), 0.0)
        self.assertEqual(TG.calculate_reward(10, "10", "official"), 1.0)

    def test_strict(self):
        self.assertEqual(TG.calculate_reward(8, "8", "strict"), 1.0)
        self.assertEqual(TG.calculate_reward(8, " 8\n", "strict"), 1.0)
        self.assertEqual(TG.calculate_reward(8, "The answer is 8", "strict"), 0.0)
        self.assertEqual(TG.calculate_reward(8, "18", "strict"), 0.0)

    def test_format_only(self):
        self.assertEqual(TG.calculate_reward(8, "3", "format_only"), 1.0)
        self.assertEqual(TG.calculate_reward(8, "hello 10", "format_only"), 1.0)
        self.assertEqual(TG.calculate_reward(8, "hello", "format_only"), 0.0)
        self.assertEqual(TG.calculate_reward(8, "", "format_only"), 0.0)

    def test_grade_response(self):
        g = TG.grade_response(8, "7 8")
        self.assertEqual(g["pred"], 8)
        self.assertTrue(g["correct"])
        self.assertFalse(g["strict_exact"])
        self.assertTrue(g["has_integer"])
        g2 = TG.grade_response(8, "")
        self.assertIsNone(g2["pred"])
        self.assertFalse(g2["correct"])


class TestBatchedGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizer.load_from(str(C.TOKENIZER_PATH))
        cls.split = TG.load_split()
        # 実モデル（配布 SFT）を CPU で使い、公式 generate と貪欲法を突き合わせる
        cls.model = GPT.load_from(str(C.CODEBOT_DIR / "model_sft.pt"), device="cpu")
        cls.prompts = [x["prompt"] for x in cls.split["eval"][:4]]

    def test_greedy_matches_official_generate(self):
        responses, info = TG.generate_groups_batched(self.model, self.tok, self.prompts, 1, 0.0, 8, None)
        self.assertEqual(len(responses), 4)
        for prompt, resp in zip(self.prompts, responses):
            ref = official_generate(self.model, self.tok, prompt, max_new_tokens=8, temperature=0)
            self.assertTrue(ref.startswith(prompt))
            self.assertEqual(resp, ref[len(prompt):])

    def test_group_size_duplicates_greedy(self):
        responses, _ = TG.generate_groups_batched(self.model, self.tok, self.prompts[:2], 3, 0.0, 8, None)
        self.assertEqual(len(responses), 6)
        self.assertEqual(responses[0], responses[1])
        self.assertEqual(responses[1], responses[2])
        self.assertEqual(responses[3], responses[4])

    def test_sampling_reproducible_with_generator(self):
        g1 = torch.Generator(device="cpu").manual_seed(123)
        g2 = torch.Generator(device="cpu").manual_seed(123)
        r1, i1 = TG.generate_groups_batched(self.model, self.tok, self.prompts, 2, 1.0, 8, g1)
        r2, i2 = TG.generate_groups_batched(self.model, self.tok, self.prompts, 2, 1.0, 8, g2)
        self.assertEqual(r1, r2)
        self.assertEqual(i1["hit_eos"], i2["hit_eos"])

    def test_info_consistency(self):
        responses, info = TG.generate_groups_batched(self.model, self.tok, self.prompts, 2, 0.0, 8, None)
        self.assertEqual(len(responses), len(info["hit_eos"]))
        self.assertEqual(len(responses), len(info["n_new_tokens"]))
        for resp, n, eos in zip(responses, info["n_new_tokens"], info["hit_eos"]):
            self.assertLessEqual(n, 8)
            if eos:
                self.assertLess(n, 8)
            else:
                self.assertEqual(n, 8)


class TestGRPOComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizer.load_from(str(C.TOKENIZER_PATH))
        cls.split = TG.load_split()
        torch.manual_seed(0)
        cls.model = GPT(vocab_size=1000, max_context_len=256, embed_dim=32, n_head=2,
                        n_layer=1, ff_dim=64, dropout_rate=0.0)

    def test_get_batch_mask_and_padding(self):
        prompts = [x["prompt"] for x in self.split["train"][:2]]
        responses = ["8", "12"]
        ids, mask = TG.grpo_get_batch(self.tok, prompts, responses, "cpu")
        self.assertEqual(ids.shape[0], 2)
        self.assertEqual(ids.shape[1], len(self.tok.encode(prompts[0])) + len(self.tok.encode("12")))
        for row, resp in enumerate(responses):
            p_len = len(self.tok.encode(prompts[row]))
            r_len = len(self.tok.encode(resp))
            self.assertTrue(torch.all(mask[row, :p_len] == 0))
            self.assertTrue(torch.all(mask[row, p_len:p_len + r_len] == 1))
            self.assertTrue(torch.all(mask[row, p_len + r_len:] == 0))
        self.assertTrue(torch.equal(ids[:, :22], torch.tensor([self.tok.encode(p) for p in prompts])))

    def test_grpo_loss_at_start_equals_manual(self):
        prompts = [x["prompt"] for x in self.split["train"][:2]]
        responses = ["8", "12"]
        ids, mask = TG.grpo_get_batch(self.tok, prompts, responses, "cpu")
        advantages = torch.tensor([1.0, 0.5])
        loss = TG.grpo_loss(self.model, self.model, ids, mask, advantages, epsilon=0.2)
        # 同一モデルなので ratio=1、loss = -sum(adv * 応答トークン数) / n_samples
        mask_shift = mask[:, 1:]
        expected = -(advantages.unsqueeze(1) * mask_shift).sum() / ids.size(0)
        self.assertAlmostEqual(float(loss.item()), float(expected.item()), places=4)

    def test_grpo_loss_zero_advantages_is_zero(self):
        prompts = [x["prompt"] for x in self.split["train"][:2]]
        ids, mask = TG.grpo_get_batch(self.tok, prompts, ["8", ""], "cpu")
        loss = TG.grpo_loss(self.model, self.model, ids, mask, torch.zeros(2), 0.2)
        self.assertAlmostEqual(float(loss.item()), 0.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

