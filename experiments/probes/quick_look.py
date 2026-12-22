"""3モデルの挙動をざっと確認するスクリプト（シード固定）。"""
import os, sys, time, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import torch
from codebot.model import GPT
from codebot.tokenizer import BPETokenizer
from codebot.utils import generate

torch.manual_seed(0); random.seed(0)
tok = BPETokenizer.load_from("codebot/merge_rules.pkl")
print("vocab_size tokenizer:", tok.vocab_size, "end id:", tok.end_token_id)
for name in ["model_pretrain", "model_sft", "model_grpo"]:
    m = GPT.load_from(f"codebot/{name}.pt", device="cpu")
    n = sum(p.numel() for p in m.parameters())
    print(f"\n=== {name} params={n:,} ctx={m.max_context_len} ===")
    for instr in ["1+1=", "9+9=", "10+7=", "0+0=", "12+34="]:
        prompt = f"### Instruction:\n{instr}\n\n### Response:\n"
        t0 = time.time()
        out = generate(m, tok, prompt, max_new_tokens=32, temperature=0)
        resp = out[len(prompt):] if out.startswith(prompt) else out
        print(f"  [{instr!r}] greedy({time.time()-t0:.2f}s) -> {resp!r}")
    for instr in ["output welcome", "output moon", "Write a function that returns the area of a trapezoid"]:
        prompt = f"### Instruction:\n{instr}\n\n### Response:\n"
        out = generate(m, tok, prompt, max_new_tokens=80, temperature=0)
        resp = out[len(prompt):] if out.startswith(prompt) else out
        print(f"  [{instr[:40]!r}] -> {resp[:160]!r}")
