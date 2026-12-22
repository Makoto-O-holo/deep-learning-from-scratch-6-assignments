"""課題2（分割再学習）の実行時間見積り用ベンチマーク。"""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import torch, torch.nn.functional as F
from codebot.model import GPT
from codebot.tokenizer import BPETokenizer
from codebot.utils import generate

torch.set_num_threads(16)
tok = BPETokenizer.load_from("codebot/merge_rules.pkl")

# prompt token lengths for GRPO 81 prompts
lens = []
for i in range(1, 10):
    for j in range(1, 10):
        p = f"### Instruction:\n{i}+{j}=\n\n### Response:\n"
        lens.append(len(tok.encode(p)))
print("GRPO prompt token lengths: min", min(lens), "max", max(lens), "unique", sorted(set(lens)))

# check answer token lengths and EOS behavior on SFT model
m = GPT.load_from("codebot/model_sft.pt", device="cpu"); m.eval()
prompt = "### Instruction:\n3+5=\n\n### Response:\n"
t0 = time.time()
for _ in range(50):
    torch.manual_seed(1)
    out = generate(m, tok, prompt, max_new_tokens=16, temperature=1.0)
dt = (time.time() - t0) / 50
print(f"serial sample 1 gen (SFT, T=1, max16): {dt*1000:.1f} ms; example resp={out[len(prompt):]!r}")

# answer lengths (response + EOS tokens)
ans_lens = []
for i in range(1, 10):
    for j in range(1, 10):
        ans_lens.append(len(tok.encode(f"{i+j}<|endoftext|>")))
print("answer(+eos) token lengths: min", min(ans_lens), "max", max(ans_lens), "unique", sorted(set(ans_lens)))

# batched generation timing B=256, ~prompt len ~22 + generate 4 steps
B = 256
ids = torch.tensor(tok.encode(prompt), dtype=torch.long).unsqueeze(0).repeat(B, 1)
# position/pad not an issue if all same prompt length
t0 = time.time()
with torch.no_grad():
    x = ids
    for step in range(4):
        logits = m(x)[:, -1, :]
        nxt = torch.argmax(logits, dim=-1, keepdim=True)
        x = torch.cat([x, nxt], dim=1)
print(f"batched B=256 4-step argmax: {time.time()-t0:.2f}s")

# SFT step benchmark (train mode)
m2 = GPT.load_from("codebot/model_pretrain.pt", device="cpu"); m2.train()
opt = torch.optim.AdamW(m2.parameters(), lr=3e-4)
x = torch.randint(0, 1000, (32, 256)); y = torch.randint(0, 1000, (32, 256))
t0 = time.time()
for _ in range(3):
    logits = m2(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    opt.zero_grad(); loss.backward(); opt.step()
print(f"SFT train step 32x256: {(time.time()-t0)/3:.2f}s/step -> 500 iters ~ {(time.time()-t0)/3*500/60:.1f} min")

# GRPO update cost: batch 256 x len ~30 forward (with logits over vocab for all tokens) + backward, twice
B = 256; L = 30
m3 = GPT.load_from("codebot/model_pretrain.pt", device="cpu"); m3.train()
opt3 = torch.optim.AdamW(m3.parameters(), lr=7e-6)
x = torch.randint(0, 1000, (B, L)); mask = torch.ones(B, L)
t0 = time.time()
for _ in range(2):
    logits = m3(x)[:, :-1, :]
    probs = F.softmax(logits, dim=-1)
    loss = probs.mean()
    opt3.zero_grad(); loss.backward(); opt3.step()
print(f"GRPO policy fwd+bwd 256x30: {(time.time()-t0)/2:.2f}s per update -> 2 updates ~ {(time.time()-t0):.2f}s/iter")
