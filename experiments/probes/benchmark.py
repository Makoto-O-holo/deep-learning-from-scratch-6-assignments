"""CPU推論の速度計測（評価時間見積り用）。"""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.nn.functional as F
from codebot.model import GPT
from codebot.tokenizer import BPETokenizer
from codebot.utils import generate

print("threads:", torch.get_num_threads())
m = GPT.load_from("codebot/model_sft.pt", device="cpu"); m.eval()
ids = np.fromfile("codebot/tiny_codes.bin", dtype=np.uint16)
x = torch.tensor(ids[:32*256].reshape(32, 256).astype(np.int64))
y = torch.tensor(ids[1:32*256+1].reshape(32, 256).astype(np.int64))
torch.set_num_threads(max(1, os.cpu_count()//2))
t0=time.time()
with torch.no_grad():
    for _ in range(5):
        logits = m(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
print(f"forward 32x256: {(time.time()-t0)/5:.3f}s/batch, loss={loss.item():.3f}")

tok = BPETokenizer.load_from("codebot/merge_rules.pkl")
prompt = "### Instruction:\noutput moon\n\n### Response:\n"
t0=time.time(); out = generate(m, tok, prompt, max_new_tokens=128, temperature=0); t1=time.time()-t0
print(f"greedy 128: {t1:.2f}s  resp_len={len(out)-len(prompt)}  {out[len(prompt):]!r}")
torch.manual_seed(0)
t0=time.time(); out = generate(m, tok, prompt, max_new_tokens=128, temperature=1.0); t1=time.time()-t0
print(f"sample 128: {t1:.2f}s  resp_len={len(out)-len(prompt)}  {out[len(prompt):]!r}")
print("cpu count:", os.cpu_count())
