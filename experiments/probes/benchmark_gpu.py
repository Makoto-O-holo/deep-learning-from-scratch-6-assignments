import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import torch, torch.nn.functional as F
from codebot.model import GPT
from codebot.tokenizer import BPETokenizer
from codebot.utils import generate
dev="cuda"
m = GPT.load_from("codebot/model_pretrain.pt", device=dev); m.eval()
# warmup
x=torch.randint(0,1000,(32,256),device=dev); y=torch.randint(0,1000,(32,256),device=dev)
for _ in range(2):
    logits=m(x); loss=F.cross_entropy(logits.view(-1,1000),y.view(-1))
torch.cuda.synchronize(); t0=time.time()
for _ in range(10):
    logits=m(x); loss=F.cross_entropy(logits.view(-1,1000),y.view(-1))
torch.cuda.synchronize(); print(f"fwd 32x256: {(time.time()-t0)/10*1000:.1f} ms")
m.train(); opt=torch.optim.AdamW(m.parameters(), lr=3e-4)
for _ in range(2):
    logits=m(x); loss=F.cross_entropy(logits.view(-1,1000),y.view(-1)); opt.zero_grad(); loss.backward(); opt.step()
torch.cuda.synchronize(); t0=time.time()
for _ in range(10):
    logits=m(x); loss=F.cross_entropy(logits.view(-1,1000),y.view(-1)); opt.zero_grad(); loss.backward(); opt.step()
torch.cuda.synchronize(); print(f"SFT step 32x256: {(time.time()-t0)/10*1000:.1f} ms -> 500 iters {(time.time()-t0)/10*500:.1f}s")
# generation timing serial & batched
tok=BPETokenizer.load_from("codebot/merge_rules.pkl")
m.eval(); prompt="### Instruction:\n3+5=\n\n### Response:\n"
torch.manual_seed(1); generate(m,tok,prompt,max_new_tokens=16,temperature=1.0); torch.cuda.synchronize(); t0=time.time()
for i in range(50):
    torch.manual_seed(i); generate(m,tok,prompt,max_new_tokens=16,temperature=1.0)
torch.cuda.synchronize(); print(f"serial gen avg: {(time.time()-t0)/50*1000:.1f} ms")
ids=torch.tensor(tok.encode(prompt),dtype=torch.long,device=dev).unsqueeze(0).repeat(256,1)
with torch.no_grad():
    xx=ids
    for _ in range(4):
        logits=m(xx)[:,-1,:]; nxt=logits.argmax(-1,keepdim=True); xx=torch.cat([xx,nxt],1)
torch.cuda.synchronize(); t0=time.time()
with torch.no_grad():
    xx=ids
    for _ in range(4):
        logits=m(xx)[:,-1,:]; nxt=logits.argmax(-1,keepdim=True); xx=torch.cat([xx,nxt],1)
torch.cuda.synchronize(); print(f"batched 256 4 greedy steps: {(time.time()-t0)*1000:.1f} ms")
# GRPO update cost 256x30 x2
m.train(); opt3=torch.optim.AdamW(m.parameters(), lr=7e-6)
xg=torch.randint(0,1000,(256,30),device=dev)
for _ in range(1):
    logits=m(xg)[:,:-1,:]; loss=F.softmax(logits,-1).mean(); opt3.zero_grad(); loss.backward(); opt3.step()
torch.cuda.synchronize(); t0=time.time()
for _ in range(5):
    logits=m(xg)[:,:-1,:]; loss=F.softmax(logits,-1).mean(); opt3.zero_grad(); loss.backward(); opt3.step()
torch.cuda.synchronize(); print(f"GRPO policy step 256x30: {(time.time()-t0)/5*1000:.1f} ms")
