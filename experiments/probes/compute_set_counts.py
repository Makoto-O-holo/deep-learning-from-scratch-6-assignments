import json, re
from pathlib import Path
root = Path(".")
sft = json.loads((root/"codebot/tiny_codes_sft.json").read_text(encoding="utf-8"))
print("SFT total", len(sft))
add = [x for x in sft if re.fullmatch(r"[0-9]+\+[0-9]+=", x["instruction"])]
out = [x for x in sft if x["instruction"].startswith("output ")]
print("addition", len(add), "output", len(out))
# 構文チェック（common.is_valid_python と同じ compile）
def ok(s):
    try:
        compile(s, "<x>", "exec"); return True
    except Exception:
        return False
pool = [i for i,x in enumerate(sft) if not re.fullmatch(r"[0-9]+\+[0-9]+=", x["instruction"]) and not x["instruction"].startswith("output ") and ok(x["response"])]
print("pool for sampled60", len(pool), "non-python excluded", len(sft)-len(add)-len(out)-len(pool))
mf = json.loads((root/"experiments/data/manifest.json").read_text(encoding="utf-8"))
print("manifest sets", mf["sets"])
for f in ["addition_in81","addition_ood","code_in_output14","code_in_sampled60","code_ood","code_template_ood"]:
    d = json.loads((root/f"experiments/data/{f}.json").read_text(encoding="utf-8"))
    print(f, len(d))
sp = json.loads((root/"experiments/experiment2/data/split.json").read_text(encoding="utf-8"))
print("split", sp["n_train"], sp["n_eval"], "carry", sp["n_eval_carry"], "no_carry", sp["n_eval_no_carry"])
print("eval instructions", [x["instruction"] for x in sp["eval"]])
# token length
text = (root/"codebot/tiny_codes.txt").read_text(encoding="utf-8")
import sys
sys.path.insert(0, str(root/"experiments/src"))
import common as C
tok = C.load_tokenizer()
ids = tok.encode(text) if hasattr(tok, "encode") else None
print("tiny tokens", len(ids) if ids is not None else "?")
