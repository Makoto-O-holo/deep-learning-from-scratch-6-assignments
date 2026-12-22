import json, re
from pathlib import Path
root = Path(".")
sft = json.loads((root/"codebot/tiny_codes_sft.json").read_text(encoding="utf-8"))
def ok(s):
    try:
        compile(s, "<x>", "exec"); return True
    except Exception:
        return False
add = [x for x in sft if re.fullmatch(r"[0-9]+\+[0-9]+=", x["instruction"])]
out = [x for x in sft if x["instruction"].startswith("output ")]
pool = [i for i,x in enumerate(sft) if not re.fullmatch(r"[0-9]+\+[0-9]+=", x["instruction"]) and not x["instruction"].startswith("output ") and ok(x["response"])]
print("SFT total", len(sft), "| addition", len(add), "| output", len(out), "| pool", len(pool), "| excluded non-python", len(sft)-len(add)-len(out)-len(pool))
mf = json.loads((root/"experiments/data/manifest.json").read_text(encoding="utf-8"))
print("manifest sets", mf["sets"])
print("tinycodes windows?", mf.get("tinycodes_windows"), list(mf.keys()))
sp = json.loads((root/"experiments/experiment2/data/split.json").read_text(encoding="utf-8"))
print("split", sp["n_train"], sp["n_eval"], "carry", sp["n_eval_carry"], "no_carry", sp["n_eval_no_carry"])
