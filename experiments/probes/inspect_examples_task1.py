import json
from pathlib import Path
p = Path("experiments/results/group1/main_20261217/examples.json")
print(p.exists())
if p.exists():
    d=json.loads(p.read_text(encoding="utf-8"))
    print(type(d), list(d.keys())[:20] if isinstance(d,dict) else len(d))
    print(json.dumps(d, ensure_ascii=False, indent=1)[:4000])
