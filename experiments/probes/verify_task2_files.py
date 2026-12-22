import hashlib
from pathlib import Path
for name in ["report_experiment2.pdf","report_experiment2.docx"]:
    a=Path("experiments/report")/name; b=Path("submission")/("task2_"+name.replace("report_experiment2","report"))
    print(name, a.exists(), b.exists(), b.stat().st_size if b.exists() else None, hashlib.sha256(a.read_bytes()).hexdigest()==hashlib.sha256(b.read_bytes()).hexdigest() if b.exists() else None)
