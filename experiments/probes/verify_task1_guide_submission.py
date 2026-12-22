import hashlib, pymupdf
from pathlib import Path
for name in ["task1_guide.pdf","task1_guide.docx"]:
    a=Path("experiments/report")/name; b=Path("submission")/name
    print(name, b.stat().st_size, hashlib.sha256(a.read_bytes()).hexdigest()==hashlib.sha256(b.read_bytes()).hexdigest())
doc=pymupdf.open("submission/task1_guide.pdf")
print("pages", len(doc), "| 、。", sum(p.get_text().count("、") for p in doc), sum(p.get_text().count("。") for p in doc))
