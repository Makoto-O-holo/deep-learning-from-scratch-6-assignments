import hashlib, pymupdf, re
from pathlib import Path
for a,b in [("experiments/report/report_experiment2.pdf","submission/task2_report.pdf")]:
    ha=hashlib.sha256(Path(a).read_bytes()).hexdigest(); hb=hashlib.sha256(Path(b).read_bytes()).hexdigest()
    print(b, Path(b).stat().st_size, "same", ha==hb)
doc = pymupdf.open("submission/task2_report.pdf")
text = "\n".join(p.get_text() for p in doc)
print("pages", len(doc))
print("has raw log line:", '"instruction": "1+2="' in text, "| has 99.96:", "99.96" in text, "| has 45.7:", "45.7" in text)
print("md refs:", len(re.findall(r"\.md\b|HYPOTHESIS|README|AI_LOG", text, re.I)))
for kw in ["1. 目的","2. 仮説","3. 実験方法・条件","4. 実験環境","5. 結果","6. 考察","7. 各自の担当","8. AI の利用記録","付録 成果物・データ一覧"]:
    print(kw, any(p.get_text().strip().startswith(kw) for p in doc))
