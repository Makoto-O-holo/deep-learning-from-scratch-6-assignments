import pymupdf, re
doc = pymupdf.open("experiments/report/task1_guide.pdf")
print("pages", len(doc))
for i,p in enumerate(doc,1):
    lines=[l.strip() for l in p.get_text().splitlines() if l.strip()]
    head=lines[0][:70] if lines else ""
    print(f"{i:2d}: {head}")
print("、。:", sum(p.get_text().count("、") for p in doc), sum(p.get_text().count("。") for p in doc))
