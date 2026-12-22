import pymupdf
doc = pymupdf.open("experiments/report/report_experiment2.pdf")
print("pages", len(doc))
for i, p in enumerate(doc, 1):
    txt = p.get_text().strip().splitlines()
    head = " / ".join(txt[:3]) if txt else "<empty>"
    print(f"{i:2d}: {head[:110]}")
