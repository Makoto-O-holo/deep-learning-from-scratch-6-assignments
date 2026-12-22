import hashlib, pymupdf
from pathlib import Path
for a, b in [("experiments/report/slides_design.pdf", "submission/task1_slides.pdf"), ("experiments/report/slides_design.pptx", "submission/task1_slides.pptx")]:
    ha = hashlib.sha256(Path(a).read_bytes()).hexdigest()
    hb = hashlib.sha256(Path(b).read_bytes()).hexdigest()
    print(b, Path(b).stat().st_size, "same", ha == hb, ha[:12])
doc = pymupdf.open("submission/task1_slides.pdf")
print("pdf pages", len(doc))
fonts = set()
for p in doc:
    for f in p.get_fonts():
        fonts.add(f[3])
print("pdf fonts", sorted(fonts))
print("pdf title meta", doc.metadata.get("title"))
