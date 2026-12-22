import pymupdf, os
from pathlib import Path
out = Path(r"C:\Users\MR678\AppData\Local\Temp\dlfs6_design_preview")
out.mkdir(parents=True, exist_ok=True)
doc = pymupdf.open(r"experiments/report/slides_design.pdf")
for i in range(len(doc)):
    pix = doc[i].get_pixmap(dpi=110)
    pix.save(str(out / f"d_{i+1:02d}.png"))
print("rendered", len(doc), "pages to", out)
for i in [0, 4]:
    d = doc[i].get_text("dict")
    print("page", i+1, "bold spans:", sum(1 for b in d["blocks"] for l in b.get("lines", []) for s in l["spans"] if "Bold" in s["font"]))
# embedded font descriptor info
for f in doc[0].get_fonts(full=True):
    print("font", f[:5])
