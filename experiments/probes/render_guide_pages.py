import pymupdf
from pathlib import Path
out = Path(r"C:\Users\MR678\AppData\Local\Temp\dlfs6_task1guide_preview")
out.mkdir(parents=True, exist_ok=True)
doc = pymupdf.open("experiments/report/task1_guide.pdf")
for i,p in enumerate(doc,1):
    p.get_pixmap(dpi=100).save(str(out / f"g_{i:02d}.png"))
print("rendered", len(doc))
