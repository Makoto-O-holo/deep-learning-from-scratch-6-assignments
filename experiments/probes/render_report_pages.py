import pymupdf
from pathlib import Path
out = Path(r"C:\Users\MR678\AppData\Local\Temp\dlfs6_exp2report_preview")
out.mkdir(parents=True, exist_ok=True)
doc = pymupdf.open("experiments/report/report_experiment2.pdf")
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=100).save(str(out / f"p_{i:02d}.png"))
print("rendered", len(doc), "pages to", out)
