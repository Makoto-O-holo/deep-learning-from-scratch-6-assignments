import pymupdf
from pathlib import Path
doc = pymupdf.open("experiments/probes/font_test.pdf")
out = Path(r"C:\Users\MR678\AppData\Local\Temp\dlfs6_design_preview\font_test.png")
doc[0].get_pixmap(dpi=110).save(str(out))
for f in doc[0].get_fonts(): print(f)
