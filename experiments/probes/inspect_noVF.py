import pymupdf, io
from fontTools.ttLib import TTFont
doc = pymupdf.open("experiments/probes/font_test_noVF.pdf")
for f in doc[0].get_fonts(full=True):
    if "Noto" not in f[3]: continue
    basename, ext, ftype, buf = doc.extract_font(f[0])
    tt = TTFont(io.BytesIO(buf))
    nm = {n.nameID: n.toUnicode() for n in tt["name"].names if n.platformID == 3 and n.langID == 0x409}
    print(f[3], "| ps", nm.get(6), "wght", tt["OS/2"].usWeightClass, "fvar", "fvar" in tt)
doc[0].get_pixmap(dpi=110).save(r"C:\Users\MR678\AppData\Local\Temp\dlfs6_design_preview\font_test_noVF.png")
