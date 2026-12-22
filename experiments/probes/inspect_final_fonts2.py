import pymupdf, io
from fontTools.ttLib import TTFont
for pdf in ["experiments/probes/font_test_final2.pdf", "experiments/report/slides_design.pdf"]:
    print("=====", pdf)
    doc = pymupdf.open(pdf)
    for f in doc[0].get_fonts(full=True):
        if "Noto" not in f[3]: continue
        basename, ext, ftype, buf = doc.extract_font(f[0])
        tt = TTFont(io.BytesIO(buf))
        nm = {n.nameID: n.toUnicode() for n in tt["name"].names if n.platformID == 3 and n.langID == 0x409}
        print(f[3], "| ps", nm.get(6), "wght", tt["OS/2"].usWeightClass, "fvar", "fvar" in tt)
