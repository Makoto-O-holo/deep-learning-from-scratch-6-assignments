import pymupdf, io
from fontTools.ttLib import TTFont
for pdf in ["experiments/report/slides_design.pdf", "experiments/probes/font_test.pdf"]:
    print("=====", pdf)
    doc = pymupdf.open(pdf)
    for f in doc[0].get_fonts(full=True):
        xref = f[0]; name = f[3]
        if "Noto" not in name: continue
        try:
            basename, ext, ftype, buf = doc.extract_font(xref)
            tt = TTFont(io.BytesIO(buf))
            nm = {n.nameID: n.toUnicode() for n in tt["name"].names if n.platformID == 3 and n.langID == 0x409}
            print(name, "| extracted", basename, ext, len(buf), "| name1", nm.get(1), "name2", nm.get(2), "name4", nm.get(4), "name6", nm.get(6), "| wght", tt["OS/2"].usWeightClass, "fvar", ("fvar" in tt))
        except Exception as e:
            print(name, "ERR", e)
