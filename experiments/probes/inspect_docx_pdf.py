import pymupdf, re
doc = pymupdf.open("experiments/report/_report_docx_preview.pdf")
print("docx->pdf pages", len(doc))
for i,p in enumerate(doc,1):
    lines=[l.strip() for l in p.get_text().splitlines() if l.strip()]
    if lines and re.match(r"^(\d+\.|付録)", lines[0]):
        print("heading top page", i, ":", lines[0][:50])
alltext = "\n".join(p.get_text() for p in doc)
print("、。 counts", alltext.count("、"), alltext.count("。"))
out = __import__("pathlib").Path(r"C:\Users\MR678\AppData\Local\Temp\dlfs6_exp2docx_preview")
out.mkdir(parents=True, exist_ok=True)
for i,p in enumerate(doc,1):
    p.get_pixmap(dpi=100).save(str(out / f"d_{i:02d}.png"))
print("rendered to", out)
