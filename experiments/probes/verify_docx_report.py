import re, zipfile
from docx import Document
from docx.oxml.ns import qn
from pathlib import Path
doc = Document("experiments/report/report_experiment2.docx")
paras = doc.paragraphs
texts = [p.text for p in paras]
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            texts.append(cell.text)
alltext = "\n".join(texts)
print("docx paragraphs", len(paras), "tables", len(doc.tables), "inline shapes", len(doc.inline_shapes))
print("Japanese 、。 count:", alltext.count("、"), alltext.count("。"))
print("，count", alltext.count("，"), "．count", alltext.count("．"))
indent_paras = []
for i,p in enumerate(paras):
    ppr = p._p.pPr
    if ppr is not None:
        ind = ppr.find(qn("w:ind"))
        if ind is not None and ind.get(qn("w:firstLineChars")) == "100":
            indent_paras.append((i, p.text[:30]))
print("firstLineChars=100 paragraphs:", len(indent_paras), "samples", indent_paras[:4])
pagebreak_heads = [(i,p.text) for i,p in enumerate(paras) if p.paragraph_format.page_break_before]
print("page_break_before headings:", len(pagebreak_heads), [h[1] for h in pagebreak_heads])
print("headings:", [p.text for p in paras if p.text.strip()[:2] in ("1.","2.","3.","4.","5.","6.","7.","8.")][:12])
html = Path("experiments/report/report_experiment2.html").read_text(encoding="utf-8")
print("HTML 、。:", html.count("、"), html.count("。"))
print("HTML text-indent rule:", "text-indent: 1em" in html)
