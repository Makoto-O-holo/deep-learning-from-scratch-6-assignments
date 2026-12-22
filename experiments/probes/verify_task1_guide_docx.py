from docx import Document
from docx.oxml.ns import qn
from pathlib import Path
doc = Document("experiments/report/task1_guide.docx")
paras = doc.paragraphs
texts = [p.text for p in paras]
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells: texts.append(cell.text)
alltext = "\n".join(texts)
print("docx paragraphs", len(paras), "tables", len(doc.tables), "images", len(doc.inline_shapes))
print("、。:", alltext.count("、"), alltext.count("。"), "| ，:", alltext.count("，"), "．:", alltext.count("．"))
print("indent paras:", sum(1 for p in paras if p._p.pPr is not None and p._p.pPr.find(qn("w:ind")) is not None and p._p.pPr.find(qn("w:ind")).get(qn("w:firstLineChars"))=="100"))
print("page-break headings:", [p.text for p in paras if p.paragraph_format.page_break_before])
