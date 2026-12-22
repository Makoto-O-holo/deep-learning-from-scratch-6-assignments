import re, pymupdf
from pptx import Presentation
prs = Presentation("experiments/report/slides_design.pptx")
pat = re.compile(r"\.md\b|HYPOTHESIS|README|AI_LOG|tables_exp2", re.I)
hits = []
for i, s in enumerate(prs.slides, 1):
    parts = []
    for sh in s.shapes:
        if sh.has_text_frame: parts.append(sh.text_frame.text)
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells: parts.append(cell.text)
    parts.append(s.notes_slide.notes_text_frame.text if s.has_notes_slide else "")
    for t in parts:
        for m in pat.finditer(t):
            hits.append((i, m.group(0), t[max(0,m.start()-15):m.start()+25].replace("\n","/")))
print("md/file-reference hits in pptx (slides+notes):", len(hits))
for h in hits[:20]: print(h)
doc = pymupdf.open("experiments/report/slides_design.pdf")
alltext = "".join(p.get_text() for p in doc)
print("PDF pages", len(doc), "| .md hits in PDF:", len(re.findall(r"\.md\b", alltext, re.I)))
for kw in ["HYPOTHESIS", "README", "AI_LOG", "tables_exp2", "、", "。"]:
    print(f"  {kw}: {alltext.count(kw)}")
