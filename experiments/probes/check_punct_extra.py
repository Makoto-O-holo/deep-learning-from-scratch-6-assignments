import re
from pptx import Presentation
prs = Presentation("experiments/report/slides_design.pptx")
print("=== slide texts with Japanese punctuation or ASCII comma ===")
for i, s in enumerate(prs.slides, 1):
    texts=[]
    for sh in s.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                t="".join(r.text for r in p.runs)
                if t.strip(): texts.append(t)
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    texts.append(cell.text)
    for t in texts:
        if any(ch in t for ch in "、。,"):
            print(i, repr(t))
print("=== notes with Japanese punctuation or ASCII comma ===")
for i, s in enumerate(prs.slides, 1):
    nt = s.notes_slide.notes_text_frame.text
    for ln in nt.splitlines():
        if any(ch in ln for ch in "、。,"):
            print(i, repr(ln[:100]))
