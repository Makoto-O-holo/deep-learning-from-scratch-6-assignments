import hashlib, pymupdf
from pathlib import Path
from pptx import Presentation
for a, b in [("experiments/report/slides_design.pdf", "submission/task1_slides.pdf"), ("experiments/report/slides_design.pptx", "submission/task1_slides.pptx")]:
    ha = hashlib.sha256(Path(a).read_bytes()).hexdigest(); hb = hashlib.sha256(Path(b).read_bytes()).hexdigest()
    print(b, Path(b).stat().st_size, "same", ha == hb)
doc = pymupdf.open("submission/task1_slides.pdf")
print("pdf pages", len(doc))
fonts = sorted({f[3] for p in doc for f in p.get_fonts()})
print("pdf fonts", fonts)
alltext = "".join(p.get_text() for p in doc)
print("Japanese punctuation counts: 、=", alltext.count("、"), "。=", alltext.count("。"))
prs = Presentation("submission/task1_slides.pptx")
print("pptx slides", len(prs.slides))
bad = 0
for i, s in enumerate(prs.slides, 1):
    title = next((sh.text_frame.text.replace("\n", " / ") for sh in s.shapes if sh.is_placeholder and sh.placeholder_format.idx == 0 and sh.has_text_frame), "")
    nt = s.notes_slide.notes_text_frame.text
    if any(k in nt or k in title for k in ["課題2", "汎化検証", "評価15", "学習66"]): bad += 1
    print(f"{i:2d} | {title[:42]:<42} | notes={len(nt)} terms={sum(1 for l in nt.splitlines() if l.startswith('・'))}")
print("task2 hits in titles/notes:", bad)
