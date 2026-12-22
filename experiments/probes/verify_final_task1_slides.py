import hashlib, re, pymupdf
from pathlib import Path
from pptx import Presentation
for a, b in [("experiments/report/slides_design.pdf", "submission/task1_slides.pdf"), ("experiments/report/slides_design.pptx", "submission/task1_slides.pptx")]:
    ha = hashlib.sha256(Path(a).read_bytes()).hexdigest(); hb = hashlib.sha256(Path(b).read_bytes()).hexdigest()
    print(b, Path(b).stat().st_size, "same", ha == hb)
doc = pymupdf.open("submission/task1_slides.pdf")
alltext = "".join(p.get_text() for p in doc)
print("pdf pages", len(doc), "| fonts", sorted({f[3] for p in doc for f in p.get_fonts()}))
print("PDF .md hits", len(re.findall(r"\.md\b", alltext, re.I)), "| 、", alltext.count("、"), "| 。", alltext.count("。"))
prs = Presentation("submission/task1_slides.pptx")
print("pptx slides", len(prs.slides))
bad_md = bad_task2 = 0
for i, s in enumerate(prs.slides, 1):
    title = next((sh.text_frame.text.replace("\n", " / ") for sh in s.shapes if sh.is_placeholder and sh.placeholder_format.idx == 0 and sh.has_text_frame), "")
    nt = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
    parts = [title, nt]
    for sh in s.shapes:
        if sh.has_text_frame: parts.append(sh.text_frame.text)
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells: parts.append(cell.text)
    joined = "\n".join(parts)
    if re.search(r"\.md\b|HYPOTHESIS|README|AI_LOG|tables_exp2", joined, re.I): bad_md += 1
    if any(k in joined for k in ["課題2", "汎化検証", "評価15", "学習66", "format_only"]): bad_task2 += 1
    print(f"{i:2d} | {title[:42]:<42} | notes={len(nt)} terms={sum(1 for l in nt.splitlines() if l.startswith('・'))}")
print("slides with md refs:", bad_md, "| slides with task2 refs:", bad_task2)
