from pptx import Presentation
prs = Presentation("experiments/report/slides_design.pptx")
bad = []
for i, s in enumerate(prs.slides, 1):
    texts = []
    for sh in s.shapes:
        if sh.has_text_frame: texts.append(sh.text_frame.text)
        if sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells: texts.append(cell.text)
    texts.append(s.notes_slide.notes_text_frame.text if s.has_notes_slide else "")
    for t in texts:
        for kw in ["課題2", "汎化検証", "評価15", "学習66", "format_only", "RTX", "46件"]:
            if kw in t: bad.append((i, kw, t[:40]))
print("task2 keyword hits in pptx slides+notes:", len(bad))
for b in bad[:10]: print(b)
print("slides", len(prs.slides))
for i, s in enumerate(prs.slides, 1):
    title = next((sh.text_frame.text.replace("\n"," / ") for sh in s.shapes if sh.is_placeholder and sh.placeholder_format.idx == 0 and sh.has_text_frame), "")
    print(f"{i:2d} | {title[:52]}")
