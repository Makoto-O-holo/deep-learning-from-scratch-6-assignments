from pptx import Presentation
prs = Presentation("experiments/report/slides_design.pptx")
for i, s in enumerate(prs.slides, 1):
    title = ""
    for sh in s.shapes:
        if sh.is_placeholder and sh.placeholder_format.idx == 0 and sh.has_text_frame:
            title = sh.text_frame.text.replace("\n", " / ")
    note = s.notes_slide.notes_text_frame.text.splitlines()[0][:34]
    print(f"{i:2d} | {title[:44]:<44} | {note}")
