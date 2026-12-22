from fontTools.ttLib import TTFont
from pathlib import Path
out = Path.home() / "venvs" / "fonts_noto_static"
for w, style in [(400, "Regular"), (700, "Bold")]:
    src = out / f"NotoSansJP-{style}.ttf"
    f = TTFont(str(src))
    fam = "Noto Sans JP Test"
    ps = f"NotoSansJPTest-{style}"
    for rec in f["name"].names:
        if rec.nameID in (1, 16):
            s = fam
        elif rec.nameID in (2, 17):
            s = style
        elif rec.nameID == 4:
            s = fam if style == "Regular" else f"{fam} {style}"
        elif rec.nameID == 6:
            s = ps
        elif rec.nameID == 3:
            s = ps + ";test"
        else:
            continue
        rec.string = s.encode("utf-16-be") if rec.platformID == 3 else s.encode("latin1")
    p = out / f"{ps}.ttf"
    f.save(str(p))
    print("saved", p)

from pptx import Presentation
from pptx.util import Inches, Pt
from lxml import etree
prs = Presentation()
prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
sl = prs.slides.add_slide(prs.slide_layouts[6])
tb = sl.shapes.add_textbox(Inches(0.5), Inches(0.5), Inches(12), Inches(6.5))
tf = tb.text_frame
for i, (label, fam, bold) in enumerate([
    ("Noto Sans JP regular: 学習段階は何を変えるか 0123", "Noto Sans JP", False),
    ("Noto Sans JP bold: 学習段階は何を変えるか 0123", "Noto Sans JP", True),
    ("Noto Sans JP Test regular: 学習段階は何を変えるか 0123", "Noto Sans JP Test", False),
    ("Noto Sans JP Test bold: 学習段階は何を変えるか 0123", "Noto Sans JP Test", True),
    ("Meiryo regular: 学習段階は何を変えるか 0123", "Meiryo", False),
    ("Meiryo bold: 学習段階は何を変えるか 0123", "Meiryo", True),
]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    r = p.add_run(); r.text = label
    r.font.size = Pt(28); r.font.name = fam; r.font.bold = bold
prs.save(str(Path("experiments/probes/font_test.pptx").resolve()))
print("saved pptx")
