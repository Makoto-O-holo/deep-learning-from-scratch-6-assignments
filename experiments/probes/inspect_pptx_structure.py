from pptx import Presentation
from pptx.oxml.ns import qn
from lxml import etree
prs = Presentation("experiments/report/slides_design.pptx")
print("slides", len(prs.slides), "layouts", len(prs.slide_layouts), "masters", len(prs.slide_masters))
print("--- master bg ---")
m = prs.slide_masters[0]
xml = etree.tostring(m._element, encoding="unicode")
import re
i = xml.find("<p:bg")
print(xml[i:i+260] if i>=0 else "no bg")
print("--- layouts ---")
for li, lay in enumerate(prs.slide_layouts):
    print(li, lay.name)
    for sh in lay.placeholders:
        idx = sh.placeholder_format.idx
        typ = sh.placeholder_format.type
        el = sh._element
        defr = el.findall(".//" + qn("a:defRPr"))
        szs = sorted({d.get("sz") for d in defr if d.get("sz")})
        sz = sh.text_frame.paragraphs[0].runs[0].font.size if sh.has_text_frame and sh.text_frame.paragraphs and sh.text_frame.paragraphs[0].runs else None
        print("   ph", idx, typ, "name", sh.name, "defRPr sz", szs, "run sz", sz.pt if sz else None)
print("--- slide layouts used ---")
from collections import Counter
print(Counter(s.slide_layout.name for s in prs.slides))
print("--- sample slide 1 xml text sizes ---")
s = prs.slides[0]
for sh in s.shapes:
    if sh.has_text_frame:
        print(" shape", sh.shape_type, sh.name, "ph", sh.placeholder_format.idx if sh.is_placeholder else None)
        for p in sh.text_frame.paragraphs[:3]:
            for r in p.runs[:2]:
                print("   run", repr(r.text[:20]), "sz", r.font.size.pt if r.font.size else None, "bold", r.font.bold)
