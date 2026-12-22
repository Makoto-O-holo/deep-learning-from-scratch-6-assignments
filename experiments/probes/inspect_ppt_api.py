from pptx import Presentation
from pptx.util import Inches
prs=Presentation()
lay=prs.slide_layouts[1]
s=prs.slides.add_slide(lay)
print("slide placeholders:",[(p.placeholder_format.idx,p.placeholder_format.type,p.name) for p in s.placeholders])
print("master has add_shape:", hasattr(prs.slide_masters[0].shapes,'add_shape'), "layout add_shape:", hasattr(lay.shapes,'add_shape'))
print("master has background:", hasattr(prs.slide_masters[0],'background'))
theme_part = prs.slide_masters[0].part.part_related_by("http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme")
print(type(theme_part), hasattr(theme_part,'_element'), hasattr(theme_part,'blob'))
print(theme_part.blob[:120])
