from pptx import Presentation
from lxml import etree
prs=Presentation(); m=prs.slide_masters[0]
tp=m.part.part_related_by("http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme")
root=etree.fromstring(tp.blob)
ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
print([c.tag.split('}')[1] for c in root])
print(etree.tostring(root.find('.//a:fontScheme',ns),pretty_print=True).decode()[:1200])
print(etree.tostring(root.find('.//a:clrScheme',ns),pretty_print=True).decode()[:1500])
lay=prs.slide_layouts[1]
print("layout ph xml sample:")
for ph in lay.placeholders:
    if ph.placeholder_format.idx==1:
        print(etree.tostring(ph._element,pretty_print=True).decode()[:1800])
print("master txStyles:")
print(etree.tostring(m.element.find('p:txStyles',{'p':'http://schemas.openxmlformats.org/presentationml/2006/main'}),pretty_print=True).decode()[:1200])
