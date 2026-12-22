from pptx import Presentation
prs=Presentation()
print("masters",len(prs.slide_masters)); m=prs.slide_masters[0]
print("master shapes", [(s.shape_type,s.name) for s in m.shapes])
for i,l in enumerate(prs.slide_layouts):
    print(i, repr(l.name), [(ph.placeholder_format.idx, ph.placeholder_format.type, ph.name) for ph in l.placeholders])
