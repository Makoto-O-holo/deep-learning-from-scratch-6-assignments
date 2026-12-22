import pymupdf
doc = pymupdf.open("experiments/report/slides_design.pdf")
alltext = "".join(p.get_text() for p in doc)
for ch in ["、", "。", ","]:
    idxs=[i for i,c in enumerate(alltext) if c==ch]
    print(repr(ch), "count", len(idxs), "samples", [alltext[max(0,i-15):i+15].replace("\n","/") for i in idxs[:5]])
print("pages", len(doc))
