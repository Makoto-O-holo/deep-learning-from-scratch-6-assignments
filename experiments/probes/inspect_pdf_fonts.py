import fitz, sys
doc = fitz.open(r"experiments/report/slides_design.pdf")
print("pages", len(doc))
for i in range(min(6, len(doc))):
    fonts = sorted({f[3] for f in doc[i].get_fonts()})
    print(i+1, fonts)
    d = doc[i].get_text("dict")
    for b in d["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if s["text"].strip():
                    print("   ", repr(s["text"][:40]), s["font"], round(s["size"],1), "flags", s["flags"])
    if i >= 2: break
