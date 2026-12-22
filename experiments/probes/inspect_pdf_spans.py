import pymupdf
d=pymupdf.open("experiments/report/slides_design.pdf")
for pno in [1,2,4]:
    page=d[pno-1]
    print("=== page",pno)
    for b in page.get_text("dict")["blocks"][:12]:
        if "lines" not in b: continue
        for l in b["lines"]:
            for sp in l["spans"]:
                if sp["text"].strip():
                    print(f"  size={sp['size']:.1f} color={sp['color']:#06x} font={sp['font']} text={sp['text'][:35]!r}")
