import pymupdf, re
doc = pymupdf.open("experiments/report/report_experiment2.pdf")
text = "\n".join(p.get_text() for p in doc)
print("pages", len(doc), "chars", len(text))
for kw in [".md", "HYPOTHESIS", "README", "AI_LOG", "大幅", "劇的", "非常に", "極めて", "驚く", "完璧", "画期的"]:
    print(kw, len(re.findall(re.escape(kw), text, re.I)))
# section heading pages
for i,p in enumerate(doc,1):
    lines=[l.strip() for l in p.get_text().splitlines() if l.strip()]
    if lines and re.match(r"^(\d+\.|付録)", lines[0]):
        print("heading top page", i, ":", lines[0][:50])
