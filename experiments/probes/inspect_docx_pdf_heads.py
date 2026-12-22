import pymupdf
doc = pymupdf.open("experiments/report/_report_docx_preview.pdf")
heads = ["1. 目的","2. 仮説","3. 実験方法・条件","4. 実験環境","5. 結果","6. 考察","7. 各自の担当","8. AI の利用記録","付録 成果物・データ一覧"]
for i,p in enumerate(doc,1):
    txt = p.get_text()
    for h in heads:
        if h in txt and txt.find(h) < 120:
            print("page", i, "contains heading near top:", h, "| index", txt.find(h))
    lines=[l.strip() for l in txt.splitlines() if l.strip()]
    print(f"p{i:02d} first line:", lines[0][:60] if lines else "")
