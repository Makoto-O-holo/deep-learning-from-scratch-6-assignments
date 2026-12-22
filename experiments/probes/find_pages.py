import pymupdf, os
out=r"C:\Users\MR678\AppData\Local\Temp\dlfs6_preview"
doc=pymupdf.open("experiments/report/report.pdf")
for i,p in enumerate(doc):
    t=p.get_text()
    keys=[k for k in ["表 B.","表4.","表5.","表7.","3.1 実行環境","5.3 足し算"] if k in t]
    if keys:
        pix=p.get_pixmap(dpi=110); path=os.path.join(out,f"rpage_{i+1}.png"); pix.save(path); print(i+1,keys,path)
