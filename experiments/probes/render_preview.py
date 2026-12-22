import pymupdf, os
from PIL import Image
out=r"C:\Users\MR678\AppData\Local\Temp\dlfs6_preview"; os.makedirs(out,exist_ok=True)
def sheets(pdf, prefix, cols, rows, dpi):
    doc=pymupdf.open(pdf); print(pdf,"pages:",len(doc))
    imgs=[]
    for p in doc:
        pix=p.get_pixmap(dpi=dpi); img=Image.frombytes("RGB",[pix.width,pix.height],pix.samples); imgs.append(img)
    per=cols*rows
    for si in range(0,len(imgs),per):
        chunk=imgs[si:si+per]; w=max(i.width for i in chunk); h=max(i.height for i in chunk)
        sheet=Image.new("RGB",(w*cols+10*(cols-1),h*rows+10*(rows-1)),"white")
        for k,im in enumerate(chunk):
            r,c=divmod(k,cols); sheet.paste(im,(c*(w+10),r*(h+10)))
        path=os.path.join(out,f"{prefix}_{si//per+1}.png"); sheet.save(path); print(path,sheet.size)
sheets(r"experiments/report/slides.pdf","slides",2,2,72)
sheets(r"experiments/report/report.pdf","report",2,2,65)
