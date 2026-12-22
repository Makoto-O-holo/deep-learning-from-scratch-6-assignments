import pymupdf, os
from PIL import Image
out=r"C:\Users\MR678\AppData\Local\Temp\dlfs6_design_preview"; os.makedirs(out,exist_ok=True)
doc=pymupdf.open("experiments/report/slides_design.pdf"); print("pages",len(doc))
imgs=[]
for p in doc:
    pix=p.get_pixmap(dpi=72); imgs.append(Image.frombytes("RGB",[pix.width,pix.height],pix.samples))
for si in range(0,len(imgs),4):
    chunk=imgs[si:si+4]; w,h=chunk[0].size
    sheet=Image.new("RGB",(w*2+10,h*2+10),"white")
    for k,im in enumerate(chunk):
        r,c=divmod(k,2); sheet.paste(im,(c*(w+10),r*(h+10)))
    path=os.path.join(out,f"d_{si//4+1}.png"); sheet.save(path); print(path)
