from PIL import Image; import glob, os
p=r"C:\Users\MR678\AppData\Local\Temp\dlfs6_preview"
ims=[Image.open(f) for f in sorted(glob.glob(os.path.join(p,"gl_*.png")), key=lambda x:int(x.split("_")[-1].split(".")[0]))]
for si in range(0,len(ims),4):
    ch=ims[si:si+4]; w,h=ch[0].size; sheet=Image.new("RGB",(w*2+8,h*2+8),"white")
    for k,im in enumerate(ch): r,c=divmod(k,2); sheet.paste(im,(c*(w+8),r*(h+8)))
    sheet.save(os.path.join(p,f"glsheet_{si//4+1}.png")); print(si//4+1, sheet.size)
