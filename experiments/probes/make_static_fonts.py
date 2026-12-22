from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from pathlib import Path
src = Path(r"C:\Windows\Fonts\NotoSansJP-VF.ttf")
out = Path.home() / "venvs" / "fonts_noto_static"
out.mkdir(parents=True, exist_ok=True)
for w, style, ps in [(400, "Regular", "NotoSansJP-Regular"), (700, "Bold", "NotoSansJP-Bold")]:
    f = TTFont(str(src))
    inst = instantiateVariableFont(f, {"wght": w}, inplace=True, updateFontNames=False)
    name = inst["name"]
    for rec in list(name.names):
        if rec.nameID in (1, 16):
            rec.string = "Noto Sans JP".encode("utf-16-be") if rec.platformID == 3 else b"Noto Sans JP"
        elif rec.nameID in (2, 17):
            rec.string = style.encode("utf-16-be") if rec.platformID == 3 else style.encode("latin1")
        elif rec.nameID == 4:
            full = "Noto Sans JP" if style == "Regular" else f"Noto Sans JP {style}"
            rec.string = full.encode("utf-16-be") if rec.platformID == 3 else full.encode("latin1")
        elif rec.nameID == 6:
            rec.string = ps.encode("utf-16-be") if rec.platformID == 3 else ps.encode("latin1")
        elif rec.nameID == 3:
            rec.string = (ps + ";static").encode("utf-16-be") if rec.platformID == 3 else (ps + ";static").encode("latin1")
    # 重複レコードを整理
    seen = {}
    for rec in name.names:
        key = (rec.nameID, rec.platformID, rec.platEncID, rec.langID)
        seen[key] = rec
    name.names = list(seen.values())
    inst["OS/2"].usWeightClass = w
    if style == "Bold":
        inst["OS/2"].fsSelection = (inst["OS/2"].fsSelection & ~0x40) | 0x20
        inst["head"].macStyle = (inst["head"].macStyle | 0x01)
    else:
        inst["OS/2"].fsSelection = (inst["OS/2"].fsSelection & ~0x20) | 0x40
        inst["head"].macStyle = (inst["head"].macStyle & ~0x01)
    p = out / f"{ps}.ttf"
    inst.save(str(p))
    print("saved", p, p.stat().st_size)
    f2 = TTFont(str(p)); print("  names:", [(n.nameID, n.toUnicode()) for n in f2["name"].names if n.nameID in (1,2,4,6,16,17)][:6], "wght", f2["OS/2"].usWeightClass)
