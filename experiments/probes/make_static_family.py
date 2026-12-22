from fontTools.ttLib import TTFont
from pathlib import Path
out = Path.home() / "venvs" / "fonts_noto_static"
fam = "Noto Sans JP Static"
for style in ("Regular", "Bold"):
    f = TTFont(str(out / f"NotoSansJP-{style}.ttf"))
    ps = f"NotoSansJPStatic-{style}"
    for rec in list(f["name"].names):
        if rec.nameID in (1, 16):
            s = fam
        elif rec.nameID in (2, 17):
            s = style
        elif rec.nameID == 4:
            s = fam if style == "Regular" else f"{fam} {style}"
        elif rec.nameID == 6:
            s = ps
        elif rec.nameID == 3:
            s = ps + ";static"
        else:
            s = None
        if s is not None:
            rec.string = s.encode("utf-16-be") if rec.platformID == 3 else s.encode("latin1")
    # 静的フォントなので STAT は除去
    for tag in ("STAT",):
        if tag in f: del f[tag]
    p = out / f"{ps}.ttf"
    f.save(str(p))
    print("saved", p, p.stat().st_size)
