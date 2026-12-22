from fontTools.ttLib import TTFont
from pathlib import Path
for p in [Path(r"C:\Users\MR678\venvs\fonts_noto_static\NotoSansJP-Regular.ttf"), Path(r"C:\Users\MR678\venvs\fonts_noto_static\NotoSansJP-Bold.ttf")]:
    f = TTFont(str(p))
    print("==", p.name, "wght", f["OS/2"].usWeightClass, "fsSel", hex(f["OS/2"].fsSelection), "macStyle", f["head"].macStyle)
    for n in f["name"].names:
        if n.nameID in (1,2,3,4,6,16,17,21,22,25):
            try: s = n.toUnicode()
            except Exception as e: s = f"<{e}>"
            print("  ", n.nameID, n.platformID, n.platEncID, hex(n.langID), repr(s))
    print("  tables:", [t for t in f.keys() if t in ("fvar","STAT","gvar","HVAR","MVAR","avar")])
    # 旧 VF との差分: 名前以外にデフォルトインスタンス特有のフィールド
