"""プレゼン用デザインキット（スライドマスター／レイアウト管理・Noto Sans JP・白背景固定・句読点「，」「．」）。

フォント名は "Noto Sans JP Static"（Noto Sans JP の静的版 Regular/Bold をユーザーフォントとして登録した
ファミリ）。Windows 11 のシステム可変フォント "Noto Sans JP" は PowerPoint が Thin 固定で描画してしまう
ため、書体は同じ Noto Sans JP の静的版をテーマフォントに指定している。


主な機能:
- テーマ（フォント・配色）とスライドマスター（白背景・上部アクセントバー・フッタ・スライド番号）を設定
- カスタムレイアウト（表紙／章扉・結論／見出し＋本文／2カラム／3カラム比較／見出し＋図解）を定義し、
  各スライドはレイアウトのプレースホルダ（キッカー・見出し・本文）を使ってテキストを配置する
- フォントはすべてテーマ経由（Noto Sans JP Static）。個別の run にフォント名を直接指定しないため、
  スライドマスターのテーマフォント変更で全スライドを一括変更できる
- 句読点は「，」「．」に自動正規化（スライド本文・表・発表者ノートすべて）
- 18pt 未満の文字サイズは使用禁止（assert で防止）
"""
from __future__ import annotations

import copy
import uuid
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
AMBER = RGBColor(0xD9, 0x77, 0x06)
SLATE = RGBColor(0x64, 0x74, 0x8B)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_BLUE = RGBColor(0xDB, 0xEA, 0xFE)
PALE_AMBER = RGBColor(0xFE, 0xF3, 0xC7)
MID_GRAY = RGBColor(0x94, 0xA3, 0xB8)
RGBColor = RGBColor  # re-export for build scripts

FONT = "Noto Sans JP Static"
SLIDE_W = 13.333
SLIDE_H = 7.5
MIN_PT = 18
EMU = 914400

A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
NSMAP = {"a": A_NS, "p": P_NS}


def clean_text(text) -> str:
    """句読点を「，」「．」に固定する（スライド・ノート共通）。"""
    if text is None:
        return ""
    return str(text).replace("、", "，").replace("。", "．")


def _emu(inch: float) -> str:
    return str(int(round(inch * EMU)))


def _a(tag: str) -> str:
    return f"{{{A_NS}}}{tag}"


def _p(tag: str) -> str:
    return f"{{{P_NS}}}{tag}"


# ---------------------------------------------------------------------------
# マスター・レイアウト XML ヘルパー
# ---------------------------------------------------------------------------
def _find_ph_sp(layout, idx: int):
    for sp in layout.element.findall(".//" + _p("sp")):
        ph = sp.find("./" + _p("nvSpPr") + "/" + _p("nvPr") + "/" + _p("ph"))
        if ph is None:
            continue
        idx_attr = ph.get("idx")
        # idx 属性が省略されているタイトル系プレースホルダは idx=0 とみなす
        if idx_attr == str(idx) or (idx_attr is None and idx == 0):
            return sp
    return None


def _max_shape_id(sp_tree) -> int:
    ids = []
    for c in sp_tree.iter(_p("cNvPr")):
        try:
            ids.append(int(c.get("id", "0")))
        except ValueError:
            pass
    return max(ids) if ids else 1


def _set_xfrm(sp, x, y, w, h):
    spPr = sp.find(_p("spPr"))
    old = spPr.find(_a("xfrm"))
    if old is not None:
        spPr.remove(old)
    xfrm = etree.SubElement(spPr, _a("xfrm"))
    spPr.remove(xfrm)
    spPr.insert(0, xfrm)
    off = etree.SubElement(xfrm, _a("off")); off.set("x", _emu(x)); off.set("y", _emu(y))
    ext = etree.SubElement(xfrm, _a("ext")); ext.set("cx", _emu(w)); ext.set("cy", _emu(h))


def _style_placeholder(sp, x, y, w, h, size, bold=False, color="0F172A", align="l", anchor="t",
                       prompt="テキスト", bullet=None, line_spacing: float | None = None, space_after_pt: int = 0):
    assert size >= MIN_PT
    _set_xfrm(sp, x, y, w, h)
    txBody = sp.find(_p("txBody"))
    bodyPr = txBody.find(_a("bodyPr"))
    if bodyPr is None:
        bodyPr = etree.Element(_a("bodyPr")); txBody.insert(0, bodyPr)
    bodyPr.set("wrap", "square")
    bodyPr.set("anchor", {"t": "t", "ctr": "ctr", "b": "b"}[anchor])
    bodyPr.set("lIns", "45720"); bodyPr.set("rIns", "45720"); bodyPr.set("tIns", "27432"); bodyPr.set("bIns", "27432")
    # 既存の lstStyle / p を削除
    for child in list(txBody):
        if child.tag in (_a("lstStyle"), _a("p")):
            txBody.remove(child)
    algn = {"l": "l", "ctr": "ctr", "r": "r"}[align]
    ls = f'<a:lnSpc><a:spcPct val="{int(line_spacing * 100000)}"/></a:lnSpc>' if line_spacing else ""
    sa = f'<a:spcAft><a:spcPts val="{space_after_pt * 100}"/></a:spcAft>' if space_after_pt else ""
    bullet_xml = f'<a:buChar char="{bullet}"/>' if bullet else "<a:buNone/>"
    lst_xml = (
        f'<a:lstStyle xmlns:a="{A_NS}">'
        f'<a:lvl1pPr algn="{algn}" marL="0" indent="0" eaLnBrk="1" latinLnBrk="0" hangingPunct="1">'
        f'<a:spcBef><a:spcPts val="0"/></a:spcBef>{sa}{ls}{bullet_xml}'
        f'<a:defRPr sz="{int(size * 100)}" b="{1 if bold else 0}" kern="1200">'
        f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        f'</a:defRPr></a:lvl1pPr></a:lstStyle>'
    )
    lst = etree.fromstring(lst_xml)
    txBody.insert(1, lst)
    p = etree.SubElement(txBody, _a("p"))
    r = etree.SubElement(p, _a("r"))
    rPr = etree.SubElement(r, _a("rPr")); rPr.set("lang", "ja-JP")
    t = etree.SubElement(r, _a("t")); t.text = clean_text(prompt)


def _clone_placeholder(layout, src_sp, new_idx: int, name: str):
    sp = copy.deepcopy(src_sp)
    cNvPr = sp.find(".//" + _p("cNvPr"))
    cNvPr.set("id", str(_max_shape_id(layout.element.find(".//" + _p("spTree"))) + 1))
    cNvPr.set("name", name)
    ph = sp.find("./" + _p("nvSpPr") + "/" + _p("nvPr") + "/" + _p("ph"))
    ph.set("idx", str(new_idx))
    ph.set("type", "body")
    layout.element.find(".//" + _p("spTree")).append(sp)
    return sp


def _remove_ph(layout, idx: int):
    sp = _find_ph_sp(layout, idx)
    if sp is not None:
        sp.getparent().remove(sp)


def _add_rect_to_layout(layout, x, y, w, h, color):
    spTree = layout.element.find(".//" + _p("spTree"))
    sid = _max_shape_id(spTree) + 1
    xml = (
        f'<p:sp xmlns:p="{P_NS}" xmlns:a="{A_NS}">'
        f'<p:nvSpPr><p:cNvPr id="{sid}" name="Layout Accent {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{_emu(x)}" y="{_emu(y)}"/><a:ext cx="{_emu(w)}" cy="{_emu(h)}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        f'<a:ln><a:noFill/></a:ln></p:spPr>'
        f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody></p:sp>'
    )
    spTree.append(etree.fromstring(xml))


def _add_textbox_to_master(master, x, y, w, h, text: str, size: int, color: str,
                           bold=False, align="l", field: str | None = None):
    spTree = master.element.find(".//" + _p("spTree"))
    sid = _max_shape_id(spTree) + 1
    algn = {"l": "l", "ctr": "ctr", "r": "r"}[align]
    if field == "slidenum":
        fid = "{" + str(uuid.uuid4()).upper() + "}"
        run_xml = (
            f'<a:fld id="{fid}" type="slidenum">'
            f'<a:rPr lang="ja-JP" sz="{size * 100}" b="{1 if bold else 0}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:rPr>'
            f'<a:t>‹#›</a:t></a:fld>'
        )
    else:
        run_xml = (
            f'<a:r><a:rPr lang="ja-JP" sz="{size * 100}" b="{1 if bold else 0}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:rPr>'
            f'<a:t>{clean_text(text)}</a:t></a:r>'
        )
    xml = (
        f'<p:sp xmlns:p="{P_NS}" xmlns:a="{A_NS}">'
        f'<p:nvSpPr><p:cNvPr id="{sid}" name="Master Text {sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{_emu(x)}" y="{_emu(y)}"/><a:ext cx="{_emu(w)}" cy="{_emu(h)}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" lIns="0" rIns="0" tIns="0" bIns="0" anchor="ctr"/><a:lstStyle/>'
        f'<a:p><a:pPr algn="{algn}"/>{run_xml}</a:p></p:txBody></p:sp>'
    )
    spTree.append(etree.fromstring(xml))


def _add_rect_to_master(master, x, y, w, h, color):
    spTree = master.element.find(".//" + _p("spTree"))
    sid = _max_shape_id(spTree) + 1
    xml = (
        f'<p:sp xmlns:p="{P_NS}" xmlns:a="{A_NS}">'
        f'<p:nvSpPr><p:cNvPr id="{sid}" name="Master Bar {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{_emu(x)}" y="{_emu(y)}"/><a:ext cx="{_emu(w)}" cy="{_emu(h)}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        f'<a:ln><a:noFill/></a:ln></p:spPr>'
        f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody></p:sp>'
    )
    spTree.append(etree.fromstring(xml))


def _set_scheme_color(clr_scheme, tag, hex_color):
    el = clr_scheme.find(_a(tag))
    if el is None:
        return
    for ch in list(el):
        el.remove(ch)
    c = etree.SubElement(el, _a("srgbClr")); c.set("val", hex_color)


def _configure_theme(prs):
    master = prs.slide_masters[0]
    theme_part = master.part.part_related_by(
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme"
    )
    root = etree.fromstring(theme_part.blob)
    fs = root.find(".//" + _a("fontScheme"))
    for tag in ("majorFont", "minorFont"):
        el = fs.find(_a(tag))
        for sub in ("latin", "ea", "cs"):
            ch = el.find(_a(sub))
            if ch is not None:
                ch.set("typeface", FONT)
        for f in el.findall(_a("font")):
            if f.get("script") == "Jpan":
                f.set("typeface", FONT)
    ans = dict(fs.attrib); ans["name"] = FONT; fs.attrib.update(ans)
    cs = root.find(".//" + _a("clrScheme"))
    colors = {
        "dk1": "0F172A", "lt1": "FFFFFF", "dk2": "0F172A", "lt2": "F1F5F9",
        "accent1": "2563EB", "accent2": "D97706", "accent3": "64748B", "accent4": "0F172A",
        "accent5": "1D4ED8", "accent6": "94A3B8", "hlink": "2563EB", "folHlink": "64748B",
    }
    for k, v in colors.items():
        _set_scheme_color(cs, k, v)
    theme_part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def configure_template(prs, footer_text: str):
    """スライドマスターとレイアウトを設定する。"""
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    master = prs.slide_masters[0]
    # 白背景固定（マスター）
    master.background.fill.solid()
    master.background.fill.fore_color.rgb = WHITE
    _configure_theme(prs)
    # マスター装飾：上部バー・フッタ・スライド番号フィールド
    _add_rect_to_master(master, 0, 0, SLIDE_W, 0.12, "2563EB")
    _add_textbox_to_master(master, 0.6, 6.92, 10.5, 0.4, footer_text, 18, "64748B", align="l")
    _add_textbox_to_master(master, 12.1, 6.92, 0.9, 0.4, "", 18, "64748B", bold=True, align="r", field="slidenum")

    layouts = list(prs.slide_layouts)

    def prep_layout(layout, name):
        layout.element.cSld.set("name", name)
        for idx in (10, 11, 12):
            _remove_ph(layout, idx)

    def add_kicker(layout, src_idx=1):
        src = _find_ph_sp(layout, src_idx)
        if src is None:
            raise RuntimeError(f"layout {layout.name}: source placeholder {src_idx} not found")
        k = _clone_placeholder(layout, src, 20, "Kicker Placeholder")
        _style_placeholder(k, 0.75, 0.36, 11.9, 0.45, 20, bold=True, color="2563EB", align="l", anchor="ctr", prompt="キッカー")

    def style_title(layout, title_size=32):
        sp = _find_ph_sp(layout, 0)
        _style_placeholder(sp, 0.75, 0.82, 11.9, 1.0, title_size, bold=True, color="0F172A", align="l", anchor="ctr", prompt="見出し")

    # 0: 表紙
    lay0 = layouts[0]
    prep_layout(lay0, "表紙")
    _style_placeholder(_find_ph_sp(lay0, 0), 0.9, 1.35, 11.4, 2.45, 44, bold=True, color="0F172A", align="l", anchor="ctr", prompt="タイトル")
    _style_placeholder(_find_ph_sp(lay0, 1), 0.9, 3.95, 11.4, 2.3, 24, bold=False, color="64748B", align="l", anchor="t", prompt="サブタイトル・日付・班名・URL")
    _add_rect_to_layout(lay0, 0.45, 1.45, 0.12, 2.35, "D97706")

    # 2: 章扉・結論（大メッセージ）
    lay2 = layouts[2]
    prep_layout(lay2, "章扉・結論")
    add_kicker(lay2, src_idx=1)
    _style_placeholder(_find_ph_sp(lay2, 0), 0.8, 1.05, 11.8, 2.25, 42, bold=True, color="0F172A", align="l", anchor="t", prompt="大メッセージ")
    _style_placeholder(_find_ph_sp(lay2, 1), 0.8, 3.5, 11.8, 2.85, 28, bold=False, color="0F172A", align="l", anchor="t", prompt="補足・要点")

    # 1: 見出し＋本文
    lay1 = layouts[1]
    prep_layout(lay1, "見出し＋本文")
    style_title(lay1)
    add_kicker(lay1)
    _style_placeholder(_find_ph_sp(lay1, 1), 0.75, 1.95, 11.9, 4.7, 24, bold=False, color="0F172A", align="l", anchor="t", prompt="本文", line_spacing=1.1, space_after_pt=8)

    # 3: 2カラム
    lay3 = layouts[3]
    prep_layout(lay3, "2カラム")
    style_title(lay3)
    add_kicker(lay3, src_idx=1)
    _style_placeholder(_find_ph_sp(lay3, 1), 0.65, 1.85, 5.95, 4.75, 24, bold=False, color="0F172A", align="l", anchor="t", prompt="左カラム", line_spacing=1.08, space_after_pt=6)
    _style_placeholder(_find_ph_sp(lay3, 2), 6.75, 1.85, 5.95, 4.75, 24, bold=False, color="0F172A", align="l", anchor="t", prompt="右カラム", line_spacing=1.08, space_after_pt=6)

    # 5: 見出し＋図解（タイトルのみ）
    lay5 = layouts[5]
    prep_layout(lay5, "見出し＋図解")
    style_title(lay5)
    add_kicker(lay5, src_idx=0) if _find_ph_sp(lay5, 1) is None else add_kicker(lay5)

    # 4: 3カラム比較
    lay4 = layouts[4]
    prep_layout(lay4, "3カラム比較")
    style_title(lay4)
    add_kicker(lay4, src_idx=1)
    _remove_ph(lay4, 2); _remove_ph(lay4, 4)
    _style_placeholder(_find_ph_sp(lay4, 1), 0.75, 1.85, 3.7, 4.7, 24, bold=False, color="0F172A", align="l", anchor="t", prompt="左カラム", line_spacing=1.08, space_after_pt=6)
    _style_placeholder(_find_ph_sp(lay4, 3), 4.8, 1.85, 3.7, 4.7, 24, bold=False, color="0F172A", align="l", anchor="t", prompt="中央カラム", line_spacing=1.08, space_after_pt=6)
    third = _clone_placeholder(lay4, _find_ph_sp(lay4, 1), 21, "Right Column Placeholder")
    _style_placeholder(third, 8.85, 1.85, 3.7, 4.7, 24, bold=False, color="0F172A", align="l", anchor="t", prompt="右カラム", line_spacing=1.08, space_after_pt=6)

    # 未使用レイアウトは予備として名前を変更
    for i in (6, 7, 8, 9, 10):
        layouts[i].element.cSld.set("name", f"予備レイアウト{i - 5}")
    return prs


class DesignDeck:
    def __init__(self, footer_text: str = "CodeBot 3モデル同一条件評価 ｜ 課題1"):
        self.prs = Presentation()
        configure_template(self.prs, footer_text)
        self.layout_names = {
            "title": "表紙",
            "statement": "章扉・結論",
            "text": "見出し＋本文",
            "two_col": "2カラム",
            "three_col": "3カラム比較",
            "visual": "見出し＋図解",
        }
        self._layout_map = {l.name: l for l in self.prs.slide_layouts}
        self.page = 0

    # ------------------------------------------------------------------
    def layout(self, key: str):
        return self._layout_map[self.layout_names[key]]

    def new_slide(self, layout_key: str, bg=None):
        """白背景固定（bg 引数は互換のために無視）。"""
        slide = self.prs.slides.add_slide(self.layout(layout_key))
        self.page += 1
        return slide

    def fill_placeholder(self, slide, idx: int, paragraphs, remove_if_empty: bool = False):
        """プレースホルダに段落を設定する。paragraphs: str / dict(text,size,bold,color,align,space_after,spacing) のリスト。
        size/color/bold を省略した場合はレイアウトのスタイルを継承する。"""
        if idx not in [p.placeholder_format.idx for p in slide.placeholders]:
            raise KeyError(f"placeholder idx {idx} not in slide")
        ph = slide.placeholders[idx]
        tf = ph.text_frame
        tf.clear()
        tf.word_wrap = True
        if isinstance(paragraphs, str):
            paragraphs = paragraphs.split("\n")
        if isinstance(paragraphs, dict):
            paragraphs = [paragraphs]
        first = True
        for item in paragraphs:
            if isinstance(item, str):
                item = {"text": item}
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            if "align" in item:
                p.alignment = {"l": PP_ALIGN.LEFT, "ctr": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[item["align"]]
            if "space_after" in item:
                p.space_after = Pt(item["space_after"])
            if "spacing" in item:
                p.line_spacing = item["spacing"]
            text = clean_text(item["text"])
            parts = text.split("\n") if "\n" in text else [text]
            for k, part in enumerate(parts):
                if k > 0:
                    p = tf.add_paragraph()
                    if "align" in item:
                        p.alignment = {"l": PP_ALIGN.LEFT, "ctr": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[item["align"]]
                    if "space_after" in item:
                        p.space_after = Pt(item["space_after"])
                    if "spacing" in item:
                        p.line_spacing = item["spacing"]
                r = p.add_run()
                r.text = part
                if "size" in item:
                    assert item["size"] >= MIN_PT, f"font size {item['size']} < {MIN_PT}: {part}"
                    r.font.size = Pt(item["size"])
                if "bold" in item:
                    r.font.bold = item["bold"]
                if "color" in item:
                    r.font.color.rgb = item["color"]
                # フォント名は指定しない（テーマの Noto Sans JP Static を継承）
        if remove_if_empty and all(not clean_text(x.get("text", "") if isinstance(x, dict) else str(x)).strip() for x in paragraphs):
            self.remove_placeholder(slide, idx)

    def remove_placeholder(self, slide, idx: int):
        for ph in list(slide.placeholders):
            if ph.placeholder_format.idx == idx:
                ph._element.getparent().remove(ph._element)

    def heading_slide(self, kicker: str, title: str, dark: bool = False, title_size: int = 32, accent=BLUE):
        """見出しスライド（白背景・レイアウト「見出し＋図解」のキッカーと見出しを使用）。"""
        slide = self.new_slide("visual")
        self.fill_placeholder(slide, 20, kicker)
        self.fill_placeholder(slide, 0, title)
        return slide

    def statement_slide(self, kicker: str, statement, body=None):
        """章扉・結論レイアウト（白背景）。statement/body は str または段落リスト。"""
        slide = self.new_slide("statement")
        self.fill_placeholder(slide, 20, kicker)
        self.fill_placeholder(slide, 0, statement)
        if body is not None:
            self.fill_placeholder(slide, 1, body)
        else:
            self.remove_placeholder(slide, 1)
        return slide

    def footer(self, slide, dark: bool = False):
        """フッタとスライド番号はスライドマスターで管理するため、スライド側には何も置かない。"""
        return None

    # ------------------------------------------------------------------
    def rect(self, slide, x, y, w, h, fill=None, line=None, line_w=1.0, shape=MSO_SHAPE.RECTANGLE):
        shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if fill is None:
            shp.fill.background()
        else:
            shp.fill.solid(); shp.fill.fore_color.rgb = fill
        if line is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = line; shp.line.width = Pt(line_w)
        shp.shadow.inherit = False
        return shp

    def text(self, slide, x, y, w, h, items, size=26, color=NAVY, bold=False,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.08, space_after=6):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.03)
        tf.margin_top = tf.margin_bottom = Inches(0.02)
        first = True
        for item in items:
            if isinstance(item, str):
                item = {"text": item}
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.alignment = item.get("align", align)
            p.space_after = Pt(item.get("space_after", space_after))
            p.line_spacing = item.get("spacing", spacing)
            sz = item.get("size", size)
            assert sz >= MIN_PT, f"font size {sz} < {MIN_PT}: {item['text']}"
            r = p.add_run()
            r.text = clean_text(item["text"])
            r.font.size = Pt(sz)
            r.font.bold = item.get("bold", bold)
            r.font.color.rgb = item.get("color", color)
            # フォント名はテーマ（Noto Sans JP Static）を継承
        return tb

    def notes(self, slide, text: str):
        slide.notes_slide.notes_text_frame.text = clean_text(text)

    def picture(self, slide, path: Path, x, y, w, h):
        with Image.open(path) as im:
            iw, ih = im.size
        ratio = min(w / iw, h / ih)
        dw, dh = iw * ratio, ih * ratio
        slide.shapes.add_picture(str(path), Inches(x + (w - dw) / 2), Inches(y + (h - dh) / 2), Inches(dw), Inches(dh))

    def big_number(self, slide, x, y, w, h, number: str, label: str, color=BLUE,
                   number_size: int = 84, label_size: int = 24, align=PP_ALIGN.LEFT, label_color=NAVY):
        self.text(slide, x, y, w, h,
                  [{"text": number, "size": number_size, "bold": True, "color": color, "align": align, "space_after": 2},
                   {"text": label, "size": label_size, "color": label_color, "align": align, "spacing": 1.05}],
                  spacing=1.0)

    def table(self, slide, rows, x, y, w, h, col_widths=None, font_size=20, header_size=20,
              header_fill=NAVY, header_color=WHITE, zebra=True, align_center=True,
              row_heights=None, first_col_bold=False, first_col_color=None):
        assert font_size >= MIN_PT and header_size >= MIN_PT
        nrows, ncols = len(rows), len(rows[0])
        shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h))
        tbl = shape.table
        if col_widths:
            tot = sum(col_widths)
            for j, cw in enumerate(col_widths):
                tbl.columns[j].width = Inches(w * cw / tot)
        for i in range(nrows):
            if row_heights:
                tbl.rows[i].height = Inches(row_heights[i] if isinstance(row_heights, (list, tuple)) else row_heights)
            for j in range(ncols):
                cell = tbl.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                is_head = i == 0
                tf = cell.text_frame; tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER if (is_head or align_center) else PP_ALIGN.LEFT
                p.line_spacing = 1.0
                r = p.add_run(); r.text = clean_text(str(rows[i][j]))
                r.font.size = Pt(header_size if is_head else font_size)
                r.font.bold = is_head or (first_col_bold and j == 0)
                if is_head:
                    r.font.color.rgb = header_color
                elif first_col_color is not None and j == 0:
                    r.font.color.rgb = first_col_color
                else:
                    r.font.color.rgb = NAVY
                cell.fill.solid()
                if is_head:
                    cell.fill.fore_color.rgb = header_fill
                elif zebra and i % 2 == 0:
                    cell.fill.fore_color.rgb = LIGHT
                else:
                    cell.fill.fore_color.rgb = WHITE
        return shape

    def arrow(self, slide, x1, y1, x2, y2, color=BLUE, width_pt=3.0, head=True):
        conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        conn.line.color.rgb = color
        conn.line.width = Pt(width_pt)
        if head:
            ln = conn.line._get_or_add_ln()
            tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
            ln.append(tail)
        return conn

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))
