"""生成済みの課題2レポート HTML から，編集可能な Word 文書（.docx）を作成する。

- 章見出し（h1）はページ区切りを先頭に置く（目的・仮説・実験方法/条件・実験環境・結果…）
- 本文段落は先頭を 1 文字下げる（firstLineChars=100）
- 表・図・キャプション・箇条書き・ログのコードブロックを HTML から変換する
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import html as LH

PAGE_W_CM = 21.0
MARGIN_LR_CM = 1.7
AVAIL_W_CM = PAGE_W_CM - 2 * MARGIN_LR_CM


def set_run_font(run, name="Yu Gothic", size=10.0, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:cs"), name)


def add_border(paragraph, side="bottom", sz=8, color="000000", space=2):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        ppr.append(pbdr)
    el = OxmlElement(f"w:{side}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), str(space))
    el.set(qn("w:color"), color)
    pbdr.append(el)


def shade_paragraph(paragraph, fill="F7F7F7"):
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def shade_cell(cell, fill="F0F0F0"):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def set_first_line_chars(paragraph, size_pt=10.0):
    """日本語 1 文字分の字下げ（Word の firstLineChars=100）。"""
    paragraph.paragraph_format.first_line_indent = Pt(size_pt)
    ppr = paragraph._p.get_or_add_pPr()
    ind = ppr.find(qn("w:ind"))
    if ind is not None:
        ind.set(qn("w:firstLineChars"), "100")


def fmt_para(paragraph, size=10.0, first_indent=False, line_spacing=1.35,
             before=0.0, after=3.0, keep_next=False):
    pf = paragraph.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line_spacing
    pf.keep_with_next = keep_next
    if first_indent:
        set_first_line_chars(paragraph, size)


def add_inline(paragraph, el, base_size=10.0, force_bold=False):
    """HTML 要素内のテキストを，strong / span.mono を保って段落へ追加する。"""
    def add_text(txt, bold=False, mono=False):
        if not txt:
            return
        run = paragraph.add_run(txt)
        if mono:
            set_run_font(run, name="Cascadia Mono", size=max(base_size - 1.0, 7.5), bold=bold)
        else:
            set_run_font(run, name="Yu Gothic", size=base_size, bold=bold)

    def walk(node, bold=False, mono=False):
        if node.text:
            add_text(node.text, bold, mono)
        for ch in node:
            tag = ch.tag if isinstance(ch.tag, str) else ""
            cls = ch.get("class", "") or ""
            b = bold or tag in ("strong", "b") or force_bold
            m = mono or tag in ("code",) or "mono" in cls
            if tag == "br":
                paragraph.add_run().add_break()
            else:
                walk(ch, b, m)
            if ch.tail:
                add_text(ch.tail, bold, mono)

    walk(el)


def node_text(el):
    """セル・キャプションなどのプレーンテキスト（br は改行）。"""
    parts = []

    def walk(node):
        if node.text:
            parts.append(node.text)
        for ch in node:
            tag = ch.tag if isinstance(ch.tag, str) else ""
            if tag == "br":
                parts.append("\n")
            else:
                walk(ch)
            if ch.tail:
                parts.append(ch.tail)

    walk(el)
    return "".join(parts).strip()


def add_paragraph_html(doc, el):
    classes = (el.get("class") or "").split()
    p = doc.add_paragraph()
    small = "small" in classes
    size = 8.6 if small else 10.0
    align = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.alignment = align
    fmt_para(p, size=size, first_indent=not small, line_spacing=1.32 if small else 1.35,
             before=0, after=4 if not small else 2)
    add_inline(p, el, base_size=size)
    return p


def add_heading(doc, el, level):
    p = doc.add_paragraph()
    if level == 1:
        p.paragraph_format.page_break_before = True
        fmt_para(p, size=16.0, first_indent=False, line_spacing=1.2, before=0, after=8, keep_next=True)
        add_inline(p, el, base_size=16.0, force_bold=True)
        add_border(p, "bottom", sz=12, color="000000", space=3)
    else:
        fmt_para(p, size=12.0, first_indent=False, line_spacing=1.25, before=10, after=5, keep_next=True)
        add_inline(p, el, base_size=12.0, force_bold=True)
        add_border(p, "bottom", sz=5, color="888888", space=2)
    return p


def parse_col_widths(tbl_el, ncols):
    cols = tbl_el.xpath("./colgroup/col")
    widths = []
    for c in cols:
        style = c.get("style", "")
        m = re.search(r"width\s*:\s*([0-9.]+)%", style)
        if m:
            widths.append(float(m.group(1)))
    if len(widths) != ncols:
        # 2 列の表紙メタデータは 24/76，その他は等分
        if ncols == 2:
            widths = [24.0, 76.0]
        else:
            widths = [100.0 / ncols] * ncols
    s = sum(widths)
    return [w / s * 100.0 for w in widths]


def add_table_html(doc, tbl_el):
    trs = tbl_el.xpath(".//tr")
    if not trs:
        return
    ncols = max(len(tr.xpath("./th|./td")) for tr in trs)
    widths = parse_col_widths(tbl_el, ncols)
    table = doc.add_table(rows=len(trs), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    for i, tr in enumerate(trs):
        cells = tr.xpath("./th|./td")
        for j in range(ncols):
            cell = table.cell(i, j)
            cell.width = Cm(AVAIL_W_CM * widths[j] / 100.0)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            fmt_para(p, size=8.5, first_indent=False, line_spacing=1.12, before=0, after=0)
            if j >= len(cells):
                continue
            cel = cells[j]
            is_th = cel.tag == "th"
            classes = (cel.get("class") or "").split()
            if is_th or "c" in classes:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, cel, base_size=8.5, force_bold=is_th)
            if is_th:
                shade_cell(cell, "F0F0F0")
            # 行内の改行を保持
            txt = node_text(cel)
            # add_inline は HTML の br を処理済みのため追加処理は不要
    # 行の途中改ページを禁止
    for row in table.rows:
        trpr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trpr.append(cant)
    if tbl_el.xpath("./thead"):
        trpr = table.rows[0]._tr.get_or_add_trPr()
        hdr = OxmlElement("w:tblHeader")
        trpr.append(hdr)
    # 表の後ろに少し空白
    sp = doc.add_paragraph()
    fmt_para(sp, size=3, first_indent=False, line_spacing=1.0, before=0, after=0)


def add_caption(doc, el, center=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    fmt_para(p, size=8.1, first_indent=False, line_spacing=1.25, before=1, after=6)
    add_inline(p, el, base_size=8.1)
    for r in p.runs:
        r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)


def add_figure(doc, fig_el, base_dir: Path):
    img = fig_el.xpath(".//img")
    cap = fig_el.xpath(".//figcaption")
    if img:
        src = img[0].get("src", "")
        path = base_dir / src
        if path.exists():
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fmt_para(p, size=10, first_indent=False, line_spacing=1.0, before=4, after=2, keep_next=True)
            run = p.add_run()
            run.add_picture(str(path), width=Cm(14.0))
    if cap:
        add_caption(doc, cap[0], center=True)


def add_pre(doc, pre_el):
    txt = pre_el.text_content()
    txt = txt.replace("\r\n", "\n").strip("\n")
    p = doc.add_paragraph()
    fmt_para(p, size=8.0, first_indent=False, line_spacing=1.05, before=3, after=6)
    p.paragraph_format.keep_together = True
    lines = txt.split("\n")
    for k, line in enumerate(lines):
        run = p.add_run(line)
        set_run_font(run, name="Cascadia Mono", size=8.0)
        if k < len(lines) - 1:
            run.add_break()
    shade_paragraph(p, "F7F7F7")
    add_border(p, "top", sz=4, color="BBBBBB", space=2)
    add_border(p, "bottom", sz=4, color="BBBBBB", space=2)
    add_border(p, "left", sz=4, color="BBBBBB", space=3)


def add_list(doc, ul_el):
    for li in ul_el.xpath("./li"):
        p = doc.add_paragraph(style="List Bullet")
        fmt_para(p, size=10.0, first_indent=False, line_spacing=1.32, before=0, after=2)
        add_inline(p, li, base_size=10.0)


def add_log_block(doc, block_el):
    for ch in block_el:
        if ch.tag == "div":
            p = doc.add_paragraph()
            fmt_para(p, size=9.0, first_indent=False, line_spacing=1.2, before=4, after=2, keep_next=True)
            add_inline(p, ch, base_size=9.0, force_bold=True)
        elif ch.tag == "pre":
            add_pre(doc, ch)


def add_cover(doc, cover_el):
    for _ in range(5):
        p = doc.add_paragraph()
        fmt_para(p, size=10, first_indent=False, line_spacing=1.0, before=0, after=0)
    for ch in cover_el:
        cls = (ch.get("class") or "").split()
        tag = ch.tag if isinstance(ch.tag, str) else ""
        if tag == "div" and "tag" in cls:
            p = doc.add_paragraph()
            fmt_para(p, size=10.0, first_indent=False, line_spacing=1.2, before=0, after=8)
            add_inline(p, ch, base_size=10.0)
        elif tag == "div" and "title" in cls:
            p = doc.add_paragraph()
            fmt_para(p, size=24.0, first_indent=False, line_spacing=1.2, before=0, after=8)
            add_inline(p, ch, base_size=24.0, force_bold=True)
        elif tag == "div" and "subtitle" in cls:
            p = doc.add_paragraph()
            fmt_para(p, size=12.0, first_indent=False, line_spacing=1.4, before=0, after=16)
            add_inline(p, ch, base_size=12.0)
        elif tag == "table":
            add_table_html(doc, ch)
        elif tag == "div" and "url" in cls:
            p = doc.add_paragraph()
            fmt_para(p, size=8.8, first_indent=False, line_spacing=1.3, before=6, after=0)
            add_inline(p, ch, base_size=8.8)


def add_footer_page_number(doc):
    sec = doc.sections[0]
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)
    set_run_font(run, name="Yu Gothic", size=8.5)


def html_to_docx(html_path: Path, docx_path: Path):
    html_path = Path(html_path)
    root = LH.fromstring(html_path.read_text(encoding="utf-8"))
    body = root.xpath("//body")[0]
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(MARGIN_LR_CM)
    sec.right_margin = Cm(MARGIN_LR_CM)
    sec.top_margin = Cm(1.8)
    sec.bottom_margin = Cm(1.7)
    # 既定スタイル
    normal = doc.styles["Normal"]
    normal.font.name = "Yu Gothic"
    normal.font.size = Pt(10)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Yu Gothic")
    add_footer_page_number(doc)

    for ch in body:
        tag = ch.tag if isinstance(ch.tag, str) else ""
        if tag == "div":
            cls = (ch.get("class") or "").split()
            if "cover" in cls:
                add_cover(doc, ch)
            elif "keep" in cls:
                for sub in ch:
                    if sub.tag == "table":
                        add_table_html(doc, sub)
                    elif sub.tag == "div":
                        add_caption(doc, sub)
            elif "log-block" in cls:
                add_log_block(doc, ch)
            elif "tbl-note" in cls:
                add_caption(doc, ch)
        elif tag == "h1":
            add_heading(doc, ch, 1)
        elif tag == "h2":
            add_heading(doc, ch, 2)
        elif tag == "h3":
            add_heading(doc, ch, 2)
        elif tag == "p":
            add_paragraph_html(doc, ch)
        elif tag == "table":
            add_table_html(doc, ch)
        elif tag == "figure":
            add_figure(doc, ch, html_path.parent)
        elif tag in ("ul", "ol"):
            add_list(doc, ch)
        elif tag == "pre":
            add_pre(doc, ch)

    # 念のため句読点を正規化したテキストで保存（HTML 側で正規化済み）
    doc.save(str(docx_path))
    return docx_path


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/report/report_experiment2.html")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".docx")
    html_to_docx(src, dst)
    print("written", dst)
