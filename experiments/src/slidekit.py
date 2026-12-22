"""python-pptx 製のスライド生成ヘルパー（16:9・日本語・Meiryo）。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
AMBER = RGBColor(0xB4, 0x53, 0x09)
SLATE = RGBColor(0x47, 0x55, 0x69)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
PALE_BLUE = RGBColor(0xDB, 0xEA, 0xFE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
RED = RGBColor(0xB9, 0x1C, 0x1C)
GREEN = RGBColor(0x15, 0x80, 0x3D)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

FONT = "Meiryo"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


class Deck:
    def __init__(self, footer_text: str = ""):
        self.prs = Presentation()
        self.prs.slide_width = SLIDE_W
        self.prs.slide_height = SLIDE_H
        self.footer_text = footer_text
        self.page = 0

    # ------------------------------------------------------------------
    def _blank(self):
        return self.prs.slides.add_slide(self.prs.slide_layouts[6])

    def _footer(self, slide, dark: bool = False):
        self.page += 1
        color = RGBColor(0xCB, 0xD5, 0xE1) if dark else MUTED
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(9.0), Inches(0.3))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = self.footer_text
        r.font.size = Pt(9); r.font.name = FONT; r.font.color.rgb = color
        tb2 = slide.shapes.add_textbox(Inches(12.0), Inches(7.08), Inches(0.75), Inches(0.3))
        p2 = tb2.text_frame.paragraphs[0]
        p2.alignment = PP_ALIGN.RIGHT
        r2 = p2.add_run()
        r2.text = str(self.page)
        r2.font.size = Pt(9); r2.font.name = FONT; r2.font.bold = True; r2.font.color.rgb = color

    def _rect(self, slide, x, y, w, h, fill, line=None):
        shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
        shp.fill.solid(); shp.fill.fore_color.rgb = fill
        if line is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = line; shp.line.width = Pt(0.75)
        shp.shadow.inherit = False
        return shp

    def _textbox(self, slide, x, y, w, h, lines, size=16, color=NAVY, bold=False,
                 align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.1, space_after=6):
        """lines: list of str または list of dict(text, size, bold, color, bullet, level, italic)"""
        tb = slide.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.04)
        tf.margin_top = tf.margin_bottom = Inches(0.02)
        first = True
        for item in lines:
            if isinstance(item, str):
                item = {"text": item}
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.alignment = item.get("align", align)
            p.space_after = Pt(item.get("space_after", space_after))
            p.line_spacing = spacing
            lvl = item.get("level", 0)
            text = item["text"]
            bullet = item.get("bullet", None)
            if bullet is None and item.get("auto_bullet", False):
                bullet = "▪ " if lvl == 0 else "– "
            if bullet:
                text = bullet + text
            r = p.add_run(); r.text = text
            r.font.size = Pt(item.get("size", size if lvl == 0 else max(11, size - 2)))
            r.font.bold = item.get("bold", bold)
            r.font.name = FONT
            r.font.color.rgb = item.get("color", color)
            if item.get("italic"):
                r.font.italic = True
            if lvl:
                p.level = lvl
        return tb

    # ------------------------------------------------------------------
    def title_slide(self, title: str, subtitle: list[str], meta: list[str],
                    repo_url: str = "", tag: str = ""):
        s = self._blank()
        self._rect(s, 0, 0, SLIDE_W, SLIDE_H, NAVY)
        self._rect(s, Inches(0.85), Inches(1.55), Inches(0.11), Inches(2.35), AMBER)
        self._textbox(s, Inches(1.2), Inches(1.25), Inches(11.2), Inches(0.5),
                      [{"text": tag, "size": 15, "bold": True, "color": RGBColor(0xFD, 0xBA, 0x74)}])
        self._textbox(s, Inches(1.2), Inches(1.75), Inches(11.0), Inches(1.6),
                      [{"text": title, "size": 36, "bold": True, "color": WHITE}], spacing=1.05)
        self._textbox(s, Inches(1.2), Inches(3.45), Inches(11.3), Inches(1.1),
                      [{"text": t, "size": 14, "color": RGBColor(0xE2, 0xE8, 0xF0)} for t in subtitle],
                      space_after=4)
        y = 4.95
        for m in meta:
            self._textbox(s, Inches(1.2), Inches(y), Inches(11.0), Inches(0.36),
                          [{"text": m, "size": 13, "color": RGBColor(0xCB, 0xD5, 0xE1)}])
            y += 0.36
        if repo_url:
            self._textbox(s, Inches(1.2), Inches(6.72), Inches(11.0), Inches(0.36),
                          [{"text": repo_url, "size": 11, "color": RGBColor(0x93, 0xC5, 0xFD)}])
        self._footer(s, dark=True)
        return s

    def content_slide(self, title: str, lead: str | None = None, kicker: str | None = None):
        s = self._blank()
        self._rect(s, 0, 0, SLIDE_W, Inches(0.09), BLUE)
        if kicker:
            self._textbox(s, Inches(0.6), Inches(0.24), Inches(12.1), Inches(0.3),
                          [{"text": kicker, "size": 11, "bold": True, "color": BLUE}])
            ty = 0.46
        else:
            ty = 0.3
        self._textbox(s, Inches(0.6), Inches(ty), Inches(12.1), Inches(0.62),
                      [{"text": title, "size": 25, "bold": True, "color": NAVY}])
        if lead:
            self._textbox(s, Inches(0.6), Inches(ty + 0.64), Inches(12.1), Inches(0.45),
                          [{"text": lead, "size": 14, "color": SLATE}])
        self._footer(s)
        return s

    def bullets(self, slide, items, x=0.6, y=1.55, w=12.1, h=5.2, size=16):
        return self._textbox(slide, Inches(x), Inches(y), Inches(w), Inches(h), items, size=size,
                             spacing=1.12, space_after=8)

    def note(self, slide, text, x=0.6, y=6.55, w=12.1, color=MUTED, size=10):
        return self._textbox(slide, Inches(x), Inches(y), Inches(w), Inches(0.4),
                             [{"text": text, "size": size, "color": color}])

    def callout(self, slide, title, body, x=0.6, y=1.55, w=12.1, h=1.05, fill=PALE_BLUE, accent=BLUE):
        self._rect(slide, Inches(x), Inches(y), Inches(w), Inches(h), fill)
        self._rect(slide, Inches(x), Inches(y), Inches(0.07), Inches(h), accent)
        lines = [{"text": title, "size": 13, "bold": True, "color": accent}]
        if body:
            lines.append({"text": body, "size": 12.5, "color": NAVY})
        self._textbox(slide, Inches(x + 0.22), Inches(y + 0.08), Inches(w - 0.35), Inches(h - 0.12), lines,
                      spacing=1.08, space_after=2)

    def image(self, slide, path: Path, x, y, w, h, caption: str | None = None):
        """w, h はインチ。アスペクト比を保って領域内に収める。"""
        with Image.open(path) as im:
            iw, ih = im.size
        box_w, box_h = w, h - (0.32 if caption else 0)
        ratio = min(box_w / iw, box_h / ih)
        dw, dh = iw * ratio, ih * ratio
        dx = x + (box_w - dw) / 2
        dy = y + (box_h - dh) / 2
        slide.shapes.add_picture(str(path), Inches(dx), Inches(dy), Inches(dw), Inches(dh))
        if caption:
            self._textbox(slide, Inches(x), Inches(y + h - 0.3), Inches(w), Inches(0.3),
                          [{"text": caption, "size": 10, "color": MUTED, "align": PP_ALIGN.CENTER}])

    def table(self, slide, rows, x, y, w, h, col_widths=None, font_size=11, header_size=None,
              header_fill=NAVY, zebra=True, align_center_cols=None, bold_first_col=False,
              row_height=None, header_rows=1):
        nrows, ncols = len(rows), len(rows[0])
        shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h))
        tbl = shape.table
        header_size = header_size or font_size
        if col_widths:
            total = sum(col_widths)
            for j, cw in enumerate(col_widths):
                tbl.columns[j].width = Emu(int(Inches(w) * cw / total))
        for i in range(nrows):
            tbl.rows[i].height = Inches(row_height if row_height else (h / nrows))
            for j in range(ncols):
                cell = tbl.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.025)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                val = rows[i][j]
                is_header = i < header_rows
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                if align_center_cols is not None:
                    p.alignment = PP_ALIGN.CENTER if (is_header or j in align_center_cols) else PP_ALIGN.LEFT
                else:
                    p.alignment = PP_ALIGN.CENTER if is_header else PP_ALIGN.LEFT
                lines = str(val).split("\n")
                for k, line in enumerate(lines):
                    if k > 0:
                        p = tf.add_paragraph()
                        if align_center_cols is not None:
                            p.alignment = PP_ALIGN.CENTER if (is_header or j in align_center_cols) else PP_ALIGN.LEFT
                    r = p.add_run(); r.text = line
                    r.font.name = FONT
                    r.font.size = Pt(header_size if is_header else font_size)
                    r.font.bold = is_header or (bold_first_col and j == 0)
                    r.font.color.rgb = WHITE if is_header else NAVY
                    p.line_spacing = 1.0
                cell.fill.solid()
                if is_header:
                    cell.fill.fore_color.rgb = header_fill
                elif zebra and i % 2 == 0:
                    cell.fill.fore_color.rgb = LIGHT
                else:
                    cell.fill.fore_color.rgb = WHITE
        return shape

    def section_slide(self, number: str, title: str, subtitle: str = ""):
        s = self._blank()
        self._rect(s, 0, 0, SLIDE_W, SLIDE_H, NAVY)
        self._textbox(s, Inches(0.9), Inches(2.3), Inches(2.0), Inches(1.3),
                      [{"text": number, "size": 60, "bold": True, "color": RGBColor(0xFD, 0xBA, 0x74)}])
        self._textbox(s, Inches(2.8), Inches(2.35), Inches(9.6), Inches(1.0),
                      [{"text": title, "size": 34, "bold": True, "color": WHITE}])
        if subtitle:
            self._textbox(s, Inches(2.82), Inches(3.45), Inches(9.5), Inches(1.0),
                          [{"text": subtitle, "size": 16, "color": RGBColor(0xCB, 0xD5, 0xE1)}])
        self._footer(s, dark=True)
        return s

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))
