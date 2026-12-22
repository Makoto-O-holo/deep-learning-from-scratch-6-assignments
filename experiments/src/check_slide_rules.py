"""スライドの品質検査（デザイン原則・マスター管理・句読点・発表者ノート）。

チェック項目:
- 全スライドの実効文字サイズが 18pt 以上（プレースホルダはレイアウトの lstStyle を継承して判定）
- 個別 run にフォント名を直接指定していない（テーマフォント Noto Sans JP Static を継承）
- テーマフォントが Noto Sans JP Static、マスター背景が白（FFFFFF）、スライド個別の背景上書きなし
- 句読点は「，」「．」のみ（スライド本文・表・発表者ノートに「、」「。」がない）
- 全スライドに発表者ノート（口頭原稿＋用語メモ）がある
- 文字量・箇条書き数の目安

実行: python experiments/src/check_slide_rules.py --pptx experiments/report/slides_design.pptx
"""
from __future__ import annotations

import argparse
from collections import Counter

from lxml import etree
from pptx import Presentation
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn

EXPECTED_FONT = "Noto Sans JP Static"
MIN_PT = 18
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def iter_shapes(shapes):
    for sh in shapes:
        if sh.shape_type == 6:  # group
            yield from iter_shapes(sh.shapes)
        else:
            yield sh


def layout_placeholder_sizes(layout) -> dict[int, float]:
    """レイアウトのプレースホルダに定義された既定文字サイズ（pt）を返す。"""
    out: dict[int, float] = {}
    for ph in layout.placeholders:
        idx = ph.placeholder_format.idx
        sizes = []
        for d in ph._element.findall(".//" + qn("a:defRPr")):
            sz = d.get("sz")
            if sz:
                sizes.append(int(sz) / 100.0)
        if sizes:
            out[idx] = min(sizes)
    return out


def explicit_run_fonts(run) -> list[str]:
    """run の rPr に直接指定されたフォント名（latin/ea/cs）を返す。"""
    rpr = run._r.find(qn("a:rPr"))
    if rpr is None:
        return []
    names = []
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is not None and el.get("typeface"):
            names.append(el.get("typeface"))
    return names


def check_text_punctuation(text: str) -> list[str]:
    bad = []
    if "、" in text:
        bad.append("読点「、」")
    if "。" in text:
        bad.append("句点「。」")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pptx", required=True)
    args = ap.parse_args()
    prs = Presentation(args.pptx)
    problems: list[str] = []
    notes_info: list[tuple[int, int, int]] = []

    # ---- テーマ・マスター ----
    master = prs.slide_masters[0]
    theme_part = master.part.part_related_by(RT.THEME)
    theme_xml = etree.fromstring(theme_part.blob)
    scheme = theme_xml.find(".//" + f"{{{A_NS}}}fontScheme")
    theme_fonts = Counter()
    if scheme is not None:
        for font in scheme.findall(f".//{{{A_NS}}}latin") + scheme.findall(f".//{{{A_NS}}}ea"):
            theme_fonts[font.get("typeface")] += 1
    print("theme fonts:", dict(theme_fonts))
    if set(theme_fonts) != {EXPECTED_FONT}:
        problems.append(f"テーマフォントが {EXPECTED_FONT} だけではない: {dict(theme_fonts)}")

    master_xml = master._element
    bg = master_xml.find(qn("p:cSld") + "/" + qn("p:bg"))
    bg_ok = False
    if bg is not None:
        clr = bg.find(".//" + qn("a:srgbClr"))
        bg_ok = clr is not None and (clr.get("val") or "").upper() == "FFFFFF"
    print("master background white:", bg_ok)
    if not bg_ok:
        problems.append("スライドマスターの背景が白（FFFFFF）に固定されていない")

    print(f"masters: {len(prs.slide_masters)}, layouts: {len(prs.slide_layouts)}, slides: {len(prs.slides)}")
    print("layouts:", [lay.name for lay in prs.slide_layouts])
    for lay in prs.slide_layouts:
        if lay.name.startswith("予備"):
            print(f"  [unused default] {lay.name}")
            continue
        sizes = layout_placeholder_sizes(lay)
        small = {i: s for i, s in sizes.items() if s < MIN_PT}
        if small:
            problems.append(f"レイアウト {lay.name} に 18pt 未満の既定サイズ: {small}")
    print("slide layouts used:", dict(Counter(s.slide_layout.name for s in prs.slides)))

    # ---- 各スライド ----
    for i, slide in enumerate(prs.slides, 1):
        layout_sizes = layout_placeholder_sizes(slide.slide_layout)
        sizes: list[float] = []
        chars = 0
        bullets = 0
        texts: list[str] = []
        inherited = 0
        placeholder_empty = []
        slide_has_bg_override = slide._element.find(qn("p:cSld") + "/" + qn("p:bg")) is not None
        if slide_has_bg_override:
            problems.append(f"slide {i}: スライド個別の背景指定がある（マスターの白を上書き）")

        for sh in iter_shapes(slide.shapes):
            if sh.is_placeholder and sh.has_text_frame:
                idx = sh.placeholder_format.idx
                full = sh.text_frame.text.strip()
                if not full:
                    placeholder_empty.append(idx)
            if sh.has_text_frame:
                inherit = layout_sizes.get(sh.placeholder_format.idx) if sh.is_placeholder else None
                for p in sh.text_frame.paragraphs:
                    line = "".join(r.text for r in p.runs)
                    if not line.strip():
                        continue
                    texts.append(line)
                    chars += len(line)
                    if line.strip().startswith("・"):
                        bullets += 1
                    for r in p.runs:
                        if not r.text.strip():
                            continue
                        explicit = explicit_run_fonts(r)
                        if explicit:
                            problems.append(f"slide {i}: run にフォント直接指定 {explicit}: {r.text[:30]!r}")
                        sz = r.font.size.pt if r.font.size is not None else inherit
                        if sz is None:
                            # マスターの txStyles まで見る（表紙タイトル等の保険）
                            problems.append(f"slide {i}: サイズ未解決: {r.text[:30]!r}")
                        else:
                            if r.font.size is None:
                                inherited += 1
                            sizes.append(sz)
                            if sz < MIN_PT:
                                problems.append(f"slide {i}: font {sz}pt <{MIN_PT}: {r.text[:40]!r}")
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        for p in cell.text_frame.paragraphs:
                            line = "".join(r.text for r in p.runs)
                            if not line.strip():
                                continue
                            texts.append(line)
                            chars += len(line)
                            for r in p.runs:
                                if not r.text.strip():
                                    continue
                                explicit = explicit_run_fonts(r)
                                if explicit:
                                    problems.append(f"slide {i} table: run にフォント直接指定 {explicit}")
                                if r.font.size is None:
                                    problems.append(f"slide {i} table: font size None: {r.text[:30]!r}")
                                else:
                                    sizes.append(r.font.size.pt)
                                    if r.font.size.pt < MIN_PT:
                                        problems.append(f"slide {i} table: font {r.font.size.pt}pt <{MIN_PT}: {r.text[:40]!r}")

        # 句読点
        for t in texts:
            bad = check_text_punctuation(t)
            if bad:
                problems.append(f"slide {i}: 句読点 {bad}: {t[:40]!r}")

        # 発表者ノート
        notes_text = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        notes_chars = len(notes_text.strip())
        has_script = bool(notes_text.strip())
        has_terms = "■ 用語メモ" in notes_text
        term_count = sum(1 for ln in notes_text.splitlines() if ln.startswith("・") and "：" in ln)
        notes_info.append((i, notes_chars, term_count))
        if not has_script:
            problems.append(f"slide {i}: 発表者ノートが空")
        if not has_terms:
            problems.append(f"slide {i}: 発表者ノートに用語メモがない")
        if term_count == 0:
            problems.append(f"slide {i}: 発表者ノートに用語（一行解説）がない")
        for bad in check_text_punctuation(notes_text):
            problems.append(f"slide {i} notes: 句読点 {bad}")

        print(
            f"slide {i:2d}: layout={slide.slide_layout.name} chars={chars:4d} "
            f"min_pt={min(sizes) if sizes else '-':>4} max_pt={max(sizes) if sizes else '-':>4} "
            f"runs={len(sizes):3d} inherited={inherited:2d} bullets={bullets} "
            f"notes_chars={notes_chars:4d} terms={term_count:2d}"
            + (f" empty_ph={placeholder_empty}" if placeholder_empty else "")
        )
        if placeholder_empty:
            problems.append(f"slide {i}: 空のプレースホルダ {placeholder_empty}")
        if chars > 420:
            problems.append(f"slide {i}: 文字数が多い ({chars} chars) — 1メッセージに分割を検討")
        if bullets > 4:
            problems.append(f"slide {i}: 箇条書きが多い ({bullets})")

    print(f"\nnotes: {len(notes_info)} slides, total_chars={sum(n for _, n, _ in notes_info)}, total_terms={sum(t for _, _, t in notes_info)}")
    print("\n--- problems ---")
    if problems:
        for p in problems:
            print(p)
    else:
        print("none")


if __name__ == "__main__":
    main()
