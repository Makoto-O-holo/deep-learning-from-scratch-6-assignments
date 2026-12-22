"""tables/*.csv を 1 つの Excel ブック（result_tables.xlsx）にまとめる。

実行（ツール用 venv）: python experiments/src/make_xlsx.py --run-dir experiments/results/group1/main_20261217
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
SHEETS = [
    ("table1_tinycodes_loss.csv", "1_TinyCodes_loss"),
    ("table2_response_loss.csv", "2_response_loss"),
    ("table3_addition.csv", "3_addition"),
    ("table3b_addition_ood_by_category.csv", "3b_addition_OOD_cat"),
    ("table4_code_syntax.csv", "4_code_syntax"),
    ("table5_per_seed.csv", "5_per_seed"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    out = Path(args.out) if args.out else (ROOT / "experiments" / "report" / "result_tables.xlsx")
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    wb.remove(wb.active)
    head_fill = PatternFill("solid", fgColor="1E3A8A")
    head_font = Font(color="FFFFFF", bold=True, name="Meiryo", size=10)
    body_font = Font(name="Meiryo", size=10)
    thin = Side(style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for csv_name, sheet_name in SHEETS:
        path = run_dir / "tables" / csv_name
        if not path.exists():
            continue
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        ws = wb.create_sheet(sheet_name[:31])
        for i, row in enumerate(rows, 1):
            for j, val in enumerate(row, 1):
                try:
                    val2 = float(val) if ("." in val or "e" in val.lower()) and val.replace(".", "", 1).replace("-", "", 1).replace("e", "", 1).replace("+", "", 1).isdigit() else val
                except Exception:
                    val2 = val
                cell = ws.cell(row=i, column=j, value=val2)
                cell.font = head_font if i == 1 else body_font
                cell.border = border
                if i == 1:
                    cell.fill = head_fill
                    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                elif isinstance(val2, float):
                    cell.number_format = "0.0000" if abs(val2) < 10 else "0.00"
        for j in range(1, len(rows[0]) + 1 if rows else 1):
            maxlen = max(len(str(rows[i][j - 1])) for i in range(len(rows))) if rows else 10
            ws.column_dimensions[get_column_letter(j)].width = min(42, max(10, maxlen + 2))
        ws.freeze_panes = "A2"

    # 補足情報シート
    ws = wb.create_sheet("0_about", 0)
    info = [
        ["項目", "内容"],
        ["run", str(run_dir.relative_to(ROOT))],
        ["生成元", "experiments/results/.../metrics.json を summarize_results.py で CSV 化したもの"],
        ["表1", "TinyCodes 非重複256トークン窓の平均 NLL / PPL（学習分布）"],
        ["表2", "プロンプトをマスクした応答トークンの教師強制 NLL（プール平均と項目間SD）"],
        ["表3", "足し算 81問（学習内）と33問（学習外）の正答率。貪欲法 + 温度1.0×5シード"],
        ["表3b", "学習外の足し算のカテゴリ別（0を含む / 10を含む / 2桁）"],
        ["表4", "コード生成の構文正答率（compile 成功）ほか"],
        ["表5", "シード別の正答率・構文正答率"],
    ]
    for i, row in enumerate(info, 1):
        for j, val in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=val)
            c.font = head_font if i == 1 else body_font
            if i == 1:
                c.fill = head_fill
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 90

    wb.save(out)
    print("xlsx written:", out)


if __name__ == "__main__":
    main()
