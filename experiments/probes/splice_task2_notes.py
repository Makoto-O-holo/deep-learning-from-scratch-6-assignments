from pathlib import Path
p = Path("experiments/src/speaker_notes_task1.py")
lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
start_title = next(i for i, l in enumerate(lines) if '"title": "課題2設計（分割）"' in l)
end_title = next(i for i, l in enumerate(lines) if '"title": "まとめ"' in l)
# 各エントリの開始は直前の "    {" 行
start = start_title
while not lines[start].strip() == "{":
    start -= 1
end = end_title
while not lines[end].strip() == "{":
    end -= 1
print("removing entries lines", start+1, "to", end)
new = lines[:start] + lines[end:]
p.write_text("".join(new), encoding="utf-8")
print("new total lines", len(new))
