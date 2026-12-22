from pathlib import Path
p = Path("experiments/src/build_slides_design.py")
lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
start = next(i for i, l in enumerate(lines) if "# 17. 課題2 設計（分割）" in l)
end = next(i for i, l in enumerate(lines) if "# 22. まとめ（dark）" in l)
# 直前の区切り行 (# =====) を含める
while start > 0 and not lines[start-1].strip().startswith("# ====="):
    start -= 1
start -= 1
while end > 0 and not lines[end-1].strip().startswith("# ====="):
    end -= 1
end -= 1
print("removing lines", start+1, "to", end, ":", lines[start].strip(), "...", lines[end-1].strip())
new = lines[:start] + lines[end:]
p.write_text("".join(new), encoding="utf-8")
print("new total lines", len(new))
