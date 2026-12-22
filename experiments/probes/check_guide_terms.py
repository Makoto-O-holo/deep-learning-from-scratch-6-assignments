import sys
from pathlib import Path
sys.path.insert(0, "experiments/src")
from speaker_notes_task1 import SPEAKER_NOTES
html = Path("experiments/report/task1_guide.html").read_text(encoding="utf-8")
terms=[]
for e in SPEAKER_NOTES:
    for t,d in e["terms"]:
        if t not in terms: terms.append(t)
missing=[t for t in terms if t not in html]
print("unique note terms", len(terms), "missing", len(missing))
print(missing)
print("punctuation 、。:", html.count("、"), html.count("。"))
