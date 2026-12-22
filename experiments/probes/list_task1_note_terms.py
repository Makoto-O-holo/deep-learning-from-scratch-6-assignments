import sys
sys.path.insert(0, "experiments/src")
from speaker_notes_task1 import SPEAKER_NOTES
terms=[]
for e in SPEAKER_NOTES:
    for t,d in e["terms"]:
        terms.append(t)
print(len(terms), "unique", len(set(terms)))
print(" | ".join(dict.fromkeys(terms)))
