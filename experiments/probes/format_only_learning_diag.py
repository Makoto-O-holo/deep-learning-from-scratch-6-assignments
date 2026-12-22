import json
from pathlib import Path
for variant, seed in [("official",20261217),("strict",20261217),("format_only",20261217),("format_only",20261218)]:
    sub = "main" if variant=="official" else "extension"
    name = f"seed{seed}_{variant}" if variant=="official" else f"{variant}_seed{seed}"
    p = Path("experiments/experiment2/results")/sub/name/"train_log.jsonl"
    rows=[json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    for label, subrows in [("first50",rows[:50]),("last50",rows[-50:])]:
        print(variant, seed, label, "reward", round(sum(r["train_batch_reward_mean"] for r in subrows)/len(subrows),4), "acc", round(sum(r["rollout_accuracy"] for r in subrows)/len(subrows),4), "int", round(sum(r["rollout_integer_rate"] for r in subrows)/len(subrows),4), "loss", round(sum(r["loss_mean"] for r in subrows)/len(subrows),4))
    print("  first iter", {k:round(rows[0][k],4) if isinstance(rows[0][k],float) else rows[0][k] for k in ["iteration","train_batch_reward_mean","rollout_accuracy","rollout_integer_rate"]})
