# Turns results.json into chart.png + summary table:  python results/study01/analyze.py
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
results = json.loads((HERE / "results.json").read_text())
order = ["r4", "r16", "r64", "r256", "r16_all_layers"]
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]


def stats(xs):
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


rows = []
for name in order:
    rs = [r for r in results if r["setting"] == name]
    if not rs:
        continue
    acc = stats([r["after"] for r in rs])
    rows.append(dict(name=name, n=len(rs), params=rs[0]["params"], acc=acc, accs=[r["after"] for r in rs],
                     per={c: stats([r["per_class"][c] for r in rs])[0] for c in CLASSES},
                     held=stats([r["heldout_end"] for r in rs])[0], secs=stats([r["seconds"] for r in rs])[0]))

before = st.mean(r["before"] for r in results)
print(f"Before training (plain model): {before:.1f}%   |   500 test articles, 3 seeds per setting\n")
print(f"{'setting':<16}{'adapter size':>14}{'accuracy mean':>15}{'+/- spread':>12}   {'each seed':<22}"
      + "".join(f"{c:>10}" for c in CLASSES) + f"{'held-out':>10}{'time':>7}")
for r in rows:
    seeds = ", ".join(f"{a:.1f}" for a in r["accs"])
    print(f"{r['name']:<16}{r['params']:>14,}{r['acc'][0]:>14.1f}%{r['acc'][1]:>11.1f}   {seeds:<22}"
          + "".join(f"{r['per'][c]:>9.1f}%" for c in CLASSES) + f"{r['held']:>10.3f}{r['secs']:>6.0f}s")

fig, ax = plt.subplots(figsize=(8, 4.5))
for i, r in enumerate(rows):
    color = "#e6550d" if "all" in r["name"] else "#3182bd"
    ax.scatter([i] * len(r["accs"]), r["accs"], color=color, alpha=0.45, s=40, zorder=2)
    ax.errorbar(i, r["acc"][0], yerr=r["acc"][1], fmt="o", color=color, markersize=10, capsize=8, linewidth=2, zorder=3)
ax.axhline(before, color="gray", linestyle="--", linewidth=1)
ax.text(len(rows) - 0.5, before + 0.5, f"before training {before:.1f}%", color="gray", ha="right", fontsize=9)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels([f"{r['name']}\n{r['params'] / 1e6:.1f}M numbers" for r in rows], fontsize=9)
ax.set_ylabel("accuracy on 500 unseen articles (%)")
ax.set_title("Study 01: LoRA rank and layers (big dot = mean +/- spread, small dots = each seed)", fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "chart.png", dpi=120)
print(f"\nchart: {HERE / 'chart.png'}")
