"""Sort on vs off over 300 frames on the presented code (V100, base 64).

    python plotting/plot_sort300.py

Reads plotting/sa_gimp_sort300/trials.csv (3 trials per build and setting; a trial that timed out
at 120 s hit the near-empty-node stall and is marked invalid). The two builds are the deck's
GPU baseline (6298d71) and its best stage, substep graph (3fdec97, default flags); only the
--no-sort flag differs between the on/off bars. Writes sa_gimp_plots/sort300.png in the deck's style:
horizontal ms/frame bars, lower is better.
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
out = here / "sa_gimp_plots"
out.mkdir(exist_ok=True)
GRAY, BLUE = "#a5adb8", "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

t = pd.read_csv(here / "sa_gimp_sort300" / "trials.csv")
valid = t[t["valid"] == 1]
med = valid.groupby(["build", "sort"])["gpu_s_300_frames"].median() * 1000 / 300  # ms/frame
n_ok = valid.groupby(["build", "sort"]).size()

rows = [("GPU baseline", "gpu"), ("Best stage (substep graph)", "graph")]
labels, values, colors, notes = [], [], [], []
for name, b in rows:
    for setting, label, color in (("sorton", "sort on", GRAY), ("sortoff", "sort off", BLUE)):
        labels.append(f"{name} · {label}")
        values.append(med[(b, setting)])
        colors.append(color)
    on, off = med[(b, "sorton")], med[(b, "sortoff")]
    notes.append(f"{name}: sort on is {100 * (on / off - 1):+.1f}% vs off")

fig, ax = plt.subplots(figsize=(10, 4.2))
y = list(range(len(labels)))[::-1]
ax.barh(y, values, color=colors, height=0.6)
for yi, v in zip(y, values):
    ax.text(v + 0.5, yi, f"{v:.1f}", va="center", color=INK, fontsize=10)
ax.set_yticks(y, labels, color=INK)
ax.set_xlim(0, max(values) * 1.2)
ax.set_title("V100 · ms / frame · sort on vs off · all 300 frames", color=INK)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(INK)
ax.tick_params(colors=INK)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
foot = (f"Median of valid trials; baseline sort-on had {n_ok[('gpu', 'sorton')]} of 3 valid (the others hit the "
        f"instability and timed out). Lower is better.")
fig.text(0.01, 0.01, foot, fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out / "sort300.png", dpi=150)
plt.close(fig)

for n in notes:
    print(n)
print(f"\nPlot saved to {out}/sort300.png")
