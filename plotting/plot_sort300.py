"""All four chain stages with the sort on and off over 300 frames (V100, base 64).

    python plotting/plot_sort300.py

Sort on:  valid trials pooled from plotting/sa_gimp_chain300/trials.csv and the sort-on rows of
          plotting/sa_gimp_sort300/trials.csv.
Sort off: sort-off rows of plotting/sa_gimp_sort300/trials.csv (same builds and flags plus --no-sort).
A trial is invalid if it hit the near-empty-node stall (it timed out, or ended with ~72k+ steps and
2,888 particles); invalid trials are left out of the medians. Stages are the deck's cumulative stages:
GPU baseline (6298d71), + fused max (3fdec97 --no-graph), + substep graph (3fdec97), full bundle
(c75dfdb --frame-graph). Writes sa_gimp_plots/sort300.png in the deck's style (ms/frame, lower is better).
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
out = here / "sa_gimp_plots"
out.mkdir(exist_ok=True)
GRAY, BLUE = "#a5adb8", "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

STAGES = [("gpu", "GPU baseline"), ("fused", "+ Fused max"), ("graph", "+ Substep graph"),
          ("tuned", "Full bundle")]

chain = pd.read_csv(here / "sa_gimp_chain300" / "trials.csv").rename(columns={"stage": "build"})
chain["sort"] = "sorton"
extra = pd.read_csv(here / "sa_gimp_sort300" / "trials.csv")
t = pd.concat([chain[extra.columns], extra], ignore_index=True)
valid = t[t["valid"] == 1]
med = valid.groupby(["build", "sort"])["gpu_s_300_frames"].median() * 1000 / 300  # ms/frame
n_ok = valid.groupby(["build", "sort"]).size()
n_bad = int((t["valid"] == 0).sum())

cpu = pd.read_csv(here / "sa_gimp_300" / "baseline" / "sa_gimp_benchmark.csv")["cpu_ms"].sum() / 1000
speed = lambda ms: cpu * 1000 / 300 / ms

fig, ax = plt.subplots(figsize=(10, 5.2))
h = 0.36
y = list(range(len(STAGES)))[::-1]
for yi, (key, name) in zip(y, STAGES):
    on, off = med[(key, "sorton")], med[(key, "sortoff")]
    ax.barh(yi + h / 2, on, height=h, color=GRAY, label="sort on (as in the deck)" if key == "gpu" else None)
    ax.barh(yi - h / 2, off, height=h, color=BLUE, label="sort off (--no-sort)" if key == "gpu" else None)
    ax.text(on + 0.4, yi + h / 2, f"{on:.1f}", va="center", fontsize=9, color=INK2)
    ax.text(off + 0.4, yi - h / 2, f"{off:.1f}   ({speed(off):.0f}× CPU)", va="center", fontsize=9, color=INK)
ax.set_yticks(y, [name for _, name in STAGES], color=INK)
ax.set_xlim(0, med.max() * 1.3)
ax.set_title("V100 · ms / frame · sort on vs off · all 300 frames", color=INK, loc="left")
ax.legend(frameon=False, loc="lower right")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(INK)
ax.tick_params(colors=INK)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
foot = (f"Median of valid trials; {n_bad} trial(s) hit the instability or timed out and are excluded. "
        f"CPU reference {cpu:.0f} s (separate run). Lower is better.")
fig.text(0.01, 0.01, foot, fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out / "sort300.png", dpi=150)
plt.close(fig)

print(f"{'stage':<16} {'sort on':>8} {'sort off':>9}   (ms/frame; valid trials on/off)")
for key, name in STAGES:
    on, off = med[(key, "sorton")], med[(key, "sortoff")]
    print(f"{name:<16} {on:8.1f} {off:9.1f}   {n_ok[(key, 'sorton')]}/{n_ok[(key, 'sortoff')]}  "
          f"sort on is {100 * (on / off - 1):+.1f}%  |  {speed(on):.1f}x -> {speed(off):.1f}x CPU")
print(f"\nPlot saved to {out}/sort300.png")
