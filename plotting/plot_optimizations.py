"""Plots for the two GPU SA-GIMP optimizations, from the CSVs in sa_gimp_opt/.

    python plotting/plot_optimizations.py

Writes into plotting/sa_gimp_plots/:
  opt_launch_sync.png  total GPU time for 300 frames: original port, + fused max speed,
                       + CUDA graph (mean of 2 runs each), labeled with speedup over CPU
  opt_sort_overhead.png  cost of the Morton/level sort at ~26k and ~100k particles
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = here / "sa_gimp_opt"
out = here / "sa_gimp_plots"
out.mkdir(exist_ok=True)

BAR = "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# 1. Launch/sync optimization: total GPU time per configuration
t = pd.read_csv(data / "optimization_totals.csv")
t["gpu_s"] = (t["gpu_s_run1"] + t["gpu_s_run2"]) / 2
t["speedup"] = t["cpu_s"] / t["gpu_s"]
base = t["gpu_s"].iloc[0]

fig, ax = plt.subplots(figsize=(9, 3.6))
y = range(len(t))[::-1]  # first config on top
ax.barh(list(y), t["gpu_s"], color=BAR, height=0.55)
for yi, (_, r) in zip(y, t.iterrows()):
    gain = "" if r["gpu_s"] == base else f", {100 * (1 - r['gpu_s'] / base):.0f}% faster"
    ax.text(r["gpu_s"] + 0.1, yi, f"{r['gpu_s']:.2f} s  ({r['speedup']:.1f}x vs CPU{gain})",
            va="center", color=INK, fontsize=10)
ax.set_yticks(list(y), t["config"], color=INK)
ax.set_xlim(0, base * 1.45)
ax.set_xlabel("GPU time for 300 frames (s), mean of 2 runs", color=INK2)
ax.set_title("Optimization 2: fewer launches and host syncs per step", color=INK, loc="left")
style(ax)
fig.tight_layout()
fig.savefig(out / "opt_launch_sync.png", dpi=150)
plt.close(fig)

# 2. Morton/level sort: overhead at two particle counts
s = pd.read_csv(data / "sort_overhead.csv")
labels = [f"~{p // 1000}k particles\n(res {r})" for p, r in zip(s["peak_particles"], s["base_res"])]

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.bar(labels, s["overhead_pct"], color=BAR, width=0.5)
for i, v in enumerate(s["overhead_pct"]):
    ax.text(i, v + 0.1, f"+{v:.1f}%", ha="center", color=INK, fontsize=11)
ax.set_ylabel("Extra GPU time with the sort (%)", color=INK2)
ax.set_ylim(0, s["overhead_pct"].max() * 1.3)
ax.set_title("Optimization 1: Morton/level sort is slower, less so at larger counts",
             color=INK, loc="left", fontsize=11)
style(ax)
ax.grid(axis="x", visible=False)
ax.grid(axis="y", color=GRID, linewidth=0.8)
fig.tight_layout()
fig.savefig(out / "opt_sort_overhead.png", dpi=150)
plt.close(fig)

for _, r in t.iterrows():
    print(f"{r['config']:<20} {r['gpu_s']:.2f} s  {r['speedup']:.1f}x vs CPU")
for _, r in s.iterrows():
    print(f"sort overhead at ~{r['peak_particles'] // 1000}k particles: +{r['overhead_pct']:.1f}%")
print(f"\nPlots saved to {out}/")
