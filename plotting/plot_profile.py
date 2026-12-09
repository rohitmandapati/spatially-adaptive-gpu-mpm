"""Per-phase time breakdown for SA-GIMP, from `sa_gimp_water --profile --csv FILE`.

Columns: mode,frame,steps,particles,gpu_ms,cpu_ms,ms_<phase>... (CUDA-event time per phase).
Draws one PNG: stacked per-frame time by phase (left axis) with the particle count on
the right axis, and prints each phase's share of the total. "gaps/other" is the frame
time not covered by any phase (mostly launch gaps between kernels).

    python plot_profile.py sa_gimp_profile/baseline/sa_gimp_profile.csv --title "baseline"
Writes <csv dir>/plots/profile.png unless --out is given.
"""
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("csv", help="CSV from sa_gimp_water --profile --csv")
parser.add_argument("--title", default="", help="appended to the plot title, e.g. 'Morton sort'")
parser.add_argument("--out", help="output PNG path (default <csv dir>/plots/profile.png)")
args = parser.parse_args()

df = pd.read_csv(args.csv)
phases = [c for c in df.columns if c.startswith("ms_")]
names = [c[3:] for c in phases]
# Drop phases that never ran (e.g. sort with the sort disabled).
keep = [c for c in phases if df[c].sum() > 0]
names = [c[3:] for c in keep]

other = (df["gpu_ms"] - df[keep].sum(axis=1)).clip(lower=0)
series = [df[c] for c in keep] + [other]
labels = names + ["gaps/other"]
cmap = plt.get_cmap("tab10" if len(keep) <= 10 else "tab20")
colors = list(cmap.colors)[: len(keep)] + ["lightgray"]

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.stackplot(df["frame"], *series, labels=labels, colors=colors, alpha=0.9)
ax.set_xlabel("Frame")
ax.set_ylabel("GPU time per frame (ms)")
ax.grid(alpha=0.3)

ax2 = ax.twinx()
ax2.plot(df["frame"], df["particles"], color="black", linewidth=1.8, label="Particles")
ax2.set_ylabel("Particles")

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1.08, 1.0), frameon=False)
suffix = f" - {args.title}" if args.title else ""
ax.set_title(f"SA-GIMP GPU: time per phase and particle count{suffix}")
fig.tight_layout()

out = Path(args.out) if args.out else Path(args.csv).resolve().parent / "plots" / "profile.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")

total = df["gpu_ms"].sum()
print(f"total {total / 1000:.1f} s over {len(df)} frames (timers add overhead)")
for label, s in sorted(zip(labels, series), key=lambda t: -t[1].sum()):
    print(f"  {label:<12} {100 * s.sum() / total:5.1f}%")
print(f"\nPlot saved to {out}")
