"""Per-phase GPU time per frame: deck baseline vs the best stage, from --profile runs (V100, 300 frames).

    python plotting/plot_profile_compare.py

Baseline = the deck's GPU baseline code (6298d71, sort on): plotting/sa_gimp_profile/morton_sort/.
Best stage = substep-graph build (3fdec97), run with --profile: plotting/sa_gimp_profile300/best_stage/.
Profile mode runs the grid phases eagerly (grid_graph stays ~0), and the timers add overhead, so
use this for where time goes, not for the headline speedups. Writes sa_gimp_plots/profile_compare.png.
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
out = here / "sa_gimp_plots"
out.mkdir(exist_ok=True)
GRAY, BLUE = "#a5adb8", "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

base = pd.read_csv(here / "sa_gimp_profile" / "morton_sort" / "sa_gimp_profile.csv")
best = pd.read_csv(here / "sa_gimp_profile300" / "best_stage" / "sa_gimp_profile.csv")
phases = [c for c in best.columns if c.startswith("ms_")]
phases = [c for c in phases if base.get(c, pd.Series([0])).sum() > 0 or best[c].sum() > 0]


def per_frame(df):
    ms = {p: df[p].mean() if p in df else 0.0 for p in phases}
    ms["ms_gaps/other"] = max(df["gpu_ms"].mean() - sum(ms.values()), 0.0)
    return ms


b, s = per_frame(base), per_frame(best)
keys = [k for k in b if b[k] > 0.05 or s[k] > 0.05]
labels = [k[3:].replace("_", " ") for k in keys]

fig, ax = plt.subplots(figsize=(10, 5.6))
n = len(keys)
y = list(range(n))[::-1]
h = 0.38
ax.barh([yi + h / 2 for yi in y], [b[k] for k in keys], height=h, color=GRAY, label="GPU baseline")
ax.barh([yi - h / 2 for yi in y], [s[k] for k in keys], height=h, color=BLUE,
        label="Best stage (SoA + tiling + fused max, profiled)")
for yi, k in zip(y, keys):
    ax.text(b[k] + 0.1, yi + h / 2, f"{b[k]:.1f}", va="center", fontsize=8, color=INK2)
    ax.text(s[k] + 0.1, yi - h / 2, f"{s[k]:.1f}", va="center", fontsize=8, color=INK)
ax.set_yticks(y, labels, color=INK)
ax.set_xlabel("ms per frame (average over 300 frames)", color=INK2)
ax.set_title("Where the time goes · V100 · profiled runs", color=INK, loc="left")
ax.legend(frameon=False, loc="upper right")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(INK)
ax.tick_params(colors=INK)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
fig.text(0.01, 0.005, f"Profiled totals: baseline {sum(b.values()):.1f} ms/frame, best stage "
         f"{sum(s.values()):.1f} ms/frame (timers add overhead).", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out / "profile_compare.png", dpi=150)
plt.close(fig)

for k in keys:
    print(f"{k[3:]:<14} baseline {b[k]:6.2f}   best stage {s[k]:6.2f}  ms/frame")
print(f"\nPlot saved to {out}/profile_compare.png")
