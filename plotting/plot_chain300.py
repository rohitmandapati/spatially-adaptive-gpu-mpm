"""300-frame check of the cumulative GPU optimization chain on the V100.

    python plotting/plot_chain300.py

Reads plotting/sa_gimp_chain300/{trials,frames}.csv (written from 3 trials per stage with the
cumulative benchmark's builds and flags, base 64, 300 frames, one V100 on a Xeon Gold 6148 node)
and the CPU reference from plotting/sa_gimp_300/baseline/sa_gimp_benchmark.csv (cpu_ms column).

Writes into plotting/sa_gimp_plots/:
  chain300_speedup.png     speedup vs CPU over all 300 frames, one bar per stage; styled like
                           the deck (gray stages, fastest stage blue, full bundle orange)
  chain300_ms_per_frame.png  the same stages as ms/frame bars in the deck's style
  chain300_particles.png   particle count over the 300 frames
  chain300_frame_time.png  GPU ms per frame for each stage (median of valid trials), with the
                           particle count in a panel underneath (shared frame axis, no dual axis)
A trial is invalid if it hit the near-empty-node blow-up (about 72k steps, 2,888 particles at
the end); invalid trials are left out of the medians and are counted in the footnote.
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = here / "sa_gimp_chain300"
out = here / "sa_gimp_plots"
out.mkdir(exist_ok=True)

STAGES = [
    ("gpu", "GPU baseline"),
    ("fused", "+ Fused max"),
    ("graph", "+ Substep graph"),
    ("tuned", "Full bundle"),
]
# Categorical slots 1-4 in fixed order (blue, orange, aqua, yellow)
COLORS = {"gpu": "#2a78d6", "fused": "#eb6834", "graph": "#1baf7a", "tuned": "#eda100"}
# Deck convention: earlier stages gray, the stage in focus blue, the full bundle orange
GRAY, BLUE, ORANGE = "#a5adb8", "#2a78d6", "#eb8d1f"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def style(ax, grid_axis):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


trials = pd.read_csv(data / "trials.csv")
frames = pd.read_csv(data / "frames.csv")
cpu = pd.read_csv(here / "sa_gimp_300" / "baseline" / "sa_gimp_benchmark.csv")
cpu_s = cpu["cpu_ms"].sum() / 1000
n_frames = len(frames)

valid = trials[trials["valid"] == 1]
n_bad = int((trials["valid"] == 0).sum())
gpu_s = valid.groupby("stage")["gpu_s_300_frames"].median()
n_ok = valid.groupby("stage").size()

note = (f"V100, base 64, {n_frames} frames, median of valid trials (3 per stage; {n_bad} trial hit the "
        f"blow-up and is excluded). CPU: one thread, {cpu_s:.0f} s from a separate run (Xeon Silver 4210R).")

# 1. Speedup vs CPU over all 300 frames, in the deck's style
labels = ["CPU"] + [name for key, name in STAGES]
speed = [1.0] + [cpu_s / gpu_s[key] for key, _ in STAGES]
best = max(range(1, len(speed)), key=lambda i: speed[i] if STAGES[i - 1][0] != "tuned" else 0)
colors = [GRAY] * len(labels)
colors[best] = BLUE                      # fastest stage
colors[labels.index("Full bundle")] = ORANGE

fig, ax = plt.subplots(figsize=(10, 4.4))
y = list(range(len(labels)))[::-1]
ax.barh(y, speed, color=colors, height=0.6)
for yi, s_ in zip(y, speed):
    ax.text(s_ + 0.5, yi, f"{s_:.1f}\u00d7", va="center", color=INK, fontsize=10)
ax.set_yticks(y, labels, color=INK)
ax.set_xlim(0, 53)
ax.set_title(f"Speedup vs CPU \u00b7 V100 \u00b7 all {n_frames} frames \u00b7 sort on", color=INK)
style(ax, "x")
fig.text(0.01, 0.01, note, fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out / "chain300_speedup.png", dpi=150)
plt.close(fig)

# 1b. ms/frame bars in the deck's style ("V100 \u00b7 ms / frame", lower is better)
ms_vals = [1000 * gpu_s[key] / n_frames for key, _ in STAGES]
ms_colors = [GRAY] * len(STAGES)
fastest = min(range(len(STAGES)), key=lambda i: ms_vals[i] if STAGES[i][0] != "tuned" else 1e9)
ms_colors[fastest] = BLUE
ms_colors[[k for k, _ in STAGES].index("tuned")] = ORANGE
fig, ax = plt.subplots(figsize=(10, 3.8))
y = list(range(len(STAGES)))[::-1]
ax.barh(y, ms_vals, color=ms_colors, height=0.6)
for yi, v in zip(y, ms_vals):
    ax.text(v + 0.6, yi, f"{v:.1f}", va="center", color=INK, fontsize=10)
ax.set_yticks(y, [name for _, name in STAGES], color=INK)
ax.set_xlim(0, max(ms_vals) * 1.2)
ax.set_title(f"V100 \u00b7 ms / frame \u00b7 all {n_frames} frames \u00b7 sort on", color=INK)
style(ax, "x")
fig.text(0.01, 0.01, note + " Lower is better.", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(out / "chain300_ms_per_frame.png", dpi=150)
plt.close(fig)

# 1c. particle count over the run (same physics in every stage)
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(frames["frame"], frames["particles"], color=INK, linewidth=1.8)
ax.set_xlabel("Frame", color=INK2)
ax.set_ylabel("Particles", color=INK2)
ax.set_title("Particle count over the run (adaptive splitting, then merging)", color=INK, loc="left")
style(ax, "y")
fig.tight_layout()
fig.savefig(out / "chain300_particles.png", dpi=150)
plt.close(fig)

# 2. GPU ms per frame by stage, particle count underneath
fig, (ax, axp) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1]})
for key, name in STAGES:
    ax.plot(frames["frame"], frames[f"gpu_ms_{key}"], color=COLORS[key], linewidth=1.8, label=name)
ax.set_ylabel("GPU time per frame (ms)", color=INK2)
ax.set_ylim(bottom=0)
ax.set_title(f"GPU time per frame by stage, {n_frames} frames", color=INK, loc="left")
ax.legend(frameon=False, ncol=4, loc="upper right")
style(ax, "y")

axp.plot(frames["frame"], frames["particles"], color=INK, linewidth=1.6)
axp.set_ylabel("Particles", color=INK2)
axp.set_xlabel("Frame", color=INK2)
style(axp, "y")
fig.text(0.01, 0.005, note, fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out / "chain300_frame_time.png", dpi=150)
plt.close(fig)

for key, name in STAGES:
    print(f"{name:<16} {gpu_s[key]:6.2f} s  {cpu_s / gpu_s[key]:5.1f}x vs CPU  ({n_ok[key]} valid trials)")
print(f"\nPlots saved to {out}/")
