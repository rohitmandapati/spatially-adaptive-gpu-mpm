"""Plots for the SA-GIMP benchmark CSV written by `sa_gimp_water --csv FILE [--compare]`.

Columns: mode,frame,steps,particles,gpu_ms,cpu_ms (cpu_ms is empty without --compare).
Writes <csv dir>/plots/{frame_time,speedup,particles}.png and prints a summary.
"""
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("csv", help="CSV from sa_gimp_water --csv")
args = parser.parse_args()

df = pd.read_csv(args.csv)
has_cpu = df["cpu_ms"].notna().any()

output_dir = Path(args.csv).resolve().parent / "plots"
output_dir.mkdir(parents=True, exist_ok=True)
title = f"SA-GIMP ({df['mode'].iloc[0]})"

# Frame time, GPU vs CPU
plt.figure(figsize=(10, 5))
plt.plot(df["frame"], df["gpu_ms"], marker="o", markersize=3, label=f"GPU (mean {df['gpu_ms'].mean():.1f} ms)")
if has_cpu:
    plt.plot(df["frame"], df["cpu_ms"], marker="o", markersize=3, label=f"CPU (mean {df['cpu_ms'].mean():.1f} ms)")
    plt.yscale("log")
plt.xlabel("Frame")
plt.ylabel("Simulation Time per Frame (ms)")
plt.title(f"{title} - Frame Time")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / "frame_time.png", dpi=150)
plt.close()

# Speedup per frame
if has_cpu:
    speedup = df["cpu_ms"] / df["gpu_ms"]
    total = df["cpu_ms"].sum() / df["gpu_ms"].sum()
    plt.figure(figsize=(10, 5))
    plt.plot(df["frame"], speedup, marker="o", markersize=3)
    plt.axhline(total, color="red", linestyle="--", label=f"Overall: {total:.1f}x")
    plt.xlabel("Frame")
    plt.ylabel("Speedup (CPU ms / GPU ms)")
    plt.title(f"{title} - GPU Speedup over CPU")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "speedup.png", dpi=150)
    plt.close()

# Particle count: shows splitting as water enters the refined band
plt.figure(figsize=(10, 5))
plt.plot(df["frame"], df["particles"])
plt.xlabel("Frame")
plt.ylabel("Particles")
plt.title(f"{title} - Particle Count")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / "particles.png", dpi=150)
plt.close()

print(f"GPU: mean {df['gpu_ms'].mean():.2f} ms | min {df['gpu_ms'].min():.2f} | max {df['gpu_ms'].max():.2f}")
if has_cpu:
    print(f"CPU: mean {df['cpu_ms'].mean():.2f} ms | min {df['cpu_ms'].min():.2f} | max {df['cpu_ms'].max():.2f}")
    print(f"Overall speedup: {total:.1f}x (per frame {speedup.min():.1f}x - {speedup.max():.1f}x)")
print(f"\nPlots saved to {output_dir}/")
