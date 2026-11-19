import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("csv", help="Benchmark CSV file")
args = parser.parse_args()

df = pd.read_csv(args.csv)

output_dir = Path(args.csv).resolve().parent / "plots"
output_dir.mkdir(parents=True, exist_ok=True)

for particles, group in df.groupby("particles"):
    group = group.sort_values("frame")

    mean_ms = group["time_ms"].mean()
    std_ms = group["time_ms"].std()

    plt.figure(figsize=(10, 5))
    plt.plot(group["frame"], group["time_ms"], marker="o", markersize=3)
    plt.axhline(
        mean_ms,
        color="red",
        linestyle="--",
        label=f"Mean: {mean_ms:.3f} ms"
    )

    plt.xlabel("Frame")
    plt.ylabel("Simulation Time (ms)")
    plt.title(f"MPM Benchmark - {particles:,} Particles")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_dir / f"particles_{particles}.png", dpi=150)
    plt.close()

    print(
        f"{particles:>8,} particles | "
        f"Mean: {mean_ms:.3f} ms | "
        f"Std: {std_ms:.3f} ms | "
        f"Min: {group['time_ms'].min():.3f} ms | "
        f"Max: {group['time_ms'].max():.3f} ms"
    )

print(f"\nPlots saved to {output_dir}/")