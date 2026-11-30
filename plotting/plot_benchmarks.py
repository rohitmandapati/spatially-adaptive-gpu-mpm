import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(
    description="Plot per-frame simulation time from a benchmark CSV with columns "
                "particles,frame,time_ms (written by water_2d, or converted from "
                "gimp_water output as shown in the README)."
)
parser.add_argument("csv", help="Benchmark CSV file")
args = parser.parse_args()

input_path = Path(args.csv).resolve()
output_dir = input_path.parent / "plots"
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_path)

# A file may hold several runs back to back (water_2d runs 1k, 10k, 100k particles);
# a new run starts wherever the frame number fails to increase.
df["run"] = (df["frame"].diff() <= 0).cumsum()
runs = [g for _, g in df.groupby("run")]

for i, group in enumerate(runs):
    times = group["time_ms"]
    first, last = group["particles"].iloc[0], group["particles"].iloc[-1]
    # Particle count is constant for water_2d but changes every frame under
    # adaptive splitting/merging in sa_gimp_water_2d.
    varying = group["particles"].nunique() > 1

    if varying:
        name = input_path.stem if len(runs) == 1 else f"{input_path.stem}_run{i}"
    else:
        name = f"particles_{first}"

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(group["frame"], times, marker="o", markersize=3, label="Frame time")
    ax.axhline(times.mean(), color="red", linestyle="--",
               label=f"Mean: {times.mean():.3f} ms")

    if varying:
        ax2 = ax.twinx()
        ax2.plot(group["frame"], group["particles"], color="gray", alpha=0.6,
                 label="Particles")
        ax2.set_ylabel("Particles")
        title = f"MPM Benchmark - {name} ({first:,} → {last:,} particles)"
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right")
    else:
        title = f"MPM Benchmark - {first:,} Particles"
        ax.legend()

    ax.set_xlabel("Frame")
    ax.set_ylabel("Simulation Time (ms)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    fig.savefig(output_dir / f"{name}.png", dpi=150)
    plt.close(fig)

    particles = f"{first:,}→{last:,}" if varying else f"{first:,}"
    print(
        f"{name}: {particles} particles | "
        f"Mean: {times.mean():.3f} ms | "
        f"Std: {times.std():.3f} ms | "
        f"Min: {times.min():.3f} ms | "
        f"Max: {times.max():.3f} ms"
    )

print(f"\nPlots saved to {output_dir}/")
