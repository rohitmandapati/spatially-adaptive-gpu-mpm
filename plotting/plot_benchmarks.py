import argparse
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# gimp_water stdout, e.g.
# "frame   12  steps   1980  particles   2888 (by type: 2888 0 0)    631.4 ms"
LOG_LINE = re.compile(r"^frame\s+(\d+).*?particles\s+(\d+).*?([\d.]+)\s*ms\s*$")

parser = argparse.ArgumentParser(
    description="Plot per-frame simulation time from a water_2d benchmark CSV "
                "or a sa_gimp_water_2d stdout log."
)
parser.add_argument("input", help="benchmark.csv (water_2d) or saved gimp_water output")
args = parser.parse_args()

input_path = Path(args.input).resolve()
output_dir = input_path.parent / "plots"
output_dir.mkdir(parents=True, exist_ok=True)


def load_log(path):
    rows = []
    for line in path.read_text().splitlines():
        m = LOG_LINE.match(line.strip())
        if m:
            rows.append((int(m[2]), int(m[1]), float(m[3])))
    if not rows:
        raise SystemExit(f"No 'frame ... particles ... ms' lines found in {path}")
    return pd.DataFrame(rows, columns=["particles", "frame", "time_ms"])


with open(input_path) as f:
    is_csv = f.readline().strip().startswith("particles,")

if is_csv:
    # One run per particle count; particle count is constant within a run.
    df = pd.read_csv(input_path)
    runs = [(f"particles_{n}", g) for n, g in df.groupby("particles")]
else:
    # A single run whose particle count may change every frame (adaptive splitting).
    runs = [(input_path.stem, load_log(input_path))]

for name, group in runs:
    group = group.sort_values("frame")
    times = group["time_ms"]
    first, last = group["particles"].iloc[0], group["particles"].iloc[-1]
    varying = group["particles"].nunique() > 1

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(group["frame"], times, marker="o", markersize=3, label="Frame time")
    ax.axhline(times.mean(), color="red", linestyle="--",
               label=f"Mean: {times.mean():.3f} ms")

    if varying:
        ax2 = ax.twinx()
        ax2.plot(group["frame"], group["particles"], color="gray", alpha=0.6,
                 label="Particles")
        ax2.set_ylabel("Particles")
        title = f"MPM Benchmark - {input_path.stem} ({first:,} → {last:,} particles)"
        handles = ax.get_legend_handles_labels()
        handles2 = ax2.get_legend_handles_labels()
        ax.legend(handles[0] + handles2[0], handles[1] + handles2[1], loc="lower right")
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
