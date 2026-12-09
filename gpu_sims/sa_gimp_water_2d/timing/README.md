# Timing results

Output of `scripts/nsys_profile.sh` (Nsight Systems) for `sa_gimp_water`:

| File | Contents |
|---|---|
| `<name>.nsys-rep` | the report; open it in the Nsight Systems GUI (not Nsight Compute) |
| `<name>.txt` | run info (GPU, commit, command), the sim's per-frame output, the nsys stats tables, and a `# Wall time` section at the end |
| `<name>_vs_baseline.txt` | `scripts/frame_times.py` comparison of this run with the baseline: per-frame times and speedups, totals, kernel and copy time, CUDA API call counts |
| `<name>_vs_baseline.csv` | the per-frame comparison as CSV |

The `# Wall time` section has three numbers:

- **total sim wall time**: per-frame simulation time, summed over frames (also per frame and per step). Before CUDA graphs (the baseline) this was host time around `sim.advance()`; now it is GPU time between events at the start and end of each frame, which excludes output work overlapped with the next frame
- **total loop wall time**: the whole frame loop, including output, stats and (in graph mode) the overlap between frames
- **total end-to-end wall time**: the whole `nsys profile` command, including CUDA setup, profiler startup and the stats reports

Runs:

| Name | Code |
|---|---|
| `sa_gimp_nsys` | baseline: the original code (commit `0743268`), before CUDA graphs and streams |
| `sa_gimp_nsys_graph` | default name for graph-mode runs |
| `sa_gimp_nsys_eager` | default name for `--no-graph` runs |

Set `NAME=...` to keep several runs side by side, and `BASELINE=...` to compare against a
different run.
