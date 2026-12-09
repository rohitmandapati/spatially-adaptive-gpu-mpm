# V100 cumulative benchmark

Tesla V100-PCIE-32GB on gpu2, CUDA 12.9.86, driver 580.178.04. CPU reference:
one pinned thread on the same node's Xeon Gold 6148. Release builds target `sm_70`.

FP64 adaptive base 64, five trials of 40 frames, excluding frames 0–4. Reported
values are median trial means. GPU order is randomized. Timing covers synchronized
stepping without downloads or rendering. Three separate instrumented trials give
the phase breakdown; those sums differ from uninstrumented wall time.

## Results

Each row through final tuning adds to the previous row. The GPU baseline includes
level/Morton sorting every ten substeps. The last two rows are separate controls.

| Configuration | ms/frame | Speedup vs CPU |
|---|---:|---:|
| CPU (one thread) | 1561.047 | 1.00× |
| GPU baseline | 42.005 | 37.16× |
| + Particle SoA | 40.413 | 38.63× |
| + Warp tiling | 43.197 | 36.14× |
| + Compact G2P | 41.176 | 37.91× |
| + 128-thread P2G | 41.189 | 37.90× |
| + Fused maximum speed | 36.890 | 42.32× |
| + Full-substep graph | 35.826 | 43.57× |
| + Full-frame graph | 38.768 | 40.27× |
| + Grid SoA | 44.118 | 35.38× |
| + G2P / bookkeeping tuning | 42.562 | 36.68× |
| Grid SoA with substep graphs | 40.553 | 38.49× |
| Final tuning with substep graphs | 40.495 | 38.55× |

The fastest measured cumulative stage is substep graphs: **35.83 ms/frame**,
**43.6× CPU** and **1.17× GPU baseline** (14.7% less time).
The full combined version takes **42.56 ms/frame**, 1.3% longer than the GPU
baseline. Grid SoA, full-frame graphs and warp tiling regress on this workload.
Particle SoA, compact G2P and fused reduction help; 128-thread P2G is effectively
tied with 256 threads. The final tuning bundle recovers some of the graph/grid
loss, but does not beat the earlier substep-graph stage. These are V100/CUDA 12.9
results, not a controlled isolation of hardware from toolchain differences.

![Cumulative performance](results.svg)

## Work and validation

All 96 GPU timing/profile runs have identical per-frame substep and particle-count
traces, ending at 7,227 substeps / 25,298 particles. The CPU reference ends at
7,225 / 25,181; floating-point accumulation changes its adaptive trajectory slightly.
CPU and GPU start from the same scene and simulate the same frame durations.

Eighteen validation configurations pass: both pre-tuning grid layouts with substep
and full-frame graphs, plus final tuning across adaptive/coarse/fine and graph/fusion
modes, including base-32/no-sort. Tests include CPU state comparisons, conservation,
split/merge, wide stencils, partial warps, empty states and option transitions.
Memcheck passes in both graph modes; substep synccheck passes. Full-frame synccheck
still reports divergent warp errors in CUB reduction/sort (`synccheck-frame.log`),
so full-frame capture remains opt-in. No claim of a clean full-frame synchronization
check is made.

## Reproduce

`manifest.json` records source commits and build options. `prepare.py` extracts
those revisions and applies the CUDA 12.9 compatibility changes. The conditional
WHILE/SWITCH path is enabled for CUDA 12.8+; version-specific graph API signatures
preserve the CUDA 13 path. Both full-frame binaries pass a smoke test before timing;
these measurements do not silently fall back to substep graphs.

```sh
python3 prepare.py
python3 build.py
sbatch cpu.sbatch
# After the CPU job finishes (the queue allows only one job per user):
sbatch gpu.sbatch
# After the main GPU job finishes:
sbatch controls.sbatch
python3 analyze.py
python3 plot.py
```

The scripts target gpu2 in the default `v100` partition. CPU runs request no GPU;
GPU allocations end with each script. `frames.csv` archives every measured frame,
`measurements.json` stores trial means and phase aggregates, and `validation.txt`
summarizes the checks. The two extra controls were measured in a second GPU job.
