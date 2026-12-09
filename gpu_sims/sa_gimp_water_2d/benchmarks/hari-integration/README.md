# Cumulative GB10 benchmark

spark1, CUDA 13.3, Release, base 64 adaptive scene, FP64. Median of three
40-frame trial means, excluding frames 0–4. Timings cover synchronized stepping,
without downloads or rendering. CPU reference comes from the earlier three-trial
run on the same node; GPU variants were rerun together. Phase profiles are separate
instrumented runs and do not sum to the uninstrumented frame times.

Each row adds to the previous row. The GPU baseline already sorts by particle level
and Morton cell order every 10 steps.

| Configuration | ms/frame | Speedup vs CPU |
|---|---:|---:|
| CPU | 991.542 | 1.00× |
| GPU baseline | 64.225 | 15.44× |
| + SoA | 63.127 | 15.71× |
| + warp tiling | 60.984 | 16.26× |
| + compact G2P | 54.825 | 18.09× |
| + 128-thread P2G | 53.945 | 18.38× |
| + fused maximum speed | 51.058 | 19.42× |
| + grid CUDA graph | 51.025 | 19.43× |

![Cumulative performance](cumulative.svg)

Fusing the maximum-speed reduction into G2P reduces frame time by 5.4% beyond
the previous combined version. CUDA graphs add no clear improvement: the 0.03 ms
median difference is smaller than trial variation. All GPU trials end at 7,227
substeps and 25,298 particles.

The fused reduction and graph replay adapt Hari's commits `446bdcb` and `ef8b3c6`
to the merged SoA/warp implementation. `594e4db` adds fusion; `f96177c` adds graph
replay and records the captured grid segment as `ms_grid_graph` during profiling.

Validation: adaptive, coarse and fine modes for all four fused/graph combinations
(12 configurations, 60 frames each), independent maximum-speed checks, CPU short
state comparisons, conservation, split/merge, wide stencils and partial warp
fixtures. Cross-mode transfer snapshots pass the existing tolerances. Compute
Sanitizer memcheck reports zero errors. These checks do not establish long-run
stability for every scene.

`run.py` records the exact cluster binary paths and commands. The raw `*.csv`
files and `measurements.json` contain all three trials and phase aggregates.
For the new binary, use `--no-graph` for fusion alone; add `--no-fused-dt` to disable
both. `--check-fused-dt` checks the cached maximum against a separate reduction
and should be omitted for performance measurements.
