# Full-step CUDA graph

spark1 / GB10, CUDA 13.3, Release, FP64 adaptive base-64 scene. Three trials of
40 frames; discard frames 0–4 and take the median trial mean. Timed synchronized
stepping excludes downloads/rendering. Phase times are separate instrumented runs.

| Configuration | ms/frame | Trial means (ms) |
|---|---:|---|
| fused | 50.880 | 50.834, 51.017, 50.880 |
| grid-graph | 50.767 | 50.767, 50.710, 50.837 |
| full-graph | 46.460 | 46.460, 46.561, 46.396 |

Full-step capture reduces frame time by 8.5% versus grid-only capture and 8.7%
versus fused G2P without graphs. All trials finish with 7,227 substeps and 25,298
particles. The cumulative graph retains the earlier CPU and GPU/SoA/tiling/compact
measurements and refreshes the fused and final graph bars from this run.

![Cumulative performance](cumulative.svg)

Captured work: grid clearing, P2G, restriction, grid update, prolongation, G2P,
splitting, periodic merging/compaction, periodic Morton sorting, post-merge
maximum-speed reduction, time-step upload and final scalar readback. Four cached
graph variants handle merge/sort scheduling. Device counts and sentinel padding
let CUB run without intermediate host count reads. Particle buffers retain fixed
addresses, and unused entries never participate in physics or survive selection.

The host still computes the next CFL time step and launches one graph per substep.
There is one synchronization/readback per substep; this does not capture a whole
frame into a device-controlled loop. `--no-graph` selects eager execution.

Validation passed: all 12 adaptive/coarse/fine × graph/fusion combinations (60
frames each); adaptive base 32 without sorting; CPU comparisons, conservation,
wide stencils, partial warps, split/merge and sort fixtures; graph/eager mode and
option transitions; captured phase timings; empty-state stepping. Compute Sanitizer
memcheck and synccheck both report zero errors. Graph code is commit `72921b7`.
