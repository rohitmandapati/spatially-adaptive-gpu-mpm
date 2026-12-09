# Full-frame graphs and grid-node SoA

Integrated on top of particle SoA, warp P2G, compact G2P, 128-thread P2G, fused
maximum speed, Morton sorting and full-substep CUDA graphs.

spark1 (NVIDIA GB10), CUDA 13.3, Release, FP64, adaptive base 64. Median of three
40-frame trial means after dropping frames 0–4. Synchronized stepping excludes
particle downloads and rendering. All trials finish at 7,227 substeps / 25,298
particles. CPU reference and earlier cumulative bars retain their prior measurements;
the five configurations below were rerun together.

| Configuration | ms/frame | Trial means (ms) |
|---|---:|---|
| Previous combined solver | 46.848 | 46.844, 46.848, 47.095 |
| Integration control: AoS grid, substep graph | 46.619 | 46.543, 46.809, 46.619 |
| + Jacob full-frame graph | 46.797 | 46.833, 46.492, 46.797 |
| + Rohit grid SoA, substep graph | 43.392 | 43.392, 43.672, 43.253 |
| Both additions together | 43.530 | 43.530, 43.455, 43.640 |

Grid SoA provides the measurable improvement. Full-frame capture does not improve
this case beyond trial variation. Both additions together reduce frame time by
7.1% versus the previous combined solver and reach 22.8× the earlier CPU reference.
Grid SoA with substep graphs is slightly faster in these medians.

![Cumulative performance](grid.svg)

## Implementation

- Rohit's grid SoA (`8d37806`, adapted in `37cae4b`) separates the nine grid-node
  fields into contiguous arrays. `MPM_GRID_LAYOUT=SOA` is now the default;
  `-DMPM_GRID_LAYOUT=AOS` selects the control layout.
- Jacob's full-frame graph (`d85f48b`, adapted in `75c8504`) moves CFL time-step
  calculation and the substep loop onto the GPU. A WHILE node and conditional
  selection preserve merge/sort scheduling and all preceding kernel optimizations.
  The host reads back at frame boundaries. It is opt-in with `--frame-graph` and
  requires CUDA 13+ in this integration. `--no-frame-graph` keeps substep replay;
  `--no-graph` selects eager launches.
- The measurement excludes output, so Jacob's asynchronous output-copy overlap is
  not integrated into, or credited by, this stepping benchmark.

Phase profiles are separate instrumented runs. Substep graphs use CUDA events;
conditional graphs use GPU global-timer markers because conditional bodies cannot
contain event nodes. Phase sums are not the uninstrumented wall times.

## Validation and checker limitation

Both layouts pass CPU short-state comparisons, conservation, split/merge, wide
stencils, partial warps, sorting, empty-state handling, graph/option transitions and
captured profiling checks. The matrix covers adaptive/coarse/fine × graph on/off ×
fusion on/off (24 configurations, 60 frames each), plus base-32 adaptive/no-sort.
`memcheck` passes with full-frame graphs; `synccheck` passes with substep graphs.
The synccheck runs explicitly set `MPM_TEST_NO_FRAME=1`; they do not establish a
clean synchronization check for conditional graphs.

Full-frame `synccheck` reports divergent-warp errors inside CUB reduction/sort
kernels. The included standalone `cub_conditional_repro.cu` reproduces the sort
report without our simulator: identical CUB sorting in an ordinary graph passes,
while a conditional graph fails under synccheck. The unresolved CUDA/CUB–checker
interaction is why full-frame mode remains experimental and opt-in. Functional
agreement and memcheck do not substitute for a clean synccheck result.

```sh
nvcc -O2 -lineinfo -arch=sm_121 cub_conditional_repro.cu -o cub_conditional_repro
srun -N 1 --gpus-per-node=1 compute-sanitizer --tool synccheck ./cub_conditional_repro direct
srun -N 1 --gpus-per-node=1 compute-sanitizer --tool synccheck ./cub_conditional_repro
```

`run-final.py` records exact cluster paths, flags and validation modes. Raw CSVs,
trial aggregates and checker logs are included. Regenerate charts with
`python plot.py` (matplotlib).
