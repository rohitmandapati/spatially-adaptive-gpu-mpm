# GPU Adaptive GIMP Water

FP64 CUDA implementation of `cpu_sims/sa_gimp_water_2d`, using the same initial
particles, grid, scene and parameters.

## Build and run on GB10

From this directory (compilation does not need a GPU):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121
cmake --build build -j
srun -N 1 --gpus-per-node=1 --time=0:05:00 ./build/sa_gimp_water -n 60
python3 make_apng.py frames_adaptive gpu_adaptive.png 60
```

| Flag | Meaning |
|---|---|
| `-n N` | Number of frames (default 300) |
| `--mode adaptive\|coarse\|fine` | Grid mode |
| `--base-res N` | Coarsest cells per side (default 64) |
| `--out DIR` | Frame directory (default `frames_<mode>`); use shared storage on the cluster |
| `--no-render` | Skip frame images |
| `--csv FILE` | Save per-frame timings |
| `--profile` | Add instrumented phase timings |
| `--compare` | Also run the CPU simulation |
| `--no-tiling` | Use direct global-atomic P2G |
| `--no-sort` | Disable periodic particle sorting |
| `--no-fused-dt` | Run maximum-speed reduction separately |
| `--no-graph` | Use eager kernel launches |
| `--frame-graph` | Capture the whole frame loop (experimental, CUDA 12.8+) |

## Optimizations

- Particle and grid SoA store each scalar field contiguously.
- Warp P2G combines contributions from lanes with matching stencils before global atomics.
- Compact G2P uses scalar stencil weights, with full-support fallback for wide stencils.
- P2G uses 128 threads per block. G2P uses 64-thread grid-stride blocks and also
  computes the maximum speed for the next time step.
- Particles are sorted by level and Morton cell order every 10 substeps.
- CUDA graphs capture each substep, including split/merge and sorting.
- Packed merge keys reduce radix-sort work; fused bookkeeping removes extra launches.

CMake defaults: `MPM_COMPACT_G2P=ON`, `MPM_P2G_THREADS=128`, `MPM_GRID_LAYOUT=SOA`.
Use `-DMPM_GRID_LAYOUT=AOS` for the grid layout control. Direct `nvcc` builds also
default to grid SoA; `-DMPM_GRID_SOA=0` selects AoS.

## Performance

On spark1, adaptive base 64 takes **42.55 ms/frame**, versus 43.42 for the previous
combined version (**2.0% faster**). With optional full-frame graphs, it takes
**42.29 ms/frame**, versus 43.57 (**3.0% faster**). These are medians of five
40-frame trials, excluding the first five frames, downloads and rendering.
[Measurements, diagnosis and validation](benchmarks/jacob-retest/README.md).

![Performance](benchmarks/jacob-retest/performance.svg)

Full-frame graphs remain opt-in (`--frame-graph`): `synccheck` reports divergent
warps in CUB inside conditional graphs. The
[earlier integration benchmark](benchmarks/frame-grid/README.md) includes a
standalone reproducer.

Earlier results: [SoA and transfers](benchmarks/README.md),
[Hari’s fused reduction and grid graphs](benchmarks/hari-integration/README.md),
[full-substep graphs](benchmarks/full-step-graph/README.md).

## V100 results

The [V100 rerun](benchmarks/v100/README.md) measures every cumulative stage again
on one node. Substep graphs are the fastest measured stage at 35.83 ms/frame;
the full combined version takes 42.56 ms/frame. The GB10 ranking does not carry
over to this run. Build with `-DCMAKE_CUDA_ARCHITECTURES=70` and CUDA 12.9.
