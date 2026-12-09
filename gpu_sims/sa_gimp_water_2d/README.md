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

## Known limitations

**The sim blows up at `--base-res 128` and above (CPU and GPU alike).** Results in the
report are at the default resolution, 64, which usually runs 300 frames cleanly: the CPU
run is deterministic and clean, but about 5 of 60 GPU runs at res 64 hit the same blow-up
(for example one run of the original binary where frame 142 took 80345 steps and the
particle count fell from ~23k to ~9k; one cumulative-chain run that ended at 71948 steps
and 2888 particles; and 2 of 3 baseline sort-on runs in the sort comparison that never
finished a frame within 120 s). Parallel atomics make the GPU's summation order, and so
whether it triggers, vary from run to run. Benchmarks here report the median of the
valid trials and say how many were valid.

- `dt` is the simulated time one step advances. Each frame is 1/60 s, split into steps
  whose size is set by the fastest particle (CFL):
  `dt = cfl * dx / (sound speed + max speed)`. Normally `dt` is ~4.9e-5 s at res 128,
  about 360 steps per frame.
- The grid update divides by node mass (`v = mv / m`, `a = f / m`) and only skips nodes
  with `m <= 0`. Some nodes end up with almost no mass (1e-19 to 1e-24, against ~1e-6
  normally) but a force that is not correspondingly small, so `|f / m|` reaches ~1e8 and
  the node velocity thousands of units.
- Usually no particle puts real weight on such a node, so nothing happens (they appear
  from step ~3500 on). Near frame 50, a particle picks one up at nearly full weight: its
  speed jumps from 2.79 to 8319 in one step, then grows to ~1e45. `dt` collapses to
  ~1e-49, so a frame would need ~1e27 steps and never finishes; the run looks hung.
- The unmodified CPU code does the same at res 128 (frame 54 takes 995 steps instead of
  ~365, then it hangs in frame 56). So it is a limitation of this SA-GIMP implementation,
  not of the GPU port; the GPU hits it a few frames earlier because parallel atomics sum
  in a different order.
- The usual MPM fix is a small-mass cutoff (treat nodes below it as empty). The CPU code
  is left as is. An earlier branch (`hari-gpu-mpm`, commit 033f9dc; not in this code) added it to the
  GPU only as `--mass-cutoff R`, and it did **not** reliably fix the blow-up: at res 128 with R = 1e-6 or 1e-3, runs with the
  sort off still stalled around frame 55 in 3 of 5 runs; runs with the sort on finished,
  but with the sort the run is reproducible, so those passes are effectively one sample.
  At res 256 it blows up around frame 12 with either R, and `--trace` shows nodes with
  real mass getting forces ~1e9 times that mass, so there is a second failure mode there.
  Found with a `--trace` diagnostic on that branch (commit 0449f31; not in this code).

**Morton/level sort was ~4.4% slower at the default scene on the original AoS layout** (~26k particles at the peak):
11.7 s vs 11.1 s over 300 frames. At this size the particle data (~2.3 MB) fits in the
V100's 6 MB L2 and the step is dominated by fixed per-step costs, so there is little for
the sort to win back. At res 128 (~100k particles, with the mass cutoff above) it was ~1.3%
slower per step: 0.649 vs 0.641 ms over frames 0-54, consistent over 10 runs
(`plotting/sa_gimp_scaling/sort_res128.csv`). These sort numbers predate the SoA layout. Frames 0-54 are compared because some
sort-off runs stalled after that.

**On the presented code the sort costs more** (V100, 300 frames, 3 trials each;
`plotting/sa_gimp_sort300/trials.csv`, `plot_sort300.py`). Only `--no-sort` differs between
on and off. Substep-graph build (the deck's best stage): 35.6 ms/frame with the sort, 29.5
without, so the sort is +20.9%; without it that stage is about 53x the CPU over 300 frames
instead of 44x. Original GPU baseline: 38.9 vs 36.9 ms/frame (+5.6%), but only 1 of its 3
sort-on trials finished (the others hit the stall above), so treat that one as a single
sample. With the sort off, all four deck stages in ms/frame: baseline 36.9, + fused max 29.1,
+ substep graph 29.5, full bundle 34.6 (45x CPU). So the fused-max and substep-graph stages are
the fastest configurations measured, about 29 ms/frame (53-54x CPU, a tie within trial noise),
and the full bundle stays about 17% slower than them even without the sort. One fused-max
sort-off trial hit the stall and is excluded. The cumulative benchmark and the deck keep the
sort on.

**Per-step overhead dominates at the default scene.** From `--profile` over 300 frames on the original port (pre-SoA):
P2G 19%, G2P 17%, grid passes (clear, restrict, update, prolong) ~33%, `stable_dt` 10%,
split + merge ~14%, gaps between kernels ~6%. The grid passes and syncs cost the same
every frame regardless of particle count; the grid is only ~87k nodes, so those kernels
are short and likely launch/latency-bound (inferred, not traced with `nsys`).
In a profile of the substep-graph build (`plotting/sa_gimp_profile300/best_stage/`; profile mode
runs the grid phases eagerly), the host-sync phase `stable_dt` falls from 4.28 to 0.36 ms/frame
against the baseline (the fused max speed), while P2G rises from 8.9 to 13.0 ms (warp tiling).

**CPU and GPU agree closely but not bit-for-bit.** Same grid, seed, formulas, constants
and `double` precision. Particle counts are identical through frame 10, then drift from
floating-point summation order: 0.2% apart at the peak, 2.3% at frame 299; total steps
differ by 0.04%.

## Optimizations

- Particle and grid SoA store each scalar field contiguously.
- Warp P2G combines contributions from lanes with matching stencils before global atomics.
- Compact G2P uses scalar stencil weights, with full-support fallback for wide stencils.
- P2G uses 128 threads per block. G2P uses 64-thread grid-stride blocks and also
  computes the maximum speed for the next time step.
- Particles are sorted by level and Morton cell order every 10 substeps.
- CUDA graphs capture each substep, including split/merge and sorting.
- Packed merge keys reduce radix-sort work; fused bookkeeping removes extra launches.

| File | Contents |
|---|---|
| `main.cu` | arguments, scene setup, frame loop, stats |
| `water_sim.cuh/.cu` | `GpuWaterSim` and its kernels |
| `device_grid.cuh` | adaptive grid on the GPU (per-level node arrays, node kinds, leaf levels) |
| `gimp.cuh` | GIMP weights (device copy of the CPU `gimp.h`) |
| `gpu_types.cuh` | device `Vec2`, `Mat2`, `Particle`, `Node`, `Params` |
| `scene.h` | scene constants and obstacle; keep in sync with the CPU `main.cpp` |
| `render.cpp` | same frame image as the CPU `render.cpp` |
| `run_sweep.sh` | sort on/off sweep over `--base-res` |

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
