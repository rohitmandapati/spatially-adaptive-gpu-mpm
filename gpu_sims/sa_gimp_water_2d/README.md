# GPU Adaptive GIMP Water

CUDA port of `cpu_sims/sa_gimp_water_2d`, with the same scene, parameters and frame
output. It builds the grid and seeds the particles with the CPU code, so both sims
start from the same state. Uses `double`, like the CPU version.

## Build (on the login node, no GPU needed)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run (on a GPU node)

```sh
srun -p v100 --gres=gpu:1 --time=0:05:00 ./build/sa_gimp_water -n 60
python3 make_apng.py frames_adaptive gpu_adaptive.png 60
```

| Flag | Meaning |
|---|---|
| `-n N` | frames to simulate (default 300) |
| `--mode adaptive\|coarse\|fine` | same modes as the CPU sim |
| `--out DIR` | frame directory (default `frames_<mode>`); must be on shared storage, not `/tmp` |
| `--no-render` | skip writing frames |
| `--compare` | also step the CPU sim and print its stats each frame |
| `--cpu-only` | run only the CPU sim (no GPU needed, e.g. on the login node) |
| `--no-sort` | disable the periodic Morton/level sort of the particle array |
| `--profile` | add per-phase GPU ms columns to the csv (CUDA events, ~15% overhead) |
| `--no-fused-dt` | compute the max speed in a separate pass each step (old path) |
| `--no-graph` | launch restrict/update/prolong separately instead of as one CUDA graph |
| `--mass-cutoff R` | GPU only: treat grid nodes lighter than R x a finest particle's mass as empty (not in the CPU code; see below) |
| `--trace` | per-step `dt` / max speed on stderr; print grid nodes with \|v\| > 5000 |
| `--base-res N` | coarsest cells per side (default 64); each doubling gives ~4x the particles |

`run_sweep.sh OUT.csv` runs the sort on/off comparison over several `--base-res` values
in one GPU job.

## Known limitations

**The sim blows up at `--base-res 128` and above (CPU and GPU alike).** Results in the
report are at the default resolution, 64, which almost always runs 300 frames cleanly:
the CPU run is deterministic and clean, and 1 of about 20 GPU runs hit the same blow-up
at res 64 (one run of the original binary: frame 142 took 80345 steps and the particle
count fell from ~23k to ~9k). Parallel atomics make the GPU's summation order, and so
whether it triggers, vary from run to run.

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
  is left as is. The GPU has it as an option, `--mass-cutoff R` (off by default), and it
  does **not** reliably fix the blow-up: at res 128 with R = 1e-6 or 1e-3, runs with the
  sort off still stalled around frame 55 in 3 of 5 runs; runs with the sort on finished,
  but with the sort the run is reproducible, so those passes are effectively one sample.
  At res 256 it blows up around frame 12 with either R, and `--trace` shows nodes with
  real mass getting forces ~1e9 times that mass, so there is a second failure mode there.
  Found with `--trace`.

**Morton/level sort is ~4.4% slower at the default scene** (~26k particles at the peak):
11.7 s vs 11.1 s over 300 frames. At this size the particle data (~2.3 MB) fits in the
V100's 6 MB L2 and the step is dominated by fixed per-step costs, so there is little for
the sort to win back. At res 128 (~100k particles, with `--mass-cutoff`) it is ~1.3%
slower per step: 0.649 vs 0.641 ms over frames 0-54, consistent over 10 runs
(`plotting/sa_gimp_scaling/sort_res128.csv`). Frames 0-54 are compared because some
sort-off runs stalled after that.

**Per-step overhead dominates at the default scene.** From `--profile` over 300 frames:
P2G 19%, G2P 17%, grid passes (clear, restrict, update, prolong) ~33%, `stable_dt` 10%,
split + merge ~14%, gaps between kernels ~6%. The grid passes and syncs cost the same
every frame regardless of particle count; the grid is only ~87k nodes, so those kernels
are short and likely launch/latency-bound (inferred, not traced with `nsys`).

**CPU and GPU agree closely but not bit-for-bit.** Same grid, seed, formulas, constants
and `double` precision. Particle counts are identical through frame 10, then drift from
floating-point summation order: 0.2% apart at the peak, 2.3% at frame 299; total steps
differ by 0.04%.

## Files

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

## SoA and transfer optimization

Particles use separate scalar arrays, converted to host records at upload/download.
P2G groups warp lanes with matching stencils and sums contributions before global atomics.
G2P uses compact scalar stencil weights while preserving full support and FP64 arithmetic.
The tested defaults are `MPM_COMPACT_G2P=ON` and `MPM_P2G_THREADS=128`.
Use `--no-tiling` to select the original global-atomic P2G kernel.

## Performance

Measured on spark1 and spark2 (NVIDIA GB10), three trials of 40 frames.
The first five frames are excluded. Times cover synchronized stepping; downloads and rendering are excluded.

![Performance](benchmarks/performance.svg)

| Node | Base | Upstream (ms/frame) | This branch (ms/frame) | Speedup |
|---|---:|---:|---:|---:|
| spark1 | 64 | 65.094 | 54.323 | 1.198× |
| spark1 | 128 | 444.163 | 378.367 | 1.174× |
| spark2 | 64 | 65.131 | 54.624 | 1.192× |
| spark2 | 128 | 447.983 | 377.795 | 1.186× |

Tested revision: `938f7fb41a50`; upstream: `6298d71`. Error bars show the trial range.
This branch includes compact G2P and 128-thread P2G in addition to SoA and warp aggregation.

[Results and raw CSVs](benchmarks/) · regenerate with `python benchmarks/plot.py` (requires matplotlib).
