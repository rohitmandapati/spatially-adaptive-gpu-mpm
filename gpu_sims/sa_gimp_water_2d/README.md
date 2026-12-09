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

## SoA and transfer optimization

Particles use separate scalar arrays, converted to host records at upload/download.
P2G groups warp lanes with matching stencils and sums contributions before global atomics.
G2P uses compact scalar stencil weights while preserving full support and FP64 arithmetic.
The tested defaults are `MPM_COMPACT_G2P=ON` and `MPM_P2G_THREADS=128`.
Use `--no-tiling` to select the original global-atomic P2G kernel.

## Grid node layout (experiment)

`-DMPM_GRID_LAYOUT=AOS|SOA` selects how grid nodes are stored; anything else fails at
configure time.

- **AOS (default, the reference):** one `gpu::Node` record per node.
- **SOA:** nine contiguous `double` arrays (`m`, `mv.x`, `mv.y`, `f.x`, `f.y`, `v.x`,
  `v.y`, `vNew.x`, `vNew.y`). They share one allocation; each field is padded to a
  256-byte multiple, so one `cudaMemset` still clears the grid.

Kernels use the field accessors in `device_grid.cuh`, so both layouts run the same
physics code, launch configuration and atomic order. The selected layout is printed in
the run header and written to `<csv>.meta` next to `--csv` output; the CSV columns are
unchanged.

`grid_layout_check` (built alongside) checks each grid stage against a host reference
and, with `--dump`/`--compare-stages`, compares two builds:

```sh
for L in aos soa; do
  ./build-grid-$L/grid_layout_check --tiling on  --dump grid-$L-warp.bin
  ./build-grid-$L/grid_layout_check --tiling off --dump grid-$L-atomic.bin
done
./build-grid-aos/grid_layout_check --compare-stages grid-aos-warp.bin grid-soa-warp.bin
./build-grid-aos/grid_layout_check --compare-stages grid-aos-atomic.bin grid-soa-atomic.bin
```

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
