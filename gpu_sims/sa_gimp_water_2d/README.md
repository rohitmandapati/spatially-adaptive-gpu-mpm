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

## Warp P2G

The default P2G path groups warp lanes by adaptive-level stencil origin and
sizes, sums FP64 contributions in registers, and lets one peer update each
node with global atomic adds. Sparse groups and partial warps use explicit
lane masks. Use `--no-tiling` to run the original global-atomic P2G kernel.

## Performance

Measured on spark1 and spark2 (NVIDIA GB10), three trials of 40 frames.
The first five frames are excluded. Times cover synchronized stepping; downloads and rendering are excluded.

![Performance](benchmarks/performance.png)

| Node | Base | Upstream (ms/frame) | This branch (ms/frame) | Speedup |
|---|---:|---:|---:|---:|
| spark1 | 64 | 65.094 | 62.915 | 1.035× |
| spark1 | 128 | 444.163 | 420.402 | 1.057× |
| spark2 | 64 | 65.131 | 62.946 | 1.035× |
| spark2 | 128 | 447.983 | 422.308 | 1.061× |

Tested revision: `d72b5c7b6321`; upstream: `6298d71`. Error bars show the trial range.

[Results and raw CSVs](benchmarks/) · regenerate with `python benchmarks/plot.py` (requires matplotlib).
