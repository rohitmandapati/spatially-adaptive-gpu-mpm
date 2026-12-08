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
