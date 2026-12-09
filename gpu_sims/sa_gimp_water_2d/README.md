# GPU Adaptive GIMP Water

CUDA port of `cpu_sims/sa_gimp_water_2d`, with the same scene, parameters and frame
output. It builds the grid and seeds the particles with the CPU code, so both sims
start from the same state. Uses `double`, like the CPU version.

## Build (on the login node, no GPU needed)

```sh
scripts/build.sh
```

This runs `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`, loading
the `cuda` module first if `nvcc` is not on `PATH` (override with `CUDA_MODULE=...`).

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
| `--csv FILE` | per-frame wall time (and CPU time with `--compare`) |
| `--timing` | time every stage with CUDA events and print a per-stage summary at the end |
| `--timing-csv FILE` | also write per-frame, per-stage calls / GPU ms / host ms (implies `--timing`) |

### Nsight Systems profile

```sh
scripts/nsys_profile.sh 10        # frames; default 10
```

Run it from the login node; it submits itself with `srun -p v100 --gres=gpu:1`. It writes
`timing/sa_gimp_nsys.nsys-rep` and `timing/sa_gimp_nsys.txt`. The text file has the run
info, the sim output, the nsys stats tables and a `# Wall time` section at the end. Set
`PARTITION`, `TIME_LIMIT`, `MODE`, `NAME` or `EXTRA_ARGS` (e.g. `EXTRA_ARGS=--timing`) to
change the run; see the script header. Open the report in Nsight Systems, not Nsight Compute.

### Stage timing

```sh
srun -p v100 --gres=gpu:1 --time=0:05:00 ./build/sa_gimp_water -n 60 --no-render --timing-csv timing.csv
```

Each stage of a substep (`clear_grid`, `stable_dt`, `p2g`, `restrict`, `update_grid`,
`prolong`, `g2p`, `split`, `merge`) and the per-frame host stages (`download`, `render`)
are timed two ways: `gpu ms` is the span between CUDA events recorded around the stage,
and `host ms` is the time the host spends in the stage's call. The events are read back
once per frame, so timing adds no syncs inside a step. `gpu idle` in the summary is
frame wall time not covered by any stage: launch gaps and host round trips. The summary
skips frame 0 (one-time setup) when more than one frame is run.

## Files

| File | Contents |
|---|---|
| `main.cu` | arguments, scene setup, frame loop, stats |
| `water_sim.cuh/.cu` | `GpuWaterSim` and its kernels |
| `device_grid.cuh` | adaptive grid on the GPU (per-level node arrays, node kinds, leaf levels) |
| `gimp.cuh` | GIMP weights (device copy of the CPU `gimp.h`) |
| `scripts/build.sh` | configure and build into `build/` |
| `scripts/nsys_profile.sh` | Nsight Systems run on a GPU node; writes to `timing/` |
| `timing/` | profiling results (`.nsys-rep` reports and `.txt` summaries) |
| `stage_timer.cuh` | per-stage CUDA-event and host timing used by `--timing` |
| `gpu_types.cuh` | device `Vec2`, `Mat2`, `Particle`, `Node`, `Params` |
| `scene.h` | scene constants and obstacle; keep in sync with the CPU `main.cpp` |
| `render.cpp` | same frame image as the CPU `render.cpp` |
