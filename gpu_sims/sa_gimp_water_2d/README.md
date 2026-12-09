# GPU Adaptive GIMP Water

CUDA port of `cpu_sims/sa_gimp_water_2d`, with the same scene, parameters and frame
output. It builds the grid and seeds the particles with the CPU code, so both sims
start from the same state. Uses `double`, like the CPU version.

Each frame runs as one CUDA graph by default: the step state (dt, frame time, particle
count, step counter) lives on the GPU, a WHILE conditional node loops over substeps and an
IF node runs the merge every 20th step, and each frame's output is copied to the host on a
second stream while the next frame runs. `--no-graph` launches the same work directly.
See `docs/graphs_streams_explainer/graphs_streams_explainer.pdf` at the repo root.
Graph mode needs CUDA 12.4+; older toolkits fall back to `--no-graph` behaviour.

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
| `--csv FILE` | per-frame time (and CPU time with `--compare`) |
| `--no-graph` | eager mode: launch each substep directly (one host sync per substep), no frame overlap |
| `--timing` | time every stage with CUDA events and print a per-stage summary at the end (implies `--no-graph`) |
| `--timing-csv FILE` | also write per-frame, per-stage calls / GPU ms / host ms (implies `--timing`) |

### Nsight Systems profile

```sh
scripts/nsys_profile.sh 10        # frames; default 10
```

Run it from the login node; it submits itself with `srun -p v100 --gres=gpu:1`. It writes
`timing/sa_gimp_nsys_graph.{nsys-rep,txt}` (or `_eager` with `EXTRA_ARGS=--no-graph`). The
text file has the run info, the sim output, the nsys stats tables and a `# Wall time`
section at the end. The script then compares the run with the original pre-graph profile,
`timing/sa_gimp_nsys.txt`, into `timing/<name>_vs_baseline.{txt,csv}`. Set `PARTITION`,
`TIME_LIMIT`, `MODE`, `NAME`, `BASELINE` or `EXTRA_ARGS` to change the run; see the script
header. Open the report in Nsight Systems, not Nsight Compute.

nsys traces every graph node one by one (`--cuda-graph-trace=node`), which inflates
graph-mode wall time a lot (243 vs 162 us/step in one test). Use these profiles to see
which kernels ran; measure wall time with plain runs:

```sh
for m in "" --no-graph; do srun -p v100 --gres=gpu:1 --time=0:05:00 ./build/sa_gimp_water -n 10 --no-render $m | tail -2; done
```

### Per-frame times and comparisons

```sh
scripts/frame_times.py timing/sa_gimp_nsys_graph.txt                       # one run
scripts/frame_times.py --baseline timing/sa_gimp_nsys.txt timing/sa_gimp_nsys_graph.txt
```

Reads any run's output (an nsys `.txt` or plain sim stdout) and prints each frame's time,
steps and particle count, plus totals. With `--baseline` it prints both runs side by side
with per-frame speedups, flags frames whose steps or particle counts differ, and compares
kernel time, memset/copy time and CUDA API call counts from the nsys tables. `--csv FILE`
writes the per-frame table.

### Stage timing

```sh
srun -p v100 --gres=gpu:1 --time=0:05:00 ./build/sa_gimp_water -n 60 --no-render --timing-csv timing.csv
```

Stage timing runs in eager mode, since graph nodes cannot carry the timer's events.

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
| `scripts/nsys_profile.sh` | Nsight Systems run on a GPU node; writes to `timing/` and compares with the baseline |
| `scripts/frame_times.py` | per-frame times of a run, and comparison against a baseline run |
| `timing/` | profiling results (`.nsys-rep` reports and `.txt` summaries) |
| `stage_timer.cuh` | per-stage CUDA-event and host timing used by `--timing` |
| `gpu_types.cuh` | device `Vec2`, `Mat2`, `Particle`, `Node`, `Params`, `StepState` |
| `scene.h` | scene constants and obstacle; keep in sync with the CPU `main.cpp` |
| `render.cpp` | same frame image as the CPU `render.cpp` |
