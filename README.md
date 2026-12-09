Spatially-adaptive, GPU-accelerated material point method. More to come. 

To visualize CPU baselines, make sure to have ffmpeg installed for rendering with `sudo apt install ffmpeg`. Run the binary as `./binary frames steps-per-frame` to generate frames and `ffmpeg -framerate 30 -i frames/frame_%04d.ppm -c:v libx264 -pix_fmt yuv420p binary_name.mp4`. Replace `frames`, `steps-per-frame`, and `binary_name.mp4` with desired numbers and output name. 

To run the spatially adaptive gimp:

After running `make` in the directory `cpu_sims/sa_gimp_water_2d`, run `./gimp_water [-n frames] [--mode adaptive|coarse|fine]`

To build the uniform-grid water baseline, run `make` in `cpu_sims/water_2d`, then `./water_2d [frames] [steps-per-frame]` (or `make run FRAMES=180 STEPS=45`). It benchmarks 1k, 10k and 100k particles and writes per-frame timings to `benchmark.csv`.

## Plotting benchmark timings

`plotting/plot_benchmarks.py` plots per-frame simulation time and writes PNGs to a `plots/` directory next to its input file. Install its dependencies once from the repo root:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r plotting/requirements.txt
```

For `water_2d`, pass the generated CSV (one plot per particle count, `plots/particles_<n>.png`):

```bash
cd cpu_sims/water_2d && make run && python ../../plotting/plot_benchmarks.py benchmark.csv
```

For `sa_gimp_water_2d`, `gimp_water` writes the same `particles,frame,time_ms` format to `benchmark_<mode>.csv` (one plot per run, named after the CSV, with particle count on a second axis since adaptive splitting changes it every frame):

```bash
cd cpu_sims/sa_gimp_water_2d && make && ./gimp_water -n 300 --mode adaptive && python ../../plotting/plot_benchmarks.py benchmark_adaptive.csv
```

Use `--mode coarse` / `--mode fine` (writing `benchmark_coarse.csv` / `benchmark_fine.csv`) to compare against the uniform grids.

## GPU benchmark results

![Performance](gpu_sims/sa_gimp_water_2d/benchmarks/performance.svg)

[Measurements, method, and raw data](gpu_sims/sa_gimp_water_2d/README.md#performance).
