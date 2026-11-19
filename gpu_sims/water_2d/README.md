# CUDA MPM Water

A simple 2D water simulation in CUDA C++, built with NVCC for Windows and Linux.

## Run

Requires an NVIDIA GPU and driver, the CUDA Toolkit (includes NVCC), CMake 3.23+,
and a CUDA-compatible C++ compiler. On Windows, install Visual Studio's C++ build
tools; on Linux, use GCC or Clang. SDL2 is downloaded during the first build if
needed, so that build requires internet access.
On Linux, install SDL2 development files (`libsdl2-dev` on Ubuntu or
`sdl2-compat-devel` on Fedora).

Open a terminal in this folder and run:

```sh
# Linux
sh run.sh
```

```bat
:: Windows
run.bat
```

**Space:** pause/resume. **R:** reset. **Esc:** quit.
The default is 10,000 particles. Pass `--particles 100000` to change it.

The build finds NVCC in standard CUDA installation directories even when it is
not on `PATH`. For a custom installation, set `CUDAToolkit_ROOT` to its directory.

To build manually:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

## Benchmarks

RTX 5090, CUDA 13.1, GCC 15.3.1, Release build. Fixed 128×128 grid and water
volume. Median of five trials, each with 2,048 warmup and 2,048 timed steps.

| Particles | GPU ms per step | Estimated simulation FPS |
| ---: | ---: | ---: |
| 100 | 0.010248 | 609.9 |
| 1,000 | 0.020471 | 305.3 |
| 10,000 | 0.018248 | 342.5 |
| 100,000 | 0.082238 | 76.0 |
| 1,000,000 | 1.245568 | 5.0 |

Timing covers the grid clear and simulation kernels. FPS uses 160 steps per
frame and excludes rendering and CPU transfers. The 100- and 1,000-particle
cases undersample the grid.

To rerun all five counts using a CUDA build (Linux):

```sh
./build/mpm_water --benchmark > benchmarks.csv
```

On Windows, use `build\Release\mpm_water.exe --benchmark > benchmarks.csv`.
