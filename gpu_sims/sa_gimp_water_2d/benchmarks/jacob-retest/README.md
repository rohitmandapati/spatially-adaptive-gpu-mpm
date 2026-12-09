# Jacob optimization retest

spark1, NVIDIA GB10 (48 SMs), CUDA 13.3, Release, FP64 adaptive base 64.
Control: `3fdec97`. Changes adapted from Jacob's `ced49f0`.

Each trial runs 40 frames and excludes frames 0–4. Timings cover synchronized
stepping without downloads or rendering. Trial order is randomized. Every run
ends with 7,227 substeps and 25,298 particles. Tables show median trial means.

## Results

Individual changes, three trials each:

| Added to control | Substep graph (ms/frame) | Full-frame graph (ms/frame) |
|---|---:|---:|
| Nothing | 43.591 | 43.377 |
| Packed merge keys | 43.188 | 43.069 |
| Split bookkeeping | 43.308 | 43.180 |
| Frame-loop bookkeeping | 43.481 | 42.976 |
| Fixed-grid P2G and G2P | 44.532 | 44.512 |
| All four | 44.087 | 43.809 |

A separate seven-trial run confirmed that keys and bookkeeping together help.
The final five-trial run then isolated G2P from P2G:

| Configuration | Substep graph (ms/frame) | Full-frame graph (ms/frame) |
|---|---:|---:|
| Control | 43.417 | 43.569 |
| Keys + bookkeeping | 43.006 | 42.809 |
| Keys + bookkeeping + G2P sizing (retained) | **42.553** | **42.288** |
| Speedup over control | **1.020×** | **1.030×** |

Every retained-version trial beat every control trial in its graph mode. Gains
apply to this scene and measurement window; they are not a claim about every scene.

![Performance and transfer diagnosis](performance.svg)

## What helps and what hurts

- **Packed merge keys:** sort only the bits needed for `(type, x, y)` instead of
  all 64. Base 64 needs 20 bits. Keep the same stable ordering and an all-ones
  sentinel above valid keys. In repeated full-frame profiles, merge time falls
  from about 0.93 to 0.65 ms/frame.
- **Split bookkeeping:** the last block checks capacity and publishes the next
  pass count, removing separate checks and repeated device-to-device copies.
  Every thread still participates in the fence and block barriers.
- **Frame-loop bookkeeping:** one kernel finishes the current substep and selects
  the next one. This only changes full-frame mode; the small substep difference
  in the first table is measurement variation.
- **G2P sizing:** 64-thread blocks, two blocks per SM, with a grid-stride loop.
  Each lane keeps its maximum speed across iterations before the warp reduction.
  This avoids idle blocks and reduces maximum-speed atomics. The isolated G2P
  addition improves both graph modes, so it is retained.
- **P2G sizing:** the same fixed grid loses overall. With both transfer changes,
  frames 5–14 are about 4% faster, but frames 30–39 are 4–5% slower. The grid has
  6,144 lanes while the scene grows to 25,298 particles. Repeated full-frame
  profiles show G2P improving (12.53 → 12.07 ms), but P2G and restriction worsening
  (15.51 + 2.98 → 15.83 + 4.27 ms). This identifies the regression around P2G and
  its downstream work; the exact cache/atomic mechanism was not measured. Keep
  the existing 128-thread P2G launch.

Merge and bookkeeping occupy a small share of the frame. Their savings are useful
but cannot produce a large speedup while transfers dominate. Profiles are separate
instrumented runs; their phase sums are not the uninstrumented frame times.

## Validation

The retained version passes 14 configurations: adaptive/coarse/fine with substep,
full-frame, eager and unfused modes at base 16, plus base-32 adaptive/no-sort with
both graph modes. Each runs 60 frames and includes CPU comparisons, conservation,
split/merge, wide stencils, partial warps and graph transitions.
Memcheck passes with both graph modes; synccheck passes with substep graphs.
The existing [conditional-graph synccheck limitation](../frame-grid/README.md)
remains; full-frame graphs are still opt-in. See [validation.txt](validation.txt).

`frames.csv` contains all frame timings; `measurements.json` contains trial means.
`results`, `confirmation` and `g2p-confirmation` identify the three batches.
`selected` means keys + bookkeeping; `g2p` also includes G2P sizing.
The initial batch's phase profiles overlapped CPU compilation; the diagnostic
phase values above use the separate three-profile confirmation batch.
Regenerate the figure with `python plot.py` (matplotlib and numpy).

To compare built control and candidate binaries using the same timing protocol:

```sh
srun -N 1 -w spark1 --gpus-per-node=1 python run.py \
  --control /path/to/control/sa_gimp_water \
  --candidate /path/to/candidate/sa_gimp_water --out results
```
