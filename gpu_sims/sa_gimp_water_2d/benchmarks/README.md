# SoA / transfer benchmark

Measured on spark1 and spark2 (NVIDIA GB10), three trials of 40 frames.
The first five frames are excluded. Times cover synchronized stepping; downloads and rendering are excluded.

![Performance](performance.svg)

| Node | Base | Upstream (ms/frame) | This branch (ms/frame) | Speedup |
|---|---:|---:|---:|---:|
| spark1 | 64 | 65.094 | 54.323 | 1.198× |
| spark1 | 128 | 444.163 | 378.367 | 1.174× |
| spark2 | 64 | 65.131 | 54.624 | 1.192× |
| spark2 | 128 | 447.983 | 377.795 | 1.186× |

Tested revision: `938f7fb41a50`; upstream: `6298d71`. Error bars show the trial range.
This branch includes compact G2P and 128-thread P2G in addition to SoA and warp aggregation.

Regenerate with `python plot.py` (requires matplotlib).
