# Timing results

Output of `scripts/nsys_profile.sh` (Nsight Systems) for `sa_gimp_water`:

| File | Contents |
|---|---|
| `<name>.nsys-rep` | the report; open it in the Nsight Systems GUI (not Nsight Compute) |
| `<name>.txt` | run info (GPU, commit, command), the sim's per-frame output, the nsys stats tables, and a `# Wall time` section at the end |

The `# Wall time` section has three numbers:

- **total sim wall time**: time inside `sim.advance()`, summed over frames (also per frame and per step)
- **total loop wall time**: the frame loop, including the per-frame particle download and stats
- **total end-to-end wall time**: the whole `nsys profile` command, including CUDA setup, profiler startup and the stats reports

The default name is `sa_gimp_nsys`; set `NAME=...` to keep several runs side by side.
