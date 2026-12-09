#!/usr/bin/env python3
"""Per-frame wall time of sa_gimp_water runs, and a comparison against a baseline run.

Reads the text output of a run: either a timing/<name>.txt written by
scripts/nsys_profile.sh, or the plain stdout of ./build/sa_gimp_water. It uses the
per-frame lines ("gpu frame N steps S particles P ... X ms"), the "total ... wall time"
lines and, when present, the nsys stats tables (cuda_api_sum, cuda_gpu_kern_sum,
cuda_gpu_mem_time_sum).

Usage:
  scripts/frame_times.py RUN.txt                         per-frame table and summary
  scripts/frame_times.py --baseline BASE.txt RUN.txt     side-by-side, with speedups
  options: --csv OUT.csv  also write the per-frame table
           --skip N       leave the first N frames out of the averages (default 1:
                          frame 0 carries one-time setup)

Standard library only, so it runs on the cluster's python3.
"""
import argparse
import csv
import re
import statistics
import sys

FRAME_RE = re.compile(
    r"^gpu frame\s+(\d+)\s+steps\s+(\d+)\s+particles\s+(\d+).*?([\d.]+) ms\s*$")
TOTAL_SIM_RE = re.compile(r"total sim wall time: ([\d.]+) ms over (\d+) frames, (\d+) steps")
TOTAL_LOOP_RE = re.compile(r"total loop wall time: ([\d.]+) ms")
TOTAL_E2E_RE = re.compile(r"total end-to-end wall time: ([\d.]+) s")
REPORT_RE = re.compile(r"Executing '(\w+)' stats report")


def parse(path):
    """Returns a dict with frames, totals, header info and nsys tables."""
    run = {"path": path, "frames": [], "info": {}, "tables": {}}
    table = None
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            for key in ("commit", "command", "gpu", "execution"):
                if line.startswith(key + ":"):
                    run["info"].setdefault(key, line.split(":", 1)[1].strip())
            m = FRAME_RE.match(line)
            if m:
                frame, steps, particles, ms = m.groups()
                run["frames"].append({"frame": int(frame), "steps": int(steps),
                                      "particles": int(particles), "ms": float(ms)})
                continue
            for key, rx in (("sim_ms", TOTAL_SIM_RE), ("loop_ms", TOTAL_LOOP_RE),
                            ("e2e_s", TOTAL_E2E_RE)):
                m = rx.search(line)
                if m:
                    run.setdefault(key, float(m.group(1)))
            m = REPORT_RE.search(line)
            if m:
                table = run["tables"].setdefault(m.group(1), {})
                continue
            if table is not None:
                row = parse_row(line)
                if row:
                    name, values = row
                    table[name] = values
    if "execution" not in run["info"]:
        cmd = run["info"].get("command", "")
        run["info"]["execution"] = ("eager (--no-graph)" if "--no-graph" in cmd else
                                    "original (no 'execution:' line: before CUDA graphs)")
    return run


def parse_row(line):
    """A stats-table data row: numbers (with commas) then a name. Returns (name, numbers)."""
    parts = line.split()
    if len(parts) < 4:
        return None
    nums = []
    for i, p in enumerate(parts):
        try:
            nums.append(float(p.replace(",", "")))
        except ValueError:
            if i < 3:
                return None
            return " ".join(parts[i:]), nums
    return None


def table_sum(run, report, column):
    """Sum of one numeric column over a stats table (column 1 = total time in ns)."""
    rows = run["tables"].get(report, {})
    return sum(v[column] for v in rows.values() if len(v) > column) if rows else None


def api(run, name):
    """(calls, total ns) for one CUDA API, or (0, 0)."""
    rows = run["tables"].get("cuda_api_sum", {})
    for key, v in rows.items():
        if key == name or key.startswith(name + "_v"):
            return int(v[2]), v[1]
    return 0, 0.0


def summary(run, skip):
    frames = run["frames"]
    timed = [f["ms"] for f in frames[skip:]] or [f["ms"] for f in frames]
    steps = frames[-1]["steps"] if frames else 0
    total_ms = sum(f["ms"] for f in frames)
    s = {
        "frames": len(frames),
        "steps": steps,
        "total_ms": run.get("sim_ms", total_ms),
        "mean_ms": statistics.mean(timed) if timed else float("nan"),
        "median_ms": statistics.median(timed) if timed else float("nan"),
        "us_per_step": 1e3 * run.get("sim_ms", total_ms) / steps if steps else float("nan"),
        "loop_ms": run.get("loop_ms"),
        "e2e_s": run.get("e2e_s"),
    }
    kern = table_sum(run, "cuda_gpu_kern_sum", 1)
    mem = table_sum(run, "cuda_gpu_mem_time_sum", 1)
    # Inside a CUDA graph, nsys lists memset nodes as "memset32"-style kernels rather than
    # [CUDA memset] operations; count them as memory time so modes compare like for like.
    graph_memsets = sum(v[1] for name, v in run["tables"].get("cuda_gpu_kern_sum", {}).items()
                        if name.startswith("memset") and len(v) > 1)
    if kern is not None:
        s["kernel_ms"] = (kern - graph_memsets) / 1e6
    if mem is not None or graph_memsets:
        s["mem_ms"] = ((mem or 0) + graph_memsets) / 1e6
    for name in ("cudaLaunchKernel", "cudaGraphLaunch", "cudaMemcpy", "cudaMemcpyAsync",
                 "cudaStreamSynchronize", "cudaEventSynchronize"):
        calls, ns = api(run, name)
        s[name] = (calls, ns / 1e6)
    return s


def fmt(v, spec=".3f"):
    return "-" if v is None else format(v, spec)


def print_single(run, skip):
    print(f"# {run['path']}")
    for key in ("gpu", "commit", "command", "execution"):
        if key in run["info"]:
            print(f"  {key}: {run['info'][key]}")
    print(f"\n  {'frame':>5} {'steps':>7} {'particles':>9} {'ms':>9}")
    for f in run["frames"]:
        print(f"  {f['frame']:>5} {f['steps']:>7} {f['particles']:>9} {f['ms']:>9.3f}")
    s = summary(run, skip)
    print(f"\n  frames {s['frames']}, steps {s['steps']}")
    print(f"  sim wall {s['total_ms']:.3f} ms  ({s['us_per_step']:.2f} us/step)")
    print(f"  mean {s['mean_ms']:.3f} ms/frame, median {s['median_ms']:.3f} ms/frame"
          f" (frames {skip}+)")
    if s["loop_ms"] is not None:
        print(f"  loop wall {s['loop_ms']:.3f} ms")
    if "kernel_ms" in s:
        busy = s["kernel_ms"] + s.get("mem_ms", 0)
        print(f"  GPU kernels {s['kernel_ms']:.3f} ms, memsets/copies {s.get('mem_ms', 0):.3f} ms,"
              f" idle ~{s['total_ms'] - busy:.3f} ms ({100 * (1 - busy / s['total_ms']):.1f}%)")


ROWS = [
    ("sim wall time (ms)", "total_ms", ".3f", True),
    ("mean ms/frame", "mean_ms", ".3f", True),
    ("median ms/frame", "median_ms", ".3f", True),
    ("us/step", "us_per_step", ".2f", True),
    ("loop wall time (ms)", "loop_ms", ".3f", True),
    ("GPU kernel time (ms)", "kernel_ms", ".3f", True),
    ("GPU memset+copy time (ms)", "mem_ms", ".3f", True),
]
API_ROWS = ["cudaLaunchKernel", "cudaGraphLaunch", "cudaMemcpy", "cudaMemcpyAsync",
            "cudaStreamSynchronize", "cudaEventSynchronize"]


def print_compare(base, run, skip):
    print(f"# baseline: {base['path']}")
    print(f"#   {base['info'].get('commit', '?')}  {base['info'].get('execution', '')}")
    print(f"# run:      {run['path']}")
    print(f"#   {run['info'].get('commit', '?')}  {run['info'].get('execution', '')}\n")

    bf = {f["frame"]: f for f in base["frames"]}
    rf = {f["frame"]: f for f in run["frames"]}
    common = sorted(set(bf) & set(rf))
    print(f"  {'frame':>5} {'base ms':>9} {'run ms':>9} {'speedup':>8} {'base steps':>10}"
          f" {'run steps':>9} {'base parts':>10} {'run parts':>9}")
    for k in common:
        b, r = bf[k], rf[k]
        flag = "" if (b["steps"], b["particles"]) == (r["steps"], r["particles"]) else "  *"
        print(f"  {k:>5} {b['ms']:>9.3f} {r['ms']:>9.3f} {b['ms'] / r['ms']:>7.2f}x"
              f" {b['steps']:>10} {r['steps']:>9} {b['particles']:>10} {r['particles']:>9}{flag}")
    if any((bf[k]["steps"], bf[k]["particles"]) != (rf[k]["steps"], rf[k]["particles"])
           for k in common):
        print("  * steps or particle count differ: the runs did not take the same path"
              " (atomics make small differences normal; large ones are worth a look)")

    sb, sr = summary(base, skip), summary(run, skip)
    print(f"\n  {'':28} {'baseline':>12} {'run':>12} {'change':>10}")
    for label, key, spec, lower_better in ROWS:
        b, r = sb.get(key), sr.get(key)
        change = f"{b / r:.2f}x" if b and r else "-"
        print(f"  {label:28} {fmt(b, spec):>12} {fmt(r, spec):>12} {change:>10}")
    for name in API_ROWS:
        (bc, bms), (rc, rms) = sb[name], sr[name]
        if bc or rc:
            print(f"  {name + ' calls':28} {bc:>12} {rc:>12}")
            print(f"  {name + ' host ms':28} {bms:>12.3f} {rms:>12.3f}")
    print("\n  change = baseline / run (above 1 means the run is faster or smaller)."
          f" Means and medians skip the first {skip} frame(s).")
    if "kernel_ms" in sr and sr.get("cudaGraphLaunch", (0, 0))[0] and not sr["cudaLaunchKernel"][0]:
        print("  note: graph-mode kernels appear in cuda_gpu_kern_sum only when nsys traces"
              " graphs per node (--cuda-graph-trace=node, set by scripts/nsys_profile.sh).")


def write_csv(path, base, run):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if base:
            bf = {x["frame"]: x for x in base["frames"]}
            w.writerow(["frame", "base_steps", "base_particles", "base_ms", "run_steps",
                        "run_particles", "run_ms", "speedup"])
            for r in run["frames"]:
                b = bf.get(r["frame"])
                if b:
                    w.writerow([r["frame"], b["steps"], b["particles"], b["ms"], r["steps"],
                                r["particles"], r["ms"], b["ms"] / r["ms"]])
        else:
            w.writerow(["frame", "steps", "particles", "ms"])
            for r in run["frames"]:
                w.writerow([r["frame"], r["steps"], r["particles"], r["ms"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="run output (timing/<name>.txt or sim stdout)")
    ap.add_argument("--baseline", help="baseline run output to compare against")
    ap.add_argument("--csv", help="write the per-frame table to this CSV")
    ap.add_argument("--skip", type=int, default=1, help="frames left out of the averages")
    args = ap.parse_args()

    run = parse(args.run)
    if not run["frames"]:
        sys.exit(f"no 'gpu frame' lines in {args.run}")
    base = None
    if args.baseline:
        base = parse(args.baseline)
        if not base["frames"]:
            sys.exit(f"no 'gpu frame' lines in {args.baseline}")
        print_compare(base, run, args.skip)
    else:
        print_single(run, args.skip)
    if args.csv:
        write_csv(args.csv, base, run)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
