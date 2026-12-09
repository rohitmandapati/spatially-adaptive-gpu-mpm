#!/usr/bin/env bash
# Profile sa_gimp_water with Nsight Systems on a GPU node.
#
# Run from the login node: the script resubmits itself with srun. Inside an existing
# allocation (salloc / sbatch) it runs directly. Writes, in timing/:
#   <NAME>.nsys-rep   the report, for the Nsight Systems GUI
#   <NAME>.txt        run info, the sim's output, the nsys stats tables, and a
#                     "Wall time" section at the end (sim, loop and end-to-end)
#   <NAME>_vs_baseline.txt / .csv
#                     per-frame and summary comparison against BASELINE, written by
#                     scripts/frame_times.py (skipped if BASELINE is missing or is this run)
#
# Usage: scripts/nsys_profile.sh [frames]        (default 10 frames)
# Env:   PARTITION    Slurm partition (default v100)
#        TIME_LIMIT   srun time limit (default 0:10:00)
#        MODE         adaptive | coarse | fine (default adaptive)
#        EXTRA_ARGS   extra sa_gimp_water flags, e.g. "--no-graph" for eager mode
#        NAME         output name in timing/ (default sa_gimp_nsys_graph, or
#                     sa_gimp_nsys_eager with --no-graph)
#        BASELINE     run to compare against (default timing/sa_gimp_nsys.txt, the
#                     profile of the original, pre-graph code at commit 0743268)
#        CUDA_MODULE  module to load if nsys is not on PATH (default cuda)
# Rerun under bash if started with `sh script` (dash has no pipefail or arrays).
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
cd "$(dirname "$0")/.."

FRAMES="${1:-10}"
export PARTITION="${PARTITION:-v100}"
export TIME_LIMIT="${TIME_LIMIT:-0:10:00}"
export MODE="${MODE:-adaptive}"
if [[ -z "${NAME:-}" ]]; then
  if [[ " ${EXTRA_ARGS:-} " == *" --no-graph "* ]]; then NAME=sa_gimp_nsys_eager; else NAME=sa_gimp_nsys_graph; fi
fi
export NAME
export BASELINE="${BASELINE:-timing/sa_gimp_nsys.txt}"
export CUDA_MODULE="${CUDA_MODULE:-cuda}"
export EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ ! -x build/sa_gimp_water ]]; then
  echo "build/sa_gimp_water not found; run scripts/build.sh first" >&2
  exit 1
fi

# Not on a compute node yet: rerun this script there.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  exec srun -p "$PARTITION" --gres=gpu:1 --time="$TIME_LIMIT" \
    "$(pwd)/scripts/nsys_profile.sh" "$FRAMES"
fi

if ! command -v nsys >/dev/null 2>&1; then
  if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
      if [[ -f "$init" ]]; then source "$init"; break; fi
    done
  fi
  if type module >/dev/null 2>&1; then module load "$CUDA_MODULE"; fi
fi
if ! command -v nsys >/dev/null 2>&1; then
  echo "nsys not found (tried module load $CUDA_MODULE); set CUDA_MODULE" >&2
  exit 1
fi

mkdir -p timing
REPORT="timing/$NAME"
TXT="timing/$NAME.txt"
# shellcheck disable=SC2206  # EXTRA_ARGS is split on purpose
CMD=(./build/sa_gimp_water -n "$FRAMES" --mode "$MODE" --no-render $EXTRA_ARGS)

dirty=""
git diff --quiet HEAD -- . 2>/dev/null || dirty=" (uncommitted changes)"
{
  echo "# sa_gimp_water Nsight Systems run"
  echo "date:     $(date "+%Y-%m-%d %H:%M:%S %Z")"
  echo "host:     $(hostname)"
  echo "gpu:      $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo unknown)"
  echo "nsys:     $(nsys --version)"
  echo "commit:   $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$dirty"
  echo "command:  ${CMD[*]}"
  echo
} >"$TXT"

# Trace kernels inside CUDA graphs one by one, so cuda_gpu_kern_sum lists them in graph
# mode too; skip device-side event completion tracing, which nsys warns adds overhead.
# Both flags are only passed if this nsys knows them.
NSYS_FLAGS=(--stats=true --trace=cuda,nvtx,osrt --force-overwrite=true)
nsys_help="$(nsys profile --help 2>&1 || true)"
[[ "$nsys_help" == *--cuda-graph-trace* ]] && NSYS_FLAGS+=(--cuda-graph-trace=node)
[[ "$nsys_help" == *--cuda-event-trace* ]] && NSYS_FLAGS+=(--cuda-event-trace=false)
echo "nsys flags: ${NSYS_FLAGS[*]}" >>"$TXT"
echo >>"$TXT"

start=$(date +%s.%N)
nsys profile "${NSYS_FLAGS[@]}" -o "$REPORT" "${CMD[@]}" 2>&1 | tee -a "$TXT"
end=$(date +%s.%N)

{
  echo
  echo "# Wall time"
  echo "# sim: inside sim.advance() only; loop: also download and stats; end-to-end: whole"
  echo "# nsys profile command, including CUDA setup, profiler startup and the stats reports"
  grep -E '^total (sim|loop) wall time' "$TXT" | sed 's/^/  /' || true
  awk -v s="$start" -v e="$end" \
    'BEGIN { printf "  total end-to-end wall time: %.3f s\n", e - s }'
} | tee -a "$TXT"

echo "wrote $REPORT.nsys-rep and $TXT"

if [[ -f "$BASELINE" && "$(realpath "$BASELINE")" != "$(realpath "$TXT")" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    python3 scripts/frame_times.py --baseline "$BASELINE" "$TXT" \
      --csv "timing/${NAME}_vs_baseline.csv" | tee "timing/${NAME}_vs_baseline.txt"
  else
    echo "python3 not found; compare later with scripts/frame_times.py --baseline $BASELINE $TXT"
  fi
fi
