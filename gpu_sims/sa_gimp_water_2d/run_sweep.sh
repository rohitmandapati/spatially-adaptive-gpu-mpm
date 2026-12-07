#!/bin/bash
# Sort on/off sweep over base resolution (particle count scales ~ (res/64)^2).
# Run on one GPU:  srun -p v100 --gres=gpu:1 --time=0:15:00 ./run_sweep.sh OUT.csv
# Each run is 60 frames, long enough to include the particle peak near frame 55.
OUT=${1:-scaling.csv}
BIN=$(dirname "$0")/build/sa_gimp_water
TMP=$(mktemp -d "$(dirname "$OUT")/sweep.XXXX")
echo "base_res,sort,rep,peak_particles,steps,total_gpu_ms" > "$OUT"
run() {  # res sort rep
  local flag=""; [ "$2" = off ] && flag="--no-sort"
  timeout 150 "$BIN" -n 60 --no-render --base-res "$1" $flag --csv "$TMP/r.csv" > /dev/null || { echo "res $1 sort $2 rep $3 failed/timed out" >&2; return; }
  python3 - "$TMP/r.csv" "$1" "$2" "$3" >> "$OUT" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print(f"{sys.argv[2]},{sys.argv[3]},{sys.argv[4]},{max(int(r['particles']) for r in rows)},"
      f"{rows[-1]['steps']},{sum(float(r['gpu_ms']) for r in rows):.1f}")
PY
}
for res in 64 128; do for rep in 1 2; do run $res off $rep; run $res on $rep; done; done
run 192 off 1; run 192 on 1
run 256 off 1; run 256 on 1
rm -rf "$TMP"
