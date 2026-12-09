import argparse
import csv
from pathlib import Path
import random
import statistics
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--control', type=Path, required=True)
parser.add_argument('--candidate', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--trials', type=int, default=5)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
rng = random.Random(9009)
results = {}
for trial in range(1, args.trials + 1):
    order = [(name, mode) for name in ['control', 'candidate'] for mode in ['substep', 'frame']]
    rng.shuffle(order)
    for name, mode in order:
        tag = f'{name}-{mode}-{trial}'
        csv_path = args.out / (tag + '.csv')
        command = [str(getattr(args, name).resolve()), '--mode', 'adaptive', '--base-res', '64',
                   '-n', '40', '--no-render', '--csv', str(csv_path),
                   '--frame-graph' if mode == 'frame' else '--no-frame-graph']
        with (args.out / (tag + '.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
        rows = list(csv.DictReader(csv_path.open()))
        if len(rows) != 40 or int(rows[-1]['steps']) != 7227 or int(rows[-1]['particles']) != 25298:
            raise RuntimeError(f'{tag}: unexpected simulation endpoint')
        mean = statistics.mean(float(row['gpu_ms']) for row in rows[5:])
        results.setdefault((name, mode), []).append(mean)
        print(f'{tag}: {mean:.3f} ms/frame', flush=True)
for (name, mode), values in results.items():
    print(f'{name} {mode}: median {statistics.median(values):.3f} ms/frame; trials {values}')
