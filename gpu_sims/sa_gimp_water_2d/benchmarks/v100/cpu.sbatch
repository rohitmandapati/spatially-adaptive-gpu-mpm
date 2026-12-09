#!/bin/bash
#SBATCH --job-name=mpm-cpu
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --nodelist=gpu2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=cpu-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
srun --cpu-bind=cores python3 cpu.py
