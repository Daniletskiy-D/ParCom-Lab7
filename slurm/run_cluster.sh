#!/usr/bin/env bash
#SBATCH --job-name=parcom-lab7
#SBATCH --output=results/slurm_%j.out
#SBATCH --error=results/slurm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$SLURM_SUBMIT_DIR"

cd "$SLURM_SUBMIT_DIR"
mkdir -p results images

for P in 1 2 4 8; do
    srun --mpi=pmix -n "$P" python -m src.benchmark_lab7 --config configs/lab7.json --mode verify
    srun --mpi=pmix -n "$P" python -m src.benchmark_lab7 --config configs/lab7.json --mode benchmark
done

python scripts/plot_lab7.py
