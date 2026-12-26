#!/bin/bash -l
#SBATCH --job-name=qsk
#SBATCH --array=0-99
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6000
#SBATCH --time=24:00:00
#SBATCH --output=%x_%A_%a.out

# Calculations behind the stored tables, one part per task. Submit from the repository root.
# After the last task, write the tables and figures with
#   python benchmarks/qsk/reproduce_qsk.py --cluster --stage collect

export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
.venv/bin/python benchmarks/qsk/reproduce_qsk.py --cluster --shard "$SLURM_ARRAY_TASK_ID" "$SLURM_ARRAY_TASK_COUNT"
