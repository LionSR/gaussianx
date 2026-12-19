#!/bin/bash -l
#SBATCH --job-name=gaussianx-qsk-2204
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40000
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

# Generic Slurm GPU template for Schindler et al. (2204.02923) QSK reproduction.
# Scales to full N = 200 and n_samples = 1000 disorder realizations on a single GPU/APU.
# Adjust --partition, --gres, and optional environment modules for your cluster.

set -euo pipefail

SRC="${SRC:-$(pwd)}"
VENV="${VENV:-${SRC}/.venv}"
OUTDIR="${OUTDIR:-${SRC}/benchmarks/qsk}"

# Optional: load site-specific Python / CUDA / ROCm modules if required by your cluster.
# module purge
# module load python cuda

export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "${OUTDIR}"
cd "${SRC}"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | JAX_PLATFORMS=${JAX_PLATFORMS}"
"${VENV}/bin/python" -c "import jax; print('JAX', jax.__version__, 'devices:', jax.devices())"

# 1. Validate spin-1 Monte Carlo purity estimator against exact partial trace
"${VENV}/bin/python" -B benchmarks/qsk/entanglement_mc.py

# 2. Run full-scale QSK reproduction (N up to 200, 1000 disorder realizations)
"${VENV}/bin/python" -B benchmarks/qsk/reproduce_qsk.py \
    --samples "${QSK_SAMPLES:-500}" \
    --exact-samples "${QSK_ED_SAMPLES:-200}" \
    --thermal-samples "${QSK_THERMAL_SAMPLES:-48}" \
    --sizes 20 50 100 200 \
    --entropy-sizes 30 50 100 200 \
    --wgs-sizes 50 100 150 200 \
    --mc-samples 16384 \
    --outdir "${OUTDIR}"
