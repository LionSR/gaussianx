#!/bin/bash
#SBATCH --job-name=flowngs-qsk-2204
#SBATCH --output=benchmarks/qsk/qsk_%j.out
#SBATCH --error=benchmarks/qsk/qsk_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# MPCDF / TQO GPU production run for Schindler et al. (2204.02923) QSK reproduction
# Scales to full N = 200 and n_samples = 1000 disorder realizations on a single GPU.
#
# Usage from repository root:
#   sbatch benchmarks/qsk/submit_tqo.slurm

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Load site CUDA / Python modules if available on MPCDF TQO
if command -v module >/dev/null 2>&1; then
    module purge
    module load cuda/12.4 2>/dev/null || true
fi

VENV_PY="${VENV_PY:-.venv/bin/python}"
if [[ ! -x "${VENV_PY}" ]]; then
    VENV_PY="$(command -v python3)"
fi

export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-18}"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | JAX_PLATFORMS=${JAX_PLATFORMS}"
"${VENV_PY}" -c "import jax; print('JAX', jax.__version__, 'devices:', jax.devices())"

# 1. Validate spin-1 Monte Carlo purity estimator against exact partial trace
"${VENV_PY}" -B benchmarks/qsk/entanglement_mc.py

# 2. Run full-scale QSK reproduction (N up to 200, 1000 disorder realizations)
"${VENV_PY}" -B benchmarks/qsk/reproduce_qsk.py \
    --samples 1000 \
    --ed-samples 200 \
    --sizes 20 50 100 150 200 \
    --entropy-sizes 30 50 100 150 200 \
    --mc-samples 32768 \
    --outdir benchmarks/qsk
