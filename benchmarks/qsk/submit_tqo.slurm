#!/bin/bash -l
#SBATCH --job-name=vargaussx-qsk-2204
#SBATCH --partition=s.gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40000
#SBATCH --time=08:00:00
#SBATCH --output=logs-unif/%x_%j.out

# MPCDF TQO V100 GPU production run for Schindler et al. (2204.02923) QSK reproduction
# Scales to full N = 200 and n_samples = 1000 disorder realizations on a V100 GPU.

set -euo pipefail

ROOT="${ROOT:-/ptmp/mpq/${USER}/vargaussx}"
SRC="${SRC:-${ROOT}/src-unification}"
VENV="${VENV:-${ROOT}/venv-unif-gpu}"
OUTDIR="${OUTDIR:-${ROOT}/results-unif/qsk}"

source /etc/profile.d/modules.sh
module purge
module load python-waterboa/2026.07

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
    --ed-samples "${QSK_ED_SAMPLES:-200}" \
    --thermal-samples "${QSK_THERMAL_SAMPLES:-48}" \
    --sizes 20 50 100 200 \
    --entropy-sizes 30 50 100 200 \
    --wgs-sizes 50 100 150 200 \
    --mc-samples 16384 \
    --outdir "${OUTDIR}"
