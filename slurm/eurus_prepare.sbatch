#!/bin/bash
#SBATCH --job-name=verl-eurus-prepare
#SBATCH --account=torch_pr_147_syang
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail

export HF_HOME=${HF_HOME:-/scratch/$USER/_cache/hf}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export HF_HUB_OFFLINE=1
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
PYTHON=${VERL_ENV:-/scratch/$USER/miniconda3/envs/verl}/bin/python
WORK=${EURUS_WORK_DIR:-/scratch/$USER/verl_eurus_code}

cd "${VERL_ROOT:-$SLURM_SUBMIT_DIR}"
exec "$PYTHON" -u examples/data_preprocess/eurus_code.py --output-dir "${EURUS_DATA_DIR:-$WORK/data}" "$@"
