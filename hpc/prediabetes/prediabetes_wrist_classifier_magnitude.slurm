#!/usr/bin/env bash
#SBATCH --job-name=prediabetes_wrist_classifier_magnitude
#SBATCH --nodes=1
#SBATCH --ntasks=9
#SBATCH --gpus-per-node=1
#SBATCH --partition=gpu_p100
#SBATCH --clusters=genius
#SBATCH --time=05:25:30

set -euo pipefail

# Submit from the repository root with the Python environment activated.
root="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd -- "${VSC_DATA:?Set VSC_DATA to a private working directory}"
exec python "$root/prediabetes/wrist/prediabetes_wrist_classifier_magnitude.py"
