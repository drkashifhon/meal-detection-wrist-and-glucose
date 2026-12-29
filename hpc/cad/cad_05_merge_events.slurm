#!/usr/bin/env bash
#SBATCH --job-name=cad_05_merge_events
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-node=1
#SBATCH --partition=gpu_v100
#SBATCH --clusters=genius
#SBATCH --time=05:25:30

set -euo pipefail

# Submit from the repository root with the Python environment activated.
root="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd -- "${VSC_DATA:?Set VSC_DATA to a private working directory}"
exec python "$root/cad/preprocessing/cad_05_merge_events.py"
