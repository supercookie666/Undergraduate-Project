#!/bin/bash
#SBATCH --job-name=city_yolov9_scratch_10e
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
CONDA_SH="${CONDA_SH:-${CONDA_ROOT}/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-yolov9}"

export RUN_TAG="${RUN_TAG:-city_yolov9c_scratch_10e_b32_1gpu}"
export EPOCHS="${EPOCHS:-2}"
export BATCH="${BATCH:-32}"
export WORKERS="${WORKERS:-8}"
export IMG_SIZE="${IMG_SIZE:-640}"
export DEVICE="${DEVICE:-0}"
export DATA="${DATA:-data/city_source_trainval.yaml}"
export PROJECT="${PROJECT:-runs/city_yolov9_scratch_baseline}"
export NAME="${NAME:-${RUN_TAG}}"
export WANDB_MODE="${WANDB_MODE:-online}"

cd "$REPO_ROOT"
mkdir -p "$PROJECT"

source "$CONDA_SH"
conda activate "$CONDA_ENV"

echo "[Slurm] job=${SLURM_JOB_ID:-manual} host=$(hostname) partition=8gpus nodes=1 gpus=1 cpus=${SLURM_CPUS_PER_TASK:-12}"
echo "[Conda] env=${CONDA_ENV} python=$(command -v python)"
python - <<'PY'
import sys
print('[Python]', sys.version.replace('\n', ' '))
try:
    import torch
    print('[Torch]', torch.__version__, 'cuda_available=', torch.cuda.is_available(), 'cuda_count=', torch.cuda.device_count())
except Exception as e:
    print('[Torch check failed]', repr(e))
PY

echo "[Slurm] scratch/no-pretrain run_tag=${RUN_TAG} batch=${BATCH} epochs=${EPOCHS}"

srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-12}" \
  --kill-on-bad-exit=1 \
  bash scripts/run_city_yolov9_scratch_train.sh
