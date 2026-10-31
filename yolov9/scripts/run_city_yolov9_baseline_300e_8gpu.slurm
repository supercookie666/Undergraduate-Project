#!/bin/bash
#SBATCH --job-name=city_yolov9_300e
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
CONDA_SH="${CONDA_SH:-${CONDA_ROOT}/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-yolov9}"

export RUN_TAG="${RUN_TAG:-city_yolov9c_300e_b256_8gpu}"
export EPOCHS="${EPOCHS:-300}"
export BATCH="${BATCH:-256}"
export WORKERS="${WORKERS:-8}"
export IMG_SIZE="${IMG_SIZE:-640}"
export DEVICE="${DEVICE:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export PRETRAIN="${PRETRAIN:-${REPO_ROOT}/yolov9-c.pt}"
export DATA="${DATA:-data/city_source_trainval.yaml}"
export PROJECT="${PROJECT:-runs/city_yolov9_baseline}"
export NAME="${NAME:-${RUN_TAG}}"
export WANDB_MODE="${WANDB_MODE:-online}"

cd "$REPO_ROOT"
mkdir -p "$PROJECT"

source "$CONDA_SH"
conda activate "$CONDA_ENV"

echo "[Slurm] job=${SLURM_JOB_ID:-manual} host=$(hostname) partition=8gpus nodes=1 gpus=8 cpus=${SLURM_CPUS_PER_TASK:-96}"
echo "[Conda] env=${CONDA_ENV} python=$(command -v python)"
python - <<'PY'
import sys
print('[Python]', sys.version.replace('\n', ' '))
try:
    import numpy, cv2, torch, tensorboard
    print('[NumPy]', numpy.__version__)
    print('[OpenCV]', cv2.__version__)
    print('[Torch]', torch.__version__, 'cuda_available=', torch.cuda.is_available(), 'cuda_count=', torch.cuda.device_count())
    print('[TensorBoard] ok')
except Exception as e:
    print('[Env check failed]', repr(e))
    raise
PY

echo "[Slurm] City baseline pretrain=${PRETRAIN}"
echo "[Slurm] run_tag=${RUN_TAG} batch=${BATCH} epochs=${EPOCHS} nproc_per_node=${NPROC_PER_NODE}"

srun -N 1 --ntasks=1 --gpus-per-task=8 --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" \
  --kill-on-bad-exit=1 \
  bash scripts/run_city_yolov9_baseline_train.sh
