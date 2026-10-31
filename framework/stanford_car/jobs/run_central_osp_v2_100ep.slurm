#!/usr/bin/env bash
#SBATCH --job-name=fgovd_c100_ospv2
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

ROOT=${YOLOE_FRAMEWORK_ROOT}/stanford_car
OUT=${ROOT}/results/central_osp_v2_100ep
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${ROOT}/scripts:${YOLOE_REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_c100_ospv2_${SLURM_JOB_ID}"
export WANDB_DIR="${TMPDIR}/wandb"
export WANDB_CACHE_DIR="${TMPDIR}/wandb_cache"
export WANDB_CONFIG_DIR="${TMPDIR}/wandb_config"
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=12
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${ROOT}/logs"

cleanup() {
  rm -rf -- "${TMPDIR}"
}
trap cleanup EXIT

srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=12 --mem=64G \
  python -c 'import pycocotools, lvis, wandb, torch; assert torch.cuda.device_count() == 1; assert torch.cuda.is_available(); torch.zeros(1, device="cuda:0"); print("CENTRAL_OSP_V2_CUDA=PASS", torch.cuda.get_device_name(0))'
srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=12 --mem=64G \
  python "${ROOT}/scripts/run_central_osp_100ep.py" \
  --repo-root ${YOLOE_REPO} \
  --data-root ${DATA_ROOT}/stanford_car_model189 \
  --checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --out-root "${OUT}" \
  --epochs 100 --batch 16 --nbs 64 --workers 8 --device 0 \
  --lr0 0.0001 --lrf 0.01 --semantic-batch 2 \
  --max-points-per-level 1024 --balance-ratio 0.5 \
  --balance-mode ema_ratio --balance-ema 0.95 \
  --lambda-min 0.01 --lambda-max 50000 --ratio-ceiling 1.0 --seed 3407 \
  --wandb-project fgovd_stanford_central_osp_v2_100epoch \
  --wandb-run-id "central_osp_v2_model189_100ep_${SLURM_JOB_ID}"
