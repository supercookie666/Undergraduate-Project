#!/usr/bin/env bash
#SBATCH --job-name=fgovd_lr1e5_e1fix
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

ROOT=${YOLOE_FRAMEWORK_ROOT}/stanford_car
OUT=${ROOT}/results/central_ablation/low_lr_1e5
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${ROOT}/scripts:${YOLOE_REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_lr1e5_e1fix_${SLURM_JOB_ID}"
export WANDB_DIR="${TMPDIR}/wandb"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${ROOT}/logs"

python -c 'import pycocotools, lvis, wandb; print("CENTRAL_E1_RECOVERY_DEPENDENCIES=PASS")'
python "${ROOT}/scripts/run_central_forgetting_ablation.py" \
  --postprocess-only \
  --condition low_lr_1e5 \
  --repo-root ${YOLOE_REPO} \
  --data-root ${DATA_ROOT}/stanford_car_model189 \
  --checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --out-root "${OUT}" \
  --epochs 90 --batch 64 --workers 8 --device 0 --eval-period 5 \
  --wandb-project fgovd_stanford_central_forgetting_ablation \
  --wandb-run-id stanford_central90_low_lr_1e5
