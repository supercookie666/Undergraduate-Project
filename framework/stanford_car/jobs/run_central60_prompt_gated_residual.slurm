#!/usr/bin/env bash
#SBATCH --job-name=fgovd_c60_gate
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
OUT=${ROOT}/results/central_retention60/prompt_gated_residual
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${ROOT}/scripts:${YOLOE_REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_c60_gate_${SLURM_JOB_ID}"
export WANDB_DIR="${TMPDIR}/wandb"
export WANDB_CACHE_DIR="${TMPDIR}/wandb_cache"
export WANDB_CONFIG_DIR="${TMPDIR}/wandb_config"
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=12
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${ROOT}/logs"

python -c 'import pycocotools, lvis, wandb, torch; assert torch.cuda.device_count() == 1; print("PROMPT_GATED_DEPENDENCIES=PASS")'
python "${ROOT}/scripts/run_central_retention_method.py" \
  --method gated \
  --repo-root ${YOLOE_REPO} \
  --data-root ${DATA_ROOT}/stanford_car_model189 \
  --checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --out-root "${OUT}" \
  --epochs 60 --batch 64 --workers 8 --device 0 --eval-period 5 --seed 3407 \
  --wandb-project fgovd_stanford_central_prompt_gated_residual \
  --wandb-run-id "stanford_c60_prompt_gated_residual_${SLURM_JOB_ID}"
