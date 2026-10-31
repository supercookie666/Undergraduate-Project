#!/usr/bin/env bash
#SBATCH --job-name=fgovd_fedpar
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

ROOT=${YOLOE_FRAMEWORK_ROOT}/stanford_car
DATA=${DATA_ROOT}/stanford_car_model189
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${ROOT}/scripts:${YOLOE_REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_fedpar_${SLURM_JOB_ID}"
export WANDB_DIR="${TMPDIR}/wandb"
export WANDB_CACHE_DIR="${TMPDIR}/wandb_cache"
export WANDB_CONFIG_DIR="${TMPDIR}/wandb_config"
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${ROOT}/logs"

python -c 'import pycocotools, lvis, wandb, torch, yaml; assert torch.cuda.device_count() == 1; print("FEDPAR_DEPENDENCIES=PASS")'

python "${ROOT}/scripts/run_fedpar_from_existing_fl.py" \
  --repo-root ${YOLOE_REPO} \
  --data-root "${DATA}" \
  --base-checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --specialist-checkpoint "${ROOT}/results/fl_baseline100/iid_r005_e20/model189_fl_iid_final.pt" \
  --baseline-history "${ROOT}/results/fl_baseline100/iid_r005_e20/fl_metrics.jsonl" \
  --baseline-summary "${ROOT}/results/central/central_summary.json" \
  --out-root "${ROOT}/results/fl_fedpar/iid_r005_e20" \
  --device 0 \
  --wandb-project fgovd_stanford_fl_fedpar \
  --wandb-run-id stanford_model189_fl_fedpar_full_delta_r005_e20 \
  --wandb-run-name FL_FedPAR_FullDelta_IID_R005_E20

