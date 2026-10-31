#!/usr/bin/env bash
#SBATCH --job-name=fgovd_fl5x20
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

ROOT=${YOLOE_FRAMEWORK_ROOT}/stanford_car
DATA=${DATA_ROOT}/stanford_car_model189
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${ROOT}/scripts:${YOLOE_REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_fl5x20_${SLURM_JOB_ID}"
export WANDB_DIR="${TMPDIR}/wandb"
export WANDB_CACHE_DIR="${TMPDIR}/wandb_cache"
export WANDB_CONFIG_DIR="${TMPDIR}/wandb_config"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${ROOT}/logs"

python -c 'import pycocotools, lvis; print("FL_BASELINE100_DEPENDENCIES=PASS")'
for client in 0 1 2 3; do
  test -s "${DATA}/config/model189_client_${client}_isolated.yaml"
  test -s "${DATA}/manifests/client_${client}_train.txt"
done

python "${ROOT}/scripts/run_fl_model189_iid.py" \
  --repo-root ${YOLOE_REPO} \
  --data-root "${DATA}" \
  --checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --out-root "${ROOT}/results/fl_baseline100/iid_r005_e20" \
  --rounds 5 --local-epochs 20 \
  --batch 16 --nbs 16 --workers 6 \
  --lr0 0.0001 --lrf 0.01 \
  --warmup-epochs 1.0 --warmup-first-round-only --match-central-schedule \
  --wandb-project fgovd_stanford_fl_baseline100 \
  --wandb-run-id stanford_model189_fl_iid_r005_e20 \
  --wandb-run-name FL_Baseline100_IID_R005_E20 \
  --resume
