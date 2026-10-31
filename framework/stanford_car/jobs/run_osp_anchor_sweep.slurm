#!/usr/bin/env bash
#SBATCH --job-name=fgovd_osp_anchor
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
REPO=${YOLOE_REPO}
DATA=${DATA_ROOT}/stanford_car_model189
RESULT=${ROOT}/results/fl_osp/iid_r005_e20
OUT=${ROOT}/results/fl_osp_anchor_sweep/r2
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${REPO}/third_party/lvis-api:${ROOT}/scripts:${REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_osp_anchor_${SLURM_JOB_ID}"
export WANDB_DIR="${TMPDIR}/wandb"
export WANDB_CACHE_DIR="${TMPDIR}/wandb_cache"
export WANDB_CONFIG_DIR="${TMPDIR}/wandb_config"
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=12
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${OUT}" "${ROOT}/logs"

cleanup() {
  rm -rf -- "${TMPDIR}"
}
trap cleanup EXIT

python -c 'import pycocotools, lvis, wandb, torch; assert torch.cuda.device_count() == 1; print("OSP_ANCHOR_DEPENDENCIES=PASS")'
test -s "${REPO}/yoloe-v8l-seg-det.pt"
test -s "${RESULT}/fed_osp_best_harmonic.pt"
test -s "${RESULT}/fl_metrics.jsonl"
test -s "${ROOT}/results/central/central_summary.json"

cd "${REPO}"
python "${ROOT}/scripts/sweep_osp_anchor.py" \
  --repo-root "${REPO}" \
  --original "${REPO}/yoloe-v8l-seg-det.pt" \
  --adapted "${RESULT}/fed_osp_best_harmonic.pt" \
  --osp-history "${RESULT}/fl_metrics.jsonl" \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --data-root "${DATA}" \
  --out-root "${OUT}" \
  --alphas 0.85 0.90 0.95 \
  --cars-upper-ap50 0.75669 \
  --device 0 --imgsz 640 \
  --wandb-project fgovd_stanford_fl_osp_anchor_sweep \
  --wandb-run-id stanford_model189_osp_r2_anchor_sweep_v1 \
  --wandb-run-name OSP_R2_Anchor_Sweep

echo "OSP_ANCHOR_SWEEP_COMPLETE ${OUT}"
