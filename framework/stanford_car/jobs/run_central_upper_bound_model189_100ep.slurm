#!/usr/bin/env bash
#SBATCH --job-name=fgovd_sc_c100
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

ROOT=${YOLOE_FRAMEWORK_ROOT}/stanford_car
OUT=${ROOT}/results/central_upper_bound_100ep
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${ROOT}/scripts:${YOLOE_REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_car_central100_${SLURM_JOB_ID}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${TMPDIR}" "${ROOT}/logs"

# Prevent interrupted runs from leaving up to ~10 GB of per-epoch temporary weights.
cleanup_epoch_weights() {
  find "${OUT}/train/model189_100ep/weights" -maxdepth 1 -type f -name 'epoch*.pt' -delete 2>/dev/null || true
}
trap cleanup_epoch_weights EXIT

python -c 'import pycocotools, lvis, wandb; print("CENTRAL100_DEPENDENCIES=PASS")'
python "${ROOT}/scripts/run_central_upper_bound_model189.py" \
  --repo-root ${YOLOE_REPO} \
  --data-root ${DATA_ROOT}/stanford_car_model189 \
  --checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --out-root "${OUT}" \
  --epochs 100 --batch 64 --workers 8 --device 0,1,2,3 \
  --wandb-project fgovd_stanford_central_upper_bound \
  --wandb-run-id stanford_model189_prompt_preserving_100ep
