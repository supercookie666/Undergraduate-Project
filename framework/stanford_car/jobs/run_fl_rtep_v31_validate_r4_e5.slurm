#!/usr/bin/env bash
#SBATCH --job-name=fgovd_rtepv31_check
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

ROOT=${YOLOE_FRAMEWORK_ROOT}/stanford_car
DATA=${DATA_ROOT}/stanford_car_model189
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${ROOT}/scripts:${YOLOE_REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_rtepv31_check_${SLURM_JOB_ID}"
export WANDB_DIR="${TMPDIR}/wandb"
export WANDB_CACHE_DIR="${TMPDIR}/wandb_cache"
export WANDB_CONFIG_DIR="${TMPDIR}/wandb_config"
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=12
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${ROOT}/logs"
trap 'rm -rf -- "${TMPDIR}"' EXIT

python -c 'import pycocotools, lvis, wandb, torch; assert torch.cuda.device_count() == 4; print("FED_RTEP_V31_DEPENDENCIES=PASS")'
cd ${YOLOE_REPO}
python "${ROOT}/scripts/run_fl_rtep_v2_iid.py" \
  --repo-root ${YOLOE_REPO} \
  --data-root "${DATA}" \
  --checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --out-root "${ROOT}/results/fl_rtep_v31/validation_r004_e05_v1" \
  --method-label Fed-RTEP-v3.1 \
  --rounds 4 --local-epochs 5 --validation --branch-protected --adaptive-consensus \
  --batch 16 --nbs 16 --workers 6 --imgsz 640 \
  --lr0 0.0001 --lrf 0.01 --warmup-epochs 1.0 \
  --probe-candidates 1024 --probe-count 64 --probe-seed 20260915 \
  --semantic-batch 2 --max-points-per-region 512 \
  --background-weight 1.0 --foreground-weight 0.25 \
  --budget-rms 0.20 --trigger-ratio 0.8 --gradient-cap-ratio 0.25 \
  --pullback-cap-ratio 0.35 --proximal-cap-ratio 0.10 \
  --consensus-floor 0.50 --consensus-power 2.0 \
  --cars-upper-ap50 0.902569 \
  --wandb-project fgovd_stanford_fl_rtep_v31 \
  --wandb-run-id stanford_model189_fl_rtep_v31_validate_r004_e05_v1 \
  --wandb-run-name FL_FedRTEPv31_VALIDATE_R004_E05
