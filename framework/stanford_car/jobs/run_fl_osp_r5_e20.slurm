#!/usr/bin/env bash
#SBATCH --job-name=fgovd_osp5x20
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
export TMPDIR="/tmp/stanford_osp5x20_${SLURM_JOB_ID}"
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

python -c 'import pycocotools, lvis, wandb, torch; assert torch.cuda.device_count() == 4; print("FED_OSP_DEPENDENCIES=PASS")'

cd ${YOLOE_REPO}
python "${ROOT}/scripts/run_fl_osp_iid.py" \
  --repo-root ${YOLOE_REPO} \
  --data-root "${DATA}" \
  --checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --out-root "${ROOT}/results/fl_osp/iid_r005_e20" \
  --rounds 5 --local-epochs 20 \
  --batch 16 --nbs 16 --workers 6 --imgsz 640 \
  --lr0 0.0001 --lrf 0.01 --warmup-epochs 1.0 \
  --semantic-batch 2 --max-points-per-level 1024 \
  --balance-ratio 0.5 --lambda-min 0.01 --lambda-max 100.0 \
  --cars-upper-ap50 0.75669 \
  --wandb-project fgovd_stanford_fl_osp \
  --wandb-run-id stanford_model189_fl_osp_r005_e20_v1 \
  --wandb-run-name FL_FedOSP_IID_R005_E20 \
  --resume
