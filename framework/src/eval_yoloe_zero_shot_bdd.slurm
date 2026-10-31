#!/usr/bin/env bash
#SBATCH --job-name=yoloe_zs_bdd8
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

WROOT="${YOLOE_FRAMEWORK_ROOT}"
YOLOE_DIR="${YOLOE_REPO}"
CHECKPOINT="${CHECKPOINT:-${YOLOE_DIR}/yoloe-v8l-seg-det.pt}"
DATA="${DATA:-${WROOT}/conf/bdd100k_8class_zero_shot.yaml}"
PROJECT="${PROJECT:-${WROOT}/experiments/yoloe_zero_shot_bdd8}"
RUN_TAG="${RUN_TAG:-yoloe_v8l_text_zs_bdd8_job${SLURM_JOB_ID}}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-8}"
CONF="${CONF:-0.001}"
IOU="${IOU:-0.7}"
MAX_DET="${MAX_DET:-300}"

mkdir -p "${WROOT}/logs" "${PROJECT}"

export TMPDIR="${WORK_ROOT}/tmp/yoloe_zs_bdd8_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

cd "${YOLOE_DIR}"
export PYTHONPATH="${YOLOE_DIR}:${WROOT}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export TOKENIZERS_PARALLELISM=false

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "python=$(command -v python)"
echo "checkpoint=${CHECKPOINT}"
echo "data=${DATA}"
echo "project=${PROJECT}"
echo "run_tag=${RUN_TAG}"
echo "tmpdir=${TMPDIR}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

test -f "${CHECKPOINT}"
test -f "${DATA}"
test -f "${WROOT}/src/eval_yoloe_zero_shot_bdd.py"

srun --unbuffered python "${WROOT}/src/eval_yoloe_zero_shot_bdd.py" \
  --checkpoint "${CHECKPOINT}" \
  --data "${DATA}" \
  --split val \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --workers "${WORKERS}" \
  --device 0 \
  --conf "${CONF}" \
  --iou "${IOU}" \
  --max-det "${MAX_DET}" \
  --project "${PROJECT}" \
  --name "${RUN_TAG}"
