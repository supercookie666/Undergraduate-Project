#!/usr/bin/env bash
#SBATCH --job-name=ovod03_h0
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

test -n "${SLURM_JOB_ID:-}"
CENTRAL_CHECKPOINT_DEFAULT="${EXP_ROOT}/exp02_central_base_s${MASTER_SEED}_${RUN_TAG}/training/central_base/weights/last.pt"
H0_CHECKPOINT="${H0_CHECKPOINT:-${CENTRAL_CHECKPOINT_DEFAULT}}"
H0_SOURCE="${H0_SOURCE:-${RAW_COCO_ROOT}/val2017/000000448263.jpg}"
test -f "${INITIAL_CHECKPOINT}"
test -f "${H0_CHECKPOINT}"
test -f "${H0_SOURCE}"

RUN_ID="exp03_h0_s${MASTER_SEED}_${RUN_TAG}"
RUN_DIR="${EXP_ROOT}/${RUN_ID}"
if [[ -e "${RUN_DIR}" ]]; then
    echo "Refusing to mix with existing run: ${RUN_DIR}" >&2
    exit 1
fi
mkdir -p "${RUN_DIR}"
export TMPDIR="${WORK_ROOT}/tmp/${RUN_ID}_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "fine_tuned_checkpoint=${H0_CHECKPOINT}"
echo "source=${H0_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cd "${YOLOE_REPO}"

# Control: the unfused pre-trained starting checkpoint must pass the same test.
python "${OVOD_HOME}/scripts/h0_promptability_integrity.py" \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${INITIAL_CHECKPOINT}" \
    --source "${H0_SOURCE}" \
    --vocab-a person bicycle dog \
    --vocab-b microscope stethoscope "wind turbine" "soldering iron" harpsichord \
    --device 0 \
    --imgsz "${IMAGE_SIZE}" \
    --conf "${EVAL_CONF}" \
    --iou "${EVAL_IOU}" \
    --max-det "${EVAL_MAX_DET}" \
    --output "${RUN_DIR}/pretrained_h0.json"

# Test: the Base-fine-tuned checkpoint switches 3 -> 5 -> 3 text classes in
# one process, keeping the same head object and learned state tensors.
python "${OVOD_HOME}/scripts/h0_promptability_integrity.py" \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${H0_CHECKPOINT}" \
    --source "${H0_SOURCE}" \
    --vocab-a person bicycle dog \
    --vocab-b microscope stethoscope "wind turbine" "soldering iron" harpsichord \
    --device 0 \
    --imgsz "${IMAGE_SIZE}" \
    --conf "${EVAL_CONF}" \
    --iou "${EVAL_IOU}" \
    --max-det "${EVAL_MAX_DET}" \
    --output "${RUN_DIR}/fine_tuned_h0.json"

echo "EXP03_H0_COMPLETE"
echo "report=${RUN_DIR}/fine_tuned_h0.json"
