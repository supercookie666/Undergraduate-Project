#!/usr/bin/env bash
#SBATCH --job-name=ovod01_zs
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH --time=0-08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

test -n "${SLURM_JOB_ID:-}"
test -f "${INITIAL_CHECKPOINT}"
test -f "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json"
test -f "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json"
test -f "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json"
test -d "${RAW_COCO_ROOT}/val2017"

RUN_ID="exp01_zeroshot_s${MASTER_SEED}_${RUN_TAG}"
RUN_DIR="${EXP_ROOT}/${RUN_ID}"
if [[ -e "${RUN_DIR}" ]]; then
    echo "Refusing to mix with existing run: ${RUN_DIR}" >&2
    exit 1
fi
mkdir -p "${RUN_DIR}"
export TMPDIR="${WORK_ROOT}/tmp/${RUN_ID}_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"

WANDB_FLAGS=(
    --wandb-project "${WANDB_PROJECT}"
    --wandb-group "ovod_feasibility_s${MASTER_SEED}_${RUN_TAG}"
    --wandb-run-name "${RUN_ID}"
    --wandb-mode "${WANDB_MODE}"
)
if [[ -n "${WANDB_ENTITY}" ]]; then WANDB_FLAGS+=(--wandb-entity "${WANDB_ENTITY}"); fi
if [[ "${WANDB_REQUIRED}" == "1" ]]; then WANDB_FLAGS+=(--wandb-required); else WANDB_FLAGS+=(--no-wandb-required); fi

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "run=${RUN_DIR}"
echo "checkpoint=${INITIAL_CHECKPOINT}"
echo "yoloe_git=$(git -C "${YOLOE_REPO}" rev-parse HEAD)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cd "${YOLOE_REPO}"
python "${OVOD_HOME}/scripts/prompt_guard.py" \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${INITIAL_CHECKPOINT}" \
    --output "${RUN_DIR}/prompt_guard.json"

python "${OVOD_HOME}/scripts/evaluate_ovcoco_distributed.py" \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${INITIAL_CHECKPOINT}" \
    --all-ann "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json" \
    --base-ann "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json" \
    --novel-ann "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json" \
    --images-dir "${RAW_COCO_ROOT}/val2017" \
    --output-dir "${RUN_DIR}/evaluation" \
    --report-output "${RUN_DIR}/summary.json" \
    --batch "${EVAL_BATCH}" \
    --imgsz "${IMAGE_SIZE}" \
    --conf "${EVAL_CONF}" \
    --iou "${EVAL_IOU}" \
    --max-det "${EVAL_MAX_DET}" \
    --workers "${WORKERS_PER_GPU}" \
    --cleanup-shards \
    "${WANDB_FLAGS[@]}"

echo "EXP01_ZERO_SHOT_COMPLETE"
echo "summary=${RUN_DIR}/summary.json"
