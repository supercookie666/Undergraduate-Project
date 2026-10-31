#!/usr/bin/env bash
#SBATCH --job-name=ovod02_central
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

test -n "${SLURM_JOB_ID:-}"
test -f "${INITIAL_CHECKPOINT}"
test -f "${OVCOCO_ROOT}/central/ovcoco_base.yaml"
test -f "${OVCOCO_ROOT}/partitions/seed_${MASTER_SEED}/index.json"

RUN_ID="exp02_central_base_s${MASTER_SEED}_${RUN_TAG}"
RUN_DIR="${EXP_ROOT}/${RUN_ID}"
TRAIN_PROJECT="${RUN_DIR}/training"
TRAIN_NAME="central_base"
FINAL_CHECKPOINT="${TRAIN_PROJECT}/${TRAIN_NAME}/weights/last.pt"
if [[ -e "${RUN_DIR}" ]]; then
    echo "Refusing to mix with existing run: ${RUN_DIR}" >&2
    exit 1
fi
mkdir -p "${RUN_DIR}"
export TMPDIR="${WORK_ROOT}/tmp/${RUN_ID}_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"

WANDB_GROUP="ovod_feasibility_s${MASTER_SEED}_${RUN_TAG}"
TRAIN_WANDB=(
    --wandb-project "${WANDB_PROJECT}"
    --wandb-group "${WANDB_GROUP}"
    --wandb-job-type central-finetune
    --wandb-run-id "${RUN_ID}_train"
    --wandb-mode "${WANDB_MODE}"
)
EVAL_WANDB=(
    --wandb-project "${WANDB_PROJECT}"
    --wandb-group "${WANDB_GROUP}"
    --wandb-run-name "${RUN_ID}_evaluation"
    --wandb-run-id "${RUN_ID}_eval"
    --wandb-mode "${WANDB_MODE}"
)
if [[ -n "${WANDB_ENTITY}" ]]; then
    TRAIN_WANDB+=(--wandb-entity "${WANDB_ENTITY}")
    EVAL_WANDB+=(--wandb-entity "${WANDB_ENTITY}")
fi
if [[ "${WANDB_REQUIRED}" == "1" ]]; then
    TRAIN_WANDB+=(--wandb-required)
    EVAL_WANDB+=(--wandb-required)
else
    TRAIN_WANDB+=(--no-wandb-required)
    EVAL_WANDB+=(--no-wandb-required)
fi

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "run=${RUN_DIR}"
echo "epochs=${CENTRAL_EPOCHS} global_batch=${CENTRAL_BATCH}"
echo "yoloe_git=$(git -C "${YOLOE_REPO}" rev-parse HEAD)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python - "${OVCOCO_ROOT}/partitions/seed_${MASTER_SEED}/index.json" <<'PY'
import json
import sys

path = sys.argv[1]
payload = json.loads(open(path, encoding="utf-8").read())
if payload.get("pass") is not True:
    raise SystemExit(f"partition audit pass=false: {path}")
print("partition_audit=PASS")
PY

cd "${YOLOE_REPO}"
python "${OVOD_HOME}/scripts/train_prompt_preserving.py" \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${INITIAL_CHECKPOINT}" \
    --data "${OVCOCO_ROOT}/central/ovcoco_base.yaml" \
    --mode central \
    --project "${TRAIN_PROJECT}" \
    --name "${TRAIN_NAME}" \
    --epochs "${CENTRAL_EPOCHS}" \
    --batch "${CENTRAL_BATCH}" \
    --imgsz "${IMAGE_SIZE}" \
    --device 0,1,2,3 \
    --workers "${WORKERS_PER_GPU}" \
    --optimizer AdamW \
    --lr0 "${LR0}" \
    --lrf "${LRF}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --warmup-epochs "${WARMUP_EPOCHS}" \
    --patience 0 \
    --close-mosaic "${CLOSE_MOSAIC}" \
    --save-period 3 \
    --val-interval 1 \
    --seed "${MASTER_SEED}" \
    --deterministic \
    --amp \
    --val \
    --plots \
    --no-exist-ok \
    --embedding-cache-policy check \
    "${TRAIN_WANDB[@]}"

test -f "${FINAL_CHECKPOINT}"
python "${OVOD_HOME}/scripts/prompt_guard.py" \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${FINAL_CHECKPOINT}" \
    --output "${RUN_DIR}/prompt_guard.json"

python "${OVOD_HOME}/scripts/evaluate_ovcoco_distributed.py" \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${FINAL_CHECKPOINT}" \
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
    "${EVAL_WANDB[@]}"

echo "EXP02_CENTRAL_COMPLETE"
echo "checkpoint=${FINAL_CHECKPOINT}"
echo "summary=${RUN_DIR}/summary.json"
