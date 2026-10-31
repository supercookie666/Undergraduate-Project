#!/usr/bin/env bash
set -euo pipefail

EXP_NAME="${1:?experiment name: random|size|balanced}"
CLIENT="${2:?client id: 0|1|2}"
ROUND="${3:?round index, starts at 0}"

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
cd "$REPO_ROOT"

RUN_ROOT="${RUN_ROOT:-fed_c2b_runs}"
RUN_TAG="${RUN_TAG:-default}"
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-192}"
WORKERS="${WORKERS:-8}"
IMG_SIZE="${IMG_SIZE:-640}"
DEVICE="${DEVICE:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
CFG="${CFG:-models/detect/yolov9-c.yaml}"
HYP="${HYP:-data/hyps/hyp.scratch-high.yaml}"
PRETRAIN="${PRETRAIN:-${YOLOV9_REPO}/yolov9-c.pt}"
PROJECT="${PROJECT:-${RUN_ROOT}/${EXP_NAME}/client_weights}"
export WANDB_PROJECT="${WANDB_PROJECT:-${WANDB_PROJECT_PREFIX:-c2b_yolov9}_${RUN_TAG}_${EXP_NAME}}"
export WANDB_GROUP="${WANDB_GROUP:-${RUN_TAG}_${EXP_NAME}}"
export WANDB_NAME="${WANDB_NAME:-c2b_${RUN_TAG}_${EXP_NAME}_client${CLIENT}_round${ROUND}}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-train_client}"
export WANDB_DIR="${WANDB_DIR:-${REPO_ROOT}/${RUN_ROOT}/${EXP_NAME}/wandb}"
mkdir -p "$WANDB_DIR"

if [[ "$ROUND" == "0" ]]; then
  WEIGHTS="$PRETRAIN"
else
  WEIGHTS="${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_${ROUND}.pt"
fi

TRAIN_ARGS=(
  train_dual.py
  --data "data/c2b_${EXP_NAME}_client${CLIENT}.yaml"
  --weights "$WEIGHTS"
  --epochs "$EPOCHS"
  --batch "$BATCH"
  --workers "$WORKERS"
  --device "$DEVICE"
  --hyp "$HYP"
  --img "$IMG_SIZE"
  --cfg "$CFG"
  --project "$PROJECT"
  --name "c2b_${RUN_TAG}_${EXP_NAME}_client${CLIENT}_round${ROUND}"
  --exist-ok
)

echo "[C2B][${RUN_TAG}/${EXP_NAME}] client=${CLIENT} round=${ROUND} weights=${WEIGHTS}"
echo "[DDP] nproc_per_node=${NPROC_PER_NODE} device=${DEVICE} batch=${BATCH} workers_per_rank=${WORKERS}"
echo "[W&B] project=${WANDB_PROJECT} group=${WANDB_GROUP} name=${WANDB_NAME} mode=${WANDB_MODE:-default}"

if [[ "$NPROC_PER_NODE" -gt 1 ]]; then
  python -m torch.distributed.run --standalone --nproc_per_node "$NPROC_PER_NODE" "${TRAIN_ARGS[@]}"
else
  python "${TRAIN_ARGS[@]}"
fi
