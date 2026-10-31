#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
cd "$REPO_ROOT"

RUN_TAG="${RUN_TAG:-city_yolov9c_300e_b256_8gpu}"
EPOCHS="${EPOCHS:-300}"
BATCH="${BATCH:-256}"
WORKERS="${WORKERS:-8}"
IMG_SIZE="${IMG_SIZE:-640}"
DEVICE="${DEVICE:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
CFG="${CFG:-models/detect/yolov9-c.yaml}"
HYP="${HYP:-data/hyps/hyp.scratch-high.yaml}"
PRETRAIN="${PRETRAIN:-${REPO_ROOT}/yolov9-c.pt}"
DATA="${DATA:-data/city_source_trainval.yaml}"
PROJECT="${PROJECT:-runs/city_yolov9_baseline}"
NAME="${NAME:-${RUN_TAG}}"

export WANDB_PROJECT="${WANDB_PROJECT:-city_yolov9_baseline}"
export WANDB_GROUP="${WANDB_GROUP:-${RUN_TAG}}"
export WANDB_NAME="${WANDB_NAME:-${RUN_TAG}}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-train_city_baseline}"
export WANDB_DIR="${WANDB_DIR:-${REPO_ROOT}/${PROJECT}/wandb}"
mkdir -p "$WANDB_DIR"

TRAIN_ARGS=(
  train_dual.py
  --data "$DATA"
  --weights "$PRETRAIN"
  --epochs "$EPOCHS"
  --batch "$BATCH"
  --workers "$WORKERS"
  --device "$DEVICE"
  --hyp "$HYP"
  --img "$IMG_SIZE"
  --cfg "$CFG"
  --project "$PROJECT"
  --name "$NAME"
  --exist-ok
)

echo "[City baseline] data=${DATA}"
echo "[City baseline] weights=${PRETRAIN}"
echo "[City baseline] epochs=${EPOCHS} batch=${BATCH} nproc_per_node=${NPROC_PER_NODE} device=${DEVICE} workers_per_rank=${WORKERS}"
echo "[City baseline] project=${PROJECT} name=${NAME}"
echo "[W&B] project=${WANDB_PROJECT} group=${WANDB_GROUP} name=${WANDB_NAME} mode=${WANDB_MODE:-default}"

if [[ "$NPROC_PER_NODE" -gt 1 ]]; then
  python -m torch.distributed.run --standalone --nproc_per_node "$NPROC_PER_NODE" "${TRAIN_ARGS[@]}"
else
  python "${TRAIN_ARGS[@]}"
fi
