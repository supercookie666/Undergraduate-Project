#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
cd "$REPO_ROOT"

RUN_TAG="${RUN_TAG:-city_yolov9c_scratch_10e_b32_1gpu}"
EPOCHS="${EPOCHS:-2}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-8}"
IMG_SIZE="${IMG_SIZE:-640}"
DEVICE="${DEVICE:-0}"
CFG="${CFG:-models/detect/yolov9-c.yaml}"
HYP="${HYP:-data/hyps/hyp.scratch-high.yaml}"
DATA="${DATA:-data/city_source_trainval.yaml}"
PROJECT="${PROJECT:-runs/city_yolov9_scratch_baseline}"
NAME="${NAME:-${RUN_TAG}}"

export WANDB_PROJECT="${WANDB_PROJECT:-city_yolov9_scratch_baseline}"
export WANDB_GROUP="${WANDB_GROUP:-${RUN_TAG}}"
export WANDB_NAME="${WANDB_NAME:-${RUN_TAG}}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-train_city_scratch_1gpu}"
export WANDB_DIR="${WANDB_DIR:-${REPO_ROOT}/${PROJECT}/wandb}"
mkdir -p "$WANDB_DIR"

TRAIN_ARGS=(
  train_dual.py
  --data "$DATA"
  --weights ""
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

echo "[City scratch baseline] data=${DATA}"
echo "[City scratch baseline] weights=<empty, no pretrain>"
echo "[City scratch baseline] epochs=${EPOCHS} batch=${BATCH} device=${DEVICE} workers=${WORKERS}"
echo "[City scratch baseline] project=${PROJECT} name=${NAME}"
echo "[W&B] project=${WANDB_PROJECT} group=${WANDB_GROUP} name=${WANDB_NAME} mode=${WANDB_MODE:-default}"

python "${TRAIN_ARGS[@]}"
