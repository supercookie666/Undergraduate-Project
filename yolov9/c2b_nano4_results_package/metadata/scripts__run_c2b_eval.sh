#!/usr/bin/env bash
set -euo pipefail

EXP_NAME="${1:?experiment name: random|size|balanced}"
RUN_ROOT="${RUN_ROOT:-fed_c2b_runs}"
WEIGHTS="${2:-${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_6.pt}"
EVAL_NAME="${EVAL_NAME:-$(basename "$WEIGHTS" .pt)}"

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
cd "$REPO_ROOT"

export WANDB_MODE=disabled
export WANDB_DIR="${WANDB_DIR:-${REPO_ROOT}/${RUN_ROOT}/${EXP_NAME}/wandb}"
mkdir -p "$WANDB_DIR"

echo "[BDD eval] W&B disabled; writing local results only."
python val_dual.py \
  --data "data/c2b_${EXP_NAME}_val.yaml" \
  --weights "$WEIGHTS" \
  --img "${IMG_SIZE:-640}" \
  --batch "${VAL_BATCH:-128}" \
  --device "${DEVICE:-0}" \
  --project "${RUN_ROOT}/${EXP_NAME}/bdd_eval" \
  --name "$EVAL_NAME" \
  --exist-ok
