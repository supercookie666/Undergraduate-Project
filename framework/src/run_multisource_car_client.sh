#!/usr/bin/env bash
set -Eeuo pipefail

: "${WROOT:?}"
: "${YOLOE_DIR:?}"
: "${DOMAIN:?}"
: "${CLIENT_ID:?}"
: "${ROUND:?}"
: "${DATA_YAML:?}"
: "${WEIGHTS_IN:?}"
: "${PROJECT_OUT:?}"
: "${NAME_OUT:?}"

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe
cd "${YOLOE_DIR}"

export PYTHONPATH="${YOLOE_DIR}:${WROOT}/src:${PYTHONPATH:-}"
export WANDB_RUN_NAME="${EXP_ID}_${DOMAIN}_r${ROUND}"
export WANDB_GROUP="${EXP_ID}"
export BATCH_SIZE

python "${WROOT}/src/yoloe/train_text_mode.py" \
    --data "${DATA_YAML}" \
    --checkpoint "${WEIGHTS_IN}" \
    --project "${PROJECT_OUT}" \
    --name "${NAME_OUT}" \
    --epochs "${LOCAL_EPOCHS}" \
    --batch "${BATCH_SIZE}" \
    --imgsz "${IMG_SIZE}" \
    --device 0 \
    --workers "${WORKERS}" \
    --close-mosaic 2 \
    --val-interval "${CLIENT_VAL_INTERVAL}" \
    --optimizer "${OPTIMIZER}" \
    --lr0 "${LR0}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --momentum "${MOMENTUM}" \
    --recipe "${YOLOE_TEXT_RECIPE}" \
    --model-cfg yoloe-v8l.yaml \
    --update-mode "${UPDATE_MODE}" \
    --server-alg "${SERVER_ALG}" \
    --client-id "${CLIENT_ID}" \
    --round "${ROUND}" \
    --client-checkpoint-policy "${CLIENT_CHECKPOINT_POLICY}"
