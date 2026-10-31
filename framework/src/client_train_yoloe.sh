#!/bin/bash

set -euo pipefail

CLIENT_ID=""
ROUND=""
DATA_YAML=""
WEIGHTS_IN=""
PROJECT_OUT=""
NAME_OUT=""
FEDBN_LOCAL_STATE=""
SCAFFOLD_SERVER_CONTROL=""
SCAFFOLD_CLIENT_CONTROL=""

while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --client-id) CLIENT_ID="$2"; shift 2 ;;
        --round) ROUND="$2"; shift 2 ;;
        --data-yaml) DATA_YAML="$2"; shift 2 ;;
        --weights-in) WEIGHTS_IN="$2"; shift 2 ;;
        --project-out) PROJECT_OUT="$2"; shift 2 ;;
        --name-out) NAME_OUT="$2"; shift 2 ;;
        --fedbn-local-state) FEDBN_LOCAL_STATE="$2"; shift 2 ;;
        --scaffold-server-control) SCAFFOLD_SERVER_CONTROL="$2"; shift 2 ;;
        --scaffold-client-control) SCAFFOLD_CLIENT_CONTROL="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

: "${YOLOE_DIR:?YOLOE_DIR is required}"
: "${WROOT:?WROOT is required}"
: "${SIF_PATH:?SIF_PATH is required}"
: "${YOLOE_MODE:?YOLOE_MODE is required}"
: "${EPOCHS:?EPOCHS is required}"
: "${BATCH_SIZE:?BATCH_SIZE is required}"
: "${IMG_SIZE:?IMG_SIZE is required}"
: "${DEVICE:?DEVICE is required}"
: "${WORKERS:?WORKERS is required}"

if [ ! -f "${SIF_PATH}" ]; then
    echo "SIF not found: ${SIF_PATH}"
    exit 1
fi
if [ ! -d "${YOLOE_DIR}" ]; then
    echo "YOLOE_DIR not found: ${YOLOE_DIR}"
    exit 1
fi
if [ ! -f "${DATA_YAML}" ]; then
    echo "Client data yaml not found: ${DATA_YAML}"
    exit 1
fi
if [ ! -f "${WEIGHTS_IN}" ]; then
    echo "Input weights not found: ${WEIGHTS_IN}"
    exit 1
fi

mkdir -p "${PROJECT_OUT}"

BIND_ARGS=(
    --bind "${WROOT}:${WROOT}"
    --bind "${YOLOE_DIR}:${YOLOE_DIR}"
    --bind "${PROJECT_OUT}:${PROJECT_OUT}"
    --bind "$(dirname "${DATA_YAML}")":"$(dirname "${DATA_YAML}")"
    --bind "$(dirname "${WEIGHTS_IN}")":"$(dirname "${WEIGHTS_IN}")"
)

if [ -n "${EXTRA_BIND_PATHS:-}" ]; then
    IFS=':' read -r -a extra_paths <<< "${EXTRA_BIND_PATHS}"
    for bind_path in "${extra_paths[@]}"; do
        if [ -n "${bind_path}" ] && [ -e "${bind_path}" ]; then
            BIND_ARGS+=(--bind "${bind_path}:${bind_path}")
        fi
    done
fi

echo "Client ID:     ${CLIENT_ID}"
echo "Round:         ${ROUND}"
echo "Data YAML:     ${DATA_YAML}"
echo "Weights in:    ${WEIGHTS_IN}"
echo "Project out:   ${PROJECT_OUT}"
echo "Name out:      ${NAME_OUT}"
echo "Server alg:    ${SERVER_ALG:-fedavg}"
echo "YOLOE mode:    ${YOLOE_MODE}"
echo "Update mode:   ${UPDATE_MODE:-full}"
echo "Optimizer:     ${OPTIMIZER:-AdamW}"
echo "Momentum:      ${MOMENTUM:-0.9}"
echo "LoRA rank:     ${LORA_RANK:-N/A}"
echo "LoRA seed:     ${LORA_SEED:-0}"
echo "FedBN state:   ${FEDBN_LOCAL_STATE:-N/A}"
echo "WandB:         ${WANDB_ENABLED:-0}"

singularity exec --nv \
    "${BIND_ARGS[@]}" \
    --pwd "${YOLOE_DIR}" \
    "${SIF_PATH}" \
    env \
    PYTHONPATH="${YOLOE_DIR}:${WROOT}/src:${PYTHONPATH:-}" \
    WROOT="${WROOT}" \
    SERVER_ALG="${SERVER_ALG:-fedavg}" \
    YOLOE_MODE="${YOLOE_MODE}" \
    UPDATE_MODE="${UPDATE_MODE:-full}" \
    YOLOE_TEXT_RECIPE="${YOLOE_TEXT_RECIPE:-pe}" \
    YOLOE_MODEL_CFG="${YOLOE_MODEL_CFG:-}" \
    LORA_RANK="${LORA_RANK:-8}" \
    LORA_ALPHA="${LORA_ALPHA:-16}" \
    LORA_DROPOUT="${LORA_DROPOUT:-0.0}" \
    LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-}" \
    LORA_MODULE_TYPES="${LORA_MODULE_TYPES:-all}" \
    LORA_SEED="${LORA_SEED:-0}" \
    OPTIMIZER="${OPTIMIZER:-AdamW}" \
    MOMENTUM="${MOMENTUM:-0.9}" \
    CLIENT_ID="${CLIENT_ID}" \
    ROUND="${ROUND}" \
    CLIENT_CHECKPOINT_POLICY="${CLIENT_CHECKPOINT_POLICY:-last}" \
    FEDPROX_MU="${FEDPROX_MU:-${SERVER_FEDPROX_MU:-0.0}}" \
    FEDBN_LOCAL_STATE="${FEDBN_LOCAL_STATE:-}" \
    SCAFFOLD_SERVER_CONTROL="${SCAFFOLD_SERVER_CONTROL:-}" \
    SCAFFOLD_CLIENT_CONTROL="${SCAFFOLD_CLIENT_CONTROL:-}" \
    SCAFFOLD_LR="${SCAFFOLD_LR:-${LR0:-0.001}}" \
    LR0="${LR0:-}" \
    LRF="${LRF:-}" \
    WARMUP_EPOCHS="${WARMUP_EPOCHS:-}" \
    DATA_YAML="${DATA_YAML}" \
    WEIGHTS_IN="${WEIGHTS_IN}" \
    PROJECT_OUT="${PROJECT_OUT}" \
    NAME_OUT="${NAME_OUT}" \
    EPOCHS="${EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    IMG_SIZE="${IMG_SIZE}" \
    DEVICE="${DEVICE}" \
    WORKERS="${WORKERS}" \
    WANDB_ENABLED="${WANDB_ENABLED:-0}" \
    WANDB_MODE="${WANDB_MODE:-online}" \
    WANDB_PROJECT="${WANDB_PROJECT:-yoloe_fl}" \
    WANDB_ENTITY="${WANDB_ENTITY:-}" \
    WANDB_API_KEY="REDACTED_SECRET" \
    bash -lc '
        set -euo pipefail
        if [ "${WANDB_ENABLED:-0}" = "1" ]; then
            export WANDB_MODE="${WANDB_MODE:-online}"
            export WANDB_PROJECT="${WANDB_PROJECT:-yoloe_fl}"
            if [ -n "${WANDB_ENTITY:-}" ]; then
                export WANDB_ENTITY="${WANDB_ENTITY}"
            fi
            if [ -n "${WANDB_API_KEY:-}" ]; then
                export WANDB_API_KEY="REDACTED_SECRET"
            fi
        else
            export WANDB_MODE=disabled
        fi
        case "${YOLOE_MODE}" in
            text)
                cmd=(
                    /opt/conda/bin/python "${WROOT}/src/yoloe/train_text_mode.py"
                    --data "${DATA_YAML}"
                    --checkpoint "${WEIGHTS_IN}"
                    --project "${PROJECT_OUT}"
                    --name "${NAME_OUT}"
                    --epochs "${EPOCHS}"
                    --batch "${BATCH_SIZE}"
                    --imgsz "${IMG_SIZE}"
                    --device "${DEVICE}"
                    --workers "${WORKERS}"
                    --optimizer "${OPTIMIZER:-AdamW}"
                    --momentum "${MOMENTUM:-0.9}"
                    --recipe "${YOLOE_TEXT_RECIPE}"
                    --update-mode "${UPDATE_MODE:-full}"
                    --lora-rank "${LORA_RANK:-8}"
                    --lora-alpha "${LORA_ALPHA:-16}"
                    --lora-dropout "${LORA_DROPOUT:-0.0}"
                    --lora-seed "${LORA_SEED:-0}"
                    --lora-module-types "${LORA_MODULE_TYPES:-all}"
                    --server-alg "${SERVER_ALG:-fedavg}"
                    --client-id "${CLIENT_ID}"
                    --round "${ROUND}"
                    --client-checkpoint-policy "${CLIENT_CHECKPOINT_POLICY:-last}"
                    --fedprox-mu "${FEDPROX_MU:-0.0}"
                    --fedbn-local-state "${FEDBN_LOCAL_STATE:-}"
                    --scaffold-server-control "${SCAFFOLD_SERVER_CONTROL:-}"
                    --scaffold-client-control "${SCAFFOLD_CLIENT_CONTROL:-}"
                    --scaffold-lr "${SCAFFOLD_LR:-0.001}"
                )
                if [ -n "${LR0:-}" ]; then
                    cmd+=(--lr0 "${LR0}")
                fi
                if [ -n "${LRF:-}" ]; then
                    cmd+=(--lrf "${LRF}")
                fi
                if [ -n "${WARMUP_EPOCHS:-}" ]; then
                    cmd+=(--warmup-epochs "${WARMUP_EPOCHS}")
                fi
                if [ -n "${LORA_TARGET_MODULES:-}" ]; then
                    cmd+=(--lora-target-modules "${LORA_TARGET_MODULES}")
                fi
                if [ -n "${YOLOE_MODEL_CFG:-}" ]; then
                    cmd+=(--model-cfg "${YOLOE_MODEL_CFG}")
                fi
                "${cmd[@]}"
                ;;
            visual)
                cmd=(
                    /opt/conda/bin/python "${WROOT}/src/yoloe/train_visual_mode.py"
                    --data "${DATA_YAML}"
                    --checkpoint "${WEIGHTS_IN}"
                    --project "${PROJECT_OUT}"
                    --name "${NAME_OUT}"
                    --epochs "${EPOCHS}"
                    --batch "${BATCH_SIZE}"
                    --imgsz "${IMG_SIZE}"
                    --device "${DEVICE}"
                    --workers "${WORKERS}"
                    --optimizer "${OPTIMIZER:-AdamW}"
                    --momentum "${MOMENTUM:-0.9}"
                    --update-mode "${UPDATE_MODE:-full}"
                    --lora-rank "${LORA_RANK:-8}"
                    --lora-alpha "${LORA_ALPHA:-16}"
                    --lora-dropout "${LORA_DROPOUT:-0.0}"
                    --lora-target-modules "${LORA_TARGET_MODULES:-}"
                    --lora-module-types "${LORA_MODULE_TYPES:-all}"
                    --lora-seed "${LORA_SEED:-0}"
                    --server-alg "${SERVER_ALG:-fedavg}"
                    --client-id "${CLIENT_ID}"
                    --round "${ROUND}"
                    --client-checkpoint-policy "${CLIENT_CHECKPOINT_POLICY:-last}"
                    --fedprox-mu "${FEDPROX_MU:-0.0}"
                    --fedbn-local-state "${FEDBN_LOCAL_STATE:-}"
                    --scaffold-server-control "${SCAFFOLD_SERVER_CONTROL:-}"
                    --scaffold-client-control "${SCAFFOLD_CLIENT_CONTROL:-}"
                    --scaffold-lr "${SCAFFOLD_LR:-0.001}"
                )
                if [ -n "${LR0:-}" ]; then cmd+=(--lr0 "${LR0}"); fi
                if [ -n "${LRF:-}" ]; then cmd+=(--lrf "${LRF}"); fi
                if [ -n "${WARMUP_EPOCHS:-}" ]; then cmd+=(--warmup-epochs "${WARMUP_EPOCHS}"); fi
                "${cmd[@]}"
                ;;
            prompt_free)
                cmd=(
                    /opt/conda/bin/python "${WROOT}/src/yoloe/train_prompt_free_mode.py"
                    --data "${DATA_YAML}"
                    --checkpoint "${WEIGHTS_IN}"
                    --project "${PROJECT_OUT}"
                    --name "${NAME_OUT}"
                    --epochs "${EPOCHS}"
                    --batch "${BATCH_SIZE}"
                    --imgsz "${IMG_SIZE}"
                    --device "${DEVICE}"
                    --workers "${WORKERS}"
                    --optimizer "${OPTIMIZER:-AdamW}"
                    --momentum "${MOMENTUM:-0.9}"
                    --update-mode "${UPDATE_MODE:-full}"
                    --lora-rank "${LORA_RANK:-8}"
                    --lora-alpha "${LORA_ALPHA:-16}"
                    --lora-dropout "${LORA_DROPOUT:-0.0}"
                    --lora-target-modules "${LORA_TARGET_MODULES:-}"
                    --lora-module-types "${LORA_MODULE_TYPES:-all}"
                    --lora-seed "${LORA_SEED:-0}"
                    --server-alg "${SERVER_ALG:-fedavg}"
                    --client-id "${CLIENT_ID}"
                    --round "${ROUND}"
                    --client-checkpoint-policy "${CLIENT_CHECKPOINT_POLICY:-last}"
                    --fedprox-mu "${FEDPROX_MU:-0.0}"
                    --fedbn-local-state "${FEDBN_LOCAL_STATE:-}"
                    --scaffold-server-control "${SCAFFOLD_SERVER_CONTROL:-}"
                    --scaffold-client-control "${SCAFFOLD_CLIENT_CONTROL:-}"
                    --scaffold-lr "${SCAFFOLD_LR:-0.001}"
                )
                if [ -n "${LR0:-}" ]; then cmd+=(--lr0 "${LR0}"); fi
                if [ -n "${LRF:-}" ]; then cmd+=(--lrf "${LRF}"); fi
                if [ -n "${WARMUP_EPOCHS:-}" ]; then cmd+=(--warmup-epochs "${WARMUP_EPOCHS}"); fi
                "${cmd[@]}"
                ;;
            *)
                echo "Unsupported YOLOE_MODE: ${YOLOE_MODE}"
                exit 1
                ;;
        esac
    '

echo "Expected output directory: ${PROJECT_OUT}/${NAME_OUT}"
