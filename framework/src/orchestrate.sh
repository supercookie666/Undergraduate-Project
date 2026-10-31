#!/bin/bash

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <config_env_file>"
    echo "Example: bash src/orchestrate.sh conf/twcc_yoloe.env"
    exit 1
fi

CONF_FILE="$1"
if [ ! -f "${CONF_FILE}" ]; then
    echo "Config file not found: ${CONF_FILE}"
    exit 1
fi

# shellcheck disable=SC1090
source "${CONF_FILE}"

: "${WROOT:?WROOT is required}"
: "${YOLOE_DIR:?YOLOE_DIR is required}"
: "${SIF_PATH:?SIF_PATH is required}"
: "${INITIAL_WEIGHTS:?INITIAL_WEIGHTS is required}"
: "${DATASET_NAME:?DATASET_NAME is required}"
: "${CLIENT_NUM:?CLIENT_NUM is required}"
: "${TOTAL_ROUNDS:?TOTAL_ROUNDS is required}"
: "${SERVER_ALG:?SERVER_ALG is required}"
: "${UPDATE_MODE:?UPDATE_MODE is required}"

export WROOT YOLOE_DIR SIF_PATH INITIAL_WEIGHTS DATASET_NAME CLIENT_NUM TOTAL_ROUNDS SERVER_ALG UPDATE_MODE
export SLURM_ACCOUNT SLURM_PARTITION CLIENT_GPUS CLIENT_CPUS SERVER_GPUS SERVER_CPUS
export FED_DATA_DIR TRAIN_EXTRA_ARGS EXTRA_BIND_PATHS CLIENT_CHECKPOINT_POLICY CLIENT_WEIGHT_MODE
export YOLOE_TRAIN_SCRIPT YOLOE_DATA_ARG YOLOE_WEIGHTS_ARG YOLOE_PROJECT_ARG YOLOE_NAME_ARG
export YOLOE_MODE YOLOE_TEXT_RECIPE YOLOE_MODEL_CFG
export LORA_RANK LORA_ALPHA LORA_DROPOUT LORA_SEED LORA_TARGET_MODULES LORA_MODULE_TYPES
export EPOCHS BATCH_SIZE IMG_SIZE DEVICE WORKERS OPTIMIZER MOMENTUM LR0 LRF WARMUP_EPOCHS
export WANDB_ENABLED WANDB_MODE WANDB_PROJECT WANDB_ENTITY WANDB_API_KEY
export SERVER_FEDAVGM_LR SERVER_FEDAVGM_MOMENTUM SERVER_FEDPROX_MU FEDPROX_MU
export SERVER_FEDAWA_SERVER_EPOCHS SERVER_FEDAWA_SERVER_LR SERVER_FEDAWA_GAMMA
export SERVER_FEDNOVA_LR SCAFFOLD_LR SCAFFOLD_FORCE_CONSTANT_LR

mkdir -p "${WROOT}/experiments"
timestamp=$(date +%Y%m%d%H%M%S)
EXP_ID="${EXP_ID:-${DATASET_NAME}_${SERVER_ALG}_${UPDATE_MODE}_${CLIENT_NUM}C_${TOTAL_ROUNDS}R_${timestamp}}"
EXP_DIR="${WROOT}/experiments/${EXP_ID}"

export EXP_ID EXP_DIR

mkdir -p "${EXP_DIR}/slurm_logs"
mkdir -p "${EXP_DIR}/client_outputs/${EXP_ID}"
mkdir -p "${EXP_DIR}/aggregated_weights"
mkdir -p "${EXP_DIR}/fed_agg_logs"
cp "${CONF_FILE}" "${EXP_DIR}/run.env"

exec > >(tee -a "${EXP_DIR}/orchestrator.log")
exec 2> >(tee -a "${EXP_DIR}/orchestrator.log" >&2)

echo "============================================================"
echo "YOLOE FL Orchestrator"
echo "EXP_ID:       ${EXP_ID}"
echo "EXP_DIR:      ${EXP_DIR}"
echo "WROOT:        ${WROOT}"
echo "YOLOE_DIR:    ${YOLOE_DIR}"
echo "SIF_PATH:     ${SIF_PATH}"
echo "DATASET:      ${DATASET_NAME}"
echo "CLIENTS:      ${CLIENT_NUM}"
echo "ROUNDS:       ${TOTAL_ROUNDS}"
echo "AGGREGATOR:   ${SERVER_ALG}"
echo "UPDATE_MODE:  ${UPDATE_MODE}"
echo "YOLOE_MODE:   ${YOLOE_MODE}"
echo "TEXT_RECIPE:  ${YOLOE_TEXT_RECIPE:-N/A}"
echo "WANDB:        ${WANDB_ENABLED:-0}"
echo "============================================================"

case "${SERVER_ALG}" in
    fedavg|avg|fedavgm|avgm|fedprox|prox|proxy|fedawa|awa|fednova|nova|scaffold|fedbn) ;;
    *)
        echo "ERROR: Unsupported SERVER_ALG=${SERVER_ALG}."
        exit 1
        ;;
esac

case "${UPDATE_MODE}" in
    full|lora) ;;
    *)
        echo "ERROR: Unsupported UPDATE_MODE=${UPDATE_MODE}. Use full or lora."
        exit 1
        ;;
esac

if [ "${UPDATE_MODE}" = "lora" ]; then
    : "${LORA_RANK:=8}"
    : "${LORA_ALPHA:=16}"
    : "${LORA_DROPOUT:=0.0}"
    : "${LORA_SEED:=0}"
    : "${LORA_TARGET_MODULES:=}"
    : "${LORA_MODULE_TYPES:=all}"
    export LORA_RANK LORA_ALPHA LORA_DROPOUT LORA_SEED LORA_TARGET_MODULES LORA_MODULE_TYPES
    echo "LORA_RANK:    ${LORA_RANK}"
    echo "LORA_ALPHA:   ${LORA_ALPHA}"
    echo "LORA_DROPOUT: ${LORA_DROPOUT}"
    echo "LORA_SEED:    ${LORA_SEED}"
    echo "LORA_TYPES:   ${LORA_MODULE_TYPES}"
    echo "LORA_TARGETS: ${LORA_TARGET_MODULES:-all eligible Conv2d/Linear modules}"
fi

if [ "${UPDATE_MODE}" = "lora" ] && [ "${YOLOE_TEXT_RECIPE:-pe}" = "from_scratch" ]; then
    echo "ERROR: UPDATE_MODE=lora needs a pretrained checkpoint. Use YOLOE_TEXT_RECIPE=pe or pe_all."
    exit 1
fi

if [ "${UPDATE_MODE}" = "lora" ] && [ "${SERVER_ALG}" = "fedbn" ]; then
    echo "ERROR: FedBN keeps local BN states and is only implemented for UPDATE_MODE=full."
    exit 1
fi

: "${CLIENT_CHECKPOINT_POLICY:=last}"
: "${CLIENT_WEIGHT_MODE:=examples}"
export CLIENT_CHECKPOINT_POLICY CLIENT_WEIGHT_MODE

if [ "${SERVER_ALG}" = "fedprox" ] || [ "${SERVER_ALG}" = "prox" ] || [ "${SERVER_ALG}" = "proxy" ]; then
    : "${FEDPROX_MU:=${SERVER_FEDPROX_MU:-0.01}}"
    export FEDPROX_MU
    echo "FEDPROX_MU:   ${FEDPROX_MU}"
fi

if [ "${SERVER_ALG}" = "scaffold" ]; then
    : "${SCAFFOLD_LR:=${LR0:-0.001}}"
    : "${SCAFFOLD_FORCE_CONSTANT_LR:=1}"
    export SCAFFOLD_LR SCAFFOLD_FORCE_CONSTANT_LR
    if [ "${SCAFFOLD_FORCE_CONSTANT_LR}" = "1" ]; then
        : "${LR0:=${SCAFFOLD_LR}}"
        : "${LRF:=1.0}"
        : "${WARMUP_EPOCHS:=0.0}"
        export LR0 LRF WARMUP_EPOCHS
    fi
    if [ -z "${OPTIMIZER:-}" ]; then
        OPTIMIZER="SGD"
    elif [ "${OPTIMIZER}" != "SGD" ]; then
        echo "ERROR: SCAFFOLD exact control-variate updates require OPTIMIZER=SGD, got OPTIMIZER=${OPTIMIZER}."
        exit 1
    fi
    if [ -z "${MOMENTUM:-}" ]; then
        MOMENTUM="0.0"
    elif [ "${MOMENTUM}" != "0" ] && [ "${MOMENTUM}" != "0.0" ]; then
        echo "ERROR: SCAFFOLD exact control-variate updates require MOMENTUM=0.0, got MOMENTUM=${MOMENTUM}."
        exit 1
    fi
    export OPTIMIZER MOMENTUM
    mkdir -p "${EXP_DIR}/aggregated_weights/scaffold_client_controls"
    echo "SCAFFOLD_LR:  ${SCAFFOLD_LR}"
    echo "SCAFFOLD_CONST_LR: ${SCAFFOLD_FORCE_CONSTANT_LR}"
    echo "OPTIMIZER:    ${OPTIMIZER}"
    echo "MOMENTUM:     ${MOMENTUM}"
fi

echo "CLIENT_CKPT:  ${CLIENT_CHECKPOINT_POLICY}"
echo "CLIENT_WEIGHT:${CLIENT_WEIGHT_MODE}"

: "${START_ROUND:=1}"
export START_ROUND

if [ "${START_ROUND}" -lt 1 ] || [ "${START_ROUND}" -gt "${TOTAL_ROUNDS}" ]; then
    echo "ERROR: START_ROUND must be between 1 and TOTAL_ROUNDS (${TOTAL_ROUNDS}), got ${START_ROUND}."
    exit 1
fi

if [ "${START_ROUND}" -gt 1 ]; then
    resume_checkpoint="${EXP_DIR}/aggregated_weights/global_round_$((START_ROUND - 1)).pt"
    if [ ! -f "${resume_checkpoint}" ]; then
        echo "ERROR: Cannot resume at round ${START_ROUND}; missing ${resume_checkpoint}"
        exit 1
    fi
    echo "RESUME:       starting from round ${START_ROUND}, using ${resume_checkpoint}"
fi

for round in $(seq "${START_ROUND}" "${TOTAL_ROUNDS}"); do
    echo ""
    echo "==================== ROUND ${round}/${TOTAL_ROUNDS} ===================="

    if [ "${round}" -eq 1 ]; then
        current_weights="${INITIAL_WEIGHTS}"
    else
        prev_round=$((round - 1))
        current_weights="${EXP_DIR}/aggregated_weights/global_round_${prev_round}.pt"
    fi

    if [ ! -f "${current_weights}" ]; then
        echo "ERROR: Current weights not found: ${current_weights}"
        exit 1
    fi

    client_submit_output="$(bash "${WROOT}/src/fl_client_train.sh" "${EXP_DIR}" "${round}" "${current_weights}")"
    echo "${client_submit_output}"

    client_job_ids=$(echo "${client_submit_output}" | grep "Submitted batch job" | awk '{print $4}' | xargs)
    if [ -z "${client_job_ids}" ]; then
        echo "ERROR: Could not parse client job IDs."
        exit 1
    fi

    dependency_list=$(echo "${client_job_ids}" | tr ' ' ':')
    echo "Client job dependency list: ${dependency_list}"

    bash "${WROOT}/src/fl_server_aggregate.sh" \
        "${EXP_DIR}" \
        "${round}" \
        "${current_weights}" \
        --dependency "${dependency_list}" \
        --wait

    if [ ! -f "${EXP_DIR}/aggregated_weights/global_round_${round}.pt" ]; then
        echo "ERROR: Aggregated checkpoint missing after round ${round}"
        exit 1
    fi

    echo "Round ${round} aggregation completed."
done

echo "============================================================"
echo "YOLOE FL experiment completed"
echo "Final checkpoint: ${EXP_DIR}/aggregated_weights/global_round_${TOTAL_ROUNDS}.pt"
echo "============================================================"
