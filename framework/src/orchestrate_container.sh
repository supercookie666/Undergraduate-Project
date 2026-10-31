#!/bin/bash

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <config_env_file>"
    echo "Example: EXP_ID=my_exp START_ROUND=4 bash src/orchestrate_container.sh conf/kitti_fedavg_lora_4c_6r.env"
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
: "${INITIAL_WEIGHTS:?INITIAL_WEIGHTS is required}"
: "${DATASET_NAME:?DATASET_NAME is required}"
: "${CLIENT_NUM:?CLIENT_NUM is required}"
: "${TOTAL_ROUNDS:?TOTAL_ROUNDS is required}"
: "${SERVER_ALG:?SERVER_ALG is required}"
: "${UPDATE_MODE:?UPDATE_MODE is required}"
: "${FED_DATA_DIR:?FED_DATA_DIR is required}"
: "${YOLOE_MODE:?YOLOE_MODE is required}"
: "${EPOCHS:?EPOCHS is required}"
: "${BATCH_SIZE:?BATCH_SIZE is required}"
: "${IMG_SIZE:?IMG_SIZE is required}"
: "${WORKERS:?WORKERS is required}"

timestamp=$(date +%Y%m%d%H%M%S)
EXP_ID="${EXP_ID:-${DATASET_NAME}_${SERVER_ALG}_${UPDATE_MODE}_${CLIENT_NUM}C_${TOTAL_ROUNDS}R_${timestamp}}"
EXP_DIR="${WROOT}/experiments/${EXP_ID}"
CLIENT_OUTPUT_ID="${CLIENT_OUTPUT_ID:-${EXP_ID}}"
OUTPUT_PROJECT_PATH="${EXP_DIR}/client_outputs/${CLIENT_OUTPUT_ID}"
START_ROUND="${START_ROUND:-1}"
LOCAL_PARALLEL_CLIENTS="${LOCAL_PARALLEL_CLIENTS:-${CLIENT_NUM}}"
LOCAL_GPU_COUNT="${LOCAL_GPU_COUNT:-}"

if [ -z "${LOCAL_GPU_COUNT}" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        LOCAL_GPU_COUNT="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    else
        LOCAL_GPU_COUNT=0
    fi
fi
if [ -z "${LOCAL_GPU_COUNT}" ] || [ "${LOCAL_GPU_COUNT}" -lt 1 ]; then
    LOCAL_GPU_COUNT=1
fi

if [ "${START_ROUND}" -lt 1 ] || [ "${START_ROUND}" -gt "${TOTAL_ROUNDS}" ]; then
    echo "ERROR: START_ROUND must be between 1 and TOTAL_ROUNDS (${TOTAL_ROUNDS}), got ${START_ROUND}."
    exit 1
fi
if [ "${LOCAL_PARALLEL_CLIENTS}" -lt 1 ]; then
    echo "ERROR: LOCAL_PARALLEL_CLIENTS must be >= 1."
    exit 1
fi

export PYTHONPATH="${YOLOE_DIR}:${WROOT}/src:${PYTHONPATH:-}"
export WROOT SERVER_ALG UPDATE_MODE YOLOE_MODE YOLOE_TEXT_RECIPE YOLOE_MODEL_CFG
export LORA_RANK LORA_ALPHA LORA_DROPOUT LORA_TARGET_MODULES LORA_MODULE_TYPES LORA_SEED
export CLIENT_CHECKPOINT_POLICY FEDPROX_MU SERVER_FEDPROX_MU SCAFFOLD_LR
export LR0 LRF WARMUP_EPOCHS CLIENT_VAL_INTERVAL
export WANDB_ENABLED WANDB_MODE WANDB_PROJECT WANDB_ENTITY WANDB_API_KEY

mkdir -p "${EXP_DIR}/container_logs" "${OUTPUT_PROJECT_PATH}" "${EXP_DIR}/aggregated_weights" "${EXP_DIR}/fed_agg_logs"
cp "${CONF_FILE}" "${EXP_DIR}/run.container.env"

exec > >(tee -a "${EXP_DIR}/orchestrator_container.log")
exec 2> >(tee -a "${EXP_DIR}/orchestrator_container.log" >&2)

echo "============================================================"
echo "YOLOE FL Container Orchestrator"
echo "EXP_ID:       ${EXP_ID}"
echo "EXP_DIR:      ${EXP_DIR}"
echo "CLIENT_OUT:   ${CLIENT_OUTPUT_ID}"
echo "ROUNDS:       ${TOTAL_ROUNDS}"
echo "START_ROUND:  ${START_ROUND}"
echo "CLIENTS:      ${CLIENT_NUM}"
echo "PARALLEL:     ${LOCAL_PARALLEL_CLIENTS}"
echo "GPU_COUNT:    ${LOCAL_GPU_COUNT}"
echo "AGGREGATOR:   ${SERVER_ALG}"
echo "UPDATE_MODE:  ${UPDATE_MODE}"
echo "YOLOE_MODE:   ${YOLOE_MODE}"
echo "============================================================"

run_client() {
    local round="$1"
    local client_id="$2"
    local current_weights="$3"
    local gpu_id="$4"
    local client_data_yaml="${FED_DATA_DIR}/${DATASET_NAME}_${CLIENT_NUM}/c${client_id}.yaml"
    local output_name="r${round}_c${client_id}"
    local fedbn_local_state=""
    local scaffold_server_control="${EXP_DIR}/aggregated_weights/scaffold_server_control.pt"
    local scaffold_client_control="${EXP_DIR}/aggregated_weights/scaffold_client_controls/client_${client_id}.pt"
    local log_file="${EXP_DIR}/container_logs/client_${client_id}_round_${round}.log"

    if [ "${round}" -gt 1 ]; then
        local prev_round=$((round - 1))
        local candidate_bn_state="${OUTPUT_PROJECT_PATH}/r${prev_round}_c${client_id}/weights/fedbn_state.pt"
        if [ -f "${candidate_bn_state}" ]; then
            fedbn_local_state="${candidate_bn_state}"
        fi
    fi

    if [ ! -f "${client_data_yaml}" ]; then
        echo "ERROR: Client data yaml not found: ${client_data_yaml}"
        return 1
    fi
    if [ ! -f "${current_weights}" ]; then
        echo "ERROR: Input weights not found: ${current_weights}"
        return 1
    fi

    echo "[round ${round} client ${client_id}] GPU ${gpu_id}, log ${log_file}"

    (
        set -euo pipefail
        cd "${YOLOE_DIR}"
        export CUDA_VISIBLE_DEVICES="${gpu_id}"
        if [ "${WANDB_ENABLED:-0}" = "1" ]; then
            export WANDB_MODE="${WANDB_MODE:-online}"
            export WANDB_PROJECT="${WANDB_PROJECT:-yoloe_fl}"
        else
            export WANDB_MODE=disabled
        fi

        case "${YOLOE_MODE}" in
            text)
                cmd=(
                    python "${WROOT}/src/yoloe/train_text_mode.py"
                    --data "${client_data_yaml}"
                    --checkpoint "${current_weights}"
                    --project "${OUTPUT_PROJECT_PATH}"
                    --name "${output_name}"
                    --epochs "${EPOCHS}"
                    --batch "${BATCH_SIZE}"
                    --imgsz "${IMG_SIZE}"
                    --device 0
                    --workers "${WORKERS}"
                    --optimizer "${OPTIMIZER:-AdamW}"
                    --momentum "${MOMENTUM:-0.9}"
                    --recipe "${YOLOE_TEXT_RECIPE:-pe}"
                    --update-mode "${UPDATE_MODE:-full}"
                    --lora-rank "${LORA_RANK:-8}"
                    --lora-alpha "${LORA_ALPHA:-16}"
                    --lora-dropout "${LORA_DROPOUT:-0.0}"
                    --lora-seed "${LORA_SEED:-0}"
                    --lora-module-types "${LORA_MODULE_TYPES:-all}"
                    --server-alg "${SERVER_ALG:-fedavg}"
                    --client-id "${client_id}"
                    --round "${round}"
                    --client-checkpoint-policy "${CLIENT_CHECKPOINT_POLICY:-last}"
                    --fedprox-mu "${FEDPROX_MU:-${SERVER_FEDPROX_MU:-0.0}}"
                    --fedbn-local-state "${fedbn_local_state}"
                    --scaffold-server-control "${scaffold_server_control}"
                    --scaffold-client-control "${scaffold_client_control}"
                    --scaffold-lr "${SCAFFOLD_LR:-${LR0:-0.001}}"
                )
                if [ -n "${LR0:-}" ]; then cmd+=(--lr0 "${LR0}"); fi
                if [ -n "${LRF:-}" ]; then cmd+=(--lrf "${LRF}"); fi
                if [ -n "${WARMUP_EPOCHS:-}" ]; then cmd+=(--warmup-epochs "${WARMUP_EPOCHS}"); fi
                cmd+=(--lora-module-types "${LORA_MODULE_TYPES:-all}")
                if [ -n "${LORA_TARGET_MODULES:-}" ]; then cmd+=(--lora-target-modules "${LORA_TARGET_MODULES}"); fi
                if [ -n "${YOLOE_MODEL_CFG:-}" ]; then cmd+=(--model-cfg "${YOLOE_MODEL_CFG}"); fi
                "${cmd[@]}"
                ;;
            visual)
                python "${WROOT}/src/yoloe/train_visual_mode.py" \
                    --data "${client_data_yaml}" --checkpoint "${current_weights}" \
                    --project "${OUTPUT_PROJECT_PATH}" --name "${output_name}" \
                    --epochs "${EPOCHS}" --batch "${BATCH_SIZE}" --imgsz "${IMG_SIZE}" \
                    --device 0 --workers "${WORKERS}" \
                    --optimizer "${OPTIMIZER:-AdamW}" --momentum "${MOMENTUM:-0.9}" \
                    --update-mode "${UPDATE_MODE:-full}" \
                    --lora-rank "${LORA_RANK:-8}" --lora-alpha "${LORA_ALPHA:-16}" \
                    --lora-dropout "${LORA_DROPOUT:-0.0}" --lora-target-modules "${LORA_TARGET_MODULES:-}" \
                    --lora-module-types "${LORA_MODULE_TYPES:-all}" \
                    --lora-seed "${LORA_SEED:-0}" --server-alg "${SERVER_ALG:-fedavg}" \
                    --client-id "${client_id}" --round "${round}" \
                    --client-checkpoint-policy "${CLIENT_CHECKPOINT_POLICY:-last}" \
                    --fedprox-mu "${FEDPROX_MU:-${SERVER_FEDPROX_MU:-0.0}}" \
                    --fedbn-local-state "${fedbn_local_state}" \
                    --scaffold-server-control "${scaffold_server_control}" \
                    --scaffold-client-control "${scaffold_client_control}" \
                    --scaffold-lr "${SCAFFOLD_LR:-${LR0:-0.001}}"
                ;;
            prompt_free)
                python "${WROOT}/src/yoloe/train_prompt_free_mode.py" \
                    --data "${client_data_yaml}" --checkpoint "${current_weights}" \
                    --project "${OUTPUT_PROJECT_PATH}" --name "${output_name}" \
                    --epochs "${EPOCHS}" --batch "${BATCH_SIZE}" --imgsz "${IMG_SIZE}" \
                    --device 0 --workers "${WORKERS}" \
                    --optimizer "${OPTIMIZER:-AdamW}" --momentum "${MOMENTUM:-0.9}" \
                    --update-mode "${UPDATE_MODE:-full}" \
                    --lora-rank "${LORA_RANK:-8}" --lora-alpha "${LORA_ALPHA:-16}" \
                    --lora-dropout "${LORA_DROPOUT:-0.0}" --lora-target-modules "${LORA_TARGET_MODULES:-}" \
                    --lora-module-types "${LORA_MODULE_TYPES:-all}" \
                    --lora-seed "${LORA_SEED:-0}" --server-alg "${SERVER_ALG:-fedavg}" \
                    --client-id "${client_id}" --round "${round}" \
                    --client-checkpoint-policy "${CLIENT_CHECKPOINT_POLICY:-last}" \
                    --fedprox-mu "${FEDPROX_MU:-${SERVER_FEDPROX_MU:-0.0}}" \
                    --fedbn-local-state "${fedbn_local_state}" \
                    --scaffold-server-control "${scaffold_server_control}" \
                    --scaffold-client-control "${scaffold_client_control}" \
                    --scaffold-lr "${SCAFFOLD_LR:-${LR0:-0.001}}"
                ;;
            *)
                echo "Unsupported YOLOE_MODE: ${YOLOE_MODE}"
                exit 1
                ;;
        esac
    ) >"${log_file}" 2>&1
}

for round in $(seq "${START_ROUND}" "${TOTAL_ROUNDS}"); do
    echo ""
    echo "==================== ROUND ${round}/${TOTAL_ROUNDS} ===================="

    if [ "${round}" -eq 1 ]; then
        current_weights="${INITIAL_WEIGHTS}"
    else
        current_weights="${EXP_DIR}/aggregated_weights/global_round_$((round - 1)).pt"
    fi
    if [ ! -f "${current_weights}" ]; then
        echo "ERROR: Current weights not found: ${current_weights}"
        exit 1
    fi

    active=0
    pids=()
    for client_id in $(seq 1 "${CLIENT_NUM}"); do
        gpu_id=$(( (client_id - 1) % LOCAL_GPU_COUNT ))
        run_client "${round}" "${client_id}" "${current_weights}" "${gpu_id}" &
        pids+=("$!")
        active=$((active + 1))
        if [ "${active}" -ge "${LOCAL_PARALLEL_CLIENTS}" ]; then
            for pid in "${pids[@]}"; do
                wait "${pid}"
            done
            pids=()
            active=0
        fi
    done
    for pid in "${pids[@]}"; do
        wait "${pid}"
    done

    agg_log="${EXP_DIR}/fed_agg_logs/round_${round}.container.out"
    echo "[round ${round}] aggregating, log ${agg_log}"
    python "${WROOT}/src/server_aggregate.py" \
        --input-dir "${OUTPUT_PROJECT_PATH}" \
        --output-file "${EXP_DIR}/aggregated_weights/global_round_${round}.pt" \
        --template-checkpoint "${current_weights}" \
        --round "${round}" \
        --expected-clients "${CLIENT_NUM}" \
        --algorithm "${SERVER_ALG}" \
        --update-mode "${UPDATE_MODE:-full}" \
        --checkpoint-policy "${CLIENT_CHECKPOINT_POLICY:-last}" \
        --client-weight-mode "${CLIENT_WEIGHT_MODE:-examples}" \
        >"${agg_log}" 2>&1

    if [ ! -f "${EXP_DIR}/aggregated_weights/global_round_${round}.pt" ]; then
        echo "ERROR: Aggregated checkpoint missing after round ${round}"
        exit 1
    fi
    echo "Round ${round} aggregation completed."
done

echo "============================================================"
echo "YOLOE FL container experiment completed"
echo "Final checkpoint: ${EXP_DIR}/aggregated_weights/global_round_${TOTAL_ROUNDS}.pt"
echo "============================================================"
