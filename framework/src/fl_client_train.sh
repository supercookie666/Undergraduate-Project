#!/bin/bash

set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <EXP_DIR> <ROUND> <CURRENT_WEIGHTS>"
    exit 1
fi

EXP_DIR="$1"
ROUND="$2"
CURRENT_WEIGHTS="$3"

: "${WROOT:?WROOT is required}"
: "${DATASET_NAME:?DATASET_NAME is required}"
: "${CLIENT_NUM:?CLIENT_NUM is required}"
: "${FED_DATA_DIR:?FED_DATA_DIR is required}"
: "${SLURM_ACCOUNT:?SLURM_ACCOUNT is required}"
: "${SLURM_PARTITION:?SLURM_PARTITION is required}"
: "${CLIENT_GPUS:?CLIENT_GPUS is required}"
: "${CLIENT_CPUS:?CLIENT_CPUS is required}"

EXP_ID="$(basename "${EXP_DIR}")"
OUTPUT_PROJECT_PATH="${EXP_DIR}/client_outputs/${EXP_ID}"

for client_id in $(seq 1 "${CLIENT_NUM}"); do
    client_data_yaml="${FED_DATA_DIR}/${DATASET_NAME}_${CLIENT_NUM}/c${client_id}.yaml"
    output_name="r${ROUND}_c${client_id}"
    log_out="${EXP_DIR}/slurm_logs/client_${client_id}_round_${ROUND}.out"
    log_err="${EXP_DIR}/slurm_logs/client_${client_id}_round_${ROUND}.err"
    fedbn_local_state=""
    scaffold_server_control="${EXP_DIR}/aggregated_weights/scaffold_server_control.pt"
    scaffold_client_control="${EXP_DIR}/aggregated_weights/scaffold_client_controls/client_${client_id}.pt"

    if [ "${ROUND}" -gt 1 ]; then
        prev_round=$((ROUND - 1))
        candidate_bn_state="${OUTPUT_PROJECT_PATH}/r${prev_round}_c${client_id}/weights/fedbn_state.pt"
        if [ -f "${candidate_bn_state}" ]; then
            fedbn_local_state="${candidate_bn_state}"
        fi
    fi

    sbatch \
        --export=ALL \
        --job-name="yoloe_c${client_id}_r${ROUND}" \
        --output="${log_out}" \
        --error="${log_err}" \
        --chdir="${WROOT}" \
        --nodes=1 \
        --ntasks-per-node=1 \
        --gpus-per-node="${CLIENT_GPUS}" \
        --cpus-per-task="${CLIENT_CPUS}" \
        --partition="${SLURM_PARTITION}" \
        --account="${SLURM_ACCOUNT}" \
        "${WROOT}/src/client_train.sb" \
        "${WROOT}/src/client_train_yoloe.sh" \
        --client-id "${client_id}" \
        --round "${ROUND}" \
        --data-yaml "${client_data_yaml}" \
        --weights-in "${CURRENT_WEIGHTS}" \
        --project-out "${OUTPUT_PROJECT_PATH}" \
        --name-out "${output_name}" \
        --fedbn-local-state "${fedbn_local_state}" \
        --scaffold-server-control "${scaffold_server_control}" \
        --scaffold-client-control "${scaffold_client_control}"
done
