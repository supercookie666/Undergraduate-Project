#!/bin/bash

set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <EXP_DIR> <ROUND> <CURRENT_WEIGHTS> [--dependency <job_ids>] [--wait]"
    exit 1
fi

EXP_DIR="$1"
ROUND="$2"
CURRENT_WEIGHTS="$3"
shift 3

DEPENDENCY=""
WAIT_FLAG=""

while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --dependency) DEPENDENCY="$2"; shift 2 ;;
        --wait) WAIT_FLAG="--wait"; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

: "${WROOT:?WROOT is required}"
: "${SLURM_ACCOUNT:?SLURM_ACCOUNT is required}"
: "${SLURM_PARTITION:?SLURM_PARTITION is required}"
: "${SERVER_GPUS:?SERVER_GPUS is required}"
: "${SERVER_CPUS:?SERVER_CPUS is required}"
: "${CLIENT_NUM:?CLIENT_NUM is required}"
: "${SERVER_ALG:?SERVER_ALG is required}"
: "${SIF_PATH:?SIF_PATH is required}"

EXP_ID="$(basename "${EXP_DIR}")"
input_dir="${EXP_DIR}/client_outputs/${EXP_ID}"
output_file="${EXP_DIR}/aggregated_weights/global_round_${ROUND}.pt"
log_out="${EXP_DIR}/fed_agg_logs/round_${ROUND}.out"
log_err="${EXP_DIR}/fed_agg_logs/round_${ROUND}.err"

SBATCH_CMD=(
    sbatch
    --export=ALL
    --job-name="yoloe_agg_r${ROUND}"
    --output="${log_out}"
    --error="${log_err}"
    --chdir="${WROOT}"
    --nodes=1
    --ntasks-per-node=1
    --cpus-per-task="${SERVER_CPUS}"
    --partition="${SLURM_PARTITION}"
    --account="${SLURM_ACCOUNT}"
)

if [ "${SERVER_GPUS}" != "0" ]; then
    SBATCH_CMD+=(--gpus-per-node="${SERVER_GPUS}")
fi

if [ -n "${DEPENDENCY}" ]; then
    SBATCH_CMD+=(--dependency="afterok:${DEPENDENCY}")
fi
if [ -n "${WAIT_FLAG}" ]; then
    SBATCH_CMD+=("${WAIT_FLAG}")
fi

SBATCH_CMD+=(
    "${WROOT}/src/server_aggregate.sb"
    --input-dir "${input_dir}"
    --output-file "${output_file}"
    --template-checkpoint "${CURRENT_WEIGHTS}"
    --round "${ROUND}"
    --expected-clients "${CLIENT_NUM}"
    --algorithm "${SERVER_ALG}"
    --update-mode "${UPDATE_MODE:-full}"
    --checkpoint-policy "${CLIENT_CHECKPOINT_POLICY:-last}"
    --client-weight-mode "${CLIENT_WEIGHT_MODE:-examples}"
)

echo "${SBATCH_CMD[@]}"
"${SBATCH_CMD[@]}"
