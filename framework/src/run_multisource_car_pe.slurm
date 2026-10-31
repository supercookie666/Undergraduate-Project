#!/usr/bin/env bash
#SBATCH --job-name=yoloe_ms_car
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --gpus-per-node=3
#SBATCH --cpus-per-task=12
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

WROOT="${YOLOE_FRAMEWORK_ROOT}"
source "${WROOT}/conf/multisource_car_pe.env"

EXP_ID="${EXP_ID:-yoloe_ms_car_pe_3c6r_job${SLURM_JOB_ID}}"
EXP_DIR="${EXP_ROOT}/${EXP_ID}"
CLIENT_OUTPUTS="${EXP_DIR}/client_outputs"
GLOBAL_DIR="${EXP_DIR}/global_weights"
EVAL_DIR="${EXP_DIR}/bdd_eval"

export WROOT YOLOE_DIR EXP_ID EXP_DIR
export TMPDIR="${WORK_ROOT}/tmp/yoloe_ms_car_${SLURM_JOB_ID}"
if [[ -e "${EXP_DIR}" ]]; then
    echo "Refusing to mix results with an existing experiment: ${EXP_DIR}" >&2
    exit 1
fi
mkdir -p "${WROOT}/logs" "${CLIENT_OUTPUTS}" "${GLOBAL_DIR}" "${EVAL_DIR}" "${TMPDIR}"

test -f "${DATA_ROOT}/summary.json"
test -f "${DATA_ROOT}/city.yaml"
test -f "${DATA_ROOT}/kitti.yaml"
test -f "${DATA_ROOT}/sim10k.yaml"
test -f "${DATA_ROOT}/bdd.yaml"
test -f "${INITIAL_WEIGHTS}"

cp "${WROOT}/conf/multisource_car_pe.env" "${EXP_DIR}/experiment.env"
cp "${DATA_ROOT}/summary.json" "${EXP_DIR}/dataset_summary.json"

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe
export PYTHONPATH="${YOLOE_DIR}:${WROOT}/src:${PYTHONPATH:-}"
export WANDB_GROUP="${EXP_ID}"

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "exp_id=${EXP_ID}"
echo "exp_dir=${EXP_DIR}"
echo "wandb_project=${WANDB_PROJECT}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Exact car-only zero-shot control under the same one-class evaluation protocol.
cd "${YOLOE_DIR}"
srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=12 --mem="${STEP_MEMORY}" \
    python "${WROOT}/src/eval_multisource_car_bdd.py" \
        --checkpoint "${INITIAL_WEIGHTS}" \
        --data "${DATA_ROOT}/bdd.yaml" \
        --mode zero-shot \
        --project "${EVAL_DIR}" \
        --name zero_shot_car \
        --device 0 \
        --batch 32 \
        --imgsz "${IMG_SIZE}" \
        --workers "${WORKERS}" \
        --wandb-project "${WANDB_PROJECT}" \
        --wandb-group "${EXP_ID}"

CURRENT_WEIGHTS="${INITIAL_WEIGHTS}"
DOMAINS=(city kitti sim10k)

for ROUND in $(seq 1 "${TOTAL_ROUNDS}"); do
    echo "================ ROUND ${ROUND}/${TOTAL_ROUNDS} ================"
    pids=()
    for index in 0 1 2; do
        CLIENT_ID=$((index + 1))
        DOMAIN="${DOMAINS[$index]}"
        DATA_YAML="${DATA_ROOT}/${DOMAIN}.yaml"
        NAME_OUT="r${ROUND}_c${CLIENT_ID}"
        (
            export DOMAIN CLIENT_ID ROUND DATA_YAML
            export WEIGHTS_IN="${CURRENT_WEIGHTS}"
            export PROJECT_OUT="${CLIENT_OUTPUTS}"
            export NAME_OUT
            # --exact + a step-level GRES prevents this client from inheriting
            # all three GPUs in the parent allocation. CUDA_VISIBLE_DEVICES
            # maps its assigned GPU to device 0 inside the client process.
            srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=12 --mem="${STEP_MEMORY}" \
                bash "${WROOT}/src/run_multisource_car_client.sh"
        ) &
        pids+=("$!")
    done

    for pid in "${pids[@]}"; do
        wait "${pid}"
    done

    NEXT_WEIGHTS="${GLOBAL_DIR}/global_round_${ROUND}.pt"
    cd "${WROOT}"
    python "${WROOT}/src/server_aggregate.py" \
        --input-dir "${CLIENT_OUTPUTS}" \
        --output-file "${NEXT_WEIGHTS}" \
        --template-checkpoint "${CURRENT_WEIGHTS}" \
        --round "${ROUND}" \
        --expected-clients "${CLIENT_NUM}" \
        --algorithm "${SERVER_ALG}" \
        --update-mode "${UPDATE_MODE}" \
        --checkpoint-policy "${CLIENT_CHECKPOINT_POLICY}" \
        --client-weight-mode "${CLIENT_WEIGHT_MODE}"

    python "${WROOT}/src/log_aggregation_wandb.py" \
        --metrics "${GLOBAL_DIR}/round_${ROUND}_metrics.json" \
        --project "${WANDB_PROJECT}" \
        --group "${EXP_ID}"
    CURRENT_WEIGHTS="${NEXT_WEIGHTS}"
done

# BDD is evaluated only after the fixed final round and is never used for model selection.
cd "${YOLOE_DIR}"
srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=12 --mem="${STEP_MEMORY}" \
    python "${WROOT}/src/eval_multisource_car_bdd.py" \
        --checkpoint "${CURRENT_WEIGHTS}" \
        --data "${DATA_ROOT}/bdd.yaml" \
        --mode trained \
        --project "${EVAL_DIR}" \
        --name "global_round_${TOTAL_ROUNDS}_bdd_car" \
        --device 0 \
        --batch 32 \
        --imgsz "${IMG_SIZE}" \
        --workers "${WORKERS}" \
        --wandb-project "${WANDB_PROJECT}" \
        --wandb-group "${EXP_ID}" \
        --baseline-summary "${EVAL_DIR}/zero_shot_car/summary.json"

echo "MULTISOURCE_CAR_FL_COMPLETE"
echo "results=${EXP_DIR}"
