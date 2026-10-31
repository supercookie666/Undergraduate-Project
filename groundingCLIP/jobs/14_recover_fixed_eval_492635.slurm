#!/usr/bin/env bash
#SBATCH --job-name=slg_eval492635
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

module purge
module load cuda/12.6 gcc/12.2

REPO=${GROUNDINGCLIP_REPO}
RUNTIME=${SLGROUND_RUNTIME}
ENV_PREFIX=${RUNTIME}/env
RESULT_ROOT=${GD_RUNS}/central_fullft_o365e20_model189_20e_492635
PROTECTED=${RESULT_ROOT}/protected_checkpoints
ZERO_SUMMARY=${RUNTIME}/work_dirs/o365e20_zeroshot_491231/metrics_summary_final.txt
JOB_TMP=/tmp/slground_recover_eval_${SLURM_JOB_ID}

CAR_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_cars_model189.py
COCO_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_coco.py
MINILVIS_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_minilvis.py

declare -A CHECKPOINTS
CHECKPOINTS[6]=${PROTECTED}/epoch_6.pth
CHECKPOINTS[10]=${PROTECTED}/epoch_10.pth
CHECKPOINTS[15]=${RESULT_ROOT}/epoch_15.pth
CHECKPOINTS[18]=${RESULT_ROOT}/epoch_18.pth
CHECKPOINTS[20]=${RESULT_ROOT}/epoch_20.pth
EPOCHS=(6 10 15 18 20)

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate "${ENV_PREFIX}"

export PYTHONNOUSERSITE=1
export NLTK_DATA=${RUNTIME}/nltk_data
export PYTHONPATH=${REPO}:${PYTHONPATH:-}
export TMPDIR=${JOB_TMP}
export TORCH_EXTENSIONS_DIR=${JOB_TMP}/torch-extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR=${RESULT_ROOT}/wandb_recovery_${SLURM_JOB_ID}
export WANDB_CACHE_DIR=${JOB_TMP}/wandb-cache
export WANDB_MODE=online
export WANDB_INIT_TIMEOUT=300

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
CUDNN_LIB=$(python -c "import os, nvidia.cudnn; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))")
NVJIT_LIB=$(python -c "import os, nvidia.nvjitlink; print(os.path.join(os.path.dirname(nvidia.nvjitlink.__file__), 'lib'))")
export LD_LIBRARY_PATH=${TORCH_LIB}:${CUDNN_LIB}:${NVJIT_LIB}:${LD_LIBRARY_PATH:-}

mkdir -p "${REPO}/logs" "${JOB_TMP}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}"
trap 'rm -rf "${JOB_TMP}"' EXIT

cd "${REPO}"

echo "===== RECOVERY EVALUATION PREFLIGHT ====="
for required in \
    "${CAR_CONFIG}" \
    "${COCO_CONFIG}" \
    "${MINILVIS_CONFIG}" \
    "${ZERO_SUMMARY}" \
    "${REPO}/tools/test.py" \
    "${REPO}/tools/test_numpy_compat.py" \
    "${REPO}/tools/collect_central_fullft_metrics.py"; do
    [[ -s "${required}" ]] || { echo "Missing required file: ${required}" >&2; exit 2; }
done
for epoch in "${EPOCHS[@]}"; do
    [[ -s "${CHECKPOINTS[$epoch]}" ]] || {
        echo "Missing checkpoint for epoch ${epoch}: ${CHECKPOINTS[$epoch]}" >&2
        exit 2
    }
done

free_kib=$(df -Pk "${RESULT_ROOT}" | awk 'NR==2 {print $4}')
(( free_kib >= 2 * 1024 * 1024 )) || {
    echo "Less than 2 GiB free on result filesystem" >&2
    exit 2
}
echo "checkpoint_count=${#EPOCHS[@]}"
echo "free_gib=$((free_kib / 1024 / 1024))"

validate_log() {
    local log_path=$1
    python - "${log_path}" <<'PY'
from pathlib import Path
import sys
from tools.collect_central_fullft_metrics import parse_log

path = Path(sys.argv[1])
print(path, parse_log(path))
PY
}

run_eval() {
    local output_dir=$1
    shift
    mkdir -p "${output_dir}"
    if [[ -s "${output_dir}/.done" ]] && validate_log "${output_dir}/console.log"; then
        echo "SKIP completed evaluation: ${output_dir}"
        return 0
    fi
    rm -f "${output_dir}/.done"
    "$@" 2>&1 | tee "${output_dir}/console.log"
    validate_log "${output_dir}/console.log"
    printf 'completed_at=%s\n' "$(date --iso-8601=seconds)" > "${output_dir}/.done"
}

echo "===== EVALUATE PRESERVED CHECKPOINTS ====="
for epoch in "${EPOCHS[@]}"; do
    checkpoint=${CHECKPOINTS[$epoch]}
    eval_root=${RESULT_ROOT}/fixed_epoch_eval/epoch_${epoch}
    echo "===== EPOCH ${epoch}: CARS MODEL-189 ====="
    run_eval "${eval_root}/cars_model189" \
        python tools/test.py "${CAR_CONFIG}" "${checkpoint}" \
        --work-dir "${eval_root}/cars_model189"

    echo "===== EPOCH ${epoch}: COCO VAL2017 ====="
    run_eval "${eval_root}/coco_val2017" \
        python tools/test.py "${COCO_CONFIG}" "${checkpoint}" \
        --work-dir "${eval_root}/coco_val2017"

    echo "===== EPOCH ${epoch}: MINILVIS ====="
    run_eval "${eval_root}/minilvis" \
        python tools/test_numpy_compat.py "${MINILVIS_CONFIG}" "${checkpoint}" \
        --work-dir "${eval_root}/minilvis"
done

echo "===== COLLECT CURVES AND RESUME ORIGINAL WANDB RUN ====="
python tools/collect_central_fullft_metrics.py \
    --result-root "${RESULT_ROOT}" \
    --zero-summary "${ZERO_SUMMARY}" \
    --epochs "${EPOCHS[@]}" \
    --wandb-project slground_stanford_central \
    --wandb-run-id slg-cf20-492635 \
    --wandb-run-name Central_FullFT_Model189_20e_492635 \
    2>&1 | tee "${RESULT_ROOT}/collect_metrics_recovery.log"

{
    echo "recovery_job_id=${SLURM_JOB_ID}"
    echo "source_training_job=492635"
    echo "evaluation_epochs=0,6,10,15,18,20"
    echo "epoch_6_is_the_preserved_nearest_available_checkpoint_to_deleted_epoch_5"
    echo
    cat "${RESULT_ROOT}/fixed_epoch_metrics.csv"
} | tee "${RESULT_ROOT}/RECOVERY_EVAL_SUMMARY.txt"

echo "RECOVERY_EVALUATION_COMPLETE=${RESULT_ROOT}"
echo "SUMMARY=${RESULT_ROOT}/RECOVERY_EVAL_SUMMARY.txt"
