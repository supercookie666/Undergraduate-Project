#!/usr/bin/env bash
#SBATCH --job-name=slg_o365e20_lvis
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

module purge
module load cuda/12.6 gcc/12.2

REPO=${GROUNDINGCLIP_REPO}
RUNTIME=${SLGROUND_RUNTIME}
ENV_PREFIX=${RUNTIME}/env
CHECKPOINT=${RUNTIME}/checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_minilvis.py

# Preserve the successful Cars and COCO results from the failed all-in-one job.
BASE_RESULT_ROOT=${RUNTIME}/work_dirs/o365e20_zeroshot_491231
OUT=${BASE_RESULT_ROOT}/minilvis_retry_npcompat
JOB_TMP=/tmp/slground_o365e20_lvis_${SLURM_JOB_ID}

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate "${ENV_PREFIX}"

export PYTHONNOUSERSITE=1
export NLTK_DATA=${RUNTIME}/nltk_data
export PYTHONPATH=${REPO}:${PYTHONPATH:-}
export TMPDIR=${JOB_TMP}
export TORCH_EXTENSIONS_DIR=${JOB_TMP}/torch-extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
CUDNN_LIB=$(python -c "import os, nvidia.cudnn; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))")
NVJIT_LIB=$(python -c "import os, nvidia.nvjitlink; print(os.path.join(os.path.dirname(nvidia.nvjitlink.__file__), 'lib'))")
export LD_LIBRARY_PATH=${TORCH_LIB}:${CUDNN_LIB}:${NVJIT_LIB}:${LD_LIBRARY_PATH:-}

mkdir -p "${REPO}/logs" "${OUT}" "${JOB_TMP}"
[[ -s "${CHECKPOINT}" ]] || { echo "Missing checkpoint: ${CHECKPOINT}" >&2; exit 2; }
[[ -s "${BASE_RESULT_ROOT}/cars_model189/console.log" ]] || { echo "Missing completed Cars log" >&2; exit 2; }
[[ -s "${BASE_RESULT_ROOT}/coco_val2017/console.log" ]] || { echo "Missing completed COCO log" >&2; exit 2; }

cd "${REPO}"
python tools/test_numpy_compat.py "${CONFIG}" "${CHECKPOINT}" --work-dir "${OUT}" \
    2>&1 | tee "${OUT}/console.log"

{
    echo "checkpoint=${CHECKPOINT}"
    echo "checkpoint_sha256=$(sha256sum "${CHECKPOINT}" | awk '{print $1}')"
    echo "cars_and_coco_source=${BASE_RESULT_ROOT}"
    echo "minilvis_source=${OUT}"
    echo
    for item in \
        "cars_model189:${BASE_RESULT_ROOT}/cars_model189/console.log" \
        "coco_val2017:${BASE_RESULT_ROOT}/coco_val2017/console.log" \
        "minilvis:${OUT}/console.log"; do
        name=${item%%:*}
        log=${item#*:}
        echo "===== ${name} ====="
        grep -E "bbox_mAP_copypaste|coco/bbox_mAP:|lvis.*bbox_mAP|Average Precision|mAP" \
            "${log}" | tail -40 || true
        echo
    done
} | tee "${BASE_RESULT_ROOT}/metrics_summary_final.txt"

rm -rf "${JOB_TMP}"
echo "MINILVIS_RETRY_COMPLETE=${OUT}"
echo "FINAL_SUMMARY=${BASE_RESULT_ROOT}/metrics_summary_final.txt"
