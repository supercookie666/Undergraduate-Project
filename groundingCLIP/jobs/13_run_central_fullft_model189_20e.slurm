#!/usr/bin/env bash
#SBATCH --job-name=slg_cf20_m189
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
CONFIG=${REPO}/configs/nano4/central_fullft_o365e20_model189_20e.py
PRETRAIN=${RUNTIME}/checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
ZERO_SUMMARY=${RUNTIME}/work_dirs/o365e20_zeroshot_491231/metrics_summary_final.txt
OUTPUT_PARENT=${GD_RUNS}
OUT=${OUTPUT_PARENT}/central_fullft_o365e20_model189_20e_${SLURM_JOB_ID}
JOB_TMP=/tmp/slground_cf20_${SLURM_JOB_ID}

CAR_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_cars_model189.py
COCO_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_coco.py
MINILVIS_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_minilvis.py

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate "${ENV_PREFIX}"

export PYTHONNOUSERSITE=1
export NLTK_DATA=${RUNTIME}/nltk_data
export PYTHONPATH=${REPO}:${PYTHONPATH:-}
export TMPDIR=${JOB_TMP}
export TORCH_EXTENSIONS_DIR=${JOB_TMP}/torch-extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR=${OUT}/wandb
export WANDB_CACHE_DIR=${JOB_TMP}/wandb-cache
export WANDB_MODE=online
export WANDB_INIT_TIMEOUT=300
export SLGROUND_WANDB_RUN_ID=slg-cf20-${SLURM_JOB_ID}
export SLGROUND_WANDB_RUN_NAME=Central_FullFT_Model189_20e_${SLURM_JOB_ID}
export WANDB_RUN_ID=${SLGROUND_WANDB_RUN_ID}
export WANDB_RESUME=allow

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
CUDNN_LIB=$(python -c "import os, nvidia.cudnn; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))")
NVJIT_LIB=$(python -c "import os, nvidia.nvjitlink; print(os.path.join(os.path.dirname(nvidia.nvjitlink.__file__), 'lib'))")
export LD_LIBRARY_PATH=${TORCH_LIB}:${CUDNN_LIB}:${NVJIT_LIB}:${LD_LIBRARY_PATH:-}

mkdir -p "${REPO}/logs" "${OUTPUT_PARENT}" "${OUT}" "${JOB_TMP}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}"
trap 'rm -rf "${JOB_TMP}"' EXIT

[[ -s "${PRETRAIN}" ]] || { echo "Missing pretrained checkpoint: ${PRETRAIN}" >&2; exit 2; }
[[ -s "${ZERO_SUMMARY}" ]] || { echo "Missing epoch-0 summary: ${ZERO_SUMMARY}" >&2; exit 2; }

cd "${REPO}"

echo "===== FAIL-FAST PREFLIGHT (NO GPU COMPUTE) ====="
python tools/preflight_central_fullft.py \
    --repo "${REPO}" \
    --runtime "${RUNTIME}" \
    --output-parent "${OUTPUT_PARENT}" \
    --min-free-gb 14 \
    2>&1 | tee "${OUT}/preflight.log"

echo "===== TRAIN CENTRAL FULL-FT 20 EPOCHS (FP32; AMP DISABLED) ====="
# Do not pass --amp here.  This GroundingDINO/SL-Ground loss path produced
# -Inf GIoU losses under FP16 autocast on Nano4; the H200 has ample memory for
# the intended batch size in full precision.
python tools/train.py "${CONFIG}" --work-dir "${OUT}" \
    2>&1 | tee "${OUT}/train_console.log"

echo "===== FIXED-CHECKPOINT EVALUATION ====="
for epoch in 5 10 15 20; do
    checkpoint=${OUT}/epoch_${epoch}.pth
    [[ -s "${checkpoint}" ]] || {
        echo "Missing required epoch checkpoint: ${checkpoint}" >&2
        exit 3
    }

    eval_root=${OUT}/fixed_epoch_eval/epoch_${epoch}
    mkdir -p \
        "${eval_root}/cars_model189" \
        "${eval_root}/coco_val2017" \
        "${eval_root}/minilvis"

    echo "===== EPOCH ${epoch}: CARS MODEL-189 ====="
    python tools/test.py "${CAR_CONFIG}" "${checkpoint}" \
        --work-dir "${eval_root}/cars_model189" \
        2>&1 | tee "${eval_root}/cars_model189/console.log"

    echo "===== EPOCH ${epoch}: COCO VAL2017 ====="
    python tools/test.py "${COCO_CONFIG}" "${checkpoint}" \
        --work-dir "${eval_root}/coco_val2017" \
        2>&1 | tee "${eval_root}/coco_val2017/console.log"

    echo "===== EPOCH ${epoch}: MINILVIS ====="
    python tools/test_numpy_compat.py "${MINILVIS_CONFIG}" "${checkpoint}" \
        --work-dir "${eval_root}/minilvis" \
        2>&1 | tee "${eval_root}/minilvis/console.log"
done

echo "===== COLLECT CURVES AND SYNC WANDB ====="
python tools/collect_central_fullft_metrics.py \
    --result-root "${OUT}" \
    --zero-summary "${ZERO_SUMMARY}" \
    --epochs 5 10 15 20 \
    --wandb-project slground_stanford_central \
    --wandb-run-id "${SLGROUND_WANDB_RUN_ID}" \
    --wandb-run-name "${SLGROUND_WANDB_RUN_NAME}" \
    2>&1 | tee "${OUT}/collect_metrics.log"

{
    echo "pretrained_checkpoint=${PRETRAIN}"
    echo "pretrained_sha256=$(sha256sum "${PRETRAIN}" | awk '{print $1}')"
    echo "result_root=${OUT}"
    echo "wandb_project=slground_stanford_central"
    echo "wandb_run_id=${SLGROUND_WANDB_RUN_ID}"
    echo "training_epochs=20"
    echo "fixed_eval_epochs=0,5,10,15,20"
    echo
    cat "${OUT}/fixed_epoch_metrics.csv"
} | tee "${OUT}/EXPERIMENT_SUMMARY.txt"

# Retain the final model and the validation-selected best model.  Intermediate
# checkpoints have already been evaluated and summarized above.
for epoch in 5 10 15; do
    rm -f "${OUT}/epoch_${epoch}.pth"
done

echo "CENTRAL_FULLFT_COMPLETE=${OUT}"
echo "SUMMARY=${OUT}/EXPERIMENT_SUMMARY.txt"
