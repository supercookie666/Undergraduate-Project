#!/usr/bin/env bash
#SBATCH --job-name=slg_ospr_eval
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Recovery job for training job 494996.  It does not train and does not create
# another checkpoint.  It validates only the Cars-best epoch-19 weights,
# evaluates retention once, and completes the result summary and W&B logs.
set -Eeuo pipefail

module purge
module load cuda/12.6 gcc/12.2

REPO=${GROUNDINGCLIP_REPO}
RUNTIME=${SLGROUND_RUNTIME}
ENV_PREFIX=${RUNTIME}/env
RESULT_ROOT=${GD_RUNS}/central_osp_gcv2_o365e20_model189_20e_494996
PRETRAIN=${RUNTIME}/checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
BEST_CHECKPOINT=${RESULT_ROOT}/best_coco_bbox_mAP_epoch_19.pth
BEST_EPOCH=19
ZERO_SUMMARY=${RUNTIME}/work_dirs/o365e20_zeroshot_491231/metrics_summary_final.txt
COCO_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_coco.py
MINILVIS_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_minilvis.py
JOB_TMP=/tmp/slground_osp_recover_494996_${SLURM_JOB_ID}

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
export SLGROUND_WANDB_RUN_ID=slg-ospgcv2-494996
export SLGROUND_WANDB_RUN_NAME=Central_OSP_GCv2_Model189_20e_494996
export WANDB_RUN_ID=${SLGROUND_WANDB_RUN_ID}
export WANDB_RESUME=allow

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
CUDNN_LIB=$(python -c "import os, nvidia.cudnn; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))")
NVJIT_LIB=$(python -c "import os, nvidia.nvjitlink; print(os.path.join(os.path.dirname(nvidia.nvjitlink.__file__), 'lib'))")
export LD_LIBRARY_PATH=${TORCH_LIB}:${CUDNN_LIB}:${NVJIT_LIB}:${LD_LIBRARY_PATH:-}

mkdir -p "${REPO}/logs" "${JOB_TMP}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}"
trap 'rm -rf "${JOB_TMP}"' EXIT
cd "${REPO}"

echo "===== RECOVERY PREFLIGHT: NO TRAINING ====="
for required in \
    "${PRETRAIN}" \
    "${BEST_CHECKPOINT}" \
    "${ZERO_SUMMARY}" \
    "${COCO_CONFIG}" \
    "${MINILVIS_CONFIG}" \
    "${REPO}/tools/test.py" \
    "${REPO}/tools/test_numpy_compat.py" \
    "${REPO}/tools/collect_central_osp_metrics.py"; do
    [[ -s "${required}" ]] || {
        echo "Missing required file: ${required}" >&2
        exit 2
    }
done

# The recovery writes only evaluation logs/metrics.  It never copies weights.
free_kib=$(df -Pk "${RESULT_ROOT}" | awk 'NR==2 {print $4}')
(( free_kib >= 2 * 1024 * 1024 )) || {
    echo "Less than 2 GiB free on result filesystem" >&2
    exit 2
}
echo "result_root=${RESULT_ROOT}"
echo "free_gib=$((free_kib / 1024 / 1024))"

echo "===== CHECKPOINT STRUCTURE ====="
python - "${PRETRAIN}" "${BEST_CHECKPOINT}" <<'PY'
from pathlib import Path
import sys
import torch


def state(path):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    values = payload.get('state_dict', payload.get('model', payload))
    return {
        key.removeprefix('module.'): value
        for key, value in values.items()
        if torch.is_tensor(value)
    }


reference = state(Path(sys.argv[1]))
for raw_path in sys.argv[2:]:
    path = Path(raw_path)
    candidate = state(path)
    leaked = [key for key in candidate if '_osp_' in key or 'teacher' in key]
    if leaked:
        raise RuntimeError(f'Training-only OSP state leaked into {path}: {leaked[:5]}')
    if set(candidate) != set(reference):
        raise RuntimeError(
            f'Checkpoint key mismatch for {path}: '
            f'missing={sorted(set(reference)-set(candidate))[:10]}, '
            f'extra={sorted(set(candidate)-set(reference))[:10]}')
    changed = {
        key for key in reference
        if tuple(reference[key].shape) != tuple(candidate[key].shape)
    }
    allowed = {'dn_query_generator.label_embedding.weight'}
    if changed != allowed:
        raise RuntimeError(f'Unexpected shape changes for {path}: {sorted(changed)}')
    key = next(iter(allowed))
    if (tuple(reference[key].shape), tuple(candidate[key].shape)) != (
            (365, 256), (189, 256)):
        raise RuntimeError(
            f'Unexpected DN shape for {path}: '
            f'{tuple(reference[key].shape)} -> {tuple(candidate[key].shape)}')
    print('ORDINARY_CHECKPOINT=PASS', path, 'tensors=', len(candidate),
          'training_only_dn_shape=(365,256)->(189,256)')
PY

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

evaluate_retention() {
    local tag=$1
    local checkpoint=$2
    local eval_root=${RESULT_ROOT}/retention_eval/${tag}
    echo "===== ${tag}: COCO VAL2017 ====="
    run_eval "${eval_root}/coco_val2017" \
        python tools/test.py "${COCO_CONFIG}" "${checkpoint}" \
        --work-dir "${eval_root}/coco_val2017"
    echo "===== ${tag}: MINILVIS ====="
    run_eval "${eval_root}/minilvis" \
        python tools/test_numpy_compat.py \
        "${MINILVIS_CONFIG}" "${checkpoint}" \
        --work-dir "${eval_root}/minilvis"
}

evaluate_retention best_car_epoch19 "${BEST_CHECKPOINT}"

echo "===== COLLECT CURVE AND RETENTION ENDPOINTS ====="
python tools/collect_central_osp_metrics.py \
    --result-root "${RESULT_ROOT}" \
    --zero-summary "${ZERO_SUMMARY}" \
    --final-epoch 19 \
    --best-epoch "${BEST_EPOCH}" \
    --final-eval-tag best_car_epoch19 \
    --best-eval-tag best_car_epoch19 \
    --single-best-only \
    --wandb-project slground_stanford_central_osp \
    --wandb-run-id "${SLGROUND_WANDB_RUN_ID}" \
    --wandb-run-name "${SLGROUND_WANDB_RUN_NAME}" \
    2>&1 | tee "${RESULT_ROOT}/collect_metrics.log"

{
    echo "method=Central-OSP-GC-v2"
    echo "training_job=494996"
    echo "training_status=completed; original job failed only in stale shape verifier"
    echo "result_root=${RESULT_ROOT}"
    echo "best_cars_epoch=${BEST_EPOCH}"
    echo "best_cars_checkpoint=${BEST_CHECKPOINT}"
    echo "retention_evaluated_only_at=best_cars_epoch19"
    echo "COCO_or_miniLVIS_used_for_training_or_selection=false"
    echo
    cat "${RESULT_ROOT}/central_osp_checkpoint_metrics.csv"
} | tee "${RESULT_ROOT}/EXPERIMENT_SUMMARY.txt"

echo "CENTRAL_OSP_RECOVERY_COMPLETE=${RESULT_ROOT}"
echo "SUMMARY=${RESULT_ROOT}/EXPERIMENT_SUMMARY.txt"
