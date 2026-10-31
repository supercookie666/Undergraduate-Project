#!/usr/bin/env bash
#SBATCH --job-name=slg_ospgcv2_m189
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
CONFIG=${REPO}/configs/nano4/central_osp_o365e20_model189_20e.py
PRETRAIN=${RUNTIME}/checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
ZERO_SUMMARY=${RUNTIME}/work_dirs/o365e20_zeroshot_491231/metrics_summary_final.txt
OUTPUT_PARENT=${GD_RUNS}
OUT=${OUTPUT_PARENT}/central_osp_gcv2_o365e20_model189_20e_${SLURM_JOB_ID}
JOB_TMP=/tmp/slground_ospgcv2_${SLURM_JOB_ID}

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
export SLGROUND_WANDB_RUN_ID=slg-ospgcv2-${SLURM_JOB_ID}
export SLGROUND_WANDB_RUN_NAME=Central_OSP_GCv2_Model189_20e_${SLURM_JOB_ID}
export WANDB_RUN_ID=${SLGROUND_WANDB_RUN_ID}
export WANDB_RESUME=allow

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
CUDNN_LIB=$(python -c "import os, nvidia.cudnn; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))")
NVJIT_LIB=$(python -c "import os, nvidia.nvjitlink; print(os.path.join(os.path.dirname(nvidia.nvjitlink.__file__), 'lib'))")
export LD_LIBRARY_PATH=${TORCH_LIB}:${CUDNN_LIB}:${NVJIT_LIB}:${LD_LIBRARY_PATH:-}

mkdir -p \
    "${REPO}/logs" \
    "${OUTPUT_PARENT}" \
    "${OUT}" \
    "${JOB_TMP}" \
    "${WANDB_DIR}" \
    "${WANDB_CACHE_DIR}"
trap 'rm -rf "${JOB_TMP}"' EXIT

cd "${REPO}"

echo "===== CENTRAL OSP PREFLIGHT ====="
for required in \
    "${CONFIG}" \
    "${PRETRAIN}" \
    "${ZERO_SUMMARY}" \
    "${COCO_CONFIG}" \
    "${MINILVIS_CONFIG}" \
    "${REPO}/mmdet/models/detectors/grounding_dino_independent_no_text_self_attention_osp.py" \
    "${REPO}/tools/preflight_central_fullft.py" \
    "${REPO}/tools/test.py" \
    "${REPO}/tools/test_numpy_compat.py" \
    "${REPO}/tools/collect_central_osp_metrics.py"; do
    [[ -s "${required}" ]] || {
        echo "Missing required file: ${required}" >&2
        exit 2
    }
done

python -m py_compile \
    mmdet/models/detectors/grounding_dino_independent_no_text_self_attention_osp.py \
    tools/collect_central_osp_metrics.py
bash -n "${BASH_SOURCE[0]}"
python - "${CONFIG}" <<'PY'
import sys
from mmengine.config import Config

cfg = Config.fromfile(sys.argv[1])
osp = cfg.model.osp_cfg
expected = {
    'target_ratio_start': 0.02,
    'target_ratio': 0.20,
    'ratio_ramp_steps': 4000,
    'lambda_max': 1.0e12,
    'ratio_ceiling': 0.35,
    'epsilon': 1.0e-12,
    'freeze_regression_head': False,
    'freeze_classification_calibration': False,
}
for key, value in expected.items():
    if osp[key] != value:
        raise RuntimeError(f'Stale OSP config: {key}={osp[key]!r}, expected {value!r}')
print('CENTRAL_OSP_GCV2_CONFIG=PASS', dict(osp))
PY
python tools/preflight_central_fullft.py \
    --repo "${REPO}" \
    --runtime "${RUNTIME}" \
    --output-parent "${OUTPUT_PARENT}" \
    --min-free-gb 14 \
    2>&1 | tee "${OUT}/preflight.log"

python - <<'PY'
import torch
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
print('CENTRAL_OSP_CUDA=PASS', torch.cuda.get_device_name(0))
PY

echo "===== TRAIN CENTRAL OSP 20 EPOCHS (FP32; AMP DISABLED) ====="
# FP16 autocast is intentionally disabled.  The same SL-Ground loss path
# previously produced -Inf GIoU from its first iteration under AMP.
python tools/train.py "${CONFIG}" --work-dir "${OUT}" \
    2>&1 | tee "${OUT}/train_console.log"

FINAL_CHECKPOINT=${OUT}/epoch_20.pth
[[ -s "${FINAL_CHECKPOINT}" ]] || {
    echo "Missing final checkpoint: ${FINAL_CHECKPOINT}" >&2
    exit 3
}

mapfile -t BEST_CHECKPOINTS < <(
    find "${OUT}" -maxdepth 1 -type f \
        -name 'best_coco_bbox_mAP_epoch_*.pth' -print | sort
)
if [[ ${#BEST_CHECKPOINTS[@]} -ne 1 ]]; then
    echo "Expected one Cars-best checkpoint, found ${#BEST_CHECKPOINTS[@]}" >&2
    printf '%s\n' "${BEST_CHECKPOINTS[@]:-}" >&2
    exit 3
fi
BEST_CHECKPOINT=${BEST_CHECKPOINTS[0]}
BEST_BASENAME=$(basename "${BEST_CHECKPOINT}")
BEST_EPOCH=$(sed -E 's/.*epoch_([0-9]+)\.pth/\1/' <<<"${BEST_BASENAME}")
[[ "${BEST_EPOCH}" =~ ^[0-9]+$ ]] || {
    echo "Could not parse best epoch from ${BEST_BASENAME}" >&2
    exit 3
}

echo "===== VERIFY ORDINARY SINGLE-MODEL CHECKPOINT SIGNATURE ====="
python - "${PRETRAIN}" "${FINAL_CHECKPOINT}" "${BEST_CHECKPOINT}" <<'PY'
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
    osp_keys = [key for key in candidate if '_osp_' in key or 'teacher' in key]
    if osp_keys:
        raise RuntimeError(f'Training-only OSP state leaked into {path}: {osp_keys[:5]}')
    if set(candidate) != set(reference):
        missing = sorted(set(reference) - set(candidate))[:10]
        extra = sorted(set(candidate) - set(reference))[:10]
        raise RuntimeError(
            f'Checkpoint key mismatch for {path}: missing={missing}, extra={extra}')
    changed_shapes = [
        key for key in reference
        if tuple(reference[key].shape) != tuple(candidate[key].shape)
    ]
    # ``dn_query_generator.label_embedding`` belongs to DINO's training-only
    # denoising-query path.  The O365 source model has 365 rows whereas the
    # Cars training model correctly has 189.  MMEngine intentionally skips
    # this tensor when an adapted checkpoint is loaded by a generic-vocabulary
    # inference config; it is not consumed by ``predict``.  Require every
    # inference-relevant tensor to retain the source shape, while allowing
    # exactly this documented training-only adaptation.
    allowed_shape_changes = {'dn_query_generator.label_embedding.weight'}
    unexpected_shape_changes = sorted(
        set(changed_shapes) - allowed_shape_changes)
    if unexpected_shape_changes:
        raise RuntimeError(
            f'Checkpoint shape mismatch for {path}: '
            f'{unexpected_shape_changes[:10]}')
    if changed_shapes:
        key = 'dn_query_generator.label_embedding.weight'
        source_shape = tuple(reference[key].shape)
        adapted_shape = tuple(candidate[key].shape)
        if source_shape != (365, 256) or adapted_shape != (189, 256):
            raise RuntimeError(
                f'Unexpected DN-label adaptation for {path}: '
                f'{source_shape} -> {adapted_shape}')
        print('TRAINING_ONLY_DN_SHAPE_CHANGE=PASS '
              f'path={path} {source_shape}->{adapted_shape}')
    print(f'ORDINARY_CHECKPOINT=PASS path={path} tensors={len(candidate)}')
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
    if [[ -s "${output_dir}/.done" ]] && \
            validate_log "${output_dir}/console.log"; then
        echo "SKIP completed evaluation: ${output_dir}"
        return 0
    fi
    rm -f "${output_dir}/.done"
    "$@" 2>&1 | tee "${output_dir}/console.log"
    validate_log "${output_dir}/console.log"
    printf 'completed_at=%s\n' "$(date --iso-8601=seconds)" \
        > "${output_dir}/.done"
}

evaluate_retention() {
    local tag=$1
    local checkpoint=$2
    local eval_root=${OUT}/retention_eval/${tag}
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

echo "===== RETENTION EVALUATION: FINAL EPOCH 20 ====="
evaluate_retention final_epoch20 "${FINAL_CHECKPOINT}"

BEST_TAG=best_car_epoch${BEST_EPOCH}
if [[ "${BEST_EPOCH}" == 20 ]]; then
    echo "===== BEST CARS IS EPOCH 20; REUSE FINAL EVALUATION ====="
    for dataset in coco_val2017 minilvis; do
        source_dir=${OUT}/retention_eval/final_epoch20/${dataset}
        alias_dir=${OUT}/retention_eval/${BEST_TAG}/${dataset}
        mkdir -p "${alias_dir}"
        ln -sfn "${source_dir}/console.log" "${alias_dir}/console.log"
        printf 'reused_from=%s\n' "${source_dir}" > "${alias_dir}/.done"
    done
else
    echo "===== RETENTION EVALUATION: CARS-BEST EPOCH ${BEST_EPOCH} ====="
    evaluate_retention "${BEST_TAG}" "${BEST_CHECKPOINT}"
fi

echo "===== COLLECT CARS CURVE AND RETENTION ENDPOINTS ====="
python tools/collect_central_osp_metrics.py \
    --result-root "${OUT}" \
    --zero-summary "${ZERO_SUMMARY}" \
    --final-epoch 20 \
    --best-epoch "${BEST_EPOCH}" \
    --final-eval-tag final_epoch20 \
    --best-eval-tag "${BEST_TAG}" \
    --wandb-project slground_stanford_central_osp \
    --wandb-run-id "${SLGROUND_WANDB_RUN_ID}" \
    --wandb-run-name "${SLGROUND_WANDB_RUN_NAME}" \
    2>&1 | tee "${OUT}/collect_metrics.log"

{
    echo "method=Central-OSP-GC-v2"
    echo "framework=SL-Ground/GroundingCLIP"
    echo "pretrained_checkpoint=${PRETRAIN}"
    echo "pretrained_sha256=$(sha256sum "${PRETRAIN}" | awk '{print $1}')"
    echo "result_root=${OUT}"
    echo "wandb_project=slground_stanford_central_osp"
    echo "wandb_run_id=${SLGROUND_WANDB_RUN_ID}"
    echo "training_epochs=20"
    echo "cars_validation_interval=1"
    echo "final_checkpoint=${FINAL_CHECKPOINT}"
    echo "best_cars_epoch=${BEST_EPOCH}"
    echo "best_cars_checkpoint=${BEST_CHECKPOINT}"
    echo "retention_evaluated_only_at=epoch20,best_cars_epoch"
    echo "COCO_or_miniLVIS_used_for_training_or_selection=false"
    echo
    cat "${OUT}/central_osp_checkpoint_metrics.csv"
} | tee "${OUT}/EXPERIMENT_SUMMARY.txt"

echo "CENTRAL_OSP_COMPLETE=${OUT}"
echo "SUMMARY=${OUT}/EXPERIMENT_SUMMARY.txt"
