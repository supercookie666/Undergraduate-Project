#!/usr/bin/env bash
#SBATCH --job-name=slg_e20_eval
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
CHECKPOINT=${RESULT_ROOT}/epoch_20.pth
COCO_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_coco.py
MINILVIS_CONFIG=${REPO}/configs/nano4/o365e20_zeroshot_minilvis.py
SCALARS=${RESULT_ROOT}/20261003_194823/vis_data/scalars.json
EVAL_ROOT=${RESULT_ROOT}/fixed_epoch_eval/epoch_20
JOB_TMP=/tmp/slground_epoch20_eval_${SLURM_JOB_ID}

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate "${ENV_PREFIX}"

export PYTHONNOUSERSITE=1
export NLTK_DATA=${RUNTIME}/nltk_data
export PYTHONPATH=${REPO}:${PYTHONPATH:-}
export TMPDIR=${JOB_TMP}
export TORCH_EXTENSIONS_DIR=${JOB_TMP}/torch-extensions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR=${RESULT_ROOT}/wandb_epoch20_eval_${SLURM_JOB_ID}
export WANDB_CACHE_DIR=${JOB_TMP}/wandb-cache
export WANDB_MODE=online
export WANDB_INIT_TIMEOUT=300

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
CUDNN_LIB=$(python -c "import os, nvidia.cudnn; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))")
NVJIT_LIB=$(python -c "import os, nvidia.nvjitlink; print(os.path.join(os.path.dirname(nvidia.nvjitlink.__file__), 'lib'))")
export LD_LIBRARY_PATH=${TORCH_LIB}:${CUDNN_LIB}:${NVJIT_LIB}:${LD_LIBRARY_PATH:-}

mkdir -p \
    "${REPO}/logs" \
    "${EVAL_ROOT}" \
    "${JOB_TMP}" \
    "${WANDB_DIR}" \
    "${WANDB_CACHE_DIR}"
trap 'rm -rf "${JOB_TMP}"' EXIT

cd "${REPO}"

echo "===== EPOCH 20 COCO/MINILVIS EVALUATION PREFLIGHT ====="
for required in \
    "${CHECKPOINT}" \
    "${COCO_CONFIG}" \
    "${MINILVIS_CONFIG}" \
    "${SCALARS}" \
    "${REPO}/tools/test.py" \
    "${REPO}/tools/test_numpy_compat.py" \
    "${REPO}/tools/collect_central_fullft_metrics.py"; do
    [[ -s "${required}" ]] || {
        echo "Missing required file: ${required}" >&2
        exit 2
    }
done

free_kib=$(df -Pk "${RESULT_ROOT}" | awk 'NR==2 {print $4}')
(( free_kib >= 2 * 1024 * 1024 )) || {
    echo "Less than 2 GiB free on result filesystem" >&2
    exit 2
}
echo "checkpoint=${CHECKPOINT}"
echo "cars_source=existing_training_validation_epoch_20"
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

echo "===== EPOCH 20: COCO VAL2017 ====="
run_eval "${EVAL_ROOT}/coco_val2017" \
    python tools/test.py "${COCO_CONFIG}" "${CHECKPOINT}" \
    --work-dir "${EVAL_ROOT}/coco_val2017"

echo "===== EPOCH 20: MINILVIS ====="
run_eval "${EVAL_ROOT}/minilvis" \
    python tools/test_numpy_compat.py "${MINILVIS_CONFIG}" "${CHECKPOINT}" \
    --work-dir "${EVAL_ROOT}/minilvis"

echo "===== COLLECT EPOCH 20 METRICS ====="
python - \
    "${SCALARS}" \
    "${EVAL_ROOT}/coco_val2017/console.log" \
    "${EVAL_ROOT}/minilvis/console.log" \
    "${RESULT_ROOT}" <<'PY'
import csv
import json
import sys
from pathlib import Path

from tools.collect_central_fullft_metrics import parse_log

scalars_path = Path(sys.argv[1])
coco_log = Path(sys.argv[2])
minilvis_log = Path(sys.argv[3])
result_root = Path(sys.argv[4])

cars = None
with scalars_path.open(encoding='utf-8') as handle:
    for line in handle:
        record = json.loads(line)
        if record.get('step') == 20 and 'coco/bbox_mAP' in record:
            cars = dict(
                AP=float(record['coco/bbox_mAP']),
                AP50=float(record['coco/bbox_mAP_50']),
                AP75=float(record['coco/bbox_mAP_75']),
            )

if cars is None:
    raise RuntimeError('Cars epoch 20 metrics are absent from scalars.json')

coco = parse_log(coco_log)
minilvis = parse_log(minilvis_log)
row = dict(
    epoch=20,
    cars_ap=cars['AP'],
    cars_ap50=cars['AP50'],
    cars_ap75=cars['AP75'],
    coco_ap=coco['AP'],
    coco_ap50=coco['AP50'],
    coco_ap75=coco['AP75'],
    minilvis_ap=minilvis['AP'],
    minilvis_ap50=minilvis['AP50'],
    minilvis_ap75=minilvis['AP75'],
)

json_path = result_root / 'epoch20_coco_minilvis_metrics.json'
csv_path = result_root / 'epoch20_coco_minilvis_metrics.csv'
summary_path = result_root / 'EPOCH20_COCO_MINILVIS_SUMMARY.txt'
json_path.write_text(json.dumps(row, indent=2) + '\n', encoding='utf-8')
with csv_path.open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
summary_path.write_text(
    '\n'.join([
        'Checkpoint: epoch_20.pth',
        'Cars: reused from training-time epoch 20 validation',
        f"Cars AP/AP50/AP75: {cars['AP']:.3f}/{cars['AP50']:.3f}/{cars['AP75']:.3f}",
        f"COCO AP/AP50/AP75: {coco['AP']:.3f}/{coco['AP50']:.3f}/{coco['AP75']:.3f}",
        f"miniLVIS AP/AP50/AP75: {minilvis['AP']:.3f}/{minilvis['AP50']:.3f}/{minilvis['AP75']:.3f}",
        '',
    ]),
    encoding='utf-8',
)
print(json.dumps(row, indent=2))

try:
    import wandb

    run = wandb.init(
        project='slground_stanford_central',
        id='slg-cf20-492635',
        name='Central_FullFT_Model189_20e_492635',
        resume='allow',
    )
    run.log({
        'central/epoch': 20,
        'central/cars/AP': cars['AP'],
        'central/cars/AP50': cars['AP50'],
        'central/cars/AP75': cars['AP75'],
        'central/coco/AP': coco['AP'],
        'central/coco/AP50': coco['AP50'],
        'central/coco/AP75': coco['AP75'],
        'central/minilvis/AP': minilvis['AP'],
        'central/minilvis/AP50': minilvis['AP50'],
        'central/minilvis/AP75': minilvis['AP75'],
    })
    run.finish()
except Exception as exc:
    print(f'W&B upload warning (metrics are saved locally): {exc}')
PY

echo "EPOCH20_EVALUATION_COMPLETE=${RESULT_ROOT}"
echo "SUMMARY=${RESULT_ROOT}/EPOCH20_COCO_MINILVIS_SUMMARY.txt"
