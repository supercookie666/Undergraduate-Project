#!/usr/bin/env bash
#SBATCH --job-name=slg_o365e20_zs
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

module purge
module load cuda/12.6 gcc/12.2

REPO=${GROUNDINGCLIP_REPO}
RUNTIME=${SLGROUND_RUNTIME}
ENV_PREFIX=${RUNTIME}/env
CHECKPOINT=${RUNTIME}/checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
RESULT_ROOT=${RUNTIME}/work_dirs/o365e20_zeroshot_${SLURM_JOB_ID}
JOB_TMP=/tmp/slground_o365e20_zs_${SLURM_JOB_ID}

CONFIG_CARS=${REPO}/configs/nano4/o365e20_zeroshot_cars_model189.py
CONFIG_COCO=${REPO}/configs/nano4/o365e20_zeroshot_coco.py
CONFIG_MINILVIS=${REPO}/configs/nano4/o365e20_zeroshot_minilvis.py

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

mkdir -p "${REPO}/logs" "${RESULT_ROOT}" "${JOB_TMP}"

[[ -s "${CHECKPOINT}" ]] || {
    echo "Missing checkpoint: ${CHECKPOINT}" >&2
    exit 2
}

# Fail before expensive inference when a dataset or configuration is missing.
python - <<'PY'
import json
from pathlib import Path

checks = {
    "cars": Path("${DATA_ROOT}/stanford_car_model189/annotations/val.json"),
    "coco": Path("${DATA_ROOT}/coco/annotations/instances_val2017.json"),
    "minilvis": Path("${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json"),
}
expected = {
    "cars": (1629, 189),
    "coco": (5000, 80),
    "minilvis": (4809, 1203),
}
for name, path in checks.items():
    if not path.is_file():
        raise SystemExit(f"missing {name} annotation: {path}")
    data = json.loads(path.read_text())
    actual = (len(data["images"]), len(data["categories"]))
    if actual != expected[name]:
        raise SystemExit(f"unexpected {name} image/category counts: {actual} != {expected[name]}")
    print(f"DATA_OK {name}: images={actual[0]} categories={actual[1]}")
PY

cd "${REPO}"

run_eval() {
    local name=$1
    local config=$2
    local test_tool=${3:-tools/test.py}
    local out=${RESULT_ROOT}/${name}
    mkdir -p "${out}"
    echo "===== START ${name} $(date --iso-8601=seconds) ====="
    python "${test_tool}" "${config}" "${CHECKPOINT}" --work-dir "${out}" \
        2>&1 | tee "${out}/console.log"
    echo "===== END ${name} $(date --iso-8601=seconds) ====="
}

# Run smaller evaluations first so early checkpoint/config problems surface
# before the more expensive 1,203-class miniLVIS pass.
run_eval cars_model189 "${CONFIG_CARS}"
run_eval coco_val2017 "${CONFIG_COCO}"
run_eval minilvis "${CONFIG_MINILVIS}" tools/test_numpy_compat.py

{
    echo "checkpoint=${CHECKPOINT}"
    echo "checkpoint_sha256=$(sha256sum "${CHECKPOINT}" | awk '{print $1}')"
    echo "result_root=${RESULT_ROOT}"
    echo
    for name in cars_model189 coco_val2017 minilvis; do
        echo "===== ${name} ====="
        grep -E "bbox_mAP|bbox_mAP_50|bbox_mAP_75|Average Precision|mAP" \
            "${RESULT_ROOT}/${name}/console.log" | tail -40 || true
        echo
    done
} | tee "${RESULT_ROOT}/metrics_summary.txt"

rm -rf "${JOB_TMP}"
echo "ZEROSHOT_EVAL_COMPLETE=${RESULT_ROOT}"
