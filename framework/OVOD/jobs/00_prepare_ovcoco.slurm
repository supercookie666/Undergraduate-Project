#!/usr/bin/env bash
#SBATCH --job-name=ovod00_prepare
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=0-08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

test -n "${SLURM_JOB_ID:-}"
test -f "${RAW_COCO_ROOT}/annotations/instances_train2017.json"
test -f "${RAW_COCO_ROOT}/annotations/instances_val2017.json"
test -d "${RAW_COCO_ROOT}/train2017"
test -d "${RAW_COCO_ROOT}/val2017"
test -d "${YOLOE_REPO}/ultralytics"
test -f "${YOLOE_REPO}/mobileclip_blt.pt"
test -f "${INITIAL_CHECKPOINT}"
test -f "${PYCOCOTOOLS_WHEEL}"

python - "${PYCOCOTOOLS_WHEEL}" "${PYCOCOTOOLS_SHA256}" <<'PY'
import hashlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = sys.argv[2].lower()
digest = hashlib.sha256(path.read_bytes()).hexdigest()
if digest != expected:
    raise SystemExit(f"wheel SHA256 mismatch: expected={expected} actual={digest} path={path}")
print(f"wheel_sha256=PASS path={path} sha256={digest}")
PY

if ! python -c 'import pycocotools' >/dev/null 2>&1; then
    if [[ -e "${PY_DEPS_ROOT}" ]]; then
        echo "pycocotools target exists but cannot be imported: ${PY_DEPS_ROOT}" >&2
        exit 1
    fi
    PY_DEPS_STAGE="${PY_DEPS_ROOT}.job_${SLURM_JOB_ID}.tmp"
    mkdir -p "$(dirname "${PY_DEPS_ROOT}")"
    python -m pip install \
        --no-index \
        --no-deps \
        --target "${PY_DEPS_STAGE}" \
        "${PYCOCOTOOLS_WHEEL}"
    PYTHONPATH="${PY_DEPS_STAGE}:${OVOD_HOME}/scripts:${YOLOE_REPO}:${PYTHONPATH:-}" \
        python -c 'import pycocotools; print("staged_pycocotools=PASS", pycocotools.__file__)'
    mv "${PY_DEPS_STAGE}" "${PY_DEPS_ROOT}"
fi
python -c 'import pycocotools; print("pycocotools=PASS", pycocotools.__file__)'

if [[ -e "${OVCOCO_ROOT}" && ! -d "${OVCOCO_ROOT}" ]]; then
    echo "Prepared dataset root exists but is not a directory: ${OVCOCO_ROOT}" >&2
    exit 1
fi
export TMPDIR="${WORK_ROOT}/tmp/ovod_prepare_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}" "${OVCOCO_ROOT}/annotations" "${OVCOCO_ROOT}/reports"

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "raw_coco=${RAW_COCO_ROOT}"
echo "ovcoco_root=${OVCOCO_ROOT}"
echo "python=$(command -v python)"
echo "yoloe_git=$(git -C "${YOLOE_REPO}" rev-parse HEAD)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -c 'import filelock, numpy, pycocotools, torch, wandb, yaml; print("environment_imports=PASS", "torch=" + torch.__version__, "pycocotools=" + pycocotools.__file__)'

python "${OVOD_HOME}/scripts/make_ovcoco_splits.py" \
    --instances-train "${RAW_COCO_ROOT}/annotations/instances_train2017.json" \
    --instances-val "${RAW_COCO_ROOT}/annotations/instances_val2017.json" \
    --output-dir "${OVCOCO_ROOT}/annotations" \
    --report "${OVCOCO_ROOT}/reports/ovcoco_split_report.json" \
    --compact \
    --reuse-valid

python "${OVOD_HOME}/scripts/prepare_ovcoco.py" \
    --base-json "${OVCOCO_ROOT}/annotations/ovd_ins_train2017_b.json" \
    --images-dir "${RAW_COCO_ROOT}/train2017" \
    --output-root "${OVCOCO_ROOT}/partitions/seed_${MASTER_SEED}" \
    --seed "${MASTER_SEED}" \
    --conditions iid,noniid_mild,noniid_medium,noniid_severe \
    --qa-profile strict \
    --invalid-annotation-policy drop \
    --yaml-val "${OVCOCO_ROOT}/central/val_base.txt" \
    --compact-client-json

python "${OVOD_HOME}/scripts/build_central_ovcoco.py" \
    --partitions-root "${OVCOCO_ROOT}/partitions/seed_${MASTER_SEED}" \
    --val-base-json "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json" \
    --train-images "${RAW_COCO_ROOT}/train2017" \
    --val-images "${RAW_COCO_ROOT}/val2017" \
    --output-root "${OVCOCO_ROOT}/central" \
    --report "${OVCOCO_ROOT}/reports/central_layout_report.json"

cd "${YOLOE_REPO}"
python "${OVOD_HOME}/scripts/prepare_text_embeddings.py" \
    --yoloe-repo "${YOLOE_REPO}" \
    --data-yaml "${OVCOCO_ROOT}/central/ovcoco_base.yaml" \
    --device cuda:0 \
    --report "${OVCOCO_ROOT}/reports/text_embeddings_report.json"

python - "${OVCOCO_ROOT}/partitions/seed_${MASTER_SEED}/index.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
if payload.get("pass") is not True:
    raise SystemExit(f"partition audit pass=false: {path}")
print("partition_audit=PASS")
for name, item in payload["conditions"].items():
    print(name, "alpha=", item["alpha"], "pass=", item["pass"])
PY

echo "OVOD_PREPARATION_COMPLETE"
echo "dataset=${OVCOCO_ROOT}"
