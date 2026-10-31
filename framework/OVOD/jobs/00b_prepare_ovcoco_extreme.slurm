#!/usr/bin/env bash
#SBATCH --job-name=ovod00b_extreme
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# ${SLURM_ACCOUNT} has access to GPU partitions but not Nano4's NGS CPU-only
# partitions.  The scheduler therefore requires one GPU even though this
# partition-preparation program itself is CPU-only.
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
umask 027

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

test -n "${SLURM_JOB_ID:-}"

# Every output created by this job is in HOME. /work is strictly read-only.
EXTREME_VERSION="${EXTREME_VERSION:-v2}"
EXTREME_ROOT="${EXTREME_ROOT:-${OVOD_HOME}/partitions/ovcoco_owner_shard_extreme_s${MASTER_SEED}_${EXTREME_VERSION}}"
BASE_JSON="${OVCOCO_ROOT}/annotations/ovd_ins_train2017_b.json"
SHARED_YOLO_ROOT="${OVCOCO_ROOT}/partitions/seed_${MASTER_SEED}/yolo_shared"
REFERENCE_AUDIT="${OVCOCO_ROOT}/partitions/seed_${MASTER_SEED}/noniid_severe/audit.json"
VAL_LIST="${OVCOCO_ROOT}/central/val_base.txt"

case "${EXTREME_ROOT}" in
    ${HOME_ROOT}/*) ;;
    *) echo "EXTREME_ROOT must be under ${HOME_ROOT}: ${EXTREME_ROOT}" >&2; exit 2 ;;
esac
if [[ -e "${EXTREME_ROOT}" || -L "${EXTREME_ROOT}" ]]; then
    echo "Refusing to overwrite existing extreme partition: ${EXTREME_ROOT}" >&2
    exit 2
fi

test -f "${BASE_JSON}"
test -d "${RAW_COCO_ROOT}/train2017"
test -f "${SHARED_YOLO_ROOT}/category_map.json"
test -f "${SHARED_YOLO_ROOT}/labels_meta.json"
test -d "${SHARED_YOLO_ROOT}/labels/train2017"
test -f "${REFERENCE_AUDIT}"
test -f "${VAL_LIST}"

# Node-local temporary storage only. The partitioner stages final artifacts
# atomically beside EXTREME_ROOT in HOME and never writes to TMPDIR or /work.
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp/RESEARCH_USER_ovod_extreme_${SLURM_JOB_ID}}"
mkdir -p "${TMPDIR}" "${OVOD_HOME}/logs" "$(dirname "${EXTREME_ROOT}")"

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "output_home=${EXTREME_ROOT}"
echo "base_json_read_only=${BASE_JSON}"
echo "shared_labels_read_only=${SHARED_YOLO_ROOT}/labels/train2017"
echo "tmp_node_local=${TMPDIR}"
df -h ${HOME_ROOT} ${WORK_ROOT}
python -c 'import numpy, yaml; print("environment_imports=PASS", "numpy=" + numpy.__version__)'

# Full read-only existence check for the 107,761 shared labels. This catches a
# partially deleted /work label tree without hashing or recreating any file.
python - "${BASE_JSON}" "${SHARED_YOLO_ROOT}/labels/train2017" <<'PY'
import json
import math
import sys
from pathlib import Path

base_json = Path(sys.argv[1])
labels_dir = Path(sys.argv[2])
payload = json.loads(base_json.read_text(encoding="utf-8"))
dimensions = {
    int(image["id"]): (float(image["width"]), float(image["height"]))
    for image in payload["images"]
}
eligible_image_ids = set()
for annotation in payload["annotations"]:
    if int(annotation.get("iscrowd", 0)) != 0:
        continue
    bbox = annotation.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        continue
    try:
        x, y, width, height = map(float, bbox)
    except (TypeError, ValueError):
        continue
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        continue
    if width <= 0 or height <= 0:
        continue
    image_id = int(annotation["image_id"])
    image_width, image_height = dimensions[image_id]
    left = max(0.0, min(image_width, x))
    top = max(0.0, min(image_height, y))
    right = max(0.0, min(image_width, x + width))
    bottom = max(0.0, min(image_height, y + height))
    if right > left and bottom > top:
        eligible_image_ids.add(image_id)
missing = [
    image_id
    for image_id in sorted(eligible_image_ids)
    if not (labels_dir / f"{image_id:012d}.txt").is_file()
]
if missing:
    raise SystemExit(f"shared YOLO labels missing: count={len(missing)} examples={missing[:10]}")
print("shared_label_existence=PASS", "count=" + str(len(eligible_image_ids)))
PY

python "${OVOD_HOME}/scripts/prepare_ovcoco_extreme.py" \
    --base-json "${BASE_JSON}" \
    --images-dir "${RAW_COCO_ROOT}/train2017" \
    --shared-yolo-root "${SHARED_YOLO_ROOT}" \
    --reference-audit "${REFERENCE_AUDIT}" \
    --yaml-val "${VAL_LIST}" \
    --output-root "${EXTREME_ROOT}" \
    --forbid-write-prefix ${WORK_ROOT} \
    --seed "${MASTER_SEED}" \
    --invalid-annotation-policy drop \
    --skip-image-check \
    --group-restarts 48 \
    --group-max-swaps 64 \
    --pair-swap-sweeps 8 \
    --min-macro-owner-share 0.875 \
    --min-concentrated-categories 34 \
    --max-image-count-cv 0.001 \
    --max-box-count-cv 0.17

python - "${EXTREME_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
index = json.loads((root / "index.json").read_text(encoding="utf-8"))
audit = json.loads((root / "noniid_severe" / "audit.json").read_text(encoding="utf-8"))
storage = json.loads((root / "storage_audit.json").read_text(encoding="utf-8"))
print("EXTREME_PARTITION_ANALYSIS_COMPLETE")
print("training_allowed=", index["pass"])
print("selected_candidate=", index["selected_candidate"])
print("presence_severity=", audit["presence_severity_normalized_entropy_complement"])
print("box_severity=", audit["box_severity_normalized_entropy_complement"])
print("reference_improvement=", audit["presence_severity_improvement_over_reference"])
print("macro_owner_presence_share=", audit["macro_owner_presence_share"])
print("concentrated_categories=", audit["categories_at_or_above_concentration_threshold"])
print("image_counts=", audit["image_counts"])
print("box_counts=", audit["box_counts"])
print("regular_file_bytes=", storage["regular_file_bytes"])
failed = [name for name, passed in audit["checks"].items() if not passed]
print("failed_checks=", failed)
print("output=", root)
if index.get("pass") is not True or audit.get("pass") is not True:
    print("TRAINING_FORBIDDEN: strict extreme-partition QA did not pass", file=sys.stderr)
    raise SystemExit(2)
print("TRAINING_ALLOWED: strict extreme-partition QA passed")
PY

echo "OVOD_EXTREME_PARTITION_JOB_COMPLETE"
