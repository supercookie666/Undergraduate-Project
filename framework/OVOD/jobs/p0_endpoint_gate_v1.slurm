#!/usr/bin/env bash
#SBATCH --job-name=ovod_p0_gate
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
umask 027

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "SLURM_JOB_ID is missing; submit this file with sbatch" >&2
    exit 1
fi
case "$(hostname)" in
    *-lgn*) echo "Refusing to run P0 inference on a login node" >&2; exit 1 ;;
esac

# Nano4 does not guarantee that SLURM_TMPDIR is exported.  Prefer it when
# available; otherwise use a job-specific directory on the compute node's
# local /tmp.  Neither path consumes the user's limited /work quota.
NODE_TMP_ROOT="${SLURM_TMPDIR:-/tmp/RESEARCH_USER_ovod_p0_${SLURM_JOB_ID}}"
case "${NODE_TMP_ROOT}" in
    /*) ;;
    *) echo "Node temporary root must be absolute: ${NODE_TMP_ROOT}" >&2; exit 1 ;;
esac
FINAL_ROOT="${OVOD_FL_RESULTS}/p0_endpoint_gate_v1"
FINAL_DIR="${FINAL_ROOT}/job_${SLURM_JOB_ID}"
TMP_ROOT="${NODE_TMP_ROOT}/ovod_p0_endpoint_gate_${SLURM_JOB_ID}"
mkdir -p "${FINAL_DIR}" "${TMP_ROOT}/logs"

copy_failure_provenance() {
    local status=$?
    if [[ "${status}" -ne 0 ]]; then
        printf 'FAILED exit=%s job=%s host=%s time=%s\n' \
            "${status}" "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" \
            > "${FINAL_DIR}/FAILED.txt"
        if [[ -d "${TMP_ROOT}/logs" ]]; then cp -a "${TMP_ROOT}/logs/." "${FINAL_DIR}/" || true; fi
        if [[ -f "${TMP_ROOT}/inventory.json" ]]; then cp -a "${TMP_ROOT}/inventory.json" "${FINAL_DIR}/" || true; fi
    fi
    exit "${status}"
}
trap copy_failure_provenance EXIT

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

P0_SCRIPT="${OVOD_HOME}/scripts/p0_endpoint_gate.py"
ALL_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json"
BASE_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json"
NOVEL_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json"
VAL_IMAGES="${RAW_COCO_ROOT}/val2017"

ZS_CKPT="${INITIAL_CHECKPOINT}"
CENTRAL_CKPT="${EXP_ROOT}/exp02_central_base_s3407_v2/training/central_base/weights/last.pt"
IID_CKPT="${FL_EXP_ROOT}/exp04_fl_iid_s3407_v2/global_checkpoints/global_round_0012.pt"
DIRICHLET_CKPT="${FL_EXP_ROOT}/exp07_fl_severe_s3407_v2/global_checkpoints/global_round_0012.pt"
EXTREME_CKPT="${FL_EXP_ROOT}/exp08_fl_noniid_owner_extreme_s3407_v2/global_checkpoints/global_round_0012.pt"

ZS_REPORT="${EXP_ROOT}/exp01_zeroshot_s3407_v2/summary.json"
CENTRAL_REPORT="${EXP_ROOT}/exp02_central_base_s3407_v2/summary.json"
IID_REPORT="${FL_EXP_ROOT}/exp04_fl_iid_s3407_v2/rounds/round_0012/attempt_001/ovcoco_evaluation/metrics.base_novel_all.json"
DIRICHLET_REPORT="${FL_EXP_ROOT}/exp07_fl_severe_s3407_v2/rounds/round_0012/attempt_001/ovcoco_evaluation/metrics.base_novel_all.json"
EXTREME_REPORT="${FL_EXP_ROOT}/exp08_fl_noniid_owner_extreme_s3407_v2/rounds/round_0012/attempt_001/ovcoco_evaluation/metrics.base_novel_all.json"

for required in \
    "${P0_SCRIPT}" "${ALL_ANN}" "${BASE_ANN}" "${NOVEL_ANN}" \
    "${ZS_CKPT}" "${CENTRAL_CKPT}" "${IID_CKPT}" "${DIRICHLET_CKPT}" "${EXTREME_CKPT}" \
    "${ZS_REPORT}" "${CENTRAL_REPORT}" "${IID_REPORT}" "${DIRICHLET_REPORT}" "${EXTREME_REPORT}"; do
    test -f "${required}"
done
test -d "${VAL_IMAGES}"

export TMPDIR="${NODE_TMP_ROOT}/python_tmp_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export NUMEXPR_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false
export WANDB_DIR="${TMP_ROOT}/wandb"
mkdir -p "${WANDB_DIR}"

printf 'job_id=%s\nhost=%s\nnode_tmp_root=%s\ntmp=%s\nfinal=%s\n' \
    "${SLURM_JOB_ID}" "$(hostname)" "${NODE_TMP_ROOT}" "${TMP_ROOT}" "${FINAL_DIR}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Reuse the existing formal All-65 AP only when every immutable manifest field
# and checkpoint/annotation SHA agrees.  This is deliberately not a new AP run.
python "${P0_SCRIPT}" audit \
    --repo-root "${YOLOE_REPO}" \
    --all-ann "${ALL_ANN}" \
    --reference "zero_shot|${ZS_CKPT}|${ZS_REPORT}" \
    --reference "central|${CENTRAL_CKPT}|${CENTRAL_REPORT}" \
    --reference "fl_iid|${IID_CKPT}|${IID_REPORT}" \
    --reference "dirichlet_severe|${DIRICHLET_CKPT}|${DIRICHLET_REPORT}" \
    --reference "owner_extreme|${EXTREME_CKPT}|${EXTREME_REPORT}" \
    --output "${TMP_ROOT}/inventory.json"

COMMON_EVAL=(
    --repo-root "${YOLOE_REPO}"
    --all-ann "${ALL_ANN}"
    --base-ann "${BASE_ANN}"
    --novel-ann "${NOVEL_ANN}"
    --images-dir "${VAL_IMAGES}"
    --imgsz 640
    --batch 4
    --conf 0.001
    --nms-iou 0.7
    --max-det 300
    --seed 3407
    --cpu-threads 3
)

# Cheap end-to-end runtime smoke: two checkpoints, eight images, local-only
# report, and no W&B.  It catches head/output/hook/NMS/bootstrap/plot failures
# before the full 4,836-image pass spends meaningful GPU time.
CUDA_VISIBLE_DEVICES=0 python "${P0_SCRIPT}" evaluate \
    --endpoint zero_shot \
    --checkpoint "${ZS_CKPT}" \
    --output-dir "${TMP_ROOT}/smoke_zero_shot" \
    --device cuda:0 \
    --limit 8 \
    "${COMMON_EVAL[@]}" \
    > "${TMP_ROOT}/logs/smoke_zero_shot.log" 2>&1
CUDA_VISIBLE_DEVICES=0 python "${P0_SCRIPT}" evaluate \
    --endpoint smoke_iid \
    --checkpoint "${IID_CKPT}" \
    --output-dir "${TMP_ROOT}/smoke_iid" \
    --teacher-targets "${TMP_ROOT}/smoke_zero_shot/zero_shot.per_gt.csv.gz" \
    --device cuda:0 \
    --limit 8 \
    "${COMMON_EVAL[@]}" \
    > "${TMP_ROOT}/logs/smoke_iid.log" 2>&1
python "${P0_SCRIPT}" report \
    --endpoint "zero_shot|${TMP_ROOT}/smoke_zero_shot" \
    --endpoint "smoke_iid|${TMP_ROOT}/smoke_iid" \
    --audit "${TMP_ROOT}/inventory.json" \
    --output-dir "${TMP_ROOT}/smoke_report" \
    --bootstrap-replicates 100 \
    --seed 3407 \
    --wandb-run-name "smoke_not_uploaded" \
    --wandb-mode disabled \
    > "${TMP_ROOT}/logs/smoke_report.log" 2>&1
echo "P0_RUNTIME_SMOKE_PASS"

# Stage 1: one zero-shot teacher pass split evenly over all four GPUs.  Its raw
# best-IoU anchor index becomes a score-independent fixed cohort for students.
zs_pids=()
for shard in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="${shard}" python "${P0_SCRIPT}" evaluate \
        --endpoint zero_shot \
        --checkpoint "${ZS_CKPT}" \
        --output-dir "${TMP_ROOT}/zero_shot_shard_${shard}" \
        --device cuda:0 \
        --num-shards 4 \
        --shard-index "${shard}" \
        "${COMMON_EVAL[@]}" \
        > "${TMP_ROOT}/logs/zero_shot_shard_${shard}.log" 2>&1 &
    zs_pids+=("$!")
done
for index in 0 1 2 3; do
    if ! wait "${zs_pids[$index]}"; then
        printf 'Zero-shot shard %s failed; see %s\n' "${index}" "${TMP_ROOT}/logs/zero_shot_shard_${index}.log" >&2
        exit 1
    fi
done

python "${P0_SCRIPT}" merge \
    --endpoint zero_shot \
    --shard-dir "${TMP_ROOT}/zero_shot_shard_0" \
    --shard-dir "${TMP_ROOT}/zero_shot_shard_1" \
    --shard-dir "${TMP_ROOT}/zero_shot_shard_2" \
    --shard-dir "${TMP_ROOT}/zero_shot_shard_3" \
    --output-dir "${TMP_ROOT}/zero_shot" \
    > "${TMP_ROOT}/logs/zero_shot_merge.log" 2>&1

TEACHER_TARGETS="${TMP_ROOT}/zero_shot/zero_shot.per_gt.csv.gz"
test -s "${TEACHER_TARGETS}"

# Stage 2: four existing adapted endpoints run concurrently, one per GPU.
# The old Dirichlet endpoint is included at no extra wall-clock stage because
# the fourth GPU would otherwise be idle; it strengthens cross-path screening.
labels=(central fl_iid dirichlet_severe owner_extreme)
checkpoints=("${CENTRAL_CKPT}" "${IID_CKPT}" "${DIRICHLET_CKPT}" "${EXTREME_CKPT}")
adapted_pids=()
for index in 0 1 2 3; do
    label="${labels[$index]}"
    CUDA_VISIBLE_DEVICES="${index}" python "${P0_SCRIPT}" evaluate \
        --endpoint "${label}" \
        --checkpoint "${checkpoints[$index]}" \
        --output-dir "${TMP_ROOT}/${label}" \
        --teacher-targets "${TEACHER_TARGETS}" \
        --device cuda:0 \
        "${COMMON_EVAL[@]}" \
        > "${TMP_ROOT}/logs/${label}.log" 2>&1 &
    adapted_pids+=("$!")
done
for index in 0 1 2 3; do
    if ! wait "${adapted_pids[$index]}"; then
        printf 'Adapted endpoint %s failed; see %s\n' "${labels[$index]}" "${TMP_ROOT}/logs/${labels[$index]}.log" >&2
        exit 1
    fi
done

REPORT_ARGS=(
    --endpoint "zero_shot|${TMP_ROOT}/zero_shot"
    --endpoint "central|${TMP_ROOT}/central"
    --endpoint "fl_iid|${TMP_ROOT}/fl_iid"
    --endpoint "dirichlet_severe|${TMP_ROOT}/dirichlet_severe"
    --endpoint "owner_extreme|${TMP_ROOT}/owner_extreme"
    --audit "${TMP_ROOT}/inventory.json"
    --output-dir "${TMP_ROOT}/report"
    --bootstrap-replicates 2000
    --seed 3407
    --semantic-drop-gate 0.05
    --localization-drop-gate 0.03
    --fixed-survival-drop-gate 0.05
    --wandb-project "ovod_p0_endpoint_gate_v1"
    --wandb-run-name "p0_endpoint_gate_job_${SLURM_JOB_ID}"
    --wandb-mode "${WANDB_MODE}"
)
if [[ -n "${WANDB_ENTITY}" ]]; then REPORT_ARGS+=(--wandb-entity "${WANDB_ENTITY}"); fi
python "${P0_SCRIPT}" report "${REPORT_ARGS[@]}" \
    > "${TMP_ROOT}/logs/report.log" 2>&1

# Only compact diagnostics go to HOME.  No output is written under /work and
# no duplicate zero-shot shard artifacts are retained.
cp -a "${TMP_ROOT}/inventory.json" "${FINAL_DIR}/"
cp -a "${TMP_ROOT}/report" "${FINAL_DIR}/"
cp -a "${TMP_ROOT}/logs" "${FINAL_DIR}/"
for label in zero_shot central fl_iid dirichlet_severe owner_extreme; do
    mkdir -p "${FINAL_DIR}/endpoints/${label}"
    cp -a "${TMP_ROOT}/${label}/${label}.manifest.json" "${FINAL_DIR}/endpoints/${label}/"
    cp -a "${TMP_ROOT}/${label}/${label}.per_gt.csv.gz" "${FINAL_DIR}/endpoints/${label}/"
    cp -a "${TMP_ROOT}/${label}/${label}.per_image.csv.gz" "${FINAL_DIR}/endpoints/${label}/"
done

python - "${FINAL_DIR}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
files = []
for path in sorted(p for p in root.rglob('*') if p.is_file()):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    files.append({'path': str(path.relative_to(root)), 'bytes': path.stat().st_size, 'sha256': digest})
payload = {'status': 'PASS', 'root': str(root), 'file_count': len(files), 'total_bytes': sum(x['bytes'] for x in files), 'files': files}
(root / 'ARTIFACT_MANIFEST.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps({'status': 'PASS', 'root': str(root), 'files': len(files), 'bytes': payload['total_bytes']}, indent=2))
PY

trap - EXIT
echo "P0_ENDPOINT_GATE_COMPLETE"
echo "result=${FINAL_DIR}/report/p0_endpoint_gate_summary.json"
echo "report=${FINAL_DIR}/report/P0_ENDPOINT_DIAGNOSTIC_REPORT.md"
