#!/usr/bin/env bash
#SBATCH --job-name=ovod_p0_4_assoc
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
umask 027

test -n "${SLURM_JOB_ID:-}"
case "$(hostname)" in
    *-lgn*) echo "Refusing to run P0-4 on a login node" >&2; exit 1 ;;
esac

NODE_TMP_ROOT="${SLURM_TMPDIR:-/tmp/RESEARCH_USER_ovod_p0_4_${SLURM_JOB_ID}}"
FINAL_ROOT="${OVOD_FL_RESULTS}/p0_confounder_association_v1"
FINAL_DIR="${FINAL_ROOT}/job_${SLURM_JOB_ID}"
TMP_ROOT="${NODE_TMP_ROOT}/p0_confounder_association_${SLURM_JOB_ID}"
case "${NODE_TMP_ROOT}" in /*) ;; *) echo "Temporary root must be absolute" >&2; exit 1 ;; esac
case "${TMP_ROOT}" in /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) ;; *) echo "Unsafe TMP_ROOT=${TMP_ROOT}" >&2; exit 1 ;; esac
case "${FINAL_ROOT}" in ${OVOD_FL_RESULTS}/*) ;; *) echo "Unsafe FINAL_ROOT" >&2; exit 1 ;; esac
mkdir -p "${TMP_ROOT}/eval" "${TMP_ROOT}/logs" "${FINAL_DIR}"

finish() {
    local status=$?
    if [[ "${status}" -ne 0 ]]; then
        printf 'FAILED exit=%s job=%s host=%s time=%s\n' \
            "${status}" "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" \
            > "${FINAL_DIR}/FAILED.txt"
        cp -a "${TMP_ROOT}/logs/." "${FINAL_DIR}/" 2>/dev/null || true
        find "${TMP_ROOT}/eval" -name 'metrics.base_novel_all.json' -type f \
            -exec cp --parents {} "${FINAL_DIR}" \; 2>/dev/null || true
    fi
    case "${TMP_ROOT}" in /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) rm -rf -- "${TMP_ROOT}" ;; esac
    exit "${status}"
}
trap finish EXIT

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

EVAL_SCRIPT="${OVOD_HOME}/scripts/evaluate_ovcoco.py"
ANALYSIS_SCRIPT="${OVOD_HOME}/scripts/p0_confounder_association.py"
SLURM_SCRIPT="${OVOD_HOME}/jobs/p0_confounder_association_v1.slurm"
P0_3_ROOT="${OVOD_FL_RESULTS}/p0_prompt_feature_drift_v1/job_295210"
CENTRAL_ROOT="${EXP_ROOT}/exp02_central_base_s3407_v2/training/central_base/weights"
ALL_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json"
BASE_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json"
NOVEL_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json"
VAL_IMAGES="${RAW_COCO_ROOT}/val2017"

ids=(central_epoch0 central_epoch3 central_epoch6 central_epoch9)
files=(epoch0.pt epoch3.pt epoch6.pt epoch9.pt)
expected_epochs=(0 3 6 9)
for required in \
    "${EVAL_SCRIPT}" "${ANALYSIS_SCRIPT}" "${SLURM_SCRIPT}" \
    "${P0_3_ROOT}/inventory.json" "${P0_3_ROOT}/p0_3_summary.json" \
    "${P0_3_ROOT}/p0_3_feature_summary.csv" "${P0_3_ROOT}/p0_3_image_bootstrap.csv" \
    "${P0_3_ROOT}/teacher_cache_manifest.json" \
    "${ALL_ANN}" "${BASE_ANN}" "${NOVEL_ANN}"; do
    test -s "${required}" || { echo "Missing required file: ${required}" >&2; exit 1; }
done
test -d "${VAL_IMAGES}"
for file in "${files[@]}" last.pt; do test -s "${CENTRAL_ROOT}/${file}"; done

available_kb="$(df -Pk "${NODE_TMP_ROOT}" | awk 'NR==2 {print $4}')"
if [[ -z "${available_kb}" || "${available_kb}" -lt 8388608 ]]; then
    echo "Need at least 8 GiB free node-local temporary space; available_kb=${available_kb}" >&2
    exit 1
fi

export TMPDIR="${NODE_TMP_ROOT}/python_tmp_${SLURM_JOB_ID}"
export WANDB_DIR="${TMP_ROOT}/wandb"
mkdir -p "${TMPDIR}" "${WANDB_DIR}"
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export NUMEXPR_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false

printf 'job=%s\nhost=%s\ntmp=%s\nfinal=%s\n' \
    "${SLURM_JOB_ID}" "$(hostname)" "${TMP_ROOT}" "${FINAL_DIR}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader > "${TMP_ROOT}/logs/gpus.txt"
df -h "${NODE_TMP_ROOT}" "${FINAL_ROOT}" > "${TMP_ROOT}/logs/disk_before.txt"
sha256sum "${EVAL_SCRIPT}" "${ANALYSIS_SCRIPT}" "${SLURM_SCRIPT}" \
    "${P0_3_ROOT}/inventory.json" "${P0_3_ROOT}/p0_3_summary.json" \
    "${P0_3_ROOT}/p0_3_feature_summary.csv" "${P0_3_ROOT}/p0_3_image_bootstrap.csv" \
    "${P0_3_ROOT}/teacher_cache_manifest.json" \
    > "${TMP_ROOT}/logs/input_sha256.txt"

# Ultralytics stores zero-based epoch metadata: epoch0.pt means one completed
# fine-tuning epoch.  Validate this before using completed epochs 1/4/7/10.
python - "${CENTRAL_ROOT}" <<'PY' > "${TMP_ROOT}/logs/central_checkpoint_metadata.json"
import gc, json, sys, torch
from pathlib import Path
root = Path(sys.argv[1])
expected = {'epoch0.pt': 0, 'epoch3.pt': 3, 'epoch6.pt': 6, 'epoch9.pt': 9}
rows = []
for name, want in expected.items():
    payload = torch.load(root / name, map_location='cpu', weights_only=False)
    got = int(payload.get('epoch', -999))
    if got != want:
        raise RuntimeError(f'{name}: expected checkpoint epoch={want}, got {got}')
    rows.append({'file': name, 'checkpoint_epoch': got, 'completed_epochs': got + 1})
    del payload
    gc.collect()
# Ultralytics may strip optimizer state from last.pt and replace epoch by -1.
# P0-3 independently binds last.pt to Central step 12 by its exact SHA.
payload = torch.load(root / 'last.pt', map_location='cpu', weights_only=False)
last_epoch = int(payload.get('epoch', -999))
if last_epoch not in {-1, 11}:
    raise RuntimeError(f'last.pt: expected checkpoint epoch -1 or 11, got {last_epoch}')
rows.append({'file': 'last.pt', 'checkpoint_epoch': last_epoch, 'completed_epochs': 12,
             'optimizer_stripped': last_epoch == -1})
print(json.dumps({'status': 'PASS', 'checkpoints': rows}, indent=2))
PY

original_visible="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -r -a gpu_tokens <<< "${original_visible}"
if [[ "${#gpu_tokens[@]}" -ne 4 ]]; then
    echo "Expected four allocated GPU tokens, got CUDA_VISIBLE_DEVICES=${original_visible}" >&2
    exit 1
fi

pids=()
for index in 0 1 2 3; do
    id="${ids[$index]}"
    checkpoint="${CENTRAL_ROOT}/${files[$index]}"
    CUDA_VISIBLE_DEVICES="${gpu_tokens[$index]}" python "${EVAL_SCRIPT}" \
        --repo-root "${YOLOE_REPO}" \
        --checkpoint "${checkpoint}" \
        --all-ann "${ALL_ANN}" \
        --base-ann "${BASE_ANN}" \
        --novel-ann "${NOVEL_ANN}" \
        --images-dir "${VAL_IMAGES}" \
        --output-dir "${TMP_ROOT}/eval/${id}" \
        --device 0 \
        --num-shards 1 \
        --shard-index 0 \
        --batch 16 \
        --imgsz 640 \
        --conf 0.001 \
        --iou 0.7 \
        --max-det 300 \
        --workers 3 \
        --limit 0 \
        --wandb-project ovod_p0_confounder_association_v1 \
        --wandb-group central_intermediate_formal \
        --wandb-run-name "${id}_job_${SLURM_JOB_ID}" \
        --wandb-mode disabled \
        --no-wandb-required \
        > "${TMP_ROOT}/logs/${id}.log" 2>&1 &
    pids+=("$!")
done
for index in 0 1 2 3; do
    if ! wait "${pids[$index]}"; then
        echo "${ids[$index]} formal evaluation failed; see its log" >&2
        exit 1
    fi
done

WANDB_ARGS=(
    --wandb-project ovod_p0_confounder_association_v1
    --wandb-run-name "p0_4_confounder_association_job_${SLURM_JOB_ID}"
    --wandb-mode "${WANDB_MODE}"
)
if [[ -n "${WANDB_ENTITY}" ]]; then WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}"); fi
if [[ "${WANDB_REQUIRED:-1}" == "1" ]]; then WANDB_ARGS+=(--wandb-required); else WANDB_ARGS+=(--no-wandb-required); fi

python "${ANALYSIS_SCRIPT}" report \
    --p0-3-root "${P0_3_ROOT}" \
    --central-report "central_epoch0|${TMP_ROOT}/eval/central_epoch0/metrics.base_novel_all.json" \
    --central-report "central_epoch3|${TMP_ROOT}/eval/central_epoch3/metrics.base_novel_all.json" \
    --central-report "central_epoch6|${TMP_ROOT}/eval/central_epoch6/metrics.base_novel_all.json" \
    --central-report "central_epoch9|${TMP_ROOT}/eval/central_epoch9/metrics.base_novel_all.json" \
    --output-dir "${TMP_ROOT}/report" \
    --seed 3407 \
    --base-calipers 0.001 0.002 0.005 \
    "${WANDB_ARGS[@]}" \
    > "${TMP_ROOT}/logs/report.log" 2>&1

test -s "${TMP_ROOT}/report/p0_4_summary.json"
test -s "${TMP_ROOT}/report/P0_4_CONFOUNDER_ASSOCIATION_REPORT.md"
python - "${TMP_ROOT}/report/p0_4_summary.json" <<'PY'
import json, sys
x = json.load(open(sys.argv[1], encoding='utf-8'))
if x.get('status') != 'PASS':
    raise SystemExit(f"P0-4 report did not pass integrity gates: {x.get('status')}")
print('P0_4_INTEGRITY_PASS')
PY

cp -a "${TMP_ROOT}/report/." "${FINAL_DIR}/"
cp -a "${TMP_ROOT}/logs" "${FINAL_DIR}/"
mkdir -p "${FINAL_DIR}/central_formal_evaluations"
for id in "${ids[@]}"; do
    mkdir -p "${FINAL_DIR}/central_formal_evaluations/${id}"
    cp -a "${TMP_ROOT}/eval/${id}/metrics.base_novel_all.json" \
        "${TMP_ROOT}/eval/${id}/predictions.all65.manifest.json" \
        "${FINAL_DIR}/central_formal_evaluations/${id}/"
done

sha256sum "${CENTRAL_ROOT}/epoch0.pt" "${CENTRAL_ROOT}/epoch3.pt" \
    "${CENTRAL_ROOT}/epoch6.pt" "${CENTRAL_ROOT}/epoch9.pt" "${CENTRAL_ROOT}/last.pt" \
    > "${FINAL_DIR}/central_checkpoint_sha256_after.txt"
df -h "${NODE_TMP_ROOT}" "${FINAL_ROOT}" > "${FINAL_DIR}/disk_after.txt"

python - "${FINAL_DIR}" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
files = []
for path in sorted(p for p in root.rglob('*') if p.is_file()):
    if path.stat().st_size > 20 * 1024 * 1024:
        raise RuntimeError(f'Unexpected large retained artifact: {path}')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    files.append({'path': str(path.relative_to(root)), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()})
payload = {'status': 'PASS', 'root': str(root), 'file_count': len(files), 'total_bytes': sum(x['bytes'] for x in files), 'files': files}
(root / 'ARTIFACT_MANIFEST.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps({'status': 'PASS', 'files': len(files), 'bytes': payload['total_bytes']}, indent=2))
PY

trap - EXIT
case "${TMP_ROOT}" in /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) rm -rf -- "${TMP_ROOT}" ;; esac
echo "P0_4_CONFOUNDER_ASSOCIATION_COMPLETE"
echo "result=${FINAL_DIR}/p0_4_summary.json"
echo "report=${FINAL_DIR}/P0_4_CONFOUNDER_ASSOCIATION_REPORT.md"
