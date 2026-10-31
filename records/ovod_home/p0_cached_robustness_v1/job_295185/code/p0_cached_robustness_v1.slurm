#!/usr/bin/env bash
#SBATCH --job-name=ovod_p0_2_robust
# ${SLURM_ACCOUNT} is not authorized on Nano4's NGS CPU-only partitions. The dev GPU
# partition is the smallest valid wallet/partition combination; analysis still
# runs on CPU and requests only one GPU to satisfy the partition policy.
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=0-00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
umask 027

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "SLURM_JOB_ID is missing; submit this file with sbatch" >&2
    exit 1
fi
case "$(hostname)" in
    *-lgn*) echo "Refusing to run P0-2 analysis on a login node" >&2; exit 1 ;;
esac

# P0-2 is a cached CPU-only analysis. Temporary tables, plots, W&B staging,
# and bootstrap work all stay on compute-node local storage. Nothing is
# written to the nearly-full /work filesystem.
NODE_TMP_ROOT="${SLURM_TMPDIR:-/tmp/RESEARCH_USER_ovod_p0_2_${SLURM_JOB_ID}}"
case "${NODE_TMP_ROOT}" in
    /*) ;;
    *) echo "Node temporary root must be absolute: ${NODE_TMP_ROOT}" >&2; exit 1 ;;
esac

PROJECT_ROOT="${YOLOE_FRAMEWORK_ROOT}/OVOD"
SOURCE_ROOT="${P0_SOURCE_ROOT:-${OVOD_FL_RESULTS}/p0_endpoint_gate_v1/job_295099}"
FINAL_ROOT="${OVOD_FL_RESULTS}/p0_cached_robustness_v1"
FINAL_DIR="${FINAL_ROOT}/job_${SLURM_JOB_ID}"
TMP_ROOT="${NODE_TMP_ROOT}/p0_cached_robustness_${SLURM_JOB_ID}"
TMP_OUTPUT="${TMP_ROOT}/analysis"

if [[ -e "${FINAL_DIR}" ]]; then
    echo "Refusing to overwrite existing result directory: ${FINAL_DIR}" >&2
    exit 1
fi
mkdir -p "${FINAL_DIR}" "${TMP_ROOT}/logs"

record_failure() {
    local status=$?
    if [[ "${status}" -ne 0 ]]; then
        printf 'FAILED exit=%s job=%s host=%s time=%s\n' \
            "${status}" "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" \
            > "${FINAL_DIR}/FAILED.txt"
        if [[ -d "${TMP_ROOT}/logs" ]]; then
            cp -a "${TMP_ROOT}/logs/." "${FINAL_DIR}/" || true
        fi
        if [[ -d "${TMP_OUTPUT}" ]]; then
            mkdir -p "${FINAL_DIR}/partial_analysis"
            cp -a "${TMP_OUTPUT}/." "${FINAL_DIR}/partial_analysis/" || true
        fi
    fi
    exit "${status}"
}
trap record_failure EXIT

source "${PROJECT_ROOT}/config/experiment.env"
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

ANALYSIS_SCRIPT="${PROJECT_ROOT}/scripts/p0_cached_robustness.py"
SLURM_SCRIPT="${PROJECT_ROOT}/jobs/p0_cached_robustness_v1.slurm"
for required in \
    "${ANALYSIS_SCRIPT}" \
    "${SLURM_SCRIPT}" \
    "${SOURCE_ROOT}/ARTIFACT_MANIFEST.json" \
    "${SOURCE_ROOT}/report/p0_endpoint_gate_summary.json"; do
    test -s "${required}"
done

export TMPDIR="${NODE_TMP_ROOT}/python_tmp_${SLURM_JOB_ID}"
export WANDB_DIR="${TMP_ROOT}/wandb"
export MPLCONFIGDIR="${TMP_ROOT}/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${MPLCONFIGDIR}"

printf 'job_id=%s\nhost=%s\nsource=%s\ntemporary=%s\nfinal=%s\n' \
    "${SLURM_JOB_ID}" "$(hostname)" "${SOURCE_ROOT}" "${TMP_ROOT}" "${FINAL_DIR}"

WANDB_ARGS=(
    --wandb-project "ovod_p0_cached_robustness_v1"
    --wandb-run-name "p0_cached_robustness_job_${SLURM_JOB_ID}"
    --wandb-mode "${WANDB_MODE:-online}"
)
if [[ -n "${WANDB_ENTITY:-}" ]]; then
    WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}")
fi
if [[ "${WANDB_REQUIRED:-0}" == "1" ]]; then
    WANDB_ARGS+=(--wandb-required)
fi

python "${ANALYSIS_SCRIPT}" \
    --source-root "${SOURCE_ROOT}" \
    --output-dir "${TMP_OUTPUT}" \
    --bootstrap-replicates 2000 \
    --seed 3407 \
    "${WANDB_ARGS[@]}" \
    > "${TMP_ROOT}/logs/p0_2_analysis.log" 2>&1

# Retain only the compact report products under HOME. The 16 MB source cache
# remains referenced in place and is not duplicated.
cp -a "${TMP_OUTPUT}/." "${FINAL_DIR}/"
cp -a "${TMP_ROOT}/logs" "${FINAL_DIR}/"
mkdir -p "${FINAL_DIR}/code"
cp -a "${ANALYSIS_SCRIPT}" "${FINAL_DIR}/code/"
cp -a "${SLURM_SCRIPT}" "${FINAL_DIR}/code/"

python - "${FINAL_DIR}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
files = []
for path in sorted(item for item in root.rglob('*') if item.is_file()):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    files.append({
        'path': str(path.relative_to(root)),
        'bytes': path.stat().st_size,
        'sha256': digest,
    })
payload = {
    'status': 'PASS',
    'root': str(root),
    'file_count': len(files),
    'total_bytes': sum(item['bytes'] for item in files),
    'files': files,
}
(root / 'ARTIFACT_MANIFEST.json').write_text(
    json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8'
)
print(json.dumps(payload, indent=2))
PY

test -s "${FINAL_DIR}/p0_2_summary.json"
test -s "${FINAL_DIR}/P0_2_ROBUSTNESS_REPORT.md"
trap - EXIT
echo "P0_2_CACHED_ROBUSTNESS_COMPLETE"
echo "result=${FINAL_DIR}/p0_2_summary.json"
echo "report=${FINAL_DIR}/P0_2_ROBUSTNESS_REPORT.md"
