#!/usr/bin/env bash
#SBATCH --job-name=ovod_p0_3_drift
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Revised P0-3: direct teacher-to-student drift at teacher-selected,
# prompt-aligned YOLOE visual features.  The frozen zero-shot teacher is run
# once on a deterministic 2,000-image subset.  Its transient top-300 cache is
# then reused to scan 41 saved states (5 Central + 12 each IID, Dirichlet
# Severe, and owner-Extreme), four states at a time on four GPUs.

set -Eeuo pipefail
umask 027

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "SLURM_JOB_ID is missing; submit this file with sbatch" >&2
    exit 1
fi
case "$(hostname)" in
    *-lgn*) echo "Refusing to run P0-3 inference on a login node" >&2; exit 1 ;;
esac
if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 3) )); then
    echo "Bash 4.3 or newer is required for robust parallel-worker waits" >&2
    exit 1
fi

PROJECT_ROOT="${YOLOE_FRAMEWORK_ROOT}/OVOD"
FINAL_ROOT="${OVOD_FL_RESULTS}/p0_prompt_feature_drift_v1"
FINAL_DIR="${FINAL_ROOT}/job_${SLURM_JOB_ID}"

# Nano4 does not always export SLURM_TMPDIR.  The fallback is an exact,
# job-specific directory on compute-node /tmp.  Temporary teacher features,
# Python caches, plots, and W&B staging never use /work.
if [[ -n "${SLURM_TMPDIR:-}" ]]; then
    NODE_TMP_ROOT="${SLURM_TMPDIR}"
else
    NODE_TMP_ROOT="/tmp/RESEARCH_USER_ovod_p0_3_${SLURM_JOB_ID}"
fi
TMP_ROOT="${NODE_TMP_ROOT}/p0_prompt_feature_drift_${SLURM_JOB_ID}"
TEACHER_CACHE="${TMP_ROOT}/teacher_cache"
STUDENT_ROOT="${TMP_ROOT}/students"
REPORT_ROOT="${TMP_ROOT}/report"

case "${NODE_TMP_ROOT}" in
    /*) ;;
    *) echo "Node temporary root must be absolute: ${NODE_TMP_ROOT}" >&2; exit 1 ;;
esac
case "${TMP_ROOT}" in
    /work|/work/*) echo "Refusing to place temporary P0-3 data under /work: ${TMP_ROOT}" >&2; exit 1 ;;
    /tmp/*) ;;
    "${SLURM_TMPDIR:-/__unset__}"/*) ;;
    *) echo "Unexpected compute-node temporary path: ${TMP_ROOT}" >&2; exit 1 ;;
esac
case "${FINAL_DIR}" in
    ${OVOD_FL_RESULTS}/p0_prompt_feature_drift_v1/job_*) ;;
    *) echo "Unexpected final result path: ${FINAL_DIR}" >&2; exit 1 ;;
esac
if [[ -e "${FINAL_DIR}" ]]; then
    echo "Refusing to overwrite existing result directory: ${FINAL_DIR}" >&2
    exit 1
fi
mkdir -p "${FINAL_DIR}" "${TMP_ROOT}/logs" "${STUDENT_ROOT}"

ACTIVE_PIDS=()
cleanup_children() {
    local pid
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then kill "${pid}" 2>/dev/null || true; fi
    done
    for pid in "${ACTIVE_PIDS[@]:-}"; do wait "${pid}" 2>/dev/null || true; done
    ACTIVE_PIDS=()
}

copy_failure_provenance() {
    local status=$?
    trap - EXIT INT TERM
    cleanup_children
    if [[ "${status}" -ne 0 ]]; then
        printf 'FAILED exit=%s job=%s host=%s time=%s\n' \
            "${status}" "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" \
            > "${FINAL_DIR}/FAILED.txt"
        [[ -d "${TMP_ROOT}/logs" ]] && cp -a "${TMP_ROOT}/logs/." "${FINAL_DIR}/" || true
        [[ -s "${TMP_ROOT}/job_manifest.json" ]] && cp -a "${TMP_ROOT}/job_manifest.json" "${FINAL_DIR}/" || true
        [[ -s "${TMP_ROOT}/inventory.json" ]] && cp -a "${TMP_ROOT}/inventory.json" "${FINAL_DIR}/" || true
        if [[ -s "${TEACHER_CACHE}/teacher.manifest.json" ]]; then
            cp -a "${TEACHER_CACHE}/teacher.manifest.json" "${FINAL_DIR}/teacher_cache_manifest.json" || true
        fi
        # A late W&B/network failure must not discard completed GPU results.
        # Preserve only already-compact artifacts; never copy the multi-GiB
        # teacher/image cache into HOME.
        if [[ -d "${REPORT_ROOT}" ]]; then
            mkdir -p "${FINAL_DIR}/partial_report"
            cp -a "${REPORT_ROOT}/." "${FINAL_DIR}/partial_report/" || true
        fi
        if [[ -d "${STUDENT_ROOT}" ]]; then
            local student_bytes
            student_bytes="$(du -sb "${STUDENT_ROOT}" 2>/dev/null | awk '{print $1}')"
            if [[ "${student_bytes:-0}" =~ ^[0-9]+$ ]] && (( student_bytes < 512 * 1024 * 1024 )); then
                mkdir -p "${FINAL_DIR}/partial_students"
                cp -a "${STUDENT_ROOT}/." "${FINAL_DIR}/partial_students/" || true
            fi
        fi
    fi
    # Delete only this validated, job-specific compute-node directory.  The
    # large teacher cache must never survive into HOME or /work.
    case "${TMP_ROOT}" in
        /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) rm -rf -- "${TMP_ROOT}" || true ;;
    esac
    exit "${status}"
}
trap copy_failure_provenance EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

source "${PROJECT_ROOT}/config/experiment.env"
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

P0_SCRIPT="${PROJECT_ROOT}/scripts/p0_prompt_feature_drift.py"
PROMPT_GUARD_SCRIPT="${PROJECT_ROOT}/scripts/prompt_guard.py"
SLURM_SCRIPT="${PROJECT_ROOT}/jobs/p0_prompt_feature_drift_v1.slurm"
ALL_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json"
BASE_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json"
NOVEL_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json"
VAL_IMAGES="${RAW_COCO_ROOT}/val2017"
ZS_REPORT="${EXP_ROOT}/exp01_zeroshot_s3407_v2/summary.json"

# Central is read-only under /work.  FL checkpoints and their canonical round
# manifests/reports are compacted under HOME.  The audit command resolves the
# promoted checkpoint and evaluation report from round_manifest.json and
# verifies every declared SHA; it never assumes attempt_001.
CENTRAL_ROOT="${CENTRAL_ROOT:-${EXP_ROOT}/exp02_central_base_s3407_v2}"
IID_ROOT="${IID_ROOT:-${FL_EXP_ROOT}/exp04_fl_iid_s3407_v2}"
DIRICHLET_ROOT="${DIRICHLET_ROOT:-${FL_EXP_ROOT}/exp07_fl_severe_s3407_v2}"
EXTREME_ROOT="${EXTREME_ROOT:-${FL_EXP_ROOT}/exp08_fl_noniid_owner_extreme_s3407_v2}"

for required_file in \
    "${P0_SCRIPT}" "${PROMPT_GUARD_SCRIPT}" "${SLURM_SCRIPT}" "${INITIAL_CHECKPOINT}" "${ZS_REPORT}" \
    "${ALL_ANN}" "${BASE_ANN}" "${NOVEL_ANN}" \
    "${CENTRAL_ROOT}/training/central_base/weights/epoch0.pt" \
    "${CENTRAL_ROOT}/training/central_base/weights/epoch3.pt" \
    "${CENTRAL_ROOT}/training/central_base/weights/epoch6.pt" \
    "${CENTRAL_ROOT}/training/central_base/weights/epoch9.pt" \
    "${CENTRAL_ROOT}/training/central_base/weights/last.pt" \
    "${IID_ROOT}/run_manifest.json" \
    "${DIRICHLET_ROOT}/run_manifest.json" \
    "${EXTREME_ROOT}/run_manifest.json"; do
    if [[ ! -s "${required_file}" ]]; then
        echo "Required input is missing or empty: ${required_file}" >&2
        exit 1
    fi
done
[[ -d "${VAL_IMAGES}" ]] || { echo "Validation images are missing: ${VAL_IMAGES}" >&2; exit 1; }

# The float16 top-300 teacher features are approximately 0.6 GiB.  A transient
# uint8 cache of the exact 2,000 preprocessed inputs adds about 2.3 GiB, avoids
# repeatedly decoding images for 41 states, and guarantees identical teacher/
# student input tensors.  Leave headroom for concurrent workers while keeping
# every such cache off /work and HOME.
free_kib() { df -Pk "$1" | awk 'NR==2 {print $4}'; }
TMP_FREE_KIB="$(free_kib "${NODE_TMP_ROOT}")"
HOME_FREE_KIB="$(free_kib "${FINAL_ROOT}")"
if (( TMP_FREE_KIB < 8 * 1024 * 1024 )); then
    echo "Insufficient compute-node temporary space: ${TMP_FREE_KIB} KiB free; need at least 8 GiB" >&2
    exit 1
fi
if (( HOME_FREE_KIB < 512 * 1024 )); then
    echo "Insufficient HOME space for compact P0-3 reports: ${HOME_FREE_KIB} KiB free" >&2
    exit 1
fi

export TMPDIR="${TMP_ROOT}/python_tmp"
export PYTHONPYCACHEPREFIX="${TMP_ROOT}/pycache"
export WANDB_DIR="${TMP_ROOT}/wandb"
export WANDB_CACHE_DIR="${TMP_ROOT}/wandb_cache"
export MPLCONFIGDIR="${TMP_ROOT}/matplotlib"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export NUMEXPR_NUM_THREADS=3
mkdir -p "${TMPDIR}" "${PYTHONPYCACHEPREFIX}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${MPLCONFIGDIR}"

# Preserve Slurm's physical/UUID GPU allocation instead of assuming that this
# job received host GPUs 0..3.  Every worker is later given one allocated token
# and consequently addresses it as logical cuda:0.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_TOKENS <<< "${CUDA_VISIBLE_DEVICES}"
else
    GPU_TOKENS=(0 1 2 3)
fi
if [[ "${#GPU_TOKENS[@]}" -ne 4 ]]; then
    echo "Expected four Slurm-allocated GPUs, got: ${CUDA_VISIBLE_DEVICES:-<unset>}" >&2
    exit 1
fi

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader \
    > "${TMP_ROOT}/logs/gpus.txt"
df -h "${NODE_TMP_ROOT}" "${FINAL_ROOT}" > "${TMP_ROOT}/logs/disk_before.txt"

python - \
    "${TMP_ROOT}/job_manifest.json" "${SLURM_SCRIPT}" "${P0_SCRIPT}" "${PROMPT_GUARD_SCRIPT}" \
    "${INITIAL_CHECKPOINT}" "${ZS_REPORT}" "${ALL_ANN}" "${CENTRAL_ROOT}" \
    "${IID_ROOT}" "${DIRICHLET_ROOT}" "${EXTREME_ROOT}" \
    "${TMP_ROOT}" "${FINAL_DIR}" <<'PY'
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

(output, slurm_script, python_script, prompt_guard_script, teacher, teacher_report, all_ann, central, iid,
 dirichlet, extreme, temporary, final) = map(Path, sys.argv[1:])

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

payload = {
    "schema_version": 1,
    "stage": "P0-3_prompt_aligned_feature_drift",
    "status": "running",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "job_id": os.environ["SLURM_JOB_ID"],
    "job_name": os.environ.get("SLURM_JOB_NAME"),
    "hostname": platform.node(),
    "resources": {"nodes": 1, "gpus": 4, "cpus": 12},
    "protocol": {
        "seed": 3407,
        "subset_size": 2000,
        "subset_method": "deterministic_hash_without_GT_selection",
        "image_size": 640,
        "feature_inference_batch": 16,
        "teacher_top_k": 300,
        "reported_k": [50, 100, 300],
        "teacher_cache_dtype": "float16",
        "teacher_selection": "top semantic activity under frozen All-65 text vocabulary",
        "student_locations": "identical teacher-selected scale/anchor locations",
        "direct_drift": "1-cosine(student_visual_feature,teacher_visual_feature)",
        "states": {"central": 5, "iid": 12, "severe": 12, "extreme": 12},
        "formal_ap_policy": "reuse canonical FL reports; do not rerun zero-shot or FL AP; central intermediate AP unavailable",
    },
    "code": {
        "slurm_script": str(slurm_script),
        "slurm_script_sha256": digest(slurm_script),
        "python_script": str(python_script),
        "python_script_sha256": digest(python_script),
        "prompt_guard_script": str(prompt_guard_script),
        "prompt_guard_script_sha256": digest(prompt_guard_script),
    },
    "inputs": {
        "teacher_checkpoint": str(teacher),
        "teacher_checkpoint_sha256": digest(teacher),
        "teacher_formal_report": str(teacher_report),
        "teacher_formal_report_sha256": digest(teacher_report),
        "all_annotation": str(all_ann),
        "all_annotation_sha256": digest(all_ann),
        "central_root": str(central),
        "fl_iid_root": str(iid),
        "dirichlet_severe_root": str(dirichlet),
        "owner_extreme_root": str(extreme),
    },
    "storage": {"temporary": str(temporary), "final": str(final), "writes_to_work": False},
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

printf 'job_id=%s\nhost=%s\ntemporary=%s\nfinal=%s\n' \
    "${SLURM_JOB_ID}" "$(hostname)" "${TMP_ROOT}" "${FINAL_DIR}"

# 1. Resolve and validate all saved states before spending GPU time.  For FL,
# both the promoted checkpoint SHA and the formal per-round metrics/report SHA
# must agree with the canonical round manifest.
python "${P0_SCRIPT}" audit \
    --repo-root "${YOLOE_REPO}" \
    --teacher-checkpoint "${INITIAL_CHECKPOINT}" \
    --teacher-report "${ZS_REPORT}" \
    --all-ann "${ALL_ANN}" \
    --base-ann "${BASE_ANN}" \
    --novel-ann "${NOVEL_ANN}" \
    --central-root "${CENTRAL_ROOT}" \
    --fl-run "iid|${IID_ROOT}" \
    --fl-run "severe|${DIRICHLET_ROOT}" \
    --fl-run "extreme|${EXTREME_ROOT}" \
    --expected-fl-rounds 12 \
    --output "${TMP_ROOT}/inventory.json" \
    > "${TMP_ROOT}/logs/audit.log" 2>&1

# Extract a deterministic queue and fail closed unless the inventory contains
# exactly the pre-registered 5 + 12 + 12 + 12 states.  checkpoint_id is the
# only identifier passed to workers; paths and hashes stay inventory-owned.
python - "${TMP_ROOT}/inventory.json" "${TMP_ROOT}/checkpoint_queue.txt" <<'PY'
import json
import re
import sys
from collections import Counter
from pathlib import Path

inventory_path, queue_path = map(Path, sys.argv[1:])
payload = json.loads(inventory_path.read_text(encoding="utf-8"))
records = payload.get("checkpoints")
if not isinstance(records, list):
    raise SystemExit("inventory.checkpoints must be a list")
expected = {"central": 5, "iid": 12, "severe": 12, "extreme": 12}
counts = Counter(str(item.get("trajectory")) for item in records)
if counts != Counter(expected):
    raise SystemExit(f"checkpoint inventory count mismatch: got {dict(counts)}, expected {expected}")
ids = [str(item.get("checkpoint_id", "")) for item in records]
if len(ids) != 41 or len(set(ids)) != 41:
    raise SystemExit("checkpoint IDs must contain exactly 41 unique entries")
for checkpoint_id in ids:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", checkpoint_id):
        raise SystemExit(f"unsafe checkpoint_id: {checkpoint_id!r}")
for trajectory in ("iid", "severe", "extreme"):
    steps = sorted(int(item["step"]) for item in records if item["trajectory"] == trajectory)
    if steps != list(range(1, 13)):
        raise SystemExit(f"{trajectory} steps are not exactly 1..12: {steps}")
order = {"central": 0, "iid": 1, "severe": 2, "extreme": 3}
records.sort(key=lambda item: (order[item["trajectory"]], int(item["step"]), item["checkpoint_id"]))
queue_path.write_text("".join(f"{item['checkpoint_id']}\n" for item in records), encoding="utf-8")
print(json.dumps({"status": "PASS", "counts": dict(counts), "total": len(records)}, sort_keys=True))
PY

# 2. One frozen-teacher pass.  The cache contains only top-300 teacher-selected
# prompt-aligned float16 features and anchor metadata for the deterministic
# subset.  It is local scratch and will be destroyed after the compact report.
CUDA_VISIBLE_DEVICES="${GPU_TOKENS[0]}" python "${P0_SCRIPT}" teacher \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${INITIAL_CHECKPOINT}" \
    --all-ann "${ALL_ANN}" \
    --images-dir "${VAL_IMAGES}" \
    --output-dir "${TEACHER_CACHE}" \
    --subset-size 2000 \
    --subset-method hash \
    --seed 3407 \
    --imgsz 640 \
    --batch 16 \
    --top-k 300 \
    --cache-dtype float16 \
    --device cuda:0 \
    --cpu-threads 3 \
    > "${TMP_ROOT}/logs/teacher.log" 2>&1
test -s "${TEACHER_CACHE}/teacher.manifest.json"

# 3. Scan all states in waves of four.  Each subprocess sees exactly one GPU
# and at most three CPU threads.  wait -n detects the first failing worker,
# terminates the rest of that wave, and prevents later waves from starting.
mapfile -t CHECKPOINT_IDS < "${TMP_ROOT}/checkpoint_queue.txt"
if [[ "${#CHECKPOINT_IDS[@]}" -ne 41 ]]; then
    echo "Expected 41 queued checkpoints, got ${#CHECKPOINT_IDS[@]}" >&2
    exit 1
fi

run_wave() {
    local start="$1"
    local gpu index checkpoint_id output_dir remaining wave_status
    local -a wave_ids=()
    ACTIVE_PIDS=()

    for gpu in 0 1 2 3; do
        index=$((start + gpu))
        (( index < ${#CHECKPOINT_IDS[@]} )) || break
        checkpoint_id="${CHECKPOINT_IDS[$index]}"
        output_dir="${STUDENT_ROOT}/${checkpoint_id}"
        CUDA_VISIBLE_DEVICES="${GPU_TOKENS[$gpu]}" python "${P0_SCRIPT}" student \
            --repo-root "${YOLOE_REPO}" \
            --inventory "${TMP_ROOT}/inventory.json" \
            --checkpoint-id "${checkpoint_id}" \
            --teacher-cache "${TEACHER_CACHE}" \
            --output-dir "${output_dir}" \
            --k-values 50,100,300 \
            --batch 16 \
            --seed 3407 \
            --device cuda:0 \
            --cpu-threads 3 \
            > "${TMP_ROOT}/logs/student_${checkpoint_id}.log" 2>&1 &
        ACTIVE_PIDS+=("$!")
        wave_ids+=("${checkpoint_id}")
    done

    remaining="${#ACTIVE_PIDS[@]}"
    while (( remaining > 0 )); do
        set +e
        wait -n
        wave_status=$?
        set -e
        if (( wave_status != 0 )); then
            echo "A P0-3 student worker failed in wave: ${wave_ids[*]}" >&2
            cleanup_children
            return "${wave_status}"
        fi
        remaining=$((remaining - 1))
    done
    # Every child has been reaped by wait -n; clear stale PIDs so the EXIT trap
    # cannot signal a later process that happens to reuse a PID.
    ACTIVE_PIDS=()
}

for ((wave_start=0; wave_start<${#CHECKPOINT_IDS[@]}; wave_start+=4)); do
    echo "P0_3_WAVE start=${wave_start} ids=${CHECKPOINT_IDS[*]:wave_start:4}"
    run_wave "${wave_start}"
done

# 4. A single report process creates one W&B run for the entire experiment.
# Existing canonical FL AP is attached where available; neither zero-shot nor
# per-round FL AP is recomputed.  Central intermediate AP remains explicitly
# unavailable rather than being substituted with incompatible training curves.
if [[ "${WANDB_MODE:-online}" != "online" ]]; then
    echo "P0-3 requires online W&B logging; WANDB_MODE=${WANDB_MODE:-<unset>}" >&2
    exit 1
fi
WANDB_ARGS=(
    --wandb-project "ovod_p0_prompt_feature_drift_v1"
    --wandb-run-name "p0_prompt_feature_drift_job_${SLURM_JOB_ID}"
    --wandb-mode "${WANDB_MODE:-online}"
    --wandb-required
)
if [[ -n "${WANDB_ENTITY:-}" ]]; then WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}"); fi

python "${P0_SCRIPT}" report \
    --inventory "${TMP_ROOT}/inventory.json" \
    --teacher-cache "${TEACHER_CACHE}" \
    --student-root "${STUDENT_ROOT}" \
    --output-dir "${REPORT_ROOT}" \
    --bootstrap-replicates 2000 \
    --seed 3407 \
    "${WANDB_ARGS[@]}" \
    > "${TMP_ROOT}/logs/report.log" 2>&1

test -s "${REPORT_ROOT}/p0_3_summary.json"
test -s "${REPORT_ROOT}/P0_3_PROMPT_FEATURE_DRIFT_REPORT.md"

# Students retain only compact per-image drift summaries.  Fail closed if an
# implementation accidentally emits a feature-sized artifact before copying
# anything to HOME.
STUDENT_BYTES="$(du -sb "${STUDENT_ROOT}" | awk '{print $1}')"
REPORT_BYTES="$(du -sb "${REPORT_ROOT}" | awk '{print $1}')"
if (( STUDENT_BYTES > 512 * 1024 * 1024 )); then
    echo "Student outputs are unexpectedly large (${STUDENT_BYTES} bytes); refusing HOME copy" >&2
    exit 1
fi
if (( REPORT_BYTES > 256 * 1024 * 1024 )); then
    echo "Report outputs are unexpectedly large (${REPORT_BYTES} bytes); refusing HOME copy" >&2
    exit 1
fi
HOME_FREE_KIB="$(free_kib "${FINAL_ROOT}")"
COPY_REQUIRED_KIB=$(((STUDENT_BYTES + REPORT_BYTES + 1023) / 1024 + 128 * 1024))
if (( HOME_FREE_KIB < COPY_REQUIRED_KIB )); then
    echo "Insufficient HOME space for verified compact copy: have ${HOME_FREE_KIB} KiB, need ${COPY_REQUIRED_KIB} KiB" >&2
    exit 1
fi

mkdir -p "${FINAL_DIR}/code" "${FINAL_DIR}/students"
cp -a "${TMP_ROOT}/inventory.json" "${FINAL_DIR}/"
cp -a "${TMP_ROOT}/job_manifest.json" "${FINAL_DIR}/"
cp -a "${TEACHER_CACHE}/teacher.manifest.json" "${FINAL_DIR}/teacher_cache_manifest.json"
cp -a "${REPORT_ROOT}/." "${FINAL_DIR}/"
cp -a "${STUDENT_ROOT}/." "${FINAL_DIR}/students/"
cp -a "${TMP_ROOT}/logs" "${FINAL_DIR}/"
cp -a "${P0_SCRIPT}" "${FINAL_DIR}/code/"
cp -a "${PROMPT_GUARD_SCRIPT}" "${FINAL_DIR}/code/"
cp -a "${SLURM_SCRIPT}" "${FINAL_DIR}/code/"
df -h "${NODE_TMP_ROOT}" "${FINAL_ROOT}" > "${FINAL_DIR}/disk_after.txt"

python - "${FINAL_DIR}" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1]).resolve()
job_manifest_path = root / "job_manifest.json"
job_manifest = json.loads(job_manifest_path.read_text(encoding="utf-8"))
job_manifest["status"] = "complete"
job_manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
job_manifest_path.write_text(json.dumps(job_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

files = []
for path in sorted(item for item in root.rglob("*") if item.is_file()):
    if path.name == "ARTIFACT_MANIFEST.json":
        continue
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    files.append({
        "path": str(path.relative_to(root)),
        "bytes": path.stat().st_size,
        "sha256": h.hexdigest(),
    })
payload = {
    "status": "PASS",
    "root": str(root),
    "file_count": len(files),
    "total_bytes": sum(item["bytes"] for item in files),
    "large_teacher_cache_retained": False,
    "files": files,
}
(root / "ARTIFACT_MANIFEST.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps({key: payload[key] for key in ("status", "root", "file_count", "total_bytes")}, indent=2))
PY

# Remove the roughly 3 GiB teacher feature/input cache and all other local
# scratch only after the compact, hashed HOME artifact is complete.
trap - EXIT INT TERM
cleanup_children
case "${TMP_ROOT}" in
    /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) rm -rf -- "${TMP_ROOT}" ;;
esac

echo "P0_3_PROMPT_FEATURE_DRIFT_COMPLETE"
echo "result=${FINAL_DIR}/p0_3_summary.json"
echo "report=${FINAL_DIR}/P0_3_PROMPT_FEATURE_DRIFT_REPORT.md"
