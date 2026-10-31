#!/usr/bin/env bash
#SBATCH --job-name=ovod_p0_5_wise
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# P0-5 WiSE-FT diagnostic.  Six interior interpolation points are built only
# on compute-node scratch: Central/IID endpoint x alpha={0.25,0.50,0.75}.
# Alpha 0 and 1 are reused from the already formal P0-3/P0-4 evidence and are
# never re-evaluated.  One frozen-teacher cache is shared by all six students.

set -Eeuo pipefail
umask 027

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "SLURM_JOB_ID is missing; submit with sbatch" >&2
    exit 1
fi
case "$(hostname)" in
    *-lgn*) echo "Refusing to run P0-5 on a login node" >&2; exit 1 ;;
esac
if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 3) )); then
    echo "Bash 4.3 or newer is required" >&2
    exit 1
fi

PROJECT_ROOT="${YOLOE_FRAMEWORK_ROOT}/OVOD"
P0_3_ROOT="${P0_3_ROOT:-${OVOD_FL_RESULTS}/p0_prompt_feature_drift_v1/job_295210}"
P0_4_ROOT="${P0_4_ROOT:-${OVOD_FL_RESULTS}/p0_confounder_association_v1/job_295229}"
FINAL_ROOT="${OVOD_FL_RESULTS}/p0_wise_ft_v1"
FINAL_DIR="${FINAL_ROOT}/job_${SLURM_JOB_ID}"

NODE_TMP_ROOT="${SLURM_TMPDIR:-/tmp/RESEARCH_USER_ovod_p0_5_${SLURM_JOB_ID}}"
TMP_ROOT="${NODE_TMP_ROOT}/p0_wise_ft_${SLURM_JOB_ID}"
CKPT_ROOT="${TMP_ROOT}/interpolated_checkpoints"
TEACHER_CACHE="${TMP_ROOT}/teacher_cache"
STUDENT_ROOT="${TMP_ROOT}/students"
EVAL_ROOT="${TMP_ROOT}/formal_evaluations"
H0_ROOT="${TMP_ROOT}/h0"
REPORT_ROOT="${TMP_ROOT}/report"
LOG_ROOT="${TMP_ROOT}/logs"
BUILD_MANIFEST="${TMP_ROOT}/interpolation_build_manifest.json"
DRIFT_INVENTORY="${TMP_ROOT}/interpolation_drift_inventory.json"

case "${NODE_TMP_ROOT}" in /*) ;; *) echo "Temporary root must be absolute" >&2; exit 1 ;; esac
case "${TMP_ROOT}" in
    /work|/work/*) echo "P0-5 must never write temporary data under /work" >&2; exit 1 ;;
    /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) ;;
    *) echo "Unsafe TMP_ROOT=${TMP_ROOT}" >&2; exit 1 ;;
esac
case "${FINAL_DIR}" in
    ${OVOD_FL_RESULTS}/p0_wise_ft_v1/job_*) ;;
    *) echo "Unsafe FINAL_DIR=${FINAL_DIR}" >&2; exit 1 ;;
esac
if [[ -e "${FINAL_DIR}" ]]; then
    echo "Refusing to overwrite ${FINAL_DIR}" >&2
    exit 1
fi
mkdir -p "${FINAL_DIR}" "${CKPT_ROOT}" "${STUDENT_ROOT}" "${EVAL_ROOT}" \
    "${H0_ROOT}" "${LOG_ROOT}"

ACTIVE_PIDS=()
cleanup_children() {
    local pid
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] || continue
        kill -0 "${pid}" 2>/dev/null && kill "${pid}" 2>/dev/null || true
    done
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] || continue
        wait "${pid}" 2>/dev/null || true
    done
    ACTIVE_PIDS=()
}

finish() {
    local status=$?
    trap - EXIT INT TERM
    cleanup_children
    if [[ "${status}" -ne 0 ]]; then
        printf 'FAILED exit=%s job=%s host=%s time=%s\n' \
            "${status}" "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" \
            > "${FINAL_DIR}/FAILED.txt"
        [[ -d "${LOG_ROOT}" ]] && cp -a "${LOG_ROOT}/." "${FINAL_DIR}/" 2>/dev/null || true
        for compact in "${BUILD_MANIFEST}" "${DRIFT_INVENTORY}" \
            "${TEACHER_CACHE}/teacher.manifest.json" "${TMP_ROOT}/job_manifest.json"; do
            [[ -s "${compact}" ]] && cp -a "${compact}" "${FINAL_DIR}/" 2>/dev/null || true
        done
        if [[ -d "${REPORT_ROOT}" ]]; then
            local report_bytes
            report_bytes="$(du -sb "${REPORT_ROOT}" 2>/dev/null | awk '{print $1}')"
            if [[ "${report_bytes:-0}" =~ ^[0-9]+$ ]] && (( report_bytes < 256 * 1024 * 1024 )); then
                mkdir -p "${FINAL_DIR}/partial_report"
                cp -a "${REPORT_ROOT}/." "${FINAL_DIR}/partial_report/" 2>/dev/null || true
            fi
        fi
    fi
    case "${TMP_ROOT}" in
        /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) rm -rf -- "${TMP_ROOT}" || true ;;
    esac
    exit "${status}"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

source "${PROJECT_ROOT}/config/experiment.env"
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

INTERPOLATE_SCRIPT="${PROJECT_ROOT}/scripts/p0_wise_ft_interpolation.py"
DRIFT_SCRIPT="${PROJECT_ROOT}/scripts/p0_prompt_feature_drift.py"
REPORT_SCRIPT="${PROJECT_ROOT}/scripts/p0_wise_ft_report.py"
P0_4_ANALYSIS_SCRIPT="${PROJECT_ROOT}/scripts/p0_confounder_association.py"
EVAL_SCRIPT="${PROJECT_ROOT}/scripts/evaluate_ovcoco.py"
H0_SCRIPT="${PROJECT_ROOT}/scripts/h0_promptability_integrity.py"
PROMPT_GUARD_SCRIPT="${PROJECT_ROOT}/scripts/prompt_guard.py"
SLURM_SCRIPT="${PROJECT_ROOT}/jobs/p0_wise_ft_v1.slurm"

ALL_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json"
BASE_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json"
NOVEL_ANN="${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json"
VAL_IMAGES="${RAW_COCO_ROOT}/val2017"
H0_SOURCE="${H0_SOURCE:-${VAL_IMAGES}/000000448263.jpg}"

for required in \
    "${INTERPOLATE_SCRIPT}" "${DRIFT_SCRIPT}" "${REPORT_SCRIPT}" "${P0_4_ANALYSIS_SCRIPT}" "${EVAL_SCRIPT}" \
    "${H0_SCRIPT}" "${PROMPT_GUARD_SCRIPT}" "${SLURM_SCRIPT}" \
    "${P0_3_ROOT}/inventory.json" "${P0_3_ROOT}/p0_3_summary.json" \
    "${P0_3_ROOT}/teacher_cache_manifest.json" \
    "${P0_3_ROOT}/students/central_final/student.manifest.json" \
    "${P0_3_ROOT}/students/iid_r12/student.manifest.json" \
    "${P0_4_ROOT}/p0_4_summary.json" "${P0_4_ROOT}/p0_4_checkpoint_table.csv" \
    "${ALL_ANN}" "${BASE_ANN}" "${NOVEL_ANN}" "${H0_SOURCE}"; do
    [[ -s "${required}" ]] || { echo "Missing required file: ${required}" >&2; exit 1; }
done
[[ -d "${VAL_IMAGES}" ]] || { echo "Missing validation images: ${VAL_IMAGES}" >&2; exit 1; }

free_kib() { df -Pk "$1" | awk 'NR==2 {print $4}'; }
TMP_FREE_KIB="$(free_kib "${NODE_TMP_ROOT}")"
HOME_FREE_KIB="$(free_kib "${FINAL_ROOT}")"
if (( TMP_FREE_KIB < 8 * 1024 * 1024 )); then
    echo "Need at least 8 GiB compute-node temporary space; have ${TMP_FREE_KIB} KiB" >&2
    exit 1
fi
if (( HOME_FREE_KIB < 1024 * 1024 )); then
    echo "Need at least 1 GiB HOME headroom; have ${HOME_FREE_KIB} KiB" >&2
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
mkdir -p "${TMPDIR}" "${PYTHONPYCACHEPREFIX}" "${WANDB_DIR}" \
    "${WANDB_CACHE_DIR}" "${MPLCONFIGDIR}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_TOKENS <<< "${CUDA_VISIBLE_DEVICES}"
else
    GPU_TOKENS=(0 1 2 3)
fi
if [[ "${#GPU_TOKENS[@]}" -ne 4 ]]; then
    echo "Expected four allocated GPUs; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}" >&2
    exit 1
fi

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader > "${LOG_ROOT}/gpus.txt"
df -h "${NODE_TMP_ROOT}" "${FINAL_ROOT}" > "${LOG_ROOT}/disk_before.txt"
sha256sum "${INTERPOLATE_SCRIPT}" "${DRIFT_SCRIPT}" "${REPORT_SCRIPT}" "${P0_4_ANALYSIS_SCRIPT}" \
    "${EVAL_SCRIPT}" "${H0_SCRIPT}" "${PROMPT_GUARD_SCRIPT}" "${SLURM_SCRIPT}" \
    "${P0_3_ROOT}/inventory.json" "${P0_3_ROOT}/p0_3_summary.json" \
    "${P0_3_ROOT}/teacher_cache_manifest.json" "${P0_4_ROOT}/p0_4_summary.json" \
    > "${LOG_ROOT}/input_sha256.txt"

# Resolve the exact frozen teacher and adapted endpoints from the already
# retained P0-3 inventory.  Paths may be under /work or HOME, but are inputs
# only.  The six newly built checkpoints must remain under TMP_ROOT.
mapfile -t ENDPOINT_FIELDS < <(python - "${P0_3_ROOT}/inventory.json" <<'PY'
import json, re, sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if payload.get("status") != "PASS":
    raise SystemExit("P0-3 inventory is not PASS")
records = {str(x["checkpoint_id"]): x for x in payload.get("checkpoints", [])}
for key in ("central_final", "iid_r12"):
    if key not in records:
        raise SystemExit(f"Missing endpoint {key}")
teacher_path = str(payload.get("teacher_checkpoint", ""))
teacher_sha = str(payload.get("teacher_checkpoint_sha256", ""))
if not teacher_path or not re.fullmatch(r"[0-9a-f]{64}", teacher_sha):
    raise SystemExit("Invalid teacher identity")
for key in ("central_final", "iid_r12"):
    if not re.fullmatch(r"[0-9a-f]{64}", str(records[key].get("checkpoint_sha256", ""))):
        raise SystemExit(f"Invalid endpoint SHA for {key}")
print(teacher_path)
print(teacher_sha)
print(records["central_final"]["checkpoint_path"])
print(records["central_final"]["checkpoint_sha256"])
print(records["iid_r12"]["checkpoint_path"])
print(records["iid_r12"]["checkpoint_sha256"])
PY
)
if [[ "${#ENDPOINT_FIELDS[@]}" -ne 6 ]]; then
    echo "Failed to resolve the six endpoint identity fields" >&2
    exit 1
fi
PRETRAINED_CKPT="${ENDPOINT_FIELDS[0]}"
PRETRAINED_SHA="${ENDPOINT_FIELDS[1]}"
CENTRAL_CKPT="${ENDPOINT_FIELDS[2]}"
CENTRAL_SHA="${ENDPOINT_FIELDS[3]}"
IID_CKPT="${ENDPOINT_FIELDS[4]}"
IID_SHA="${ENDPOINT_FIELDS[5]}"
for endpoint in "${PRETRAINED_CKPT}" "${CENTRAL_CKPT}" "${IID_CKPT}"; do
    [[ -s "${endpoint}" ]] || { echo "Endpoint missing: ${endpoint}" >&2; exit 1; }
done

python - \
    "${TMP_ROOT}/job_manifest.json" "${SLURM_SCRIPT}" "${INTERPOLATE_SCRIPT}" \
    "${REPORT_SCRIPT}" "${PRETRAINED_CKPT}" "${PRETRAINED_SHA}" \
    "${CENTRAL_CKPT}" "${CENTRAL_SHA}" "${IID_CKPT}" "${IID_SHA}" \
    "${P0_3_ROOT}" "${P0_4_ROOT}" "${TMP_ROOT}" "${FINAL_DIR}" <<'PY'
import hashlib, json, os, platform, sys
from datetime import datetime, timezone
from pathlib import Path

(output, slurm, interpolate, report, teacher, teacher_sha, central, central_sha,
 iid, iid_sha, p03, p04, temporary, final) = sys.argv[1:]

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

identities = ((teacher, teacher_sha), (central, central_sha), (iid, iid_sha))
for path, expected in identities:
    got = digest(path)
    if got != expected:
        raise SystemExit(f"Endpoint SHA mismatch: {path}: {got} != {expected}")
payload = {
    "schema_version": 1,
    "stage": "P0-5_WiSE-FT_interpolation_control",
    "status": "running",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "job_id": os.environ["SLURM_JOB_ID"],
    "hostname": platform.node(),
    "protocol": {
        "formula": "theta_alpha=(1-alpha)*theta_pretrained+alpha*theta_adapted",
        "alpha_interior": [0.25, 0.5, 0.75],
        "alpha_endpoints": "reuse formal alpha=0 and alpha=1; no endpoint inference",
        "targets": ["central_final", "iid_r12"],
        "interior_models": 6,
        "teacher_passes": 1,
        "formal_vocabulary": "All-65",
        "seed": 3407,
        "k_values": [50, 100, 300],
        "rho_threshold": 0.9,
        "required_concordant_edges_of_four": 3,
        "base_adaptation_retained_fraction": 0.80,
        "endpoint_forgetting_reduction_fraction": 0.30,
        "base_calipers": [0.001, 0.002, 0.005],
        "primary_base_caliper": 0.002,
        "novel_ap50_practical_margin": 0.005,
        "early_stop_comparator": "same-path saved checkpoints plus zero-shot",
        "alpha_selected_before_metrics": True,
    },
    "code": {
        "slurm": {"path": slurm, "sha256": digest(slurm)},
        "interpolation": {"path": interpolate, "sha256": digest(interpolate)},
        "report": {"path": report, "sha256": digest(report)},
    },
    "inputs": {
        "pretrained": {"path": teacher, "sha256": teacher_sha},
        "central": {"path": central, "sha256": central_sha},
        "iid": {"path": iid, "sha256": iid_sha},
        "p0_3_root": p03,
        "p0_4_root": p04,
    },
    "storage": {"temporary": temporary, "final": final, "writes_to_work": False},
}
Path(output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

# Build only the six interior checkpoints.  The implementation performs exact
# architecture/key/shape compatibility checks and records the interpolation
# tensor policy and residual QC in BUILD_MANIFEST.
python "${INTERPOLATE_SCRIPT}" build \
    --repo-root "${YOLOE_REPO}" \
    --pretrained "${PRETRAINED_CKPT}" \
    --pretrained-sha "${PRETRAINED_SHA}" \
    --target "central|${CENTRAL_CKPT}|${CENTRAL_SHA}" \
    --target "iid|${IID_CKPT}|${IID_SHA}" \
    --alpha 0.25 --alpha 0.5 --alpha 0.75 \
    --output-dir "${CKPT_ROOT}" \
    --manifest-out "${BUILD_MANIFEST}" \
    --p0-3-inventory-template "${P0_3_ROOT}/inventory.json" \
    --drift-inventory-out "${DRIFT_INVENTORY}" \
    > "${LOG_ROOT}/interpolation_build.log" 2>&1

# Fail closed on anything except the six pre-registered IDs.  Rehash every
# generated checkpoint independently and ensure every output path is inside
# compute-node scratch, never /work or HOME.
python - "${BUILD_MANIFEST}" "${DRIFT_INVENTORY}" "${TMP_ROOT}" \
    "${TMP_ROOT}/checkpoint_queue.tsv" <<'PY'
import hashlib, json, os, re, sys
from pathlib import Path

build_path, inventory_path, tmp_root, queue_path = map(Path, sys.argv[1:])
tmp_root = tmp_root.resolve()
build = json.loads(build_path.read_text(encoding="utf-8"))
if build.get("status") != "PASS":
    raise SystemExit(f"Interpolation build is not PASS: {build.get('status')}")
inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
if inventory.get("status") != "PASS":
    raise SystemExit("Derived drift inventory is not PASS")
records = inventory.get("checkpoints")
expected = [
    "central_a025", "central_a050", "central_a075",
    "iid_a025", "iid_a050", "iid_a075",
]
if not isinstance(records, list) or sorted(str(x.get("checkpoint_id")) for x in records) != sorted(expected):
    raise SystemExit("Derived inventory does not contain exactly the six registered IDs")

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

by_id = {str(x["checkpoint_id"]): x for x in records}
rows = []
for checkpoint_id in expected:
    row = by_id[checkpoint_id]
    path = Path(row["checkpoint_path"]).resolve()
    try:
        path.relative_to(tmp_root)
    except ValueError as exc:
        raise SystemExit(f"Interpolated checkpoint escapes TMP_ROOT: {path}") from exc
    if str(path).startswith("/work/") or not path.is_file():
        raise SystemExit(f"Invalid interpolated checkpoint path: {path}")
    expected_sha = str(row.get("checkpoint_sha256", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha) or digest(path) != expected_sha:
        raise SystemExit(f"Interpolated checkpoint SHA mismatch: {checkpoint_id}")
    rows.append(f"{checkpoint_id}\t{path}\t{expected_sha}\n")
queue_path.write_text("".join(rows), encoding="utf-8")
print(json.dumps({"status": "PASS", "checkpoints": expected}, sort_keys=True))
PY

# One and only one zero-shot teacher extraction.  It uses the same hash-selected
# 2,000-image subset and prompt-aligned top-300 protocol as P0-3.
CUDA_VISIBLE_DEVICES="${GPU_TOKENS[0]}" python "${DRIFT_SCRIPT}" teacher \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${PRETRAINED_CKPT}" \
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
    > "${LOG_ROOT}/teacher.log" 2>&1
test -s "${TEACHER_CACHE}/teacher.manifest.json"

python - "${TEACHER_CACHE}/teacher.manifest.json" \
    "${P0_3_ROOT}/teacher_cache_manifest.json" "${PRETRAINED_SHA}" <<'PY'
import json, math, sys
from pathlib import Path
new = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
old = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
expected_sha = sys.argv[3]
if new.get("status") != "PASS":
    raise SystemExit("New teacher cache is not PASS")
if new.get("teacher_checkpoint_sha256") != expected_sha:
    raise SystemExit("New teacher checkpoint SHA mismatch")
if new.get("all_ann_sha256") != old.get("all_ann_sha256"):
    raise SystemExit("All-65 annotation SHA differs from P0-3")
for key in ("category_ids", "category_names"):
    if new.get(key) != old.get(key):
        raise SystemExit(f"All-65 category order differs for {key}")
keys = (
    "selected_image_ids_sha256", "size", "uses_ground_truth", "seed", "method"
)
for key in keys:
    if new.get("subset", {}).get(key) != old.get("subset", {}).get(key):
        raise SystemExit(f"Teacher subset mismatch for {key}")
for key in ("definition", "dimension", "scale_layout"):
    if new.get("feature", {}).get(key) != old.get("feature", {}).get(key):
        raise SystemExit(f"Teacher feature contract mismatch for {key}")
for key in ("score", "scope", "teacher_fixed_for_students", "top_k"):
    if new.get("selection", {}).get(key) != old.get("selection", {}).get(key):
        raise SystemExit(f"Teacher selection contract mismatch for {key}")
if new.get("selection", {}).get("top_k") != 300:
    raise SystemExit("Teacher top_k is not 300")
error = float(new.get("extractor_qc", {}).get("max_raw_logit_reconstruction_error", math.nan))
if not math.isfinite(error) or error > 3e-5:
    raise SystemExit(f"Raw-logit reconstruction error is invalid: {error}")
print("P0_5_TEACHER_CACHE_IDENTITY_PASS")
PY

mapfile -t MODEL_ROWS < "${TMP_ROOT}/checkpoint_queue.tsv"
if [[ "${#MODEL_ROWS[@]}" -ne 6 ]]; then
    echo "Expected six interpolated checkpoint rows, got ${#MODEL_ROWS[@]}" >&2
    exit 1
fi

run_model() {
    local row="$1" gpu_token="$2"
    local checkpoint_id checkpoint checkpoint_sha eval_dir h0_file student_dir
    IFS=$'\t' read -r checkpoint_id checkpoint checkpoint_sha <<< "${row}"
    eval_dir="${EVAL_ROOT}/${checkpoint_id}"
    h0_file="${H0_ROOT}/${checkpoint_id}.json"
    student_dir="${STUDENT_ROOT}/${checkpoint_id}"
    # p0_prompt_feature_drift.py deliberately refuses an already-existing
    # per-student output directory, so create only the formal-eval directory.
    mkdir -p "${eval_dir}"

    CUDA_VISIBLE_DEVICES="${gpu_token}" python "${EVAL_SCRIPT}" \
        --repo-root "${YOLOE_REPO}" \
        --checkpoint "${checkpoint}" \
        --all-ann "${ALL_ANN}" \
        --base-ann "${BASE_ANN}" \
        --novel-ann "${NOVEL_ANN}" \
        --images-dir "${VAL_IMAGES}" \
        --output-dir "${eval_dir}" \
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
        --wandb-project ovod_p0_wise_ft_v1 \
        --wandb-group interior_formal_evaluation \
        --wandb-run-name "${checkpoint_id}_job_${SLURM_JOB_ID}" \
        --wandb-mode disabled \
        --no-wandb-required \
        > "${LOG_ROOT}/eval_${checkpoint_id}.log" 2>&1
    test -s "${eval_dir}/metrics.base_novel_all.json"
    test -s "${eval_dir}/predictions.all65.manifest.json"

    CUDA_VISIBLE_DEVICES="${gpu_token}" python "${H0_SCRIPT}" \
        --repo-root "${YOLOE_REPO}" \
        --checkpoint "${checkpoint}" \
        --source "${H0_SOURCE}" \
        --vocab-a person bicycle dog \
        --vocab-b microscope stethoscope "wind turbine" "soldering iron" harpsichord \
        --device 0 \
        --imgsz 640 \
        --conf 0.001 \
        --iou 0.7 \
        --max-det 300 \
        --seed 3407 \
        --output "${h0_file}" \
        > "${LOG_ROOT}/h0_${checkpoint_id}.log" 2>&1
    test -s "${h0_file}"

    CUDA_VISIBLE_DEVICES="${gpu_token}" python "${DRIFT_SCRIPT}" student \
        --repo-root "${YOLOE_REPO}" \
        --inventory "${DRIFT_INVENTORY}" \
        --checkpoint-id "${checkpoint_id}" \
        --teacher-cache "${TEACHER_CACHE}" \
        --output-dir "${student_dir}" \
        --k-values 50,100,300 \
        --batch 16 \
        --seed 3407 \
        --device cuda:0 \
        --cpu-threads 3 \
        > "${LOG_ROOT}/drift_${checkpoint_id}.log" 2>&1
    test -s "${student_dir}/student.manifest.json"

}

run_wave() {
    local start="$1" gpu index status pid
    ACTIVE_PIDS=()
    for gpu in 0 1 2 3; do
        index=$((start + gpu))
        (( index < ${#MODEL_ROWS[@]} )) || break
        run_model "${MODEL_ROWS[$index]}" "${GPU_TOKENS[$gpu]}" &
        ACTIVE_PIDS+=("$!")
    done
    for index in "${!ACTIVE_PIDS[@]}"; do
        pid="${ACTIVE_PIDS[$index]}"
        set +e
        wait "${pid}"
        status=$?
        set -e
        # This child is now reaped.  Clear it before a possible cleanup so a
        # rapidly recycled PID can never be signalled by the failure path.
        ACTIVE_PIDS[$index]=""
        if (( status != 0 )); then
            echo "P0-5 worker failed in wave starting at ${start}" >&2
            cleanup_children
            return "${status}"
        fi
    done
    ACTIVE_PIDS=()
}

run_wave 0
run_wave 4

# Joint QC after all workers: bind every formal report, H0 result and student
# manifest to the exact generated checkpoint SHA and verify no worker mutated
# a checkpoint.  The report implementation repeats the scientific validators.
python - "${TMP_ROOT}/checkpoint_queue.tsv" "${EVAL_ROOT}" "${H0_ROOT}" \
    "${STUDENT_ROOT}" <<'PY' > "${LOG_ROOT}/joint_qc.json"
import hashlib, json, math, sys
from pathlib import Path
queue_path, eval_root, h0_root, student_root = map(Path, sys.argv[1:])

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

rows = [line.split("\t") for line in queue_path.read_text(encoding="utf-8").splitlines() if line]
if len(rows) != 6:
    raise SystemExit("Expected six QC rows")
for checkpoint_id, checkpoint_text, expected_sha in rows:
    checkpoint = Path(checkpoint_text)
    if digest(checkpoint) != expected_sha:
        raise SystemExit(f"Checkpoint changed: {checkpoint_id}")
    h0 = json.loads((h0_root / f"{checkpoint_id}.json").read_text(encoding="utf-8"))
    if h0.get("passed") is not True:
        raise SystemExit(f"H0 failed: {checkpoint_id}")
    if h0.get("checkpoint_sha256_before") != expected_sha or h0.get("checkpoint_sha256_after") != expected_sha:
        raise SystemExit(f"H0 checkpoint identity mismatch: {checkpoint_id}")
    student_path = student_root / checkpoint_id / "student.manifest.json"
    student = json.loads(student_path.read_text(encoding="utf-8"))
    if student.get("checkpoint_id") != checkpoint_id:
        raise SystemExit(f"Student ID mismatch: {checkpoint_id}")
    if student.get("checkpoint_sha256") != expected_sha:
        raise SystemExit(f"Student checkpoint SHA mismatch: {checkpoint_id}")
    metrics_path = eval_root / checkpoint_id / "metrics.base_novel_all.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not metrics.get("passed_prompt_guard") or metrics.get("partial_evaluation"):
        raise SystemExit(f"Formal evaluation guard failed: {checkpoint_id}")
    if not metrics.get("single_prediction_set"):
        raise SystemExit(f"Formal evaluation did not use one prediction set: {checkpoint_id}")
print(json.dumps({"status": "PASS", "models": len(rows)}, sort_keys=True))
PY

if [[ "${WANDB_MODE:-online}" != "online" ]]; then
    echo "P0-5 requires one online W&B report run" >&2
    exit 1
fi
WANDB_ARGS=(
    --wandb-project ovod_p0_wise_ft_v1
    --wandb-run-name "p0_wise_ft_job_${SLURM_JOB_ID}"
    --wandb-mode online
    --wandb-required
)
if [[ -n "${WANDB_ENTITY:-}" ]]; then WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}"); fi

python "${REPORT_SCRIPT}" report \
    --p0-4-root "${P0_4_ROOT}" \
    --p0-3-root "${P0_3_ROOT}" \
    --build-manifest "${BUILD_MANIFEST}" \
    --drift-inventory "${DRIFT_INVENTORY}" \
    --h0-root "${H0_ROOT}" \
    --current-teacher-manifest "${TEACHER_CACHE}/teacher.manifest.json" \
    --student-root "${STUDENT_ROOT}" \
    --interior-report "central_a025|${EVAL_ROOT}/central_a025/metrics.base_novel_all.json" \
    --interior-report "central_a050|${EVAL_ROOT}/central_a050/metrics.base_novel_all.json" \
    --interior-report "central_a075|${EVAL_ROOT}/central_a075/metrics.base_novel_all.json" \
    --interior-report "iid_a025|${EVAL_ROOT}/iid_a025/metrics.base_novel_all.json" \
    --interior-report "iid_a050|${EVAL_ROOT}/iid_a050/metrics.base_novel_all.json" \
    --interior-report "iid_a075|${EVAL_ROOT}/iid_a075/metrics.base_novel_all.json" \
    --output-dir "${REPORT_ROOT}" \
    --seed 3407 \
    --bootstrap-replicates 2000 \
    --base-calipers 0.001 0.002 0.005 \
    "${WANDB_ARGS[@]}" \
    > "${LOG_ROOT}/report.log" 2>&1

for required in \
    "${REPORT_ROOT}/p0_5_wise_points.csv" \
    "${REPORT_ROOT}/p0_5_correlations.csv" \
    "${REPORT_ROOT}/p0_5_pareto_matches.csv" \
    "${REPORT_ROOT}/p0_5_summary.json" \
    "${REPORT_ROOT}/P0_5_WISE_FT_REPORT.md" \
    "${REPORT_ROOT}/p0_5_wise_curves.png"; do
    [[ -s "${required}" ]] || { echo "Missing P0-5 report output: ${required}" >&2; exit 1; }
done
python - "${REPORT_ROOT}/p0_5_summary.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("status") != "PASS":
    raise SystemExit(f"P0-5 report status is {payload.get('status')!r}")
print("P0_5_REPORT_PASS")
PY

# The report validator authenticates the raw prediction payload for each new
# formal point.  Delete those payloads only after the report and W&B upload
# have passed; retain the compact metrics and prediction manifests.
for row in "${MODEL_ROWS[@]}"; do
    IFS=$'\t' read -r checkpoint_id checkpoint checkpoint_sha <<< "${row}"
    eval_dir="${EVAL_ROOT}/${checkpoint_id}"
    case "${eval_dir}" in
        /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*)
            rm -f -- "${eval_dir}/predictions.all65.json" \
                "${eval_dir}"/predictions.shard-*.json
            ;;
        *) echo "Unsafe evaluation cleanup path: ${eval_dir}" >&2; exit 1 ;;
    esac
done

# Copy only compact, reproducible evidence.  Interpolated checkpoints, decoded
# images, teacher features, per-image drift and prediction payloads stay in
# job-specific /tmp and are destroyed by the final cleanup.
mkdir -p "${FINAL_DIR}/code" "${FINAL_DIR}/formal_evaluations" \
    "${FINAL_DIR}/h0" "${FINAL_DIR}/students" "${FINAL_DIR}/logs"
cp -a "${REPORT_ROOT}/." "${FINAL_DIR}/"
cp -a "${BUILD_MANIFEST}" "${DRIFT_INVENTORY}" "${TMP_ROOT}/job_manifest.json" "${FINAL_DIR}/"
cp -a "${TEACHER_CACHE}/teacher.manifest.json" "${FINAL_DIR}/teacher_cache_manifest.json"
cp -a "${LOG_ROOT}/." "${FINAL_DIR}/logs/"
for row in "${MODEL_ROWS[@]}"; do
    IFS=$'\t' read -r checkpoint_id checkpoint checkpoint_sha <<< "${row}"
    mkdir -p "${FINAL_DIR}/formal_evaluations/${checkpoint_id}" \
        "${FINAL_DIR}/students/${checkpoint_id}"
    cp -a "${EVAL_ROOT}/${checkpoint_id}/metrics.base_novel_all.json" \
        "${EVAL_ROOT}/${checkpoint_id}/predictions.all65.manifest.json" \
        "${FINAL_DIR}/formal_evaluations/${checkpoint_id}/"
    cp -a "${H0_ROOT}/${checkpoint_id}.json" "${FINAL_DIR}/h0/"
    cp -a "${STUDENT_ROOT}/${checkpoint_id}/student.manifest.json" \
        "${FINAL_DIR}/students/${checkpoint_id}/"
done
cp -a "${INTERPOLATE_SCRIPT}" "${DRIFT_SCRIPT}" "${REPORT_SCRIPT}" "${P0_4_ANALYSIS_SCRIPT}" \
    "${EVAL_SCRIPT}" "${H0_SCRIPT}" "${PROMPT_GUARD_SCRIPT}" "${SLURM_SCRIPT}" \
    "${FINAL_DIR}/code/"

# Recheck immutable endpoints after all GPU work.  The endpoint hashes are the
# identity of alpha=0/1 formal reuse and therefore a hard gate.
python - "${PRETRAINED_CKPT}" "${PRETRAINED_SHA}" "${CENTRAL_CKPT}" \
    "${CENTRAL_SHA}" "${IID_CKPT}" "${IID_SHA}" <<'PY' \
    > "${FINAL_DIR}/endpoint_sha256_after.json"
import hashlib, json, sys
rows = []
for path, expected in zip(sys.argv[1::2], sys.argv[2::2]):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    got = h.hexdigest()
    if got != expected:
        raise SystemExit(f"Endpoint changed: {path}: {got} != {expected}")
    rows.append({"path": path, "sha256": got, "unchanged": True})
print(json.dumps({"status": "PASS", "endpoints": rows}, indent=2, sort_keys=True))
PY

FINAL_BYTES="$(du -sb "${FINAL_DIR}" | awk '{print $1}')"
if (( FINAL_BYTES > 512 * 1024 * 1024 )); then
    echo "Compact HOME output unexpectedly exceeds 512 MiB: ${FINAL_BYTES}" >&2
    exit 1
fi
if find "${FINAL_DIR}" -type f \( -name '*.pt' -o -name 'predictions.all65.json' \
    -o -name 'predictions.shard-*.json' -o -name 'per_image_drift.csv*' -o -name '*.npy' \) \
    -print -quit | grep -q .; then
    echo "Forbidden large/intermediate artifact was copied to HOME" >&2
    exit 1
fi
df -h "${NODE_TMP_ROOT}" "${FINAL_ROOT}" > "${FINAL_DIR}/disk_after.txt"

python - "${FINAL_DIR}" <<'PY'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
root = Path(sys.argv[1]).resolve()
job_path = root / "job_manifest.json"
job = json.loads(job_path.read_text(encoding="utf-8"))
job["status"] = "complete"
job["completed_utc"] = datetime.now(timezone.utc).isoformat()
job_path.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n", encoding="utf-8")
files = []
for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "ARTIFACT_MANIFEST.json"):
    if path.stat().st_size > 20 * 1024 * 1024:
        raise RuntimeError(f"Unexpected retained file >20 MiB: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    files.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": h.hexdigest()})
payload = {
    "status": "PASS",
    "root": str(root),
    "file_count": len(files),
    "total_bytes": sum(x["bytes"] for x in files),
    "interpolated_checkpoints_retained": False,
    "teacher_feature_cache_retained": False,
    "prediction_payloads_retained": False,
    "writes_to_work": False,
    "files": files,
}
(root / "ARTIFACT_MANIFEST.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps({k: payload[k] for k in ("status", "file_count", "total_bytes")}, indent=2))
PY

trap - EXIT INT TERM
cleanup_children
case "${TMP_ROOT}" in
    /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) rm -rf -- "${TMP_ROOT}" ;;
esac

echo "P0_5_WISE_FT_COMPLETE"
echo "result=${FINAL_DIR}/p0_5_summary.json"
echo "report=${FINAL_DIR}/P0_5_WISE_FT_REPORT.md"
