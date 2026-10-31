#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "$#" -ne 2 ]]; then
    echo "Usage: $0 <experiment-number> <iid|mild|medium|severe>" >&2
    exit 2
fi
EXP_NUMBER="$1"
CONDITION="$2"
case "${CONDITION}" in
    iid|mild|medium|severe) ;;
    *) echo "Unsupported FL condition: ${CONDITION}" >&2; exit 2 ;;
esac

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

# Registered experiments may override only the data root, display label,
# W&B project, and temporary-storage location.  Overrides are an atomic,
# experiment-specific profile: stray variables inherited through sbatch cannot
# silently redirect exp04--07.  The internal condition remains
# iid/mild/medium/severe so canonical partition schemas stay valid.
OVERRIDE_PROFILE="${FL_OVERRIDE_PROFILE:-}"
if [[ -n "${OVERRIDE_PROFILE}" ]]; then
    if [[ "${EXP_NUMBER}:${OVERRIDE_PROFILE}" != "08:owner_extreme_v1" ]]; then
        echo "Unregistered FL override profile: experiment=${EXP_NUMBER} profile=${OVERRIDE_PROFILE}" >&2
        exit 2
    fi
    if [[ -z "${FL_PARTITION_ROOT:-}" || -z "${FL_RUN_LABEL:-}" || \
          -z "${FL_WANDB_PROJECT_OVERRIDE:-}" || -z "${FL_EXPECTED_ASSIGNMENT_SHA256:-}" || \
          -z "${FL_TMP_ROOT:-}" || "${FL_FORBID_WORK_WRITES:-0}" != "1" ]]; then
        echo "owner_extreme_v1 requires the complete registered override bundle" >&2
        exit 2
    fi
elif [[ -n "${FL_PARTITION_ROOT:-}${FL_RUN_LABEL:-}${FL_WANDB_PROJECT_OVERRIDE:-}${FL_EXPECTED_ASSIGNMENT_SHA256:-}${FL_TMP_ROOT:-}" ]]; then
    echo "FL override variables require a registered FL_OVERRIDE_PROFILE" >&2
    exit 2
fi

PARTITION_ROOT="$(realpath -m -- "${FL_PARTITION_ROOT:-${OVCOCO_ROOT}/partitions/seed_${MASTER_SEED}}")"
RUN_LABEL="${FL_RUN_LABEL:-${CONDITION}}"
if [[ ! "${RUN_LABEL}" =~ ^[a-z0-9_]+$ ]]; then
    echo "FL_RUN_LABEL must contain only lowercase letters, digits, and underscores: ${RUN_LABEL}" >&2
    exit 2
fi

test -n "${SLURM_JOB_ID:-}"
if [[ "${LOCAL_EPOCHS}" != "1" ]]; then
    echo "This registered FedAvg baseline fixes LOCAL_EPOCHS=1; got ${LOCAL_EPOCHS}" >&2
    exit 2
fi
test -f "${INITIAL_CHECKPOINT}"
test -f "${PARTITION_ROOT}/index.json"
test -f "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json"
test -f "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json"
test -f "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json"
H0_SOURCE="${H0_SOURCE:-${RAW_COCO_ROOT}/val2017/000000448263.jpg}"
test -f "${H0_SOURCE}"

RUN_ID="exp${EXP_NUMBER}_fl_${RUN_LABEL}_s${MASTER_SEED}_${RUN_TAG}"
RUN_DIR="${FL_EXP_ROOT}/${RUN_ID}"
RESUME="${RESUME:-0}"
if [[ -e "${RUN_DIR}" && "${RESUME}" != "1" ]]; then
    echo "Run exists; set RESUME=1 only after inspecting it: ${RUN_DIR}" >&2
    exit 1
fi
if [[ ! -e "${RUN_DIR}" && "${RESUME}" == "1" ]]; then
    echo "Cannot resume a missing run: ${RUN_DIR}" >&2
    exit 1
fi

export TMPDIR="$(realpath -m -- "${FL_TMP_ROOT:-${SLURM_TMPDIR:-/tmp/RESEARCH_USER_${RUN_ID}_${SLURM_JOB_ID}}}")"
if [[ "${FL_FORBID_WORK_WRITES:-0}" == "1" && ( "${TMPDIR}" == /work || "${TMPDIR}" == /work/* ) ]]; then
    echo "FL_FORBID_WORK_WRITES=1 but TMPDIR is under /work: ${TMPDIR}" >&2
    exit 2
fi
mkdir -p "${TMPDIR}"

python - "${PARTITION_ROOT}/index.json" "${CONDITION}" "${FL_EXPECTED_ASSIGNMENT_SHA256:-}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

index_path, condition, expected_assignment_sha256 = sys.argv[1:]
mapping = {"iid": "iid", "mild": "noniid_mild", "medium": "noniid_medium", "severe": "noniid_severe"}
payload = json.loads(open(index_path, encoding="utf-8").read())
if payload.get("pass") is not True:
    raise SystemExit(f"partition index pass=false: {index_path}")
record = payload["conditions"][mapping[condition]]
if record.get("pass") is not True:
    raise SystemExit(f"partition condition pass=false: {condition}")
assignment = Path(index_path).parent / mapping[condition] / "assignment.csv"
if expected_assignment_sha256:
    if not assignment.is_file():
        raise SystemExit(f"registered assignment is missing: {assignment}")
    digest = hashlib.sha256(assignment.read_bytes()).hexdigest()
    if digest != expected_assignment_sha256:
        raise SystemExit(
            f"assignment SHA256 mismatch: expected={expected_assignment_sha256} actual={digest}"
        )
else:
    digest = None
print(
    "partition_preflight=PASS",
    condition,
    "alpha=",
    record.get("alpha"),
    "assignment_sha256=",
    digest,
)
PY

TRAIN_EXTRA=(
    --optimizer AdamW
    --lr0 "${LR0}"
    --lrf "${LRF}"
    --weight-decay "${WEIGHT_DECAY}"
    --patience 0
    --close-mosaic "${CLOSE_MOSAIC}"
    --save-period -1
    --val-interval 1
    --no-plots
    --deterministic
    --amp
    --embedding-cache-policy check
)
TRAIN_EXTRA_JSON="$(python -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${TRAIN_EXTRA[@]}")"

case "${CONDITION}" in
    iid) WANDB_CONDITION_PROJECT="${FL_WANDB_PROJECT_PREFIX}_iid" ;;
    mild) WANDB_CONDITION_PROJECT="${FL_WANDB_PROJECT_PREFIX}_noniid_mild" ;;
    medium) WANDB_CONDITION_PROJECT="${FL_WANDB_PROJECT_PREFIX}_noniid_medium" ;;
    severe) WANDB_CONDITION_PROJECT="${FL_WANDB_PROJECT_PREFIX}_noniid_severe" ;;
esac
WANDB_CONDITION_PROJECT="${FL_WANDB_PROJECT_OVERRIDE:-${WANDB_CONDITION_PROJECT}}"
if [[ -z "${WANDB_CONDITION_PROJECT}" ]]; then
    echo "Resolved W&B project is empty" >&2
    exit 2
fi
WANDB_GROUP="${RUN_ID}"
POST_AGGREGATE_COMMAND="python ${OVOD_HOME}/scripts/evaluate_ovcoco_distributed.py --repo-root ${YOLOE_REPO} --checkpoint {checkpoint} --all-ann ${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json --base-ann ${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json --novel-ann ${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json --images-dir ${RAW_COCO_ROOT}/val2017 --output-dir {attempt_dir}/ovcoco_evaluation --report-output {output} --batch ${EVAL_BATCH} --imgsz ${IMAGE_SIZE} --conf ${EVAL_CONF} --iou ${EVAL_IOU} --max-det ${EVAL_MAX_DET} --workers ${WORKERS_PER_GPU} --wandb-project ${WANDB_PROJECT} --wandb-group ${WANDB_GROUP} --wandb-run-name fl_{condition}_round_{round} --wandb-mode disabled --no-wandb-required --cleanup-shards"
FINAL_H0_COMMAND="python ${OVOD_HOME}/scripts/h0_promptability_integrity.py --repo-root ${YOLOE_REPO} --checkpoint {checkpoint} --source ${H0_SOURCE} --vocab-a person bicycle dog --vocab-b microscope stethoscope 'wind turbine' 'soldering iron' harpsichord --device 0 --imgsz ${IMAGE_SIZE} --conf ${EVAL_CONF} --iou ${EVAL_IOU} --max-det ${EVAL_MAX_DET} --output {output}"

RUN_ARGS=(
    --condition "${CONDITION}"
    --partition-root "${PARTITION_ROOT}"
    --initial-checkpoint "${INITIAL_CHECKPOINT}"
    --repo-root "${YOLOE_REPO}"
    --run-dir "${RUN_DIR}"
    --run-id "${RUN_ID}"
    --rounds "${FL_ROUNDS}"
    --batch "${CLIENT_BATCH}"
    --imgsz "${IMAGE_SIZE}"
    --workers "${WORKERS_PER_GPU}"
    --cpus-per-client 12
    --seed "${MASTER_SEED}"
    --gpus "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    --tmp-root "${TMPDIR}"
    --non-floating-policy require-equal
    --artifact-retention compact
    --train-extra-json "${TRAIN_EXTRA_JSON}"
    --post-aggregate-command "${POST_AGGREGATE_COMMAND}"
    --final-validation-command "${FINAL_H0_COMMAND}"
    --wandb-project "${WANDB_CONDITION_PROJECT}"
    --wandb-group "${WANDB_GROUP}"
    --wandb-mode "${WANDB_MODE}"
)
if [[ -n "${WANDB_ENTITY}" ]]; then RUN_ARGS+=(--wandb-entity "${WANDB_ENTITY}"); fi
if [[ "${WANDB_REQUIRED}" == "1" ]]; then RUN_ARGS+=(--wandb-required); else RUN_ARGS+=(--no-wandb-required); fi
if [[ "${RESUME}" == "1" ]]; then RUN_ARGS+=(--resume); fi

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "run=${RUN_DIR}"
echo "condition=${CONDITION}"
echo "run_label=${RUN_LABEL}"
echo "partition_root=${PARTITION_ROOT}"
echo "wandb_project=${WANDB_CONDITION_PROJECT}"
echo "tmp_root=${TMPDIR}"
echo "rounds=${FL_ROUNDS} local_epochs=${LOCAL_EPOCHS} client_batch=${CLIENT_BATCH}"
echo "gpu_tokens=${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
echo "yoloe_git=$(git -C "${YOLOE_REPO}" rev-parse HEAD)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cd "${YOLOE_REPO}"
python "${OVOD_HOME}/scripts/run_federated.py" "${RUN_ARGS[@]}"

FINAL_CHECKPOINT="${RUN_DIR}/global_checkpoints/global_round_$(printf '%04d' "${FL_ROUNDS}").pt"
test -f "${FINAL_CHECKPOINT}"
echo "EXP${EXP_NUMBER}_FL_${CONDITION^^}_COMPLETE"
echo "checkpoint=${FINAL_CHECKPOINT}"
echo "server_curves=${RUN_DIR}/server_metrics.jsonl"
