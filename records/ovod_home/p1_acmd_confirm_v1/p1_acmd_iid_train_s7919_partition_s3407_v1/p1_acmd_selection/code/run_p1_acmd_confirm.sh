#!/usr/bin/env bash
set -Eeuo pipefail

# P1-2: two independent training seeds on the fixed seed-3407 IID and
# owner-shard Extreme partitions.  One array task owns one node/four GPUs and
# produces exactly one global W&B run.  Client curves are embedded in that
# global run; no client W&B runs are created.

if [[ "$#" -ne 1 ]]; then
    echo "Usage: $0 <slurm-array-task-id: 0..3>" >&2
    exit 2
fi

readonly ARRAY_TASK_ID="$1"
case "${ARRAY_TASK_ID}" in
    0) readonly TRAIN_SEED=1729; readonly RUN_LABEL=iid ;;
    1) readonly TRAIN_SEED=1729; readonly RUN_LABEL=owner_extreme ;;
    2) readonly TRAIN_SEED=7919; readonly RUN_LABEL=iid ;;
    3) readonly TRAIN_SEED=7919; readonly RUN_LABEL=owner_extreme ;;
    *) echo "Array task must be 0, 1, 2, or 3; got ${ARRAY_TASK_ID}" >&2; exit 2 ;;
esac

readonly PARTITION_SEED=3407
readonly P1_PROTOCOL_VERSION=v1
readonly P1_WANDB_PROJECT=ovod_p1_acmd_confirm_v1
readonly P1_RESULT_ROOT=${OVOD_FL_RESULTS}/p1_acmd_confirm_v1
readonly OVOD_HOME_EXPECTED=${YOLOE_FRAMEWORK_ROOT}/OVOD

case "$(hostname)" in
    *-lgn*) echo "Refusing to train on a login node" >&2; exit 2 ;;
esac
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "SLURM_JOB_ID is required" >&2; exit 2; }
[[ -n "${SLURM_ARRAY_JOB_ID:-}" ]] || { echo "SLURM_ARRAY_JOB_ID is required" >&2; exit 2; }
[[ "${SLURM_ARRAY_TASK_ID:-}" == "${ARRAY_TASK_ID}" ]] || {
    echo "Argument/task mismatch: argument=${ARRAY_TASK_ID} slurm=${SLURM_ARRAY_TASK_ID:-unset}" >&2
    exit 2
}

source "${OVOD_HOME_EXPECTED}/config/experiment.env"
[[ "$(realpath -m -- "${OVOD_HOME}")" == "${OVOD_HOME_EXPECTED}" ]] || {
    echo "Unexpected OVOD_HOME=${OVOD_HOME}" >&2; exit 2;
}
[[ "$(realpath -m -- "${YOLOE_REPO}")" == ${YOLOE_REPO} ]] || {
    echo "Unexpected YOLOE_REPO=${YOLOE_REPO}" >&2; exit 2;
}
[[ "$(realpath -m -- "${RAW_COCO_ROOT}")" == ${DATA_ROOT}/coco ]] || {
    echo "Unexpected RAW_COCO_ROOT=${RAW_COCO_ROOT}" >&2; exit 2;
}
[[ "$(realpath -m -- "${OVCOCO_ROOT}")" == ${DATA_ROOT}/ovcoco_yoloe ]] || {
    echo "Unexpected OVCOCO_ROOT=${OVCOCO_ROOT}" >&2; exit 2;
}

source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

case "${RUN_LABEL}" in
    iid)
        readonly FEDERATED_CONDITION=iid
        readonly CONDITION_DIR=iid
        readonly PARTITION_ROOT="${OVCOCO_ROOT}/partitions/seed_${PARTITION_SEED}"
        readonly EXPECTED_ASSIGNMENT_SHA256=""
        ;;
    owner_extreme)
        # The frozen owner-shard artifact uses the framework's internal
        # `severe` condition token, but its client YAMLs are the registered
        # owner-shard Extreme partition (not the old Dirichlet severe split).
        readonly FEDERATED_CONDITION=severe
        readonly CONDITION_DIR=noniid_severe
        readonly PARTITION_ROOT="${OVOD_HOME}/partitions/ovcoco_owner_shard_extreme_s3407_v2"
        readonly EXPECTED_ASSIGNMENT_SHA256=f1c907fc0e335caf5f1c7ca624c117c6c2a772f235ecc980c380a2bf0d30e5cb
        ;;
esac

readonly RUN_ID="p1_acmd_${RUN_LABEL}_train_s${TRAIN_SEED}_partition_s${PARTITION_SEED}_${P1_PROTOCOL_VERSION}"
readonly RUN_DIR="${P1_RESULT_ROOT}/${RUN_ID}"
readonly RESUME_MODE="${RESUME:-0}"
readonly NODE_TMP_ROOT="${SLURM_TMPDIR:-/tmp/RESEARCH_USER_p1_acmd_${SLURM_ARRAY_JOB_ID}_${ARRAY_TASK_ID}}"
readonly TASK_TMP_ROOT="${NODE_TMP_ROOT}/p1_acmd_${SLURM_ARRAY_JOB_ID}_${ARRAY_TASK_ID}"
readonly ZERO_SHOT_REPORT="${EXP_ROOT}/exp01_zeroshot_s3407_v2/summary.json"
readonly P0_TEMPLATE_ROOT="${OVOD_FL_RESULTS}/p0_prompt_feature_drift_v1/job_295210"
readonly P0_TEMPLATE_INVENTORY="${P0_TEMPLATE_ROOT}/inventory.json"
readonly DATA_VIEW_ROOT="${TASK_TMP_ROOT}/client_data_view"
readonly DATA_VIEW_MANIFEST="${DATA_VIEW_ROOT}/view_manifest.json"

case "$(realpath -m -- "${P1_RESULT_ROOT}")" in
    ${OVOD_FL_RESULTS}/p1_acmd_confirm_v1) ;;
    *) echo "Unsafe P1_RESULT_ROOT=${P1_RESULT_ROOT}" >&2; exit 2 ;;
esac
case "$(realpath -m -- "${RUN_DIR}")" in
    "${P1_RESULT_ROOT}"/*) ;;
    *) echo "Unsafe RUN_DIR=${RUN_DIR}" >&2; exit 2 ;;
esac
case "$(realpath -m -- "${TASK_TMP_ROOT}")" in
    /work|/work/*) echo "P1 must not write temporary data under /work" >&2; exit 2 ;;
    /*) ;;
    *) echo "Temporary path must be absolute: ${TASK_TMP_ROOT}" >&2; exit 2 ;;
esac

if [[ -e "${RUN_DIR}" && "${RESUME_MODE}" != 1 ]]; then
    echo "Run already exists; inspect it before using RESUME=1: ${RUN_DIR}" >&2
    exit 1
fi
if [[ ! -e "${RUN_DIR}" && "${RESUME_MODE}" == 1 ]]; then
    echo "Cannot resume missing run: ${RUN_DIR}" >&2
    exit 1
fi
[[ "${RESUME_MODE}" == 0 || "${RESUME_MODE}" == 1 ]] || {
    echo "RESUME must be 0 or 1" >&2; exit 2;
}

mkdir -p "${P1_RESULT_ROOT}" "${TASK_TMP_ROOT}"

# Fail before allocating GPU work if either durable HOME storage or node-local
# scratch lacks conservative headroom.  All four durable trajectories together
# remain below this initial 12-GiB gate under compact round retention.
free_kib() { df -Pk "$1" | awk 'NR==2 {print $4}'; }
readonly HOME_FREE_KIB="$(free_kib "${P1_RESULT_ROOT}")"
readonly TMP_FREE_KIB="$(free_kib "${NODE_TMP_ROOT}")"
if [[ -z "${HOME_FREE_KIB}" || "${HOME_FREE_KIB}" -lt $((12 * 1024 * 1024)) ]]; then
    echo "Need at least 12 GiB free HOME space; have ${HOME_FREE_KIB:-unknown} KiB" >&2
    exit 1
fi
if [[ -z "${TMP_FREE_KIB}" || "${TMP_FREE_KIB}" -lt $((12 * 1024 * 1024)) ]]; then
    echo "Need at least 12 GiB free node-local scratch; have ${TMP_FREE_KIB:-unknown} KiB" >&2
    exit 1
fi

export TMPDIR="${TASK_TMP_ROOT}/python_tmp"
export PYTHONPYCACHEPREFIX="${TASK_TMP_ROOT}/pycache"
export WANDB_DIR="${TASK_TMP_ROOT}/wandb"
export WANDB_CACHE_DIR="${TASK_TMP_ROOT}/wandb_cache"
export XDG_CACHE_HOME="${TASK_TMP_ROOT}/xdg_cache"
export TORCH_HOME="${TASK_TMP_ROOT}/torch_cache"
export HF_HOME="${TASK_TMP_ROOT}/hf_cache"
export MPLCONFIGDIR="${TASK_TMP_ROOT}/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12
export MKL_NUM_THREADS=12
export NUMEXPR_NUM_THREADS=12
mkdir -p "${TMPDIR}" "${PYTHONPYCACHEPREFIX}" "${WANDB_DIR}" \
    "${WANDB_CACHE_DIR}" "${XDG_CACHE_HOME}" "${TORCH_HOME}" \
    "${HF_HOME}" "${MPLCONFIGDIR}"

cleanup_node_tmp() {
    local status=$?
    trap - EXIT INT TERM
    case "$(realpath -m -- "${TASK_TMP_ROOT}")" in
        /tmp/*|"${SLURM_TMPDIR:-/__unset__}"/*) rm -rf -- "${TASK_TMP_ROOT}" || true ;;
        *) echo "Not removing unexpected temporary path: ${TASK_TMP_ROOT}" >&2 ;;
    esac
    exit "${status}"
}
trap cleanup_node_tmp EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for required in \
    "${INITIAL_CHECKPOINT}" \
    "${PARTITION_ROOT}/index.json" \
    "${PARTITION_ROOT}/${CONDITION_DIR}/meta.json" \
    "${PARTITION_ROOT}/${CONDITION_DIR}/audit.json" \
    "${PARTITION_ROOT}/${CONDITION_DIR}/assignment.csv" \
    "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json" \
    "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json" \
    "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json" \
    "${OVCOCO_ROOT}/central/val_base.txt" \
    "${ZERO_SHOT_REPORT}" \
    "${P0_TEMPLATE_INVENTORY}" \
    "${RAW_COCO_ROOT}/val2017/000000448263.jpg" \
    "${OVOD_HOME}/scripts/run_federated_p1.py" \
    "${OVOD_HOME}/scripts/prepare_p1_local_data_view.py" \
    "${OVOD_HOME}/scripts/p0_prompt_feature_drift.py" \
    "${OVOD_HOME}/scripts/p1_acmd_confirm_postprocess.py" \
    "${OVOD_HOME}/scripts/train_prompt_preserving.py" \
    "${OVOD_HOME}/scripts/strict_fedavg.py" \
    "${OVOD_HOME}/scripts/prompt_guard.py" \
    "${OVOD_HOME}/scripts/evaluate_ovcoco_distributed.py" \
    "${OVOD_HOME}/scripts/h0_promptability_integrity.py" \
    "${EXP_ROOT}/exp01_zeroshot_s3407_v2/summary.json" \
    "${FL_EXP_ROOT}/p0_prompt_feature_drift_v1/job_295210/inventory.json"; do
    [[ -s "${required}" ]] || { echo "Missing required input: ${required}" >&2; exit 1; }
done
[[ "$(sha256sum "${INITIAL_CHECKPOINT}" | awk '{print $1}')" == \
   654db9322833dcd3b71893938edb181500fe17abb381d1b37d25c2b823fa6c4a ]] || {
    echo "Initial checkpoint SHA256 differs from the P0 protocol" >&2; exit 1;
}

# Authenticate the fixed split separately from the variable training seed.
# The split is never regenerated by this job and /work is read-only input.
python - \
    "${PARTITION_ROOT}" "${CONDITION_DIR}" "${PARTITION_SEED}" \
    "${EXPECTED_ASSIGNMENT_SHA256}" "${RUN_LABEL}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
condition_dir = sys.argv[2]
partition_seed = int(sys.argv[3])
expected_assignment_sha = sys.argv[4]
label = sys.argv[5]
index_path = root / "index.json"
meta_path = root / condition_dir / "meta.json"
audit_path = root / condition_dir / "audit.json"
assignment_path = root / condition_dir / "assignment.csv"
index = json.loads(index_path.read_text(encoding="utf-8"))
meta = json.loads(meta_path.read_text(encoding="utf-8"))
audit = json.loads(audit_path.read_text(encoding="utf-8"))

def require(value, message):
    if not value:
        raise SystemExit("partition preflight failed: " + message)

require(index.get("pass") is True, "index.pass is not true")
require(meta.get("audit_pass") is True, "meta.audit_pass is not true")
require(audit.get("pass") is True, "audit.pass is not true")
require(int(index.get("seed", -1)) == partition_seed, "index seed mismatch")
partition = meta.get("partition", {})
require(int(partition.get("seed", -1)) == partition_seed, "meta seed mismatch")
require(int(index.get("num_clients", -1)) == 4, "index client count is not four")
require(int(partition.get("num_clients", -1)) == 4, "meta client count is not four")
conditions = index.get("conditions", {})
record = conditions.get(condition_dir)
require(isinstance(record, dict) and record.get("pass") is True, "condition index is not PASS")
assignment_sha = hashlib.sha256(assignment_path.read_bytes()).hexdigest()
require(meta.get("assignment_sha256") == assignment_sha, "meta assignment SHA mismatch")
if expected_assignment_sha:
    require(assignment_sha == expected_assignment_sha, "registered assignment SHA mismatch")
if label == "owner_extreme":
    require(
        partition.get("method") == "base_category_owner_shards_multilabel_whole_image_assignment",
        "owner-shard method mismatch",
    )
    require(partition.get("atomic_unit") == "image", "owner split is not whole-image")
print(json.dumps({
    "status": "PASS",
    "label": label,
    "partition_seed": partition_seed,
    "assignment_sha256": assignment_sha,
    "meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
}, sort_keys=True))
PY

# The source partition remains canonical and read-only.  Rewrite only its four
# client views onto node-local storage so Ultralytics derives every labels.cache
# beneath TASK_TMP instead of beside /work labels.  The stable view fingerprint
# omits TASK_TMP, so a resume on another node retains the same run protocol.
python "${OVOD_HOME}/scripts/prepare_p1_local_data_view.py" \
    --partition-root "${PARTITION_ROOT}" \
    --condition-dir "${CONDITION_DIR}" \
    --validation-list "${OVCOCO_ROOT}/central/val_base.txt" \
    --output-root "${DATA_VIEW_ROOT}" \
    --expected-seed "${PARTITION_SEED}" \
    --expected-clients 4 \
    --forbid-write-prefix /work
[[ -s "${DATA_VIEW_MANIFEST}" ]] || { echo "Node-local data-view manifest is missing" >&2; exit 1; }

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_TOKENS <<< "${CUDA_VISIBLE_DEVICES}"
    [[ "${#GPU_TOKENS[@]}" -eq 4 ]] || {
        echo "Expected four allocated GPU tokens; got ${CUDA_VISIBLE_DEVICES}" >&2; exit 1;
    }
    readonly GPU_SPEC="${CUDA_VISIBLE_DEVICES}"
else
    GPU_TOKENS=(0 1 2 3)
    readonly GPU_SPEC=0,1,2,3
fi

readonly FL_ROUNDS_LOCKED=12
readonly CLIENT_BATCH_LOCKED=16
readonly IMAGE_SIZE_LOCKED=640
readonly WORKERS_LOCKED=8
readonly LR0_LOCKED=0.0002
readonly LRF_LOCKED=1.0
readonly WEIGHT_DECAY_LOCKED=0.025
readonly EVAL_BATCH_LOCKED=16
readonly EVAL_CONF_LOCKED=0.001
readonly EVAL_IOU_LOCKED=0.7
readonly EVAL_MAX_DET_LOCKED=300

TRAIN_EXTRA=(
    --optimizer AdamW
    --lr0 "${LR0_LOCKED}"
    --lrf "${LRF_LOCKED}"
    --weight-decay "${WEIGHT_DECAY_LOCKED}"
    --patience 0
    --close-mosaic 0
    --save-period -1
    --val-interval 1
    --no-plots
    --deterministic
    --amp
    --embedding-cache-policy check
)
TRAIN_EXTRA_JSON="$(python -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${TRAIN_EXTRA[@]}")"

readonly WANDB_GROUP="${RUN_ID}"
readonly POST_AGGREGATE_COMMAND="python ${OVOD_HOME}/scripts/evaluate_ovcoco_distributed.py --repo-root ${YOLOE_REPO} --checkpoint {checkpoint} --all-ann ${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json --base-ann ${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json --novel-ann ${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json --images-dir ${RAW_COCO_ROOT}/val2017 --output-dir {attempt_dir}/ovcoco_evaluation --report-output {output} --batch ${EVAL_BATCH_LOCKED} --imgsz ${IMAGE_SIZE_LOCKED} --conf ${EVAL_CONF_LOCKED} --iou ${EVAL_IOU_LOCKED} --max-det ${EVAL_MAX_DET_LOCKED} --workers ${WORKERS_LOCKED} --wandb-project ${P1_WANDB_PROJECT} --wandb-group ${WANDB_GROUP} --wandb-run-name p1_${RUN_LABEL}_s${TRAIN_SEED}_round_{round} --wandb-mode disabled --no-wandb-required --cleanup-shards"
readonly FINAL_H0_COMMAND="python ${OVOD_HOME}/scripts/h0_promptability_integrity.py --repo-root ${YOLOE_REPO} --checkpoint {checkpoint} --source ${RAW_COCO_ROOT}/val2017/000000448263.jpg --vocab-a person bicycle dog --vocab-b microscope stethoscope 'wind turbine' 'soldering iron' harpsichord --device 0 --imgsz ${IMAGE_SIZE_LOCKED} --conf ${EVAL_CONF_LOCKED} --iou ${EVAL_IOU_LOCKED} --max-det ${EVAL_MAX_DET_LOCKED} --output {output}"

RUN_ARGS=(
    --condition "${FEDERATED_CONDITION}"
    --partition-root "${PARTITION_ROOT}"
    --client-data-template "${DATA_VIEW_ROOT}/client_{source_client_id}/data.yaml"
    --client-data-view-root "${DATA_VIEW_ROOT}"
    --client-data-view-manifest "${DATA_VIEW_MANIFEST}"
    --initial-checkpoint "${INITIAL_CHECKPOINT}"
    --repo-root "${YOLOE_REPO}"
    --run-dir "${RUN_DIR}"
    --run-id "${RUN_ID}"
    --rounds "${FL_ROUNDS_LOCKED}"
    --batch "${CLIENT_BATCH_LOCKED}"
    --imgsz "${IMAGE_SIZE_LOCKED}"
    --workers "${WORKERS_LOCKED}"
    --cpus-per-client 12
    --seed "${TRAIN_SEED}"
    --gpus "${GPU_SPEC}"
    --tmp-root "${TASK_TMP_ROOT}/clients"
    --non-floating-policy require-equal
    --artifact-retention compact
    --train-extra-json "${TRAIN_EXTRA_JSON}"
    --post-aggregate-command "${POST_AGGREGATE_COMMAND}"
    --final-validation-command "${FINAL_H0_COMMAND}"
    --wandb-project "${P1_WANDB_PROJECT}"
    --wandb-group "${WANDB_GROUP}"
    --wandb-mode online
    --wandb-required
    --no-client-wandb
)
if [[ -n "${WANDB_ENTITY:-}" ]]; then RUN_ARGS+=(--wandb-entity "${WANDB_ENTITY}"); fi
if [[ "${RESUME_MODE}" == 1 ]]; then RUN_ARGS+=(--resume); fi

printf 'p1_task=%s\nrun_id=%s\ntrain_seed=%s\npartition_seed=%s\ncondition=%s\npartition=%s\nresult=%s\ntmp=%s\nwandb_project=%s\n' \
    "${ARRAY_TASK_ID}" "${RUN_ID}" "${TRAIN_SEED}" "${PARTITION_SEED}" \
    "${RUN_LABEL}" "${PARTITION_ROOT}" "${RUN_DIR}" "${TASK_TMP_ROOT}" \
    "${P1_WANDB_PROJECT}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h "${P1_RESULT_ROOT}" "${NODE_TMP_ROOT}"

cd "${YOLOE_REPO}"
python "${OVOD_HOME}/scripts/run_federated_p1.py" "${RUN_ARGS[@]}"

readonly FINAL_CHECKPOINT="${RUN_DIR}/global_checkpoints/global_round_0012.pt"
[[ -s "${FINAL_CHECKPOINT}" ]] || { echo "Missing final checkpoint" >&2; exit 1; }
python - "${RUN_DIR}" "${TRAIN_SEED}" "${PARTITION_SEED}" "${RUN_LABEL}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
train_seed = int(sys.argv[2])
partition_seed = int(sys.argv[3])
label = sys.argv[4]
manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
protocol = manifest.get("protocol", {})
if manifest.get("status") != "complete":
    raise SystemExit("run_manifest status is not complete")
if int(protocol.get("seed", -1)) != train_seed:
    raise SystemExit("training seed was not recorded correctly")
if protocol.get("client_wandb") is not False:
    raise SystemExit("client W&B was not disabled")
qa = protocol.get("partition_qa_evidence", {})
if int(qa.get("seed", -1)) != partition_seed:
    raise SystemExit("partition seed was not recorded correctly")
rounds = []
for round_id in range(1, 13):
    path = root / "rounds" / f"round_{round_id:04d}" / "round_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete" or int(payload.get("round", -1)) != round_id:
        raise SystemExit(f"round {round_id} is not complete")
    evaluation = payload.get("ovcoco_evaluation", {})
    if evaluation.get("partial_evaluation") is not False:
        raise SystemExit(f"round {round_id} has partial evaluation")
    rounds.append({
        "round": round_id,
        "checkpoint_sha256": payload.get("global_checkpoint_sha256"),
        "report_sha256": evaluation.get("report_sha256"),
    })
out = {
    "schema_version": 1,
    "kind": "p1_acmd_seed_confirmation_trajectory",
    "status": "PASS",
    "label": label,
    "training_seed": train_seed,
    "partition_seed": partition_seed,
    "novel_label_free_selection_not_yet_run": True,
    "wandb_layout": "one global run; client curves embedded; no client runs",
    "protocol_fingerprint": manifest.get("protocol_fingerprint"),
    "run_manifest_sha256": hashlib.sha256((root / "run_manifest.json").read_bytes()).hexdigest(),
    "rounds": rounds,
}
(root / "p1_trajectory_manifest.json").write_text(
    json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps({"status": "PASS", "root": str(root), "rounds": len(rounds)}, indent=2))
PY

# Complete the locked Base+drift selection inside this same array task.  The
# privileged projection processes are physically separate from the blinded
# prepare/select processes: only project-base and reveal may open the formal
# Novel-bearing reports.  Large teacher tensors remain node-local and are never
# copied home.
readonly P0_FEATURE_SCRIPT="${OVOD_HOME}/scripts/p0_prompt_feature_drift.py"
readonly P1_POSTPROCESS_SCRIPT="${OVOD_HOME}/scripts/p1_acmd_confirm_postprocess.py"
readonly PREP_ROOT="${TASK_TMP_ROOT}/selection_prepare"
readonly TEACHER_CACHE="${TASK_TMP_ROOT}/teacher_cache"
readonly STUDENT_ROOT="${TASK_TMP_ROOT}/students"
readonly DRIFT_REPORT_ROOT="${TASK_TMP_ROOT}/drift_report"
readonly STUDENT_LOG_ROOT="${TASK_TMP_ROOT}/student_logs"
readonly FINAL_SELECTION_DIR="${RUN_DIR}/p1_acmd_selection"
readonly COMPACT_STAGE="${RUN_DIR}/.p1_acmd_selection_${SLURM_JOB_ID}.tmp"
case "${RUN_LABEL}" in
    iid) readonly P1_TRAJECTORY=iid ;;
    owner_extreme) readonly P1_TRAJECTORY=extreme ;;
esac

for required in "${ZERO_SHOT_REPORT}" "${P0_TEMPLATE_INVENTORY}"; do
    [[ -s "${required}" ]] || { echo "Missing retained P0 input: ${required}" >&2; exit 1; }
done
if [[ -e "${FINAL_SELECTION_DIR}" ]]; then
    python - "${FINAL_SELECTION_DIR}/prepare/p1_acmd_result.json" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file() or json.loads(path.read_text(encoding="utf-8")).get("status") != "PASS":
    raise SystemExit(f"existing selection output is not a validated PASS: {path.parent}")
print(f"selection_already_complete={path.parent}")
PY
    echo "P1_ACMD_CONFIRM_COMPLETE"
    echo "trajectory=${RUN_DIR}"
    echo "selection=${FINAL_SELECTION_DIR}/prepare/p1_acmd_result.json"
    exit 0
fi
[[ ! -e "${COMPACT_STAGE}" ]] || {
    echo "Stale compact staging directory requires inspection: ${COMPACT_STAGE}" >&2; exit 1;
}

python "${P1_POSTPROCESS_SCRIPT}" project-base \
    --run-dir "${RUN_DIR}" \
    --trajectory "${P1_TRAJECTORY}" \
    --zero-shot-report "${ZERO_SHOT_REPORT}" \
    --p0-3-inventory-template "${P0_TEMPLATE_INVENTORY}" \
    --output-dir "${PREP_ROOT}" \
    --rounds 12

readonly BASE_PROJECTION="${PREP_ROOT}/p1_acmd_base_projection.json"
python "${P1_POSTPROCESS_SCRIPT}" prepare \
    --base-projection "${BASE_PROJECTION}" \
    --output-dir "${PREP_ROOT}" \
    --rho 0.8

readonly CANDIDATE_MANIFEST="${PREP_ROOT}/p1_acmd_candidate_manifest.base_only.json"
readonly DRIFT_INVENTORY="${PREP_ROOT}/p1_acmd_drift_inventory.json"
readonly CHECKPOINT_QUEUE="${PREP_ROOT}/p1_acmd_checkpoint_queue.txt"
python "${P1_POSTPROCESS_SCRIPT}" build-inventory \
    --base-projection "${BASE_PROJECTION}" \
    --candidate-manifest "${CANDIDATE_MANIFEST}" \
    --p0-3-inventory-template "${P0_TEMPLATE_INVENTORY}" \
    --output-dir "${PREP_ROOT}"

for required in \
    "${BASE_PROJECTION}" "${BASE_PROJECTION}.sha256" \
    "${CANDIDATE_MANIFEST}" "${CANDIDATE_MANIFEST}.sha256" \
    "${DRIFT_INVENTORY}" "${CHECKPOINT_QUEUE}" \
    "${PREP_ROOT}/p1_acmd_prepare_summary.json"; do
    [[ -s "${required}" ]] || { echo "Prepare output is missing: ${required}" >&2; exit 1; }
done

python "${P0_FEATURE_SCRIPT}" teacher \
    --repo-root "${YOLOE_REPO}" \
    --checkpoint "${INITIAL_CHECKPOINT}" \
    --all-ann "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json" \
    --images-dir "${RAW_COCO_ROOT}/val2017" \
    --output-dir "${TEACHER_CACHE}" \
    --subset-size 2000 \
    --subset-method hash \
    --seed 3407 \
    --imgsz 640 \
    --batch 16 \
    --top-k 300 \
    --cache-dtype float16 \
    --device cuda:0 \
    --cpu-threads 3

mapfile -t CHECKPOINT_IDS < <(sed '/^[[:space:]]*$/d' "${CHECKPOINT_QUEUE}")
if (( ${#CHECKPOINT_IDS[@]} < 1 || ${#CHECKPOINT_IDS[@]} > 12 )); then
    echo "Expected 1..12 Base80 candidate IDs; got ${#CHECKPOINT_IDS[@]}" >&2
    exit 1
fi
declare -A SEEN_CHECKPOINT_IDS=()
for checkpoint_id in "${CHECKPOINT_IDS[@]}"; do
    [[ "${checkpoint_id}" =~ ^[a-z0-9_]+$ ]] || {
        echo "Unsafe checkpoint ID in queue: ${checkpoint_id}" >&2; exit 1;
    }
    [[ -z "${SEEN_CHECKPOINT_IDS[${checkpoint_id}]:-}" ]] || {
        echo "Duplicate checkpoint ID in queue: ${checkpoint_id}" >&2; exit 1;
    }
    SEEN_CHECKPOINT_IDS["${checkpoint_id}"]=1
done
mkdir -p "${STUDENT_ROOT}" "${STUDENT_LOG_ROOT}"

# Four independent feature-extraction students share the immutable teacher
# memmaps and occupy one allocated GPU each.  Additional candidates run in the
# next wave; any failed student aborts before report/selection.
for (( offset=0; offset<${#CHECKPOINT_IDS[@]}; offset+=4 )); do
    ACTIVE_PIDS=()
    ACTIVE_IDS=()
    for (( slot=0; slot<4; slot++ )); do
        index=$((offset + slot))
        (( index < ${#CHECKPOINT_IDS[@]} )) || break
        checkpoint_id="${CHECKPOINT_IDS[index]}"
        (
            export CUDA_VISIBLE_DEVICES="${GPU_TOKENS[slot]}"
            python "${P0_FEATURE_SCRIPT}" student \
                --repo-root "${YOLOE_REPO}" \
                --inventory "${DRIFT_INVENTORY}" \
                --checkpoint-id "${checkpoint_id}" \
                --teacher-cache "${TEACHER_CACHE}" \
                --output-dir "${STUDENT_ROOT}/${checkpoint_id}" \
                --k-values 50,100,300 \
                --batch 16 \
                --device cuda:0 \
                --cpu-threads 3 \
                --seed 3407
        ) >"${STUDENT_LOG_ROOT}/${checkpoint_id}.log" 2>&1 &
        ACTIVE_PIDS+=("$!")
        ACTIVE_IDS+=("${checkpoint_id}")
    done
    wave_failed=0
    for index in "${!ACTIVE_PIDS[@]}"; do
        if ! wait "${ACTIVE_PIDS[index]}"; then
            echo "Feature student failed: ${ACTIVE_IDS[index]} (see ${STUDENT_LOG_ROOT}/${ACTIVE_IDS[index]}.log)" >&2
            wave_failed=1
        fi
    done
    (( wave_failed == 0 )) || exit 1
done

python "${P0_FEATURE_SCRIPT}" report \
    --inventory "${DRIFT_INVENTORY}" \
    --teacher-cache "${TEACHER_CACHE}" \
    --student-root "${STUDENT_ROOT}" \
    --output-dir "${DRIFT_REPORT_ROOT}" \
    --bootstrap-replicates 2000 \
    --seed 3407 \
    --wandb-project "${P1_WANDB_PROJECT}" \
    --wandb-run-name "${RUN_ID}_drift_local_report" \
    --wandb-mode disabled

python "${P1_POSTPROCESS_SCRIPT}" project-drift \
    --candidate-manifest "${CANDIDATE_MANIFEST}" \
    --drift-inventory "${DRIFT_INVENTORY}" \
    --drift-report "${DRIFT_REPORT_ROOT}/p0_3_summary.json" \
    --drift-checkpoint-csv "${DRIFT_REPORT_ROOT}/p0_3_checkpoints.csv" \
    --output-dir "${PREP_ROOT}"

readonly DRIFT_PROJECTION="${PREP_ROOT}/p1_acmd_drift_projection.json"
python "${P1_POSTPROCESS_SCRIPT}" select \
    --candidate-manifest "${CANDIDATE_MANIFEST}" \
    --drift-projection "${DRIFT_PROJECTION}" \
    --output-dir "${PREP_ROOT}"

# This is deliberately a fresh Python process.  It cannot reveal Novel until
# select has durably written the authenticated, immutable selection manifest.
python "${P1_POSTPROCESS_SCRIPT}" reveal \
    --candidate-manifest "${CANDIDATE_MANIFEST}" \
    --selection-manifest "${PREP_ROOT}/p1_acmd_selection_manifest.json" \
    --drift-inventory "${DRIFT_INVENTORY}" \
    --run-dir "${RUN_DIR}" \
    --zero-shot-report "${ZERO_SHOT_REPORT}" \
    --output-dir "${PREP_ROOT}"

for required in \
    "${DRIFT_PROJECTION}" "${DRIFT_PROJECTION}.sha256" \
    "${PREP_ROOT}/p1_acmd_selection_manifest.json" \
    "${PREP_ROOT}/p1_acmd_selection_manifest.json.sha256" \
    "${PREP_ROOT}/p1_acmd_result.json" \
    "${PREP_ROOT}/p1_acmd_results.csv" \
    "${DRIFT_REPORT_ROOT}/p0_3_summary.json" \
    "${DRIFT_REPORT_ROOT}/p0_3_checkpoints.csv"; do
    [[ -s "${required}" ]] || { echo "Final analysis output is missing: ${required}" >&2; exit 1; }
done

# Retain only compact, authenticated selection artifacts in HOME.  The 3+ GiB
# teacher tensor/features and all cache directories are deliberately excluded.
COMPACT_KIB=$((
    $(du -sk "${PREP_ROOT}" | awk '{print $1}') +
    $(du -sk "${DRIFT_REPORT_ROOT}" | awk '{print $1}') +
    $(du -sk "${STUDENT_ROOT}" | awk '{print $1}') +
    1024
))
if (( COMPACT_KIB > 1024 * 1024 )); then
    echo "Compact selection artifact unexpectedly exceeds 1 GiB: ${COMPACT_KIB} KiB" >&2
    exit 1
fi
HOME_FREE_AFTER_TRAIN_KIB="$(free_kib "${RUN_DIR}")"
if (( HOME_FREE_AFTER_TRAIN_KIB < COMPACT_KIB + 256 * 1024 )); then
    echo "Insufficient HOME headroom for compact selection copy" >&2
    exit 1
fi
mkdir -p "${COMPACT_STAGE}/prepare" "${COMPACT_STAGE}/drift_report" \
    "${COMPACT_STAGE}/students" "${COMPACT_STAGE}/code"
cp -a "${PREP_ROOT}/." "${COMPACT_STAGE}/prepare/"
cp -a "${DRIFT_REPORT_ROOT}/." "${COMPACT_STAGE}/drift_report/"
cp -a "${STUDENT_ROOT}/." "${COMPACT_STAGE}/students/"
cp -a "${TEACHER_CACHE}/teacher.manifest.json" "${COMPACT_STAGE}/teacher_cache_manifest.json"
cp -a "${P1_POSTPROCESS_SCRIPT}" "${P0_FEATURE_SCRIPT}" \
    "${OVOD_HOME}/scripts/run_federated_p1.py" \
    "${OVOD_HOME}/scripts/prepare_p1_local_data_view.py" \
    "$0" "${COMPACT_STAGE}/code/"

python - "${COMPACT_STAGE}" "${RUN_ID}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
run_id = sys.argv[2]
files = []
for path in sorted(item for item in root.rglob("*") if item.is_file()):
    files.append({
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    })
result = json.loads((root / "prepare" / "p1_acmd_result.json").read_text(encoding="utf-8"))
if result.get("status") != "PASS":
    raise SystemExit("final P1 result is not PASS")
payload = {
    "schema_version": 1,
    "kind": "p1_acmd_compact_selection_artifact",
    "status": "PASS",
    "run_id": run_id,
    "large_teacher_cache_retained": False,
    "file_count_before_manifest": len(files),
    "total_bytes_before_manifest": sum(item["size_bytes"] for item in files),
    "files": files,
}
(root / "compact_manifest.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
PY
mv -- "${COMPACT_STAGE}" "${FINAL_SELECTION_DIR}"

python - "${RUN_DIR}/p1_trajectory_manifest.json" \
    "${FINAL_SELECTION_DIR}/prepare/p1_acmd_result.json" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

trajectory_path, result_path = map(Path, sys.argv[1:])
trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
result = json.loads(result_path.read_text(encoding="utf-8"))
if trajectory.get("status") != "PASS" or result.get("status") != "PASS":
    raise SystemExit("trajectory or ACMD result is not PASS")
trajectory["novel_label_free_selection_not_yet_run"] = False
trajectory["selection_status"] = "PASS"
trajectory["selection_completed_utc"] = datetime.now(timezone.utc).isoformat()
trajectory["selection_result"] = str(result_path.resolve())
trajectory["selection_result_sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
temporary = trajectory_path.with_suffix(".tmp")
temporary.write_text(json.dumps(trajectory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
temporary.replace(trajectory_path)
PY

echo "P1_ACMD_CONFIRM_COMPLETE"
echo "trajectory=${RUN_DIR}"
echo "manifest=${RUN_DIR}/p1_trajectory_manifest.json"
echo "selection=${FINAL_SELECTION_DIR}/prepare/p1_acmd_result.json"
