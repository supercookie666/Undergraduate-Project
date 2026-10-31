#!/usr/bin/env bash
set -Eeuo pipefail

source ${YOLOE_FRAMEWORK_ROOT}/OVOD/config/experiment.env

readonly EXTREME_ROOT="${OVOD_HOME}/partitions/ovcoco_owner_shard_extreme_s3407_v2"
readonly EXTREME_CONDITION_ROOT="${EXTREME_ROOT}/noniid_severe"

# External names remain distinct from exp07.  Internally, run_federated.py
# receives `severe` because the frozen manifest condition is `noniid_severe`.
export FL_PARTITION_ROOT="${EXTREME_ROOT}"
export FL_RUN_LABEL="noniid_owner_extreme"
export FL_WANDB_PROJECT_OVERRIDE="ovod_fl_ovcoco_noniid_owner_extreme"
export FL_EXPECTED_ASSIGNMENT_SHA256="f1c907fc0e335caf5f1c7ca624c117c6c2a772f235ecc980c380a2bf0d30e5cb"
export FL_TMP_ROOT="${SLURM_TMPDIR:-/tmp/RESEARCH_USER_ovod08_owner_extreme_${SLURM_JOB_ID}}"
export FL_FORBID_WORK_WRITES=1
export FL_OVERRIDE_PROFILE="owner_extreme_v1"

fail() {
    echo "EXP08_PREFLIGHT_FAILED: $*" >&2
    exit 2
}

expect_value() {
    local name="$1"
    local actual="$2"
    local expected="$3"
    [[ "${actual}" == "${expected}" ]] || \
        fail "${name} expected=${expected} actual=${actual}"
}

expect_sha256() {
    local expected="$1"
    local path="$2"
    local actual
    [[ -f "${path}" ]] || fail "registered file is missing: ${path}"
    actual="$(sha256sum "${path}" | awk '{print $1}')"
    [[ "${actual}" == "${expected}" ]] || \
        fail "SHA256 mismatch: ${path} expected=${expected} actual=${actual}"
}

[[ -n "${SLURM_JOB_ID:-}" ]] || fail "must run inside a Slurm allocation"
RESOLVED_PARTITION_ROOT="$(realpath -m -- "${FL_PARTITION_ROOT}")"
RESOLVED_RESULT_ROOT="$(realpath -m -- "${FL_EXP_ROOT}")"
RESOLVED_TMP_ROOT="$(realpath -m -- "${FL_TMP_ROOT}")"
case "${RESOLVED_PARTITION_ROOT}" in
    ${HOME_ROOT}|${HOME_ROOT}/*) ;;
    *) fail "partition root must resolve inside HOME: ${RESOLVED_PARTITION_ROOT}" ;;
esac
case "${RESOLVED_RESULT_ROOT}" in
    ${HOME_ROOT}/*) ;;
    *) fail "FL result root must resolve inside HOME: ${RESOLVED_RESULT_ROOT}" ;;
esac
case "${RESOLVED_TMP_ROOT}" in
    /work|/work/*) fail "temporary root must not resolve under /work: ${RESOLVED_TMP_ROOT}" ;;
esac

# Lock the protocol to the completed exp04 IID baseline.  A shell override that
# changes exposure or optimization fails before any client training starts.
expect_value MASTER_SEED "${MASTER_SEED}" 3407
expect_value RUN_TAG "${RUN_TAG}" v2
expect_value FL_ROUNDS "${FL_ROUNDS}" 12
expect_value LOCAL_EPOCHS "${LOCAL_EPOCHS}" 1
expect_value CLIENT_BATCH "${CLIENT_BATCH}" 16
expect_value IMAGE_SIZE "${IMAGE_SIZE}" 640
expect_value WORKERS_PER_GPU "${WORKERS_PER_GPU}" 8
expect_value LR0 "${LR0}" 0.0002
expect_value LRF "${LRF}" 1.0
expect_value WEIGHT_DECAY "${WEIGHT_DECAY}" 0.025
expect_value CLOSE_MOSAIC "${CLOSE_MOSAIC}" 0
expect_value EVAL_BATCH "${EVAL_BATCH}" 16
expect_value EVAL_CONF "${EVAL_CONF}" 0.001
expect_value EVAL_IOU "${EVAL_IOU}" 0.7
expect_value EVAL_MAX_DET "${EVAL_MAX_DET}" 300
expect_value WANDB_MODE "${WANDB_MODE}" online
expect_value WANDB_REQUIRED "${WANDB_REQUIRED}" 1
expect_value OVCOCO_ROOT "$(realpath -m -- "${OVCOCO_ROOT}")" "${DATA_ROOT}/ovcoco_yoloe"
expect_value RAW_COCO_ROOT "$(realpath -m -- "${RAW_COCO_ROOT}")" "${DATA_ROOT}/coco"
expect_value YOLOE_REPO "$(realpath -m -- "${YOLOE_REPO}")" "${YOLOE_REPO}"

expect_value YOLOE_GIT \
    "$(git -C "${YOLOE_REPO}" rev-parse HEAD)" \
    "40cd606cabdbe2b566d6f14a6b162c89206e9a1b"
[[ -z "$(git -C "${YOLOE_REPO}" status --porcelain --untracked-files=no)" ]] || \
    fail "YOLOE has tracked or staged modifications; commit hash alone is not sufficient"
expect_sha256 \
    "654db9322833dcd3b71893938edb181500fe17abb381d1b37d25c2b823fa6c4a" \
    "${INITIAL_CHECKPOINT}"
expect_sha256 \
    "2c97ec9436ebe69cfd31c295a9a69fa8e0f172c918478edc5099843da46663dd" \
    "${OVOD_HOME}/scripts/train_prompt_preserving.py"
expect_sha256 \
    "47323f96ed6dac22294b5ec937a0d2ed83fd517e85c885c44098d5a2128c0f6b" \
    "${OVOD_HOME}/scripts/strict_fedavg.py"
expect_sha256 \
    "3604d8d419f94053cc4690aa90b485a6a9f7ce548f9af8c9689df80aefff3a2b" \
    "${OVOD_HOME}/scripts/run_federated.py"
expect_sha256 \
    "aeeda96e746f4b3fa473d39d2219c033853794c0bc6a53d00f8639a4a08099a1" \
    "${OVOD_HOME}/scripts/run_fl_condition.sh"
expect_sha256 \
    "c393515aabbea44e56ee38664796531f61cacd2f05feedcf8b5cc1b9d9085ef1" \
    "${OVOD_HOME}/scripts/evaluate_ovcoco_distributed.py"
expect_sha256 \
    "244efb2e0b6e1436f0cb07b351f400a5e71c0c09c4be943f8760ce717f7dc9af" \
    "${OVOD_HOME}/scripts/evaluate_ovcoco.py"
expect_sha256 \
    "e2a9b2ef60bc90b643ebcd526dd4a8966226e618e0bca5fdbc26fce631ea6405" \
    "${OVOD_HOME}/scripts/prompt_guard.py"
expect_sha256 \
    "ab432db340546c1fe2a469106211a22ab4d18e06666437af3e0ce3eb678c5355" \
    "${OVOD_HOME}/scripts/h0_promptability_integrity.py"
expect_sha256 \
    "76effd047355360fbc0bbfa08b94727c3cab092ddc7e669275206e3caafec575" \
    "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_all.json"
expect_sha256 \
    "b27f2e9f2e10687d84affd5c295023442d72ac9ca3cc97f56bd964500831c863" \
    "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_b.json"
expect_sha256 \
    "c88056c27d977e3d7d90fa95210cdd900ad46da45e6f077d297191457b73ec27" \
    "${OVCOCO_ROOT}/annotations/ovd_ins_val2017_t.json"

# Verify all regular artifacts produced by the frozen partition job, including
# every client image list and YAML.  Symlinked COCO images/labels remain read-only.
(cd "${EXTREME_ROOT}" && sha256sum -c sha256sums.txt)
(cd "${EXTREME_CONDITION_ROOT}" && sha256sum -c sha256sums.txt)

python3 - "${EXTREME_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
index = json.loads((root / "index.json").read_text(encoding="utf-8"))
audit = json.loads((root / "noniid_severe" / "audit.json").read_text(encoding="utf-8"))
meta = json.loads((root / "noniid_severe" / "meta.json").read_text(encoding="utf-8"))

def require(value, message):
    if not value:
        raise SystemExit("owner-extreme partition preflight failed: " + message)

require(index.get("pass") is True, "index.pass is not true")
require(
    index.get("selected_candidate") == "candidate_a_exact_equal_capacity",
    "selected candidate is not the registered exact-capacity split",
)
conditions = index.get("conditions")
require(isinstance(conditions, dict), "index.conditions is missing")
record = conditions.get("noniid_severe")
require(isinstance(record, dict) and record.get("pass") is True, "condition pass is not true")
require(audit.get("pass") is True, "audit.pass is not true")
require(meta.get("audit_pass") is True, "meta.audit_pass is not true")
require(audit.get("image_counts") == [26941, 26940, 26940, 26940], "image counts differ")
require(
    float(audit.get("presence_severity_normalized_entropy_complement", -1.0)) >= 0.70,
    "presence severity is below 0.70",
)
print(
    "owner_extreme_preflight=PASS",
    "candidate=" + index["selected_candidate"],
    "image_counts=" + str(audit["image_counts"]),
    "presence_severity=" + str(audit["presence_severity_normalized_entropy_complement"]),
)
PY

echo "variant=noniid_owner_extreme"
echo "partition_root=${FL_PARTITION_ROOT}"
echo "wandb_project=${FL_WANDB_PROJECT_OVERRIDE}"
echo "result_root=${FL_EXP_ROOT}"
echo "tmp_root=${FL_TMP_ROOT}"

exec bash ${YOLOE_FRAMEWORK_ROOT}/OVOD/scripts/run_fl_condition.sh 08 severe
