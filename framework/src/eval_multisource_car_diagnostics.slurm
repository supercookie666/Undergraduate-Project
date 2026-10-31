#!/usr/bin/env bash
#SBATCH --job-name=yoloe_ms_diag
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

WROOT="${YOLOE_FRAMEWORK_ROOT}"
source "${WROOT}/conf/multisource_car_pe.env"

EXP_ID="${EXP_ID:-yoloe_ms_car_pe_30e_v1}"
EXP_DIR="${EXP_ROOT}/${EXP_ID}"
EVAL_DIR="${EXP_DIR}/bdd_eval"
BASELINE_SUMMARY="${EVAL_DIR}/zero_shot_car/summary.json"

export WROOT YOLOE_DIR EXP_ID EXP_DIR
export TMPDIR="${WORK_ROOT}/tmp/yoloe_ms_diag_${SLURM_JOB_ID}"
mkdir -p "${WROOT}/logs" "${EVAL_DIR}" "${TMPDIR}"

test -d "${EXP_DIR}"
test -f "${DATA_ROOT}/bdd.yaml"
test -f "${INITIAL_WEIGHTS}"

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe
export PYTHONPATH="${YOLOE_DIR}:${WROOT}/src:${PYTHONPATH:-}"
export WANDB_GROUP="${EXP_ID}"

echo "hostname=$(hostname)"
echo "job_id=${SLURM_JOB_ID}"
echo "exp_id=${EXP_ID}"
echo "exp_dir=${EXP_DIR}"
echo "eval_dir=${EVAL_DIR}"
echo "wandb_project=${WANDB_PROJECT}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

run_eval() {
    local checkpoint="$1"
    local mode="$2"
    local name="$3"
    local summary="${EVAL_DIR}/${name}/summary.json"

    if [[ -f "${summary}" && "${FORCE:-0}" != "1" ]]; then
        echo "[SKIP] ${name}: existing ${summary}"
        return 0
    fi

    test -f "${checkpoint}"
    echo "[EVAL] ${name}"
    srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=12 --mem="${STEP_MEMORY}" \
        python "${WROOT}/src/eval_multisource_car_bdd.py" \
            --checkpoint "${checkpoint}" \
            --data "${DATA_ROOT}/bdd.yaml" \
            --mode "${mode}" \
            --project "${EVAL_DIR}" \
            --name "${name}" \
            --device 0 \
            --batch 32 \
            --imgsz "${IMG_SIZE}" \
            --workers "${WORKERS}" \
            --wandb-project "${WANDB_PROJECT}" \
            --wandb-group "${EXP_ID}" \
            --baseline-summary "${BASELINE_SUMMARY}"
}

cd "${YOLOE_DIR}"

# Zero-shot BDD is usually already present from the main run; keep this here
# only as a completeness guard.
run_eval "${INITIAL_WEIGHTS}" "zero-shot" "zero_shot_car"

# Evaluate every local client checkpoint on the unseen BDD100K car target.
for round in $(seq 1 "${TOTAL_ROUNDS}"); do
    for client in 1 2 3; do
        run_eval \
            "${EXP_DIR}/client_outputs/r${round}_c${client}/weights/last.pt" \
            "trained" \
            "client_r${round}_c${client}_bdd_car"
    done
done

# Evaluate every aggregated global checkpoint on the same unseen target.
for round in $(seq 1 "${TOTAL_ROUNDS}"); do
    run_eval \
        "${EXP_DIR}/global_weights/global_round_${round}.pt" \
        "trained" \
        "global_round_${round}_bdd_car"
done

python - <<'PY'
import csv
import json
from pathlib import Path

exp_dir = Path(__import__("os").environ["EXP_DIR"])
eval_dir = exp_dir / "bdd_eval"
rows = []
for summary in sorted(eval_dir.glob("*/summary.json")):
    data = json.loads(summary.read_text(encoding="utf-8"))
    rows.append({
        "name": summary.parent.name,
        "mode": data.get("mode", ""),
        "checkpoint": data.get("checkpoint", ""),
        "precision": data.get("precision", ""),
        "recall": data.get("recall", ""),
        "mAP50": data.get("mAP50", ""),
        "mAP50-95": data.get("mAP50-95", ""),
        "delta_mAP50": data.get("delta_mAP50", ""),
        "delta_mAP50-95": data.get("delta_mAP50-95", ""),
    })

out = eval_dir / "diagnostic_bdd_summary.csv"
with out.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["name"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {out}")
for row in rows:
    print(
        f"{row['name']:28s} mAP50={row['mAP50']} "
        f"mAP50-95={row['mAP50-95']} delta50={row['delta_mAP50']}"
    )
PY

echo "MULTISOURCE_CAR_DIAGNOSTICS_COMPLETE"
echo "summary=${EVAL_DIR}/diagnostic_bdd_summary.csv"
