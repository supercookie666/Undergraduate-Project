#!/bin/bash
#SBATCH --job-name=c2b_bdd_all_rounds
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
RUN_TAG="${RUN_TAG:-nano4_h200_50e_b192_8gpu}"
export RUN_ROOT="${RUN_ROOT:-fed_c2b_runs/${RUN_TAG}}"
export USE_SIF="${USE_SIF:-1}"
export SIF="${SIF:-${HOME_ROOT}/yolo9t2_ngc2306_20241226.sif}"
export CONTAINER_CMD="${CONTAINER_CMD:-singularity}"
export BIND_PATHS="${BIND_PATHS:-${HOME_ROOT}:${HOME_ROOT},${WORK_ROOT}:${WORK_ROOT}}"
export VAL_BATCH="${VAL_BATCH:-128}"
export IMG_SIZE="${IMG_SIZE:-640}"
export DEVICE="${DEVICE:-0}"
export SIF_PYDEPS="${SIF_PYDEPS:-${HOME_ROOT}/sif_pydeps}"
export PYTHONPATH="${SIF_PYDEPS}:${PYTHONPATH:-}"
export SINGULARITYENV_PYTHONPATH="$PYTHONPATH"
export APPTAINERENV_PYTHONPATH="$PYTHONPATH"
export WANDB_MODE=disabled

cd "$REPO_ROOT"

eval_one() {
  local exp="$1"
  local round="$2"
  local weights="${RUN_ROOT}/${exp}/global_round_weights/global_round_${round}.pt"
  if [[ ! -f "$weights" ]]; then
    echo "[skip] missing $weights"
    return 0
  fi
  echo "===== BDD eval ${exp} global_round_${round} ====="
  export EVAL_NAME="global_round_${round}"
  if [[ "$USE_SIF" == "1" ]]; then
    "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
      bash scripts/run_c2b_eval.sh "$exp" "$weights"
  else
    bash scripts/run_c2b_eval.sh "$exp" "$weights"
  fi
}

for r in 1 2 3 4 5; do eval_one size "$r"; done
for r in 1 2 3 4 5 6; do eval_one random "$r"; done
for r in 1 2 3 4 5 6; do eval_one balanced "$r"; done

echo "All global-round BDD evaluations completed."
