#!/bin/bash
#SBATCH --job-name=c2b_yolov9_nano4
#SBATCH --partition=8gpus
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
CONDA_SH="${CONDA_SH:-${CONDA_ROOT}/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-yolov9}"
USE_SIF="${USE_SIF:-1}"
SIF="${SIF:-${HOME_ROOT}/yolo9t2_ngc2306_20241226.sif}"
CONTAINER_CMD="${CONTAINER_CMD:-singularity}"
BIND_PATHS="${BIND_PATHS:-${HOME_ROOT}:${HOME_ROOT},${WORK_ROOT}:${WORK_ROOT}}"
SIF_PYDEPS="${SIF_PYDEPS:-${HOME_ROOT}/sif_pydeps}"

EXPERIMENTS="${EXPERIMENTS:-random}"
START_ROUND="${START_ROUND:-0}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
export RUN_TAG="${RUN_TAG:-nano4_h200_50e_b192_8gpu}"
export RUN_ROOT="${RUN_ROOT:-fed_c2b_runs/${RUN_TAG}}"
export EPOCHS="${EPOCHS:-50}"
export BATCH="${BATCH:-192}"
export VAL_BATCH="${VAL_BATCH:-128}"
export WORKERS="${WORKERS:-8}"
export IMG_SIZE="${IMG_SIZE:-640}"
export CFG="${CFG:-models/detect/yolov9-c.yaml}"
export PRETRAIN="${PRETRAIN:-${REPO_ROOT}/yolov9-c.pt}"
export WANDB_PROJECT_PREFIX="${WANDB_PROJECT_PREFIX:-c2b_yolov9}"
export WANDB_MODE="${WANDB_MODE:-online}"
export PYTHONPATH="${SIF_PYDEPS}:${PYTHONPATH:-}"
export SINGULARITYENV_PYTHONPATH="$PYTHONPATH"
export APPTAINERENV_PYTHONPATH="$PYTHONPATH"

CLIENTS=(0 1 2)
export DEVICE="${DEVICE:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

if [[ "$USE_SIF" != "1" ]]; then
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
fi
cd "$REPO_ROOT"

mkdir -p "$RUN_ROOT"

echo "[nano4] run_tag=${RUN_TAG}"
echo "[nano4] run_root=${RUN_ROOT}"
echo "[nano4] experiments=${EXPERIMENTS}"
echo "[nano4] epochs=${EPOCHS} rounds=${NUM_ROUNDS} batch=${BATCH} nproc_per_node=${NPROC_PER_NODE} device=${DEVICE}"

for EXP_NAME in $EXPERIMENTS; do
  echo "========== C2B ${RUN_TAG}/${EXP_NAME}: rounds ${START_ROUND}..$((NUM_ROUNDS - 1)), ${EPOCHS} epochs/client =========="
  for ROUND in $(seq "$START_ROUND" $((NUM_ROUNDS - 1))); do
    echo "===== ${EXP_NAME} round ${ROUND} local training, 3 nodes x 8 GPUs ====="
    for CLIENT in "${CLIENTS[@]}"; do
      if [[ "$USE_SIF" == "1" ]]; then
        srun --exclusive -N 1 --ntasks=1 --gpus-per-task=8 --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" \
          --kill-on-bad-exit=1 \
          "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
          bash scripts/run_c2b_client.sh "$EXP_NAME" "$CLIENT" "$ROUND" &
      else
        srun --exclusive -N 1 --ntasks=1 --gpus-per-task=8 --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" \
          --kill-on-bad-exit=1 \
          bash scripts/run_c2b_client.sh "$EXP_NAME" "$CLIENT" "$ROUND" &
      fi
    done
    wait

    echo "===== ${EXP_NAME} round ${ROUND} FedAvg ====="
    if [[ "$USE_SIF" == "1" ]]; then
      srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
        --kill-on-bad-exit=1 \
        "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
        bash scripts/run_c2b_aggregate.sh "$EXP_NAME" "$ROUND"
    else
      srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
        --kill-on-bad-exit=1 \
        bash scripts/run_c2b_aggregate.sh "$EXP_NAME" "$ROUND"
    fi
  done

  echo "===== ${EXP_NAME} BDD target eval ====="
  FINAL_WEIGHTS="${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_${NUM_ROUNDS}.pt"
  if [[ "$USE_SIF" == "1" ]]; then
    srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
      --kill-on-bad-exit=1 \
      "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
      bash scripts/run_c2b_eval.sh "$EXP_NAME" "$FINAL_WEIGHTS"
  else
    srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
      --kill-on-bad-exit=1 \
      bash scripts/run_c2b_eval.sh "$EXP_NAME" "$FINAL_WEIGHTS"
  fi
done

echo "All C2B YOLOv9 FedAvg nano4 experiments completed."
